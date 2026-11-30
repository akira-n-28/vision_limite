#!/usr/bin/env python3
"""Primo passo di addestramento del pilota 1 con i tre encoder (docs/SCHEDA_PILOTA_1.md §§8, 10). Per SigLIP2 so400m,
Kanana-2 medium e Kanana-2 tiny esegue un solo passo, con Violetto e l'encoder congelati e un proiettore nuovo, cioè
quello attuale: 2x2 e MLP 4C -> 2560 -> 1280. I due PNG nativi di sviluppo sono gli stessi per tutti, con griglie
rettangolari diverse, uno entro 1024 patch e uno oltre.

Prima degli encoder:
- pesi: lo sha256 di model.safetensors di Violetto, di SigLIP2 e dei due Kanana è uguale al nome del blob nella cache
  HF, e per Kanana anche a kanana_code.WEIGHTS_SHA256;
- ingressi: i due PNG originali dell'insieme di sviluppo (job 31850), con lo sha256 del manifest, e domanda e risposta
  del gold.

Per ogni encoder, con un esito proprio:
1. processore con patch_order=model.patch_order e max_patches=exact_patches(H, W) per immagine. Griglia e token si
   confrontano con ingressi.tsv del job 31876 (politica nativa), le patch col processore ufficiale dell'encoder;
2. con i pesi reali, feature di ogni immagine elaborata da sola e nel minibatch (un gruppo con padding), nella
   precisione del run (vision_precision tf32) e in fp32. Si registrano lo scarto prima del proiettore (uscita
   dell'encoder) e dopo, e la scala delle feature prima del proiettore, dei preattivati di fc1 e dell'uscita, accanto a
   quella degli embedding di Violetto;
3. un passo di AdamW sui due esempi, con il prefill di F1 <think></think> senza label e la risposta aperta del gold con
   label. Si controlla che la loss sia finita, che proiettore e righe visive abbiano gradienti finiti e non nulli, che
   encoder e Violetto non ne ricevano, che l'ottimizzatore abbia solo i parametri addestrabili, che proiettore e righe
   visive cambino e che encoder e Violetto restino identici bit per bit dopo il passo;
4. memoria GPU e tempi.

Nessun checkpoint né salvataggio di pesi: il job finisce dopo il collaudo. Scrive --out (JSON nuovo) ed esce con 1 se
un encoder non è conforme. Solo in un job GPU (slurm/pilota1_minibatch.sbatch); tests/test_pilota1_minibatch.py prova
su CPU le funzioni del passo e del confronto.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import io
import json
import math
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from limite_vl import kanana_code, limite_code, modeling, provenance  # noqa: E402
from limite_vl.collator import PackedCollator  # noqa: E402
from limite_vl.processing import F1_PREFILL, IMAGE_PAD_ID, MERGE, exact_patches, image_to_patches  # noqa: E402

HF_HUB = Path(os.environ.get("HF_HOME", str(ROOT / "hf"))) / "hub"
VIOLETTO = HF_HUB / "models--paradigma-inc--limite-1b-violetto" / "snapshots" / limite_code.SOURCE_REVISION
SIGLIP_REPO = "google/siglip2-so400m-patch16-naflex"
SIGLIP_REVISION = "cc24074f717b612951c2dead130904ab9b65a81e"
KANANA = {"kanana-medium": "kakaocorp/kanana-2-vision-encoder-medium", "kanana-tiny": "kakaocorp/kanana-2-vision-encoder-tiny"}
EXPECTED_ORDER = {"siglip2": "rows", "kanana-medium": "blocks", "kanana-tiny": "blocks"}
# entro 1024 patch (griglia 34x30, verticale) e oltre (36x40, orizzontale): rettangolari e diverse
SCENES = ("pilota1-sviluppo-coords-01-b", "pilota1-sviluppo-intersections-03-b")
LR, BETAS, EPS, WEIGHT_DECAY, GRAD_CLIP = 1e-4, (0.9, 0.95), 1e-8, 0.0, 1.0
TOL_PIXELS = 1e-6  # processore del progetto contro quello ufficiale, valori normalizzati
TOL_FP32_BATCH = 1e-4  # scarto relativo massimo fra immagine da sola e nel minibatch in fp32 (job 29445-29447: 1e-5)
SEED = 0


def snapshots() -> dict[str, Path]:
    out = {"siglip2": HF_HUB / f"models--{SIGLIP_REPO.replace('/', '--')}" / "snapshots" / SIGLIP_REVISION}
    out.update({name: kanana_code.snapshot(repo) for name, repo in KANANA.items()})
    return out


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(device: torch.device, fn):
    sync(device)
    t = time.perf_counter()
    out = fn()
    sync(device)
    return out, round((time.perf_counter() - t) * 1000, 1)


# ---------------------------------------------------------------- pesi e ingressi

def weights_report() -> list[dict]:
    """sha256 di ogni model.safetensors uguale al nome del blob della cache HF (file LFS) e, per Kanana, al valore
    fissato in kanana_code."""
    files = [("violetto", VIOLETTO, None), ("siglip2", snapshots()["siglip2"], None)]
    files += [(name, snapshots()[name], kanana_code.WEIGHTS_SHA256[repo]) for name, repo in KANANA.items()]
    out = []
    for name, snap, pinned in files:
        path = snap / "model.safetensors"
        t = time.time()
        digest = provenance.sha256_file(path)
        blob = path.resolve().name
        out.append({"modello": name, "file": str(path), "byte": path.stat().st_size, "sha256": digest, "blob": blob,
                    "fissato": pinned, "ok": digest == blob and (pinned is None or digest == pinned),
                    "secondi": round(time.time() - t, 1)})
    return out


def load_inputs(scene_dir: Path, ingressi: Path, scenes=SCENES) -> list[dict]:
    """I PNG originali dell'insieme di sviluppo, con domanda, risposta e le righe di ingressi.tsv (politica nativa)."""
    manifest = json.loads((scene_dir / "manifest.json").read_text())
    variants = {v["scena"]: v for c in manifest["coppie"] for v in c["varianti"]}
    with open(ingressi, newline="") as fh:
        rows = {(r["scena"], r["politica"]): r for r in csv.DictReader(fh, delimiter="\t")}
    out = []
    for scene in scenes:
        v = variants[scene]
        path = scene_dir / v["png"]["file"]
        data = path.read_bytes()
        image = Image.open(io.BytesIO(data))
        image.load()
        r = rows[(scene, "nativa")]
        out.append({"scena": scene, "file": str(path), "sha256": hashlib.sha256(data).hexdigest(),
                    "sha256_manifest": v["png"]["sha256"], "modo_png": image.mode, "image": image.convert("RGB"),
                    "domanda": v["domanda"]["testo"], "risposta": v["domanda"]["risposta"],
                    "atteso": {k: int(r[k]) for k in ("orig_w", "orig_h", "righe", "colonne", "patch", "token")}})
    return out


def messages(inp: dict) -> list[dict]:
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": inp["domanda"]}]},
            {"role": "assistant", "content": inp["risposta"], "prefill": F1_PREFILL}]


def build_examples(processor, inputs: list[dict], check) -> list:
    """Un esempio per immagine con max_patches=exact_patches(H, W) e l'ordine delle patch del processore, confrontato con
    ingressi.tsv del job 31876 e con image_to_patches."""
    examples = []
    for inp in inputs:
        image = inp["image"]
        w, h = image.size
        n = exact_patches(h, w)
        ex = processor.encode(messages(inp), [image], max_patches=n)
        grid = tuple(ex.grids[0])
        tokens = int((ex.input_ids == IMAGE_PAD_ID).sum())
        a = inp["atteso"]
        check(f"{inp['scena']}: {w}x{h}, griglia {grid[0]}x{grid[1]}, {n} patch e {tokens} token come ingressi.tsv",
              (w, h) == (a["orig_w"], a["orig_h"]) and grid == (a["righe"], a["colonne"])
              and ex.patches[0].shape[0] == n == a["patch"] and tokens == a["token"],
              f"attesi {a['righe']}x{a['colonne']}, {a['patch']} patch, {a['token']} token")
        ref, ref_grid = image_to_patches(image, n, processor.patch_order)
        check(f"{inp['scena']}: patch in ordine {processor.patch_order}, uguali a image_to_patches",
              ref_grid == grid and np.array_equal(ex.patches[0], ref))
        examples.append(ex)
    return examples


def official_check(name: str, snap: Path, inputs: list[dict], examples: list, check) -> None:
    """Patch del processore del progetto contro quelle del processore ufficiale dell'encoder: risoluzione e ordine."""
    for inp, ex in zip(inputs, examples):
        n = ex.patches[0].shape[0]
        ours = (torch.from_numpy(ex.patches[0]).float() / 255.0 - modeling.PIXEL_MEAN) / modeling.PIXEL_STD
        if name == "siglip2":
            from transformers import Siglip2ImageProcessor

            out = Siglip2ImageProcessor.from_pretrained(str(snap), local_files_only=True)(
                images=[inp["image"]], max_num_patches=n, return_tensors="pt")
            valid = int(out["pixel_attention_mask"][0].sum())
            grid_ok = tuple(out["spatial_shapes"][0].tolist()) == tuple(ex.grids[0]) and valid == n
            diff = float((out["pixel_values"][0, :valid] - ours[:valid]).abs().max())
        else:
            proc = kanana_code.image_processor(snap)
            out = proc.preprocess(inp["image"], return_tensors="pt")
            grid_ok = out["image_grid_thw"][0].tolist() == [1, *ex.grids[0]]
            diff = float((out["pixel_values"] - modeling.kanana_patches(ours, proc.temporal_patch_size)).abs().max()) \
                if grid_ok else math.inf
        check(f"{inp['scena']}: stesse patch del processore ufficiale", grid_ok and diff <= TOL_PIXELS, f"{diff:.1e}")


def collate(examples: list) -> dict:
    """Una riga per esempio (PackedCollator): il minibatch del passo."""
    return PackedCollator(max(len(e) for e in examples))([[e] for e in examples])


def to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}


# ---------------------------------------------------------------- feature

def encode_capture(model, pixel_values, mask, shapes, device):
    """encode_images in un solo gruppo. Restituisce, per immagine e nell'ordine d'ingresso, l'uscita dell'encoder senza
    padding, i preattivati di fc1 e i token del proiettore, più il tempo in ms."""
    enc, pre = [], []
    hooks = [model.vision.register_forward_hook(lambda m, a, o: enc.append(o.last_hidden_state.detach())),
             model.projector.fc1.register_forward_hook(lambda m, a, o: pre.append(o.detach()))]
    try:
        with torch.no_grad():
            tokens, ms = timed(device, lambda: model.encode_images(pixel_values, mask, shapes, max_group_patches=None))
    finally:
        for h in hooks:
            h.remove()
    lengths = [int(x) for x in mask.sum(1).tolist()]
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])  # l'ordine del gruppo in encode_images
    counts = [(r // MERGE) * (c // MERGE) for r, c in shapes.tolist()]
    feats, hidden = [None] * len(lengths), [None] * len(lengths)
    for row, (i, piece) in enumerate(zip(order, pre[0].split([counts[i] for i in order]))):
        feats[i] = enc[0][row, : lengths[i]]
        hidden[i] = piece
    return feats, hidden, list(tokens.split(counts)), ms


def diff_stats(a: torch.Tensor, b: torch.Tensor) -> dict:
    a, b = a.double(), b.double()
    d = a - b
    cos = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    return {"max_assoluto": float(d.abs().max()), "medio_assoluto": float(d.abs().mean()),
            "relativo": float(d.norm() / a.norm().clamp(min=1e-30)), "coseno_min": float(cos.min())}


def scale_stats(x: torch.Tensor) -> dict:
    """Scala di feature (N, C): valori, norme per riga (patch o token) e RMS per canale."""
    x = x.double()
    norms = x.norm(dim=-1)
    ch = x.pow(2).mean(0).sqrt()
    q = torch.quantile(norms, torch.tensor([0.5, 0.99], dtype=torch.float64, device=norms.device))
    return {"righe": int(x.shape[0]), "canali": int(x.shape[1]), "media": float(x.mean()), "dev_std": float(x.std()),
            "rms": float(x.pow(2).mean().sqrt()), "max_assoluto": float(x.abs().max()),
            "norma_riga": {"min": float(norms.min()), "mediana": float(q[0]), "p99": float(q[1]), "max": float(norms.max())},
            "rms_canale": {"mediana": float(ch.median()), "max": float(ch.max()),
                           "max_su_mediana": float(ch.max() / ch.median().clamp(min=1e-30)),
                           "canali_oltre_10_volte_la_mediana": int((ch > 10 * ch.median()).sum())}}


def compare_features(model, batch: dict, device: torch.device, precision: str, scenes) -> dict:
    """Ogni immagine da sola e nel minibatch (stesso gruppo, con padding) nella precisione data."""
    saved = model.config.vision_precision
    model.config.vision_precision = precision
    try:
        pv, mask, shapes = batch["pixel_values"], batch["pixel_attention_mask"], batch["spatial_shapes"]
        encode_capture(model, pv, mask, shapes, device)  # riscaldamento, non misurato
        together = encode_capture(model, pv, mask, shapes, device)
        out = {"precisione": precision, "minibatch_ms": together[3], "immagini": {}}
        alone = []
        for i, scene in enumerate(scenes):
            n = int(mask[i].sum())
            single = encode_capture(model, pv[i:i + 1, :n], mask[i:i + 1, :n], shapes[i:i + 1], device)
            alone.append(single)
            out["immagini"][scene] = {
                "patch": n, "da_sola_ms": single[3],
                "finite": bool(torch.isfinite(single[0][0]).all() and torch.isfinite(together[0][i]).all()
                               and torch.isfinite(single[2][0]).all()),
                "scarto_encoder": diff_stats(single[0][0], together[0][i]),
                "scarto_proiettore": diff_stats(single[2][0], together[2][i])}
        return {"riepilogo": out, "da_sola": alone, "insieme": together}
    finally:
        model.config.vision_precision = saved


# ---------------------------------------------------------------- passo

def train_step(model, batch: dict, device: torch.device, check) -> dict:
    """Un passo di AdamW sui parametri di set_trainable("f1") con i controlli di congelamento e di aggiornamento."""
    model.set_trainable("f1")
    model.train()
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    # da tenere fermi per appartenenza, qualunque sia requires_grad: tutto l'encoder e tutto Violetto
    frozen = [(f"vision.{n}", p) for n, p in model.vision.named_parameters()]
    frozen += [(f"language_model.{n}", p) for n, p in model.language_model.named_parameters()]
    expected = {f"projector.{n}" for n, _ in model.projector.named_parameters()}
    if model.vision_token_embeds is not None:
        expected.add("vision_token_embeds")
    n_expected = sum(p.numel() for p in model.projector.parameters()) + (
        model.vision_token_embeds.numel() if model.vision_token_embeds is not None else 0)
    n_trainable = sum(p.numel() for _, p in trainable)
    check("solo proiettore e righe visive addestrabili",
          {n for n, _ in trainable} == expected and n_trainable == n_expected, f"{n_trainable} parametri")
    check("encoder e Violetto congelati (requires_grad falso)",
          not any(p.requires_grad for p in model.vision.parameters())
          and not any(p.requires_grad for p in model.language_model.parameters()))
    params = [p for _, p in trainable]
    opt = torch.optim.AdamW(params, lr=LR, betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY, fused=device.type == "cuda")
    in_opt = {id(p) for g in opt.param_groups for p in g["params"]}
    check("ottimizzatore solo sui parametri addestrabili",
          in_opt == {id(p) for p in params} and not in_opt & {id(p) for _, p in frozen})
    frozen_before = {n: p.detach().to("cpu", copy=True) for n, p in frozen}  # copie fuori dalla GPU
    before = {n: p.detach().clone() for n, p in trainable}
    batch = to_device(batch, device)
    labelled = int((batch["labels"][:, 1:] != -100).sum())
    out = {"parametri_addestrabili": n_trainable, "parametri_congelati": sum(p.numel() for _, p in frozen),
           "token_con_label": labelled, "ottimizzatore": {"nome": "AdamW", "lr": LR, "betas": list(BETAS), "eps": EPS,
                                                         "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP}}
    if device.type == "cuda":
        out["memoria_prima_byte"] = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    result, out["forward_ms"] = timed(device, lambda: model(**batch))
    loss = result.loss
    out["loss"] = float(loss.detach())
    check("loss finita", bool(torch.isfinite(loss.detach())), f"{out['loss']:.4f} su {labelled} token")
    _, out["backward_ms"] = timed(device, loss.backward)
    grads = {}
    for n, p in trainable:
        g = p.grad
        grads[n] = {"norma": float(g.norm()) if g is not None else None,
                    "finito": bool(g is not None and torch.isfinite(g).all())}
    out["gradienti"] = grads
    check("gradienti finiti e non nulli su ogni tensore addestrabile",
          all(v["finito"] and v["norma"] > 0 for v in grads.values()),
          ", ".join(f"{n} {v['norma']:.3g}" for n, v in grads.items() if v["norma"] is not None))
    if model.vision_token_embeds is not None:
        rows = model.vision_token_embeds.grad
        row_norms = [float(rows[i].norm()) for i in range(rows.shape[0])] if rows is not None else []
        out["gradiente_righe_visive"] = row_norms
        check("righe visive <|vision_start|> e <|vision_end|> con gradiente non nullo",
              len(row_norms) == 2 and all(math.isfinite(x) and x > 0 for x in row_norms), row_norms)
    check("nessun gradiente su encoder e Violetto", all(p.grad is None for _, p in frozen))
    total = torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
    out["norma_gradiente"] = float(total)
    _, out["ottimizzatore_ms"] = timed(device, opt.step)
    opt.zero_grad(set_to_none=True)
    if device.type == "cuda":
        out["memoria_picco_byte"] = torch.cuda.max_memory_allocated(device)
        out["memoria_riservata_picco_byte"] = torch.cuda.max_memory_reserved(device)
    changed = {n: {"max_variazione": float((p.detach() - before[n]).abs().max()),
                   "quota_cambiata": float((p.detach() != before[n]).float().mean())} for n, p in trainable}
    out["variazioni"] = changed
    check("proiettore e righe visive cambiati dopo il passo", all(v["max_variazione"] > 0 for v in changed.values()),
          ", ".join(f"{n} {v['quota_cambiata']:.2f}" for n, v in changed.items()))
    if model.vision_token_embeds is not None:
        diff = (model.vision_token_embeds.detach() - before["vision_token_embeds"]).abs().amax(dim=1)
        out["variazione_righe_visive"] = [float(x) for x in diff]
        check("entrambe le righe visive cambiate", bool((diff > 0).all()), out["variazione_righe_visive"])
    same = [n for n, p in frozen if not torch.equal(p.detach().cpu(), frozen_before[n])]
    check("encoder e Violetto identici bit per bit dopo il passo", not same,
          f"{len(frozen)} tensori, diversi {same[:5]}")
    with torch.no_grad():
        out["loss_dopo_il_passo"] = float(model(**batch).loss)  # stesso minibatch: informativo
    model.eval()
    return out


# ---------------------------------------------------------------- per encoder

def violetto_embedding_scale(model, batch: dict) -> dict:
    """RMS per riga degli embedding di Violetto: tutto il vocabolario e i token di testo del minibatch."""
    weight = model.language_model.get_input_embeddings().weight.detach().float()
    rms = weight.pow(2).mean(1).sqrt()
    ids = batch["input_ids"].reshape(-1)
    text = ids[(ids != IMAGE_PAD_ID)].unique()
    return {"vocabolario_mediana": float(rms.median()), "testo_minibatch_mediana": float(rms[text.to(rms.device)].median()),
            "larghezza": int(weight.shape[1])}


def run_encoder(name: str, snap: Path, inputs: list[dict], device: torch.device) -> dict:
    from limite_vl.modeling import LimiteVLForConditionalGeneration, VLConfig
    from limite_vl.processing import LimiteVLProcessor

    checks: list[dict] = []

    def check(label: str, ok, detail="") -> bool:
        checks.append({"controllo": label, "ok": bool(ok), "dettaglio": str(detail)})
        print(f"{'ok  ' if ok else 'NO  '}{name}: {label}" + (f" ({detail})" if detail != "" else ""), flush=True)
        return bool(ok)

    res: dict = {"encoder": name, "snapshot": str(snap), "controlli": checks}
    model = None
    try:
        torch.manual_seed(SEED)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        config = VLConfig(decoder_path=str(VIOLETTO), vision_path=str(snap))
        model, ms = timed(device, lambda: LimiteVLForConditionalGeneration.from_pretrained(
            config, dtype=torch.bfloat16, device=str(device)))
        model.eval()
        res["caricamento_ms"] = ms
        res["modello"] = {
            "ordine_patch": model.patch_order, "parametri_encoder": sum(p.numel() for p in model.vision.parameters()),
            "larghezza_feature": int(model.vision.config.hidden_size),
            "proiettore": {"ingresso": model.projector.fc1.in_features, "nascosto": model.projector.fc1.out_features,
                           "uscita": model.projector.fc2.out_features,
                           "parametri": sum(p.numel() for p in model.projector.parameters())},
            "righe_visive": model.vision_token_embeds is not None,
            "precisione": {"decoder": str(next(model.language_model.parameters()).dtype),
                           "encoder_pesi": str(next(model.vision.parameters()).dtype),
                           "encoder_calcolo": model.config.vision_precision,
                           "proiettore": str(model.projector.fc1.weight.dtype),
                           "attenzione_decoder": model.language_model.config._attn_implementation}}
        if device.type == "cuda":
            res["memoria_dopo_caricamento_byte"] = torch.cuda.memory_allocated(device)
        check("ordine delle patch dell'encoder", model.patch_order == EXPECTED_ORDER[name], model.patch_order)
        processor = LimiteVLProcessor.from_pretrained(str(VIOLETTO), patch_order=model.patch_order)
        check("processore con l'ordine delle patch dell'encoder", processor.patch_order == model.patch_order)
        examples = build_examples(processor, inputs, check)
        official_check(name, snap, inputs, examples, check)
        batch = collate(examples)
        res["minibatch"] = {"righe": int(batch["input_ids"].shape[0]), "lunghezza": int(batch["input_ids"].shape[1]),
                            "patch_max": int(batch["pixel_values"].shape[1]),
                            "griglie": batch["spatial_shapes"].tolist()}
        gpu_batch = to_device(batch, device)
        scenes = [inp["scena"] for inp in inputs]
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        tf32 = compare_features(model, gpu_batch, device, "tf32", scenes)
        fp32 = compare_features(model, gpu_batch, device, "fp32", scenes)
        if device.type == "cuda":
            res["memoria_picco_feature_byte"] = torch.cuda.max_memory_allocated(device)
        res["feature"] = {"tf32": tf32["riepilogo"], "fp32": fp32["riepilogo"]}
        res["tf32_contro_fp32"] = {scene: {"encoder": diff_stats(fp32["da_sola"][i][0][0], tf32["da_sola"][i][0][0]),
                                           "proiettore": diff_stats(fp32["da_sola"][i][2][0], tf32["da_sola"][i][2][0])}
                                   for i, scene in enumerate(scenes)}
        res["scala"] = {scene: {"encoder": scale_stats(tf32["da_sola"][i][0][0]),
                                "preattivati_fc1": {**scale_stats(tf32["da_sola"][i][1][0]),
                                                    "quota_oltre_3": float((tf32["da_sola"][i][1][0].abs() > 3).float().mean())},
                                "uscita_proiettore": scale_stats(tf32["da_sola"][i][2][0])}
                        for i, scene in enumerate(scenes)}
        res["scala"]["embedding_violetto"] = violetto_embedding_scale(model, gpu_batch)
        check("feature finite (tf32 e fp32, da sola e nel minibatch)",
              all(v["finite"] for r in (tf32, fp32) for v in r["riepilogo"]["immagini"].values()))
        worst = max(v["scarto_encoder"]["relativo"] for v in fp32["riepilogo"]["immagini"].values())
        check(f"in fp32 l'immagine da sola e nel minibatch coincidono entro {TOL_FP32_BATCH} (relativo)",
              worst <= TOL_FP32_BATCH, f"{worst:.2e}")
        res["passo"] = train_step(model, batch, device, check)
    except Exception as exc:  # l'esito dell'encoder registra l'errore; gli altri encoder proseguono
        res["errore"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    res["esito"] = "conforme" if checks and "errore" not in res and all(c["ok"] for c in checks) else "non conforme"
    print(f"ESITO {name}: {res['esito']} ({sum(c['ok'] for c in checks)}/{len(checks)} controlli)", flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", type=Path, required=True, help="insieme di sviluppo (data/pilota-1/sviluppo-1)")
    ap.add_argument("--ingressi", type=Path, required=True, help="ingressi.tsv del job 31876")
    ap.add_argument("--out", type=Path, required=True, help="rapporto JSON (file nuovo)")
    ap.add_argument("--encoder", action="append", choices=sorted(EXPECTED_ORDER), help="di default tutti e tre")
    args = ap.parse_args()
    provenance.refuse_existing(args.out)
    t0 = time.time()
    report: dict = {"job_id": os.environ.get("SLURM_JOB_ID"), "nodo": platform.node(),
                    "codice": provenance.code_identity(ROOT), "scene": SCENES,
                    "offline": {v: os.environ.get(v) for v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}}
    ok_global = True
    try:
        import transformers

        report["versioni"] = {"python": platform.python_version(), "torch": torch.__version__,
                              "cuda": torch.version.cuda, "transformers": transformers.__version__}
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA non disponibile")
        device = torch.device("cuda", 0)
        props = torch.cuda.get_device_properties(device)
        report["gpu"] = {"nome": props.name, "memoria_byte": props.total_memory}
        report["tf32_globale"] = {"matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32}
        report["pesi"] = weights_report()
        for w in report["pesi"]:
            print(f"{'ok  ' if w['ok'] else 'NO  '}pesi {w['modello']}: sha256 {w['sha256'][:16]}…, blob "
                  f"{w['blob'][:16]}… ({w['secondi']} s)", flush=True)
        inputs = load_inputs(args.scene, args.ingressi)
        report["ingressi"] = [{k: v for k, v in inp.items() if k != "image"} for inp in inputs]
        inputs_ok = all(inp["sha256"] == inp["sha256_manifest"] for inp in inputs)
        print(f"{'ok  ' if inputs_ok else 'NO  '}PNG originali con lo sha256 del manifest del job 31850", flush=True)
        ok_global = all(w["ok"] for w in report["pesi"]) and inputs_ok
        report["encoder"] = {}
        if ok_global:
            for name in args.encoder or list(EXPECTED_ORDER):
                report["encoder"][name] = run_encoder(name, snapshots()[name], inputs, device)
    except Exception as exc:
        report["errore"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        ok_global = False
    report["esiti"] = {name: r["esito"] for name, r in report.get("encoder", {}).items()}
    report["esito"] = "conforme" if ok_global and report["esiti"] and all(
        e == "conforme" for e in report["esiti"].values()) else "non conforme"
    report["durata_s"] = round(time.time() - t0, 1)
    provenance.write_new_json(args.out, report)
    print(f"ESITO: {report['esito']} {report['esiti']} ({report['durata_s']} s) -> {args.out}", flush=True)
    return 0 if report["esito"] == "conforme" else 1


if __name__ == "__main__":
    sys.exit(main())
