#!/usr/bin/env python3
"""Confronto F1 fra livelli di SigLIP2 SO400M NaFlex: ultimo, penultimo e terzultimo blocco (docs/SCHEDA_PILOTA_1.md
§15). Pesi iniziali comuni ai tre rami e collaudo GPU mirato.

Rami (config/runs/f1-livello-1-<ramo>.json, formato limite-vl-f1/3; decisione di Davide del 2026-12-02):
- A, `ultimo`: vision_feature_block 26, il last_hidden_state attuale (uscita del blocco 26 dopo la post_layernorm);
- B, `penultimo`: vision_feature_block 25, l'uscita del blocco 25 (hidden_states[26] in Transformers 5.6.2);
- C, `terzultimo`: vision_feature_block 24, l'uscita del blocco 24 (hidden_states[25]).
B e C applicano una volta la stessa post_layernorm congelata. Stessa norm per patch, 2×2 e MLP 4608 → 2560 → 1280;
stesso mix (data/f1/zero-1, 57.676 esposizioni in 3.605 passi da 16, stesso ordine) e ricetta del run 31992 (NorMuon lr
0,012 sulle due matrici, AdamW su bias e delimitatori).

`inizializza --config C --confronta DIR31988 --out DIR` (CPU): una sola copia dei pesi iniziali, in sola lettura.
- Proiettore come nel trainer: modello_reale col seme della config su CPU (nn.Linear di torch), lo stesso percorso
  del job 31988 con la stessa config; il confronto col proiettore di quel job è informativo.
- Delimitatori estratti a caso: N(0, σ²) in float32 da un generatore CPU dedicato col seme SEME_DELIMITATORI, con σ la
  radice della media dei quadrati delle due righe originali di Violetto (<|vision_start|>, <|vision_end|>), quindi la
  scala dei delimitatori copiati nel 31992 con direzioni casuali. Nel job 31988 erano le righe di Violetto, benché la
  config li dicesse casuali: il record lo verifica sui tensori di quel file.
- vl_config.json col blocco nullo: pesi comuni ai rami, che il trainer carica con --parti-da senza il controllo del
  blocco, dopo sha256 e vl_config.
Record in DIR.json: sha256, impronta dei tensori, seme, σ (anche in esadecimale float32), RMS della tabella degli
embedding come contesto, coseni con le righe di Violetto, controlli.

`collaudo --ultimo CA --penultimo CB --terzultimo CC --dati Z --insiemi D --parti-da DIR --riferimento COMMIT --out OUT`
(GPU), sui lotti LOTTI_COLLAUDO del mix:
1. config uguali salvo vision_feature_block (26, 25 e 24), pesi iniziali con lo sha256 delle config, mix e ordine
   registrati: sha256 del manifest, dei file e del flusso, 57.676 esposizioni, 3.605 passi;
2. A riproduce il percorso attuale a parità di pesi: ingressi dell'encoder, feature, embedding del decoder, stati finali
   e loss uguali bit per bit a quelli di modeling.py del commit di riferimento (git show), in training e in
   valutazione, e stessa generazione su RIGHE_GENERAZIONE immagini dello sviluppo del pilota;
3. B e C leggono il loro blocco k: blocchi eseguiti 0..k per gruppo e nessun altro, ingresso del proiettore uguale a
   post_layernorm(hidden_states[k + 1]) dell'encoder intero e all'uscita catturata del blocco k dopo la stessa norm; A
   esegue 0..26 e il suo ingresso è post_layernorm(hidden_states[27]) = last_hidden_state; le feature di A, B e C sono
   diverse fra loro;
4. token immagine: stessi gruppi e stessi ingressi dell'encoder (pixel, maschera, griglie) nei tre rami, feature per
   immagine uguali ai token <|image_pad|> di ogni riga, embedding del decoder diversi da quelli di A solo nelle
   posizioni immagine, delimitatori uguali ai pesi iniziali;
5. pesi iniziali: adapter dei tre rami uguali fra loro e al file, delimitatori diversi dalle righe di Violetto; encoder
   e decoder congelati identici nei tre rami e nel riferimento;
6. ricarica: i checkpoint registrano il blocco, load_adapter e modello_reale rifiutano un blocco diverso, i checkpoint
   di B e C ricaricati con la loro config danno le stesse feature;
7. PASSI_TRAINER passi del trainer per ramo (addestra con max_passi), nell'ordine dei run: esito ok, congelati
   invariati, impronta iniziale uguale a quella del file, checkpoint col blocco della config, loss finite;
8. costo sulla stessa GPU (descrittivo): forward e backward dei tre rami sui lotti del collaudo, COSTO_BLOCCHI blocchi
   alternati di COSTO_PASSI passi nell'ordine dei run, mediana senza i primi COSTO_SCARTATI di ogni blocco, rapporto
   con A e memoria del passo.
Esce con 1 se un controllo fallisce. Solo in un job SLURM (slurm/f1_livello_prep_cpu.sbatch, f1_livello_collaudo.sbatch);
le funzioni dei confronti e il collaudo intero, con modelli piccoli, si provano su CPU in tests/test_f1_livello.py.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import statistics
import struct
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from limite_vl import provenance  # noqa: E402

NOME = "f1-livello-1"
SEME_DELIMITATORI = 1
BLOCCHI = {"ultimo": 26, "penultimo": 25, "terzultimo": 24}
RAMI = tuple(BLOCCHI)
NUOVI = ("penultimo", "terzultimo")  # i rami che leggono un blocco intermedio
LETTERE = {"ultimo": "A", "penultimo": "B", "terzultimo": "C"}
PROIETTORE_NASCOSTO = 2560
ESPOSIZIONI, PASSI = 57676, 3605
LOTTI_COLLAUDO = (0, 1802, 3604)
PASSI_TRAINER = 3
COSTO_BLOCCHI, COSTO_PASSI, COSTO_SCARTATI = 3, 10, 2
RIGHE_GENERAZIONE = 8
TENSORI = ("projector.fc1.bias", "projector.fc1.weight", "projector.fc2.bias", "projector.fc2.weight",
           "vision_token_embeds")
SEME_ORDINE = f"{NOME}/ordine-dei-run"


def ordine_dei_run() -> list[str]:
    """Ordine d'invio dei tre run, registrato prima: i rami in ordine crescente di sha256(SEME_ORDINE/<ramo>)."""
    return sorted(RAMI, key=lambda r: hashlib.sha256(f"{SEME_ORDINE}/{r}".encode()).hexdigest())


def chiavi_diverse(cfgs: dict[str, dict]) -> list[str]:
    """Chiavi con valori diversi in almeno due config (una chiave assente conta come None)."""
    keys = set().union(*cfgs.values())
    return sorted(k for k in keys if len({json.dumps(c.get(k), sort_keys=True) for c in cfgs.values()}) > 1)


# ---------------------------------------------------------------- delimitatori

def scala_righe(rows) -> float:
    """σ in float32: radice della media dei quadrati degli elementi."""
    import torch

    r = rows.detach().to(torch.float32)
    return float(torch.sqrt(torch.mean(r * r)))


def delimitatori_casuali(rows, seme: int = SEME_DELIMITATORI):
    """(delimitatori, σ): N(0, σ²) in float32 con la forma di rows, da un generatore CPU dedicato col seme dato; σ è
    scala_righe(rows), usata come float32."""
    import torch

    sigma = scala_righe(rows)
    g = torch.Generator(device="cpu").manual_seed(seme)
    z = torch.randn(tuple(rows.shape), generator=g, dtype=torch.float32)
    return z * torch.tensor(sigma, dtype=torch.float32), sigma


def esadecimale_float32(x: float) -> str:
    return struct.pack(">f", x).hex()


def cmd_inizializza(args) -> int:
    import torch
    from safetensors.torch import load_file

    import pilota1_addestramento as trainer
    from limite_vl.modeling import ADAPTER_CONFIG, ADAPTER_WEIGHTS, VISION_END_ID, VISION_START_ID

    t0 = time.time()
    record = args.out.parent / f"{args.out.name}.json"
    provenance.refuse_existing(args.out, record)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if "vision_feature_block" in cfg:
        raise ValueError("i pesi iniziali sono comuni ai rami: config senza vision_feature_block (quella del 31988)")
    model, _, info = trainer.modello_reale(cfg, torch.device("cpu"))
    embed = model.language_model.get_input_embeddings().weight.detach()
    rows = embed[[VISION_START_ID, VISION_END_ID]].float().clone()
    copiati_dal_modello = bool(torch.equal(model.vision_token_embeds.detach().float(), rows))
    delim, sigma = delimitatori_casuali(rows, SEME_DELIMITATORI)
    with torch.no_grad():
        model.vision_token_embeds.copy_(delim)
    model.save_adapter(str(args.out))
    path, vl_path = args.out / ADAPTER_WEIGHTS, args.out / ADAPTER_CONFIG
    model.set_trainable("f1")
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    imp_model = trainer.impronta_sintetica({n: hashlib.sha256(p.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
                                                              .numpy().tobytes()).hexdigest() for n, p in trainable})
    imp_file = trainer.impronta_file_adapter(path)
    saved = load_file(str(path))
    vl = json.loads(vl_path.read_text(encoding="utf-8"))
    again, sigma_again = delimitatori_casuali(rows, SEME_DELIMITATORI)
    d = saved["vision_token_embeds"].float()
    rms_tab = math.sqrt(sum(float((c.float() ** 2).sum()) for c in embed.split(8192)) / embed.numel())
    cos = torch.nn.functional.cosine_similarity(d, rows, dim=1).tolist()
    rms_drawn = scala_righe(d)
    for f in (path, vl_path):
        os.chmod(f, 0o444)
    controlli = {
        "tensori_attesi": sorted(saved) == sorted(TENSORI) and sorted(n for n, _ in trainable) == sorted(TENSORI),
        "impronta_file_uguale_al_modello": imp_file == imp_model,
        "delimitatori_estratti_non_righe_di_violetto": not torch.equal(d, rows) and float((d - rows).abs().max()) > 0,
        "delimitatori_riproducibili_da_seme_e_scala": bool(torch.equal(d, again)) and sigma_again == sigma,
        "scala_coerente": abs(rms_drawn / sigma - 1) < 0.1,
        "vl_config_blocco_nullo": "vision_feature_block" in vl and vl["vision_feature_block"] is None,
        "vl_config_coerente": (vl.get("projector_input_norm"), vl.get("vision_precision"), vl.get("projector_hidden"))
                              == (cfg["projector_input_norm"], cfg["vision_precision"], PROIETTORE_NASCOSTO),
        "il_modello_prima_copiava_le_righe_di_violetto": copiati_dal_modello,
    }
    confronto = None
    if args.confronta:
        old = load_file(str(args.confronta / ADAPTER_WEIGHTS))
        confronto = {
            "cartella": str(args.confronta), "adapter_sha256": provenance.sha256_file(args.confronta / ADAPTER_WEIGHTS),
            "proiettore_uguale": all(torch.equal(old[k], saved[k]) for k in TENSORI if k.startswith("projector.")),
            "delimitatori_31988_uguali_alle_righe_di_violetto": bool(torch.equal(old["vision_token_embeds"].float(), rows)),
            "delimitatori_diversi_da_quelli_del_31988": not torch.equal(old["vision_token_embeds"].float(), d)}
    res = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT),
           "versioni": {"torch": torch.__version__},
           "config": {"file": str(args.config), "sha256": provenance.sha256_file(args.config),
                      **{k: cfg[k] for k in ("seme", "encoder", "vision_precision", "projector_input_norm")}},
           "modello": info, "adapter_sha256": provenance.sha256_file(path), "vl_config_sha256": provenance.sha256_file(vl_path),
           "vl_config": vl, "impronta_tensori": imp_file, "impronta_modello": imp_model,
           "tensori": [{"nome": n, "forma": list(p.shape), "dtype": str(p.dtype), "norma_fro": float(p.detach().float().norm())}
                       for n, p in trainable],
           "delimitatori": {
               "regola": "N(0, σ²) float32, torch.Generator CPU dedicato, randn della forma [2, 1280]; σ = radice della "
                         "media dei quadrati delle righe originali di <|vision_start|> e <|vision_end|> di Violetto",
               "seme": SEME_DELIMITATORI, "sigma": sigma, "sigma_float32_hex": esadecimale_float32(sigma),
               "rms_righe_violetto_per_riga": [scala_righe(r) for r in rows],
               "rms_tabella_embedding": rms_tab, "rms_estratti": rms_drawn,
               "rms_estratti_per_riga": [scala_righe(r) for r in d], "norma_estratti_per_riga": d.norm(dim=1).tolist(),
               "norma_righe_violetto": rows.norm(dim=1).tolist(), "coseno_con_righe_violetto": cos},
           "controlli": controlli, "verifiche_informative": {"confronto_31988": confronto},
           "durata_s": round(time.time() - t0, 1)}
    res["esito"] = "conforme" if all(controlli.values()) else "non conforme"
    provenance.write_new_json(record, res)
    print(json.dumps({k: res[k] for k in ("adapter_sha256", "impronta_tensori", "delimitatori", "controlli")},
                     ensure_ascii=False))
    print(json.dumps(res["verifiche_informative"], ensure_ascii=False))
    print(f"ESITO: {res['esito']} ({res['durata_s']} s) -> {args.out}", flush=True)
    return 0 if res["esito"] == "conforme" else 1


# ---------------------------------------------------------------- funzioni dei confronti (provate su CPU)

def uguali(x, y) -> bool:
    import torch

    return tuple(x.shape) == tuple(y.shape) and x.dtype == y.dtype and bool(torch.equal(x, y))


def diff_max(x, y) -> float | None:
    if tuple(x.shape) != tuple(y.shape):
        return None
    return float((x.float() - y.float()).abs().max()) if x.numel() else 0.0


def passa(model, batch: dict, modo: str, blocco_cattura: int | None = None) -> dict:
    """Un forward senza gradiente, in training (encoder in eval, come il trainer) o in valutazione, con le catture su
    CPU: ingressi dell'encoder per gruppo, ingresso e uscita del proiettore per gruppo, blocchi eseguiti, uscita del
    blocco `blocco_cattura`, embedding del decoder dopo gli hook del modello, stati finali e loss."""
    import torch

    if modo == "train":
        model.train()
        model.vision.eval()
    elif modo == "eval":
        model.eval()
    else:
        raise ValueError(modo)
    cat: dict = {"ingressi": [], "proiettore_in": [], "proiettore_out": [], "blocchi": [], "uscite_blocco": []}

    def su_ingressi(module, args, kwargs):
        cat["ingressi"].append({k: v.detach().cpu().clone() for k, v in kwargs.items() if torch.is_tensor(v)})

    def su_proiettore(module, args, output):
        cat["proiettore_in"].append(args[0].detach().cpu().clone())
        cat["proiettore_out"].append(output.detach().cpu().clone())

    def su_embedding(module, args, output):
        cat["emb"] = output.detach().cpu().clone()

    def su_blocco(i):
        def hook(module, args, output):
            cat["blocchi"].append(i)
        return hook

    def su_uscita(module, args, output):
        cat["uscite_blocco"].append((output[0] if isinstance(output, tuple) else output).detach().cpu().clone())

    hooks = [model.vision.register_forward_pre_hook(su_ingressi, with_kwargs=True),
             model.projector.register_forward_hook(su_proiettore),
             model.language_model.get_input_embeddings().register_forward_hook(su_embedding)]
    layers = model.vision.encoder.layers
    hooks += [layer.register_forward_hook(su_blocco(i)) for i, layer in enumerate(layers)]
    if blocco_cattura is not None:
        hooks.append(layers[blocco_cattura].register_forward_hook(su_uscita))
    try:
        with torch.no_grad():
            out = model(**batch)
    finally:
        for h in hooks:
            h.remove()
    return {**cat, "loss": out.loss.detach().cpu().clone(), "stati": out.hidden_states.detach().cpu().clone()}


def confronto_percorso(rif: dict, nuovo: dict) -> dict:
    """Due forward dello stesso lotto (riferimento e ramo nuovo) uguali bit per bit in ogni cattura."""
    n = len(rif["proiettore_out"])
    out = {"stessi_gruppi": n == len(nuovo["proiettore_out"]) == len(rif["ingressi"]) == len(nuovo["ingressi"]),
           "ingressi_encoder": all(a.keys() == b.keys() and all(uguali(a[k], b[k]) for k in a)
                                   for a, b in zip(rif["ingressi"], nuovo["ingressi"])),
           "ingresso_proiettore": all(uguali(a, b) for a, b in zip(rif["proiettore_in"], nuovo["proiettore_in"])),
           "feature": all(uguali(a, b) for a, b in zip(rif["proiettore_out"], nuovo["proiettore_out"])),
           "embedding_decoder": uguali(rif["emb"], nuovo["emb"]), "stati_finali": uguali(rif["stati"], nuovo["stati"]),
           "loss": uguali(rif["loss"], nuovo["loss"]), "blocchi_eseguiti": rif["blocchi"] == nuovo["blocchi"]}
    out["ok"] = all(out.values())
    out["diff_max"] = {"feature": max((diff_max(a, b) or 0.0 for a, b in zip(rif["proiettore_out"], nuovo["proiettore_out"])),
                                      default=0.0),
                       "embedding_decoder": diff_max(rif["emb"], nuovo["emb"]),
                       "stati_finali": diff_max(rif["stati"], nuovo["stati"]),
                       "loss": [float(rif["loss"]), float(nuovo["loss"])]}
    return out


def encoder_intero(vision, ingressi: dict, tf32: bool = False):
    """L'encoder intero sugli ingressi catturati di un gruppo, con tutti gli hidden_states, alla precisione di
    encode_images (TF32 solo con vision_precision «tf32»)."""
    import torch

    device = next(vision.parameters()).device
    flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = tf32
    try:
        with torch.no_grad():
            return vision(**{k: v.to(device) for k, v in ingressi.items()}, output_hidden_states=True)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags


def controllo_blocco(model, run: dict, blocco: int) -> dict:
    """Il forward `run` del modello ha letto l'uscita del blocco `blocco`: blocchi eseguiti 0..blocco per gruppo e
    nessun altro; ingresso del proiettore uguale a post_layernorm(hidden_states[blocco + 1]) dell'encoder intero e, se
    catturata, a post_layernorm dell'uscita del blocco; l'ultimo hidden_state dopo la norm uguale a last_hidden_state;
    encoder di nuovo intero dopo il forward."""
    import torch

    from limite_vl.modeling import vision_blocks

    n = model.vision_blocks
    gruppi = len(run["ingressi"])
    tf32 = model.config.vision_precision == "tf32"
    norm = model.vision.post_layernorm
    dev = next(norm.parameters()).device
    hs_len, eq_hs, eq_last, eq_cat, rel = [], [], [], [], []
    for ingressi, x in zip(run["ingressi"], run["proiettore_in"]):
        ref = encoder_intero(model.vision, ingressi, tf32)
        hs = ref.hidden_states
        hs_len.append(len(hs) == n + 1)
        with torch.no_grad():
            atteso = norm(hs[blocco + 1]).cpu()
            eq_last.append(uguali(norm(hs[n]).cpu(), ref.last_hidden_state.cpu()))
        eq_hs.append(uguali(atteso, x))
        ultimo = ref.last_hidden_state.cpu()
        rel.append(float((x - ultimo).float().norm() / ultimo.float().norm()) if blocco != n - 1 else 0.0)
    for o, x in zip(run["uscite_blocco"], run["proiettore_in"]):
        with torch.no_grad():
            eq_cat.append(uguali(norm(o.to(dev)).cpu(), x))
    out = {"blocco": blocco, "blocchi_encoder": n, "gruppi": gruppi,
           "blocchi_eseguiti_solo_0_fino_al_livello": run["blocchi"] == list(range(blocco + 1)) * gruppi,
           "hidden_states_quanti_i_blocchi_piu_uno": all(hs_len),
           "ingresso_proiettore_uguale_post_layernorm_hidden_states": all(eq_hs),
           "post_layernorm_ultimo_hidden_state_uguale_last_hidden_state": all(eq_last),
           "encoder_intero_dopo_il_forward": vision_blocks(model.vision) == n}
    if run["uscite_blocco"]:
        out["ingresso_proiettore_uguale_post_layernorm_uscita_del_blocco"] = len(eq_cat) == gruppi and all(eq_cat)
    out["ok"] = all(v for k, v in out.items() if isinstance(v, bool))
    out["differenza_relativa_dall_ultimo"] = rel
    return out


def controllo_token(batch: dict, run_a: dict, run_b: dict, delimitatori, merge: int = 2) -> dict:
    """Stessi token immagine in due rami sullo stesso lotto: gruppi e ingressi dell'encoder uguali (pixel, maschera,
    griglie), feature per immagine pari ai token <|image_pad|> della sua riga, nello stesso numero nei due rami,
    patch valide della maschera pari alla griglia, embedding del decoder diversi solo nelle posizioni immagine,
    delimitatori uguali ai pesi iniziali in entrambi."""
    import torch

    from limite_vl.processing import IMAGE_PAD_ID, VISION_END_ID, VISION_START_ID

    ids = batch["input_ids"].cpu()
    img = ids == IMAGE_PAD_ID
    shapes = batch["spatial_shapes"].cpu().tolist()
    tok = [(r // merge) * (c // merge) for r, c in shapes]
    per_row = img.sum(1).tolist()
    rows = {k: [o.shape[0] for o in r["proiettore_out"]] for k, r in (("a", run_a), ("b", run_b))}
    maschere = all(int(g["pixel_attention_mask"][j].sum()) == int(g["spatial_shapes"][j, 0] * g["spatial_shapes"][j, 1])
                   for g in run_a["ingressi"] for j in range(g["spatial_shapes"].shape[0]))
    diff = (run_a["emb"] != run_b["emb"]).any(-1)
    start, end = ids == VISION_START_ID, ids == VISION_END_ID
    d = delimitatori.detach().cpu().to(run_a["emb"].dtype)
    delim = all(bool((r["emb"][start] == d[0]).all()) and bool((r["emb"][end] == d[1]).all()) for r in (run_a, run_b))
    out = {"stessi_gruppi_e_ingressi_encoder": len(run_a["ingressi"]) == len(run_b["ingressi"]) and all(
               a.keys() == b.keys() and all(uguali(a[k], b[k]) for k in a) for a, b in zip(run_a["ingressi"], run_b["ingressi"])),
           "stesse_forme_ingresso_proiettore": [tuple(x.shape) for x in run_a["proiettore_in"]]
                                               == [tuple(x.shape) for x in run_b["proiettore_in"]],
           "feature_per_gruppo_uguali_nei_due_rami": rows["a"] == rows["b"],
           "feature_pari_ai_token_immagine": sum(rows["a"]) == sum(rows["b"]) == int(img.sum()) == sum(tok),
           "token_immagine_per_riga_dalla_griglia": per_row == tok,
           "patch_valide_pari_alla_griglia": maschere,
           "un_delimitatore_per_riga": start.sum(1).tolist() == [1] * ids.shape[0] == end.sum(1).tolist(),
           "embedding_diversi_solo_nelle_posizioni_immagine": not bool((diff & ~img).any()),
           "delimitatori_uguali_ai_pesi_iniziali": delim}
    out["ok"] = all(out.values())
    out.update(token_immagine=int(img.sum()), posizioni_immagine_diverse=int((diff & img).sum()),
               quota_posizioni_immagine_diverse=float((diff & img).sum()) / max(1, int(img.sum())), immagini=len(tok))
    return out


def adapter_cpu(model) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.adapter_state_dict().items()}


def adapter_uguali(x: dict, y: dict) -> bool:
    return sorted(x) == sorted(y) and all(uguali(x[k], y[k]) for k in x)


def raises(fn, exc=Exception) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def costo_stessa_gpu(models: dict, lotti: list, device, blocchi: int = COSTO_BLOCCHI, passi: int = COSTO_PASSI,
                     scartati: int = COSTO_SCARTATI) -> dict:
    """Costo dei rami sullo stesso dispositivo: secondi per passo di forward e backward (senza dati né ottimizzatore) sui
    lotti reali dati, a blocchi alternati nell'ordine dei run; mediana senza i primi `scartati` passi di ogni blocco.
    Memoria del passo: picco durante il passo meno la memoria allocata prima (attivazioni e gradienti del ramo)."""
    import torch

    cuda = torch.device(device).type == "cuda"
    tempi: dict[str, list[float]] = {r: [] for r in models}
    memoria: dict[str, list[int]] = {r: [] for r in models}
    ordine = [r for r in ordine_dei_run() if r in models]
    for b in range(blocchi):
        for r in ordine:
            m = models[r]
            m.set_trainable("f1")
            m.train()
            m.vision.eval()
            for k in range(passi):
                batch = lotti[(b * passi + k) % len(lotti)]
                m.zero_grad(set_to_none=True)
                if cuda:
                    torch.cuda.synchronize(device)
                    base = torch.cuda.memory_allocated(device)
                    torch.cuda.reset_peak_memory_stats(device)
                t = time.perf_counter()
                m(**batch).loss.backward()
                if cuda:
                    torch.cuda.synchronize(device)
                dt = time.perf_counter() - t
                if k >= scartati:
                    tempi[r].append(dt)
                    if cuda:
                        memoria[r].append(torch.cuda.max_memory_allocated(device) - base)
            m.zero_grad(set_to_none=True)
    med = {r: statistics.median(v) for r, v in tempi.items()}
    return {"secondi_per_passo_mediana": med,
            "rapporto_con_ultimo": {r: med[r] / med["ultimo"] for r in med} if "ultimo" in med else None,
            "memoria_passo_gib_mediana": {r: (round(statistics.median(v) / 2 ** 30, 3) if v else None)
                                          for r, v in memoria.items()},
            "blocchi": blocchi, "passi_per_blocco": passi, "scartati_per_blocco": scartati, "ordine": ordine,
            "secondi": tempi,
            "nota": "forward e backward senza dati né ottimizzatore, sugli stessi lotti e sullo stesso dispositivo"}


def carica_riferimento(commit: str, out: Path):
    """modeling.py del commit di riferimento (git show), importato come limite_vl._modeling_riferimento; la copia letta
    resta in OUT con sha256 e blob."""
    def git(*cmd: str) -> bytes:
        return subprocess.run(["git", "-C", str(ROOT), *cmd], capture_output=True, check=True).stdout

    src = git("show", f"{commit}:src/limite_vl/modeling.py")
    path = out / "modeling_riferimento.py"
    path.write_bytes(src)
    name = "limite_vl._modeling_riferimento"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    info = {"commit": git("rev-parse", commit).decode().strip(),
            "blob": git("rev-parse", f"{commit}:src/limite_vl/modeling.py").decode().strip(),
            "sha256": hashlib.sha256(src).hexdigest(), "file": str(path),
            "senza_vision_feature_block": "vision_feature_block" not in src.decode()}
    return mod, info


# ---------------------------------------------------------------- collaudo GPU

def cmd_collaudo(args, device=None) -> int:
    """device: CUDA 0 nel job; un altro dispositivo solo nel collaudo finto dei test CPU."""
    import torch
    from safetensors.torch import load_file

    import pilota1_addestramento as trainer
    import pilota1_minibatch as mb
    from limite_vl import f1_dati
    from limite_vl import pilota1_dati as dati
    from limite_vl.modeling import ADAPTER_CONFIG, ADAPTER_WEIGHTS, VISION_END_ID, VISION_START_ID
    from limite_vl.processing import LimiteVLProcessor

    t0 = time.time()
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    device = torch.device("cuda", 0) if device is None else torch.device(device)
    cuda = device.type == "cuda"

    def svuota() -> None:
        if cuda:
            torch.cuda.empty_cache()

    res: dict = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT), "gpu": trainer.gpu(),
                 "versioni": {"torch": torch.__version__, "cuda": torch.version.cuda}, "dispositivo": str(device),
                 "lotti": list(LOTTI_COLLAUDO), "rami": dict(BLOCCHI), "ordine_dei_run": ordine_dei_run()}
    controlli: dict[str, bool] = {}
    try:
        files = {r: getattr(args, r) for r in RAMI}
        cfgs = {r: trainer.carica_config(f) for r, f in files.items()}
        res["config"] = {r: {"file": str(f), "sha256": provenance.sha256_file(f), "contenuto": cfgs[r]} for r, f in files.items()}
        controlli["config_uguali_salvo_blocco"] = chiavi_diverse(cfgs) == ["vision_feature_block"]
        controlli["config_formato_f1_3_blocchi_26_25_24"] = all(
            cfgs[r]["formato"] == trainer.FORMATO_F1_3 and cfgs[r]["vision_feature_block"] == b for r, b in BLOCCHI.items())
        cfg = cfgs["ultimo"]
        blocchi_encoder = trainer.BLOCCHI_ENCODER[cfg["encoder"]]

        # pesi iniziali e mix
        ini = {r: trainer.verifica_inizializzazione(c, args.parti_da) for r, c in cfgs.items()}
        record_path = args.parti_da.parent / f"{args.parti_da.name}.json"
        record_ini = json.loads(record_path.read_text(encoding="utf-8"))
        res["inizializzazione"] = {**ini["ultimo"], "record": str(record_path), "record_sha256": provenance.sha256_file(record_path),
                                   "record_esito": record_ini.get("esito"), "delimitatori": record_ini.get("delimitatori")}
        controlli["pesi_iniziali_conformi_e_uguali_alle_config"] = (
            record_ini.get("esito") == "conforme" and record_ini.get("adapter_sha256") == ini["ultimo"]["adapter_sha256"]
            and {ini[r]["impronta_tensori"] for r in RAMI} == {record_ini.get("impronta_tensori")})
        dati_f1 = f1_dati.verifica_file(args.dati, ["selezione.jsonl", "png/addestramento.tar"])
        scenes, counts = f1_dati.scene_selezione(args.dati / "selezione.jsonl")
        ordine = {r: f1_dati.verifica_ordine(args.dati, scenes, c) for r, c in cfgs.items()}
        batches = dati.lotti(dati.ordine(scenes, cfg["seme"], cfg["epoche"]), cfg["esempi_per_passo"])
        esposizioni = sum(len(b) for b in batches)
        res["mix"] = {"cartella": str(args.dati), "manifest_sha256": dati_f1["manifest_sha256"], "file": dati_f1["file"],
                      "job_preparazione": dati_f1["job_preparazione"], "conteggi": counts, "ordine": ordine["ultimo"],
                      "esposizioni": esposizioni, "passi": len(batches),
                      "sha256_flusso_completo": dati.sha256_bytes("\n".join(s for b in batches for s in b).encode())}
        controlli["mix_57676_esposizioni_in_3605_passi"] = (esposizioni, len(batches)) == (ESPOSIZIONI, PASSI)
        controlli["stesso_ordine_registrato_nei_tre_rami"] = all(ordine[r] == ordine["ultimo"] for r in RAMI)
        by_name = {s["scena"]: s for s in scenes}
        need = sorted({n for i in list(LOTTI_COLLAUDO) + list(range(PASSI_TRAINER)) for n in batches[i]})
        pngs = dati.carica_png(args.dati / "png/addestramento.tar", [by_name[n] for n in need])
        init_file = load_file(str(args.parti_da / ADAPTER_WEIGHTS))
        rows_dev, images_dev, _ = trainer.pacchetto_valutazione("pilota-sviluppo", args.dati, args.insiemi)
        rows_dev = rows_dev[:RIGHE_GENERAZIONE]

        # riferimento: modeling.py del commit precedente, stessi pesi
        ref_mod, res["riferimento"] = carica_riferimento(args.riferimento, args.out)
        snap = mb.snapshots()[cfg["encoder"]]
        torch.manual_seed(cfg["seme"])
        ref_cfg = ref_mod.VLConfig(decoder_path=str(mb.VIOLETTO), vision_path=str(snap),
                                   vision_precision=cfg["vision_precision"], projector_input_norm=cfg["projector_input_norm"])
        ref = ref_mod.LimiteVLForConditionalGeneration.from_pretrained(ref_cfg, dtype=torch.bfloat16, device=str(device),
                                                                       adapter_dir=str(args.parti_da))
        processor = LimiteVLProcessor.from_pretrained(str(mb.VIOLETTO), patch_order=ref.patch_order)

        def lotto(i: int) -> dict:
            examples = [dati.esempio(processor, pngs[n], by_name[n]["domanda"], by_name[n]["risposta"], cfg["contratto"])
                        for n in batches[i]]
            return {k: v.to(device) for k, v in trainer.collate(examples).items() if torch.is_tensor(v)}

        lotti = {i: lotto(i) for i in LOTTI_COLLAUDO}
        res["lotti_dettaglio"] = {str(i): {"esempi": len(batches[i]), "token": int(b["input_ids"].numel()),
                                           "token_immagine": int((b["input_ids"] == trainer.IMAGE_PAD_ID).sum()),
                                           "griglie": b["spatial_shapes"].tolist()} for i, b in lotti.items()}
        congelati = {"riferimento": {k: trainer.impronta_sintetica(trainer.impronta(m)) for k, m in
                                     (("vision", ref.vision), ("language_model", ref.language_model))}}
        run_ref = {(i, m): passa(ref, b, m) for i, b in lotti.items() for m in ("train", "eval")}
        testi_ref = [p["testo"] for p in trainer.predici(ref, processor, rows_dev, images_dev, cfg, device)]
        adapter_ref = adapter_cpu(ref)
        del ref
        svuota()

        # i tre rami, dal trainer
        models, infos = {}, {}
        for r in RAMI:
            models[r], _, infos[r] = trainer.modello_reale(cfgs[r], device, adapter=args.parti_da, controlla_blocco=False)
        res["modelli"] = infos
        A = models["ultimo"]
        sd = {r: adapter_cpu(m) for r, m in models.items()}
        violetto = A.language_model.get_input_embeddings().weight.detach()[[VISION_START_ID, VISION_END_ID]].float().cpu()
        controlli["pesi_iniziali_identici_nei_tre_rami"] = all(adapter_uguali(sd[r], sd["ultimo"]) for r in RAMI)
        controlli["pesi_iniziali_uguali_al_file"] = all(adapter_uguali(sd[r], init_file) for r in RAMI)
        controlli["pesi_iniziali_uguali_al_riferimento"] = adapter_uguali(adapter_ref, init_file)
        controlli["delimitatori_diversi_dalle_righe_di_violetto"] = all(
            not torch.equal(sd[r]["vision_token_embeds"].float(), violetto) for r in RAMI)
        for r, m in models.items():
            congelati[r] = {k: trainer.impronta_sintetica(trainer.impronta(x)) for k, x in
                            (("vision", m.vision), ("language_model", m.language_model))}
        res["impronta_congelati"] = congelati
        controlli["congelati_identici_nei_tre_rami_e_nel_riferimento"] = all(congelati[r] == congelati["riferimento"] for r in RAMI)
        controlli["blocchi_dei_modelli"] = (
            all(models[r].config.vision_feature_block == b and models[r].vision_blocks == blocchi_encoder
                for r, b in BLOCCHI.items())
            and A.feature_block() is None and all(models[r].feature_block() == BLOCCHI[r] for r in NUOVI))

        # forward sui lotti reali
        percorso, blocco, token, distinti = {}, {}, {}, {}
        for (i, m), rr in run_ref.items():
            key = f"{i}-{m}"
            runs = {r: passa(models[r], lotti[i], m, blocco_cattura=BLOCCHI[r] if r in NUOVI else None) for r in RAMI}
            percorso[key] = confronto_percorso(rr, runs["ultimo"])
            blocco[key] = {r: controllo_blocco(models[r], runs[r], BLOCCHI[r]) for r in RAMI}
            token[key] = {r: controllo_token(lotti[i], runs["ultimo"], runs[r], sd["ultimo"]["vision_token_embeds"])
                          for r in NUOVI}
            token[key]["loss"] = {r: float(runs[r]["loss"]) for r in RAMI}
            distinti[key] = not all(uguali(x, y) for x, y in
                                    zip(runs["penultimo"]["proiettore_in"], runs["terzultimo"]["proiettore_in"]))
            del runs
        res.update(percorso_A_contro_riferimento=percorso, lettura_del_blocco=blocco, token_immagine=token,
                   feature_di_B_diverse_da_C=distinti)
        controlli["A_riproduce_il_percorso_del_riferimento"] = all(v["ok"] for v in percorso.values())
        for r in RAMI:
            controlli[f"{LETTERE[r]}_legge_il_blocco_{BLOCCHI[r]}"] = all(v[r]["ok"] for v in blocco.values())
        controlli["token_immagine_uguali_nei_tre_rami"] = all(v[r]["ok"] for v in token.values() for r in NUOVI)
        controlli["feature_di_B_e_C_diverse_da_A"] = all(
            min(v[r]["differenza_relativa_dall_ultimo"]) > 0 for v in blocco.values() for r in NUOVI)
        controlli["feature_di_B_diverse_da_C"] = all(distinti.values())
        testi = {r: [p["testo"] for p in trainer.predici(m, processor, rows_dev, images_dev, cfg, device)]
                 for r, m in models.items()}
        res["generazione"] = {"id": [x["id"] for x in rows_dev], "riferimento": testi_ref, **testi}
        controlli["generazione_di_A_uguale_al_riferimento"] = testi["ultimo"] == testi_ref

        # ricarica: il blocco segue il checkpoint
        ric = args.out / "ricarica"
        dirs = {r: ric / r for r in RAMI}
        for r, m in models.items():
            m.save_adapter(str(dirs[r]))
        blocchi_salvati = {r: json.loads((dirs[r] / ADAPTER_CONFIG).read_text(encoding="utf-8")).get("vision_feature_block")
                           for r in RAMI}
        controlli["checkpoint_registrano_il_blocco"] = blocchi_salvati == BLOCCHI
        rifiuti = {f"{r}_rifiuta_checkpoint_di_{s}": raises(lambda r=r, s=s: models[r].load_adapter(str(dirs[s])), ValueError)
                   for r in RAMI for s in RAMI if s != r}
        rifiuti.update({f"{r}_rifiuta_i_pesi_iniziali_senza_esenzione":
                        raises(lambda r=r: models[r].load_adapter(str(args.parti_da)), ValueError) for r in NUOVI})
        rifiuti["ultimo_accetta_i_pesi_iniziali"] = not raises(lambda: A.load_adapter(str(args.parti_da)))
        rifiuti["ciascuno_accetta_il_proprio"] = all(not raises(lambda r=r: models[r].load_adapter(str(dirs[r]))) for r in RAMI)
        for r, s in (("ultimo", "penultimo"), ("penultimo", "terzultimo"), ("terzultimo", "ultimo")):
            rifiuti[f"modello_reale_rifiuta_config_{r}_con_checkpoint_{s}"] = raises(
                lambda r=r, s=s: trainer.modello_reale(cfgs[r], device, adapter=dirs[s]), ValueError)
            svuota()
        i0 = LOTTI_COLLAUDO[0]
        ricarica = {}
        for r in NUOVI:
            R, _, info_r = trainer.modello_reale(cfgs[r], device, adapter=dirs[r])
            conf = confronto_percorso(passa(models[r], lotti[i0], "train"), passa(R, lotti[i0], "train"))
            ricarica[r] = {"confronto": conf, "modello": info_r["blocco_encoder"]}
            rifiuti[f"checkpoint_di_{r}_ricaricato_con_la_sua_config_uguale"] = (
                conf["ok"] and R.config.vision_feature_block == BLOCCHI[r])
            del R
            svuota()
        res["ricarica"] = {"blocchi_salvati": blocchi_salvati, "controlli": rifiuti, "confronti": ricarica}
        controlli["ricarica_rispetta_il_blocco"] = all(rifiuti.values())

        # PASSI_TRAINER passi del trainer per ramo, nell'ordine dei run
        trainer_out = {}
        for r in ordine_dei_run():
            run_dir = args.out / "trainer" / r
            run_dir.mkdir(parents=True)
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            out = trainer.addestra(models[r], processor, scenes, pngs, cfgs[r], run_dir, device, max_passi=PASSI_TRAINER,
                                   log=lambda x: print(x, flush=True))
            ck = trainer.ultimo_checkpoint(run_dir)
            vl = json.loads((ck / ADAPTER_CONFIG).read_text(encoding="utf-8"))
            passi = dati.leggi_jsonl(run_dir / "passi.jsonl")
            trained = adapter_cpu(models[r])
            ok_load = not raises(lambda r=r, ck=ck: models[r].load_adapter(str(ck)))
            trainer_out[r] = {
                "ok": out["ok"], "congelati_identici": out["congelati_identici"],
                "impronta_iniziale_uguale_al_file": out["impronta_addestrabili_iniziale"] == ini[r]["impronta_tensori"],
                "checkpoint": str(ck), "blocco_nel_checkpoint": vl.get("vision_feature_block"),
                "ricaricato": ok_load and adapter_uguali(adapter_cpu(models[r]), trained),
                "loss": [p["loss"] for p in passi], "secondi": [p["secondi"] for p in passi],
                "memoria_picco_gib": round(max(p.get("memoria_picco_byte", 0) for p in passi) / 2 ** 30, 2),
                "gruppi": out["gruppi"]}
        res["trainer"] = trainer_out
        res["nota_memoria"] = "picchi del trainer con i tre modelli caricati: non confrontabili coi run"
        res["costo_stessa_gpu"] = costo_stessa_gpu(models, [lotti[i] for i in LOTTI_COLLAUDO], device)
        controlli["trainer_tre_passi_conformi"] = len(trainer_out) == len(RAMI) and all(
            t["ok"] and all(t["congelati_identici"].values()) and t["impronta_iniziale_uguale_al_file"] and t["ricaricato"]
            and t["blocco_nel_checkpoint"] == BLOCCHI[r] and all(math.isfinite(x) for x in t["loss"])
            for r, t in trainer_out.items())
    except Exception as exc:
        res["errore"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    res["controlli"] = controlli
    res["durata_s"] = round(time.time() - t0, 1)
    res["esito"] = "conforme" if controlli and all(controlli.values()) and "errore" not in res else "non conforme"
    provenance.write_new_json(args.out / "collaudo.json", res)
    print(json.dumps({"controlli": controlli, "errore": res.get("errore")}, ensure_ascii=False, indent=1))
    print(f"ESITO: {res['esito']} ({res['durata_s']} s) -> {args.out / 'collaudo.json'}", flush=True)
    return 0 if res["esito"] == "conforme" else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inizializza")
    p.add_argument("--config", type=Path, required=True, help="config/runs/f1-proiettore-1-siglip2.json (come nel 31988)")
    p.add_argument("--confronta", type=Path, help="outputs/f1-zero-1/iniziale (job 31988), confronto informativo")
    p.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("collaudo")
    c.add_argument("--ultimo", type=Path, required=True)
    c.add_argument("--penultimo", type=Path, required=True)
    c.add_argument("--terzultimo", type=Path, required=True)
    c.add_argument("--dati", type=Path, required=True, help="data/f1/zero-1")
    c.add_argument("--insiemi", type=Path, required=True, help="data/pilota-1/insiemi-1")
    c.add_argument("--parti-da", type=Path, required=True)
    c.add_argument("--riferimento", required=True, help="commit di modeling.py prima del confronto fra livelli")
    c.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("f1_livello.py va eseguito in un job SLURM")
    if args.cmd == "inizializza":
        return cmd_inizializza(args)
    import torch

    if not torch.cuda.is_available():
        sys.exit("CUDA non disponibile")
    return cmd_collaudo(args)


if __name__ == "__main__":
    sys.exit(main())
