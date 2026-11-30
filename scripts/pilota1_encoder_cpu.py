#!/usr/bin/env python3
"""Verifica su CPU degli ingressi dei tre encoder del primo pilota: SigLIP2 so400m NaFlex (riferimento), Kanana-2 medium e
Kanana-2 tiny, con lo stesso Violetto. Nessun peso: bastano codice e configurazioni. Per la prova dell'ordine dentro gli
encoder si usano pesi casuali con seme fisso.

1. Snapshot fissati nella cache HF: SigLIP2 cc24074f (config.json, preprocessor_config.json), Kanana-2 medium f97bf1d1 e
   tiny df5f3b77 (i file del gruppo pilota1-encoder). Per ogni file il gitsha1 è uguale al nome del blob a cui punta lo
   snapshot (l'oid git del manifest); il codice di Kanana passa da kanana_code.verify.
2. Ingressi delle 60 scene di --scene (job 31850) con due politiche:
   - nativa: l'immagine com'è (lati multipli di 32, da 448 a 640 px) con il budget di patch esatto;
   - 448: lato lungo a 448 px con le proporzioni (Pillow, bicubico, mai ingrandire), poi bianco a destra e in basso fino
     al multiplo di 32.
   Per immagine: dimensioni originali, dopo la politica e dopo il processore, ridimensionamento o padding del
   processore, griglia, patch e token dopo il raggruppamento 2x2. Il percorso del progetto (processing.image_to_patches,
   poi modeling.kanana_patches per Kanana) si confronta coi processori ufficiali: Siglip2ImageProcessor col
   preprocessor_config.json fissato e max_num_patches uguale alle patch dell'immagine; Kanana2VisionEncoderImageProcessor
   di medium e di tiny, che devono dare tensori identici.
3. Ordine delle patch fino al proiettore, con PackedCollator e LimiteVLForConditionalGeneration.encode_images:
   - immagini a patch numerate (22x30, 20x28, 12x20 patch) e un encoder finto che restituisce il numero di ogni patch; il
     proiettore ha pesi che copiano i 4 numeri del token, confrontati coi gruppi 2x2 attesi dalle coordinate;
   - tabelle di posizione degli encoder: quelle di Kanana (image_position_tables) e il ridimensionamento delle posizioni
     di SigLIP2, confrontati con le coordinate delle patch;
   - perturbazione di una patch alla volta con i tre encoder veri a pesi casuali: deve cambiare di più il token del suo
     blocco;
   - ricostruzione di una scena dai token del proiettore, e controlli negativi con l'ordine sbagliato (stesse forme).
4. Leggibilità sui pixel che vede l'encoder: misure in pixel per scena e affiancamenti 1:1 (nativa | 448) dei casi
   scelti: coordinate negative, associazione fra punto e lettera, tacche piccole, quasi contatto di intersections-08-b,
   incrocio poco inclinato di intersections-03-b.

Scrive in --out, che non deve esistere: ingressi.tsv, processori.json, ordine.json, leggibilita.json, riepilogo.json,
ordine_ricostruzione.png, affiancamenti/*.png. Esce con 1 se un controllo fallisce. Solo in un job CPU
(slurm/pilota1_encoder_cpu.sbatch) o sul portatile, mai sul frontend.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import platform
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from limite_vl import kanana_code, modeling, pilota1, processing, provenance  # noqa: E402
from limite_vl.collator import PackedCollator  # noqa: E402
from limite_vl.processing import IGNORE, IMAGE_PAD_ID, MERGE, PATCH_SIZE, UNIT, Example  # noqa: E402

SIGLIP_REPO = "google/siglip2-so400m-patch16-naflex"
SIGLIP_REVISION = "cc24074f717b612951c2dead130904ab9b65a81e"
SIGLIP_FILES = ("config.json", "preprocessor_config.json")
KANANA = {"medium": "kakaocorp/kanana-2-vision-encoder-medium", "tiny": "kakaocorp/kanana-2-vision-encoder-tiny"}
KANANA_FILES = ("config.json", "configuration_kanana2_ve.py", "image_processing_kanana2_ve.py",
                "modeling_kanana2_ve.py", "preprocessor_config.json", "LICENSE", "README.md")
LONG_SIDE = 448
POLICIES = ("nativa", "448")
SEED = 0
ID_BASE = 1000  # numeri delle patch nella zona lineare della GELU del proiettore
GRIDS = ((22, 30), (20, 28), (12, 20))  # righe x colonne di patch delle immagini numerate
PROBES = ((0, 0), (0, 29), (21, 0), (21, 29), (10, 15), (5, 22), (16, 7), (13, 26))
TOL = 1e-6  # differenza massima ammessa fra valori normalizzati (arrotondamenti di (x/255-0.5)/0.5)
FAILS: list[str] = []


def check(name: str, cond, detail="") -> bool:
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""), flush=True)
    if not cond:
        FAILS.append(name)
    return bool(cond)


# ---------------------------------------------------------------- snapshot e file

def hf_snapshot(repo: str, revision: str) -> Path:
    return Path(os.environ["HF_HOME"]) / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / revision


def gitsha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def snapshot_report(repo: str, revision: str, names) -> dict:
    """Per ogni file dello snapshot: il link punta al blob che ha per nome il gitsha1 del contenuto (file piccoli di
    Hugging Face, hash del manifest del kit)."""
    snap = hf_snapshot(repo, revision)
    files = []
    for name in names:
        path = snap / name
        data = path.read_bytes()
        blob = Path(os.readlink(path)).name if path.is_symlink() else None
        digest = gitsha1(data)
        files.append({"file": name, "byte": len(data), "gitsha1": digest, "sha256": hashlib.sha256(data).hexdigest(),
                      "blob": blob, "ok": blob == digest})
    return {"repo": repo, "revisione": revision, "snapshot": str(snap), "file": files}


# ---------------------------------------------------------------- politiche e pixel

def apply_policy(image: Image.Image, policy: str) -> tuple[Image.Image, dict]:
    """Immagine data ai processori e passi fatti prima: nessuno per "nativa" (lati già multipli di 32); per "448" lato
    lungo a 448 px con le proporzioni (bicubico di Pillow, mai ingrandire), poi bianco a destra e in basso fino al
    multiplo di 32 successivo."""
    w, h = image.size
    if policy == "nativa":
        if w % UNIT or h % UNIT:
            raise ValueError(f"{w}x{h}: la politica nativa vuole lati multipli di {UNIT}")
        return image, {"scala": 1.0, "ridimensionata": [w, h], "padding": [0, 0], "finale": [w, h]}
    scale = min(1.0, LONG_SIDE / max(w, h))
    rw, rh = round(w * scale), round(h * scale)
    resized = image if (rw, rh) == (w, h) else image.resize((rw, rh), Image.Resampling.BICUBIC)
    fw, fh = math.ceil(rw / UNIT) * UNIT, math.ceil(rh / UNIT) * UNIT
    final = Image.new("RGB", (fw, fh), (255, 255, 255))
    final.paste(resized, (0, 0))
    return final, {"scala": round(scale, 6), "ridimensionata": [rw, rh], "padding": [fw - rw, fh - rh],
                   "finale": [fw, fh]}


def rows_to_image(patches: np.ndarray, grid) -> np.ndarray:
    rows, cols = grid
    x = patches.reshape(rows, cols, PATCH_SIZE, PATCH_SIZE, 3)
    return x.transpose(0, 2, 1, 3, 4).reshape(rows * PATCH_SIZE, cols * PATCH_SIZE, 3)


def blocks_to_image(patches: np.ndarray, grid) -> np.ndarray:
    rows, cols = grid
    x = patches.reshape(rows // MERGE, cols // MERGE, MERGE, MERGE, PATCH_SIZE, PATCH_SIZE, 3)
    return x.transpose(0, 2, 4, 1, 3, 5, 6).reshape(rows * PATCH_SIZE, cols * PATCH_SIZE, 3)


def normalized(patches_u8: np.ndarray) -> torch.Tensor:
    """Come LimiteVLForConditionalGeneration._encode_groups: (x/255 - 0.5) / 0.5 in float32."""
    return (torch.from_numpy(patches_u8).float() / 255.0 - modeling.PIXEL_MEAN) / modeling.PIXEL_STD


def to_uint8(values: torch.Tensor) -> np.ndarray:
    return torch.round(values * 127.5 + 127.5).clamp(0, 255).to(torch.uint8).numpy()


def kanana_to_uint8(pixel_values: torch.Tensor, temporal: int) -> tuple[np.ndarray, bool]:
    """(n, 3·T·16·16) normalizzate del processore di Kanana -> uint8 (n, 16·16·3) e se i T fotogrammi sono uguali."""
    x = pixel_values.reshape(-1, 3, temporal, PATCH_SIZE, PATCH_SIZE)
    same = all(torch.equal(x[:, :, 0], x[:, :, t]) for t in range(1, temporal))
    return to_uint8(x[:, :, 0].permute(0, 2, 3, 1)).reshape(len(x), -1), same


# ---------------------------------------------------------------- 2. ingressi

def inputs_table(scene_dir: Path, manifest: dict, sig_snap: Path, kan_snaps: dict) -> tuple[list[dict], dict]:
    from transformers import Siglip2ImageProcessor

    sig_proc = Siglip2ImageProcessor.from_pretrained(str(sig_snap), local_files_only=True)
    kan_proc = {name: kanana_code.image_processor(path) for name, path in kan_snaps.items()}
    temporal = kan_proc["medium"].temporal_patch_size
    rows, extra = [], {"siglip2_default": {}, "kanana_senza_padding": []}
    for pair in manifest["coppie"]:
        for var in pair["varianti"]:
            original = Image.open(scene_dir / var["png"]["file"]).convert("RGB")
            for policy in POLICIES:
                image, steps = apply_policy(original, policy)
                fw, fh = image.size
                pixels = np.asarray(image)
                n = processing.exact_patches(fh, fw)
                p_rows, grid = processing.image_to_patches(image, n, "rows")
                p_blocks, grid_b = processing.image_to_patches(image, n, "blocks")
                sig = sig_proc(images=[image], max_num_patches=n, return_tensors="pt")
                valid = int(sig["pixel_attention_mask"][0].sum())
                sig_grid = tuple(sig["spatial_shapes"][0].tolist())
                sig_vals = sig["pixel_values"][0, :valid]
                kan = {name: proc.preprocess(image, return_tensors="pt") for name, proc in kan_proc.items()}
                kan_grid = tuple(kan["medium"]["image_grid_thw"][0].tolist())
                kan_u8, frames_same = kanana_to_uint8(kan["medium"]["pixel_values"], temporal)
                ours_k = modeling.kanana_patches(normalized(p_blocks), temporal)
                rows.append({
                    "scena": var["scena"], "compito": pair["compito"], "politica": policy,
                    "orig_w": original.width, "orig_h": original.height, "scala": steps["scala"],
                    "ridim_w": steps["ridimensionata"][0], "ridim_h": steps["ridimensionata"][1],
                    "pad_destra": steps["padding"][0], "pad_sotto": steps["padding"][1], "finale_w": fw, "finale_h": fh,
                    "siglip2_w": sig_grid[1] * PATCH_SIZE, "siglip2_h": sig_grid[0] * PATCH_SIZE,
                    "siglip2_ridimensiona": not np.array_equal(rows_to_image(to_uint8(sig_vals), sig_grid), pixels),
                    "siglip2_patch_padding": int(sig["pixel_values"].shape[1]) - valid,
                    "kanana_w": kan_grid[2] * PATCH_SIZE, "kanana_h": kan_grid[1] * PATCH_SIZE,
                    "kanana_ridimensiona": not np.array_equal(blocks_to_image(kan_u8, kan_grid[1:]), pixels),
                    "kanana_patch_padding": 0,
                    "righe": grid[0], "colonne": grid[1], "patch": n, "token": processing.image_tokens(grid),
                    "griglie_uguali": grid == grid_b == sig_grid == kan_grid[1:] and kan_grid[0] == 1 and valid == n,
                    "progetto_uguale_pixel": bool(np.array_equal(rows_to_image(p_rows, grid), pixels)
                                                  and np.array_equal(blocks_to_image(p_blocks, grid), pixels)),
                    "siglip2_diff_ufficiale": float((sig_vals - normalized(p_rows)).abs().max()),
                    "kanana_diff_ufficiale": float((kan["medium"]["pixel_values"] - ours_k).abs().max()),
                    "kanana_tiny_uguale_medium": all(torch.equal(kan["medium"][k], kan["tiny"][k])
                                                     for k in ("pixel_values", "image_grid_thw")),
                    "kanana_fotogrammi_uguali": frames_same,
                })
                if policy == "nativa":  # che cosa farebbe la configurazione fissata di SigLIP2 (max_num_patches 256)
                    default = sig_proc(images=[image], return_tensors="pt")
                    g = default["spatial_shapes"][0].tolist()
                    extra["siglip2_default"][var["scena"]] = {"griglia": g, "token_2x2": (g[0] // 2) * (g[1] // 2),
                                                             "lati_px": [g[1] * PATCH_SIZE, g[0] * PATCH_SIZE]}
                else:  # che cosa farebbe il processore di Kanana con l'immagine proporzionale senza il nostro bianco
                    rw, rh = steps["ridimensionata"]
                    mod = sys.modules[f"{kanana_code.PACKAGE}.image_processing_kanana2_ve"]
                    kh, kw = mod.fit_to_patch_grid(rh, rw, UNIT, kan_proc["medium"].min_pixels,
                                                   kan_proc["medium"].max_pixels)
                    extra["kanana_senza_padding"].append({"scena": var["scena"], "proporzionale": [rw, rh],
                                                          "kanana": [kw, kh],
                                                          "deformazione": round(max(abs(kw / rw - 1), abs(kh / rh - 1)), 4)})
    return rows, extra


def token_summary(rows: list[dict]) -> dict:
    out = {}
    for policy in POLICIES:
        sel = [r for r in rows if r["politica"] == policy]
        by_task = {}
        for task in ("quadrant", "coords", "intersections"):
            t = [r["token"] for r in sel if r["compito"] == task]
            by_task[task] = {"min": min(t), "media": round(sum(t) / len(t), 1), "max": max(t)}
        tokens = [r["token"] for r in sel]
        out[policy] = {"immagini": len(sel), "token_min": min(tokens), "token_media": round(sum(tokens) / len(tokens), 1),
                       "token_max": max(tokens), "token_totali": sum(tokens),
                       "patch_max": max(r["patch"] for r in sel), "per_compito": by_task}
    out["rapporto_448_su_nativa"] = round(out["448"]["token_totali"] / out["nativa"]["token_totali"], 3)
    return out


# ---------------------------------------------------------------- 3. ordine delle patch

def numbered_image(rows: int, cols: int, offset: int = 0) -> Image.Image:
    """Patch (r, c) piena di rosso e verde = numero offset + r·cols + c (rosso il byte basso); il blu è la posizione del
    pixel nella patch, y·16 + x."""
    ids = offset + np.arange(rows * cols).reshape(rows, cols)
    a = np.zeros((rows * PATCH_SIZE, cols * PATCH_SIZE, 3), np.uint8)
    a[..., 0] = np.kron(ids % 256, np.ones((PATCH_SIZE, PATCH_SIZE), np.int64))
    a[..., 1] = np.kron(ids // 256, np.ones((PATCH_SIZE, PATCH_SIZE), np.int64))
    a[..., 2] = np.tile(np.arange(PATCH_SIZE * PATCH_SIZE).reshape(PATCH_SIZE, PATCH_SIZE), (rows, cols))
    return Image.fromarray(a)


def ids_of(patches_u8: np.ndarray) -> np.ndarray:
    """Numeri delle patch uint8 (n, 16·16·3) di numbered_image."""
    return patches_u8[:, 0].astype(np.int64) + 256 * patches_u8[:, 1].astype(np.int64)


def expected_ids(rows: int, cols: int, order: str, offset: int = 0) -> np.ndarray:
    ids = offset + np.arange(rows * cols).reshape(rows, cols)
    if order == "rows":
        return ids.reshape(-1)
    return ids.reshape(rows // MERGE, MERGE, cols // MERGE, MERGE).transpose(0, 2, 1, 3).reshape(-1)


def expected_groups(rows: int, cols: int, offset: int = 0) -> np.ndarray:
    """(token, 4): per ogni token, riga per riga sulla griglia dei blocchi, le patch del blocco riga per riga."""
    return expected_ids(rows, cols, "blocks", offset).reshape(-1, MERGE * MERGE)


class StubLM(torch.nn.Module):
    """Decoder finto: encode_images usa solo la larghezza degli embedding."""

    def __init__(self, hidden: int = 1280):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden)
        self.embed = torch.nn.Embedding(1, 1)

    def get_input_embeddings(self):
        return self.embed


class IdVision(torch.nn.Module):
    """Encoder finto che conserva l'ordine delle patch come un ViT. mode="id": restituisce il numero di ogni patch
    (numbered_image); mode="pixel": restituisce i pixel della patch (16·16·3, canali in fondo). Legge l'ingresso nel
    formato che riceve l'encoder vero: SigLIP2 (pixel_values, pixel_attention_mask, spatial_shapes) o Kanana-2
    (pixel_values in formato canali-fotogrammi-righe-colonne, grid_thw)."""

    def __init__(self, model_type: str, mode: str = "id"):
        super().__init__()
        self.mode = mode
        hidden = 1 if mode == "id" else PATCH_SIZE * PATCH_SIZE * 3
        self.config = SimpleNamespace(model_type=model_type, hidden_size=hidden, temporal_patch_size=2)
        self.anchor = torch.nn.Parameter(torch.zeros(1), requires_grad=False)  # dtype per encode_images

    def forward(self, pixel_values, pixel_attention_mask=None, spatial_shapes=None, grid_thw=None):
        x = pixel_values.float()
        if grid_thw is not None:  # Kanana-2: (..., 3, T, 16, 16) -> primo fotogramma, canali in fondo
            b, p, _ = x.shape
            x = x.view(b, p, 3, self.config.temporal_patch_size, PATCH_SIZE, PATCH_SIZE)[:, :, :, 0]
            x = x.permute(0, 1, 3, 4, 2).reshape(b, p, -1)
        u8 = torch.round(x * 127.5 + 127.5)
        if self.mode == "id":
            feats = (u8[..., 0] + 256 * u8[..., 1] + ID_BASE).unsqueeze(-1)
        else:
            feats = u8
        return SimpleNamespace(last_hidden_state=feats)


def vl_model(vision, vision_path: str = "-") -> modeling.LimiteVLForConditionalGeneration:
    config = modeling.VLConfig(decoder_path="-", vision_path=vision_path, vision_token_rows=False,
                               image_value_embeds="token", vision_precision="fp32")
    torch.manual_seed(SEED)
    return modeling.LimiteVLForConditionalGeneration(config, StubLM(), vision).eval()


def copy_projector(model) -> None:
    """Pesi del proiettore che copiano i 4 numeri del token nelle prime 4 uscite (GELU lineare sopra ID_BASE)."""
    p = model.projector
    with torch.no_grad():
        p.fc1.weight.zero_()
        p.fc1.bias.zero_()
        p.fc2.weight.zero_()
        p.fc2.bias.zero_()
        k = p.fc1.in_features
        p.fc1.weight[:k, :k] = torch.eye(k)
        p.fc2.weight[:k, :k] = torch.eye(k)


def batch_of(images: list[Image.Image], order: str) -> dict:
    """Esempi fatti solo di token immagine, poi PackedCollator: gli stessi tensori del training."""
    examples = []
    for image in images:
        p, g = processing.image_to_patches(image, processing.exact_patches(image.height, image.width), order)
        n = processing.image_tokens(g)
        examples.append(Example(np.full(n, IMAGE_PAD_ID, np.int32), np.full(n, IGNORE, np.int32), [p], [g]))
    return PackedCollator(sum(len(e) for e in examples))([examples])


def encode(model, batch, max_group_patches=32768) -> torch.Tensor:
    with torch.no_grad():
        return model.encode_images(batch["pixel_values"], batch["pixel_attention_mask"], batch["spatial_shapes"],
                                   max_group_patches=max_group_patches)


def spread(groups: np.ndarray, cols: int, offset: int) -> int:
    """Distanza massima (in patch, Chebyshev) fra le patch di uno stesso token."""
    r, c = (groups - offset) // cols, (groups - offset) % cols
    return int(max((r.max(1) - r.min(1)).max(), (c.max(1) - c.min(1)).max()))


def order_id_tests() -> dict:
    """Numeri delle patch dal processore all'uscita di encode_images, nei due ordini e coi due tipi di encoder."""
    out = {}
    images = [numbered_image(r, c, 10000 * i) for i, (r, c) in enumerate(GRIDS)]
    expected = np.concatenate([expected_groups(r, c, 10000 * i) for i, (r, c) in enumerate(GRIDS)]) + ID_BASE
    for family, model_type, order in (("siglip2", "siglip2_vision_model", "rows"),
                                      ("kanana", kanana_code.MODEL_TYPE, "blocks")):
        model = vl_model(IdVision(model_type))
        copy_projector(model)
        res = {"ordine_encoder": model.patch_order, "ordine_proiettore": model.projector.order}
        # processore: numeri nell'ordine atteso, pixel della patch riga per riga
        p, g = processing.image_to_patches(images[0], processing.exact_patches(images[0].height, images[0].width), order)
        res["processore_ordine_ok"] = bool(np.array_equal(ids_of(p), expected_ids(*GRIDS[0], order)))
        res["processore_pixel_ok"] = bool((p[:, 2::3] == np.arange(PATCH_SIZE * PATCH_SIZE)).all())
        batch = batch_of(images, order)
        for name, cap in (("un_gruppo", None), ("tre_gruppi", 1000)):
            tokens = encode(model, batch, cap)[:, :MERGE * MERGE].round().long().numpy()
            res[f"encode_{name}_ok"] = bool(tokens.shape == expected.shape and np.array_equal(tokens, expected))
            res[f"encode_{name}_token"] = int(tokens.shape[0])
        # controllo negativo: stesso encoder, proiettore con l'altro ordine
        model.projector.order = "rows" if order == "blocks" else "blocks"
        wrong = encode(model, batch)[:, :MERGE * MERGE].round().long().numpy()
        n0 = (GRIDS[0][0] // 2) * (GRIDS[0][1] // 2)
        res["negativo"] = {"ordine_proiettore": model.projector.order, "forme_uguali": wrong.shape == expected.shape,
                           "token_sbagliati": int((wrong != expected).any(1).sum()), "token": int(len(expected)),
                           "distanza_max_patch_nel_token": spread(wrong[:n0] - ID_BASE, GRIDS[0][1], 0)}
        res["corretto_distanza_max_patch_nel_token"] = spread(expected[:n0] - ID_BASE, GRIDS[0][1], 0)
        out[family] = res
        check(f"ordine {family}: processore ({order}), numeri e pixel della patch",
              res["processore_ordine_ok"] and res["processore_pixel_ok"])
        check(f"ordine {family}: encode_images e proiettore danno i gruppi 2x2 attesi (1 e 3 gruppi di lunghezza)",
              res["encode_un_gruppo_ok"] and res["encode_tre_gruppi_ok"],
              f"{res['encode_un_gruppo_token']} token")
        check(f"ordine {family}: controllo negativo, proiettore {model.projector.order} mescola i blocchi a parità di forme",
              res["negativo"]["forme_uguali"] and res["negativo"]["token_sbagliati"] > 0,
              f"{res['negativo']['token_sbagliati']}/{res['negativo']['token']} token sbagliati, patch distanti fino a "
              f"{res['negativo']['distanza_max_patch_nel_token']}")
    return out


def position_table_tests(kan_snaps: dict) -> dict:
    """Coordinate assegnate dagli encoder alle posizioni della sequenza, confrontate con quelle delle patch."""
    out = {}
    rows, cols = GRIDS[0]
    image = numbered_image(rows, cols)
    n = processing.exact_patches(image.height, image.width)
    # Kanana: image_position_tables (posizioni apprese interpolate e RoPE) sulle patch del processore
    modeling_k = kanana_code.load(kan_snaps["medium"])
    proc = kanana_code.image_processor(kan_snaps["medium"])
    pv = proc.preprocess(image, return_tensors="pt")["pixel_values"]
    u8, _ = kanana_to_uint8(pv, proc.temporal_patch_size)
    ids = ids_of(u8)
    side = math.isqrt(json.loads((kan_snaps["medium"] / "config.json").read_text())["num_position_embeddings"])
    _, _, coords = modeling_k.image_position_tables(rows, cols, MERGE, side)
    ours, _ = processing.image_to_patches(image, n, "blocks")
    ok = bool(np.array_equal(coords[0].numpy(), ids // cols) and np.array_equal(coords[1].numpy(), ids % cols))
    out["kanana"] = {"processore_ufficiale_uguale_progetto": bool(np.array_equal(u8, ours)),
                     "coordinate_rope_uguali_alle_patch": ok}
    check("posizioni Kanana: righe e colonne di image_position_tables = coordinate delle patch del processore", ok)
    check("posizioni Kanana: processore ufficiale = processing.image_to_patches(order='blocks') sulla griglia numerata",
          out["kanana"]["processore_ufficiale_uguale_progetto"])
    # SigLIP2: posizioni apprese ridimensionate alla griglia, una tabella che vale (riga, colonna) sulla griglia di base
    from transformers.models.siglip2.modeling_siglip2 import Siglip2VisionEmbeddings

    side = 16
    base = torch.stack(torch.meshgrid(torch.arange(side, dtype=torch.float32), torch.arange(side, dtype=torch.float32),
                                      indexing="ij"), dim=-1)
    res = Siglip2VisionEmbeddings.resize_positional_embeddings(base, torch.tensor([[rows, cols]]), rows * cols)[0]
    r_map, c_map = res[:, 0].view(rows, cols), res[:, 1].view(rows, cols)
    # la riga dipende solo dall'indice // colonne, la colonna solo dall'indice % colonne (a meno degli arrotondamenti
    # dell'interpolazione) e crescono entrambe
    ok = bool((r_map - r_map[:, :1]).abs().max() < 1e-4 and (c_map - c_map[:1]).abs().max() < 1e-4
              and (r_map[1:, 0] - r_map[:-1, 0]).min() > 0.1 and (c_map[0, 1:] - c_map[0, :-1]).min() > 0.1)
    out["siglip2"] = {"posizioni_riga_per_riga": ok,
                      "scarto_max_in_riga": float((r_map - r_map[:, :1]).abs().max()),
                      "passo_min_fra_righe": float((r_map[1:, 0] - r_map[:-1, 0]).min())}
    check("posizioni SigLIP2: le posizioni ridimensionate seguono la griglia riga per riga", ok)
    return out


def perturbation_tests(sig_snap: Path, kan_snaps: dict) -> dict:
    """Con i tre encoder veri a pesi casuali (seme fisso), una patch alla volta cambiata: all'uscita dell'encoder deve
    cambiare di più la sua posizione nella sequenza, all'uscita del proiettore il token del suo blocco. Il controllo
    negativo riusa le stesse feature con il proiettore nell'altro ordine."""
    out = {}
    rows, cols = GRIDS[0]
    image = numbered_image(rows, cols)
    base = np.asarray(image).copy()
    for name, snap in (("siglip2", sig_snap), ("kanana-medium", kan_snaps["medium"]), ("kanana-tiny", kan_snaps["tiny"])):
        t0 = time.time()
        torch.manual_seed(SEED)
        if name == "siglip2":
            vision = modeling.load_vision_tower(str(snap), torch.float32, weights=False)
        else:
            vision = modeling.load_kanana_vision(str(snap), torch.float32, weights=False)
        model = vl_model(vision, str(snap))
        order = model.patch_order
        seen = {}
        hook = model.vision.register_forward_hook(lambda m, a, kw_out: seen.__setitem__("enc", kw_out.last_hidden_state))
        batch = batch_of([image], order)
        tok0 = encode(model, batch)
        enc0 = seen["enc"][0, : rows * cols].clone()
        wrong_proj = modeling.PixelShuffleProjector(model.projector.fc1.in_features // 4, 1280, 2560,
                                                    order="rows" if order == "blocks" else "blocks")
        wrong_proj.load_state_dict(model.projector.state_dict())
        shapes = torch.tensor([[rows, cols]])
        with torch.no_grad():
            wrong0 = wrong_proj(enc0.unsqueeze(0), shapes)
        probes = []
        for r, c in PROBES:
            a = base.copy()
            a[r * PATCH_SIZE:(r + 1) * PATCH_SIZE, c * PATCH_SIZE:(c + 1) * PATCH_SIZE] ^= 0xFF
            tok1 = encode(model, batch_of([Image.fromarray(a)], order))
            enc1 = seen["enc"][0, : rows * cols]
            pos = int(np.flatnonzero(expected_ids(rows, cols, order) == r * cols + c)[0])
            want = (r // MERGE) * (cols // MERGE) + c // MERGE
            # token che riceve la patch se il proiettore usa l'altro ordine (uguale a want per la prima e l'ultima)
            if wrong_proj.order == "blocks":
                wrong_want = pos // (MERGE * MERGE)
            else:
                wrong_want = (pos // cols // MERGE) * (cols // MERGE) + (pos % cols) // MERGE
            d_enc = (enc1 - enc0).norm(dim=-1)
            d_tok = (tok1 - tok0).norm(dim=-1)
            with torch.no_grad():
                d_wrong = (wrong_proj(enc1.unsqueeze(0), shapes) - wrong0).norm(dim=-1)
            top2 = torch.topk(d_tok, 2).values
            probes.append({"patch": [r, c], "posizione_attesa": pos, "posizione_max": int(d_enc.argmax()),
                           "token_atteso": want, "token_max": int(d_tok.argmax()),
                           "rapporto_primo_secondo_token": round(float(top2[0] / top2[1]), 2),
                           "negativo_token_previsto": wrong_want, "negativo_token_max": int(d_wrong.argmax())})
        hook.remove()
        res = {"ordine": order, "secondi": round(time.time() - t0, 1), "prove": probes,
               "parametri": sum(p.numel() for p in vision.parameters()), "larghezza": int(vision.config.hidden_size),
               "ingresso_proiettore": model.projector.fc1.in_features}
        res["ok"] = all(p["posizione_max"] == p["posizione_attesa"] and p["token_max"] == p["token_atteso"] for p in probes)
        informative = [p for p in probes if p["negativo_token_previsto"] != p["token_atteso"]]
        res["negativo"] = {"prove_informative": len(informative),
                           "token_sbagliato_come_previsto": sum(p["negativo_token_max"] == p["negativo_token_previsto"]
                                                                for p in informative)}
        out[name] = res
        check(f"perturbazione {name} ({order}): cambia di più la patch nell'encoder e il token del suo blocco",
              res["ok"], f"{len(probes)} prove, rapporto minimo primo/secondo token "
                         f"{min(p['rapporto_primo_secondo_token'] for p in probes)}; {res['secondi']} s")
        check(f"perturbazione {name}: con il proiettore nell'altro ordine la patch finisce nel token sbagliato previsto",
              informative and res["negativo"]["token_sbagliato_come_previsto"] == len(informative),
              f"{res['negativo']['token_sbagliato_come_previsto']}/{len(informative)} prove informative "
              f"(la prima e l'ultima patch cadono nello stesso token nei due ordini)")
        del model, vision
    return out


def reconstruction(image: Image.Image, out_path: Path) -> dict:
    """Una scena attraverso encode_images con un encoder che restituisce i pixel delle patch: dai token in ingresso al
    proiettore si ricompone l'immagine. Ordine giusto: pixel identici. Riordino ripetuto (proiettore "rows" su feature di
    Kanana): blocchi da regioni lontane, con le stesse forme dei tensori."""
    w, h = image.size
    rows, cols = h // PATCH_SIZE, w // PATCH_SIZE
    panels, res = [], {}
    for name, model_type, order, proj_order in (("siglip2", "siglip2_vision_model", "rows", "rows"),
                                                ("kanana", "kanana2_vision_encoder", "blocks", "blocks"),
                                                ("kanana_riordino_ripetuto", "kanana2_vision_encoder", "blocks", "rows")):
        model = vl_model(IdVision(model_type, "pixel"))
        model.projector.order = proj_order
        seen = []
        hook = model.projector.fc1.register_forward_hook(lambda m, a, o: seen.append(a[0].detach()))
        encode(model, batch_of([image], order))
        hook.remove()
        tokens = seen[0].round().clamp(0, 255).to(torch.uint8).numpy()  # (token, 4·768), blocchi riga per riga
        patches = tokens.reshape(-1, PATCH_SIZE * PATCH_SIZE * 3)  # 4 patch per token: è l'ordine per blocchi
        rebuilt = blocks_to_image(patches, (rows, cols))
        same = bool(np.array_equal(rebuilt, np.asarray(image)))
        res[name] = {"ordine_patch": order, "ordine_proiettore": proj_order, "pixel_identici": same,
                     "forma_ingresso_proiettore": list(seen[0].shape),
                     "pixel_diversi": round(float((rebuilt != np.asarray(image)).any(-1).mean()), 4)}
        panels.append((f"{name}: {'identica' if same else 'diversa'}", Image.fromarray(rebuilt)))
    canvas = side_by_side([("originale", image)] + panels)
    canvas.save(out_path)
    check("ricostruzione: SigLIP2 e Kanana ricompongono la scena identica dai token del proiettore",
          res["siglip2"]["pixel_identici"] and res["kanana"]["pixel_identici"])
    check("ricostruzione: il riordino ripetuto mescola la scena con le stesse forme",
          not res["kanana_riordino_ripetuto"]["pixel_identici"]
          and res["kanana_riordino_ripetuto"]["forma_ingresso_proiettore"] == res["kanana"]["forma_ingresso_proiettore"])
    return res


# ---------------------------------------------------------------- 4. leggibilità

_FONT = None


def label_font():
    """DejaVu Sans del wheel di matplotlib per le didascalie (il font di base di Pillow non ha le lettere accentate)."""
    global _FONT
    if _FONT is None:
        import matplotlib
        from PIL import ImageFont

        _FONT = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"), 12)
    return _FONT


def text_width(text: str) -> int:
    return int(math.ceil(ImageDraw.Draw(Image.new("RGB", (1, 1))).textlength(text, font=label_font())))


def side_by_side(items: list[tuple[str, Image.Image]], caption: str = "", gap: int = 12, line: int = 18) -> Image.Image:
    """Immagini affiancate a scala 1:1 (nessun ridimensionamento), didascalia sopra ciascuna, bordo grigio intorno;
    `caption` su una riga sopra tutte. Le didascalie stanno fuori dalle immagini."""
    widths = [max(im.width + 2, text_width(label)) for label, im in items]
    top = gap + (line if caption else 0)
    w = max(sum(widths) + gap * (len(items) + 1), text_width(caption) + 2 * gap)
    h = top + line + max(im.height + 2 for _, im in items) + gap
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    if caption:
        draw.text((gap, gap // 2), caption, fill=(0, 0, 0), font=label_font())
    x = gap
    for (label, im), width in zip(items, widths):
        draw.text((x, top), label, fill=(0, 0, 0), font=label_font())
        draw.rectangle([x, top + line, x + im.width + 1, top + line + im.height + 1], outline=(150, 150, 150))
        canvas.paste(im, (x + 1, top + line + 1))
        x += width + gap
    return canvas


def stack(rows: list[Image.Image], title: str, gap: int = 6) -> Image.Image:
    w = max(max(r.width for r in rows), text_width(title) + 24)
    h = sum(r.height for r in rows) + 22 + gap * len(rows)
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    ImageDraw.Draw(canvas).text((12, 4), title, fill=(0, 0, 0), font=label_font())
    y = 22
    for r in rows:
        canvas.paste(r, (0, y))
        y += r.height + gap
    return canvas


def fit_box(box, width: int, height: int) -> list[int]:
    """Riquadro intero della stessa dimensione spostato dentro l'immagine (invece di tagliarlo al bordo)."""
    bw = min(int(math.ceil(box[2] - box[0])), width)
    bh = min(int(math.ceil(box[3] - box[1])), height)
    x0 = min(max(0, int(math.floor(box[0]))), width - bw)
    y0 = min(max(0, int(math.floor(box[1]))), height - bh)
    return [x0, y0, x0 + bw, y0 + bh]


def crop_pair(native: Image.Image, small: Image.Image, scale: float, box, label: str) -> Image.Image:
    """Stessa regione (riquadro intero in pixel nativi) nelle due immagini, ciascuna alla sua scala, senza
    ridimensionare."""
    x0, y0, x1, y1 = box
    a = native.crop((x0, y0, x1, y1))
    b = small.crop((math.floor(x0 * scale), math.floor(y0 * scale), math.ceil(x1 * scale), math.ceil(y1 * scale)))
    return side_by_side([(f"nativa {a.width}x{a.height}", a), (f"448 {b.width}x{b.height}", b)], caption=label)


def zoom(image: Image.Image, factor: int = 4) -> Image.Image:
    """Ingrandimento a pixel replicati (nessuna interpolazione), solo per guardare i pixel di un affiancamento 1:1."""
    return image.resize((image.width * factor, image.height * factor), Image.Resampling.NEAREST)


def items_of(layout: dict, kind: str | None = None, prefix: str = "") -> list[dict]:
    return [it for it in layout["items"] if (kind is None or it["kind"] == kind) and it["gid"].startswith(prefix)]


def box_dist(a, b) -> float:
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return math.hypot(dx, dy)


def around(box, margin: float):
    return [box[0] - margin, box[1] - margin, box[2] + margin, box[3] + margin]


def union(*boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def sample(gray: np.ndarray, x: float, y: float) -> float:
    """Bilineare in coordinate continue (0 = bordo del primo pixel)."""
    u, v = x - 0.5, y - 0.5
    i0, j0 = math.floor(v), math.floor(u)
    fy, fx = v - i0, u - j0
    h, w = gray.shape

    def g(i, j):
        return float(gray[min(max(i, 0), h - 1), min(max(j, 0), w - 1)])

    return (g(i0, j0) * (1 - fx) * (1 - fy) + g(i0, j0 + 1) * fx * (1 - fy) + g(i0 + 1, j0) * (1 - fx) * fy
            + g(i0 + 1, j0 + 1) * fx * fy)


def gap_profile(gray: np.ndarray, p, q, scale: float, step: float = 0.1) -> dict:
    """Profilo d'intensità fra i centri p e q dei due tratti (pixel nativi) sull'immagine in scala `scale`: il più chiaro
    dei due minimi vicino ai tratti, il massimo fra i due e il contrasto relativo del bianco fra i tratti, (massimo -
    minimo) / (255 - minimo): 0 = tratti fusi, 1 = bianco pieno fra i due."""
    d = math.hypot(q[0] - p[0], q[1] - p[1])
    ts = np.arange(-1.5, d + 1.5 + 1e-9, step)
    ux, uy = (q[0] - p[0]) / d, (q[1] - p[1]) / d
    vals = np.array([sample(gray, (p[0] + t * ux) * scale, (p[1] + t * uy) * scale) for t in ts])
    low = max(vals[np.abs(ts) <= 1.5].min(), vals[np.abs(ts - d) <= 1.5].min())
    inner = vals[(ts > 0.25 * d) & (ts < 0.75 * d)]
    peak = float(inner.max()) if inner.size else low
    return {"distanza_nativa_px": round(d, 2), "distanza_px": round(d * scale, 2), "minimo": round(float(low), 1),
            "massimo_fra": round(peak, 1), "contrasto": round(max(0.0, peak - low) / max(1.0, 255 - low), 3)}


def polyline_px(layout: dict, xs, ys) -> list[list[tuple[float, float]]]:
    """Tratti disegnati della spezzata in pixel nativi (un elenco di vertici per ogni tratto senza NaN)."""
    runs, cur = [], []
    for p in pilota1._to_px(layout["transform"], xs, ys):
        if p is None:
            if len(cur) > 1:
                runs.append(cur)
            cur = []
        else:
            cur.append(p)
    if len(cur) > 1:
        runs.append(cur)
    return runs


def resample(run: list[tuple[float, float]], step: float = 0.5) -> list[tuple[float, float]]:
    out = [run[0]]
    for a, b in zip(run, run[1:]):
        n = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / step))
        out += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(1, n + 1)]
    return out


def nearest_on(runs, p) -> tuple[float, tuple[float, float]]:
    best = (math.inf, p)
    for run in runs:
        for a, b in zip(run, run[1:]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            t = 0.0 if dx == dy == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)))
            q = (a[0] + t * dx, a[1] + t * dy)
            d = math.hypot(p[0] - q[0], p[1] - q[1])
            if d < best[0]:
                best = (d, q)
    return best


def merged_along(gray: np.ndarray, f_runs, g_runs, scale: float, center, radius: float, threshold: float = 0.5) -> dict:
    """Lungo f, entro `radius` px nativi da `center`: per ogni punto (passo 0.5 px) il profilo fino al punto più vicino di
    g. Lunghezza (px nativi lungo f) in cui il contrasto del bianco resta sotto `threshold`: lì i due tratti sembrano un
    tratto solo. A meno di 0.5 px i tratti si sovrappongono e il contrasto vale 0."""
    merged, total = 0.0, 0.0
    for run in f_runs:
        pts = [p for p in resample(run) if math.hypot(p[0] - center[0], p[1] - center[1]) <= radius]
        for p in pts:
            d, q = nearest_on(g_runs, p)
            c = 0.0 if d < 0.5 else gap_profile(gray, p, q, scale)["contrasto"]
            total += 0.5
            merged += 0.5 * (c < threshold)
    return {"raggio_nativo_px": radius, "soglia_contrasto": threshold, "lunghezza_esaminata_px": round(total, 1),
            "lunghezza_fusa_nativa_px": round(merged, 1)}


def closest_pair(f_runs, g_runs) -> tuple[float, tuple, tuple]:
    best = (math.inf, None, None)
    for runs_a, runs_b, swap in ((f_runs, g_runs, False), (g_runs, f_runs, True)):
        for run in runs_a:
            for p in run:
                d, q = nearest_on(runs_b, p)
                if d < best[0]:
                    best = (d, q, p) if swap else (d, p, q)
    return best


def crossings_px(layout: dict, lines: dict, names) -> list[dict]:
    (xf, yf), (_, yg) = lines[names[0]], lines[names[1]]
    pf = pilota1._to_px(layout["transform"], xf, yf)
    pg = pilota1._to_px(layout["transform"], xf, yg)
    out = []
    for i in range(1, len(xf)):
        if None in (pf[i - 1], pf[i], pg[i - 1], pg[i]):
            continue
        d0, d1 = yf[i - 1] - yg[i - 1], yf[i] - yg[i]
        if d0 != 0 and d1 != 0 and (d0 > 0) != (d1 > 0):
            t = d0 / (d0 - d1)
            p = (pf[i - 1][0] + t * (pf[i][0] - pf[i - 1][0]), pf[i - 1][1] + t * (pf[i][1] - pf[i - 1][1]))
            u = (pf[i][0] - pf[i - 1][0], pf[i][1] - pf[i - 1][1])
            v = (pg[i][0] - pg[i - 1][0], pg[i][1] - pg[i - 1][1])
            cos = abs(u[0] * v[0] + u[1] * v[1]) / (math.hypot(*u) * math.hypot(*v))
            out.append({"punto_px": [round(p[0], 1), round(p[1], 1)], "angolo_gradi": round(math.degrees(math.acos(min(1, cos))), 1)})
    return out


def layout_measures(layout: dict, qa: dict, scale: float) -> dict:
    texts = items_of(layout, "text")
    ticks = items_of(layout, "tick")
    out = {"testo_min_px": round(min(b["bbox"][3] - b["bbox"][1] for b in texts) * scale, 1) if texts else None,
           "tacca_min_px": round(min(max(t["bbox"][2] - t["bbox"][0], t["bbox"][3] - t["bbox"][1]) for t in ticks) * scale, 1)
           if ticks else None}
    m = re.search(r"point (\w+)\?$", qa["testo"])
    if m:
        label = m.group(1)
        mark = items_of(layout, "marker", f"point:{label}")[0]["bbox"]
        text = items_of(layout, "text", f"label:{label}")[0]["bbox"]
        others = [it["bbox"] for it in layout["items"] if it["gid"].split(":")[0] in ("point", "label")
                  and it["gid"].split(":", 1)[1] != label]
        out["marcatore_px"] = round((mark[2] - mark[0]) * scale, 1)
        out["lettera_alta_px"] = round((text[3] - text[1]) * scale, 1)
        out["lettera_dal_suo_punto_px"] = round(box_dist(text, mark) * scale, 1)
        out["lettera_dal_piu_vicino_altro_px"] = round(min(min(box_dist(text, o), box_dist(mark, o)) for o in others) * scale, 1) \
            if others else None
    return out


def readability(scene_dir: Path, manifest: dict, out_dir: Path) -> dict:
    """Misure per scena e politica e affiancamenti dei casi."""
    from pilota1_sviluppo import draw

    scenes, measures = {}, {}
    for pair in manifest["coppie"]:
        for var in pair["varianti"]:
            png, layout, _, lines = draw(var["spec"])
            stored = (scene_dir / var["png"]["file"]).read_bytes()
            native = Image.open(scene_dir / var["png"]["file"]).convert("RGB")
            small, steps = apply_policy(native, "448")
            scale = steps["ridimensionata"][0] / native.width
            scenes[var["scena"]] = {"pair": pair, "var": var, "layout": layout, "lines": lines, "native": native,
                                    "small": small, "scale": scale, "steps": steps}
            redrawn = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
            measures[var["scena"]] = {
                "compito": pair["compito"],
                "riprodotto": hashlib.sha256(stored).hexdigest() == var["png"]["sha256"]
                and np.array_equal(redrawn, np.asarray(native)),
                "stessi_byte_png": hashlib.sha256(png).hexdigest() == var["png"]["sha256"],
                "scala_448": [round(steps["ridimensionata"][0] / native.width, 4),
                              round(steps["ridimensionata"][1] / native.height, 4)],
                "nativa": layout_measures(layout, var["domanda"], 1.0),
                "448": layout_measures(layout, var["domanda"], scale)}
    check("leggibilità: PNG con lo sha256 del job 31850 e scene ridisegnate dalla specifica con gli stessi pixel "
          "(il layout misurato è quello delle immagini)",
          all(m["riprodotto"] for m in measures.values()),
          f"{sum(m['riprodotto'] for m in measures.values())}/{len(measures)}; stessi byte "
          f"{sum(m['stessi_byte_png'] for m in measures.values())}/{len(measures)}")

    cases = {}
    aff = out_dir / "affiancamenti"
    aff.mkdir()

    def full_pair(s, boxes, name):
        a, b = s["native"].copy(), s["small"].copy()
        for box in boxes:  # riquadri dei ritagli, solo in questa vista d'insieme
            ImageDraw.Draw(a).rectangle([box[0] - 1, box[1] - 1, box[2] + 1, box[3] + 1], outline=(220, 0, 0))
            ImageDraw.Draw(b).rectangle([box[0] * s["scale"] - 1, box[1] * s["scale"] - 1, box[2] * s["scale"] + 1,
                                         box[3] * s["scale"] + 1], outline=(220, 0, 0))
        n, f = s["native"].size, s["steps"]
        img = side_by_side([(f"nativa {n[0]}x{n[1]}", a),
                            (f"448: {f['ridimensionata'][0]}x{f['ridimensionata'][1]} + bianco {f['padding'][0]}x{f['padding'][1]} "
                             f"= {f['finale'][0]}x{f['finale'][1]}", b)])
        img.save(aff / f"{name}-intera.png")

    def save_case(name, scene, crops, extra):
        s = scenes[scene]
        crops = [(label, fit_box(box, *s["native"].size)) for label, box in crops]
        rows = [crop_pair(s["native"], s["small"], s["scale"], box, label) for label, box in crops]
        panel = stack(rows, f"{scene}: {s['var']['domanda']['testo']} -> {s['var']['domanda']['risposta']} (1:1)")
        panel.save(aff / f"{name}.png")
        zoom(panel).save(aff / f"{name}-4x.png")
        full_pair(s, [box for _, box in crops], name)
        cases[name] = {"scena": scene, "domanda": s["var"]["domanda"]["testo"], "risposta": s["var"]["domanda"]["risposta"],
                       "ritagli_nativi": {label: [round(v, 1) for v in box] for label, box in crops},
                       "misure": {"nativa": measures[scene]["nativa"], "448": measures[scene]["448"]}, **extra}

    def coords_case(name, scene):
        s = scenes[scene]
        label = re.search(r"point (\w+)\?$", s["var"]["domanda"]["testo"]).group(1)
        x, y = (int(v) for v in re.findall(r"-?\d+", s["var"]["domanda"]["risposta"]))
        lay = s["layout"]
        mark = items_of(lay, "marker", f"point:{label}")[0]["bbox"]
        text = items_of(lay, "text", f"label:{label}")[0]["bbox"]
        lx = items_of(lay, "text", f"tick_label:x:{x}")
        ly = items_of(lay, "text", f"tick_label:y:{y}")
        crops = [("punto e lettera", around(union(mark, text), 18))]
        if lx:
            crops.append((f"numero {lx[0]['text']} sull'asse x", around(lx[0]["bbox"], 22)))
        if ly:
            crops.append((f"numero {ly[0]['text']} sull'asse y", around(ly[0]["bbox"], 22)))
        extra = {"numeri_letti": {"x": lx[0]["text"] if lx else None, "y": ly[0]["text"] if ly else None},
                 "altezza_numeri_px": {pol: {ax: round((it[0]["bbox"][3] - it[0]["bbox"][1]) * sc, 1)
                                             for ax, it in (("x", lx), ("y", ly)) if it}
                                       for pol, sc in (("nativa", 1.0), ("448", s["scale"]))}}
        save_case(name, scene, crops, extra)

    # coordinate negative: l'unica coppia coords con entrambe le coordinate negative (variante b, G(-4, -6))
    coords_case("coordinate-negative", "pilota1-sviluppo-coords-01-b")
    # tacche piccole: la scena coords con la tacca più corta (R = 8, numeri ogni 2), anche lei con un -8
    small_tick = min((sc for sc, m in measures.items() if m["compito"] == "coords"),
                     key=lambda sc: (measures[sc]["nativa"]["tacca_min_px"], sc))
    coords_case("tacche-piccole", small_tick)
    s = scenes[small_tick]
    ticks = sorted(items_of(s["layout"], "tick"), key=lambda t: max(t["bbox"][2] - t["bbox"][0], t["bbox"][3] - t["bbox"][1]))
    t0 = ticks[0]["bbox"]
    cases["tacche-piccole"]["tacca_piu_corta_nativa"] = [round(v, 1) for v in t0]
    tick_crop = crop_pair(s["native"], s["small"], s["scale"], fit_box(around(t0, 40), *s["native"].size),
                          f"{small_tick}: tacca più corta (1:1)")
    tick_crop.save(aff / "tacche-piccole-dettaglio.png")
    zoom(tick_crop).save(aff / "tacche-piccole-dettaglio-4x.png")
    # associazione fra punto e lettera: la scena quadrant con la lettera chiesta più vicina a un altro punto o lettera
    assoc = min((sc for sc, m in measures.items() if m["compito"] == "quadrant"),
                key=lambda sc: (measures[sc]["nativa"]["lettera_dal_piu_vicino_altro_px"], sc))
    s = scenes[assoc]
    label = re.search(r"point (\w+)\?$", s["var"]["domanda"]["testo"]).group(1)
    mark = items_of(s["layout"], "marker", f"point:{label}")[0]["bbox"]
    text = items_of(s["layout"], "text", f"label:{label}")[0]["bbox"]
    near = min((it for it in s["layout"]["items"] if it["gid"].split(":")[0] in ("point", "label")
                and it["gid"].split(":", 1)[1] != label), key=lambda it: min(box_dist(text, it["bbox"]), box_dist(mark, it["bbox"])))
    save_case("associazione-punto-lettera", assoc, [("punto chiesto e vicino più prossimo",
                                                     around(union(mark, text, near["bbox"]), 16))],
              {"lettera": label, "vicino": near["gid"]})
    # intersezioni: quasi contatto (08-b) e incrocio poco inclinato (03-b)
    for name, scene in (("quasi-contatto", "pilota1-sviluppo-intersections-08-b"),
                        ("incrocio-poco-inclinato", "pilota1-sviluppo-intersections-03-b")):
        s = scenes[scene]
        names = re.search(r"graphs of (\w+) and (\w+) intersect", s["var"]["domanda"]["testo"]).groups()
        (xf, yf), (xg, yg) = s["lines"][names[0]], s["lines"][names[1]]
        f_runs, g_runs = polyline_px(s["layout"], xf, yf), polyline_px(s["layout"], xg, yg)
        gray = {pol: np.asarray(im.convert("L"), dtype=np.float32) for pol, im in (("nativa", s["native"]), ("448", s["small"]))}
        scale = {"nativa": 1.0, "448": s["scale"]}
        extra = {}
        if name == "quasi-contatto":
            d, p, q = closest_pair(f_runs, g_runs)
            center = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
            extra["distanza_minima_centri_nativa_px"] = round(d, 2)
            extra["profilo_nel_punto_piu_vicino"] = {pol: gap_profile(gray[pol], p, q, scale[pol]) for pol in POLICIES}
            label = f"quasi contatto: centri dei tratti a {d:.1f} px nativi"
        else:
            xs = crossings_px(s["layout"], s["lines"], names)
            sharp = min(xs, key=lambda c: c["angolo_gradi"])
            center = tuple(sharp["punto_px"])
            extra["incroci"] = xs
            label = f"incrocio a {sharp['angolo_gradi']}°"
        extra["tratti_fusi_entro_40px"] = {pol: merged_along(gray[pol], f_runs, g_runs, scale[pol], center, 40.0)
                                           for pol in POLICIES}
        box = [center[0] - 80, center[1] - 56, center[0] + 80, center[1] + 56]
        save_case(name, scene, [(label, box)], extra)
    return {"scene": measures, "casi": cases}


# ---------------------------------------------------------------- main

def environment() -> dict:
    import PIL
    import torchvision
    import transformers

    return {"python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
            "transformers": transformers.__version__, "pillow": PIL.__version__, "numpy": np.__version__,
            "threads": torch.get_num_threads()}


def write_tsv(path: Path, rows: list[dict]) -> None:
    provenance.refuse_existing(path)
    cols = list(rows[0])
    with open(path, "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(str(r[c]) for c in cols) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", type=Path, required=True, help="insieme di sviluppo (data/pilota-1/sviluppo-1)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    t_start = time.time()
    torch.manual_seed(SEED)
    manifest = json.loads((args.scene / "manifest.json").read_text())

    # 1. snapshot
    sig_snap = hf_snapshot(SIGLIP_REPO, SIGLIP_REVISION)
    kan_snaps = {name: kanana_code.snapshot(repo) for name, repo in KANANA.items()}
    snapshots = [snapshot_report(SIGLIP_REPO, SIGLIP_REVISION, SIGLIP_FILES)]
    snapshots += [snapshot_report(repo, kanana_code.REVISIONS[repo], KANANA_FILES) for repo in KANANA.values()]
    check("snapshot: ogni file ha il gitsha1 del suo blob (3 repository, revisioni fissate)",
          all(f["ok"] for s in snapshots for f in s["file"]), f"{sum(len(s['file']) for s in snapshots)} file")
    recognized = {name: kanana_code.verify(path) for name, path in kan_snaps.items()}
    check("snapshot: codice Kanana verificato (kanana_code), config.json di medium e tiny riconosciuti",
          recognized == KANANA, recognized)
    common = {f: len({next(x["sha256"] for x in s["file"] if x["file"] == f) for s in snapshots[1:]}) == 1
              for f in KANANA_FILES}
    check("Kanana: tiny e medium hanno gli stessi file salvo config.json e README.md",
          all(common[f] for f in KANANA_FILES if f not in ("config.json", "README.md")) and not common["config.json"],
          {f: ("uguale" if v else "diverso") for f, v in common.items()})
    kan_pre = kanana_code.preprocessor_config(kan_snaps["medium"])
    sig_pre = json.loads((sig_snap / "preprocessor_config.json").read_text())

    # 2. ingressi
    rows, extra = inputs_table(args.scene, manifest, sig_snap, kan_snaps)
    write_tsv(args.out / "ingressi.tsv", rows)
    check("ingressi: 60 scene x 2 politiche", len(rows) == 120, len(rows))
    check("ingressi: stessa griglia nel progetto e nei processori ufficiali, nessuna patch di padding",
          all(r["griglie_uguali"] and r["siglip2_patch_padding"] == 0 for r in rows))
    check("ingressi: nessun processore ridimensiona (pixel ricostruiti = immagine data al processore)",
          all(not r["siglip2_ridimensiona"] and not r["kanana_ridimensiona"] and r["progetto_uguale_pixel"] for r in rows))
    check(f"ingressi: percorso del progetto = processori ufficiali entro {TOL}",
          max(r["siglip2_diff_ufficiale"] for r in rows) <= TOL and max(r["kanana_diff_ufficiale"] for r in rows) <= TOL,
          f"SigLIP2 {max(r['siglip2_diff_ufficiale'] for r in rows):.2e}, Kanana {max(r['kanana_diff_ufficiale'] for r in rows):.2e}")
    check("ingressi: Kanana tiny e medium danno tensori identici su tutte le immagini, fotogrammi uguali",
          all(r["kanana_tiny_uguale_medium"] and r["kanana_fotogrammi_uguali"] for r in rows))
    tokens = token_summary(rows)
    processors = {
        "snapshot": snapshots,
        "siglip2": {"preprocessor_config": sig_pre, "uso_nel_progetto": "processing.image_to_patches(order='rows') con "
                    "max_patches = patch esatte dell'immagine; confronto con Siglip2ImageProcessor(max_num_patches = patch esatte)",
                    "configurazione_fissata_sulle_native": {
                        "token_2x2_min": min(v["token_2x2"] for v in extra["siglip2_default"].values()),
                        "token_2x2_max": max(v["token_2x2"] for v in extra["siglip2_default"].values()),
                        "nota": "con max_num_patches 256 del preprocessor_config.json il processore ufficiale ridurrebbe "
                                "ogni scena a 256 patch al più: il progetto passa il budget esatto"}},
        "kanana": {"preprocessor_config": kan_pre, "codice": kanana_code.PINNED_SHA256,
                   "uso_nel_progetto": "processing.image_to_patches(order='blocks') e modeling.kanana_patches; confronto "
                                       "con Kanana2VisionEncoderImageProcessor di medium e di tiny",
                   "tiny_uguale_medium": "stessi SHA-256 di preprocessor_config.json e image_processing_kanana2_ve.py; il "
                                         "processore non legge config.json; tensori identici su 120 immagini",
                   "senza_padding_448": {"deformazione_max": max(e["deformazione"] for e in extra["kanana_senza_padding"]),
                                         "immagini_ridimensionate": sum(e["proporzionale"] != e["kanana"]
                                                                        for e in extra["kanana_senza_padding"]),
                                         "dettaglio": extra["kanana_senza_padding"]}},
        "token": tokens,
    }

    # 3. ordine
    order = {"griglie_numerate": [list(g) for g in GRIDS], "prove_perturbazione": [list(p) for p in PROBES]}
    order["numeri"] = order_id_tests()
    order["posizioni"] = position_table_tests(kan_snaps)
    order["perturbazione"] = perturbation_tests(sig_snap, kan_snaps)
    recon_scene = Image.open(args.scene / "scene" / "pilota1-sviluppo-intersections-03-b.png").convert("RGB")
    order["ricostruzione"] = reconstruction(recon_scene, args.out / "ordine_ricostruzione.png")

    # 4. leggibilità
    legg = readability(args.scene, manifest, args.out)

    code = provenance.code_identity(ROOT)
    files = {name: provenance.sha256_file(ROOT / name) for name in (
        "scripts/pilota1_encoder_cpu.py", "src/limite_vl/modeling.py", "src/limite_vl/processing.py",
        "src/limite_vl/kanana_code.py", "src/limite_vl/collator.py", "scripts/pilota1_sviluppo.py")}
    summary = {"job_id": os.environ.get("SLURM_JOB_ID", "-"), "codice": code, "sha256": files,
               "ambiente": environment(), "scene": str(args.scene), "scene_job": manifest.get("job_id"),
               "politiche": {"nativa": "immagine invariata, budget di patch esatto",
                             "448": f"lato lungo {LONG_SIDE} px con le proporzioni (Pillow BICUBIC, mai ingrandire), "
                                    "bianco a destra e in basso fino al multiplo di 32"},
               "token": tokens, "controlli_falliti": FAILS, "esito": "conforme" if not FAILS else "non conforme",
               "durata_s": round(time.time() - t_start, 1)}
    provenance.write_new_json(args.out / "processori.json", processors)
    provenance.write_new_json(args.out / "ordine.json", order)
    provenance.write_new_json(args.out / "leggibilita.json", legg)
    provenance.write_new_json(args.out / "riepilogo.json", summary)
    print(f"\ntoken: nativa {tokens['nativa']['token_min']}-{tokens['nativa']['token_max']} "
          f"(media {tokens['nativa']['token_media']}), 448 {tokens['448']['token_min']}-{tokens['448']['token_max']} "
          f"(media {tokens['448']['token_media']}); rapporto {tokens['rapporto_448_su_nativa']}")
    print("falliti:", FAILS or "nessuno", f"({summary['durata_s']} s)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
