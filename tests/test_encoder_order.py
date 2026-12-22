#!/usr/bin/env python3
"""Ordine delle patch dal processore al proiettore: SigLIP2 riga per riga, Kanana-2 (tiny e medium) per blocchi 2x2
(modeling.PATCH_ORDER).

Su immagini a patch numerate verifica pixel, gruppi 2×2, padding, feature e proiezioni FP32 e le posizioni di
SigLIP2. Con gli snapshot locali verifica anche i file e le posizioni di Kanana, il processore ufficiale, una
perturbazione su tiny a pesi casuali e LimiteVLProcessor col tokenizer di Violetto. Solo CPU, nessun peso letto."""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from limite_vl import caricamento, kanana_code, modeling, processing  # noqa: E402
from limite_vl.collator import PackedCollator  # noqa: E402
from limite_vl.processing import IGNORE, IMAGE_PAD_ID, MERGE, PATCH_SIZE, Example  # noqa: E402

FAILS = []
ID_BASE = 1000  # zona lineare della GELU
GRIDS = ((22, 30), (20, 28), (12, 20))


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


def raises(fn, exc=Exception) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def normalized(patches_u8: np.ndarray) -> torch.Tensor:
    """Come LimiteVLForConditionalGeneration._encode_groups: (x/255 - 0.5) / 0.5 in float32."""
    return (torch.from_numpy(patches_u8).float() / 255.0 - modeling.PIXEL_MEAN) / modeling.PIXEL_STD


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
    torch.manual_seed(0)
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


def test_patch_orders():
    rows, cols = 6, 10
    image = numbered_image(rows, cols)
    n = processing.exact_patches(image.height, image.width)
    for order in processing.PATCH_ORDERS:
        p, g = processing.image_to_patches(image, n, order)
        check(f"image_to_patches({order}): griglia {g}, numeri nell'ordine atteso",
              g == (rows, cols) and np.array_equal(ids_of(p), expected_ids(rows, cols, order)))
        check(f"image_to_patches({order}): pixel della patch riga per riga, canali in fondo",
              bool((p[:, 2::3] == np.arange(PATCH_SIZE * PATCH_SIZE)).all()))
    blocks = expected_ids(rows, cols, "blocks")
    check("ordine per blocchi: 4 patch consecutive formano un blocco 2x2, blocchi riga per riga",
          blocks[:8].tolist() == [0, 1, 10, 11, 2, 3, 12, 13])
    check("image_to_patches: ordine sconosciuto rifiutato", raises(lambda: processing.image_to_patches(image, n, "cols"),
                                                                   ValueError))
    # non regressione: l'ordine di default è quello di prima (SigLIP2)
    rgb = np.random.RandomState(0).randint(0, 256, (96, 160, 3), dtype=np.uint8)
    p, g = processing.image_to_patches(Image.fromarray(rgb), processing.exact_patches(96, 160))
    old = rgb.reshape(6, PATCH_SIZE, 10, PATCH_SIZE, 3).transpose(0, 2, 1, 3, 4).reshape(60, -1)
    check("image_to_patches: default uguale all'implementazione precedente", np.array_equal(p, old))
    for order in processing.PATCH_ORDERS:
        patches, _ = processing.image_to_patches(Image.fromarray(rgb), 60, order)
        ordered = patches[np.argsort(expected_ids(*g, order))]
        pixels = ordered.reshape(*g, PATCH_SIZE, PATCH_SIZE, 3).transpose(0, 2, 1, 3, 4)
        check(f"ricomposizione {order}: pixel originali", np.array_equal(pixels.reshape(rgb.shape), rgb))


def test_posizioni_siglip2():
    from transformers.models.siglip2.modeling_siglip2 import Siglip2VisionEmbeddings

    rows, cols = GRIDS[0]
    patches, grid = processing.image_to_patches(numbered_image(rows, cols), rows * cols, "rows")
    axis = torch.arange(16, dtype=torch.float32)
    base = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1)
    pos = Siglip2VisionEmbeddings.resize_positional_embeddings(base, torch.tensor([grid]), rows * cols)[0]
    r, c = divmod(ids_of(patches), cols)
    for name, coord, index, line in (("riga", pos[:, 0], r, pos[::cols, 0]), ("colonna", pos[:, 1], c, pos[:cols, 1])):
        check(f"SigLIP2: posizione ridimensionata coerente con la {name} della patch",
              (coord - line[index]).abs().max() < 1e-4 and line.diff().min() > 0.1)


def test_shuffle():
    rows, cols = 6, 10
    shapes = torch.tensor([[rows, cols]])
    expected = expected_groups(rows, cols)
    for order in ("rows", "blocks"):
        feats = torch.tensor(expected_ids(rows, cols, order), dtype=torch.float32).view(1, -1, 1)
        proj = modeling.PixelShuffleProjector(1, 8, 16, order=order)
        got = proj.shuffle(feats, shapes).long().numpy()
        check(f"shuffle({order}): gruppi 2x2 dalle coordinate, token riga per riga", np.array_equal(got, expected))
        other = modeling.PixelShuffleProjector(1, 8, 16, order="blocks" if order == "rows" else "rows")
        wrong = other.shuffle(feats, shapes).long().numpy()
        check(f"shuffle: feature {order} raggruppate come {other.order} danno gruppi sbagliati con la stessa forma",
              wrong.shape == expected.shape and not np.array_equal(wrong, expected))
    # più canali: ogni token concatena le 4 patch nell'ordine (0,0), (0,1), (1,0), (1,1)
    ids = expected_ids(rows, cols, "blocks")
    feats = torch.tensor(np.stack([ids, ids // cols, ids % cols], -1), dtype=torch.float32).unsqueeze(0)
    tok = modeling.PixelShuffleProjector(3, 8, 16, order="blocks").shuffle(feats, shapes).view(-1, 4, 3)
    check("shuffle(blocks), 3 canali: righe e colonne dentro il token", tok[0, :, 1:].long().tolist() == [[0, 0], [0, 1],
                                                                                                          [1, 0], [1, 1]])
    # non regressione: "rows" uguale all'implementazione precedente su feature a caso con padding
    x = torch.randn(2, 70, 5)
    sh = torch.tensor([[6, 10], [4, 8]])
    old = torch.cat([x[i, : r * c].view(r // 2, 2, c // 2, 2, -1).permute(0, 2, 1, 3, 4).reshape((r // 2) * (c // 2), -1)
                     for i, (r, c) in enumerate(sh.tolist())])
    check("shuffle(rows): uguale all'implementazione precedente",
          torch.equal(modeling.PixelShuffleProjector(5, 8, 16).shuffle(x, sh), old))
    check("PixelShuffleProjector: ordine sconosciuto rifiutato",
          raises(lambda: modeling.PixelShuffleProjector(5, 8, 16, order="cols"), ValueError))


def test_kanana_patches():
    u8 = np.random.RandomState(1).randint(0, 256, (7, PATCH_SIZE * PATCH_SIZE * 3), dtype=np.uint8)
    norm = normalized(u8)
    k = modeling.kanana_patches(norm, 2).view(7, 3, 2, PATCH_SIZE, PATCH_SIZE)
    ref = norm.view(7, PATCH_SIZE, PATCH_SIZE, 3).permute(0, 3, 1, 2)
    check("kanana_patches: canali, fotogrammi ripetuti, righe e colonne",
          torch.equal(k[:, :, 0], ref) and torch.equal(k[:, :, 1], ref))
    check("kanana_patches: lavora anche con il batch (B, P, 768)",
          torch.equal(modeling.kanana_patches(norm.view(1, 7, -1), 2)[0], modeling.kanana_patches(norm, 2)))


def test_encode_images():
    images = [numbered_image(r, c, 10000 * i) for i, (r, c) in enumerate(GRIDS)]
    expected = np.concatenate([expected_groups(r, c, 10000 * i) for i, (r, c) in enumerate(GRIDS)]) + ID_BASE
    for model_type, order in (("siglip2_vision_model", "rows"), (kanana_code.MODEL_TYPE, "blocks")):
        model = vl_model(IdVision(model_type))
        copy_projector(model)
        check(f"modello con {model_type}: ordine {model.patch_order}, proiettore {model.projector.order}",
              model.patch_order == order == model.projector.order)
        batch = batch_of(images, order)
        for cap in (None, 1000, 32768):
            got = encode(model, batch, cap)[:, :4].round().long().numpy()
            check(f"encode_images {order}, gruppi al più {cap}: gruppi 2x2 attesi nell'ordine delle immagini",
                  got.shape == expected.shape and np.array_equal(got, expected))
        model.projector.order = "rows" if order == "blocks" else "blocks"
        wrong = encode(model, batch)[:, :4].round().long().numpy()
        check(f"encode_images: feature {order} col proiettore {model.projector.order} sbagliano a parità di forme",
              wrong.shape == expected.shape and (wrong != expected).any(1).mean() > 0.9)
    check("modello: encoder sconosciuto rifiutato",
          raises(lambda: vl_model(IdVision("clip_vision_model")), KeyError))


def test_single_batch():
    # L'immagine più lunga viene prima. L'encoder le riceve in ordine crescente, con padding sulla corta.
    images = [numbered_image(4, 8), numbered_image(6, 4, 100)]
    for model_type, order in (("siglip2_vision_model", "rows"), (kanana_code.MODEL_TYPE, "blocks")):
        torch.manual_seed(0)
        cfg = modeling.VLConfig("-", "-", projector_hidden=64, vision_precision="fp32",
                                vision_token_rows=False, image_value_embeds="token")
        model = modeling.LimiteVLForConditionalGeneration(cfg, StubLM(16), IdVision(model_type, "pixel")).eval()
        singles = [batch_of([image], order) for image in images]
        features = []
        with model.projector.register_forward_pre_hook(lambda _, args: features.append(args[0])):
            batch = encode(model, batch_of(images, order), None)
            alone = [encode(model, single) for single in singles]
        together = batch.split([len(x) for x in alone])
        padded, *individual = features
        for i, single in enumerate(singles):
            pixels = single["pixel_values"][0].float()
            check(f"{order}, immagine {i}: stesse feature senza padding, nell'ordine delle patch",
                  torch.equal(individual[i][0], pixels) and torch.equal(padded[1 - i, :len(pixels)], pixels))
            ref = alone[i].double()
            error = (ref - together[i].double()).norm() / ref.norm().clamp(min=1e-30)
            check(f"{order}, immagine {i}: proiezione FP32 singola e in batch, ordine conservato",
                  alone[i].dtype == batch.dtype == torch.float32 and error <= 1e-6, float(error))


def test_snapshots():
    sig = caricamento.snapshot_encoder("siglip2")
    if (sig / "config.json").is_file():
        with torch.device("meta"):
            v = modeling.load_vision_tower(str(sig), torch.float32, weights=False)
        check("SigLIP2 senza pesi: model_type e ordine riga per riga",
              modeling.vision_model_type(str(sig)) == "siglip2" and modeling.PATCH_ORDER[v.config.model_type] == "rows")

    if not os.environ.get("HF_HOME"):
        print("salto Kanana: HF_HOME non impostata")
        return
    snaps = {}
    for name, repo in caricamento.KANANA.items():
        path = caricamento.snapshot_encoder(name)
        if not path.is_dir():
            print(f"salto {name}: snapshot assente")
            continue
        check(f"{name}: configurazione e impronte", kanana_code.verify(path) == repo
              and modeling.vision_model_type(str(path)) == kanana_code.MODEL_TYPE)
        snaps[name] = path
    if not snaps:
        return
    # Codice e processore identici per i due encoder. La controprova usa solo i file letti da verify.
    snap = snaps.get("kanana-tiny") or snaps["kanana-medium"]
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp)
        for name in (*kanana_code.PINNED_SHA256, "config.json"):
            shutil.copyfile(snap / name, bad / name)
        repo = kanana_code.verify(bad)
        with (bad / "modeling_kanana2_ve.py").open("ab") as fh:
            fh.write(b"\n# alterato\n")
        check("Kanana: file alterato rifiutato, originale intatto",
              raises(lambda: kanana_code.verify(bad), RuntimeError) and kanana_code.verify(snap) == repo)
    proc = kanana_code.image_processor(snap)
    image = numbered_image(*GRIDS[0])
    out = proc.preprocess(image, return_tensors="pt")
    ours, grid = processing.image_to_patches(image, processing.exact_patches(image.height, image.width), "blocks")
    diff = float((out["pixel_values"] - modeling.kanana_patches(normalized(ours), proc.temporal_patch_size)).abs().max())
    check("processore ufficiale di Kanana = percorso del progetto sulla griglia numerata",
          out["image_grid_thw"][0].tolist() == [1, *grid] and diff <= 1e-6, f"{diff:.1e}")
    for name, path in snaps.items():
        side = math.isqrt(json.loads((path / "config.json").read_text())["num_position_embeddings"])
        _, _, coords = kanana_code.load(path).image_position_tables(*grid, MERGE, side)
        r, c = divmod(ids_of(ours), grid[1])
        check(f"{name}: coordinate RoPE delle patch del processore",
              np.array_equal(coords[0].numpy(), r) and np.array_equal(coords[1].numpy(), c))
    if "kanana-tiny" not in snaps:
        return
    torch.manual_seed(0)
    vision = modeling.load_kanana_vision(str(snap), torch.float32, weights=False)
    model = vl_model(vision, str(snap))
    rows, cols = 12, 20
    base = np.asarray(numbered_image(rows, cols)).copy()
    tok0 = encode(model, batch_of([Image.fromarray(base)], "blocks"))
    r, c = 7, 13
    base[r * PATCH_SIZE:(r + 1) * PATCH_SIZE, c * PATCH_SIZE:(c + 1) * PATCH_SIZE] ^= 0xFF
    tok1 = encode(model, batch_of([Image.fromarray(base)], "blocks"))
    want = (r // MERGE) * (cols // MERGE) + c // MERGE
    check("Kanana tiny a pesi casuali: cambiando una patch cambia di più il token del suo blocco",
          int((tok1 - tok0).norm(dim=-1).argmax()) == want, f"atteso {want}")


def test_processor():
    violetto = caricamento.snapshot_violetto()
    if not (violetto / "tokenizer_config.json").is_file():
        print("salto test_processor: tokenizer di Violetto assente")
        return
    proc = processing.LimiteVLProcessor.from_pretrained(str(violetto), patch_order="blocks")
    image = numbered_image(6, 10)
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Which patch?"}]},
            {"role": "assistant", "content": "0"}]
    ex = proc.encode(msgs, [image], max_patches=processing.exact_patches(image.height, image.width))
    check("LimiteVLProcessor(patch_order='blocks'): patch per blocchi e 15 token immagine",
          np.array_equal(ids_of(ex.patches[0]), expected_ids(6, 10, "blocks"))
          and int((ex.input_ids == processing.IMAGE_PAD_ID).sum()) == 15)
    rows = processing.LimiteVLProcessor.from_pretrained(str(violetto)).encode(
        msgs, [image], max_patches=processing.exact_patches(image.height, image.width))
    check("LimiteVLProcessor: default riga per riga, stessi token",
          np.array_equal(ids_of(rows.patches[0]), expected_ids(6, 10, "rows"))
          and np.array_equal(rows.input_ids, ex.input_ids))
    check("LimiteVLProcessor: ordine sconosciuto rifiutato",
          raises(lambda: processing.LimiteVLProcessor(proc.tokenizer, patch_order="cols"), ValueError))


if __name__ == "__main__":
    test_patch_orders()
    test_posizioni_siglip2()
    test_shuffle()
    test_kanana_patches()
    test_encode_images()
    test_single_batch()
    test_snapshots()
    test_processor()
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
