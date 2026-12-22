#!/usr/bin/env python3
"""Ordine delle patch dal processore al proiettore: SigLIP2 riga per riga, Kanana-2 (tiny e medium) per blocchi 2x2
(modeling.PATCH_ORDER).

Senza pesi né file esterni: immagini a patch numerate di scripts/pilota1_encoder_cpu.py, processing.image_to_patches nei
due ordini, PixelShuffleProjector.shuffle, modeling.kanana_patches, encode_images con PackedCollator e un encoder finto,
casi negativi e confronto del percorso SigLIP2 con l'implementazione precedente. Se in $HF_HOME ci sono gli snapshot
fissati: kanana_code (verifica, file alterato rifiutato, tiny a pesi casuali con una prova di perturbazione), processore
ufficiale di Kanana e sue tabelle di posizione, load_vision_tower senza pesi; col tokenizer di Violetto nel progetto,
LimiteVLProcessor con patch_order. Importa torch: solo in un job (slurm/pilota1_encoder_cpu.sbatch) o sul portatile."""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pilota1_encoder_cpu as job  # noqa: E402
from limite_vl import kanana_code, modeling, processing  # noqa: E402
from limite_vl.processing import MERGE, PATCH_SIZE  # noqa: E402

FAILS = []
VIOLETTO = ROOT / "hf/hub/models--paradigma-inc--limite-1b-violetto/snapshots/b1f3d572ccacb6919f4d64c321b70ba034ddaef2"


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


def test_patch_orders():
    rows, cols = 6, 10
    image = job.numbered_image(rows, cols)
    n = processing.exact_patches(image.height, image.width)
    for order in processing.PATCH_ORDERS:
        p, g = processing.image_to_patches(image, n, order)
        check(f"image_to_patches({order}): griglia {g}, numeri nell'ordine atteso",
              g == (rows, cols) and np.array_equal(job.ids_of(p), job.expected_ids(rows, cols, order)))
        check(f"image_to_patches({order}): pixel della patch riga per riga, canali in fondo",
              bool((p[:, 2::3] == np.arange(PATCH_SIZE * PATCH_SIZE)).all()))
    blocks = job.expected_ids(rows, cols, "blocks")
    check("ordine per blocchi: 4 patch consecutive formano un blocco 2x2, blocchi riga per riga",
          blocks[:8].tolist() == [0, 1, 10, 11, 2, 3, 12, 13])
    check("image_to_patches: ordine sconosciuto rifiutato", raises(lambda: processing.image_to_patches(image, n, "cols"),
                                                                   ValueError))
    # non regressione: l'ordine di default è quello di prima (SigLIP2)
    rgb = np.random.RandomState(0).randint(0, 256, (96, 160, 3), dtype=np.uint8)
    p, g = processing.image_to_patches(Image.fromarray(rgb), processing.exact_patches(96, 160))
    old = rgb.reshape(6, PATCH_SIZE, 10, PATCH_SIZE, 3).transpose(0, 2, 1, 3, 4).reshape(60, -1)
    check("image_to_patches: default uguale all'implementazione precedente", np.array_equal(p, old))
    check("ricomposizione: rows_to_image e blocks_to_image invertono i due ordini",
          np.array_equal(job.rows_to_image(p, g), rgb)
          and np.array_equal(job.blocks_to_image(processing.image_to_patches(Image.fromarray(rgb), 60, "blocks")[0], g), rgb))


def test_shuffle():
    rows, cols = 6, 10
    shapes = torch.tensor([[rows, cols]])
    expected = job.expected_groups(rows, cols)
    for order in ("rows", "blocks"):
        feats = torch.tensor(job.expected_ids(rows, cols, order), dtype=torch.float32).view(1, -1, 1)
        proj = modeling.PixelShuffleProjector(1, 8, 16, order=order)
        got = proj.shuffle(feats, shapes).long().numpy()
        check(f"shuffle({order}): gruppi 2x2 dalle coordinate, token riga per riga", np.array_equal(got, expected))
        other = modeling.PixelShuffleProjector(1, 8, 16, order="blocks" if order == "rows" else "rows")
        wrong = other.shuffle(feats, shapes).long().numpy()
        check(f"shuffle: feature {order} raggruppate come {other.order} danno gruppi sbagliati con la stessa forma",
              wrong.shape == expected.shape and not np.array_equal(wrong, expected))
    # più canali: ogni token concatena le 4 patch nell'ordine (0,0), (0,1), (1,0), (1,1)
    ids = job.expected_ids(rows, cols, "blocks")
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
    norm = job.normalized(u8)
    k = modeling.kanana_patches(norm, 2).view(7, 3, 2, PATCH_SIZE, PATCH_SIZE)
    ref = norm.view(7, PATCH_SIZE, PATCH_SIZE, 3).permute(0, 3, 1, 2)
    check("kanana_patches: canali, fotogrammi ripetuti, righe e colonne",
          torch.equal(k[:, :, 0], ref) and torch.equal(k[:, :, 1], ref))
    check("kanana_patches: lavora anche con il batch (B, P, 768)",
          torch.equal(modeling.kanana_patches(norm.view(1, 7, -1), 2)[0], modeling.kanana_patches(norm, 2)))


def test_encode_images():
    images = [job.numbered_image(r, c, 10000 * i) for i, (r, c) in enumerate(job.GRIDS)]
    expected = np.concatenate([job.expected_groups(r, c, 10000 * i) for i, (r, c) in enumerate(job.GRIDS)]) + job.ID_BASE
    for model_type, order in (("siglip2_vision_model", "rows"), (kanana_code.MODEL_TYPE, "blocks")):
        model = job.vl_model(job.IdVision(model_type))
        job.copy_projector(model)
        check(f"modello con {model_type}: ordine {model.patch_order}, proiettore {model.projector.order}",
              model.patch_order == order == model.projector.order)
        batch = job.batch_of(images, order)
        for cap in (None, 1000, 32768):
            got = job.encode(model, batch, cap)[:, :4].round().long().numpy()
            check(f"encode_images {order}, gruppi al più {cap}: gruppi 2x2 attesi nell'ordine delle immagini",
                  got.shape == expected.shape and np.array_equal(got, expected))
        model.projector.order = "rows" if order == "blocks" else "blocks"
        wrong = job.encode(model, batch)[:, :4].round().long().numpy()
        check(f"encode_images: feature {order} col proiettore {model.projector.order} sbagliano a parità di forme",
              wrong.shape == expected.shape and (wrong != expected).any(1).mean() > 0.9)
    check("modello: encoder sconosciuto rifiutato",
          raises(lambda: job.vl_model(job.IdVision("clip_vision_model")), KeyError))


def test_single_batch():
    # L'immagine più lunga viene prima. L'encoder le riceve in ordine crescente, con padding sulla corta.
    images = [job.numbered_image(4, 8), job.numbered_image(6, 4, 100)]
    for model_type, order in (("siglip2_vision_model", "rows"), (kanana_code.MODEL_TYPE, "blocks")):
        torch.manual_seed(0)
        cfg = modeling.VLConfig("-", "-", projector_hidden=64, vision_precision="fp32",
                                vision_token_rows=False, image_value_embeds="token")
        model = modeling.LimiteVLForConditionalGeneration(cfg, job.StubLM(16), job.IdVision(model_type, "pixel")).eval()
        singles = [job.batch_of([image], order) for image in images]
        features = []
        with model.projector.register_forward_pre_hook(lambda _, args: features.append(args[0])):
            batch = job.encode(model, job.batch_of(images, order), None)
            alone = [job.encode(model, single) for single in singles]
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
    if not os.environ.get("HF_HOME"):
        print("salto test_snapshots: HF_HOME non impostata")
        return
    snaps = {name: kanana_code.snapshot(repo) for name, repo in job.KANANA.items()}
    if not all(s.is_dir() for s in snaps.values()):
        print("salto test_snapshots: snapshot di Kanana-2 assenti in HF_HOME")
        return
    check("kanana_code: medium e tiny riconosciuti dal config.json",
          {n: kanana_code.verify(s) for n, s in snaps.items()} == job.KANANA)
    check("modeling.vision_model_type: Kanana-2", all(modeling.vision_model_type(str(s)) == kanana_code.MODEL_TYPE
                                                      for s in snaps.values()))
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / "snap"
        shutil.copytree(snaps["tiny"], bad)
        target = bad / "modeling_kanana2_ve.py"
        data = target.read_bytes()
        target.unlink()
        target.write_bytes(data + b"\n# alterato\n")
        check("kanana_code: file alterato rifiutato", raises(lambda: kanana_code.verify(bad), RuntimeError))
    proc = kanana_code.image_processor(snaps["tiny"])
    image = job.numbered_image(*job.GRIDS[0])
    out = proc.preprocess(image, return_tensors="pt")
    ours, grid = processing.image_to_patches(image, processing.exact_patches(image.height, image.width), "blocks")
    diff = float((out["pixel_values"] - modeling.kanana_patches(job.normalized(ours), proc.temporal_patch_size)).abs().max())
    check("processore ufficiale di Kanana = percorso del progetto sulla griglia numerata",
          out["image_grid_thw"][0].tolist() == [1, *grid] and diff <= job.TOL, f"{diff:.1e}")
    torch.manual_seed(0)
    vision = modeling.load_kanana_vision(str(snaps["tiny"]), torch.float32, weights=False)
    model = job.vl_model(vision, str(snaps["tiny"]))
    rows, cols = 12, 20
    base = np.asarray(job.numbered_image(rows, cols)).copy()
    tok0 = job.encode(model, job.batch_of([Image.fromarray(base)], "blocks"))
    r, c = 7, 13
    base[r * PATCH_SIZE:(r + 1) * PATCH_SIZE, c * PATCH_SIZE:(c + 1) * PATCH_SIZE] ^= 0xFF
    tok1 = job.encode(model, job.batch_of([Image.fromarray(base)], "blocks"))
    want = (r // MERGE) * (cols // MERGE) + c // MERGE
    check("Kanana tiny a pesi casuali: cambiando una patch cambia di più il token del suo blocco",
          int((tok1 - tok0).norm(dim=-1).argmax()) == want, f"atteso {want}")
    sig = job.hf_snapshot(job.SIGLIP_REPO, job.SIGLIP_REVISION)
    if (sig / "config.json").is_file():
        v = modeling.load_vision_tower(str(sig), torch.float32, weights=False)
        check("SigLIP2 senza pesi: model_type e ordine riga per riga",
              modeling.vision_model_type(str(sig)) == "siglip2" and modeling.PATCH_ORDER[v.config.model_type] == "rows")


def test_processor():
    if not (VIOLETTO / "tokenizer_config.json").is_file():
        print("salto test_processor: tokenizer di Violetto assente")
        return
    proc = processing.LimiteVLProcessor.from_pretrained(str(VIOLETTO), patch_order="blocks")
    image = job.numbered_image(6, 10)
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Which patch?"}]},
            {"role": "assistant", "content": "0"}]
    ex = proc.encode(msgs, [image], max_patches=processing.exact_patches(image.height, image.width))
    check("LimiteVLProcessor(patch_order='blocks'): patch per blocchi e 15 token immagine",
          np.array_equal(job.ids_of(ex.patches[0]), job.expected_ids(6, 10, "blocks"))
          and int((ex.input_ids == processing.IMAGE_PAD_ID).sum()) == 15)
    rows = processing.LimiteVLProcessor.from_pretrained(str(VIOLETTO)).encode(
        msgs, [image], max_patches=processing.exact_patches(image.height, image.width))
    check("LimiteVLProcessor: default riga per riga, stessi token",
          np.array_equal(job.ids_of(rows.patches[0]), job.expected_ids(6, 10, "rows"))
          and np.array_equal(rows.input_ids, ex.input_ids))
    check("LimiteVLProcessor: ordine sconosciuto rifiutato",
          raises(lambda: processing.LimiteVLProcessor(proc.tokenizer, patch_order="cols"), ValueError))


if __name__ == "__main__":
    test_patch_orders()
    test_shuffle()
    test_kanana_patches()
    test_encode_images()
    test_single_batch()
    test_snapshots()
    test_processor()
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
