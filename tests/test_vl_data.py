"""Test CPU di processor e collator di Limite-VL, senza pesi e senza shard.
Senza tokenizer: dimensioni e patch delle immagini (anche contro SigLIP2), trasparenza, PackedCollator con le due code
su esempi costruiti come dal processore. Col tokenizer di Violetto: encode, prefill, rifiuti, prompt di generazione e
generation_prompt su un record LLaVA costruito qui. Su Lagrange: in un job CPU con l'ambiente del progetto.

    srun $RUN_PYTHON -B tests/test_vl_data.py
"""
from __future__ import annotations

import io
import json
import random
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from limite_vl import caricamento, pilota1_dati as dati  # noqa: E402
from limite_vl.collator import CODA_NUOVA, CODE, PackedCollator  # noqa: E402
from limite_vl.data import generation_prompt  # noqa: E402
from limite_vl.processing import (DEFAULT_MAX_PATCHES, DIAGRAM_MAX_PATCHES, EOS_ID, F1_PREFILL, IGNORE,  # noqa: E402
                                  IMAGE_PAD_ID, MAX_IMAGE_TOKENS, VISION_END_ID, VISION_START_ID, Example,
                                  LimiteVLProcessor, exact_patches, image_to_patches, image_tokens, target_size)

FAILS = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILS.append(name)


def noise(width, height, seed=0, mode="RGB"):
    rng = np.random.default_rng(seed)
    channels = len(mode)
    return Image.fromarray(rng.integers(0, 256, (height, width, channels), dtype=np.uint8), mode)


def test_target_size():
    rng = random.Random(0)
    sizes = [(1, 1), (1, 4000), (4000, 1), (336, 336), (1080, 1920), (31, 33)]
    sizes += [(rng.randint(1, 5000), rng.randint(1, 5000)) for _ in range(300)]
    bad = []
    for max_patches in (DEFAULT_MAX_PATCHES, DIAGRAM_MAX_PATCHES):
        for h, w in sizes:
            th, tw = target_size(h, w, max_patches)
            patches = (th // 16) * (tw // 16)
            if th % 32 or tw % 32 or patches > max_patches or patches // 4 > MAX_IMAGE_TOKENS or th < 32 or tw < 32:
                bad.append((h, w, max_patches, th, tw))
    check("target_size: lati multipli di 32 e budget di patch rispettato", not bad, str(bad[:3]))
    check("target_size: 336x336 -> 512x512 (256 token)", target_size(336, 336) == (512, 512))
    try:
        target_size(64, 64, 4096)
        check("target_size: rifiuta più di 768 token", False)
    except ValueError:
        check("target_size: rifiuta più di 768 token", True)


def test_patches_match_siglip2():
    from transformers.models.siglip2.image_processing_pil_siglip2 import Siglip2ImageProcessorPil

    image = noise(320, 224, seed=1)  # già a lati multipli di 32: nessun ridimensionamento
    patches, grid = image_to_patches(image, max_patches=1024)
    reference = Siglip2ImageProcessorPil(patch_size=16, max_num_patches=grid[0] * grid[1])(
        images=[image], return_tensors="np")
    ref = reference["pixel_values"][0][: grid[0] * grid[1]]
    mine = (patches.astype(np.float32) / 255.0 - 0.5) / 0.5
    check("patch: griglia come SigLIP2", tuple(reference["spatial_shapes"][0]) == grid, f"{grid}")
    check("patch: stessi valori e ordine di SigLIP2", ref.shape == mine.shape and np.abs(ref - mine).max() < 1e-6,
          f"max diff {np.abs(ref - mine).max() if ref.shape == mine.shape else ref.shape}")


def test_alpha_on_white():
    image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    patches, _ = image_to_patches(image)
    check("trasparenza su fondo bianco", int(patches.min()) == 255)


def test_encode_single_turn(proc):
    tok = proc.tokenizer
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Find x."}]},
                {"role": "assistant", "reasoning_content": "The angle is 30.", "content": "\\boxed{30}"}]
    ex = proc.encode(messages, [noise(400, 300)])
    n_img = image_tokens(ex.grids[0])
    ids, labels = ex.input_ids.tolist(), ex.labels
    check("encode: token <|image_pad|> = token dell'immagine", ids.count(IMAGE_PAD_ID) == n_img, f"{n_img}")
    check("encode: patch coerenti con la griglia", ex.patches[0].shape == (ex.grids[0][0] * ex.grids[0][1], 768))
    text = tok.decode(ids, skip_special_tokens=False)
    check("encode: system prompt e immagine prima della domanda",
          text.startswith("<|endoftext|><|im_start|>system\n") and "<|vision_end|>Find x.<|im_end|>" in text)
    target = tok.decode(ex.input_ids[labels != IGNORE].tolist(), skip_special_tokens=False)
    expected = "<think>The angle is 30.</think>\\boxed{30}<|endoftext|>"
    check("encode: label solo sulla risposta, formato di Violetto e EOS", target == expected, repr(target))
    check("encode: niente <|im_end|> dopo l'ultima risposta", not text.endswith("<|im_end|>\n<|endoftext|>"))
    first = int(np.argmax(labels != IGNORE))
    check("encode: label contigue fino alla fine", bool((labels[first:] != IGNORE).all()) and ids[-1] == EOS_ID)


def test_encode_multi_turn(proc):
    tok = proc.tokenizer
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What is shown?"}]},
                {"role": "assistant", "content": "A triangle."},
                {"role": "user", "content": "Its area?"},
                {"role": "assistant", "content": "6."}]
    ex = proc.encode(messages, [noise(64, 64)])
    labelled = ex.input_ids.copy()
    labelled[ex.labels == IGNORE] = -1
    spans, current = [], []
    for t in labelled.tolist():
        if t == -1:
            if current:
                spans.append(current)
            current = []
        else:
            current.append(t)
    if current:
        spans.append(current)
    decoded = [tok.decode(s, skip_special_tokens=False) for s in spans]
    check("multi-turno: due turni dell'assistente con label",
          decoded == ["A triangle.", "6.<|endoftext|>"], repr(decoded))
    text = tok.decode(ex.input_ids.tolist(), skip_special_tokens=False)
    check("multi-turno: <|im_end|> nella cronologia, EOS alla fine",
          "A triangle.<|im_end|>\n<|im_start|>user\nIts area?" in text and text.endswith("6.<|endoftext|>"))


def test_prefill(proc):
    tok = proc.tokenizer
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe."}]},
                {"role": "assistant", "content": "a red square", "prefill": F1_PREFILL}]
    patches = exact_patches(64, 64)
    ex = proc.encode(messages, [noise(64, 64)], max_patches=patches)
    ids = ex.input_ids.tolist()
    target = tok.decode(ex.input_ids[ex.labels != IGNORE].tolist(), skip_special_tokens=False)
    check("prefill F1: label solo su didascalia ed EOS", target == "a red square<|endoftext|>", repr(target))
    given = tok(F1_PREFILL, add_special_tokens=False)["input_ids"]
    caption = tok("a red square", add_special_tokens=False)["input_ids"]
    n = len(caption) + 1
    check("prefill F1: token del prefill e della didascalia tokenizzati a parte",
          ids[-n - len(given):-n] == given and ids[-n:-1] == caption)
    text = tok.decode(ids, skip_special_tokens=False)
    check("prefill F1: dopo l'apertura dell'assistente",
          text.endswith("<|im_start|>assistant\n<think></think>a red square<|endoftext|>"), repr(text[-60:]))
    ex = proc.encode(messages[:1], [noise(64, 64)], max_patches=patches, add_generation_prompt=True, prefill=F1_PREFILL)
    prompt = ex.input_ids.tolist()
    check("prefill F1: prompt di generazione identico al prefisso del training", prompt == ids[:-n])
    for seed, answer in enumerate(("a red square", "two blue triangles")):
        buf = io.BytesIO()
        noise(64, 64, seed).save(buf, format="PNG")
        train = dati.esempio(proc, buf.getvalue(), "Describe.", answer, "f1-prefill-vuoto")
        gen = dati.esempio(proc, buf.getvalue(), "Describe.", None, "f1-prefill-vuoto")
        gold = tok(answer, add_special_tokens=False)["input_ids"] + [EOS_ID]
        check(f"variante {seed}: stesso prompt, solo risposta ed EOS supervisionati",
              gen.input_ids.tolist() == prompt and bool((gen.labels == IGNORE).all())
              and train.input_ids.tolist() == prompt + gold and train.labels.tolist() == [IGNORE] * len(prompt) + gold)
    text = tok.decode(ex.input_ids.tolist(), skip_special_tokens=False)
    raw = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "<think>r</think>A"}]
    ids = proc.encode(raw).input_ids.tolist()
    expected = tok("<think>r</think>A", add_special_tokens=False)["input_ids"] + [EOS_ID]
    check("risposta grezza di Violetto: <think> e </think> come token singoli",
          ids[-len(expected):] == expected and expected[0] == 151665 and 151666 in expected, str(expected))
    check("prefill F1 in inferenza", text.endswith("<|im_start|>assistant\n<think></think>")
          and bool((ex.labels == IGNORE).all()))


def test_rejects(proc):
    cases = {
        "immagine dopo il testo": ([{"role": "user", "content": [{"type": "text", "text": "Q"}, {"type": "image"}]}],
                                   [noise(64, 64)]),
        "token speciale nel testo": ([{"role": "user", "content": "<|image_pad|> hi"}], []),
        "<think> nel testo dell'utente": ([{"role": "user", "content": "<think> hi"}], []),
        "numero di immagini": ([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Q"}]}], []),
        "prefill in un turno intermedio": ([{"role": "user", "content": "Q"},
                                            {"role": "assistant", "content": "A", "prefill": F1_PREFILL},
                                            {"role": "user", "content": "Q2"},
                                            {"role": "assistant", "content": "B"}], []),
    }
    for name, (messages, images) in cases.items():
        try:
            proc.encode(messages, images)
            check(f"rifiuta: {name}", False)
        except ValueError:
            check(f"rifiuta: {name}", True)


def test_generation_prompt(proc):
    ex = proc.encode([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Q"}]}],
                     [noise(64, 64)], add_generation_prompt=True)
    text = proc.tokenizer.decode(ex.input_ids.tolist(), skip_special_tokens=False)
    check("prompt di generazione: finisce con l'apertura dell'assistente, senza label",
          text.endswith("<|im_start|>assistant\n") and bool((ex.labels == IGNORE).all()))
    jpg = io.BytesIO()
    noise(96, 64, seed=4).save(jpg, "JPEG")
    files = {"json": json.dumps({"prompt": "<image>\nDescribe the image.", "caption": "a red square"}).encode(),
             "jpg": jpg.getvalue()}  # record di LLaVA-Pretrain costruito qui: loader "llava" e processore veri
    real, ref = generation_prompt(proc, "llava", "k", files)
    white, ref_white = generation_prompt(proc, "llava", "k", files, image_mode="white")
    check("generation_prompt white: stessi token e riferimento, patch tutte bianche",
          real.input_ids.tolist() == white.input_ids.tolist() and ref == ref_white == "a red square"
          and bool((white.patches[0] == 255).all()) and not bool((real.patches[0] == 255).all()))
    try:
        generation_prompt(proc, "llava", "k", files, image_mode="none")
        check("generation_prompt: rifiuta image_mode none", False)
    except ValueError:
        check("generation_prompt: rifiuta image_mode none", True)


def esempio(n, grids, seed):
    """Esempio di n token costruito come dal processore: per ogni griglia <|vision_start|>, una serie di <|image_pad|>
    lunga image_tokens(griglia) e <|vision_end|>, poi testo con label; patch uint8 casuali della forma della griglia."""
    rng = np.random.default_rng(seed)
    prompt = [t for g in grids for t in [VISION_START_ID] + [IMAGE_PAD_ID] * image_tokens(g) + [VISION_END_ID]]
    ids = np.array(prompt + rng.integers(0, 1000, n - len(prompt)).tolist(), dtype=np.int32)
    labels = ids.copy()
    labels[:len(prompt)] = IGNORE
    patches = [rng.integers(0, 256, (g[0] * g[1], 768), dtype=np.uint8) for g in grids]
    return Example(ids, labels, patches, list(grids))


def test_collator():
    a, b, c = esempio(100, [(4, 6)], 1), esempio(50, [(2, 2), (6, 4)], 2), esempio(30, [(4, 4)], 3)
    images = a.patches + b.patches + c.patches
    n = [len(p) for p in images]
    for coda in CODE:
        batch = PackedCollator(256, coda=coda)([[a, b], [c]])
        pos, ids, labels = batch["position_ids"], batch["input_ids"], batch["labels"]
        check(f"collate {coda}: forme", tuple(ids.shape) == (2, 256) and batch["pixel_values"].shape[0] == 4)
        check(f"collate {coda}: ID e label degli esempi nell'ordine della riga",
              ids[0, :150].tolist() == a.input_ids.tolist() + b.input_ids.tolist()
              and labels[0, :150].tolist() == a.labels.tolist() + b.labels.tolist()
              and ids[1, :30].tolist() == c.input_ids.tolist() and labels[1, :30].tolist() == c.labels.tolist())
        check(f"collate {coda}: posizioni ripartono a ogni esempio e nella coda di una riga impacchettata",
              pos[0, :100].tolist() == list(range(100)) and pos[0, 100:150].tolist() == list(range(50))
              and pos[0, 150:].tolist() == list(range(106)))
        single = list(range(256)) if coda == CODA_NUOVA else list(range(30)) + list(range(226))
        check(f"collate {coda}: coda della riga con un solo esempio", pos[1].tolist() == single)
        check(f"collate {coda}: coda con EOS e label ignorate",
              bool((ids[0, 150:] == EOS_ID).all() and (ids[1, 30:] == EOS_ID).all())
              and bool((labels[0, 150:] == IGNORE).all() and (labels[1, 30:] == IGNORE).all()))
        check(f"collate {coda}: immagini in ordine di apparizione",
              [tuple(s) for s in batch["spatial_shapes"].tolist()] == a.grids + b.grids + c.grids)
        pixels, mask = batch["pixel_values"].numpy(), batch["pixel_attention_mask"]
        check(f"collate {coda}: patch e maschera di ogni immagine, padding a zero",
              mask.sum(1).tolist() == n and all((pixels[k, :n[k]] == p).all() and not pixels[k, n[k]:].any()
                                                for k, p in enumerate(images)))


if __name__ == "__main__":
    test_target_size()
    test_patches_match_siglip2()
    test_alpha_on_white()
    test_collator()
    if os.environ.get("LIMITE_TEST_ASSET") == "1":
        violetto = caricamento.snapshot_violetto()
        if violetto.is_dir():
            processor = LimiteVLProcessor.from_pretrained(str(violetto))
            test_encode_single_turn(processor)
            test_encode_multi_turn(processor)
            test_prefill(processor)
            test_rejects(processor)
            test_generation_prompt(processor)
        else:
            check("tokenizer di Violetto presente", False, str(violetto))
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
