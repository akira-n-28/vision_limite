#!/usr/bin/env python3
"""Test CPU di scripts/pilota1_minibatch.py senza Violetto né pesi.

Usa un decoder finto con le interfacce che servono a LimiteVLForConditionalGeneration (embedding, value embeddings,
forward con last_hidden_state, logit con soft-capping) e un mescolamento causale, così la loss dipende dai token
immagine. Gli encoder finti vengono da scripts/pilota1_encoder_cpu.py, nei due ordini. Controlla:
- il passo: loss, gradienti, congelamento e aggiornamento;
- un caso negativo, cioè un decoder lasciato addestrabile;
- il confronto fra immagine da sola e nel minibatch, con le immagini in qualunque ordine di lunghezza;
- le statistiche di scala.
Importa torch: solo in un job (slurm/pilota1_minibatch.sbatch) o sul portatile."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pilota1_encoder_cpu as cpu_job  # noqa: E402
import pilota1_minibatch as job  # noqa: E402
from limite_vl import modeling, processing  # noqa: E402
from limite_vl.processing import EOS_ID, IGNORE, IMAGE_PAD_ID, VISION_END_ID, VISION_START_ID, Example  # noqa: E402

FAILS = []
VOCAB = 151_680  # copre gli id di Violetto usati qui (token visivi 151652-151655, <think> 151665)
CPU = torch.device("cpu")


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


class StubInner(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, hidden)
        self.value_embeds = nn.Embedding(VOCAB, hidden)
        self.mix = nn.Linear(hidden, hidden)

    def forward(self, input_ids, attention_mask=None, position_ids=None, past_key_values=None, use_cache=False,
                return_dict=True):
        x = self.embed_tokens(input_ids) + 0.1 * self.value_embeds(input_ids)
        steps = torch.arange(1, x.shape[1] + 1, dtype=x.dtype).view(1, -1, 1)
        h = torch.cumsum(self.mix(x), dim=1) / steps  # ogni posizione vede le precedenti, token immagine compresi
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
        return SimpleNamespace(last_hidden_state=h, past_key_values=None)


class StubLM(nn.Module):
    def __init__(self, hidden: int = 16):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden, _attn_implementation="eager")
        self.model = StubInner(hidden)
        self.lm_head = nn.Linear(hidden, VOCAB, bias=False)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def _softcapped_logits(self, h):
        return 15.0 * torch.tanh(self.lm_head(h) / 15.0)


def stub_model(model_type: str) -> modeling.LimiteVLForConditionalGeneration:
    torch.manual_seed(0)
    config = modeling.VLConfig(decoder_path="-", vision_path="-", projector_hidden=64)
    return modeling.LimiteVLForConditionalGeneration(config, StubLM(), cpu_job.IdVision(model_type, "pixel"))


def example(image: Image.Image, order: str, answer: list[int]) -> Example:
    p, g = processing.image_to_patches(image, processing.exact_patches(image.height, image.width), order)
    n = processing.image_tokens(g)
    prompt = [151644, 872, 198, VISION_START_ID] + [IMAGE_PAD_ID] * n + [VISION_END_ID, 3838, 374, 30, 151645, 198,
                                                                        151644, 77091, 198, 151665, 151666]
    ids = prompt + answer + [EOS_ID]
    labels = [IGNORE] * len(prompt) + answer + [EOS_ID]
    return Example(np.asarray(ids, np.int32), np.asarray(labels, np.int32), [p], [g])


def images():
    rng = np.random.RandomState(0)
    return [Image.fromarray(rng.randint(0, 256, (h, w, 3), dtype=np.uint8)) for h, w in ((96, 64), (64, 128))]


def collect():
    out = []

    def fn(label, ok, detail=""):
        out.append((label, bool(ok)))
        return bool(ok)

    return out, fn


def test_train_step():
    for model_type, order in (("siglip2_vision_model", "rows"), ("kanana2_vision_encoder", "blocks")):
        model = stub_model(model_type)
        imgs = images()
        batch = job.collate([example(imgs[0], order, [7, 8, 9]), example(imgs[1], order, [10, 11])])
        results, fn = collect()
        out = job.train_step(model, batch, CPU, fn)
        failed = [label for label, ok in results if not ok]
        check(f"passo {order}: tutti i controlli superati", not failed and len(results) >= 9, failed)
        check(f"passo {order}: loss finita, prima e dopo il passo", np.isfinite(out["loss"]) and
              np.isfinite(out["loss_dopo_il_passo"]), f"{out['loss']:.4f} -> {out['loss_dopo_il_passo']:.4f}")
        check(f"passo {order}: parametri addestrabili = proiettore + 2 righe da {model.language_model.config.hidden_size}",
              out["parametri_addestrabili"] == sum(p.numel() for p in model.projector.parameters()) + 2 * 16)


def test_train_step_negative():
    model = stub_model("kanana2_vision_encoder")
    set_trainable = model.set_trainable

    def wrong(phase):  # un decoder lasciato addestrabile per errore
        set_trainable(phase)
        model.language_model.model.mix.requires_grad_(True)

    model.set_trainable = wrong
    imgs = images()
    batch = job.collate([example(imgs[0], "blocks", [7, 8, 9]), example(imgs[1], "blocks", [10, 11])])
    results, fn = collect()
    job.train_step(model, batch, CPU, fn)
    failed = {label for label, ok in results if not ok}
    check("passo, caso negativo: il decoder addestrabile fa fallire i controlli di congelamento",
          {"solo proiettore e righe visive addestrabili", "encoder e Violetto congelati (requires_grad falso)",
           "encoder e Violetto identici bit per bit dopo il passo"} <= failed, sorted(failed))


def test_compare_features():
    for model_type, order in (("siglip2_vision_model", "rows"), ("kanana2_vision_encoder", "blocks")):
        model = stub_model(model_type).eval()
        imgs = images()[::-1]  # la più lunga per prima: encode_images riordina per lunghezza
        batch = job.collate([example(imgs[0], order, [7]), example(imgs[1], order, [8])])
        res = job.compare_features(model, batch, CPU, "fp32", ["a", "b"])
        summary = res["riepilogo"]["immagini"]
        # l'encoder finto è esatto; il proiettore differisce solo per l'arrotondamento della GEMM con più righe
        check(f"confronto {order}: da sola e nel minibatch, encoder identico e proiettore entro 1e-6, ordine conservato",
              all(v["finite"] and v["scarto_encoder"]["max_assoluto"] == 0 and v["scarto_proiettore"]["relativo"] <= 1e-6
                  for v in summary.values()),
              {k: (v["scarto_encoder"]["max_assoluto"], v["scarto_proiettore"]["relativo"]) for k, v in summary.items()})
        p0 = processing.image_to_patches(imgs[0], processing.exact_patches(imgs[0].height, imgs[0].width), order)[0]
        check(f"confronto {order}: le feature della prima immagine sono i suoi pixel, nel suo ordine",
              torch.equal(res["da_sola"][0][0][0], torch.from_numpy(p0).float())
              and torch.equal(res["insieme"][0][0], torch.from_numpy(p0).float()))
        check(f"confronto {order}: la precisione del modello torna quella di prima", model.config.vision_precision == "tf32")


def test_scale_stats():
    x = torch.full((4, 8), 2.0)
    s = job.scale_stats(x)
    check("scale_stats: rms, norma per riga e canali", abs(s["rms"] - 2) < 1e-12 and abs(s["norma_riga"]["mediana"] - 2 * 8 ** 0.5)
          < 1e-9 and s["rms_canale"]["max_su_mediana"] == 1.0 and s["rms_canale"]["canali_oltre_10_volte_la_mediana"] == 0)
    y = torch.ones(5, 3)
    y[:, 2] = 100
    check("scale_stats: un canale dominante si vede", job.scale_stats(y)["rms_canale"]["canali_oltre_10_volte_la_mediana"] == 1)
    d = job.diff_stats(x, x.clone())
    check("diff_stats: zero su tensori uguali", d["max_assoluto"] == 0 and d["relativo"] == 0 and abs(d["coseno_min"] - 1) < 1e-12)


if __name__ == "__main__":
    test_train_step()
    test_train_step_negative()
    test_compare_features()
    test_scale_stats()
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
