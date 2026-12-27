"""Modelli ridotti, dati sintetici e verifiche comuni su CPU. Ogni suite raccoglie gli errori col proprio check."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import tarfile
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import pilota1_addestramento as trainer
from limite_vl import piano as piani, ricetta as ricette
from limite_vl import f1_dati, limite_code, modeling, processing, provenance
from limite_vl import pilota1_dati as dati
from limite_vl.generation import left_pad
from limite_vl.processing import (EOS_ID, IGNORE, IMAGE_PAD_ID, PATCH_SIZE, VISION_END_ID, VISION_START_ID,
                                  Example, exact_patches, image_to_patches, image_tokens)

# Casi di prova A–F delle serie 1 e 2, indipendenti dalle configurazioni registrate.
# variante -> (blocco del principale, rami ausiliari (blocco, inserimento))
VARIANTI = {
    "A": (24, ()),
    "B": (24, ((8, "ingresso"), (16, "ingresso"))),
    "C": (24, ((8, 0), (16, 1))),
    "D": (26, ()),
    "E": (26, ((8, "ingresso"), (16, "ingresso"), (24, "ingresso"))),
    "F": (26, ((8, 0), (16, 1), (24, 2))),
}
SITI_MUDD = {24: (0, 12, 24), 47: (0, 23, 47)}

BASE: dict = {}


def raises(fn, exc=Exception, testo: str | None = None) -> bool:
    try:
        fn()
    except exc as e:
        return testo is None or testo in str(e)
    return False


def uguali(a, b) -> bool:
    # torch.equal verifica forma e valori, ma accetta dtype diversi.
    return a.dtype == b.dtype and torch.equal(a, b)


def stessi_tensori(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(uguali(a[k], b[k]) for k in a)


def adapter_cpu(model) -> dict:
    """Copia indipendente anche se il modello è già su CPU."""
    return {k: v.detach().to("cpu", copy=True) for k, v in model.adapter_state_dict().items()}


@torch.no_grad()
def encoder_intero(vision, ingressi):
    """Riferimento SigLIP2 completo per le prove con encoder FP32."""
    flags = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        return vision(**ingressi, output_hidden_states=True)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags


def violetto_piccolo(*, fp32_train=False):
    ml = limite_code.load()
    from limite_modeling.configuration_limite import LimiteConfig

    n = 48
    cfg = LimiteConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=n, num_attention_heads=2,
                       num_key_value_heads=1, head_dim=32, global_layers=list(range(3, n, 4)),
                       ve_layers=list(range(1, n, 3)), ve_dim=32, ve_stored_heads=1, xsa=True, xsa_layers=list(range(n)),
                       mudd=True, mudd_at=[24, 47], mudd_taps=3, mudd_inter=8,
                       mudd_tap_idx={"24": [0, 12, 24], "47": [0, 23, 47]}, mudd_mlp=True, mudd_r_site="resid",
                       attn_gate_channels=16, sliding_window=1024)
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    lm = ml.LimiteForCausalLM(cfg)
    with torch.no_grad():  # MUDD, gate e xSA lontani dai valori iniziali, così ogni tap conta
        for name, p in lm.named_parameters():
            if p.dtype == torch.float32 and ("mudd" in name or "gate" in name or "xsa" in name):
                p.normal_(0, 0.2)
        lm.model.mudd.bias.add_(0.4)
        lm.model.mudd.bias_mlp.add_(0.4)
    return lm.float().train() if fp32_train else lm.to(torch.bfloat16).eval()


def siglip_piccolo():
    from transformers import Siglip2VisionConfig, Siglip2VisionModel

    vcfg = Siglip2VisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=27, num_attention_heads=4,
                               num_patches=256, patch_size=16, vision_use_head=False)
    vcfg._attn_implementation = "sdpa"
    torch.manual_seed(1)
    return Siglip2VisionModel(vcfg).eval()


def componenti():
    """Violetto e SigLIP2 piccoli condivisi da tutte le varianti di un test (come nel collaudo GPU)."""
    if not BASE:
        BASE["lm"], BASE["vision"] = violetto_piccolo(), siglip_piccolo()
        BASE["lm_intatto"] = copy.deepcopy(BASE["lm"])  # prima di qualsiasi hook
    return BASE["lm"], BASE["vision"]


C3_AUX = [{"blocco_vit": 8, "inserimento": 0}, {"blocco_vit": 16, "inserimento": 1}]
BASE_FP32: dict = {}


def modello(seme=2, perturba=False, **over):
    """C3 piccolo; over cambia la config (per esempio senza rami, norm o value embeddings diversi)."""
    if not BASE_FP32:
        BASE_FP32["lm"], BASE_FP32["vision"] = violetto_piccolo(fp32_train=True), siglip_piccolo()
    lm, vision = BASE_FP32["lm"], BASE_FP32["vision"]
    kw = dict(decoder_path="-", vision_path="-", projector_hidden=48, projector_input_norm="layernorm-affine",
              vision_precision="fp32", vision_feature_block=24, vision_aux=C3_AUX, aux_hidden=40,
              aux_reinjection="rms", aux_norm_order="post-shuffle")
    kw.update(over)
    torch.manual_seed(seme)
    m = modeling.LimiteVLForConditionalGeneration(modeling.VLConfig(**kw), lm, vision)
    if perturba:  # ogni tensore dell'adapter diverso dai valori di costruzione
        g = torch.Generator().manual_seed(seme + 100)
        with torch.no_grad():
            for t in m.adapter_state_dict().values():
                t.add_(0.05 * torch.randn(t.shape, generator=g))
    return m


def esempio(h, w, seme, testo, risposta) -> Example:
    rng = np.random.default_rng(seme)
    from PIL import Image

    img = Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8), "RGB")
    p, g = image_to_patches(img, exact_patches(h, w), "rows")
    prompt = [151644, 872, 198, VISION_START_ID] + [IMAGE_PAD_ID] * image_tokens(g) + [VISION_END_ID] + testo \
        + [151645, 198, 151644, 77091, 198, 151665, 151666]
    ids = prompt + risposta + [EOS_ID]
    labels = [IGNORE] * len(prompt) + risposta + [EOS_ID]
    return Example(np.asarray(ids, np.int32), np.asarray(labels, np.int32), [p], [g])


def decoder_nuovo():
    """Un decoder per modello, uguale a quello condiviso, per i test che usano più modelli o li costruiscono in più
    funzioni: nei job ogni modello carica il suo (trainer.modello_reale, from_pretrained), mentre due modelli VL attivi
    sullo stesso decoder sono rifiutati da forward e generate. Copia della versione intatta presa alla creazione:
    copy.deepcopy del decoder condiviso copierebbe anche gli hook dei modelli già costruiti, e con essi i modelli."""
    componenti()
    return copy.deepcopy(BASE["lm_intatto"])


def rami(x):
    """Le ricette richiedono [] per A e D. La fixture del modello usa None in quel caso."""
    return [{"blocco_vit": b, "inserimento": d} for b, d in VARIANTI[x][1]]


def variante(x, lm=None, vision=None, **over):
    """Modello della variante sui componenti condivisi, principale e delimitatori uguali in tutte (seme 2)."""
    clm, cvis = componenti()
    torch.manual_seed(2)
    kw = dict(decoder_path="-", vision_path="-", projector_hidden=48, projector_input_norm="layernorm",
              vision_precision="fp32", vision_feature_block=VARIANTI[x][0], vision_aux=rami(x) or None, aux_hidden=40,
              aux_norm_order=modeling.AUX_NORM_ORDER_LEGACY)  # serie 1 e 2, norm dei rami per patch
    kw.update(over)
    return modeling.LimiteVLForConditionalGeneration(modeling.VLConfig(**kw), lm or clm, vision or cvis)


@contextmanager
def adapter_attivo(model):
    """Libera il decoder condiviso appena finisce la prova con questo adapter."""
    try:
        yield model
    finally:
        model.remove_hooks()


# ---------------------------------------------------------------- esempi

ID_BASE = 1000  # zona lineare della GELU
VOCAB = 151_680  # copre gli ID visivi e il prefill di Violetto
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


class StubInner(torch.nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(VOCAB, hidden)
        self.value_embeds = torch.nn.Embedding(VOCAB, hidden)
        self.mix = torch.nn.Linear(hidden, hidden)

    def forward(self, input_ids, attention_mask=None, position_ids=None, past_key_values=None, use_cache=False,
                return_dict=True):
        x = self.embed_tokens(input_ids) + 0.1 * self.value_embeds(input_ids)
        steps = torch.arange(1, x.shape[1] + 1, dtype=x.dtype).view(1, -1, 1)
        h = torch.cumsum(self.mix(x), dim=1) / steps  # ogni posizione vede le precedenti, token immagine compresi
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
        return SimpleNamespace(last_hidden_state=h, past_key_values=None)


class StubLM(torch.nn.Module):
    def __init__(self, hidden: int = 16):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden, _attn_implementation="eager")
        self.model = StubInner(hidden)
        self.lm_head = torch.nn.Linear(hidden, VOCAB, bias=False)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def _softcapped_logits(self, h):
        return 15.0 * torch.tanh(self.lm_head(h) / 15.0)


def stub_model(model_type: str, norm: str = "layernorm"):
    torch.manual_seed(0)
    config = modeling.VLConfig(decoder_path="-", vision_path="-", projector_hidden=32, projector_input_norm=norm,
                               vision_precision="fp32")
    return modeling.LimiteVLForConditionalGeneration(config, StubLM(), IdVision(model_type, "pixel"))


def config(**over) -> dict:
    cfg = {"formato": trainer.FORMATO_CONFIG, "encoder": "kanana-tiny", "seme": 0, "epoche": 2, "esempi_per_passo": 5,
           "lr": 1e-3, "warmup_passi": 2, "schedule": "coseno", "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.0,
           "grad_clip": 1.0, "contratto": "f1-prefill-vuoto", "risoluzione": "nativa", "vision_precision": "fp32",
           "projector_input_norm": "layernorm", "checkpoint_ogni_passi": 2, "max_nuovi_token": 8,
           "generazione_batch": 4, "valuta_sviluppo_alla_fine": True}
    cfg.update(over)
    return cfg


PAIRS = 2  # coppie per compito negli insiemi finti
GOLD = {"quadrant": ("first", "third"), "coords": ("(2, 3)", "(2, 5)"), "intersections": ("0", "2")}
QUESTION = {"quadrant": "In which quadrant is point L?", "coords": "What are the coordinates of point L?",
            "intersections": "How many times do the graphs of f and g intersect in the figure?"}


def png(h: int, w: int, seed: int) -> bytes:
    rng = np.random.RandomState(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.randint(0, 256, (h, w, 3), dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def tar_add(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def fake_sets(root: Path) -> Path:
    """coppie.jsonl con addestramento, sviluppo e riservato; png/addestramento.tar; manifest.json col campo file. Le
    righe di sviluppo e riservato hanno solo l'insieme e campi illeggibili: il filtro non deve leggerle."""
    out = root / "insiemi"
    (out / "png").mkdir(parents=True)
    rows, k = [], 0
    with tarfile.open(out / "png/addestramento.tar", "w") as tar:
        for task in dati.TASKS:
            for j in range(PAIRS):
                pair = f"pilota1-addestramento-{task}-{j:04d}"
                variants = []
                for v, answer in zip("ab", GOLD[task]):
                    h, w = ((64, 96), (96, 64))[k % 2]
                    data = png(h, w, k)
                    k += 1
                    tar_add(tar, f"{pair}-{v}.png", data)
                    variants.append({"variante": v, "scena": f"{pair}-{v}", "domanda": QUESTION[task], "risposta": answer,
                                     "png": {"tar": "png/addestramento.tar", "membro": f"{pair}-{v}.png",
                                             "sha256": dati.sha256_bytes(data), "dimensioni": [w, h]}})
                rows.append({"coppia": pair, "insieme": "addestramento", "compito": task, "varianti": variants})
    rows.insert(1, {"insieme": "sviluppo", "varianti": "illeggibile"})
    rows.append({"insieme": "riservato"})
    with open(out / "coppie.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    files = [{"file": n, "sha256": dati.sha256_bytes((out / n).read_bytes())} for n in trainer.FILE_INSIEMI]
    (out / "manifest.json").write_text(json.dumps({"job_id": "prova", "file": files}))
    return out


class FakeTokenizer:
    def decode(self, ids, skip_special_tokens=False):
        return " ".join(map(str, ids))


class FakeProcessor:
    """Interfaccia di LimiteVLProcessor.encode: immagine prima della domanda, prefill senza label, risposta + EOS con
    label; con add_generation_prompt il solo prompt col prefill."""

    def __init__(self, order: str):
        self.patch_order = order
        self.tokenizer = FakeTokenizer()

    @staticmethod
    def text_ids(text: str) -> list[int]:
        return [1000 + ord(ch) % 200 for ch in text]

    def encode(self, messages, images, max_patches=None, add_generation_prompt=False, prefill=""):
        p, g = processing.image_to_patches(images[0], max_patches, self.patch_order)
        user = messages[0]["content"]
        assert [x["type"] for x in user] == ["image", "text"]
        prompt = [151644, VISION_START_ID] + [IMAGE_PAD_ID] * processing.image_tokens(g) + [VISION_END_ID]
        prompt += self.text_ids(user[1]["text"]) + [151645, 151644]
        pre = prefill if add_generation_prompt else messages[-1].get("prefill", "")
        pre_ids = [151665, 151666] if pre == "<think></think>" else []
        if add_generation_prompt:
            ids, labels = prompt + pre_ids, [IGNORE] * (len(prompt) + len(pre_ids))
        else:
            answer = self.text_ids(messages[-1]["content"]) + [EOS_ID]
            ids, labels = prompt + pre_ids + answer, [IGNORE] * (len(prompt) + len(pre_ids)) + answer
        return Example(np.asarray(ids, np.int32), np.asarray(labels, np.int32), [p], [g])

CONTRATTO = "f1-prefill-vuoto"


class ProcessoreFinto:
    """Interfaccia di LimiteVLProcessor.encode con più immagini (PIL o (patch, griglia)) o solo testo."""

    def __init__(self, order: str = "rows"):
        self.patch_order = order
        self.tokenizer = FakeTokenizer()
        self.memory = False

    def encode(self, messages, images, max_patches=None, add_generation_prompt=False, prefill=""):
        user = messages[0]["content"]
        parts = [{"type": "text", "text": user}] if isinstance(user, str) else user
        pats = [im if isinstance(im, tuple) else processing.image_to_patches(
            im, max_patches or processing.exact_patches(im.height, im.width), self.patch_order) for im in images]
        ids, k = [151644], 0
        for x in parts:
            if x["type"] == "image":
                if not self.memory:
                    ids += [VISION_START_ID] + [IMAGE_PAD_ID] * processing.image_tokens(pats[k][1]) + [VISION_END_ID]
                k += 1
            else:
                ids += FakeProcessor.text_ids(x["text"])
        assert k == len(pats)
        ids += [151645, 151644]
        pre = prefill if add_generation_prompt else messages[-1].get("prefill", "")
        if pre == "<think></think>":
            ids += [151665, 151666]
        labels = [IGNORE] * len(ids)
        if not add_generation_prompt:
            answer = FakeProcessor.text_ids(messages[-1]["content"]) + [EOS_ID]
            ids += answer
            labels += answer
        return Example(np.asarray(ids, np.int32), np.asarray(labels, np.int32), [p for p, _ in pats], [g for _, g in pats],
                       memory_start=1 if self.memory and pats else None)


def due_immagini(proc, risposta=None):
    messaggi = dati.messaggi("Two?", risposta, CONTRATTO)
    messaggi[0]["content"].insert(0, {"type": "image"})
    immagini = [dati.immagine(png(32, 64, 2)), dati.immagine(png(64, 64, 3))]
    if risposta is None:
        return proc.encode(messaggi, immagini, add_generation_prompt=True, prefill=dati.CONTRATTI[CONTRATTO])
    return proc.encode(messaggi, immagini)


def lotto_diagnostico():
    """Una griglia 4×6, poi due immagini (2×4 e 4×4) e risposta più corta."""
    proc = ProcessoreFinto()
    ex1 = dati.esempio(proc, png(64, 96, 1), "Where is L?", "first", CONTRATTO)
    ex2 = due_immagini(proc, "ok")
    batch = trainer.collate([ex1, ex2])
    return {k: v for k, v in batch.items() if torch.is_tensor(v)}, ex1, ex2


def prompt_generazione():
    proc = ProcessoreFinto()
    testo = proc.encode([{"role": "user", "content": "What is 2 + 3?"}], [], add_generation_prompt=True,
                        prefill=dati.CONTRATTI[CONTRATTO])
    return {"input_ids": torch.as_tensor(testo.input_ids, dtype=torch.long)[None]}, due_immagini(proc)


# ---------------------------------------------------------------- stati e logit

@torch.no_grad()
def logit_su_lm(testo):
    """Violetto da solo, prima di installare gli hook o dopo averli rimossi."""
    lm, _ = componenti()
    lm.eval()
    out = lm.model(**testo, use_cache=False, return_dict=True)
    return lm._softcapped_logits(out.last_hidden_state)


def imposta_modo(model, modo: str) -> None:
    if modo == "train":
        model.train()
        model.vision.eval()
    elif modo == "eval":
        model.eval()
    else:
        raise ValueError(modo)


def logit_su(model, batch: dict, modo: str):
    """Solo i logit, senza calcolare la loss né modificare il lotto condiviso."""
    imposta_modo(model, modo)
    with torch.no_grad():
        out = model(**{k: v for k, v in batch.items() if k != "labels"})
        return model.logits(out.hidden_states)


def cattura(model, batch: dict, caso: str) -> dict:
    """Traccia in eval. x[0] entra nel decoder, x[i+1] esce dal blocco i dopo gli hook.
    Il decoder produce nuovi stati a ogni blocco. Prima della reiniezione si salva una copia della sua uscita grezza."""
    dec = model.language_model.model
    emb, x, grezze, siti = [], [], {}, []
    destinazioni = {d for _, d in model.aux if d != "ingresso"}
    coppia = dec.mudd.forward_pair  # in eval Violetto calcola insieme i due mix del MUDD

    def uscita(i, m, a, o):
        if len(x) != i + 1:
            raise AssertionError(f"{caso}: blocco {i} fuori ordine o stato mancante")
        x.append(o[0])

    def verifica_tap(taps, current, layer_idx):
        siti.append(layer_idx)
        attesi = SITI_MUDD.get(layer_idx)
        if attesi is None or len(taps) != len(attesi):
            raise AssertionError(f"{caso}: sito MUDD {layer_idx} con {len(taps)} tap")
        for t, stato in zip(attesi, taps, strict=True):
            if not uguali(stato, x[t]):
                raise AssertionError(f"{caso}: MUDD {layer_idx}, tap diverso da x{t}")
        return coppia(taps, current, layer_idx)

    with ExitStack() as hooks:
        embed = model.language_model.get_input_embeddings()
        hooks.enter_context(embed.register_forward_hook(lambda m, a, o: emb.append(o)))
        hooks.enter_context(dec.layers[0].register_forward_pre_hook(lambda m, a: x.append(a[0])))
        for i, layer in enumerate(dec.layers):
            if i in destinazioni:
                hooks.enter_context(layer.register_forward_hook(
                    lambda m, a, o, i=i: grezze.__setitem__(i, o[0].clone()), prepend=True))
            hooks.enter_context(layer.register_forward_hook(partial(uscita, i)))
        hooks.enter_context(patch.object(dec.mudd, "forward_pair", verifica_tap))
        logits = logit_su(model, batch, "eval")
    if len(emb) != 1 or len(x) != len(dec.layers) + 1 or grezze.keys() != destinazioni or siti != list(SITI_MUDD):
        raise AssertionError(f"{caso}: embedding {len(emb)}, stati {len(x)}, uscite grezze {list(grezze)}, siti MUDD {siti}")
    return {"emb": emb[0], "x": x, "grezze": grezze, "logits": logits}


def verifica_passo_zero(check, caso, rif, nuova):
    """I tap sono già stati verificati contro gli stessi stati in ciascun forward."""
    diversi = [i for i, (a, b) in enumerate(zip(rif["x"], nuova["x"], strict=True)) if not uguali(a, b)]
    check(f"{caso}: embedding e stati x0…x48 identici", uguali(rif["emb"], nuova["emb"]) and not diversi, diversi or "")
    cambiati = [i for tr in (rif, nuova) for i, grezza in tr["grezze"].items() if not uguali(grezza, tr["x"][i + 1])]
    check(f"{caso}: blocchi invariati con residui nulli", not cambiati, cambiati or "")
    check(f"{caso}: logit identici in valutazione", uguali(rif["logits"], nuova["logits"]))


@contextmanager
def perturbato(model, blocchi, sigma: float = 0.02, seme: int = 7):
    """Perturba le seconde matrici con un generatore per ramo e ripristina i pesi anche se la preparazione fallisce."""
    salvati = {}
    try:
        with torch.no_grad():
            for b in dict.fromkeys(blocchi):
                w = model.aux_projectors[str(b)].fc2.weight
                salvati[b] = (w, w.clone())
                g = torch.Generator().manual_seed(seme * 100 + b)
                w.copy_(torch.randn(w.shape, generator=g, dtype=torch.float32) * sigma)
        yield
    finally:
        with torch.no_grad():
            for w, originale in salvati.values():
                w.copy_(originale)


@torch.no_grad()
def verifica_cache(check, x, model, prompt, *, sigma, nuovi):
    """Greedy con cache contro la stessa sequenza senza cache. Il primo logit utile è quello dell'ultimo token del prompt."""
    immagini = left_pad([prompt])
    ids, mask = immagini.pop("input_ids"), immagini.pop("attention_mask")
    n = ids.shape[1]
    n_img = int((ids == IMAGE_PAD_ID).sum())
    rami = VARIANTI[x][1]
    attese = [(d, n_img) for _, d in rami if d != "ingresso"]
    passi = []

    def osserva(m, a, out):
        passi.append((out.last_hidden_state.shape[1], len(model.reinjection_log)))

    model.eval()
    with perturbato(model, [b for b, _ in rami], sigma=sigma):
        model.reinjection_log.clear()
        with model.language_model.model.register_forward_hook(osserva):
            gen = model.generate(ids, attention_mask=mask, **immagini, max_new_tokens=nuovi, min_new_tokens=nuovi,
                                 do_sample=False, use_cache=True, pad_token_id=EOS_ID, output_logits=True,
                                 return_dict_in_generate=True)
        seq = gen.sequences
        check(f"cache {x}: prefill e decodifica di un token per volta, reiniezioni solo nel prefill",
              passi == [(n, len(attese))] + [(1, len(attese))] * (nuovi - 1)
              and model.reinjection_log == attese, model.reinjection_log)
        if seq.shape != (1, n + nuovi) or not torch.equal(seq[:, :n], ids) or len(gen.logits) != nuovi:
            check(f"cache {x}: prompt seguito da {nuovi} token e altrettanti passi", False, (seq.shape, len(gen.logits)))
            return
        model.reinjection_log.clear()
        out = model(input_ids=seq, **immagini)
        check(f"cache {x}: reiniezioni nel forward completo", model.reinjection_log == attese, model.reinjection_log)

    # Proietta solo gli stati che predicono i nuovi token. Confronta i logit grezzi, EOS incluso.
    full = model.logits(out.hidden_states[:, n - 1:-1])[0]
    cache = torch.cat(gen.logits)
    if full.shape != cache.shape or full.shape[0] != nuovi:
        check(f"cache {x}: logit allineati su {nuovi} passi", False, (full.shape, cache.shape))
        return
    dmax = float((cache - full).abs_().max())
    # La proiezione e cat hanno creato due tensori privati. Escludi EOS solo per la scelta greedy.
    full[:, EOS_ID] = cache[:, EOS_ID] = -torch.inf
    scelti = cache.argmax(-1)
    diversi = (scelti != full.argmax(-1)).nonzero().flatten().tolist()
    # Tolleranza sul logit dopo il softcap (0..23, passo BF16 di 0,125 sopra 16).
    check(f"cache {x}: {nuovi} passi greedy e scarto massimo dei logit entro 1",
          dmax <= 1.0 and torch.equal(seq[0, n:], scelti), {"diff_max": dmax, "token_diversi": diversi})
    for i in diversi:
        primo, secondo = full[i].topk(2).values  # in caso di parità gli indici possono differire da argmax
        check(f"cache {x}: scelta diversa al passo {i} solo per quasi-pareggio", primo - secondo <= 2 * dmax)


# ---------------------------------------------------------------- proiettori e reiniezioni

def gamma_beta_casuali(p, seme=20261206):
    """Copia con γ e β non banali, senza avanzare il generatore globale."""
    copia = copy.deepcopy(p)
    norm = copia.block_norm if copia.block_norm is not None else copia.norm
    g = torch.Generator().manual_seed(seme)
    with torch.no_grad():
        norm.weight.copy_(1 + 0.5 * torch.randn(norm.weight.shape, generator=g))
        norm.bias.copy_(torch.randn(norm.bias.shape, generator=g))
    return copia


def ingresso_fc1_float64(p, feat, shapes):
    """Ingresso FP64 di fc1 con norm per patch o sul blocco, indici 2×2 ed epsilon indipendenti dal modello."""
    assert p.order == "rows" and p.merge == 2, (p.order, p.merge)

    def ln(x, affine):
        var = x.var(-1, unbiased=False, keepdim=True)
        y = (x - x.mean(-1, keepdim=True)) / torch.sqrt(var + 1e-6)
        return y if affine is None else y * affine.weight.double() + affine.bias.double()

    token = []
    for i, (h, w) in enumerate(shapes.tolist()):
        x = feat[i, :h * w].double()
        if p.block_norm is None and p.input_norm != "none":
            x = ln(x, p.norm)
        inizi = (r * w + c for r in range(0, h, 2) for c in range(0, w, 2))
        indici = torch.tensor([[a, a + 1, a + w, a + w + 1] for a in inizi])
        token.append(x[indici].flatten(1))
    x = torch.cat(token)
    return x if p.block_norm is None else ln(x, p.block_norm)


def scala_rms(h):
    return h.float().square().mean(dim=-1, keepdim=True).sqrt()


@contextmanager
def reiniezioni(model, batch, modo):
    """Confronta l'intero stato di ogni blocco con la somma attesa sulle sole posizioni immagine.
    Il lotto di prova deve distinguere le due formule anche dopo l'arrotondamento."""
    img = batch["input_ids"] == IMAGE_PAD_ID
    righe, colonne = img.nonzero(as_tuple=True)
    attesi, esiti = {}, {}

    def prima(d, m, a, o):
        (rows, cols), r = model._armed[d]  # prima che l'hook del modello consumi il residuo
        h = o[0][img].float()
        if r.dtype != torch.float32 or r.shape != h.shape or not torch.equal(rows, righe) or not torch.equal(cols, colonne):
            return
        diretta = (h + r).to(o[0].dtype)
        rms = (h + scala_rms(h) * r).to(o[0].dtype)
        if not torch.equal(rms, diretta):
            attesi[d] = o[0].clone()
            attesi[d][img] = rms if modo == "rms" else diretta

    def dopo(d, m, a, o):
        esiti[d] = (model.config.aux_reinjection == modo and d in attesi
                    and o[0].dtype == attesi[d].dtype and torch.equal(o[0], attesi[d]))

    with ExitStack() as hooks:
        for _, d in model.aux:
            if d != "ingresso":
                layer = model.language_model.model.layers[d]
                hooks.enter_context(layer.register_forward_hook(partial(prima, d), prepend=True))
                hooks.enter_context(layer.register_forward_hook(partial(dopo, d)))
        yield esiti


def controlla_primi_passi(check, caso, adapter, fermi, passi):
    """Con fc2 a zero restano fermi solo fc1 e la norm dei rami. Usa il check della suite chiamante."""
    primo, secondo = passi
    for campo, nome in (("norme_gradiente_tensori", "gradiente"), ("norma_aggiornamento_tensori", "aggiornamento")):
        for i, (passo, zeri) in enumerate(((primo, fermi), (secondo, set()))):
            valori = passo[campo]
            errati = [n for n in zeri if valori.get(n) != 0]
            errati += [n for n in adapter - zeri if valori.get(n) is None or not valori[n] > 0]
            check(f"trainer {caso}: {nome} atteso per ogni tensore al passo {i}", not errati, sorted(errati) or "")


# ---------------------------------------------------------------- mix finto nel formato di data/f1/mm-1

def scene_finte(n: int):
    """Scene nel formato 2 della selezione: geometria, grafici, formule e pagine; PNG di 4-6 patch per lato."""
    from limite_vl.f1_mix import CAPACITA_DI

    fams = [("pilota1-31880", "coord/quadrant", "coord"), ("mm-1", "grafici/valore", "grafici"),
            ("mm-1", "formule/trascrizione", "formule"), ("mm-1", "pagine/cella", "pagine")]
    scenes, pngs = [], {}
    for i in range(n):
        orig, comp, fam = fams[i % 4]
        h, w = ((64, 96), (96, 64), (32, 96), (64, 64))[i % 4]
        data = png(h, w, 500 + i)
        scene = f"s{i:04d}"
        pair = orig == "pilota1-31880"
        scenes.append({"scena": scene, "origine": orig, "coppia": f"c{i // 8}" if pair else None,
                       "variante": "ab"[(i // 4) % 2] if pair else None, "famiglia": fam, "compito": comp,
                       "capacita": CAPACITA_DI[comp],
                       "domanda": f"Question {i % 7}?", "risposta": "first", "opzioni": [], "membro": f"{scene}.png",
                       "sha256": dati.sha256_bytes(data), "dimensioni": [w, h]})
        pngs[scene] = data
    return scenes, pngs


def mm_finto(root: Path, scenes, pngs) -> tuple[Path, Path]:
    """Corpus ridotto per ricetta e accumulo, con ordine nel manifest e pacchetti di sviluppo MM e pilota."""

    def sviluppo(cartella, nome, prefisso, domanda, immagini):
        ingressi, archivio = f1_dati.file_pacchetto(nome)
        (cartella / ingressi).parent.mkdir(parents=True)
        with (cartella / ingressi).open("w") as fh, tarfile.open(cartella / archivio, "w") as tar:
            for i, data in enumerate(immagini):
                rid = f"{prefisso}{i:03d}"
                membro = f"immagini/{rid}.png"
                tar_add(tar, membro, data)
                fh.write(json.dumps({"id": rid, "immagine": membro, "domanda": domanda}) + "\n")
        return ingressi, archivio

    out = root / "mm-1"
    (out / "png").mkdir(parents=True)
    with tarfile.open(out / "png/addestramento.tar", "w") as tar:
        for s in scenes:
            tar_add(tar, s["membro"], pngs[s["scena"]])
    with open(out / "selezione.jsonl", "w") as fh:
        fh.writelines(json.dumps(s) + "\n" for s in scenes)
    mm = sviluppo(out, "mm-sviluppo", "MM", "What is shown?",
                  (png(*((64, 96), (128, 160))[i % 2], 8100 + i) for i in range(6)))
    files = ["selezione.jsonl", "png/addestramento.tar", *mm]
    manifest = {"esito": "conforme", "job_id": "prova",
                "file": [{"file": f, "sha256": provenance.sha256_file(out / f)} for f in files],
                "ordine": {"seme": 0, "epoche": 1, "esempi_per_passo": 16, "sha256_flusso": f1_dati.flusso_sha256(scenes, 0, 1)}}
    (out / "manifest.json").write_text(json.dumps(manifest))

    sets = fake_sets(root)
    pilota = sviluppo(sets, "pilota-sviluppo", "S", QUESTION["quadrant"], (png(64, 96, 2000 + i) for i in range(10)))
    manifest = json.loads((sets / "manifest.json").read_text())
    manifest["file"] += [{"file": f, "sha256": provenance.sha256_file(sets / f)} for f in pilota]
    (sets / "manifest.json").write_text(json.dumps(manifest))
    return out, sets


# Ricette, interruzione e confronto dei checkpoint su CPU

def stati_uguali(a, b) -> bool:
    """Uguaglianza esatta di stati annidati (ottimizzatore, schedule): tensori con torch.equal, il resto con ==."""
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(stati_uguali(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(stati_uguali(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


RIFERIMENTO = Path(__file__).resolve().parents[1] / "config/runs/c3-mm1-riferimento-32194.json"
SILENZIO = (lambda s: None)


def riferimento() -> dict:
    return ricette.carica(RIFERIMENTO)


def con(ric: dict, **campi) -> dict:
    """Copia della ricetta con i campi dati, per percorso puntato (es. piano.esempi_per_passo=8)."""
    out = copy.deepcopy(ric)
    for chiave, valore in campi.items():
        *testa, ultima = chiave.split("__")
        d = out
        for k in testa:
            d = d[k]
        if valore is KeyError:
            del d[ultima]
        else:
            d[ultima] = valore
    return out


def rifiutata(ric: dict) -> bool:
    try:
        trainer.valida_config(ricette.config_trainer(ricette.valida_ricetta(ric)))
    except ValueError:
        return True
    return False


def neutre_finte(sets: Path) -> None:
    """ingressi_neutri.jsonl e neutre.tar dello sviluppo degli insiemi finti (stessi ID, immagini bianche), registrati
    nel manifest come nel job 31880: l'ingresso li verifica coi pacchetti del pilota (PILOTA_VALUTAZIONE)."""
    sub = sets / "valutazione/sviluppo"
    rows = dati.ingressi_valutazione(sub / "ingressi.jsonl")
    (sub / "ingressi_neutri.jsonl").write_text("".join(json.dumps({**r, "immagine": r["immagine"].replace(
        "immagini/", "neutre/")}) + "\n" for r in rows))
    from PIL import Image
    import io

    with tarfile.open(sub / "neutre.tar", "w") as tar:
        for r in rows:
            buf = io.BytesIO()
            Image.new("RGB", (96, 64), "white").save(buf, format="PNG")
            tar_add(tar, r["immagine"].replace("immagini/", "neutre/"), buf.getvalue())
    manifest = json.loads((sets / "manifest.json").read_text())
    manifest["file"] += [{"file": f"valutazione/sviluppo/{n}", "sha256": provenance.sha256_file(sub / n)}
                         for n in ("ingressi_neutri.jsonl", "neutre.tar")]
    (sets / "manifest.json").write_text(json.dumps(manifest))


def scrivi(path: Path, ric: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ric, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------- modelli finti e addestra osservato

COSTRUITI: list = []  # modelli costruiti da modello_finto
CHIAMATE: list[dict] = []  # chiamate ad addestra: config, piano, ripresa, cartella
DOPO_PASSO: dict = {}  # passo -> funzione(passo, cartella), per la prossima chiamata ad addestra
ORIGINALI = {k: getattr(trainer, k) for k in ("modello_reale", "pesi", "addestra")}


def modello_finto(cfg, device, adapter=None, controlla_blocco=True):
    """Al posto di trainer.modello_reale: Violetto e SigLIP2 piccoli (tests/fixture_vl.py), architettura della
    config, torre in BF16 con vision_precision "bf16" (come from_pretrained), adapter caricato come nel trainer, poi il
    modo dei prodotti della config (trainer.applica_prodotti, come modello_reale)."""
    _, vision0 = componenti()
    lm, vision = decoder_nuovo(), copy.deepcopy(vision0)
    if cfg["vision_precision"] == "bf16":
        vision = vision.to(torch.bfloat16)
    torch.manual_seed(cfg["seme"])
    model = modeling.LimiteVLForConditionalGeneration(trainer.vl_config(cfg, "-", "-"), lm, vision).to(device)
    trainer.controlla_modello(cfg, model)
    if adapter is not None:
        model.load_adapter(str(adapter), check_block=controlla_blocco)
    trainer.applica_prodotti(cfg, model)
    COSTRUITI.append(model)
    proc = ProcessoreFinto(model.patch_order)
    proc.memory = bool(model.sites)
    return model, proc, {"finto": True}


def pesi_finti(cfg):
    return [{"modello": m, "sha256": c * 64, "blob": c * 64, "fissato": None, "ok": True}
            for m, c in (("violetto", "a"), (cfg["encoder"], "b"))]


def addestra_osservato(model, processor, scenes, pngs, cfg, run, device, **kw):
    CHIAMATE.append({"cfg": copy.deepcopy(cfg), "piano": kw.get("piano"), "riprendi": kw.get("riprendi"), "run": run})
    if DOPO_PASSO:
        azioni = dict(DOPO_PASSO)
        DOPO_PASSO.clear()
        kw["dopo_passo"] = lambda step: azioni[step](step, run) if step in azioni else None
    return ORIGINALI["addestra"](model, processor, scenes, pngs, cfg, run, device, **kw)


def interrompi(step, run):
    raise trainer.InterruzioneSimulata(f"dopo il passo {step}")


@contextlib.contextmanager
def finti():
    trainer.modello_reale, trainer.pesi, trainer.addestra = modello_finto, pesi_finti, addestra_osservato
    try:
        yield
    finally:
        for k, f in ORIGINALI.items():
            setattr(trainer, k, f)
        for m in COSTRUITI:
            m.remove_hooks()
        COSTRUITI.clear()
        DOPO_PASSO.clear()


def ambiente(tmp: Path) -> dict:
    """Corpus mm-1 e insiemi finti (50 scene), adapter iniziale C3 piccolo e ricetta di prova: batch 16 in 4 passi,
    checkpoint ogni 2, valutazione intermedia al passo 2, destinazione ${OUTPUT_ROOT}/runs/prova."""
    data_root, out_root = tmp / "data", tmp / "outputs"
    scenes, pngs = scene_finte(50)
    corpus, sets = mm_finto(data_root, scenes, pngs)
    neutre_finte(sets)
    env = {"DATA_ROOT": str(data_root), "OUTPUT_ROOT": str(out_root)}
    ric = con(riferimento(), modello__pesi_sha256={"violetto": "a" * 64, "siglip2": "b" * 64},
              corpus={"percorso": "${DATA_ROOT}/mm-1", "manifest_sha256": provenance.sha256_file(corpus / "manifest.json")},
              valutazione__insiemi={"percorso": "${DATA_ROOT}/insiemi",
                                    "manifest_sha256": provenance.sha256_file(sets / "manifest.json")},
              valutazione__valuta_ai_passi=[2], valutazione__intermedie=["pilota-sviluppo"],
              valutazione__finali=["pilota-sviluppo", "mm-sviluppo"], valutazione__max_nuovi_token=4,
              addestramento__warmup_passi=2, addestramento__checkpoint_ogni_passi=2,
              destinazione="${OUTPUT_ROOT}/runs/prova")
    iniziale = out_root / "iniziale/C"
    with finti():
        m0, _, _ = modello_finto(trainer.valida_config(ricette.config_trainer(ric)), "cpu")
        m0.save_adapter(str(iniziale))
    ric = con(ric, modello__adapter_iniziale__percorso="${OUTPUT_ROOT}/iniziale/C",
              modello__adapter_iniziale__sha256=provenance.sha256_file(iniziale / modeling.ADAPTER_WEIGHTS))
    return {"tmp": tmp, "ric": ric, "env": env, "scenes": scenes, "out_root": out_root,
            "percorso": scrivi(tmp / "ricette/prova.json", ric), "cfg": trainer.valida_config(ricette.config_trainer(ric)),
            "atteso": piani.costruisci(scenes, 0, 1, 16), "dest": out_root / "runs/prova"}


def istantanea(*cartelle: Path) -> dict[str, str]:
    """sha256 di ogni file sotto le cartelle (o del file), per controllare che un rifiuto non tocchi nulla."""
    out = {}
    for c in cartelle:
        files = [c] if c.is_file() else sorted(x for x in c.rglob("*") if x.is_file()) if c.exists() else []
        out.update({str(f): provenance.sha256_file(f) for f in files})
    return out


TEMPI = ("ora", "secondi", "secondi_dati", "secondi_ottimizzatore", "tentativo")  # esclusi dai confronti


def senza_tempi(righe: list[dict], *altre) -> list[dict]:
    return [{k: v for k, v in r.items() if k not in TEMPI + altre} for r in righe]


def checkpoint_uguali(a: Path, b: Path, extra_b=()) -> tuple[bool, list[str]]:
    """Stessi checkpoint nei due run salvo quelli aggiuntivi attesi in b. Per ciascuno tensori dell'adapter
    (torch.equal), vl_config.json e stato.pt (passo, ottimizzatore, schedule) uguali esattamente."""
    from safetensors.torch import load_file

    nomi = sorted(x.name for x in (a / trainer.CHECKPOINT_DIR).iterdir() if x.is_dir())
    if sorted([*nomi, *extra_b]) != sorted(x.name for x in (b / trainer.CHECKPOINT_DIR).iterdir() if x.is_dir()):
        return False, nomi
    for n in nomi:
        ca, cb = a / trainer.CHECKPOINT_DIR / n, b / trainer.CHECKPOINT_DIR / n
        wa, wb = (load_file(str(c / modeling.ADAPTER_WEIGHTS)) for c in (ca, cb))
        sa, sb = (torch.load(c / "stato.pt", weights_only=True) for c in (ca, cb))
        if not (set(wa) == set(wb) and all(torch.equal(wa[k], wb[k]) for k in wa) and stati_uguali(sa, sb)
                and (ca / modeling.ADAPTER_CONFIG).read_bytes() == (cb / modeling.ADAPTER_CONFIG).read_bytes()):
            return False, [n]
    return True, nomi


def predizioni(run: Path) -> dict[str, bytes]:
    return {x.name: x.read_bytes() for x in sorted((run / "predizioni").glob("*.jsonl"))}


@contextlib.contextmanager
def sostituiti(oggetto, **valori):
    """Attributi di un modulo sostituiti per la durata del blocco."""
    prima = {k: getattr(oggetto, k) for k in valori}
    for k, v in valori.items():
        setattr(oggetto, k, v)
    try:
        yield
    finally:
        for k, v in prima.items():
            setattr(oggetto, k, v)
