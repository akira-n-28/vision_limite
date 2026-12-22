"""Modelli ridotti, dati sintetici e verifiche comuni su CPU. Ogni suite raccoglie gli errori col proprio check."""
from __future__ import annotations

import copy
import gzip
import json
import tarfile
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import pilota1_addestramento as trainer
import test_pilota1_addestramento as tpa
from limite_vl import f1_dati, limite_code, modeling, processing, provenance
from limite_vl import pilota1_dati as dati
from limite_vl.generation import left_pad
from limite_vl.processing import EOS_ID, IGNORE, IMAGE_PAD_ID, VISION_END_ID, VISION_START_ID, Example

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
raises = tpa.raises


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


def violetto_piccolo():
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
    return lm.to(torch.bfloat16).eval()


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

png = tpa.png
CONTRATTO = "f1-prefill-vuoto"


class ProcessoreFinto:
    """Interfaccia di LimiteVLProcessor.encode con più immagini (PIL o (patch, griglia)) o solo testo."""

    def __init__(self, order: str = "rows"):
        self.patch_order = order
        self.tokenizer = tpa.FakeTokenizer()

    def encode(self, messages, images, max_patches=None, add_generation_prompt=False, prefill=""):
        user = messages[0]["content"]
        parts = [{"type": "text", "text": user}] if isinstance(user, str) else user
        pats = [im if isinstance(im, tuple) else processing.image_to_patches(
            im, max_patches or processing.exact_patches(im.height, im.width), self.patch_order) for im in images]
        ids, k = [151644], 0
        for x in parts:
            if x["type"] == "image":
                ids += [VISION_START_ID] + [IMAGE_PAD_ID] * processing.image_tokens(pats[k][1]) + [VISION_END_ID]
                k += 1
            else:
                ids += tpa.FakeProcessor.text_ids(x["text"])
        assert k == len(pats)
        ids += [151645, 151644]
        pre = prefill if add_generation_prompt else messages[-1].get("prefill", "")
        if pre == "<think></think>":
            ids += [151665, 151666]
        labels = [IGNORE] * len(ids)
        if not add_generation_prompt:
            answer = tpa.FakeProcessor.text_ids(messages[-1]["content"]) + [EOS_ID]
            ids += answer
            labels += answer
        return Example(np.asarray(ids, np.int32), np.asarray(labels, np.int32), [p for p, _ in pats], [g for _, g in pats])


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
    """Cartella nel formato di data/f1/mm-1: selezione, tar, ordine, esempi-mm, pacchetti (mm-sviluppo,
    mm-sviluppo-stile-nuovo, supplemento-32090, f1-addestramento-campione) e manifest; insiemi finti con lo sviluppo."""
    out = root / "mm-1"
    (out / "png").mkdir(parents=True)
    with tarfile.open(out / "png/addestramento.tar", "w") as tar:
        for s in scenes:
            tpa.tar_add(tar, s["membro"], pngs[s["scena"]])
    with open(out / "selezione.jsonl", "w") as fh:
        fh.writelines(json.dumps(s) + "\n" for s in scenes)
    batches = dati.lotti(dati.ordine(scenes, 0, 1), 16)
    with open(out / "ordine.tsv", "w") as fh:
        fh.write("passo\tposizione\tscena\tsha256_png\n")
        for i, b in enumerate(batches):
            for j, n in enumerate(b):
                fh.write(f"{i}\t{j}\t{n}\t{next(s['sha256'] for s in scenes if s['scena'] == n)}\n")
    esempi = []
    from limite_vl import decontam as D

    for s in scenes:
        if s["origine"] == "mm-1":
            esempi.append({"scena": s["scena"], "origine": "mm-1", "istanza": s["scena"], "famiglia": s["famiglia"],
                           "split": "addestramento", "condizione": "addestramento", "sha256": s["sha256"],
                           "pixel_sha256": D.hash_image_bytes(pngs[s["scena"]])[1]})
    pacchetti = {"mm-sviluppo": ("sviluppo-stili-noti", 6), "mm-sviluppo-stile-nuovo": ("sviluppo-stile-nuovo", 4),
                 "supplemento-32090": (None, 5), "f1-addestramento-campione": (None, 6)}
    files = ["selezione.jsonl", "png/addestramento.tar", "ordine.tsv", "esempi-mm.jsonl.gz"]
    for nome, (cond, n) in pacchetti.items():
        d = out / "valutazione" / nome
        d.mkdir(parents=True)
        rows = []
        with tarfile.open(d / "immagini.tar", "w") as tar:
            for i in range(n):
                if nome == "f1-addestramento-campione":
                    s = scenes[i * 3]  # stessa immagine; la riga 0 con un'altra domanda, la 5 assente
                    data = pngs[s["scena"]] if i < 5 else png(64, 64, 9000 + i)
                    dom = s["domanda"] if i else "Another question?"
                else:
                    data = png(*((64, 96), (128, 160))[i % 2], 7000 + 100 * len(nome) + i)
                    dom = "What is shown?"
                rid = f"{nome[:2].upper()}{i:03d}"
                tpa.tar_add(tar, f"immagini/{rid}.png", data)
                rows.append({"id": rid, "immagine": f"immagini/{rid}.png", "domanda": dom})
                if cond:
                    esempi.append({"scena": f"{nome}-{i}", "origine": "mm-1", "istanza": f"{nome}-{i}",
                                   "famiglia": ("grafici", "formule", "pagine")[i % 3], "split": "sviluppo",
                                   "condizione": cond, "sha256": dati.sha256_bytes(data),
                                   "pixel_sha256": D.hash_image_bytes(data)[1]})
        (d / "ingressi.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        files += [f"valutazione/{nome}/ingressi.jsonl", f"valutazione/{nome}/immagini.tar"]
    with gzip.open(out / "esempi-mm.jsonl.gz", "wt") as fh:
        fh.writelines(json.dumps(e) + "\n" for e in esempi)
    manifest = {"esito": "conforme", "job_id": "prova",
                "file": [{"file": f, "sha256": provenance.sha256_file(out / f)} for f in files],
                "ordine": {"seme": 0, "epoche": 1, "esempi_per_passo": 16, "sha256_flusso": f1_dati.flusso_sha256(scenes, 0, 1)},
                "ingressi": {"pannello": {"index_sha256": "da-sostituire"}},
                "decontaminazione": {"evidenze_phash_negli_esempi": []}}
    (out / "manifest.json").write_text(json.dumps(manifest))

    sets = tpa.fake_sets(root)
    sub = sets / "valutazione/sviluppo"
    sub.mkdir(parents=True)
    rows = [{"id": f"S{i:03d}", "immagine": f"immagini/S{i:03d}.png", "domanda": tpa.QUESTION["quadrant"]}
            for i in range(10)]
    (sub / "ingressi.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with tarfile.open(sub / "immagini.tar", "w") as tar:
        for i, r in enumerate(rows):
            tpa.tar_add(tar, r["immagine"], png(64, 96, 2000 + i))
    manifest = json.loads((sets / "manifest.json").read_text())
    manifest["file"] += [{"file": f"valutazione/sviluppo/{nome}", "sha256": provenance.sha256_file(sub / nome)}
                         for nome in ("ingressi.jsonl", "immagini.tar")]
    (sets / "manifest.json").write_text(json.dumps(manifest))
    return out, sets
