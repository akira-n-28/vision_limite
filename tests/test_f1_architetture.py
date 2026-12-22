#!/usr/bin/env python3
"""Test CPU delle sei architetture F1 (docs/SCHEDA_PILOTA_1.md §18) e delle verifiche dati sul mix multimodale, con un
Violetto piccolo vero (codice di third_party/limite-modeling verificato da limite_code: 48 blocchi, MUDD ai siti 24 e
47 coi tap {24: [0, 12, 24], 47: [0, 23, 47]}, MUDD r-way, xSA, value embeddings, pesi casuali in bf16) e un
Siglip2VisionModel piccolo vero di 27 blocchi. Controlla:
- aux_spec e VLConfig.vision_aux: forma, blocchi entro il principale, inserimenti entro il decoder, niente ripetizioni;
- modello: tensori dell'adapter dei sei rami, seconda matrice e bias d'uscita a zero, hook di reiniezione solo dove
  servono, rifiuti di load_adapter (rami, inserimenti, larghezza, tensori in più o mancanti) prima di toccare i pesi,
  residuo non consumato = errore, hook tolti = Violetto da solo;
- passo zero: logit di B e C uguali bit per bit ad A, di E e F a D, in valutazione e in addestramento, su un lotto con
  griglia rettangolare, padding e una riga con due immagini; estrazione in una passata del ViT confrontata con
  hidden_states[k + 1]; tap del MUDD uguali agli stati del decoder;
- perturbazione di un ramo alla volta: fusione = x0 cambia solo nelle posizioni immagine; reiniezione = x0 e blocchi
  precedenti uguali, prima differenza all'uscita del blocco assegnato, uscita grezza uguale, MUDD riceve x0 uguale e
  stati diversi dopo l'inserimento; i controlli falliscono se il ramo entra nel posto sbagliato; somma della fusione
  (B, E) nelle posizioni immagine = principale più rami in float32 con un solo arrotondamento al dtype del decoder;
- solo testo uguale a Violetto; generazione con la cache contro forward completo con residui non nulli; reiniezione una
  volta nel prefill e mai nella decodifica;
- trainer, con le config registrate delle due serie (config/runs/f1-architetture-{1,2}-<X>.json, limite-vl-f1/4):
  blocco e rami delle varianti, NorMuon su tutte e sole le matrici, differenze fra varianti e fra serie, rifiuti;
  gruppi effettivi (tensore ripetuto, mancante, estraneo o nell'ottimizzatore sbagliato = errore);
- LayerNorm per patch con γ e β (serie 2): logit uguali con γ = 1 e β = 0 anche con residui non nulli, effetto di γ e β,
  AdamW senza weight decay, primi due aggiornamenti dei tre rami fusi di E, ricarica del checkpoint con gli stessi
  pesi e logit, rifiuti fra serie; pesi iniziali dei rami dell'implementazione comune (limite_vl.inizializzazione);
- verifiche dati: corrispondenze pHash senza tagli e taglio del 32093 riprodotto, scelta dei casi da guardare,
  campione storico in tre classi che sommano al totale, job finto completo.
Il collaudo finto da capo a fondo delle serie 1 e 2 (inizializza, configura, estendi, collaudo e scala su CPU) è alla
revisione 5410c38; il collaudo GPU, coi controlli delle sue funzioni di tempo, stima e latenza, alla revisione 3a7b6b1.
I controlli della preparazione storica (config_variante ed estendi_stato) si leggono alla revisione 8fff3c1.
Importa torch e transformers: in un job CPU o sul portatile."""
from __future__ import annotations

import copy
import gzip
import io
import json
import math
import os
import shutil
import sys
import tarfile
import tempfile
from argparse import Namespace
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import f1_architetture as FA  # noqa: E402
import f1_livello as FL  # noqa: E402
import f1_mm_verifiche as MV  # noqa: E402
import pilota1_addestramento as trainer  # noqa: E402
import test_pilota1_addestramento as tpa  # noqa: E402
from limite_vl import f1_dati, inizializzazione, limite_code, modeling, processing, provenance  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402
from limite_vl.processing import EOS_ID, IGNORE, IMAGE_PAD_ID, VISION_END_ID, VISION_START_ID, Example  # noqa: E402

FAILS: list[str] = []
RICETTA = ROOT / "config/runs/f1-mm-1-collaudo.json"
CONFIG_RUNS = ROOT / "config/runs"


def config_registrata(x: str, serie: str = FA.NOME, **over) -> dict:
    """Config registrata della variante (config/runs/<serie>-<X>.json), coi campi dati cambiati e validata di nuovo."""
    return trainer.valida_config({**trainer.carica_config(CONFIG_RUNS / FA.nome_config(x, serie)), **over})


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


raises = FL.raises


# ---------------------------------------------------------------- modelli piccoli veri

BASE: dict = {}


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
    return [{"blocco_vit": b, "inserimento": d} for b, d in FA.VARIANTI[x][1]] or None


def vl_config(x, **over):
    kw = dict(decoder_path="-", vision_path="-", projector_hidden=48, projector_input_norm="layernorm",
              vision_precision="fp32", vision_feature_block=FA.VARIANTI[x][0], vision_aux=rami(x), aux_hidden=40,
              aux_norm_order=modeling.AUX_NORM_ORDER_LEGACY)  # serie 1 e 2: norm dei rami per patch (scheda §23)
    kw.update(over)
    return modeling.VLConfig(**kw)


def variante(x, lm=None, vision=None, **over):
    """Modello della variante sui componenti condivisi; principale e delimitatori uguali in tutte (seme 2)."""
    clm, cvis = componenti()
    torch.manual_seed(2)
    return modeling.LimiteVLForConditionalGeneration(vl_config(x, **over), lm or clm, vision or cvis)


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
        pre_ids = [151665, 151666] if pre == "<think></think>" else []
        if add_generation_prompt:
            all_ids, labels = ids + pre_ids, [IGNORE] * (len(ids) + len(pre_ids))
        else:
            answer = tpa.FakeProcessor.text_ids(messages[-1]["content"]) + [EOS_ID]
            all_ids, labels = ids + pre_ids + answer, [IGNORE] * (len(ids) + len(pre_ids)) + answer
        return Example(np.asarray(all_ids, np.int32), np.asarray(labels, np.int32), [p for p, _ in pats],
                       [g for _, g in pats])


def png(h, w, seed):
    return tpa.png(h, w, seed)


def lotto_diagnostico():
    """Riga 1: un'immagine rettangolare (4×6 patch); riga 2: due immagini (2×4 e 4×4 patch) e risposta più corta."""
    proc = ProcessoreFinto()
    ex1 = dati.esempio(proc, png(64, 96, 1), "Where is L?", "first", "f1-prefill-vuoto")
    ex2 = FA.esempio_due_immagini(proc, png(32, 64, 2), png(64, 64, 3), "Two?", "ok", "f1-prefill-vuoto")
    batch = trainer.collate([ex1, ex2])
    return {k: v for k, v in batch.items() if torch.is_tensor(v)}, ex1, ex2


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


# ---------------------------------------------------------------- aux_spec e modello

def test_aux_spec():
    spec = modeling.aux_spec
    ok = spec([{"blocco_vit": 16, "inserimento": 1}, {"blocco_vit": 8, "inserimento": 0}], 27, 24, 48)
    check("aux_spec: rami ordinati per blocco", ok == ((8, 0), (16, 1)), ok)
    check("aux_spec: None, lista vuota e aux_json inverso", spec(None) == () and spec([]) == ()
          and spec(modeling.aux_json(ok)) == ok and modeling.aux_json(()) is None)
    check("aux_spec: E con l'ausiliario 24 e il principale 26", spec(rami("E"), 27, None, 48) == ((8, "ingresso"),
                                                                                                 (16, "ingresso"),
                                                                                                 (24, "ingresso")))
    bad = [[{"blocco_vit": 8}], [{"blocco_vit": 8, "inserimento": 0, "x": 1}], [{"blocco_vit": True, "inserimento": 0}],
           [{"blocco_vit": 8.0, "inserimento": 0}], [{"blocco_vit": 25, "inserimento": 0}],
           [{"blocco_vit": -1, "inserimento": 0}], [{"blocco_vit": 8, "inserimento": 48}],
           [{"blocco_vit": 8, "inserimento": -1}], [{"blocco_vit": 8, "inserimento": "input"}],
           [{"blocco_vit": 8, "inserimento": True}],
           [{"blocco_vit": 8, "inserimento": 0}, {"blocco_vit": 8, "inserimento": 1}],
           [{"blocco_vit": 8, "inserimento": 0}, {"blocco_vit": 16, "inserimento": 0}], {"blocco_vit": 8, "inserimento": 0},
           ["8"]]
    check("aux_spec: campi, tipi, blocco oltre il principale (25 con 24), inserimento fuori dal decoder, ripetizioni "
          "rifiutati", all(raises(lambda b=b: spec(b, 27, 24, 48), ValueError) for b in bad))
    lm, vision = componenti()
    check("modello: rami rifiutati con un blocco oltre il principale e con un inserimento fuori dal decoder",
          raises(lambda: variante("A", vision_aux=[{"blocco_vit": 25, "inserimento": 0}]), ValueError)
          and raises(lambda: variante("D", vision_aux=[{"blocco_vit": 8, "inserimento": 48}]), ValueError))


def test_modello():
    m = {x: variante(x) for x in FA.VARIANTI}
    base = {"projector.fc1.weight", "projector.fc1.bias", "projector.fc2.weight", "projector.fc2.bias",
            "vision_token_embeds"}
    ok = True
    for x, model in m.items():
        want = base | {f"aux_projectors.{b}.{t}" for b, _ in FA.VARIANTI[x][1]
                       for t in ("fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias")}
        ok &= set(model.adapter_state_dict()) == want == model.adapter_parameter_names()
    check("modello: tensori dell'adapter delle sei varianti (principale, delimitatori, quattro per ramo)", ok)
    zeri = all(not model.aux_projectors[str(b)].fc2.weight.any() and not model.aux_projectors[str(b)].fc2.bias.any()
               and model.aux_projectors[str(b)].fc1.weight.any() and model.aux_projectors[str(b)].fc1.bias.any()
               for x, model in m.items() for b, _ in FA.VARIANTI[x][1])
    check("modello: seconda matrice e bias d'uscita a zero, prima matrice e primo bias casuali", zeri)
    forme = all(tuple(model.aux_projectors[str(b)].fc1.weight.shape) == (40, 128)
                and tuple(model.aux_projectors[str(b)].fc2.weight.shape) == (64, 40)
                and model.aux_projectors[str(b)].input_norm == "layernorm"
                for x, model in m.items() for b, _ in FA.VARIANTI[x][1])
    check("modello: rami 4·larghezza ViT → aux_hidden → larghezza del decoder, LayerNorm per patch", forme)
    stessi = all(torch.equal(m[x].projector.fc1.weight, m["A"].projector.fc1.weight)
                 and torch.equal(m[x].vision_token_embeds, m["A"].vision_token_embeds) for x in FA.VARIANTI)
    check("modello: principale e delimitatori uguali in tutte (rami costruiti dopo, il seme del principale non cambia)",
          stessi)
    hooks = {x: len(model._hooks) for x, model in m.items()}
    check("modello: hook di reiniezione solo per C e F (2 e 3 blocchi in più)",
          hooks == {"A": 2, "B": 2, "C": 4, "D": 2, "E": 2, "F": 5}, hooks)
    for model in m.values():
        model.remove_hooks()


def test_ricarica(tmp: Path):
    b = variante("B")
    with torch.no_grad():
        b.aux_projectors["8"].fc2.weight.normal_()
    b.save_adapter(str(tmp / "B"))
    vl = json.loads((tmp / "B" / modeling.ADAPTER_CONFIG).read_text())
    check("ricarica: vl_config registra rami e aux_hidden", vl["vision_aux"] == rami("B") and vl["aux_hidden"] == 40)
    b.remove_hooks()
    nuovo = variante("B")
    nuovo.load_adapter(str(tmp / "B"))
    check("ricarica: adapter della stessa variante riletto uguale", FL.adapter_uguali(FL.adapter_cpu(nuovo), FL.adapter_cpu(b)))
    nuovo.remove_hooks()
    rifiuti = {}
    for x in ("A", "C", "E"):
        m = variante(x)
        before = FL.adapter_cpu(m)
        rifiuti[x] = raises(lambda m=m: m.load_adapter(str(tmp / "B"), check_block=False), ValueError) \
            and FL.adapter_uguali(before, FL.adapter_cpu(m))
        m.remove_hooks()
    check("ricarica: A, C ed E rifiutano l'adapter di B senza toccare i pesi (anche senza controllo del blocco)",
          all(rifiuti.values()), rifiuti)
    m = variante("B", aux_hidden=24)
    check("ricarica: aux_hidden diverso rifiutato", raises(lambda: m.load_adapter(str(tmp / "B")), ValueError))
    m.remove_hooks()
    from safetensors.torch import load_file, save_file

    state = load_file(str(tmp / "B" / modeling.ADAPTER_WEIGHTS))
    for nome, mod in (("in-piu", {**state, "extra": torch.zeros(1)}),
                      ("mancante", {k: v for k, v in state.items() if k != "aux_projectors.16.fc2.bias"})):
        d = tmp / nome
        d.mkdir()
        shutil.copy(tmp / "B" / modeling.ADAPTER_CONFIG, d / modeling.ADAPTER_CONFIG)
        save_file(mod, str(d / modeling.ADAPTER_WEIGHTS))
        m = variante("B")
        check(f"ricarica: tensore {nome} rifiutato", raises(lambda m=m, d=d: m.load_adapter(str(d)), ValueError))
        m.remove_hooks()


# ---------------------------------------------------------------- passo zero, MUDD e perturbazioni

def traccia_iniziale(x, model, batch, riferimenti):
    """Solo al passo zero osserva il ViT e gli ingressi dei proiettori. A–F condividono SigLIP2 in eval e FP32."""
    main, rami = FA.VARIANTI[x]
    vision = model.vision
    layers = vision.encoder.layers
    ingressi, blocchi = [], []
    uscite = {b: [] for b, _ in rami}
    moduli = model.projector_modules()
    proiettori = {nome: [] for nome in moduli}

    def blocco(i, m, a, o):
        blocchi.append(i)
        if i in uscite:
            uscite[i].append(o[0] if isinstance(o, tuple) else o)

    with ExitStack() as hooks:
        hooks.enter_context(vision.register_forward_pre_hook(lambda m, a, kw: ingressi.append(kw), with_kwargs=True))
        for i, layer in enumerate(layers):
            hooks.enter_context(layer.register_forward_hook(partial(blocco, i)))
        for nome, p in moduli.items():
            hooks.enter_context(p.register_forward_pre_hook(lambda m, a, k=nome: proiettori[k].append(a[0])))
        zero = FA.cattura(model, batch, x)

    gruppi = len(ingressi)
    check(f"{x}: ViT 0..{main} una volta per gruppo ed encoder ripristinato",
          gruppi > 0 and blocchi == list(range(main + 1)) * gruppi
          and vision.encoder.layers is layers and len(layers) == model.vision_blocks == 27
          and all(len(v) == gruppi for v in (*uscite.values(), *proiettori.values())))
    check(f"{x}: stesso encoder FP32 in valutazione", vision is componenti()[1] and not vision.training
          and model.config.vision_precision == "fp32" and next(vision.parameters()).dtype == torch.float32)
    if x == "A":
        with torch.no_grad():
            for dati in ingressi:
                ref = FL.encoder_intero(vision, dati)
                hs = ref.hidden_states
                check("ViT completo: post_layernorm dell'ultimo blocco", len(hs) == 28
                      and FL.uguali(vision.post_layernorm(hs[-1]), ref.last_hidden_state))
                riferimenti.append((dati, {b: hs[b + 1] for b in (8, 16, 24)},
                                    {24: vision.post_layernorm(hs[25]), 26: ref.last_hidden_state}))
    for g, (dati, (attesi, aux, principali)) in enumerate(zip(ingressi, riferimenti, strict=True)):
        check(f"{x}: gruppo {g}, stessi ingressi del ViT completo e post_layernorm del blocco {main}",
              dati.keys() == attesi.keys() and all(FL.uguali(dati[k], attesi[k]) for k in dati)
              and FL.uguali(proiettori["principale"][g], principali[main]))
        for b, _ in rami:
            feat = proiettori[str(b)][g]
            check(f"{x}: gruppo {g}, ramo {b} uguale al blocco e a hidden_states[{b + 1}]",
                  FL.uguali(feat, uscite[b][g]) and FL.uguali(feat, aux[b]))
    return zero


def errore_perturbazione(zero, prova, dest, img):
    """Prima proprietà violata. x0 è l'ingresso, x[j+1] è l'uscita del blocco j dopo la reiniezione."""
    a, b = zero["x"], prova["x"]
    if dest == "ingresso":
        i = 0
    else:
        if not FL.uguali(zero["emb"], prova["emb"]):
            return "embedding cambiato"
        for t in range(dest + 1):
            if not FL.uguali(a[t], b[t]):
                return f"x{t} cambiato prima della reiniezione"
        if not FL.uguali(zero["grezze"][dest], prova["grezze"][dest]):
            return f"uscita grezza del blocco {dest} cambiata"
        i = dest + 1
    if not FL.uguali(a[i][~img], b[i][~img]) or torch.equal(a[i][img], b[i][img]):
        return f"x{i} deve cambiare solo nelle posizioni immagine"
    # La cattura ha già verificato x0 e ogni altro tap nei due forward.
    for sito, tap in FA.SITI_MUDD.items():
        for t in tap[1:]:
            if torch.equal(a[t], b[t]):
                return f"MUDD {sito}, x{t} invariato"
    if torch.equal(zero["logits"], prova["logits"]):
        return "logit invariati"
    return ""


def verifica_fusione(x, model, uno):
    """Una sola immagine e tutti i rami attivi. Servono solo le uscite dei proiettori e gli embedding."""
    moduli = model.projector_modules()
    moduli["embedding"] = model.language_model.get_input_embeddings()
    uscite = {k: [] for k in moduli}
    fusi = [b for b, _ in FA.VARIANTI[x][1]]
    with torch.no_grad(), FA.perturbato(model, fusi, sigma=0.1), ExitStack() as hooks:
        for k, modulo in moduli.items():
            hooks.enter_context(modulo.register_forward_hook(lambda m, a, o, k=k: uscite[k].append(o)))
        model.eval()
        model(**uno)
    emb = uscite["embedding"][0][uno["input_ids"] == IMAGE_PAD_ID]
    p = uscite["principale"][0].float()
    somma, ogni_passo = p, p.to(emb.dtype).float()
    for b in fusi:
        ramo = uscite[str(b)][0].float()
        somma = somma + ramo
        ogni_passo = (ogni_passo + ramo).to(emb.dtype).float()
    check(f"{x}: fusione del principale e dei rami {fusi} in FP32, un solo arrotondamento a BF16",
          all(len(v) == 1 for v in uscite.values()) and emb.dtype == torch.bfloat16
          and torch.equal(emb, somma.to(emb.dtype)) and not torch.equal(emb, ogni_passo.to(emb.dtype))
          and not torch.equal(emb, p.to(emb.dtype)))


def test_passo_zero_e_mudd():
    batch, ex1, ex2 = lotto_diagnostico()
    check("lotto: griglia rettangolare, padding e una riga con due immagini",
          batch["spatial_shapes"].tolist() == [[4, 6], [2, 4], [4, 4]] and len(ex1) != len(ex2) and len(ex2.grids) == 2,
          batch["spatial_shapes"].tolist())
    img = batch["input_ids"] == IMAGE_PAD_ID
    n_img = int(img.sum())
    uno = {k: v for k, v in trainer.collate([ex1]).items() if torch.is_tensor(v) and k != "labels"}
    riferimenti = []
    for x, (_, rami) in FA.VARIANTI.items():
        model = variante(x)
        try:
            prima = FL.adapter_cpu(model)
            zero = traccia_iniziale(x, model, batch, riferimenti)
            train = FA.logit_su(model, batch, "train")
            if not rami:  # A precede B e C, D precede E e F
                base, rif, train_rif = x, zero, train
            else:
                FA.verifica_passo_zero(check, f"{x} al passo zero rispetto a {base}", rif, zero)
                check(f"{x}: logit uguali a {base} in addestramento", FL.uguali(train, train_rif))
            del train
            attese = [(d, n_img) for _, d in rami if d != "ingresso"]
            check(f"{x}: una reiniezione per blocco assegnato in valutazione e addestramento",
                  model.reinjection_log == attese * 2)
            for b, dest in rami:
                caso = f"{x}: ramo {b}, inserimento {dest}"
                with FA.perturbato(model, [b]):
                    prova = FA.cattura(model, batch, caso)
                errore = errore_perturbazione(zero, prova, dest, img)
                check(caso, not errore, errore)
                if (x, b) == ("C", 8):
                    check("C: ramo 8 rifiutato come fusione e dopo il blocco 1",
                          all(errore_perturbazione(zero, prova, d, img) for d in ("ingresso", 1)))
                if (x, b) == ("E", 24):
                    check("E: ramo 24 rifiutato come reiniezione dopo il blocco 2",
                          bool(errore_perturbazione(zero, prova, 2, img)))
                del prova
            del zero
            if x in ("B", "E"):
                verifica_fusione(x, model, uno)
            check(f"{x}: adapter invariato dopo le perturbazioni", FL.adapter_uguali(model.adapter_state_dict(), prima))
        finally:
            model.remove_hooks()


def test_testo_cache_e_residui():
    lm, _ = componenti()
    proc = ProcessoreFinto()
    testo = {"input_ids": torch.as_tensor(FA.esempio_testo(proc, FA.DOMANDA_TESTO, "f1-prefill-vuoto").input_ids,
                                          dtype=torch.long)[None]}
    violetto = FA.logit_su_lm(lm, testo)
    prompt = FA.esempio_due_immagini(proc, png(32, 64, 2), png(64, 64, 3), "Two?", None, "f1-prefill-vuoto")
    for x in FA.VARIANTI:
        model = variante(x)
        check(f"{x}: solo testo, logit uguali a Violetto senza hook", torch.equal(FA.logit_su(model, testo, "eval"), violetto))
        with FA.perturbato(model, [b for b, _ in model.aux]):
            p = FA.parita_cache(model, prompt, "cpu", nuovi=6)
        reinj = sorted(d for _, d in model.aux if d != "ingresso")
        once = all(sorted(r[0] for r in p[k]) == reinj and all(r[1] == p["token_immagine_prompt"] for r in p[k])
                   for k in ("reiniezioni_generazione", "reiniezioni_forward"))
        check(f"{x}: cache contro forward completo con residui non nulli (Δ max {p['diff_max']:.3g}, token uguali salvo "
              "quasi-pareggi), reiniezione una volta nel prefill", p["entro_tolleranza"]
              and p["token_uguali_salvo_quasi_pareggi"] and once, {k: p[k] for k in ("diff_max", "token_diversi",
                                                                                   "reiniezioni_generazione")})
        model.remove_hooks()
    check("hook tolti: Violetto da solo di nuovo uguale a prima", torch.equal(FA.logit_su_lm(lm, testo), violetto))
    m = variante("C")
    m._armed = {0: ((torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long)), torch.zeros(1, 64))}
    check("residuo armato e non consumato: errore e stato ripulito", raises(m._check_consumed, RuntimeError) and not m._armed)
    batch, _, _ = lotto_diagnostico()
    stub = copy.deepcopy(batch)
    stub["input_ids"] = stub["input_ids"].masked_fill(stub["input_ids"] == IMAGE_PAD_ID, 1000)
    check("token <|image_pad|> diversi dalle feature: errore", raises(lambda: m(**stub), ValueError))
    m.remove_hooks()


# ---------------------------------------------------------------- trainer

def test_config_f1_4():
    ricetta = trainer.carica_config(RICETTA)
    cfgs = {x: config_registrata(x) for x in FA.VARIANTI}
    cfgs2 = {x: config_registrata(x, FA.NOME_LN) for x in FA.VARIANTI}
    check("config F1/4 registrate delle sei varianti nelle due serie valide, col blocco e i rami della variante",
          all(c["formato"] == trainer.FORMATO_F1_4 and c["vision_feature_block"] == FA.VARIANTI[x][0]
              and c["rami_ausiliari"] == FA.rami_json(x) for cs in (cfgs, cfgs2) for x, c in cs.items()))
    check("config F1/4: NorMuon sulle due matrici del principale e di ogni ramo",
          cfgs["F"]["ottimizzatore"]["normuon"]["tensori"] == trainer.matrici_adapter(rami("F"))
          and len(cfgs["F"]["ottimizzatore"]["normuon"]["tensori"]) == 8
          and cfgs["A"]["ottimizzatore"]["normuon"]["tensori"] == ["projector.fc1.weight", "projector.fc2.weight"])
    diverse = FL.chiavi_diverse(cfgs)
    altri_ottimizzatore = {json.dumps({**c["ottimizzatore"], "normuon": {**c["ottimizzatore"]["normuon"],
                                                                         "tensori": None}}, sort_keys=True)
                           for c in cfgs.values()}
    check("config F1/4: diverse solo per blocco, rami, NorMuon (tensori) e pesi iniziali (digest e origine propri)",
          set(diverse) == {"vision_feature_block", "rami_ausiliari", "ottimizzatore", "inizializzazione"}
          and len(altri_ottimizzatore) == 1, diverse)
    check("config F1/4: serie 2 uguale alla serie 1 salvo la LayerNorm con γ e β e i pesi iniziali",
          all(FL.chiavi_diverse({"1": cfgs[x], "2": cfgs2[x]}) == ["inizializzazione", "projector_input_norm"]
              and cfgs2[x]["projector_input_norm"] == FA.NORM_SERIE[FA.NOME_LN] for x in FA.VARIANTI))
    c = cfgs["C"]
    bad = [{**c, "rami_ausiliari": [{"blocco_vit": 26, "inserimento": 0}]},
           {**c, "rami_ausiliari": [{"blocco_vit": 8, "inserimento": 48}]},
           {**c, "ottimizzatore": {**c["ottimizzatore"], "normuon": {**c["ottimizzatore"]["normuon"],
                                                                     "tensori": trainer.matrici_adapter(None)}}},
           {**c, "ottimizzatore": {**c["ottimizzatore"], "normuon": {**c["ottimizzatore"]["normuon"],
                                                                     "tensori": trainer.matrici_adapter(rami("B"))[:-1]}}},
           {k: v for k, v in c.items() if k != "rami_ausiliari"},
           {**ricetta, "rami_ausiliari": rami("B")}]
    check("config F1/4 rifiutate: blocco oltre il principale, inserimento fuori, NorMuon senza le matrici dei rami o con "
          "una mancante, campo assente; F1/3 col campo", all(raises(lambda b=b: trainer.valida_config(b), ValueError)
                                                             for b in bad))


def test_gruppi_effettivi():
    model = variante("C")
    model.set_trainable("f1")
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    cfg = config_registrata("C")
    opt, _, groups = trainer.costruisci_ottimizzatore(cfg, trainable, 10, "cpu")
    eff = trainer.gruppi_effettivi(opt, trainable, groups)
    muon, adam = opt.ottimizzatori["normuon"], opt.ottimizzatori["adamw"]
    check("gruppi effettivi: ogni tensore una volta, NorMuon sulle sei matrici, AdamW sul resto",
          eff["una_volta"] and eff["per_ottimizzatore"] == {"normuon": 6, "adamw": 7}
          and sorted(n for n, o in groups.items() if o == "normuon") == sorted(trainer.matrici_adapter(rami("C"))), eff)
    check("gruppi della serie 1: un solo gruppo AdamW, nessuna norm appresa",
          len(adam.param_groups) == 1 and eff["norm_apprese"] == {})
    p0 = adam.param_groups[0]["params"][0]
    adam.param_groups[0]["params"].append(muon.param_groups[0]["params"][0])
    check("gruppi effettivi: tensore in due ottimizzatori rifiutato",
          raises(lambda: trainer.gruppi_effettivi(opt, trainable, groups), RuntimeError))
    adam.param_groups[0]["params"].pop()
    adam.param_groups[0]["params"].remove(p0)
    check("gruppi effettivi: tensore mancante rifiutato", raises(lambda: trainer.gruppi_effettivi(opt, trainable, groups),
                                                                 RuntimeError))
    adam.param_groups[0]["params"].insert(0, p0)
    adam.param_groups[0]["params"].append(torch.nn.Parameter(torch.zeros(2)))
    check("gruppi effettivi: tensore estraneo rifiutato", raises(lambda: trainer.gruppi_effettivi(opt, trainable, groups),
                                                                 RuntimeError))
    adam.param_groups[0]["params"].pop()
    sbagliati = {**groups, "projector.fc1.weight": "adamw"}
    check("gruppi effettivi: tensore nell'ottimizzatore sbagliato rifiutato",
          raises(lambda: trainer.gruppi_effettivi(opt, trainable, sbagliati), RuntimeError))
    model.remove_hooks()


def scene_finte(n: int = 160, root: Path | None = None):
    """Scene nel formato 2 della selezione: geometria, grafici, formule e pagine; PNG di 4-6 patch per lato."""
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
                       "capacita": __import__("limite_vl.f1_mix", fromlist=["CAPACITA_DI"]).CAPACITA_DI[comp],
                       "domanda": f"Question {i % 7}?", "risposta": "first", "opzioni": [], "membro": f"{scene}.png",
                       "sha256": dati.sha256_bytes(data), "dimensioni": [w, h]})
        pngs[scene] = data
    return scenes, pngs


# ---------------------------------------------------------------- LayerNorm appresa (serie 2, scheda §19)

AFF = "layernorm-affine"


def nomi_norm(x: str) -> list[str]:
    """γ e β (norm.weight, norm.bias) della LayerNorm appresa del principale e dei rami della variante."""
    return ["projector.norm.weight", "projector.norm.bias"] + [
        f"aux_projectors.{b}.norm.{t}" for b, _ in FA.VARIANTI[x][1] for t in ("weight", "bias")]


@torch.no_grad()
def verifica_effetto_norm(m, batch, base):
    principale = m.projector.norm
    ramo = m.aux_projectors["8"].norm
    try:
        principale.weight.mul_(2.0)
        g_cambia = not torch.equal(base, FA.logit_su(m, batch, "eval"))
        principale.weight.fill_(1.0)
        principale.bias.fill_(0.1)
        b_cambia = not torch.equal(base, FA.logit_su(m, batch, "eval"))
        principale.bias.zero_()
        ramo.weight.mul_(3.0)
        ramo.bias.fill_(0.5)
        ramo_zero = torch.equal(base, FA.logit_su(m, batch, "eval"))
        with FA.perturbato(m, [8], sigma=0.1):
            con = FA.logit_su(m, batch, "eval")
            ramo.weight.fill_(1.0)
            ramo.bias.zero_()
            senza = FA.logit_su(m, batch, "eval")
    finally:
        for norm in (principale, ramo):
            norm.weight.fill_(1.0)
            norm.bias.zero_()
    check("norm appresa: γ e β del principale entrano nel modello; quelli di un ramo contano solo con la seconda matrice "
          "non nulla", g_cambia and b_cambia and ramo_zero and not torch.equal(con, senza))


def test_norm_appresa():
    batch, _, _ = lotto_diagnostico()

    def con_rami(m):
        with FA.perturbato(m, [b for b, _ in m.aux], sigma=0.1):
            return FA.logit_su(m, batch, "eval")

    for x in ("B", "C", "F"):
        old = variante(x)
        sd_old = FL.adapter_cpu(old)
        logit_old = {m: FA.logit_su(old, batch, m) for m in ("eval", "train")}
        if x in ("B", "C"):
            logit_old["perturbati"] = con_rami(old)
        old.remove_hooks()
        new = variante(x, projector_input_norm=AFF)
        sd_new = FL.adapter_cpu(new)
        nomi = nomi_norm(x)
        check(f"norm appresa {x}: tensori della serie 1 uguali, più γ e β del principale e di ogni ramo",
              sorted(set(sd_new) - set(sd_old)) == sorted(nomi) and set(sd_old) <= set(sd_new)
              and all(FL.uguali(sd_new[k], sd_old[k]) for k in sd_old), sorted(set(sd_new) - set(sd_old)))
        check(f"norm appresa {x}: γ = 1 e β = 0 in float32, un elemento per canale dell'encoder (32)",
              all(sd_new[n].dtype == torch.float32 and tuple(sd_new[n].shape) == (32,)
                  and bool((sd_new[n] == (1.0 if n.endswith("weight") else 0.0)).all()) for n in nomi))
        check(f"norm appresa {x}: i rami usano la norm del principale",
              new.projector.input_norm == AFF and all(new.aux_projectors[str(b)].input_norm == AFF for b, _ in new.aux))
        base = FA.logit_su(new, batch, "eval")
        check(f"norm appresa {x}: logit uguali bit per bit alla norm senza parametri, in valutazione e in addestramento",
              FL.uguali(logit_old["eval"], base) and FL.uguali(logit_old["train"], FA.logit_su(new, batch, "train")))
        if x in ("B", "C"):
            check(f"norm appresa {x}: con residui non nulli γ = 1 e β = 0 danno ancora gli stessi logit",
                  FL.uguali(logit_old["perturbati"], con_rami(new)))
        del logit_old
        if x == "C":
            verifica_effetto_norm(new, batch, base)
        new.remove_hooks()
    check("norm appresa: i rami non accettano la norm assente",
          raises(lambda: modeling.aux_projector(8, 8, 8, "rows", "none"), ValueError))


def controlla_primi_passi(check, caso, adapter, fermi, passi):
    """Con fc2 a zero restano fermi solo fc1 e la norm dei rami. Usa il check della suite chiamante."""
    primo, secondo = passi
    for campo, nome in (("norme_gradiente_tensori", "gradiente"), ("norma_aggiornamento_tensori", "aggiornamento")):
        for i, (passo, zeri) in enumerate(((primo, fermi), (secondo, set()))):
            valori = passo[campo]
            errati = [n for n in zeri if valori.get(n) != 0]
            errati += [n for n in adapter - zeri if valori.get(n) is None or not valori[n] > 0]
            check(f"trainer {caso}: {nome} atteso per ogni tensore al passo {i}", not errati, sorted(errati) or "")


def test_trainer_norm(tmp: Path):
    """Fusione all'ingresso con norm per patch. Il caso reiniettato con block_norm è in test_f1_architetture_3."""
    cfg = config_registrata("E", FA.NOME_LN, esempi_per_passo=2)
    model = variante("E", projector_input_norm=AFF)
    prima = FL.adapter_cpu(model)
    out = trainer.addestra(model, ProcessoreFinto(), *scene_finte(4), cfg, tmp, "cpu")
    check("trainer E: fusione senza reiniezioni, backbone invariati",
          out["ok"] and not model.reinjection_log and out["congelati_identici"] == {"vision": True, "language_model": True})
    fermi = {f"aux_projectors.{b}.{m}.{t}" for b in (8, 16, 24) for m in ("fc1", "norm") for t in ("weight", "bias")}
    controlla_primi_passi(check, "E", model.adapter_parameter_names(), fermi, dati.leggi_jsonl(tmp / "passi.jsonl"))
    dopo = FL.adapter_cpu(model)

    batch = lotto_diagnostico()[0]
    logit = FA.logit_su(model, batch, "eval")
    model.remove_hooks()
    ck = trainer.ultimo_checkpoint(tmp)
    vl = json.loads((ck / modeling.ADAPTER_CONFIG).read_text())

    # Stessi rami, ma senza γ e β nella serie 1. Entrambi i rifiuti devono lasciare i pesi intatti.
    vecchio = variante("E")
    vecchio.save_adapter(str(tmp / "vecchio"))
    stato = FL.adapter_cpu(vecchio)
    check("serie 1: checkpoint con norm appresa rifiutato senza toccare i pesi",
          raises(lambda: vecchio.load_adapter(str(ck)), ValueError) and FL.adapter_uguali(FL.adapter_cpu(vecchio), stato))
    vecchio.remove_hooks()
    nuovo = variante("E", projector_input_norm=AFF)
    nuovo.load_adapter(str(ck))
    check("norm appresa: checkpoint ricaricato con la stessa norm, gli stessi pesi e logit",
          vl["projector_input_norm"] == AFF and FL.adapter_uguali(FL.adapter_cpu(nuovo), dopo)
          and torch.equal(logit, FA.logit_su(nuovo, batch, "eval")))
    check("serie 2: adapter senza norm appresa rifiutato senza toccare i pesi",
          raises(lambda: nuovo.load_adapter(str(tmp / "vecchio")), ValueError) and FL.adapter_uguali(FL.adapter_cpu(nuovo), dopo))
    nuovo.load_adapter_state(prima, "iniziale")
    check("norm appresa: stato del modello con γ e β accettato; lo stesso senza un tensore rifiutato",
          FL.adapter_uguali(FL.adapter_cpu(nuovo), prima)
          and raises(lambda: nuovo.load_adapter_state({k: v for k, v in prima.items() if k != "projector.norm.bias"}),
                     ValueError))
    nuovo.remove_hooks()


def test_gruppi_norm():
    model = variante("C", projector_input_norm=AFF)
    model.set_trainable("f1")
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    norms = set(nomi_norm("C"))
    for wd in (0.0, 0.1):  # la config registrata ha weight decay zero; 0.1 è la controprova
        cfg = config_registrata("C", FA.NOME_LN, weight_decay=wd)
        opt, _, groups = trainer.costruisci_ottimizzatore(cfg, trainable, 10, "cpu")
        eff = trainer.gruppi_effettivi(opt, trainable, groups)
        adam = opt.ottimizzatori["adamw"]
        altri = [n for n, o in groups.items() if o == "adamw" and n not in norms]
        check(f"gruppi con γ e β (weight decay della config {wd}): NorMuon sulle sei matrici, AdamW sugli altri 13 "
              "tensori; γ e β in un gruppo AdamW senza weight decay, gli altri col weight decay della config",
              cfg["projector_input_norm"] == AFF and eff["una_volta"] and eff["per_ottimizzatore"] == {"normuon": 6, "adamw": 13}
              and sorted(eff["norm_apprese"]) == sorted(norms) and eff["norm_apprese_in_adamw_senza_weight_decay"]
              and len(adam.param_groups) == 2 and adam.param_groups[1]["weight_decay"] == 0.0
              and adam.param_groups[1]["lr"] == adam.param_groups[0]["lr"]
              and all(eff["weight_decay_per_tensore"][n] == wd for n in altri), eff["norm_apprese"])
    adam.param_groups[1]["weight_decay"] = 0.1
    check("gruppi con γ e β: weight decay non nullo su γ e β rifiutato",
          raises(lambda: trainer.gruppi_effettivi(opt, trainable, groups), RuntimeError))
    adam.param_groups[1]["weight_decay"] = 0.0
    cfg_a = {**cfg, "ottimizzatore": {"tipo": "adamw"}}
    opt_a, _, groups_a = trainer.costruisci_ottimizzatore(cfg_a, trainable, 10, "cpu")
    eff_a = trainer.gruppi_effettivi(opt_a, trainable, groups_a)
    check("gruppi con γ e β, solo AdamW: due gruppi, γ e β senza weight decay",
          len(opt_a.param_groups) == 2 and eff_a["norm_apprese_in_adamw_senza_weight_decay"] and eff_a["una_volta"])
    model.remove_hooks()


# ---------------------------------------------------------------- pesi dei rami

def test_pesi_ausiliari():
    w = inizializzazione.pesi_ausiliario(16, 4608, 1280, 1280)
    b = 1 / math.sqrt(4608)
    b32 = float(torch.tensor(b, dtype=torch.float32))
    m = float(w["fc1.weight"].abs().max())
    check("rami: prima matrice entro il limite float32 (il ramo 16 lo tocca: oltre il limite in doppia precisione)",
          m <= b32 and m > b, (m, b, b32))
    again = inizializzazione.pesi_ausiliario(16, 4608, 1280, 1280)
    check("rami: stessi tensori dal seme, seconda matrice e bias a zero", all(torch.equal(w[k], again[k]) for k in w)
          and not w["fc2.weight"].any() and not w["fc2.bias"].any() and w["fc1.weight"].dtype == torch.float32)


# ---------------------------------------------------------------- mix finto nel formato di data/f1/mm-1

def mm_finto(root: Path, scenes, pngs) -> tuple[Path, Path]:
    """Cartella nel formato di data/f1/mm-1: selezione, tar, ordine, esempi-mm, pacchetti (mm-sviluppo,
    mm-sviluppo-stile-nuovo, supplemento-32090, f1-addestramento-campione) e manifest; insiemi finti con lo sviluppo."""
    import test_f1_livello as tll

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
    tll.sviluppo_finto(sets, tpa)
    return out, sets


# ---------------------------------------------------------------- verifiche dati

def pannello_finto(voci: list[tuple[str, str, int | None]]) -> list[dict]:
    return [{"benchmark": b, "item": it, "pos": 0, "phash": None if h is None else f"{h:016x}",
             "pixel_sha256": None} for b, it, h in voci]


def test_verifiche_funzioni():
    h = 0x0F0F_0F0F_0F0F_0F0F
    voci = pannello_finto([("mathvista", "a:1", h ^ 0b1), ("dynamath", "b:2", h ^ 0b11), ("mathvista", "c:3", h ^ 0b111),
                           ("mathvista", "d:4", h ^ 0b1111), ("ocrbench", "e:5", h ^ 0b11111), ("x", "f:6", None)])
    pan = MV.Pannello(voci)
    imgs = [{"split": "addestramento", "famiglia": "formule", "scena": "s1", "sha256": "A" * 64, "phash": h},
            {"split": "mm-sviluppo", "famiglia": "grafici", "scena": "s2", "sha256": "B" * 64, "phash": ~h & (2 ** 64 - 1)}]
    righe = MV.corrispondenze(imgs, pan)
    check("pHash: tutte le voci entro 4 senza taglio (4 su 5, la quinta a 5), voci senza pHash escluse",
          len(righe) == 4 and [r["distanza"] for r in righe] == [1, 2, 3, 4] and [r["rango"] for r in righe] == [0, 1, 2, 3])
    tagliate = MV.taglio_32093(righe)
    check("pHash: taglio del 32093 = primi tre vicini", len(tagliate) == 3 and ("A" * 64, "mathvista/d:4", 4) not in tagliate)
    man = [{"sha256_png": "A" * 64, "voce": "mathvista/a:1", "distanza": 1}]
    conf = MV.confronta_manifest(righe, man)
    check("pHash: righe del manifest dentro il taglio riprodotto, una oltre il terzo vicino",
          conf["manifest_contenuto"] and conf["oltre_il_terzo_vicino"] == 1 and conf["corrispondenze_senza_taglio"] == 4)
    fuori = MV.confronta_manifest(righe, [{"sha256_png": "A" * 64, "voce": "mathvista/d:4", "distanza": 4}])
    check("pHash: una riga del manifest fuori dal taglio si vede", not fuori["manifest_contenuto"])
    rp = MV.riepilogo(righe, imgs, "split")
    check("pHash: riepilogo per split con immagini controllate, uniche e corrispondenze",
          rp == {"addestramento": {"immagini_controllate": 1, "immagini_con_corrispondenze": 1, "corrispondenze": 4},
                 "mm-sviluppo": {"immagini_controllate": 1, "immagini_con_corrispondenze": 0, "corrispondenze": 0}}, rp)
    pb = MV.per_benchmark(righe, "split")
    check("pHash: per split e benchmark", pb["addestramento"]["mathvista"] == {"corrispondenze": 3, "immagini_uniche": 1,
                                                                               "voci_uniche": 3}, pb)
    many = [{**righe[0], "sha256": f"{i:064d}", "distanza": 4 if i else 2, "split": ("a", "b")[i % 2],
             "benchmark": ("m", "d", "o")[i % 3], "famiglia": "f", "scena": f"s{i}", "voce": f"v{i}"} for i in range(40)]
    scelte = MV.scegli_da_guardare(many, vicini=3, strati=4, sempre=[("s7", "v7")])
    motivi = [r["motivo"] for r in scelte]
    check("da guardare: la più vicina (unica alla distanza minima), una per strato fino al limite, il termine di confronto",
          motivi[0] == "più vicina" and scelte[0]["distanza"] == 2 and sum(m.startswith("strato") for m in motivi) == 4
          and motivi.count("termine di confronto (esito noto)") <= 1 and len({id(r) for r in scelte}) == len(scelte))
    scelte2 = MV.scegli_da_guardare([dict(r) for r in many], vicini=3, strati=4)
    check("da guardare: scelta riproducibile col seme", [r["scena"] for r in scelte2] == [r["scena"] for r in scelte[:len(scelte2)]])
    data_a, data_b, data_c = png(32, 32, 1), png(32, 32, 2), png(32, 32, 3)
    training = [{"sha256": dati.sha256_bytes(data_a), "domanda": "Q1?", "origine": "pilota1-31880", "compito": "coord/quadrant"},
                {"sha256": dati.sha256_bytes(data_b), "domanda": "Q2?", "origine": "elenco-ampio-1", "compito": "coord/elenco"}]
    righe_c = [{"id": "1", "immagine": "a", "domanda": "Q1?"}, {"id": "2", "immagine": "b", "domanda": "Q9?"},
               {"id": "3", "immagine": "c", "domanda": "Q1?"}]
    classi, conti = MV.classifica_campione(righe_c, {"a": data_a, "b": data_b, "c": data_c}, training)
    check("campione storico: tre classi che sommano al totale", [c["classe"] for c in classi] == list(MV.CLASSI)
          and sum(conti.values()) == 3 and all(v == 1 for v in conti.values()), conti)
    from PIL import Image

    buf = io.BytesIO()
    Image.open(io.BytesIO(data_c)).save(buf, format="PNG", compress_level=1)
    altro = buf.getvalue()
    pix = [{**training[0], "pixel_sha256": MV.hash_immagine(altro)[1]}]
    classi2, _ = MV.classifica_campione([{"id": "3", "immagine": "c", "domanda": "Q1?"}], {"c": data_c}, pix)
    check("campione storico: stessa immagine con byte diversi ritrovata dai pixel",
          altro != data_c and classi2[0]["classe"] == MV.CLASSI[0] and classi2[0]["solo_pixel"])


def test_verifiche_job(tmp: Path):
    scenes, pngs = scene_finte(40)
    data, _ = mm_finto(tmp, scenes, pngs)
    ex = [json.loads(x) for x in gzip.open(data / "esempi-mm.jsonl.gz", "rt")]
    nostra = next(e for e in ex if e["split"] == "addestramento")
    h = MV.hash_immagine(pngs[nostra["scena"]])[0]
    dev = next(e for e in ex if e["condizione"] == "sviluppo-stile-nuovo")
    tar_dev = MV.membri_tar(data / "valutazione/mm-sviluppo-stile-nuovo/immagini.tar")
    data_dev = next(d for d in tar_dev.values() if dati.sha256_bytes(d) == dev["sha256"])
    h_dev = MV.hash_immagine(data_dev)[0]
    voci = pannello_finto([("mathvista", "m:1", h ^ 0b11), ("dynamath", "d:2", h ^ 0b1), ("mathvista", "m:3", h ^ 0b1111),
                           ("dynamath", "d:4", h ^ 0b111), ("ocrbench", "o:5", h_dev ^ 0b1)])
    voci.append({**voci[1], "pos": 1, "phash": f"{~h & (2 ** 64 - 1):016x}"})  # seconda immagine di d:2, lontana
    pannello = tmp / "pannello"
    pannello.mkdir()
    (pannello / "index.json").write_text(json.dumps({"convenzione_immagini": "rgb-su-bianco/1", "items": voci}))
    man = json.loads((data / "manifest.json").read_text())
    man["ingressi"]["pannello"]["index_sha256"] = provenance.sha256_file(pannello / "index.json")
    man["decontaminazione"]["evidenze_phash_negli_esempi"] = [
        {"sha256_png": nostra["sha256"], "voce": "dynamath/d:2", "distanza": 1}]
    (data / "manifest.json").write_text(json.dumps(man))
    salvati = (MV.RIGHE_MANIFEST, MV.PNG_DISTINTI_MANIFEST, MV.RIGHE_CAMPIONE, MV.F11)
    try:
        MV.RIGHE_MANIFEST, MV.PNG_DISTINTI_MANIFEST, MV.RIGHE_CAMPIONE = 1, 1, 6
        MV.F11 = {**MV.F11, "scena": nostra["scena"], "voce": "dynamath/d:2", "distanza": 1}

        chieste = []

        def risolvi(items):  # immagini dei benchmark finte, una per voce
            chieste.extend(items)
            return [png(48, 48, 300 + i) for i, _ in enumerate(items)], []

        out = tmp / "verifiche"
        code = MV.esegui(Namespace(dati=data, pannello=pannello, out=out, workers=1), risolvi=risolvi)
        rep = json.loads((out / "verifiche.json").read_text())
        check("verifiche finte: conformi, mix intatto", code == 0 and rep["esito"] == "conforme" and rep["controlli"]["mix_intatto"],
              {k: v for k, v in rep["controlli"].items() if not v})
        mm = rep["phash"]["esempi_mm_e_campione_32078"]
        check("verifiche finte: cinque corrispondenze senza taglio (quattro su un PNG di training, una nello stile nuovo)",
              mm["corrispondenze"] == 5 and mm["immagini_con_corrispondenze"] == 2
              and mm["per_split"]["addestramento"]["corrispondenze"] == 4
              and mm["per_split"]["mm-sviluppo-stile-nuovo"]["corrispondenze"] == 1, mm["per_split"])
        cf = rep["phash"]["confronto_col_32093"]
        check("verifiche finte: taglio riprodotto a tre vicini e quarta corrispondenza oltre il taglio",
              cf["taglio_riprodotto"] == 4 and cf["oltre_il_terzo_vicino"] == 1 and cf["manifest_contenuto"], cf)
        cs = rep["campione_storico"]
        check("verifiche finte: campione storico 4 + 1 + 1 = 6",
              cs["conteggi"] == {MV.CLASSI[0]: 4, MV.CLASSI[1]: 1, MV.CLASSI[2]: 1} and cs["totale"] == 6, cs["conteggi"])
        visti = json.loads((out / "phash" / "da_guardare.json").read_text())["casi"]
        check("verifiche finte: fogli da guardare scritti, senza testi dei benchmark",
              visti and all((out / "phash" / "fogli" / v["foglio"]).is_file() for v in visti)
              and all(set(v) >= {"voce", "distanza", "motivo"} for v in visti))
        tsv = (out / "phash" / "corrispondenze.tsv").read_text().splitlines()
        check("verifiche finte: corrispondenze.tsv con tutte le righe", len(tsv) == 1 + 5)
        d2 = sorted(it["pos"] for it in chieste if (it["benchmark"], it["item"]) == ("dynamath", "d:2"))
        check("verifiche finte: chieste tutte le posizioni di un elemento con più immagini (d:2, sempre fra i casi)",
              d2 == [0, 1], d2)

        # fogli extra: la corrispondenza d:2 (pos 0) del PNG di training, con l'immagine del benchmark uguale a quella
        # del mix (pHash nell'indice ricalcolato da quei byte: distanza 0, pixel identici)
        voci_x = [dict(v) for v in voci]
        voci_x[1]["phash"] = f"{h:016x}"
        pannello_x = tmp / "pannello-extra"
        pannello_x.mkdir()
        (pannello_x / "index.json").write_text(json.dumps({"convenzione_immagini": "rgb-su-bianco/1", "items": voci_x}))
        campi = tsv[0].split("\t")
        righe_tsv = [dict(zip(campi, x.split("\t"))) for x in tsv[1:]]
        riga = next(r for r in righe_tsv if r["voce"] == "dynamath/d:2" and r["split"] == "addestramento")
        riga["distanza"] = "0"
        extra_tsv = tmp / "corrispondenze-extra.tsv"
        extra_tsv.write_text("\t".join(campi) + "\n" + "\t".join(riga[c] for c in campi) + "\n")

        def risolvi_x(items):
            return [pngs[nostra["scena"]] if (it["item"], it["pos"]) == ("d:2", 0) else png(48, 48, 7) for it in items], []

        out_x = tmp / "extra"
        args_x = Namespace(dati=data, pannello=pannello_x, out=out_x, workers=1, extra_da=extra_tsv,
                           caso=[[nostra["scena"], "dynamath/d:2", "0"]])
        code_x = MV.esegui_extra(args_x, risolvi=risolvi_x)
        rx = json.loads((out_x / "extra.json").read_text())
        check("verifiche finte, fogli extra: conformi, distanza 0 ricalcolata, pixel identici, foglio scritto",
              code_x == 0 and rx["esito"] == "conforme" and rx["casi"][0]["distanza_ricalcolata"] == 0
              and rx["casi"][0]["pixel_identici"] and (out_x / "foglio-extra.png").is_file(),
              {k: v for k, v in rx["controlli"].items() if not v})
        try:
            MV.esegui_extra(Namespace(**{**vars(args_x), "out": tmp / "extra-2", "caso": [["assente", "dynamath/d:2", "0"]]}),
                            risolvi=risolvi_x)
            assente = False
        except ValueError:
            assente = True
        check("verifiche finte, fogli extra: un caso assente dalle corrispondenze è un errore", assente)
    finally:
        MV.RIGHE_MANIFEST, MV.PNG_DISTINTI_MANIFEST, MV.RIGHE_CAMPIONE, MV.F11 = salvati


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    test_aux_spec()
    test_modello()
    test_config_f1_4()
    test_gruppi_effettivi()
    test_gruppi_norm()
    test_passo_zero_e_mudd()
    test_testo_cache_e_residui()
    test_verifiche_funzioni()
    test_pesi_ausiliari()
    test_norm_appresa()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for name, fn in (("ricarica", test_ricarica), ("trainer-norm", test_trainer_norm),
                         ("verifiche", test_verifiche_job)):
            (tmp / name).mkdir()
            fn(tmp / name)
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
