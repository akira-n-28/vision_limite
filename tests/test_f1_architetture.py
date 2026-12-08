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
  stati diversi dopo l'inserimento; i controlli falliscono se il ramo entra nel posto sbagliato;
- solo testo uguale a Violetto; generazione con la cache contro forward completo con residui non nulli; reiniezione una
  volta nel prefill e mai nella decodifica;
- trainer: formato limite-vl-f1/4 (rami, NorMuon su tutte e sole le matrici), gruppi effettivi (tensore ripetuto,
  mancante, estraneo o nell'ottimizzatore sbagliato = errore), tre passi veri con gradiente nullo sulla prima matrice al
  primo passo e non nullo dal secondo, schedule sui passi totali, checkpoint multilivello ricaricato con gli stessi
  logit;
- funzioni del collaudo: analisi dei passi, tempi, tempi del confronto fra livelli, stima delle ore con l'intervallo;
- collaudo finto: inizializza, configura e collaudo da capo a fondo su CPU (dati finti nel formato di data/f1/mm-1);
- verifiche dati: corrispondenze pHash senza tagli e taglio del 32093 riprodotto, scelta dei casi da guardare,
  campione storico in tre classi che sommano al totale, job finto completo.
Importa torch e transformers: in un job CPU o sul portatile."""
from __future__ import annotations

import copy
import functools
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
from limite_vl import f1_dati, limite_code, modeling, processing, provenance  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402
from limite_vl.processing import EOS_ID, IGNORE, IMAGE_PAD_ID, VISION_END_ID, VISION_START_ID, Example  # noqa: E402

FAILS: list[str] = []
RICETTA = ROOT / "config/runs/f1-mm-1-collaudo.json"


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

def test_passo_zero_e_mudd():
    batch, ex1, ex2 = lotto_diagnostico()
    check("lotto: griglia rettangolare, padding e una riga con due immagini",
          batch["spatial_shapes"].tolist() == [[4, 6], [2, 4], [4, 4]] and len(ex1) != len(ex2) and len(ex2.grids) == 2,
          batch["spatial_shapes"].tolist())
    lm, _ = componenti()
    tracce, logit_train = {}, {}
    for x in FA.VARIANTI:
        model = variante(x)
        tracce[x] = FA.cattura(model, batch, "eval")
        logit_train[x] = FA.logit_su(model, batch, "train")
        est = FA.estrazione_una_passata(model, tracce[x])
        check(f"{x}: estrazione in una passata (blocchi 0..{est['principale']} una volta, rami = hidden_states[k + 1], "
              f"principale = post_layernorm)", est["ok"], {k: v for k, v in est.items() if v is False})
        cm = FA.coerenza_mudd(tracce[x])
        check(f"{x}: tap del MUDD ai siti 24 e 47 uguali a x0, x12, x24 e x0, x23, x47 del decoder", cm["ok"], cm)
        ref = FA.RIFERIMENTO[x]
        if x != ref:
            conf = FA.confronta_tracce(tracce[ref], tracce[x])
            check(f"{x}: passo zero, logit, x0, blocchi e tap del MUDD uguali bit per bit a {ref} (valutazione)",
                  conf["logit"]["uguali"] and conf["x0"]["uguali"] and conf["prima_uscita_diversa"] is None
                  and all(d["uguali"] for s in conf["mudd"].values() for d in s.values()))
            check(f"{x}: passo zero, logit uguali bit per bit a {ref} in addestramento",
                  torch.equal(logit_train[ref], logit_train[x]))
        log = list(model.reinjection_log)
        n_img = int((batch["input_ids"] == IMAGE_PAD_ID).sum())
        attese = [[d, n_img] for _, d in FA.VARIANTI[x][1] if d != "ingresso"]
        check(f"{x}: una reiniezione per blocco assegnato in ogni forward (valutazione e addestramento)",
              [list(r) for r in log] == attese * 2, log)
        # perturbazioni, un ramo alla volta
        for b, dest in model.aux:
            with FA.perturbato(model, [b]):
                tp = FA.cattura(model, batch, "eval")
            conf = FA.confronta_tracce(tracce[x], tp)
            esito = FA.esito_perturbazione(model, b, dest, conf)
            check(f"{x}: perturbazione del ramo {b} ({'fusione' if dest == 'ingresso' else f'dopo il blocco {dest}'})",
                  esito["ok"], {k: v for k, v in esito.items() if v is False})
            if dest != "ingresso":
                s = FA.sintesi_traccia(conf)
                check(f"{x}: ramo {b}, prima uscita diversa = blocco {dest}, x0 uguale, MUDD con x0 uguale",
                      s["prima_uscita_diversa"] == dest and s["x0"]["uguali"]
                      and all(v["x0"]["uguali"] for v in s["mudd"].values()), s["prima_uscita_diversa"])
        check(f"{x}: adapter invariato dopo le perturbazioni",
              all(not model.aux_projectors[str(b)].fc2.weight.any() for b, _ in model.aux))
        model.remove_hooks()
    # i controlli devono accorgersi di un ramo nel posto sbagliato
    c = variante("C")
    with FA.perturbato(c, [8]):
        tp = FA.cattura(c, batch, "eval")
    conf = FA.confronta_tracce(tracce["C"], tp)
    check("perturbazione: il ramo 8 di C letto come fusione o dopo il blocco 1 non passa",
          not FA.esito_perturbazione(c, 8, "ingresso", conf)["ok"] and not FA.esito_perturbazione(c, 8, 1, conf)["ok"])
    c.remove_hooks()
    e = variante("E")
    with FA.perturbato(e, [24]):
        tp = FA.cattura(e, batch, "eval")
    conf = FA.confronta_tracce(tracce["E"], tp)
    check("perturbazione: il ramo 24 di E letto come reiniezione dopo il blocco 2 non passa",
          not FA.esito_perturbazione(e, 24, 2, conf)["ok"])
    e.remove_hooks()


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

def ricetta_finta(**over) -> dict:
    cfg = json.loads(RICETTA.read_text())
    cfg.update({"warmup_passi": 2, "valuta_ai_passi": [], "valutazioni_intermedie": ["pilota-sviluppo"],
                "valutazioni_finali": ["pilota-sviluppo", "mm-sviluppo", "mm-sviluppo-stile-nuovo", "supplemento-32090"],
                "max_nuovi_token": 4, "checkpoint_ogni_passi": 500})
    cfg.update(over)
    return cfg


def test_config_f1_4():
    ricetta = trainer.carica_config(RICETTA)
    cfgs = {x: FA.config_variante(ricetta, x, "a" * 64, "prova") for x in FA.VARIANTI}
    check("config F1/4 delle sei varianti valide", all(c["formato"] == trainer.FORMATO_F1_4 for c in cfgs.values()))
    check("config F1/4: NorMuon sulle due matrici del principale e di ogni ramo",
          cfgs["F"]["ottimizzatore"]["normuon"]["tensori"] == trainer.matrici_adapter(rami("F"))
          and len(cfgs["F"]["ottimizzatore"]["normuon"]["tensori"]) == 8
          and cfgs["A"]["ottimizzatore"]["normuon"]["tensori"] == ["projector.fc1.weight", "projector.fc2.weight"])
    diverse = FL.chiavi_diverse(cfgs)
    check("config F1/4: diverse solo per blocco, rami, NorMuon (tensori) e pesi iniziali",
          set(diverse) == {"vision_feature_block", "rami_ausiliari", "ottimizzatore"}, diverse)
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
    cfg = FA.config_variante(trainer.carica_config(RICETTA), "C", "a" * 64, "prova")
    opt, _, groups = trainer.costruisci_ottimizzatore(cfg, trainable, 10, "cpu")
    eff = trainer.gruppi_effettivi(opt, trainable, groups)
    check("gruppi effettivi: ogni tensore una volta, NorMuon sulle sei matrici, AdamW sul resto",
          eff["una_volta"] and eff["per_ottimizzatore"] == {"normuon": 6, "adamw": 7}
          and sorted(n for n, o in groups.items() if o == "normuon") == sorted(trainer.matrici_adapter(rami("C"))), eff)
    muon, adam = opt.ottimizzatori["normuon"], opt.ottimizzatori["adamw"]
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


def test_trainer_tre_passi(tmp: Path):
    scenes, pngs = scene_finte(48)
    ricetta = ricetta_finta()
    for x in ("C", "D"):
        cfg = FA.config_variante(trainer.valida_config(ricetta), x, "a" * 64, "prova")
        model = variante(x)
        run = tmp / x
        run.mkdir()
        out = trainer.addestra(model, ProcessoreFinto(), scenes, pngs, cfg, run, "cpu", max_passi=3, log=lambda s: None)
        passi = dati.leggi_jsonl(run / "passi.jsonl")
        an = FA.analisi_passi(passi, cfg, [b for b, _ in model.aux], totale=3)
        check(f"trainer {x}: tre passi conformi, backbone identici", out["ok"] and all(out["congelati_identici"].values()))
        check(f"trainer {x}: gradiente nullo sulla prima matrice al primo passo, poi non nullo; schedule su tutti i passi",
              an["ok"], {k: v for k, v in an["rami"].items() if not v["ok"]} or an["lr_dalla_schedule_su_tutti_i_passi"])
        if x == "C":
            check("trainer C: reiniezione una volta per passo e blocco", sorted(model.reinjection_log) ==
                  sorted([(0, r["token_immagine"]) for r in passi] + [(1, r["token_immagine"]) for r in passi]))
            g = an["tabella"]["aux_projectors.8.fc1.weight"]["gradiente"]
            check("trainer C: norma del gradiente della prima matrice 0 al passo 0 e > 0 dopo", g[0] == 0.0 and g[1] > 0, g)
        ck = trainer.ultimo_checkpoint(run)
        batch, _, _ = lotto_diagnostico()
        prima = FA.logit_su(model, batch, "eval")
        state = FL.adapter_cpu(model)
        model.remove_hooks()
        nuovo = variante(x)
        nuovo.load_adapter(str(ck))
        check(f"trainer {x}: checkpoint multilivello ricaricato con gli stessi logit e gli stessi tensori",
              torch.equal(prima, FA.logit_su(nuovo, batch, "eval")) and FL.adapter_uguali(FL.adapter_cpu(nuovo), state))
        nuovo.remove_hooks()
    rec = [{"passo": k, "lr_tensori": {"projector.fc1.weight": 0.012 * (k + 1) / 2}, "norme_gradiente_tensori": {},
            "norma_aggiornamento_tensori": {}} for k in range(2)]
    del rec


# ---------------------------------------------------------------- LayerNorm appresa (serie 2, scheda §19)

AFF = "layernorm-affine"


def test_norm_appresa(tmp: Path):
    from safetensors.torch import load_file

    batch, _, _ = lotto_diagnostico()
    for x in ("B", "C", "F"):
        old = variante(x)
        sd_old = FL.adapter_cpu(old)
        logit_old = {m: FA.logit_su(old, batch, m) for m in ("eval", "train")}
        old.remove_hooks()
        new = variante(x, projector_input_norm=AFF)
        sd_new = FL.adapter_cpu(new)
        nomi = FA.nomi_norm(x)
        check(f"norm appresa {x}: tensori della serie 1 uguali, più γ e β del principale e di ogni ramo",
              sorted(set(sd_new) - set(sd_old)) == sorted(nomi) and set(sd_old) <= set(sd_new)
              and all(FL.uguali(sd_new[k], sd_old[k]) for k in sd_old), sorted(set(sd_new) - set(sd_old)))
        check(f"norm appresa {x}: γ = 1 e β = 0 in float32, un elemento per canale dell'encoder (32)",
              all(sd_new[n].dtype == torch.float32 and tuple(sd_new[n].shape) == (32,)
                  and bool((sd_new[n] == (1.0 if n.endswith("weight") else 0.0)).all()) for n in nomi))
        check(f"norm appresa {x}: i rami usano la norm del principale",
              new.projector.input_norm == AFF and all(new.aux_projectors[str(b)].input_norm == AFF for b, _ in new.aux))
        check(f"norm appresa {x}: logit uguali bit per bit alla norm senza parametri, in valutazione e in addestramento",
              all(torch.equal(logit_old[m], FA.logit_su(new, batch, m)) for m in logit_old))
        new.remove_hooks()
    for x in ("B", "C"):  # residui non nulli: seconde matrici perturbate allo stesso modo nelle due norm
        out = {}
        for norm in ("layernorm", AFF):
            m = variante(x, projector_input_norm=norm)
            with FA.perturbato(m, [b for b, _ in m.aux], sigma=0.1):
                out[norm] = FA.logit_su(m, batch, "eval")
            m.remove_hooks()
        check(f"norm appresa {x}: con residui non nulli γ = 1 e β = 0 danno ancora gli stessi logit",
              torch.equal(out["layernorm"], out[AFF]))
    m = variante("C", projector_input_norm=AFF)
    base = FA.logit_su(m, batch, "eval")
    with torch.no_grad():
        m.projector.norm.weight.mul_(2.0)
    g_cambia = not torch.equal(base, FA.logit_su(m, batch, "eval"))
    with torch.no_grad():
        m.projector.norm.weight.fill_(1.0)
        m.projector.norm.bias.fill_(0.1)
    b_cambia = not torch.equal(base, FA.logit_su(m, batch, "eval"))
    with torch.no_grad():
        m.projector.norm.bias.zero_()
        m.aux_projectors["8"].norm.weight.mul_(3.0)
        m.aux_projectors["8"].norm.bias.fill_(0.5)
    ramo_zero = torch.equal(base, FA.logit_su(m, batch, "eval"))
    with FA.perturbato(m, [8], sigma=0.1):
        con = FA.logit_su(m, batch, "eval")
    with torch.no_grad():
        m.aux_projectors["8"].norm.weight.fill_(1.0)
        m.aux_projectors["8"].norm.bias.zero_()
    with FA.perturbato(m, [8], sigma=0.1):
        senza = FA.logit_su(m, batch, "eval")
    check("norm appresa: γ e β del principale entrano nel modello; quelli di un ramo contano solo con la seconda matrice "
          "non nulla", g_cambia and b_cambia and ramo_zero and not torch.equal(con, senza))
    m.set_trainable("f1")
    m.train()
    m(**batch).loss.backward()
    g = {n: p.grad for n, p in m.named_parameters() if p.requires_grad}
    zero_rami = all(g[f"aux_projectors.{b}.{t}"] is not None and not g[f"aux_projectors.{b}.{t}"].any()
                    for b in (8, 16) for t in ("norm.weight", "norm.bias", "fc1.weight", "fc1.bias"))
    check("norm appresa: al primo backward gradiente nullo su γ, β e prima matrice dei rami, non nullo su γ e β del "
          "principale e sulla seconda matrice dei rami", zero_rami and bool(g["projector.norm.weight"].any())
          and bool(g["projector.norm.bias"].any()) and bool(g["aux_projectors.8.fc2.weight"].any()))
    m.remove_hooks()
    # salvataggio, ricarica e compatibilità con gli adapter della serie 1
    n1 = variante("B", projector_input_norm=AFF)
    with torch.no_grad():
        n1.projector.norm.weight.uniform_(0.5, 1.5)
        n1.aux_projectors["16"].norm.bias.normal_()
    n1.save_adapter(str(tmp / "nuovo"))
    vl = json.loads((tmp / "nuovo" / modeling.ADAPTER_CONFIG).read_text())
    sd1 = FL.adapter_cpu(n1)
    n1.remove_hooks()
    r = variante("B", projector_input_norm=AFF)
    r.load_adapter(str(tmp / "nuovo"))
    check("norm appresa: vl_config con la norm, adapter con γ e β riletto uguale",
          vl["projector_input_norm"] == AFF and FL.adapter_uguali(FL.adapter_cpu(r), sd1))
    r.remove_hooks()
    o = variante("B")
    with torch.no_grad():
        o.aux_projectors["8"].fc2.weight.normal_(0, 0.1)
    o.save_adapter(str(tmp / "vecchio"))
    logit_o = FA.logit_su(o, batch, "eval")
    rif_o = raises(lambda: o.load_adapter(str(tmp / "nuovo")), ValueError)
    o.remove_hooks()
    n2 = variante("B", projector_input_norm=AFF)
    before = FL.adapter_cpu(n2)
    rif_n = raises(lambda: n2.load_adapter(str(tmp / "vecchio")), ValueError) and FL.adapter_uguali(before, FL.adapter_cpu(n2))
    check("norm appresa: le due serie rifiutano gli adapter dell'altra senza toccare i pesi", rif_o and rif_n)
    st = FA.estendi_stato(load_file(str(tmp / "vecchio" / modeling.ADAPTER_WEIGHTS)), FA.nomi_norm("B"), 32)
    n2.load_adapter_state(st, "vecchio esteso")
    check("norm appresa: adapter addestrato della serie 1 esteso con γ = 1 e β = 0, stessi logit nel modello nuovo",
          torch.equal(logit_o, FA.logit_su(n2, batch, "eval")))
    check("norm appresa: stato senza un tensore rifiutato",
          raises(lambda: n2.load_adapter_state({k: v for k, v in st.items() if k != "projector.norm.bias"}), ValueError))
    n2.remove_hooks()
    check("norm appresa: estendi_stato rifiuta nomi già presenti o che non sono γ e β",
          raises(lambda: FA.estendi_stato(st, ["projector.norm.weight"], 32), ValueError)
          and raises(lambda: FA.estendi_stato({}, ["projector.fc1.weight"], 32), ValueError))
    check("norm appresa: i rami non accettano la norm assente",
          raises(lambda: modeling.aux_projector(8, 8, 8, "rows", "none"), ValueError))
    try:
        FA.main(["collaudo", "--serie", FA.NOME_LN, "--configs", "c", "--iniziali", "i", "--dati", "d", "--insiemi", "s",
                 "--tempi-livello", "t", "--out", "o"])
        senza_prec = False
    except SystemExit as e:
        senza_prec = e.code == 2
    check("norm appresa: il collaudo della serie 2 richiede pesi iniziali e collaudo della serie 1", senza_prec)


def test_gruppi_norm():
    model = variante("C", projector_input_norm=AFF)
    model.set_trainable("f1")
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    norms = set(FA.nomi_norm("C"))
    for wd in (0.0, 0.1):
        ricetta = {**trainer.carica_config(RICETTA), "weight_decay": wd}
        cfg = FA.config_variante(ricetta, "C", "a" * 64, "prova", serie=FA.NOME_LN)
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
    vecchio = variante("C")
    vecchio.set_trainable("f1")
    tv = [(n, p) for n, p in vecchio.named_parameters() if p.requires_grad]
    cfg_v = FA.config_variante(trainer.carica_config(RICETTA), "C", "a" * 64, "prova")
    opt_v, _, groups_v = trainer.costruisci_ottimizzatore(cfg_v, tv, 10, "cpu")
    eff_v = trainer.gruppi_effettivi(opt_v, tv, groups_v)
    check("gruppi della serie 1: AdamW con un solo gruppo come nei run precedenti, nessuna norm appresa",
          len(opt_v.ottimizzatori["adamw"].param_groups) == 1 and eff_v["norm_apprese"] == {} and eff_v["una_volta"])
    vecchio.remove_hooks()


def test_trainer_norm(tmp: Path):
    from safetensors.torch import load_file

    scenes, pngs = scene_finte(48)
    ricetta = ricetta_finta()
    batch, _, _ = lotto_diagnostico()
    for x in ("C", "E"):
        cfg = FA.config_variante(trainer.valida_config(ricetta), x, "a" * 64, "prova", serie=FA.NOME_LN)
        model = variante(x, projector_input_norm=AFF)
        run = tmp / x
        run.mkdir()
        out = trainer.addestra(model, ProcessoreFinto(), scenes, pngs, cfg, run, "cpu", max_passi=3, log=lambda s: None)
        passi = dati.leggi_jsonl(run / "passi.jsonl")
        an = FA.analisi_passi(passi, cfg, [b for b, _ in model.aux], totale=3)
        rami_gb = {b: v for b, v in an["rami"].items() if "gamma_e_beta_aggiornati_entro_i_passi" in v}
        check(f"trainer {x} con γ e β: tre passi conformi; nei rami γ e β fermi al primo passo, gradiente al secondo, "
              "aggiornati; nel principale gradiente e aggiornamento a ogni passo",
              out["ok"] and an["ok"] and an["principale_gamma_e_beta_a_ogni_passo"] is True and len(rami_gb) == len(model.aux),
              {b: v for b, v in an["rami"].items() if not v["ok"]} or an["primi_passi_gamma_e_beta"])
        primi = an["primi_passi_gamma_e_beta"]
        check(f"trainer {x} con γ e β: primi passi registrati (principale 0; rami: gradiente 1, aggiornamento da 1)",
              all(v["gradiente"] == 0 and v["aggiornamento"] == 0 for v in primi["principale"].values())
              and all(v["gradiente"] == 1 and v["aggiornamento"] is not None and v["aggiornamento"] >= 1
                      for b in rami_gb for v in primi[b].values()), primi)
        check(f"trainer {x} con γ e β: γ e β nei gruppi effettivi registrati dal trainer, AdamW senza weight decay",
              out["gruppi_effettivi"]["norm_apprese_in_adamw_senza_weight_decay"]
              and sorted(out["gruppi_effettivi"]["norm_apprese"]) == sorted(FA.nomi_norm(x)))
        ck = trainer.ultimo_checkpoint(run)
        stato_ck = load_file(str(ck / modeling.ADAPTER_WEIGHTS))
        prima = FA.logit_su(model, batch, "eval")
        state = FL.adapter_cpu(model)
        model.remove_hooks()
        nuovo = variante(x, projector_input_norm=AFF)
        nuovo.load_adapter(str(ck))
        check(f"trainer {x} con γ e β: γ e β addestrati nel checkpoint, ricaricato con gli stessi logit",
              all(n in stato_ck for n in FA.nomi_norm(x)) and not bool((stato_ck["projector.norm.weight"] == 1.0).all())
              and torch.equal(prima, FA.logit_su(nuovo, batch, "eval")) and FL.adapter_uguali(FL.adapter_cpu(nuovo), state))
        nuovo.remove_hooks()


# ---------------------------------------------------------------- funzioni del collaudo

def test_pesi_ausiliari():
    w = FA.pesi_ausiliario(16, 4608, 1280, 1280)
    b = 1 / math.sqrt(4608)
    b32 = float(torch.tensor(b, dtype=torch.float32))
    m = float(w["fc1.weight"].abs().max())
    check("rami: prima matrice entro il limite float32 (il ramo 16 lo tocca: oltre il limite in doppia precisione)",
          m <= b32 and m > b, (m, b, b32))
    again = FA.pesi_ausiliario(16, 4608, 1280, 1280)
    check("rami: stessi tensori dal seme, seconda matrice e bias a zero", all(torch.equal(w[k], again[k]) for k in w)
          and not w["fc2.weight"].any() and not w["fc2.bias"].any() and w["fc1.weight"].dtype == torch.float32)


def test_funzioni_collaudo(tmp: Path):
    passi = [{"secondi": s, "secondi_dati": 0.1, "memoria_picco_byte": 2 ** 30 * m, "token_totali": 100, "token_immagine": 40}
             for s, m in ((5.0, 3), (1.2, 2), (1.0, 2), (1.1, 2), (0.9, 2))]
    t = FA.tempi_passi(passi, scartati=1)
    check("tempi: primi passi esclusi, mediana, estremi e memoria di picco", t["passi_misurati"] == 4
          and math.isclose(t["mediana_s"], 1.05) and t["min_s"] == 0.9 and t["max_s"] == 1.2
          and t["memoria_picco_gib"] == 3.0, t)
    liv = tmp / "terzultimo"
    liv.mkdir()
    (liv / "valutazioni.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (
        {"passo": 500, "pacchetto": "pilota-sviluppo", "righe": 900, "secondi": 150.0},
        {"passo": 2000, "pacchetto": "pilota-sviluppo", "righe": 900, "secondi": 160.0},
        {"passo": 3605, "pacchetto": "f1-sviluppo", "righe": 2608, "secondi": 400.0})))
    (liv / "passi.jsonl").write_text("".join(json.dumps({"passo": k, "secondi": 1.0}) + "\n" for k in range(10)))
    (liv / "esito-1.json").write_text(json.dumps({"durata_s": 1000.0}))
    lv = FA.tempi_livello(liv)
    check("tempi del confronto fra livelli: secondi per riga medi per pacchetto, tempo fuori da passi e valutazioni",
          math.isclose(lv["secondi_per_riga"]["pilota-sviluppo"], 310 / 1800) and lv["altro_s"] == 1000 - 710 - 10, lv)
    cfg = {"valuta_ai_passi": [500], "valutazioni_intermedie": ["pilota-sviluppo"],
           "valutazioni_finali": ["pilota-sviluppo", "f1-sviluppo", "mm-sviluppo"]}
    camp = {"pilota-sviluppo": {"secondi_per_riga": 0.1}, "mm-sviluppo": {"secondi_per_riga": 0.2}}
    st = FA.stima_ore(cfg, {"pilota-sviluppo": 900, "f1-sviluppo": 2608, "mm-sviluppo": 756},
                      {"mediana_s": 1.0, "min_s": 0.9, "max_s": 1.2}, lv, camp, None)
    rapporto = (310 / 1800) / 0.1
    val_c = 900 * 310 / 1800 * 2 + 400 / 2608 * 2608 + 756 * 0.2 * rapporto
    check("stima: passi × mediana, pacchetti noti dal confronto fra livelli, nuovi dal campione corretto",
          math.isclose(st["ore"]["centrale"], (FA.PASSI * 1.0 + val_c + lv["altro_s"]) / 3600)
          and st["ore"]["basso"] < st["ore"]["centrale"] < st["ore"]["alto"] and not st["pacchetti_senza_stima"],
          st["ore"])
    righe = {"aux_projectors.8.fc1.weight": [0.0, 0.5, 0.4], "aux_projectors.8.fc1.bias": [0.0, 0.1, 0.1],
             "aux_projectors.8.fc2.weight": [0.3, 0.2, 0.2], "aux_projectors.8.fc2.bias": [0.1, 0.1, 0.1],
             "projector.fc1.weight": [1.0, 1.0, 1.0], "projector.fc2.weight": [1.0, 1.0, 1.0]}
    upd = {**{k: [0.01, 0.01, 0.01] for k in righe}, "aux_projectors.8.fc1.weight": [0.0, 0.01, 0.01],
           "aux_projectors.8.fc1.bias": [0.0, 0.01, 0.01]}
    cfgn = {"lr": 1e-3, "warmup_passi": 1, "schedule": "coseno",  # il passo 2 è già nel coseno: il totale conta
            "ottimizzatore": {"normuon": {"lr": 0.012, "tensori": ["projector.fc1.weight", "projector.fc2.weight",
                                                                   "aux_projectors.8.fc1.weight",
                                                                   "aux_projectors.8.fc2.weight"]}}}
    lam = trainer.lr_lambda(cfgn, 10)
    rec = [{"passo": k, "loss": 1.0, "norma_gradiente": 1.0,
            "lr_tensori": {n: (0.012 if n in cfgn["ottimizzatore"]["normuon"]["tensori"] else 1e-3) * lam(k) for n in righe},
            "norme_gradiente_tensori": {n: v[k] for n, v in righe.items()},
            "norma_aggiornamento_tensori": {n: v[k] for n, v in upd.items()}} for k in range(3)]
    an = FA.analisi_passi(rec, cfgn, [8], totale=10)
    check("analisi dei passi: attese del ramo e schedule", an["ok"], an["rami"])
    rec[0]["norme_gradiente_tensori"]["aux_projectors.8.fc1.weight"] = 1e-9
    check("analisi dei passi: gradiente non nullo sulla prima matrice al primo passo segnalato",
          not FA.analisi_passi(rec, cfgn, [8], totale=10)["ok"])
    rec[0]["norme_gradiente_tensori"]["aux_projectors.8.fc1.weight"] = 0.0
    check("analisi dei passi: schedule su un altro totale segnalata", not FA.analisi_passi(rec, cfgn, [8], totale=20)["ok"])
    model = variante("F")
    proc = ProcessoreFinto()
    ins = {"uno": dati.esempio(proc, png(64, 96, 1), "Where?", None, "f1-prefill-vuoto")}
    lat = FA.latenze(model, ins, "cpu", ripetizioni=2, riscaldamento=1, decodifica="uno", nuovi=3)
    check("latenze: prefill con patch e griglie, decodifica per token", lat["uno"]["patch"] == 24
          and lat["uno"]["min_s"] <= lat["uno"]["mediana_s"] <= lat["uno"]["max_s"] and lat["decodifica"]["s_per_token"] >= 0,
          lat)
    model.remove_hooks()


# ---------------------------------------------------------------- collaudo finto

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


def livello_finto(root: Path) -> Path:
    out = root / "f1-livello-1"
    for r in ("terzultimo", "ultimo"):
        d = out / r
        d.mkdir(parents=True)
        (d / "valutazioni.jsonl").write_text(json.dumps({"passo": 10, "pacchetto": "pilota-sviluppo", "righe": 10,
                                                         "secondi": 2.0}) + "\n")
        (d / "passi.jsonl").write_text("".join(json.dumps({"passo": k, "secondi": 0.5}) + "\n" for k in range(10)))
        (d / "esito-1.json").write_text(json.dumps({"durata_s": 20.0}))
    return out


def test_collaudo_finto(tmp: Path):
    """inizializza, configura e collaudo da capo a fondo su CPU, con i modelli piccoli veri e i dati finti."""
    import pilota1_minibatch as mb

    lm0, vision0 = componenti()

    def modello_finto(cfg, device, adapter=None, controlla_blocco=True):
        lm, vision = copy.deepcopy(lm0), copy.deepcopy(vision0)
        torch.manual_seed(cfg["seme"])
        model = modeling.LimiteVLForConditionalGeneration(trainer.vl_config(cfg, "-", "-"), lm, vision).to(device)
        trainer.controlla_modello(cfg, model)
        if adapter is not None:
            model.load_adapter(str(adapter), check_block=controlla_blocco)
        return model, ProcessoreFinto(model.patch_order), {"finto": True, "violetto": "-", "snapshot_encoder": "-"}

    # pesi «del 32045»: principale con la larghezza di VLConfig e delimitatori, blocco nullo
    torch.manual_seed(5)
    base_model = modeling.LimiteVLForConditionalGeneration(
        modeling.VLConfig(decoder_path="-", vision_path="-", projector_input_norm="layernorm", vision_precision="fp32"),
        copy.deepcopy(lm0), copy.deepcopy(vision0))
    with torch.no_grad():
        base_model.vision_token_embeds.normal_()
    base = tmp / "f1-livello-1-iniziale"
    base_model.save_adapter(str(base))
    base_model.remove_hooks()
    scenes, pngs = scene_finte(160)
    data, sets = mm_finto(tmp, scenes, pngs)
    livello = livello_finto(tmp)
    ricetta = tmp / "ricetta.json"
    ricetta.write_text(json.dumps(ricetta_finta()))
    salvati = {"modello_reale": trainer.modello_reale, "snapshots": mb.snapshots,
               "FA": {k: getattr(FA, k) for k in ("BASE_SHA256", "ELEMENTI_NORM", "ESPOSIZIONI", "PASSI", "PASSI_COLLAUDO",
                                                  "SCARTATI_TEMPO", "RIGHE_TEMPO", "NUOVI_TOKEN_CACHE",
                                                  "RIPETIZIONI_LATENZA", "RISCALDAMENTO_LATENZA",
                                                  "NUOVI_TOKEN_DECODIFICA")}}
    try:
        trainer.modello_reale = modello_finto
        mb.snapshots = lambda: {"siglip2": Path("-")}
        FA.BASE_SHA256 = provenance.sha256_file(base / modeling.ADAPTER_WEIGHTS)
        FA.ELEMENTI_NORM = 32  # canali del SigLIP2 piccolo
        FA.ESPOSIZIONI, FA.PASSI, FA.PASSI_COLLAUDO, FA.SCARTATI_TEMPO = 160, 10, 3, 1
        FA.RIGHE_TEMPO, FA.NUOVI_TOKEN_CACHE, FA.RIPETIZIONI_LATENZA, FA.RISCALDAMENTO_LATENZA = 3, 4, 2, 1
        FA.NUOVI_TOKEN_DECODIFICA = 3
        ini = tmp / "f1-architetture-1" / "iniziale"
        code_i = FA.cmd_inizializza(Namespace(ricetta=ricetta, base=base, out=ini))
        rec = json.loads((ini.parent / "iniziale.json").read_text())
        check("collaudo finto: pesi iniziali conformi (A e D = 32045, B = C, E = F), file in sola lettura",
              code_i == 0 and rec["esito"] == "conforme"
              and not (ini / "B" / modeling.ADAPTER_WEIGHTS).stat().st_mode & 0o222, rec["controlli"])
        cfgdir = tmp / "configs"
        cfgdir.mkdir()
        FA.cmd_configura(Namespace(ricetta=ricetta, record=ini.parent / "iniziale.json", out=cfgdir))
        cfgs = {x: trainer.carica_config(cfgdir / FA.nome_config(x)) for x in FA.VARIANTI}
        check("collaudo finto: sei config F1/4 coi pesi iniziali del record",
              all(cfgs[x]["inizializzazione"]["adapter_sha256"] == rec["varianti"][x]["adapter_sha256"] for x in cfgs))
        out = tmp / "collaudo"
        code = FA.cmd_collaudo(Namespace(configs=cfgdir, iniziali=ini, dati=data, insiemi=sets, tempi_livello=livello,
                                         out=out), device="cpu")
        rep = json.loads((out / "collaudo.json").read_text())
        check("collaudo finto: conforme, codice d'uscita 0, nessun errore", code == 0 and rep["esito"] == "conforme",
              {"errore": rep.get("errore"), "falliti": [k for k, v in rep["controlli"].items() if not v]})
        attesi = {"B_passo_zero_logit_uguali_a_A", "F_perturbazione_ramo_24_dopo_blocco_2",
                  "E_perturbazione_ramo_24_fusione", "C_pesi_iniziali_identici_alla_gemella",
                  "F_cache_contro_forward_plotqa_lungo", "C_una_reiniezione_per_passo_e_blocco",
                  "A_checkpoint_multilivello_ricaricato_con_gli_stessi_logit", "ogni_variante_rifiuta_i_checkpoint_delle_altre",
                  "encoder_e_decoder_identici_a_fine_collaudo", "D_gradienti_e_aggiornamenti_attesi"}
        check("collaudo finto: controlli attesi presenti", attesi <= set(rep["controlli"]), sorted(attesi - set(rep["controlli"])))
        tab = rep.get("tabella", {})
        check("collaudo finto: tabella delle sei varianti con parametri, memoria, tempi, prefill e ore, tutte pronte",
              set(tab) == set(FA.VARIANTI) and all(v["pronta"] and v["ore_stimate"]["centrale"] > 0
                                                   and "plotqa_lungo" in v["prefill_s"] for v in tab.values())
              and tab["F"]["parametri_addestrabili"] > tab["E"]["parametri_addestrabili"] - 1 > tab["D"]["parametri_addestrabili"])
        pz = rep["per_variante"]["C"]["passo_zero"]["eval"]
        check("collaudo finto: differenze del passo zero registrate (nulle) per C", pz["logit"]["uguali"] and pz["x0"]["uguali"])
        pert = rep["per_variante"]["C"]["perturbazioni"]["16"]["differenze"]
        check("collaudo finto: perturbazione del ramo 16 di C, prima uscita diversa al blocco 1 e tap del MUDD registrati",
              pert["prima_uscita_diversa"] == 1 and set(pert["mudd"]) == {"24", "47"}
              and set(pert["mudd"]["24"]) == {"x0", "x12", "x24"} and set(pert["mudd"]["47"]) == {"x0", "x23", "x47"})
        check("collaudo finto: checkpoint dei trainer nelle cartelle dedicate", all(
            (out / "trainer" / x / "checkpoint").is_dir() for x in FA.VARIANTI))
        code_s = FA.cmd_scala(Namespace(configs=cfgdir, iniziali=ini, dati=data, out=tmp / "scala"), device="cpu")
        sc = json.loads((tmp / "scala" / "scala.json").read_text())
        va = sc["varianti"]["A"]
        check("scala finta: conforme, stati dell'embedding, di x0 e delle uscite 0-3 misurati sulle posizioni immagine",
              code_s == 0 and sc["esito"] == "conforme" and set(sc["varianti"]) == {"A", "D"}
              and all(va[k]["immagine"]["posizioni"] == sum(sc["token_immagine_per_riga"])
                      for k in ("embedding", "x0", "uscita_0", "uscita_1", "uscita_2", "uscita_3"))
              and va["rapporto_mediane_immagine_su_embedding"]["embedding"] == 1.0,
              {k: va.get(k) for k in ("embedding", "uscita_0")})
        rms0 = va["uscita_0"]["immagine"]["mediana"]
        check("scala finta: RMS positivi e testo senza il padding", rms0 > 0 and va["x0"]["testo"]["posizioni"]
              == sum(sc["token_per_riga"]) - sum(sc["token_immagine_per_riga"]), va["x0"]["testo"])
        # serie 2: pesi estesi con γ e β, config, collaudo coi confronti verso la serie 1 e il suo collaudo
        ini2 = tmp / "f1-architetture-2" / "iniziale"
        code_e = FA.cmd_estendi(Namespace(configs=cfgdir, precedenti=ini, out=ini2))
        rec2 = json.loads((ini2.parent / "iniziale.json").read_text())
        check("collaudo finto, serie 2: pesi iniziali estesi conformi (A = D, B = C, E = F), sola lettura",
              code_e == 0 and rec2["esito"] == "conforme" and rec2["serie"] == FA.NOME_LN
              and not (ini2 / "F" / modeling.ADAPTER_WEIGHTS).stat().st_mode & 0o222
              and rec2["varianti"]["F"]["parametri_norm"] == 8 * 32, rec2["controlli"])
        check("collaudo finto, serie 2: estendi non riscrive una cartella esistente",
              raises(lambda: FA.cmd_estendi(Namespace(configs=cfgdir, precedenti=ini, out=ini2)), Exception))
        FA.cmd_configura(Namespace(serie=FA.NOME_LN, ricetta=ricetta, record=ini2.parent / "iniziale.json", out=cfgdir))
        cfgs2 = {x: trainer.carica_config(cfgdir / FA.nome_config(x, FA.NOME_LN)) for x in FA.VARIANTI}
        check("collaudo finto, serie 2: config diverse dalla serie 1 solo per la norm e i pesi iniziali",
              all(FL.chiavi_diverse({"a": cfgs[x], "b": cfgs2[x]}) == ["inizializzazione", "projector_input_norm"]
                  and cfgs2[x]["inizializzazione"]["adapter_sha256"] == rec2["varianti"][x]["adapter_sha256"]
                  for x in FA.VARIANTI))
        check("collaudo finto, serie 2: configura rifiuta il record della serie 1",
              raises(lambda: FA.cmd_configura(Namespace(serie=FA.NOME_LN, ricetta=ricetta,
                                                        record=ini.parent / "iniziale.json", out=tmp)), ValueError))
        out2 = tmp / "collaudo-2"
        code2 = FA.cmd_collaudo(Namespace(serie=FA.NOME_LN, precedente_iniziali=ini, precedente_collaudo=out,
                                          configs=cfgdir, iniziali=ini2, dati=data, insiemi=sets, tempi_livello=livello,
                                          out=out2), device="cpu")
        rep2 = json.loads((out2 / "collaudo.json").read_text())
        check("collaudo finto, serie 2: conforme, codice d'uscita 0, nessun errore", code2 == 0 and rep2["esito"] == "conforme",
              {"errore": rep2.get("errore"), "falliti": [k for k, v in rep2["controlli"].items() if not v]})
        attesi2 = ({f"{x}_passo_zero_logit_uguali_alla_versione_precedente" for x in FA.VARIANTI}
                   | {f"{x}_checkpoint_precedente_esteso_con_gli_stessi_logit" for x in FA.VARIANTI}
                   | {f"{x}_gamma_e_beta_cambiati_e_nel_checkpoint" for x in FA.VARIANTI}
                   | {"F_gamma_e_beta_in_adamw_senza_weight_decay", "B_passo_zero_logit_uguali_a_A", "gamma_e_beta_da_1152_elementi",
                      "pesi_iniziali_estesi_da_quelli_della_serie_1", "config_uguali_alla_serie_1_salvo_norm_e_pesi_iniziali"})
        check("collaudo finto, serie 2: controlli attesi presenti", attesi2 <= set(rep2["controlli"]),
              sorted(attesi2 - set(rep2["controlli"])))
        check("collaudo finto, serie 2: rifiuto incrociato dei checkpoint fra le due serie", all(
            rep2["rifiuti"][f"{x}_rifiuta_il_checkpoint_della_serie_1"] and rep2["rifiuti"][f"{x}_serie_1_rifiuta_il_checkpoint_nuovo"]
            for x in FA.VARIANTI))
        gr = rep2["per_variante"]["F"]["gradienti"]
        check("collaudo finto, serie 2: γ e β dei rami di F fermi al primo passo, raggiunti dal gradiente al secondo",
              all(gr["rami"][b]["passo_0_gradiente_nullo_su_gamma_e_beta"] and gr["rami"][b]["passo_1_gradiente_arriva_a_gamma_e_beta"]
                  for b in ("8", "16", "24")), gr["primi_passi_gamma_e_beta"])
        vp = rep2["per_variante"]["C"]["versione_precedente"]
        check("collaudo finto, serie 2: differenze verso la versione precedente registrate (nulle) per C",
              vp["passo_zero"]["eval"]["logit"]["uguali"] and vp["checkpoint_precedente"]["eval"]["uguali"])
        check("collaudo finto, serie 2: tabella con le sei varianti pronte e i parametri di γ e β",
              all(rep2["tabella"][x]["pronta"] for x in FA.VARIANTI) and all(
                  rep2["tabella"][x]["parametri_addestrabili"] - rep["tabella"][x]["parametri_addestrabili"]
                  == 64 * (1 + len(FA.VARIANTI[x][1])) for x in FA.VARIANTI))
    finally:
        trainer.modello_reale = salvati["modello_reale"]
        mb.snapshots = salvati["snapshots"]
        for k, v in salvati["FA"].items():
            setattr(FA, k, v)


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
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for name, fn in (("ricarica", test_ricarica), ("trainer", test_trainer_tre_passi),
                         ("norm", test_norm_appresa), ("trainer-norm", test_trainer_norm),
                         ("funzioni", test_funzioni_collaudo), ("verifiche", test_verifiche_job),
                         ("collaudo", test_collaudo_finto)):
            if name == "collaudo" and os.environ.get("LIMITE_SALTA_COLLAUDI_SIMULATI") == "1":  # verifiche mirate (scheda §26)
                print("collaudo finto saltato (LIMITE_SALTA_COLLAUDI_SIMULATI=1)")
                continue
            (tmp / name).mkdir()
            fn(tmp / name)
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
