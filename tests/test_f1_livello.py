#!/usr/bin/env python3
"""Test CPU del confronto F1 fra livelli di SigLIP2 (docs/SCHEDA_PILOTA_1.md §15), con un Siglip2VisionModel piccolo
vero (4 blocchi, pesi casuali) e il decoder finto di tests/test_pilota1_minibatch.py. Controlla:
- VLConfig.vision_feature_block: None di default; interi fuori dall'encoder, booleani, testo, Kanana-2 ed encoder senza
  encoder.layers rifiutati; l'ultimo indice equivale a None;
- percorso: con None o con l'ultimo indice le catture coincidono bit per bit con modeling.py del commit di riferimento
  (git show), in training e in valutazione; con k < ultimo il proiettore riceve post_layernorm(hidden_states[k + 1])
  e i blocchi successivi non si eseguono; l'encoder torna intero, anche se il forward si interrompe; controllo_blocco
  e confronto_percorso rifiutano un livello sbagliato e due rami diversi;
- token immagine: stessi gruppi e ingressi dell'encoder, feature pari ai token <|image_pad|>, embedding diversi solo
  nelle posizioni immagine, delimitatori dei pesi iniziali; un delimitatore sbagliato si vede;
- ricarica: vl_config.json registra il blocco; load_adapter rifiuta un blocco diverso (anche un adapter storico senza
  campo o senza vl_config.json in un ramo non ultimo) prima di toccare i pesi, accetta l'esenzione dei pesi iniziali;
  senza vl_config.json la norm d'ingresso vale "none" e i modelli "layernorm" rifiutano l'adapter;
- trainer: formato limite-vl-f1/3 con vision_feature_block solo per SigLIP2 e dentro i 27 blocchi; pesi iniziali col
  blocco nullo accettati da entrambi i rami, con un altro blocco rifiutati;
- delimitatori casuali: forma, float32, seme e scala riproducibili, scala dalle righe, diversi dalle righe; ordine dei
  tre run;
- punteggio: regola registrata coi tre rami (A riferimento, B e C candidati, un candidato, due candidati con la
  differenza esatta e i pareggi, nessun candidato con l'esito di ogni ramo), test esatto stratificato uguale a McNemar su
  un compito e all'enumerazione completa su due, intervallo simultaneo più largo dell'IC95; punteggio di punta a punta
  valido con B − A, C − A, C − B per compito e costo, e non valido con config diverse oltre il blocco, blocco sbagliato
  nel checkpoint, collaudo non conforme o commit diversi;
- collaudo finto: cmd_inizializza e cmd_collaudo da capo a fondo su CPU con un SigLIP2 piccolo vero di 27 blocchi (26,
  25 e 24 come nei run), il decoder finto con generate(), il processore finto, i dati finti della continuazione e
  modeling.py del commit di riferimento: conformi.
Importa torch e transformers: in un job CPU o sul portatile."""
from __future__ import annotations

import copy
import itertools
import json
import math
import shutil
import struct
import sys
import tempfile
from argparse import Namespace
from fractions import Fraction
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import f1_livello as L  # noqa: E402
import f1_livello_punteggio as LP  # noqa: E402
import f1_zero_punteggio as fz  # noqa: E402
import pilota1_addestramento as trainer  # noqa: E402
import pilota1_encoder_cpu as cpu_job  # noqa: E402
import test_f1_continuazione_punteggio as tcp  # noqa: E402
import test_f1_ottimizzatore as tfo  # noqa: E402
import test_pilota1_minibatch as tmb  # noqa: E402
from limite_vl import modeling, provenance  # noqa: E402
from limite_vl import f1_valutazione as V  # noqa: E402
from limite_vl import pilota1_confronto as cf  # noqa: E402

FAILS: list[str] = []
BLOCCHI_FINTI = 4
RIFERIMENTO = "dbd1571d674e1a2d160995871f839a94687980b4"


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


raises = L.raises


def encoder_piccolo():
    from transformers import Siglip2VisionConfig, Siglip2VisionModel

    torch.manual_seed(0)
    cfg = Siglip2VisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=BLOCCHI_FINTI, num_attention_heads=4,
                              num_patches=256, patch_size=16, vision_use_head=False)
    cfg._attn_implementation = "sdpa"
    return Siglip2VisionModel(cfg).eval()


BASE = {}


def componenti():
    if not BASE:
        BASE["vision"] = encoder_piccolo()
        torch.manual_seed(1)
        BASE["lm"] = tmb.StubLM()
    return copy.deepcopy(BASE["vision"]), copy.deepcopy(BASE["lm"])


def vl(block="assente", mod=modeling, vision=None, lm=None):
    v, m = componenti()
    kw = dict(decoder_path="-", vision_path="-", projector_hidden=32, projector_input_norm="layernorm",
              vision_precision="fp32")
    if block != "assente":
        kw["vision_feature_block"] = block
    torch.manual_seed(2)
    return mod.LimiteVLForConditionalGeneration(mod.VLConfig(**kw), lm or m, vision or v)


def lotto():
    imgs = tmb.images()
    batch = trainer.collate([tmb.example(imgs[0], "rows", [7, 8, 9]), tmb.example(imgs[1], "rows", [10, 11])])
    return {k: v for k, v in batch.items() if torch.is_tensor(v)}


def pesi_iniziali(tmp: Path) -> tuple[Path, torch.Tensor]:
    """Adapter comune coi delimitatori estratti a caso, salvato da un modello col blocco nullo."""
    m = vl(None)
    rows = m.language_model.get_input_embeddings().weight.detach()[[modeling.VISION_START_ID, modeling.VISION_END_ID]].float()
    d, _ = L.delimitatori_casuali(rows, L.SEME_DELIMITATORI)
    with torch.no_grad():
        m.vision_token_embeds.copy_(d)
        m.projector.fc1.weight.mul_(3.0)  # pesi diversi da quelli di costruzione, per vedere che si caricano
    out = tmp / "iniziale"
    m.save_adapter(str(out))
    return out, d


# ---------------------------------------------------------------- modello

def test_config_modello():
    check("VLConfig: vision_feature_block None di default", modeling.VLConfig("-", "-").vision_feature_block is None)
    bad = [BLOCCHI_FINTI, -1, True, "2", 2.0]
    check("modello: blocco fuori dall'encoder, booleano, testo o reale rifiutato",
          all(raises(lambda b=b: vl(b), ValueError) for b in bad))
    for model_type in ("kanana2_vision_encoder", "siglip2_vision_model"):
        cfg = modeling.VLConfig("-", "-", projector_hidden=32, vision_feature_block=0)
        check(f"modello: vision_feature_block rifiutato con un encoder senza encoder.layers ({model_type})",
              raises(lambda c=cfg, t=model_type: modeling.LimiteVLForConditionalGeneration(
                  c, tmb.StubLM(), cpu_job.IdVision(t, "pixel")), ValueError))
    ok = modeling.LimiteVLForConditionalGeneration(modeling.VLConfig("-", "-", projector_hidden=32), tmb.StubLM(),
                                                   cpu_job.IdVision("kanana2_vision_encoder", "pixel"))
    check("modello: encoder finti senza blocco invariati", ok.vision_blocks is None and ok.feature_block() is None)
    m_none, m_last, m_k = vl(None), vl(BLOCCHI_FINTI - 1), vl(1)
    check("modello: blocchi contati e ultimo indice equivalente a None",
          (m_none.vision_blocks, m_none.feature_block(), m_last.feature_block(), m_k.feature_block()) == (BLOCCHI_FINTI, None, None, 1))


def test_percorso_e_blocco(tmp: Path):
    ini, delim = pesi_iniziali(tmp)
    ref_mod, info = L.carica_riferimento(RIFERIMENTO, tmp)
    check("riferimento: modeling.py del commit letto, senza vision_feature_block", info["senza_vision_feature_block"]
          and info["commit"] == RIFERIMENTO and len(info["sha256"]) == 64, info)
    ref = vl("assente", ref_mod)
    ref.load_adapter(str(ini))
    a, a_last, k = vl(None), vl(BLOCCHI_FINTI - 1), 1
    b = vl(k)
    for m in (a, a_last, b):
        m.load_adapter(str(ini), check_block=False)
    check("pesi iniziali: stessi tensori in riferimento, A, A con l'ultimo indice e B",
          all(L.adapter_uguali(L.adapter_cpu(ref), L.adapter_cpu(m)) for m in (a, a_last, b))
          and torch.equal(a.vision_token_embeds.detach(), delim))
    batch = lotto()
    layers_before = list(b.vision.encoder.layers)
    imp_before = trainer.impronta(b.vision)
    for modo in ("train", "eval"):
        rr, ra, rl, rb = (L.passa(ref, batch, modo), L.passa(a, batch, modo), L.passa(a_last, batch, modo),
                          L.passa(b, batch, modo, blocco_cattura=k))
        c1, c2, c3 = L.confronto_percorso(rr, ra), L.confronto_percorso(ra, rl), L.confronto_percorso(ra, rb)
        check(f"percorso {modo}: A uguale bit per bit al riferimento", c1["ok"], {x: y for x, y in c1.items() if y is False})
        check(f"percorso {modo}: ultimo indice uguale a None", c2["ok"])
        check(f"percorso {modo}: B diverso da A (feature, embedding e stati)", not c3["ok"] and not c3["feature"]
              and c3["stessi_gruppi"] and c3["ingressi_encoder"])
        ka, kb = L.controllo_blocco(a, ra, BLOCCHI_FINTI - 1), L.controllo_blocco(b, rb, k)
        check(f"blocco {modo}: A esegue tutti i blocchi e legge post_layernorm(hidden_states[ultimo + 1])", ka["ok"], ka)
        check(f"blocco {modo}: B esegue 0..{k}, legge post_layernorm(hidden_states[{k + 1}]) e l'uscita del blocco {k}",
              kb["ok"] and kb["ingresso_proiettore_uguale_post_layernorm_uscita_del_blocco"]
              and rb["blocchi"] == list(range(k + 1)) * kb["gruppi"] and min(kb["differenza_relativa_dall_ultimo"]) > 0, kb)
        check(f"blocco {modo}: livello sbagliato rifiutato", not L.controllo_blocco(b, rb, k - 1)["ok"]
              and not L.controllo_blocco(a, ra, k)["ok"] and not L.controllo_blocco(b, rb, BLOCCHI_FINTI - 1)["ok"])
        t = L.controllo_token(batch, ra, rb, delim)
        check(f"token {modo}: stessi gruppi e ingressi, feature pari ai token, embedding diversi solo nelle immagini",
              t["ok"] and t["quota_posizioni_immagine_diverse"] > 0.9, t)
        check(f"token {modo}: delimitatore sbagliato visto", not L.controllo_token(batch, ra, rb, delim + 1)[
            "delimitatori_uguali_ai_pesi_iniziali"])
    check("encoder di B intero e invariato dopo i forward", list(b.vision.encoder.layers) == layers_before
          and len(b.vision.encoder.layers) == BLOCCHI_FINTI and trainer.impronta(b.vision) == imp_before)
    check("encoder congelato uguale in A e B", trainer.impronta(a.vision) == trainer.impronta(b.vision))

    def boom(module, args):
        raise RuntimeError("interruzione")

    h = b.vision.encoder.layers[0].register_forward_pre_hook(boom)
    stopped = raises(lambda: b.encode_images(batch["pixel_values"], batch["pixel_attention_mask"], batch["spatial_shapes"]),
                     RuntimeError)
    h.remove()
    check("encoder di B intero anche dopo un forward interrotto", stopped and list(b.vision.encoder.layers) == layers_before)
    with torch.no_grad():
        fa = a.encode_images(batch["pixel_values"], batch["pixel_attention_mask"], batch["spatial_shapes"])
        full = b.vision(pixel_values=(batch["pixel_values"].float() / 255.0 - 0.5) / 0.5,
                        pixel_attention_mask=batch["pixel_attention_mask"], spatial_shapes=batch["spatial_shapes"],
                        output_hidden_states=True)
    check("hidden_states di Transformers: blocchi + 1, l'ultimo dopo post_layernorm uguale a last_hidden_state",
          len(full.hidden_states) == BLOCCHI_FINTI + 1
          and torch.equal(b.vision.post_layernorm(full.hidden_states[-1]), full.last_hidden_state) and fa.shape[1] == 16)


def test_ricarica(tmp: Path):
    a, a_last, b = vl(None), vl(BLOCCHI_FINTI - 1), vl(1)
    dirs = {}
    for name, m in (("a", a), ("a_last", a_last), ("b", b)):
        dirs[name] = tmp / name
        m.save_adapter(str(dirs[name]))
    saved = {n: json.loads((d / modeling.ADAPTER_CONFIG).read_text())["vision_feature_block"] for n, d in dirs.items()}
    check("ricarica: vl_config.json registra il blocco", saved == {"a": None, "a_last": BLOCCHI_FINTI - 1, "b": 1}, saved)
    legacy = tmp / "storico"
    shutil.copytree(dirs["a"], legacy)
    vl_old = json.loads((legacy / modeling.ADAPTER_CONFIG).read_text())
    vl_old.pop("vision_feature_block")
    (legacy / modeling.ADAPTER_CONFIG).write_text(json.dumps(vl_old))
    bare = tmp / "senza-config"
    bare.mkdir()
    shutil.copy(dirs["a"] / modeling.ADAPTER_WEIGHTS, bare / modeling.ADAPTER_WEIGHTS)
    weird = tmp / "strano"
    shutil.copytree(dirs["a"], weird)
    (weird / modeling.ADAPTER_CONFIG).write_text(json.dumps({**vl_old, "vision_feature_block": "x"}))
    with torch.no_grad():
        b.projector.fc1.weight.add_(1.0)
    before = L.adapter_cpu(b)
    check("ricarica: B rifiuta A, A con l'ultimo indice, l'adapter storico e quello senza vl_config.json",
          all(raises(lambda d=d: b.load_adapter(str(d)), ValueError) for d in (dirs["a"], dirs["a_last"], legacy, bare)))
    check("ricarica: il rifiuto avviene prima di toccare i pesi", L.adapter_uguali(L.adapter_cpu(b), before))
    check("ricarica: A rifiuta B; A e A con l'ultimo indice si accettano a vicenda e accettano lo storico senza blocco",
          raises(lambda: a.load_adapter(str(dirs["b"])), ValueError)
          and not any(raises(lambda m=m, d=d: m.load_adapter(str(d))) for m in (a, a_last)
                      for d in (dirs["a"], dirs["a_last"], legacy)))
    check("ricarica: senza vl_config.json la norm d'ingresso vale \"none\": i modelli \"layernorm\" lo rifiutano",
          all(raises(lambda m=m: m.load_adapter(str(bare)), ValueError) for m in (a, a_last)))
    check("ricarica: B accetta il proprio e, con l'esenzione, i pesi iniziali comuni",
          not raises(lambda: b.load_adapter(str(dirs["b"]))) and not raises(lambda: b.load_adapter(str(legacy), check_block=False)))
    check("ricarica: valore non intero nel vl_config rifiutato", raises(lambda: a.load_adapter(str(weird)), ValueError))


# ---------------------------------------------------------------- trainer

def config_f1_3(block=24, **over) -> dict:
    cfg = {**tfo.config_f1_2("normuon"), "formato": trainer.FORMATO_F1_3, "encoder": "siglip2", "vision_feature_block": block}
    cfg.update(over)
    return cfg


def test_trainer(tmp: Path):
    check("formato F1/3 fra i formati F1 e con pesi iniziali", trainer.FORMATO_F1_3 in trainer.FORMATI_F1
          and trainer.FORMATO_F1_3 in trainer.FORMATI_INIZIALIZZAZIONE and trainer.BLOCCHI_ENCODER == {"siglip2": 27})
    check("config F1/3 accettata con i blocchi 0, 24, 25 e 26",
          all(trainer.valida_config(config_f1_3(b)) == config_f1_3(b) for b in (0, 24, 25, 26)))
    bad = [config_f1_3(27), config_f1_3(-1), config_f1_3(True), config_f1_3(24, encoder="kanana-tiny"),
           {k: v for k, v in config_f1_3().items() if k != "vision_feature_block"},
           {**tfo.config_f1_2("normuon"), "vision_feature_block": 24}, config_f1_3(None)]
    check("config F1/3 rifiutata fuori dai 27 blocchi, con booleano o None, con Kanana, senza il campo; F1/2 col campo",
          all(raises(lambda c=c: trainer.valida_config(c), ValueError) for c in bad))
    ini, _ = pesi_iniziali(tmp)
    sha = provenance.sha256_file(ini / modeling.ADAPTER_WEIGHTS)
    ok = {b: trainer.verifica_inizializzazione(config_f1_3(b, inizializzazione={"adapter_sha256": sha, "origine": "prova"}),
                                               ini, projector_hidden=32) for b in (24, 26)}
    check("pesi iniziali col blocco nullo accettati da entrambi i rami", all(v["blocco_iniziale"] is None for v in ok.values())
          and ok[24]["impronta_tensori"] == ok[26]["impronta_tensori"])
    other = tmp / "blocco-1"
    vl(1).save_adapter(str(other))
    sha1 = provenance.sha256_file(other / modeling.ADAPTER_WEIGHTS)
    check("pesi iniziali con un altro blocco rifiutati",
          raises(lambda: trainer.verifica_inizializzazione(config_f1_3(24, inizializzazione={"adapter_sha256": sha1,
                                                                                             "origine": "prova"}),
                                                           other, projector_hidden=32), ValueError))
    g = trainer.gpu()
    check("identità della GPU: None senza CUDA, altrimenti nome e memoria",
          g is None if not torch.cuda.is_available() else {"nome", "memoria_totale_byte"} <= set(g), g)


# ---------------------------------------------------------------- delimitatori e ordine

def test_delimitatori():
    torch.manual_seed(5)
    rows = torch.randn(2, 1280) * 1.2
    d, s = L.delimitatori_casuali(rows, 1)
    d2, s2 = L.delimitatori_casuali(rows, 1)
    d3, _ = L.delimitatori_casuali(rows, 2)
    z = torch.randn((2, 1280), generator=torch.Generator().manual_seed(1), dtype=torch.float32)
    check("delimitatori: forma e float32", tuple(d.shape) == (2, 1280) and d.dtype == torch.float32)
    check("delimitatori: stesso seme stessi tensori, seme diverso tensori diversi",
          torch.equal(d, d2) and s == s2 and not torch.equal(d, d3))
    check("delimitatori: N(0,1) del generatore dedicato per σ in float32",
          torch.equal(d, z * torch.tensor(s, dtype=torch.float32)))
    check("delimitatori: σ dalle righe (radice della media dei quadrati)",
          abs(s - math.sqrt(float((rows.double() ** 2).mean()))) < 1e-6 and abs(L.scala_righe(d) / s - 1) < 0.1, s)
    cos = torch.nn.functional.cosine_similarity(d, rows, dim=1)
    check("delimitatori: diversi dalle righe e quasi ortogonali", not torch.equal(d, rows) and bool((cos.abs() < 0.2).all()),
          cos.tolist())
    check("σ in esadecimale float32 reversibile", struct.unpack(">f", bytes.fromhex(L.esadecimale_float32(s)))[0] == s)
    check("ordine dei run registrato: terzultimo, ultimo, penultimo",
          L.ordine_dei_run() == ["terzultimo", "ultimo", "penultimo"])


# ---------------------------------------------------------------- punteggio

def test_regola():
    m = lambda d, lo, hi: {"differenza": d, "ic95": [lo, hi]}  # noqa: E731
    ten = m(0.0, -0.01, 0.01)

    def pc(*coppie):  # (solo il ramo, solo A) per quadrant, coords, intersections, 150 coppie ciascuno
        return {t: {"n": 150, "solo_a": a, "solo_b": b} for t, (a, b) in zip(("quadrant", "coords", "intersections"), coppie)}

    def c(prim, tenuta=ten, per=None):
        return {"primario": prim, "tenuta": tenuta, "per_compito": per or pc((0, 0), (0, 0), (0, 0))}

    nulla = c(m(0.0, -0.03, 0.03))
    b4, c6 = pc((9, 3), (0, 0), (12, 0)), pc((12, 3), (0, 0), (18, 0))  # 18/450 = 0,04 e 27/450 = 0,06
    cases = [
        (({"penultimo": c(m(0.04, 0.01, 0.07)), "terzultimo": nulla}, True), "penultimo", "B (penultimo)"),
        (({"penultimo": nulla, "terzultimo": c(m(0.03, 0.001, 0.06))}, True), "terzultimo", "C (terzultimo)"),
        (({"penultimo": c(m(0.04, 0.01, 0.07), per=b4), "terzultimo": c(m(0.06, 0.02, 0.1), per=c6)}, True,
          m(0.02, -0.01, 0.05)), "terzultimo",
         "C (terzultimo): B e C superano A; scelta per stima puntuale, l'IC95 di C − B comprende 0"),
        (({"penultimo": c(m(0.06, 0.02, 0.1), per=c6), "terzultimo": c(m(0.04, 0.01, 0.07), per=b4)}, True,
          m(-0.02, -0.035, -0.005)), "penultimo", "B (penultimo): B e C superano A; l'IC95 di C − B esclude 0"),
        (({"penultimo": c(m(0.04, 0.01, 0.07), m(0.01, -0.01, 0.03), b4),
           "terzultimo": c(m(0.04, 0.01, 0.07), m(0.02, 0.0, 0.04), b4)}, True, m(0.0, -0.02, 0.02)), "terzultimo",
         "C (terzultimo): B e C superano A; scelta per stima puntuale, l'IC95 di C − B comprende 0"),
        (({"penultimo": c(m(0.04, 0.01, 0.07), per=b4), "terzultimo": c(m(0.04, 0.01, 0.07), per=b4)}, True,
          m(0.0, -0.02, 0.02)), "penultimo",
         "B (penultimo): B e C superano A; scelta per stima puntuale, l'IC95 di C − B comprende 0"),
        (({"penultimo": c(m(0.025, 0.005, 0.045)), "terzultimo": c(m(-0.04, -0.07, -0.01))}, True), "ultimo",
         "nessun livello supera A: si conserva A (ultimo) come riferimento operativo (B: inconcludente; C: A migliore)"),
        (({"penultimo": c(m(0.05, 0.01, 0.09), m(-0.03, -0.05, -0.01)), "terzultimo": c(m(0.05, -0.01, 0.11))}, True),
         "ultimo", "nessun livello supera A: si conserva A (ultimo) come riferimento operativo (B: non supera la tenuta; "
                   "C: inconcludente)"),
        (({"penultimo": c(m(0.05, 0.01, 0.09), m(-0.01, -0.03, 0.01)), "terzultimo": nulla}, True), "ultimo",
         "nessun livello supera A: si conserva A (ultimo) come riferimento operativo (B: non supera la tenuta; "
         "C: inconcludente)"),
        (({"penultimo": c(m(0.05, 0.01, 0.09)), "terzultimo": nulla}, False), None,
         "nessuna decisione: run o valutazioni non conformi")]
    got = [(LP.decisione(*a)["scelta"], LP.decisione(*a)["esito"]) for a, _, _ in cases]
    bad = [(want, g) for (_, ws, we), g in zip(cases, got) if g != (ws, we) for want in [(ws, we)]]
    check("decisione: regola registrata con A riferimento (margine 3 punti, tenuta −3 punti, due candidati, pareggi, "
          "nessun candidato → A)", not bad, bad)
    check("decisione: differenza esatta del primario dalle coppie discordanti",
          LP.differenza_esatta(b4) == Fraction(18, 450) and LP.differenza_esatta(c6) == Fraction(27, 450))


def test_sensibilita():
    one = LP.test_esatto_stratificato({"t": {"n": 150, "solo_a": 9, "solo_b": 3}})
    check("test esatto: su un compito uguale a McNemar esatto", abs(one["p_bilaterale"] - cf.mcnemar_esatto(9, 3)) < 1e-12,
          (one["p_bilaterale"], cf.mcnemar_esatto(9, 3)))
    zero = LP.test_esatto_stratificato({t: {"n": 150, "solo_a": 0, "solo_b": 0} for t in "abc"})
    check("test esatto: senza coppie discordanti p = 1", zero["p_bilaterale"] == 1.0 and zero["differenza"] == 0.0)
    tasks = {"x": {"n": 5, "solo_a": 2, "solo_b": 1}, "y": {"n": 4, "solo_a": 0, "solo_b": 2}}
    obs = Fraction(1, 2) * (Fraction(1, 5) + Fraction(-2, 4))
    hits = total = 0
    for signs in itertools.product((1, -1), repeat=5):
        stat = Fraction(1, 2) * (Fraction(sum(signs[:3]), 5) + Fraction(sum(signs[3:]), 4))
        hits += abs(stat) >= abs(obs)
        total += 1
    got = LP.test_esatto_stratificato(tasks)
    check("test esatto: uguale all'enumerazione completa su due compiti", got["p_bilaterale"] == float(Fraction(hits, total))
          and abs(got["differenza"] - float(obs)) < 1e-15, (got, hits, total))
    from statistics import NormalDist
    check("intervallo simultaneo: z di Bonferroni per due confronti al 95%",
          abs(LP.Z_BONFERRONI - NormalDist().inv_cdf(1 - 0.05 / 4)) < 1e-12, LP.Z_BONFERRONI)


def chiave_elenco(ck: Path) -> None:
    tcp.scrivi(ck / "elenco-sviluppo/chiave.jsonl", [
        {"id": "E1", "coppia": "c1", "origine": "lettere-sviluppo", "risposta": "A, B", "punti": 2},
        {"id": "E2", "coppia": "c1", "origine": "lettere-sviluppo", "risposta": "B, A", "punti": 2},
        {"id": "E3", "coppia": "s3", "origine": "f1-sviluppo", "risposta": "C, D, E", "punti": 3},
        {"id": "E4", "coppia": "s4", "origine": "f1-sviluppo", "risposta": "F, G", "punti": 2}])


INTERMEDIE = ["f1-sviluppo-campione", "pilota-sviluppo", "lettere-sviluppo", "elenco-sviluppo"]
FINALI = ["f1-addestramento-campione", "f1-sviluppo", "pilota-sviluppo", "lettere-sviluppo", "elenco-sviluppo"]


def run_livello(root: Path, nome: str, keys: dict, blocco: int, quota: float, seed: int, commit: str = "c" * 40,
                cfg_extra: dict | None = None, blocco_ck: int | None = None) -> tuple[Path, dict]:
    d = root / nome
    job = 33000 + seed
    e = tcp.esito(job, True, True, 500)
    e["addestramento"]["inizializzazione_verificata"] = True
    tcp.run_finto(d, 500, [(job, e)], [(0, 500)])
    cfg = {"formato": trainer.FORMATO_F1_3, "seme": 0, "valuta_ai_passi": [250], "valutazioni_intermedie": INTERMEDIE,
           "valutazioni_finali": FINALI, "inizializzazione": {"adapter_sha256": "a" * 64, "origine": "prova"},
           "vision_feature_block": blocco, **(cfg_extra or {})}
    (d / "config.json").write_text(json.dumps(cfg))
    (d / f"manifest-{job}.json").write_text(json.dumps({"codice": {"commit": commit}, "nodo": "nodo1",
                                                        "gpu": {"nome": "GPU finta"}}))
    (d / "checkpoint/passo-000500").mkdir(parents=True)
    (d / "checkpoint/passo-000500/vl_config.json").write_text(json.dumps(
        {"vision_feature_block": blocco if blocco_ck is None else blocco_ck}))
    for step, names in ((250, INTERMEDIE), (500, FINALI)):
        for n in names:
            tcp.scrivi(d / f"predizioni/{n}-passo-{step:06d}.jsonl", tcp.predizioni(keys[n], quota, seed + step))
    return d, cfg


def test_punteggio_completo(tmp: Path):
    ck, pk, _ = tcp.chiavi_finte(tmp)
    chiave_elenco(ck)
    keys = V.carica_chiavi(ck, pk, fz.PACCHETTI_CHIAVE)
    dati_dir = tmp / "dati"
    dati_dir.mkdir()
    (dati_dir / "manifest.json").write_text(json.dumps({"ordine": {"passi": 500}}))
    costo = {"secondi_per_passo_mediana": {"ultimo": 1.0, "penultimo": 0.97, "terzultimo": 0.94},
             "rapporto_con_ultimo": {"ultimo": 1.0, "penultimo": 0.97, "terzultimo": 0.94},
             "memoria_passo_gib_mediana": {"ultimo": 30.0, "penultimo": 29.5, "terzultimo": 29.0}, "secondi": {"ultimo": [1.0]}}

    def collaudo(name: str, cfgs: dict, esito: str = "conforme", commit: str = "c" * 40) -> Path:
        q = tmp / f"{name}.json"
        q.write_text(json.dumps({"esito": esito, "job_id": "1", "codice": {"commit": commit}, "gpu": {"nome": "GPU finta"},
                                 "config": {r: {"contenuto": c} for r, c in cfgs.items()}, "costo_stessa_gpu": costo,
                                 "inizializzazione": {"adapter_sha256": "a" * 64}}))
        return q

    def punteggio(dirs: dict, col: Path, out: str, rif: Path | None = None) -> tuple[int, dict]:
        args = Namespace(**dirs, dati=dati_dir, chiave=ck, chiave_pilota=pk, collaudo=col, riferimento_31992=rif,
                         out=tmp / out)
        code = LP.cmd_punteggio(args)
        return code, json.loads((tmp / out / "punteggi.json").read_text())

    quote = {"ultimo": (0.4, 10), "penultimo": (0.7, 20), "terzultimo": (0.55, 30)}
    runs, cfgs = {}, {}
    for r, (q, seed) in quote.items():
        runs[r], cfgs[r] = run_livello(tmp / "ok", r, keys, L.BLOCCHI[r], q, seed)
    code, res = punteggio(runs, collaudo("col-ok", cfgs), "p-ok", rif=runs["ultimo"])
    tab = (tmp / "p-ok/TABELLA.md").read_text()
    check("punteggio di punta a punta: valido, B − A, C − A e C − B, sensibilità, letture intermedie, contesto 31992",
          code == 0 and res["validi"] and res["decisione"]["scelta"] in L.RAMI
          and set(res["confronti_fine"]) == {"penultimo_meno_ultimo", "terzultimo_meno_ultimo", "terzultimo_meno_penultimo"}
          and all("p_bilaterale" in res["sensibilita_primario"][k]["randomizzazione_esatta"] for k in res["confronti_fine"])
          and set(res["letture_intermedie"]["250"]) == {"penultimo_meno_ultimo", "terzultimo_meno_ultimo"}
          and res["contesto_31992"]["ultimo_meno_31992"]["pilota"]["media"]["differenza"] == 0.0,
          {k: v for k, v in res["controlli"].items() if not v})
    cb = res["confronti_fine"]["terzultimo_meno_penultimo"]["pilota"]["media"]["differenza"]
    db = res["confronti_fine"]["penultimo_meno_ultimo"]["pilota"]["media"]["differenza"]
    dc = res["confronti_fine"]["terzultimo_meno_ultimo"]["pilota"]["media"]["differenza"]
    check("punteggio: C − B uguale a (C − A) − (B − A) sulle stesse coppie", abs(cb - (dc - db)) < 1e-12, (cb, dc, db))
    for r in L.NUOVI:
        s95 = res["confronti_fine"][f"{r}_meno_ultimo"]["pilota"]["media"]["ic95"]
        bon = res["sensibilita_primario"][f"{r}_meno_ultimo"]["bonferroni"]["ic_simultaneo"]
        check(f"punteggio: intervallo simultaneo di {r} più largo dell'IC95", bon[0] < s95[0] and bon[1] > s95[1], (s95, bon))
    check("punteggio: tabella con le differenze appaiate, il confronto diretto per compito e il costo misurato",
          "Primario B − A" in tab and "Primario C − A" in tab and "Confronto diretto C − B (24 − 25" in tab
          and "solo C" in tab and "Costo misurato" in tab and "stessa GPU" in tab and "×0.940" in tab, tab[-900:])
    check("punteggio: tempi con la GPU di ogni run e costo sulla stessa GPU",
          res["tempi_dei_run"]["ultimo"]["gpu"]["33010"]["gpu"]["nome"] == "GPU finta"
          and res["costo_stessa_gpu"]["rapporto_con_ultimo"]["terzultimo"] == 0.94 and "secondi" not in res["costo_stessa_gpu"])
    alt = dict(runs)
    alt["terzultimo"], cfg_alt = run_livello(tmp / "cfg", "terzultimo", keys, 24, 0.55, 30, cfg_extra={"seme": 1})
    code, res = punteggio(alt, collaudo("col-cfg", {**cfgs, "terzultimo": cfg_alt}), "p-cfg")
    check("punteggio: config diverse oltre il blocco → nessuna decisione",
          code == 1 and res["config_diverse"] == ["seme", "vision_feature_block"] and res["decisione"]["scelta"] is None)
    alt = dict(runs)
    alt["penultimo"], _ = run_livello(tmp / "ck", "penultimo", keys, 25, 0.7, 20, blocco_ck=26)
    code, res = punteggio(alt, collaudo("col-ck", cfgs), "p-ck")
    check("punteggio: blocco sbagliato nel checkpoint finale → nessuna decisione",
          code == 1 and not res["controlli"]["blocco_nel_checkpoint_finale"])
    code, res = punteggio(runs, collaudo("col-no", cfgs, esito="non conforme"), "p-col")
    check("punteggio: collaudo non conforme → nessuna decisione",
          code == 1 and not res["controlli"]["collaudo_conforme_sulle_stesse_config"])
    alt = dict(runs)
    alt["penultimo"], _ = run_livello(tmp / "commit", "penultimo", keys, 25, 0.7, 20, commit="d" * 40)
    code, res = punteggio(alt, collaudo("col-commit", cfgs), "p-commit")
    check("punteggio: commit diversi fra i run → nessuna decisione",
          code == 1 and not res["controlli"]["stesso_commit_del_collaudo"])


# ---------------------------------------------------------------- collaudo finto

def sviluppo_finto(sets: Path, tpa, n: int = 10) -> None:
    """Pacchetto valutazione/sviluppo degli insiemi finti (ingressi e immagini), registrato nel manifest come nei veri."""
    import tarfile

    sub = sets / "valutazione/sviluppo"
    sub.mkdir(parents=True)
    rows = [{"id": f"S{i:03d}", "immagine": f"immagini/S{i:03d}.png", "domanda": "In which quadrant is point L?"}
            for i in range(n)]
    (sub / "ingressi.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with tarfile.open(sub / "immagini.tar", "w") as tar:
        for i, r in enumerate(rows):
            tpa.tar_add(tar, r["immagine"], tpa.png(64, 96, 2000 + i))
    manifest = json.loads((sets / "manifest.json").read_text())
    manifest["file"] += [{"file": f"valutazione/sviluppo/{n_}", "sha256": provenance.sha256_file(sub / n_)}
                         for n_ in ("ingressi.jsonl", "immagini.tar")]
    (sets / "manifest.json").write_text(json.dumps(manifest))


def test_collaudo_finto(tmp: Path):
    """cmd_inizializza e cmd_collaudo da capo a fondo su CPU con modelli piccoli: stessi controlli del job GPU."""
    import functools

    import pilota1_minibatch as mb
    import test_f1_continuazione_collaudo as tcc
    import test_pilota1_addestramento as tpa
    import test_pilota1_collaudo as tpc
    from transformers import Siglip2VisionConfig, Siglip2VisionModel

    from limite_vl import processing

    torch.manual_seed(3)
    vcfg = Siglip2VisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=27, num_attention_heads=4,
                               num_patches=256, patch_size=16, vision_use_head=False)
    vcfg._attn_implementation = "sdpa"
    vision27 = Siglip2VisionModel(vcfg).eval()
    torch.manual_seed(4)
    lm = tpc.StubLMGen()

    def costruisci(mod, config):
        torch.manual_seed(2)
        return mod.LimiteVLForConditionalGeneration(config, copy.deepcopy(lm), copy.deepcopy(vision27))

    def modello_finto(cfg, device, adapter=None, controlla_blocco=True):
        config = modeling.VLConfig(decoder_path="-", vision_path="-", projector_hidden=32,
                                   projector_input_norm=cfg["projector_input_norm"], vision_precision=cfg["vision_precision"],
                                   vision_feature_block=cfg.get("vision_feature_block"))
        model = costruisci(modeling, config).to(device)
        if adapter is not None:
            model.load_adapter(str(adapter), check_block=controlla_blocco)
        if "vision_feature_block" in cfg and model.vision_blocks != trainer.BLOCCHI_ENCODER[cfg["encoder"]]:
            raise RuntimeError(f"{model.vision_blocks} blocchi")
        info = {"finto": True, "blocco_encoder": {"vision_feature_block": model.config.vision_feature_block,
                                                  "blocchi_encoder": model.vision_blocks}}
        return model, tpa.FakeProcessor(model.patch_order), info

    vero_riferimento = L.carica_riferimento

    def riferimento_finto(commit, out):
        mod, info = vero_riferimento(commit, out)

        def from_pretrained(cls, config, dtype=None, device="cpu", adapter_dir=None):
            model = costruisci(mod, mod.VLConfig(decoder_path="-", vision_path="-", projector_hidden=32,
                                                 projector_input_norm=config.projector_input_norm,
                                                 vision_precision=config.vision_precision)).to(device)
            if adapter_dir:
                model.load_adapter(adapter_dir)
            return model

        mod.LimiteVLForConditionalGeneration.from_pretrained = classmethod(from_pretrained)
        return mod, info

    salvati = {"modello_reale": trainer.modello_reale, "verifica_inizializzazione": trainer.verifica_inizializzazione,
               "snapshots": mb.snapshots, "from_pretrained": processing.LimiteVLProcessor.__dict__["from_pretrained"],
               "L": {k: getattr(L, k) for k in ("carica_riferimento", "PROIETTORE_NASCOSTO", "LOTTI_COLLAUDO", "ESPOSIZIONI",
                                                "PASSI")}}
    try:
        trainer.modello_reale = modello_finto
        trainer.verifica_inizializzazione = functools.partial(salvati["verifica_inizializzazione"], projector_hidden=32)
        mb.snapshots = lambda: {"siglip2": Path("-")}
        processing.LimiteVLProcessor.from_pretrained = classmethod(
            lambda cls, path, patch_order="rows": tpa.FakeProcessor(patch_order))
        L.carica_riferimento = riferimento_finto
        L.PROIETTORE_NASCOSTO, L.LOTTI_COLLAUDO, L.ESPOSIZIONI, L.PASSI = 32, (0, 4, 9), 160, 10

        ini = tmp / "f1-livello-1" / "iniziale"
        code_i = L.cmd_inizializza(Namespace(config=ROOT / "config/runs/f1-proiettore-1-siglip2.json", confronta=None,
                                             out=ini))
        rec = json.loads((tmp / "f1-livello-1" / "iniziale.json").read_text())
        check("collaudo finto: pesi iniziali conformi, delimitatori estratti e riproducibili, file in sola lettura",
              code_i == 0 and rec["esito"] == "conforme" and rec["delimitatori"]["seme"] == L.SEME_DELIMITATORI
              and not (ini / modeling.ADAPTER_WEIGHTS).stat().st_mode & 0o222, rec["controlli"])
        data = tcc.dati_finti(tmp)
        sets = tpa.fake_sets(tmp)
        sviluppo_finto(sets, tpa)
        base = json.loads((ROOT / "config/runs/f1-livello-1-ultimo.json").read_text())
        base.update({"warmup_passi": 2, "valuta_ai_passi": [], "valutazioni_intermedie": [], "valutazioni_finali": [],
                     "max_nuovi_token": 4,
                     "inizializzazione": {"adapter_sha256": rec["adapter_sha256"], "origine": "collaudo finto"}})
        files = {}
        for r, b in L.BLOCCHI.items():
            files[r] = tmp / f"{r}.json"
            files[r].write_text(json.dumps({**base, "vision_feature_block": b}))
        out = tmp / "collaudo"
        code = L.cmd_collaudo(Namespace(**files, dati=data, insiemi=sets, parti_da=ini, riferimento=RIFERIMENTO, out=out),
                              device="cpu")
        rep = json.loads((out / "collaudo.json").read_text())
        check("collaudo finto: conforme, codice d'uscita 0, nessun errore", code == 0 and rep["esito"] == "conforme",
              {"errore": rep.get("errore"), "falliti": [k for k, v in rep["controlli"].items() if not v]})
        attesi = {"A_legge_il_blocco_26", "B_legge_il_blocco_25", "C_legge_il_blocco_24", "feature_di_B_diverse_da_C",
                  "token_immagine_uguali_nei_tre_rami", "ricarica_rispetta_il_blocco", "trainer_tre_passi_conformi",
                  "generazione_di_A_uguale_al_riferimento", "pesi_iniziali_identici_nei_tre_rami"}
        check("collaudo finto: controlli dei tre rami presenti", attesi <= set(rep["controlli"]),
              sorted(attesi - set(rep["controlli"])))
        blocchi = rep.get("lettura_del_blocco", {}).get("0-train", {})
        check("collaudo finto: B esegue 0..25 e C 0..24 in ogni gruppo",
              blocchi.get("penultimo", {}).get("blocchi_eseguiti_solo_0_fino_al_livello") is True
              and blocchi.get("terzultimo", {}).get("blocco") == 24 and blocchi.get("ultimo", {}).get("blocco") == 26)
        cs = rep.get("costo_stessa_gpu") or {}
        check("collaudo finto: costo sulla stessa macchina per i tre rami, nell'ordine dei run",
              set(cs.get("secondi_per_passo_mediana", {})) == set(L.RAMI) and cs.get("ordine") == L.ordine_dei_run()
              and all(len(v) == L.COSTO_BLOCCHI * (L.COSTO_PASSI - L.COSTO_SCARTATI) for v in cs.get("secondi", {}).values()))
        check("collaudo finto: trainer nei tre rami nell'ordine dei run, checkpoint col blocco",
              list(rep.get("trainer", {})) == L.ordine_dei_run()
              and all(t["blocco_nel_checkpoint"] == L.BLOCCHI[r] for r, t in rep.get("trainer", {}).items()))
    finally:
        trainer.modello_reale = salvati["modello_reale"]
        trainer.verifica_inizializzazione = salvati["verifica_inizializzazione"]
        mb.snapshots = salvati["snapshots"]
        processing.LimiteVLProcessor.from_pretrained = salvati["from_pretrained"]
        for k, v in salvati["L"].items():
            setattr(L, k, v)


if __name__ == "__main__":
    test_config_modello()
    test_delimitatori()
    test_regola()
    test_sensibilita()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for name, fn in (("percorso", test_percorso_e_blocco), ("ricarica", test_ricarica), ("trainer", test_trainer),
                         ("punteggio", test_punteggio_completo), ("collaudo", test_collaudo_finto)):
            (tmp / name).mkdir()
            fn(tmp / name)
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
