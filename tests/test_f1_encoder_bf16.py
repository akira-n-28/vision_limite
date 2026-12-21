#!/usr/bin/env python3
"""Test dell'encoder SigLIP2 in BF16 sul checkpoint C3 (docs/SCHEDA_PILOTA_1.md §24) e delle definizioni che
l'efficienza del §25 riusa (limite_vl.f1_encoder_bf16, scripts/f1_encoder_bf16.py):
- definizioni condivise: config registrata di C3 e config delle condizioni FP32 e BF16 (diversa solo per
  vision_precision), architettura, pacchetti, campione della riproduzione; confronto ID per ID delle predizioni (uscite
  diverse, ID mancanti, in più o duplicati);
- passaggio dall'encoder BF16 ai proiettori FP32 sul C3 piccolo di tests/test_f1_precisione_mista.py, nelle due
  condizioni: stesso adapter e stesso decoder, encoder BF16 uguale all'encoder FP32 arrotondato, decoder bf16 e
  attenzione sdpa; dal percorso osservato
  con gli hook (scripts/f1_encoder_bf16.percorso) uscite dell'encoder nel dtype della condizione, post_layernorm
  compresa, e TF32 spento; feature float32 al confine uguali bit per bit all'uscita dell'encoder convertita; norm per
  patch del principale e block_norm dei rami, ingresso di fc1 e uscite in float32; uscita di ogni proiettore uguale
  entro 1e-6 al riferimento float64 dalle formule (test_f1_precisione_mista.riferimento_float64) sulle stesse feature;
  encode_visual con l'encoder BF16 = proiettori sulle feature bf16 convertite.
La reiniezione e i residui con l'encoder BF16 si provano in tests/test_f1_efficienza.py (test_precisione_proiettori),
la formula della reiniezione in tests/test_f1_reiniezione_rms.py, i proiettori su feature float32 in
tests/test_f1_precisione_mista.py. Protocollo, lettura e punteggio del confronto FP32/BF16 (job 32236-32240) si
leggono alla revisione 20d5672.

Importa torch e transformers: in un job CPU o sul portatile."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import f1_architetture_3 as FA3  # noqa: E402
import f1_encoder_bf16 as FEB  # noqa: E402
import pilota1_addestramento as trainer  # noqa: E402
import test_f1_architetture as TA  # noqa: E402
import test_f1_precisione_mista as TPM  # noqa: E402
from limite_vl import f1_encoder_bf16 as E  # noqa: E402
from limite_vl import f1_selezione_3 as S3  # noqa: E402
from limite_vl import provenance  # noqa: E402

FAILS: list[str] = []
F32 = "torch.float32"


def check(name: str, ok: bool, detail=None) -> None:
    print(("ok   " if ok else "FAIL ") + name + ("" if ok or detail is None else f": {detail}"))
    if not ok:
        FAILS.append(name)


def raises(fn, exc) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


# ---------------------------------------------------------------- definizioni condivise

def test_definizioni():
    path = ROOT / E.CONFIG
    check("config di C3 registrata", provenance.sha256_file(path) == E.CONFIG_SHA256 == S3.CONFIG_SHA256["C3"])
    base = trainer.carica_config(path)
    cfgs = {c: trainer.valida_config(E.config_condizione(base, c)) for c in E.CONDIZIONI}
    check("FP32: la config registrata (vision_precision fp32)", cfgs["FP32"] == base and base["vision_precision"] == "fp32")
    check("BF16: diversa solo per vision_precision", E.differenze_config(cfgs["BF16"], base) == ["vision_precision"]
          and cfgs["BF16"]["vision_precision"] == "bf16")
    check("config_condizione non modifica la config di partenza", base["vision_precision"] == "fp32")
    check("condizione sconosciuta rifiutata", raises(lambda: E.config_condizione(base, "TF32"), ValueError))
    check("generazione greedy a batch 1 con al più 32 token in entrambe le condizioni",
          all(c["generazione_batch"] == 1 and c["max_nuovi_token"] == E.MAX_NUOVI_TOKEN for c in cfgs.values()))
    check("architettura C3: principale 24, rami 8 e 16 dopo i blocchi 0 e 1, rms, post-shuffle",
          E.ARCHITETTURA == (24, ((8, 0), (16, 1)), "rms", "post-shuffle"))
    check("pacchetti: sette di sviluppo con le loro righe, nessun riservato e nessun pacchetto di training",
          len(E.PACCHETTI) == 7 and not any("riservato" in p or "addestramento" in p for p in E.PACCHETTI)
          and sorted(E.PACCHETTI) == sorted(E.RIGHE_PACCHETTO))
    check("campione della riproduzione: 8 righe come la ricarica del §23 (FA3.ricarica_predizioni, collaudo del §25)",
          E.RIGHE_CAMPIONE == FA3.RIGHE_RICARICA == 8)
    righe = {p: [{"id": f"{p}-{i}"} for i in range(10)] for p in E.PACCHETTI}
    camp = E.campione_riproduzione(righe)
    check("campione della riproduzione: prime 8 righe di ogni pacchetto, 56 in tutto",
          sum(len(v) for v in camp.values()) == 56 and camp["f1-sviluppo"][0] == "f1-sviluppo-0"
          and camp["f1-sviluppo"][-1] == "f1-sviluppo-7")
    check("campione con pacchetti sbagliati rifiutato",
          raises(lambda: E.campione_riproduzione({"f1-sviluppo": []}), ValueError))


def test_confronti():
    a = [{"id": "x", "testo": "1", "eos": True, "token_generati": 2}, {"id": "y", "testo": "2", "eos": True, "token_generati": 2}]
    b = copy.deepcopy(a)
    check("predizioni identiche", E.confronta_predizioni(a, b)["identiche"])
    b[1]["eos"] = False
    cf = E.confronta_predizioni(a, b)
    check("EOS diverso conta come uscita diversa", not cf["identiche"] and cf["diversi"] == ["y"] and cf["uguali"] == 1)
    cf = E.confronta_predizioni(a[:1], a)
    check("ID mancante: non identiche", not cf["identiche"] and cf["mancanti"] == ["y"])
    cf = E.confronta_predizioni(a, a[:1])
    check("ID in più: non identiche", not cf["identiche"] and cf["in_piu"] == ["y"] and cf["comuni"] == 1)
    cf = E.confronta_predizioni(a + a[:1], a + a[:1])
    check("duplicati: non identiche", not cf["identiche"] and cf["duplicati"] == 1)


# ---------------------------------------------------------------- dall'encoder BF16 ai proiettori FP32

def coppia_piccola():
    """C3 piccolo di tests/test_f1_precisione_mista.py con l'encoder FP32 e con l'encoder BF16 (stessi pesi arrotondati),
    ciascuno col suo decoder; il secondo carica l'adapter del primo, come i due modelli caricati dallo stesso checkpoint."""
    m32, m16 = TPM.c3_piccolo("fp32"), TPM.c3_piccolo("bf16")
    m16.load_state_dict(m32.adapter_state_dict(), strict=False)
    return m32.eval(), m16.eval()


def test_confine_e_percorso():
    from limite_vl.generation import left_pad

    m32, m16 = coppia_piccola()
    a32, a16 = m32.adapter_state_dict(), m16.adapter_state_dict()
    d32, d16 = dict(m32.language_model.named_parameters()), dict(m16.language_model.named_parameters())
    v32, v16 = dict(m32.vision.named_parameters()), dict(m16.vision.named_parameters())
    check("pesi: stesso adapter e stesso decoder bit per bit, encoder BF16 = encoder FP32 arrotondato a bf16",
          sorted(a32) == sorted(a16) and all(torch.equal(a32[k], a16[k]) for k in a32)
          and sorted(d32) == sorted(d16) and all(torch.equal(d32[k], d16[k]) for k in d32)
          and sorted(v32) == sorted(v16) and all(torch.equal(v32[k].to(torch.bfloat16), v16[k]) for k in v32))
    _, ex1, ex2 = TA.lotto_diagnostico()
    lotto = left_pad([ex1, ex2])  # prompt allineati a destra come in generazione, tre immagini
    cat = {}
    for k, m, dt in (("FP32", m32, torch.float32), ("BF16", m16, torch.bfloat16)):
        cat[k] = c = FEB.percorso(m, lotto)
        dec = FEB.elementi_per_dtype(m.language_model.parameters())
        att = (m.vision.config._attn_implementation, m.language_model.config._attn_implementation)
        check(f"{k}: pesi dell'encoder in {dt}, dei proiettori in float32, del decoder in bf16 (≥ 99% degli elementi); "
              "attenzione sdpa; vision_precision della condizione",
              {q.dtype for q in m.vision.parameters()} == {dt}
              and {q.dtype for p in m.projector_modules().values() for q in p.parameters()} == {torch.float32}
              and dec.get("torch.bfloat16", 0) >= 0.99 * sum(dec.values()) and att == (E.ATTENZIONE, E.ATTENZIONE)
              and m.config.vision_precision == E.PRECISIONE[k], (dec, att))
        check(f"{k}: uscite dell'encoder in {dt}, post_layernorm compresa; TF32 spento durante l'encoder",
              sorted(c["enc"]) == sorted(m.projector_modules()) and all(e.dtype == dt for e in c["enc"].values())
              and c["pln"]["pesi"] == c["pln"]["uscita"] == str(dt)
              and bool(c["tf32"]) and all(t == (False, False) for t in c["tf32"]), (c["pln"], c["tf32"]))
        confine, dtype, scarti = True, True, {}
        for nome, p in m.projector_modules().items():
            feat, shapes = c["pin"][nome]
            confine = confine and feat.dtype == torch.float32 and torch.equal(feat, c["enc"][nome].float())
            norm = (c["norm"].get(nome) == {"uscita_layer_norm": F32, "uscita_affine": F32} if p.norm is not None
                    else c["bn"].get(nome) == {"ingresso": F32, "uscita": F32, "pesi": F32})
            dtype = dtype and norm and c["fc1"][nome].dtype == c["pout"][nome].dtype == torch.float32
            with torch.no_grad():
                scarti[nome] = TPM.rel(c["pout"][nome], TPM.riferimento_float64(p, feat, shapes, False))
        check(f"{k}: feature dei proiettori in float32 al confine, uguali bit per bit all'uscita dell'encoder convertita",
              confine)
        check(f"{k}: norm per patch del principale e block_norm dei rami, ingresso di fc1 e uscite in float32", dtype,
              {q: (c["norm"].get(q), c["bn"].get(q)) for q in m.projector_modules()})
        check(f"{k}: uscita del principale e dei rami 8 e 16 = riferimento float64 dalle formule entro 1e-6",
              sorted(scarti) == ["16", "8", "principale"] and all(v < 1e-6 for v in scarti.values()), scarti)
    check("encoder BF16 diverso da FP32 (non bit per bit)",
          not torch.equal(cat["FP32"]["enc"]["principale"], cat["BF16"]["enc"]["principale"].float()))
    # una sola immagine: l'uscita di encode_visual con l'encoder BF16 è quella dei proiettori sulle feature bf16
    # convertite in float32 (con più immagini encode_visual le raggruppa per lunghezza)
    uno = left_pad([ex1])
    c1 = FEB.percorso(m16, uno)
    with torch.no_grad():
        f16, r16 = m16.encode_visual(uno["pixel_values"], uno["pixel_attention_mask"], uno["spatial_shapes"])
        shapes = c1["pin"]["principale"][1]
        atteso = m16.projector(c1["enc"]["principale"].float(), shapes)
        atteso_r = {d: m16.aux_projectors[str(b)](c1["enc"][str(b)].float(), shapes) for b, d in m16.aux}
    check("BF16: encode_visual = proiettori(feature bf16 → float32), uscite float32",
          torch.equal(f16, atteso) and f16.dtype == torch.float32 and sorted(r16) == sorted(atteso_r)
          and all(torch.equal(r16[d], atteso_r[d]) and r16[d].dtype == torch.float32 for d in r16))


def main() -> int:
    test_definizioni()
    test_confronti()
    test_confine_e_percorso()
    print(f"\n{'FALLITI: ' + ', '.join(FAILS) if FAILS else 'tutti i controlli superati'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
