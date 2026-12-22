#!/usr/bin/env python3
"""T0 e punteggio da file su chiave e predizioni sintetiche di sviluppo. Solo libreria standard."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import pilota1_controlli as ctl  # noqa: E402
import pilota1_punteggio as punteggio  # noqa: E402
import test_pilota1_correttore as tcorr  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402

FAILS = []
Q = {"quadrant": "In which quadrant is point L?", "coords": "What are the coordinates of point L?",
     "intersections": "How many times do the graphs of f and g intersect in the figure?"}


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


def raises(fn) -> bool:
    try:
        fn()
    except (ValueError, SystemExit):
        return True
    return False


def test_t0():
    check("compito dalla domanda", all(ctl.compito_da_domanda(q) == t for t, q in Q.items())
          and ctl.compito_da_domanda("In which quadrant is point B?") == "quadrant"
          and raises(lambda: ctl.compito_da_domanda("What is the area?")))
    scenes = ([{"compito": "quadrant", "domanda": "In which quadrant is point L?", "risposta": r} for r in
               ["first"] * 3 + ["second"]] + [{"compito": "quadrant", "domanda": "In which quadrant is point B?",
                                               "risposta": "third"}] * 2
              + [{"compito": "coords", "domanda": Q["coords"], "risposta": "(2, 3)"}]
              + [{"compito": "intersections", "domanda": Q["intersections"], "risposta": r} for r in ("0", "1", "1", "2")])
    pr = ctl.prior(scenes)
    check("prior: maggioranza per compito, per domanda e uniforme dalle risposte distinte",
          pr["per_compito"]["quadrant"]["maggioranza"] == "first" and pr["per_domanda"]["In which quadrant is point B?"]["risposta"]
          == "third" and pr["per_compito"]["intersections"]["maggioranza"] == "1"
          and pr["per_compito"]["quadrant"]["uniforme_immagine"] == 1 / 3 and pr["per_compito"]["quadrant"]["uniforme_coppia"] == 1 / 9)
    rows = [{"id": "A", "domanda": "In which quadrant is point B?", "immagine": "x"},
            {"id": "B", "domanda": "In which quadrant is point Z?", "immagine": "y"}]
    p = ctl.predizioni_t0(rows, pr)
    check("T0: per domanda, con la maggioranza se la domanda non è nell'addestramento",
          [x["testo"] for x in p["per_domanda"]] == ["third", "first"] and [x["testo"] for x in p["maggioranza"]] == ["first"] * 2)
    check("T0: entrambe le predizioni conservano gli ID in ordine",
          all([x["id"] for x in preds] == [r["id"] for r in rows] for preds in p.values()))


def test_punteggio(tmp: Path):
    key = tcorr.fake_key("sviluppo", seed=5)
    kp, pp, cp = tmp / "chiave.jsonl", tmp / "predizioni.jsonl", tmp / "coppie.jsonl"
    kp.write_text("".join(json.dumps(r) + "\n" for r in key))
    pairs = sorted({r["coppia"] for r in key if r["compito"] == "intersections"})
    cp.write_text("".join(json.dumps({
        "coppia": pair, "insieme": "sviluppo", "compito": "intersections",
        "varianti": [{"indipendente": {"angoli_incrocio_gradi": [3.0 if i < 5 else 40.0]}}, {"indipendente": {}}]
    }) + "\n" for i, pair in enumerate(pairs)))
    scenes = [{"compito": t, "domanda": Q[t], "risposta": a}
              for t, a in (("quadrant", "first"), ("coords", "(2, 3)"), ("intersections", "0"))]
    rows = [{"id": r["id"], "domanda": Q[r["compito"]]} for r in key]
    preds = ctl.predizioni_t0(rows, ctl.prior(scenes))["per_domanda"]
    dati.scrivi_predizioni(pp, preds)
    score = punteggio.punteggio(kp, pp, "sviluppo", cp)
    check("T0: esiti per ID, metà immagini corrette e nessuna coppia corretta",
          score["completa"] and {r["id"] for r in score["per_id"]} == {r["id"] for r in key}
          and all(m["coppie_corrette"] == 0 and m["accuratezza_immagini"] == 0.5 for m in score["per_compito"].values()))
    check("segnalate: denominatore proprio, incluse anche nel primario",
          score["segnalate"]["coppie"] == pairs[:5] and score["sottogruppi"]["segnalate"]["intersections"]["coppie"] == 5
          and score["per_compito"]["intersections"]["coppie_attese"] == len(pairs))
    check("T0: EOS assente, nessuna uscita troncata",
          all(q["eos_registrato"] == q["troncate"] == 0 for q in score["qualita_uscite"].values()))

    mixed = tcorr.perfect(key)
    by_id = {p["id"]: p for p in mixed}
    quadrant = [by_id[r["id"]] for r in key if r["compito"] == "quadrant"]
    quadrant[0].update(testo=" ", eos=True)
    quadrant[1].update(testo="?", eos=True)
    quadrant[2].update(testo="<think>unfinished", eos=False)
    dati.scrivi_predizioni(tmp / "miste.jsonl", mixed)
    quality = punteggio.punteggio(kp, tmp / "miste.jsonl", "sviluppo")["qualita_uscite"]["quadrant"]
    check("qualità: vuota, non interpretabile, ragionamento troncato e risposte senza dato EOS",
          quality == {"predizioni": len(quadrant), "vuote": 1, "senza_risposta_finale": 2, "troncate": 1,
                      "eos_registrato": 3, "non_interpretabili": 3}, quality)


if __name__ == "__main__":
    test_t0()
    with tempfile.TemporaryDirectory() as d:
        test_punteggio(Path(d))
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
