#!/usr/bin/env python3
"""Test CPU del punteggio della continuazione F1 (scripts/f1_continuazione_punteggio.py) su chiavi e predizioni finte:
- immagini scambiate ricavate dalle coppie: testo dell'altra variante, punteggio uguale a quello delle predizioni
  generate quando queste coincidono; una coppia con domande diverse ferma la derivazione;
- coppie delle lettere: corrette solo con entrambe le varianti, per compito e in totale;
- confronti appaiati B − A e regola di scelta registrata in tutti i rami.
Solo libreria standard e il codice del progetto."""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import f1_continuazione_punteggio as P  # noqa: E402
import f1_punteggio as fp  # noqa: E402
import test_pilota1_correttore as tcorr  # noqa: E402

FAILS: list[str] = []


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


def test_scambiate():
    key = [{**k, "domanda": f"domanda della coppia {k['coppia']}"} for k in tcorr.fake_key("sviluppo", seed=3)]
    rng = random.Random(0)
    preds = [{"id": k["id"], "testo": k["risposta"] if rng.random() < 0.6 else "boh", "eos": True, "token_generati": 3}
             for k in key]
    derived, info = P.scambiate_da_coppie(key, preds)
    by = {(k["coppia"], k["variante"]): k for k in key}
    texts = {p["id"]: p["testo"] for p in preds}
    ok = all(d["testo"] == texts[by[(k["coppia"], "b" if k["variante"] == "a" else "a")]["id"]] for d, k in zip(derived, key))
    check("scambiate: per ogni ID il testo dell'altra variante della coppia", ok and info["ricavate"] == len(key))
    other = {(k["coppia"], k["variante"]): k for k in key}
    sw_key = [{**k, "risposta_immagine_mostrata": other[(k["coppia"], "b" if k["variante"] == "a" else "a")]["risposta"]}
              for k in key]
    reale = fp.punteggio_pilota(key, preds)
    generated = derived  # un run deterministico genererebbe esattamente questi testi
    a = fp.punteggio_scambiate(sw_key, generated, reale)
    b = fp.punteggio_scambiate(sw_key, derived, reale)
    check("scambiate: punteggio uguale a quello delle predizioni generate", a == b)
    bad = [dict(k) for k in key]
    bad[0]["domanda"] = bad[0]["domanda"] + " altra"
    check("scambiate: coppia con domande diverse rifiutata", raises(lambda: P.scambiate_da_coppie(bad, preds), ValueError))


def test_lettere():
    chiave, preds = [], []
    for t, opts in (("coord/pair_lr", ["left", "right"]), ("coord/quadrant", ["first", "second", "third", "fourth"])):
        for c in range(2):
            for v, ans in (("a", opts[0]), ("b", opts[1])):
                i = f"{t[-2:]}{c}{v}"
                chiave.append({"id": i, "coppia": f"{t}-{c}", "compito": t, "variante": v, "risposta": ans, "opzioni": opts})
                ok = not (c == 1 and v == "b")  # la seconda coppia di ogni compito ha una variante sbagliata
                preds.append({"id": i, "testo": ans if ok else opts[0]})
    r = P.punteggio_lettere(chiave, preds)
    check("lettere: coppia corretta solo con entrambe le varianti, per compito e in totale",
          all(v["coppie_corrette"] == 1 and v["coppie"] == 2 for v in r["per_compito"].values())
          and r["totale"]["coppie_corrette"] == 2 and r["completa"], r["per_compito"])


def test_confronti_e_regola():
    xa = {"quadrant": {f"c{i}": int(i < 10) for i in range(100)}}
    xb = {"quadrant": {f"c{i}": int(i < 30) for i in range(100)}}
    d = P.appaiato(xb, xa)
    check("appaiato: B − A positivo quando B risolve più coppie", abs(d["per_compito"]["quadrant"]["differenza"] - 0.2) < 1e-12)
    costi = lambda r: {"adamw": {"secondi_mediana": 1.0}, "normuon": {"secondi_mediana": r}}  # noqa: E731
    casi = [
        ({"differenza": 0.08, "ic95": [0.02, 0.14]}, {"ic95": [-0.01, 0.02]}, costi(1.01), True, "NorMuon"),
        ({"differenza": -0.08, "ic95": [-0.14, -0.02]}, {"ic95": [-0.01, 0.02]}, costi(1.01), True, "AdamW: migliore"),
        ({"differenza": 0.08, "ic95": [0.02, 0.14]}, {"ic95": [-0.05, 0.0]}, costi(1.01), True, "AdamW: NorMuon non supera la tenuta"),
        ({"differenza": 0.08, "ic95": [0.02, 0.14]}, {"ic95": [-0.01, 0.02]}, costi(1.2), True, "AdamW: NorMuon non supera il costo"),
        ({"differenza": 0.03, "ic95": [-0.01, 0.07]}, {"ic95": [-0.01, 0.02]}, costi(1.01), True, "nessun vincitore"),
        ({"differenza": 0.08, "ic95": [0.02, 0.14]}, {"ic95": [-0.01, 0.02]}, costi(1.01), False, "nessuna decisione"),
    ]
    for prim, ten, c, validi, atteso in casi:
        e = P.decisione(prim, ten, c, validi)["esito"]
        check(f"regola: {atteso}", e.startswith(atteso), e)


if __name__ == "__main__":
    test_scambiate()
    test_lettere()
    test_confronti_e_regola()
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
