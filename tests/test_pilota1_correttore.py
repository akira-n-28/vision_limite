#!/usr/bin/env python3
"""Collaudo del correttore deterministico del pilota 1 (limite_vl.pilota1_correttore), con casi positivi e negativi
fissati prima di vedere gli esiti dei modelli: quadranti equivalenti, segno meno Unicode, coordinate invertite, conteggi
in cifre o in parole, risposte contraddittorie, estrazione dopo </think> e da \\boxed{}, metrica per coppie con
intervallo esatto, immagine neutra. Pillow serve solo all'ultimo controllo. Si esegue in un job o sul portatile."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from limite_vl import pilota1_correttore as c  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


def expect(task: str, gold: str, cases: list[tuple], label: str) -> None:
    """cases: (testo generato, esito atteso[, motivo atteso])."""
    bad = []
    for case in cases:
        text, outcome = case[0], case[1]
        r = c.valuta(task, text, gold)
        if r["esito"] != outcome or (len(case) > 2 and r["motivo"] != case[2]):
            bad.append((text, r["esito"], r["motivo"], r["estratta"]))
    check(f"{task}, {label}: {len(cases)} casi", not bad, bad)


def test_quadrant():
    expect("quadrant", "second", [
        ("second", "corretto"), ("Second.", "corretto"), ("The point is in the second quadrant.", "corretto"),
        ("2nd", "corretto"), ("Quadrant II", "corretto"), ("II", "corretto"), ("quadrant 2", "corretto"),
        ("2", "corretto"), ("<think>x < 0, y > 0</think>second", "corretto"), ("\\boxed{second}", "corretto"),
        ("**second**", "corretto"), ("second quadrant (II)", "corretto"),
        ("I think it's the second", "corretto"),  # "I" pronome: conta solo accanto a "quadrant" o da solo
    ], "forme equivalenti")
    expect("quadrant", "fourth", [("IV", "corretto"), ("4th", "corretto"), ("Quadrant IV.", "corretto")],
           "quarto quadrante")
    expect("quadrant", "second", [
        ("first", "errato", "diversa"), ("first or second", "errato", "contraddittoria"),
        ("second, not third", "errato", "contraddittoria"), ("secondo", "non determinato", "non riconosciuta"),
        ("", "non determinato", "non riconosciuta"), ("(-4, 6)", "non determinato", "non riconosciuta"),
        (None, "errore tecnico"),
    ], "negativi")


def test_coords():
    expect("coords", "(-4, -6)", [
        ("(-4, -6)", "corretto"), ("(−4, −6)", "corretto"), ("(–4, –6)", "corretto"),
        ("-4, -6", "corretto"), ("( -4 ,-6 )", "corretto"), ("x = -4, y = -6", "corretto"),
        ("y = -6, x = -4", "corretto"), ("The coordinates of G are (-4, -6).", "corretto"),
        ("\\boxed{(-4,-6)}", "corretto"), ("<think></think>(−4, −6)", "corretto"),
    ], "forme equivalenti e meno Unicode")
    expect("coords", "(-4, -6)", [
        ("(-6, -4)", "errato", "coordinate invertite"), ("(4, 6)", "errato", "diversa"),
        ("(-4, -6) or (-6, -4)", "errato", "contraddittoria"), ("(-4.0, -6.0)", "non determinato", "decimali"),
        ("-4", "non determinato", "non riconosciuta"), ("G", "non determinato", "non riconosciuta"),
    ], "negativi")
    expect("coords", "(5, -4)", [("(5, −4)", "corretto"), ("(-4, 5)", "errato", "coordinate invertite")],
           "coordinata positiva e negativa")


def test_intersections():
    expect("intersections", "2", [
        ("2", "corretto"), ("two", "corretto"), ("Two.", "corretto"), ("twice", "corretto"),
        ("They intersect twice.", "corretto"), ("The two graphs intersect 2 times", "corretto"),
        ("\\boxed{2}", "corretto"),
    ], "due incroci")
    expect("intersections", "1", [("once", "corretto"), ("one", "corretto"), ("1", "corretto"),
                                  ("The two curves intersect once.", "corretto")], "un incrocio")
    expect("intersections", "0", [("0", "corretto"), ("zero", "corretto"), ("none", "corretto"),
                                  ("They have no intersections", "corretto"), ("no intersection points", "corretto")],
           "nessun incrocio")
    expect("intersections", "2", [
        ("3", "errato", "diversa"), ("1 or 2", "errato", "contraddittoria"), ("two or three", "errato", "contraddittoria"),
        ("2.0", "non determinato", "decimali"), ("many", "non determinato", "non riconosciuta"),
    ], "negativi")


def test_gold_and_extraction():
    check("gold leggibili", c.valore_atteso("quadrant", "first") == 1 and c.valore_atteso("coords", "(-4, -6)") == (-4, -6)
          and c.valore_atteso("intersections", "2") == 2)
    try:
        c.valore_atteso("coords", "first")
        check("gold illeggibile rifiutato", False)
    except ValueError:
        check("gold illeggibile rifiutato", True)
    check("estrazione: ultimo boxed, dopo </think>, prima riga, punteggiatura finale",
          c.estrai("<think>a\nb</think>\n\n second. \nextra") == "second"
          and c.estrai("x \\boxed{\\text{(1, 2)}} y \\boxed{(3, 4)}") == "(3, 4)"
          and c.estrai("`(1, 2)`") == "(1, 2)")


def rows_for(task: str, outcomes: list[tuple[str, str]]) -> list[dict]:
    out = []
    for i, (oa, ob) in enumerate(outcomes):
        for v, o in (("a", oa), ("b", ob)):
            out.append({"coppia": f"p{i}", "compito": task, "variante": v, "esito": o, "valore": f"{v}{o}", "motivo": ""})
    return out


def test_pair_metrics():
    rows = rows_for("quadrant", [("corretto", "corretto"), ("corretto", "errato"), ("corretto", "corretto")])
    m = c.metriche_coppie(rows)["quadrant"]
    lo, hi = m["ic95"]
    check("metrica: coppie con entrambe le risposte corrette", m["coppie"] == 3 and m["coppie_corrette"] == 2
          and abs(m["quota"] - 2 / 3) < 1e-12 and lo < 2 / 3 < hi and 0 <= lo and hi <= 1, m)
    check("metrica: accuratezza per variante", m["accuratezza_variante"] == {"a": 1.0, "b": 2 / 3})
    m10 = c.metriche_coppie(rows_for("coords", [("corretto", "corretto")] * 10))["coords"]
    check("metrica: 10 su 10, limite inferiore esatto (1/40)^(1/10)", m10["ic95"][1] == 1.0
          and abs(m10["ic95"][0] - (1 / 40) ** 0.1) < 1e-9, m10["ic95"])
    incomplete = rows_for("intersections", [("corretto", "corretto")])[:1]
    mi = c.metriche_coppie(incomplete)["intersections"]
    check("metrica: coppia incompleta contata come sbagliata", mi["coppie_corrette"] == 0 and mi["incomplete"] == 1)
    try:
        c.metriche_coppie(rows + rows[:1])
        check("metrica: variante ripetuta rifiutata", False)
    except ValueError:
        check("metrica: variante ripetuta rifiutata", True)


def test_neutral():
    im = c.immagine_neutra(608, 480)
    check("immagine neutra: stessa dimensione, tutta bianca", im.size == (608, 480) and im.getextrema() == ((255, 255),) * 3)


if __name__ == "__main__":
    test_quadrant()
    test_coords()
    test_intersections()
    test_gold_and_extraction()
    test_pair_metrics()
    test_neutral()
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
