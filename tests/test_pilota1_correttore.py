#!/usr/bin/env python3
"""Collaudo del correttore deterministico del pilota 1 (limite_vl.pilota1_correttore), con casi positivi e negativi
fissati prima di vedere gli esiti dei modelli:
- forme equivalenti già accettate (quadranti, segno meno Unicode, coordinate, conteggi in cifre e parole);
- risposte canoniche del generatore, su tutti i valori possibili;
- regressioni del 2026-11-30: risposta finale isolata prima di \\boxed{} (`<think>\\boxed{1}</think>2` → 2), ragionamento
  non chiuso, conteggio negativo, alternative escluse contro risposte in conflitto, coordinate ambigue;
- regressioni del 2026-12-01: conteggio non esatto senza credito («more than 2 intersections»), coordinata etichettata
  da sola in conflitto con la coppia («(-4, -6), but x = 1»), coi positivi «exactly 2 intersections» e
  «(-4, -6), so x = -4»;
- metrica per coppie dagli ID opachi attesi (150 e 300 coppie per compito, con chiavi e predizioni di prova): coppia
  corretta solo con entrambe le varianti, denominatore fisso, errate, non interpretabili e mancanti separate, esecuzione
  incompleta anche con una coppia intera mancante, ID duplicati o inattesi rifiutati;
- immagine neutra.
Nessun dato reale: il test riservato non si apre. Pillow serve solo all'ultimo controllo. Si esegue in un job o sul
portatile."""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from limite_vl import pilota1_correttore as c  # noqa: E402

FAILS = []
NI = "non interpretabile"
CONFLICT = c.CONFLITTO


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


# ---------------------------------------------------------------- forme già accettate (invariate)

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
    expect("quadrant", "first", [("I", "corretto"), ("Quadrant I", "corretto"), ("quadrant I.", "corretto")],
           "primo quadrante col numerale I")
    expect("quadrant", "second", [
        ("first", "errato", "diversa"), ("first or second", "errato", CONFLICT),
        ("secondo", NI, "non riconosciuta"), ("", NI, "non riconosciuta"), ("(-4, 6)", NI, "non riconosciuta"),
        (None, "mancante"),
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
        ("(-4, -6) or (-6, -4)", "errato", CONFLICT), ("(-4.0, -6.0)", NI, "decimali"),
        ("-4", NI, "non riconosciuta"), ("G", NI, "non riconosciuta"),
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
        ("3", "errato", "diversa"), ("1 or 2", "errato", CONFLICT), ("two or three", "errato", CONFLICT),
        ("2.0", NI, "decimali"), ("many", NI, "non riconosciuta"),
    ], "negativi")


# ---------------------------------------------------------------- risposte canoniche

def test_canonical():
    """Ogni risposta canonica del generatore è un gold leggibile, la stessa stringa è corretta e ogni altro valore canonico
    dello stesso compito è errato."""
    canon = {"quadrant": list(c.QUADRANTS), "intersections": [str(n) for n in range(6)],
             "coords": [f"({x}, {y})" for x in range(-9, 10) for y in range(-9, 10)]}
    bad = []
    for task, answers in canon.items():
        for gold in answers:
            if c.valuta(task, gold, gold)["esito"] != "corretto":
                bad.append((task, gold, "non corretta"))
            others = [a for a in answers if a != gold]
            for other in (others if task != "coords" else random.Random(gold).sample(others, 12)):
                if c.valuta(task, other, gold)["esito"] != "errato":
                    bad.append((task, gold, other))
    check(f"risposte canoniche: {sum(len(v) for v in canon.values())} gold corretti, altri valori errati", not bad,
          bad[:10])
    expect("coords", "(0, 3)", [("(0, 3)", "corretto"), ("(3, 0)", "errato", "coordinate invertite")], "zero nel gold")


# ---------------------------------------------------------------- regressioni del 2026-11-30

def test_final_answer():
    check("risposta finale prima di \\boxed: <think>\\boxed{1}</think>2 → 2", c.estrai("<think>\\boxed{1}</think>2") == "2",
          c.estrai("<think>\\boxed{1}</think>2"))
    expect("intersections", "2", [("<think>\\boxed{1}</think>2", "corretto")], "boxed nel ragionamento, gold 2")
    expect("intersections", "1", [("<think>\\boxed{1}</think>2", "errato", "diversa")], "boxed nel ragionamento, gold 1")
    expect("quadrant", "second", [
        ("<think>maybe \\boxed{second}</think>first", "errato", "diversa"),
        ("<think>x<0</think>The answer is \\boxed{second}.", "corretto"),
        ("<think>a</think>\n\n\\boxed{\\text{second}}", "corretto"),
    ], "boxed solo nella risposta finale")
    expect("intersections", "2", [
        ("<think>so the answer is \\boxed{2}", NI, "ragionamento non chiuso"),
        ("<think>a</think>2<think>b", NI, "ragionamento non chiuso"),
        ("\\boxed{2", NI, "\\boxed non chiuso"),
        ("<think>a</think>", NI, "non riconosciuta"),
    ], "risposta finale mancante")
    expect("coords", "(-4, -6)", [("\\boxed{\\left(-4, -6\\right)}", "corretto"), ("$(-4, -6)$", "corretto"),
                                  ("\\boxed{(\\text{-4}, -6)}", "corretto")], "LaTeX intorno alla coppia")


def test_negative_count():
    expect("intersections", "2", [
        ("-2", NI, "conteggio negativo"), ("−2", NI, "conteggio negativo"), ("\\boxed{-2}", NI, "conteggio negativo"),
        ("<think>a</think>-2", NI, "conteggio negativo"), ("They intersect -2 times", NI, "conteggio negativo"),
    ], "conteggio negativo non interpretabile")
    expect("intersections", "2", [("Intersections - 2", "corretto"), ("+2", "corretto")],
           "trattino separatore e segno più")


def test_excluded_alternatives():
    expect("quadrant", "second", [
        ("Not in the second quadrant", NI, "solo alternative escluse"),
        ("The point is not in the second quadrant.", NI, "solo alternative escluse"),
        ("neither first nor third", NI, "solo alternative escluse"),
    ], "solo esclusioni: nessun quadrante identificato")
    expect("quadrant", "third", [("Not in the second quadrant", NI, "solo alternative escluse")],
           "solo esclusioni, qualunque sia il gold")
    expect("quadrant", "second", [
        ("second quadrant, not the third", "corretto"), ("second, not third", "corretto"),
        ("It's not in the third quadrant but in the second", "corretto"),
        ("It isn't the first quadrant, it's the second.", "corretto"),
        ("the second rather than the third", "corretto"), ("Rather than the third, the second.", "corretto"),
        ("**not** the third, the second", "corretto"), ("Quadrant II, not quadrant III", "corretto"),
        ("It is not difficult to see that it is the second quadrant", "corretto"),
        ("No, it is the second quadrant", "corretto"), ("second quadrant I think", "corretto"),
    ], "alternativa esplicitamente scartata")
    expect("quadrant", "second", [
        ("second or third quadrant", "errato", CONFLICT), ("Quadrant II or III", "errato", CONFLICT),
        ("second, or maybe third", "errato", CONFLICT), ("second and third quadrants", "errato", CONFLICT),
        ("second, not second", "errato", CONFLICT),
    ], "due risposte in conflitto")
    expect("intersections", "2", [
        ("2, not 3", "corretto"), ("two, not three", "corretto"), ("They intersect twice, not three times", "corretto"),
        ("not 3 but 2", "corretto"),
        ("not 3", NI, "solo alternative escluse"), ("2 or 3", "errato", CONFLICT),
    ], "conteggi: alternativa scartata e conflitto")
    expect("intersections", "0", [("They don't intersect", "corretto"), ("They do not intersect.", "corretto"),
                                  ("The graphs never intersect", "corretto")], "nessun incrocio a parole")
    expect("intersections", "2", [("They intersect at 2 points: (1, 3) and (-2, 0)", "corretto"),
                                  ("The 2 graphs intersect twice", "corretto"),
                                  ("twice, at x = -2 and x = 1", "corretto")],
           "coordinate dei punti e «2 graphs» non sono conteggi")
    expect("coords", "(-4, -6)", [
        ("(-4, -6), not (-6, -4)", "corretto"), ("not (-6, -4) but (-4, -6)", "corretto"),
        ("x = -4, y = -6, i.e. (-4, -6)", "corretto"),
        ("not (-4, -6)", NI, "solo alternative escluse"),
    ], "coordinate: alternativa scartata")
    expect("coords", "(-4, -6)", [
        ("x=-4, y=-6 or (1, 2)", "errato", CONFLICT), ("(-4, -6) or (1, 2)", "errato", CONFLICT),
        ("x = -4, y = -6 or y = 6", "errato", CONFLICT),
    ], "coordinate ambigue: due risposte in conflitto")


def test_inexact_and_partial():
    """Regressioni del collaudo del 2026-12-01: conteggio non esatto senza credito, coordinata etichettata da sola che
    contraddice la coppia."""
    expect("intersections", "2", [
        ("more than 2 intersections", NI, "conteggio non esatto"), ("at least 2", NI, "conteggio non esatto"),
        ("fewer than two intersections", NI, "conteggio non esatto"), ("2 or more", NI, "conteggio non esatto"),
        ("about two", NI, "conteggio non esatto"), ("no more than 2", NI, "conteggio non esatto"),
        ("2+", NI, "conteggio non esatto"), ("\\boxed{\\text{at most 2}}", NI, "conteggio non esatto"),
    ], "conteggio non esatto: nessun credito")
    expect("intersections", "2", [("exactly 2 intersections", "corretto"), ("Exactly two.", "corretto"),
                                  ("The question is about the graphs: 2", "corretto")], "conteggio esatto")
    expect("intersections", "1", [("They intersect once over the interval", "corretto")],
           "«over» non davanti a un numero")
    expect("coords", "(-4, -6)", [
        ("(-4, -6), but x = 1", "errato", CONFLICT), ("(-4, -6); y = 2", "errato", CONFLICT),
        ("(-4, -6) or x = 1", "errato", CONFLICT),
    ], "coordinata etichettata in conflitto con la coppia")
    expect("coords", "(-4, -6)", [("(-4, -6), so x = -4", "corretto"), ("(-4, -6), y = -6", "corretto"),
                                  ("(-4, -6), not x = 1", "corretto")], "coordinata etichettata concorde o esclusa")
    expect("coords", "(-4, -6)", [("x = -4", NI, "non riconosciuta")], "una sola coordinata senza coppia")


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


# ---------------------------------------------------------------- metrica per coppie

def fake_key(insieme: str, seed: int = 0) -> list[dict]:
    """Chiave di prova con la forma di insiemi-1-chiave/<insieme>/chiave.jsonl: ID opachi casuali, ordine mescolato."""
    rng = random.Random(seed)
    n = c.COPPIE_ATTESE[insieme]
    gold = {"quadrant": ("first", "second"), "coords": ("(2, 3)", "(2, 5)"), "intersections": ("0", "2")}
    rows, ids = [], set()
    for task in c.TASKS:
        for j in range(n):
            for v, answer in zip("ab", gold[task]):
                while (rid := "".join(rng.choice("ACDEFHJKMN3479") for _ in range(6))) in ids:
                    pass
                ids.add(rid)
                name = f"pilota1-riservato-{task}-{j:04d}" if insieme == "riservato" else f"prova-{task}-{j:04d}"
                rows.append({"id": rid, "coppia": name, "compito": task, "variante": v,
                             "risposta": answer, "scena": f"{name}-{v}"})
    rng.shuffle(rows)
    return rows


def perfect(key: list[dict]) -> list[dict]:
    return [{"id": r["id"], "testo": r["risposta"]} for r in key]


def raises(fn) -> str | None:
    try:
        fn()
    except ValueError as exc:
        return str(exc)
    return None


def test_pair_metrics():
    for insieme in ("sviluppo", "riservato"):
        n = c.COPPIE_ATTESE[insieme]
        key = fake_key(insieme)
        attesi = c.attesi_da_chiave(key, insieme)
        escl = c.escluse_da_chiave(key, insieme)
        m = c.metriche_esecuzione(attesi, [p for p in perfect(key) if p["id"] not in escl], insieme)
        check(f"{insieme}: risposte gold → tutte le coppie attese per compito, esecuzione completa",
              m["completa"] and all(t["coppie_corrette"] == c.coppie_attese(insieme, k) and t["ic95"][1] == 1.0
                                    for k, t in m["per_compito"].items()), {k: v["coppie_corrette"] for k, v in m["per_compito"].items()})
    key = fake_key("riservato")
    escl = c.escluse_da_chiave(key, "riservato")
    attesi = c.attesi_da_chiave(key, "riservato")
    check("riservato: coppia esposta esclusa con entrambe le varianti, 299 coppie di quadrant e 300 per gli altri",
          sorted(set(escl.values())) == ["pilota1-riservato-quadrant-0000"] and len(escl) == 2
          and not set(escl) & set(attesi) and c.coppie_attese("riservato", "quadrant") == 299
          and c.coppie_attese("riservato", "coords") == 300 and c.coppie_attese("sviluppo", "quadrant") == 150, escl)
    check("riservato: predizioni sulle varianti escluse rifiutate come ID inattesi se non tolte",
          raises(lambda: c.metriche_esecuzione(attesi, perfect(key), "riservato")) is not None)
    check("riservato: chiave senza la coppia esclusa rifiutata",
          raises(lambda: c.attesi_da_chiave([r for r in key if r["coppia"] != "pilota1-riservato-quadrant-0000"],
                                            "riservato")) is not None)

    insieme, n = "sviluppo", 150
    key = fake_key(insieme, seed=1)
    attesi = c.attesi_da_chiave(key, insieme)
    by_pair = {}
    for r in key:
        by_pair.setdefault((r["compito"], r["coppia"]), {})[r["variante"]] = r
    q = sorted(k for k in by_pair if k[0] == "quadrant")
    preds = {r["id"]: r["risposta"] for r in key}
    # quadrant: 1 coppia con b errata, 1 con b non interpretabile, 1 con b mancante, 1 coppia intera mancante
    preds[by_pair[q[0]]["b"]["id"]] = "first"
    preds[by_pair[q[1]]["b"]["id"]] = "Not in the first quadrant"
    del preds[by_pair[q[2]]["b"]["id"]]
    del preds[by_pair[q[3]]["a"]["id"]]
    del preds[by_pair[q[3]]["b"]["id"]]
    m = c.metriche_esecuzione(attesi, [{"id": k, "testo": v} for k, v in preds.items()], insieme)
    mq = m["per_compito"]["quadrant"]
    check("coppia corretta solo con entrambe le varianti; denominatore fisso a 150",
          mq["coppie_corrette"] == n - 4 and mq["coppie_attese"] == n and abs(mq["quota"] - (n - 4) / n) < 1e-12, mq)
    check("errate, non interpretabili e mancanti separate",
          mq["esiti"] == {"corretto": 2 * n - 5, "errato": 1, "non interpretabile": 1, "mancante": 3}, mq["esiti"])
    check("una coppia intera mancante rende l'esecuzione incompleta e resta nel denominatore",
          not m["completa"] and m["esecuzione"] == "incompleta" and m["mancanti"] == 3 and mq["coppie_incomplete"] == 2
          and mq["coppie_senza_predizioni"] == 1 and m["predizioni"] == 6 * n - 3, (m["mancanti"], mq["coppie_incomplete"]))
    check("accuratezza per variante sulle coppie attese",
          mq["accuratezza_variante"] == {"a": (n - 1) / n, "b": (n - 4) / n}, mq["accuratezza_variante"])
    only_pair_missing = {r["id"]: r["risposta"] for r in key}
    for v in "ab":
        del only_pair_missing[by_pair[q[5]][v]["id"]]
    m2 = c.metriche_esecuzione(attesi, [{"id": k, "testo": v} for k, v in only_pair_missing.items()], insieme)
    check("manca solo una coppia intera: incompleta, 149/150",
          not m2["completa"] and m2["per_compito"]["quadrant"]["coppie_corrette"] == n - 1
          and m2["per_compito"]["coords"]["coppie_corrette"] == n, m2["per_compito"]["quadrant"]["coppie_corrette"])
    m0 = c.metriche_esecuzione(attesi, [], insieme)
    check("nessuna predizione: 0/150 per compito, tutte mancanti",
          m0["mancanti"] == 6 * n and all(t["coppie_corrette"] == 0 and t["coppie_senza_predizioni"] == n
                                          for t in m0["per_compito"].values()))
    check("risposta che cambia fra a e b",
          c.metriche_esecuzione(attesi, perfect(key), insieme)["per_compito"]["coords"]["risposta_cambia"] == 1.0)

    good = perfect(key)
    check("ID duplicato rifiutato", raises(lambda: c.metriche_esecuzione(attesi, good + good[:1], insieme)) is not None)
    check("ID inatteso rifiutato", raises(lambda: c.metriche_esecuzione(attesi, good + [{"id": "ZZZZZZ", "testo": "1"}],
                                                                        insieme)) is not None)
    check("campo della chiave nelle predizioni rifiutato",
          raises(lambda: c.metriche_esecuzione(attesi, [{**good[0], "risposta": "x"}] + good[1:], insieme)) is not None)
    check("testo non stringa rifiutato",
          raises(lambda: c.metriche_esecuzione(attesi, [{"id": good[0]["id"], "testo": None}] + good[1:], insieme))
          is not None)
    check("chiave dello sviluppo con l'insieme riservato rifiutata (150 ≠ 300)",
          raises(lambda: c.attesi_da_chiave(key, "riservato")) is not None)
    check("chiave con ID ripetuto rifiutata", raises(lambda: c.attesi_da_chiave(key + key[:1], insieme)) is not None)
    check("chiave con una coppia senza una variante rifiutata", raises(
        lambda: c.attesi_da_chiave([r for r in key if r["id"] != by_pair[q[0]]["a"]["id"]], insieme)) is not None)
    check("insieme ignoto rifiutato", raises(lambda: c.attesi_da_chiave(key, "addestramento")) is not None)
    check("una riga per ID atteso, con compito ed esito",
          len(m["per_id"]) == 6 * n and {x["esito"] for x in m["per_id"]} <= set(c.ESITI))
    flagged = {r["coppia"] for r in key if r["compito"] == "intersections"}
    flagged = set(sorted(flagged)[:5]) | {q[0][1]}
    mg = c.metriche_esecuzione(attesi, [{"id": k, "testo": v} for k, v in preds.items()], insieme,
                               sottogruppi={"segnalate": flagged})
    sg = mg["sottogruppi"]["segnalate"]
    check("sottogruppo: stessa metrica sulle coppie del gruppo, col suo denominatore, per compito",
          sg["intersections"]["coppie"] == 5 and sg["intersections"]["coppie_corrette"] == 5
          and sg["quadrant"]["coppie"] == 1 and sg["quadrant"]["coppie_corrette"] == 0
          and mg["per_compito"] == m["per_compito"], sg)
    check("sottogruppo con una coppia non attesa rifiutato", raises(lambda: c.metriche_esecuzione(
        attesi, good, insieme, sottogruppi={"x": {"inesistente"}})) is not None)
    lo, hi = c._interval(10, 10)
    check("intervallo esatto: 10 su 10, limite inferiore (1/40)^(1/10)", hi == 1.0 and abs(lo - (1 / 40) ** 0.1) < 1e-9,
          (lo, hi))


def test_neutral():
    im = c.immagine_neutra(608, 480)
    check("immagine neutra: stessa dimensione, tutta bianca", im.size == (608, 480) and im.getextrema() == ((255, 255),) * 3)


if __name__ == "__main__":
    test_quadrant()
    test_coords()
    test_intersections()
    test_canonical()
    test_final_answer()
    test_negative_count()
    test_excluded_alternatives()
    test_inexact_and_partial()
    test_gold_and_extraction()
    test_pair_metrics()
    test_neutral()
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
