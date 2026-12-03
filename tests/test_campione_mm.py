#!/usr/bin/env python3
"""Test del campione multimodale (scheda §16): regola delle formule, correttore, generatori e coppie, flussi assegnati
agli split prima della resa, resa con i controlli di una istanza per famiglia. Senza tokenizer né pannello."""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from limite_vl import mm_campione as M  # noqa: E402
from limite_vl import mm_correttore as K  # noqa: E402
from limite_vl import mm_formule as F  # noqa: E402
from limite_vl import mm_grafici as G  # noqa: E402
from limite_vl import mm_pagine as P  # noqa: E402

FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else f"  ({detail})"))
    if not cond:
        FAILS.append(name)


def test_formule() -> None:
    uguali = [("x^2", "x^{2}"), (r"\frac12", r"\frac{1}{2}"), (r"\dfrac{a}{b}", r"\frac{a}{b}"), ("x_i^2", "x^2_i"),
              (r"a\le b", r"a\leq b"), ("a−b", "a-b"), ("$x+1$", "x+1"), (r"\left(a+b\right)^2", "(a+b)^2"),
              ("{x}^{2}", "x^2"), ("x'", r"x^{\prime}"), (r"2\times 3", "2×3"), (r"a \neq 0", r"a\not=0"),
              (r"\mathrm{sin}x", r"\sin x"), ("x²", "x^2"), (r"x\,+\,1", "x+1"), (r"\mathit{x}", "x"),
              (r"\mathrm{2}", "2"), (r"\[x\]", "x"), (r"{[a]}", "[a]")]
    diverse = [("x+x", "2x"), ("2x", r"2\cdot x"), ("x^{21}", "x^21"), (r"\frac{a}{bc}", r"\frac{ab}{c}"),
               ("x", r"\mathrm{x}"), ("sin x", r"\sin x"), ("x^2", "x_2"), ("a-b", "a+b"),
               (r"\frac{1}{2}", r"\frac{2}{1}"), ("x^{2}y", "x^{2y}"), ("2x", "2*x"), (r"a\leq b", "a<b")]
    for a, b in uguali:
        check(f"formule: {a!r} = {b!r}", F.stessa_scrittura(a, b))
    for a, b in diverse:
        check(f"formule: {a!r} ≠ {b!r}", not F.stessa_scrittura(a, b))
    for bad in ("x^", "{x", "x}", "x^2^3", "x_1_2", r"\frac{1}", "", "x^2'"):
        check(f"formule: {bad!r} non analizzabile", F.prova_analisi(bad) is None)
    rng = random.Random(5)
    giri = 0
    for compito, strati in (("formule/trascrizione", F.STRATI_TRASCRIZIONE), ("formule/dettaglio", F.STRATI_DETTAGLIO)):
        for st in strati:
            for _ in range(60):
                c = F.candidato(rng, compito, st)
                if c is None:
                    continue
                v = c["varianti"][0]
                seq = F.analizza(v["record"]["latex"])
                giri += F.scrivi(seq) == v["record"]["latex"] and F.stessa_scrittura(v["record"]["sorgente_mathtext"],
                                                                                    v["record"]["latex"])
                if compito == "formule/dettaglio":
                    ric = F.risposta_dettaglio(seq, v["record"]["dettaglio"], v["record"]["lettera"])
                    check(f"formule: dettaglio ricalcolato {v['record']['latex']}", ric == v["gold"], str(ric))
    check("formule: scrittura canonica stabile e sorgente con la stessa scrittura", giri > 300, str(giri))
    for tipo in F.COPPIE:
        n = 0
        for _ in range(40):
            c = F.candidato_coppia(rng, tipo)
            if c is None:
                continue
            n += 1
            a, b = c["varianti"]
            check(f"formule: coppia {tipo} con gold diversi", not F.stessa_scrittura(a["gold"], b["gold"])
                  and a["domanda"] == b["domanda"])
        check(f"formule: coppie {tipo} generate", n >= 10, str(n))


def test_correttore() -> None:
    for t, r, g, o, c, e in K.CASI_CONDIVISI:
        got = K.valuta(t, r, g, o, c)["esito"]
        check(f"correttore: {t} {r!r} -> {e}", got == e, got)
    check("correttore: x+x non vale 2x", K.valuta("formula", "x+x=4", "2x=4")["esito"] == "errato")
    check("correttore: risposta dopo </think>", K.valuta("numero", "<think>30?</think>40", "40")["esito"] == "corretto")
    check("correttore: formula in \\boxed", K.valuta("formula", r"so \boxed{x^{2}}", "x^2")["esito"] == "corretto")


def test_generatori() -> None:
    rng = random.Random(9)
    for mod, compiti in ((G, G.COMPITI), (P, P.COMPITI)):
        for compito in compiti:
            n = 0
            for _ in range(60):
                c = mod.candidato(rng, compito)
                if c is None:
                    continue
                n += 1
                v = c["varianti"][0]
                check(f"{compito}: gold ricalcolato", mod.ricalcola(v["record"], v, compito) == v["gold"])
            check(f"{compito}: candidati generati", n >= 8, str(n))
        for tipo in mod.COPPIE:
            n = 0
            for _ in range(60):
                c = mod.candidato_coppia(rng, tipo)
                if c is None:
                    continue
                n += 1
                a, b = c["varianti"]
                check(f"{tipo}: stessa domanda, gold diversi", a["domanda"] == b["domanda"] and a["gold"] != b["gold"])
            check(f"{tipo}: coppie generate", n >= 10, str(n))
    rec = P.record_tabella(random.Random(3))
    while rec["titolo"] != "League table":
        rec = P.record_tabella(rng)
    check("pagine: classifica coerente", all(len(r["celle"]) == len(rec["colonne"]) for r in rec["righe"])
          and not P.coerenza(rec))
    piena = {"tipo": "tabella", "titolo": "League table", "colonne": ["Played", "Won", "Drawn", "Lost", "Points"],
             "righe": [{"etichetta": "Team A", "celle": P._classifica(random.Random(1))}]}
    rotta = P._copia(piena)
    rotta["righe"][0]["celle"] = [str(int(x) + 1) for x in rotta["righe"][0]["celle"]]
    check("pagine: classifica incoerente riconosciuta", not P.coerenza(piena) and len(P.coerenza(rotta)) == 1)
    parziale = {"tipo": "tabella", "titolo": "League table", "colonne": ["Drawn", "Lost", "Points"],
                "righe": [{"etichetta": "Team C", "celle": ["9", "12", "12"]}]}
    impossibile = P._copia(parziale)
    impossibile["righe"][0]["celle"][0] = "5"
    check("pagine: punti − pari non multiplo di 3 riconosciuto senza la colonna delle vinte",
          not P.coerenza(parziale) and bool(P.coerenza(impossibile)))
    documenti = [P.record_documento(random.Random(k)) for k in range(400)]
    check("pagine: 400 documenti coerenti", not [P.coerenza(d) for d in documenti if P.coerenza(d)])
    con_termini = [d for d in documenti if {"Date", "Due date", "Payment terms"} <= {c["nome"] for c in d["campi"]}]
    check("pagine: scadenza uguale a data + termini in qualche documento", len(con_termini) >= 5, str(len(con_termini)))
    doc = next(d for d in documenti if {"Arrival", "Departure"} <= {c["nome"] for c in d["campi"]})
    rotto = P._copia(doc)
    arr = next(c for c in rotto["campi"] if c["nome"] == "Arrival")
    par = next(c for c in rotto["campi"] if c["nome"] == "Departure")
    arr["valore"], par["valore"] = par["valore"], arr["valore"]
    check("pagine: partenza prima dell'arrivo riconosciuta", bool(P.coerenza(rotto)))
    rng = random.Random(21)
    for tipo in P.COPPIE:
        varianti = [c for c in (P.candidato_coppia(rng, tipo) for _ in range(150)) if c]
        check(f"{tipo}: varianti coerenti", varianti and not [v for c in varianti for v in c["varianti"]
                                                               if P.coerenza(v["record"])], str(len(varianti)))
        if tipo == "cella-valore":
            check("cella-valore: mai nella classifica",
                  not [c for c in varianti if c["varianti"][0]["record"]["titolo"] == "League table"])
        if tipo == "campo-valore":
            check("campo-valore: mai in una data o nei termini",
                  not [c for c in varianti if c["varianti"][0]["dettaglio"]["campo"] in P.CAMPI_DATA + ("Payment terms",)])
        if tipo == "etichette-scambiate":
            scambiati = [{x["nome"] for x in c["varianti"][0]["record"]["campi"]} for c in varianti]
            check("etichette-scambiate: solo nomi di campi con un codice",
                  all(c["modifica"].count("«") == 2 and all(n in P.CAMPI_CODICE for n in c["modifica"].split("«")[1:]
                      for n in [n.split("»")[0]]) for c in varianti) and bool(scambiati))


def test_flussi() -> None:
    cand, conti = M.flussi(7)
    cand2, _ = M.flussi(7)
    cand3, _ = M.flussi(8)
    a, a2, a3 = M.assegnazione_json(cand), M.assegnazione_json(cand2), M.assegnazione_json(cand3)
    check("flussi: stessa assegnazione con lo stesso seme", a == a2)
    check("flussi: assegnazione diversa con un altro seme", a != a3)
    for fam in M.MODULI:
        tr = {k for c in cand if c["famiglia"] == fam and c["split"] == "addestramento" for k in c["chiavi"]}
        sv = {k for c in cand if c["famiglia"] == fam and c["split"] == "sviluppo" for k in c["chiavi"]}
        check(f"flussi: {fam} senza chiavi comuni fra gli split", not (tr & sv))
        nuovi = {c["stile"]["id"] for c in cand if c["famiglia"] == fam and c["condizione"] == "sviluppo-stile-nuovo"}
        noti = {c["stile"]["id"] for c in cand if c["famiglia"] == fam and c["condizione"] != "sviluppo-stile-nuovo"}
        check(f"flussi: {fam} stile nuovo solo nello sviluppo", nuovi and not (nuovi & noti), f"{nuovi} {noti}")
    attesi = sum(M.RISERVA * q for c in M.PIANO for q in c.quote)
    check("flussi: riserva completa", len(cand) == attesi, f"{len(cand)} invece di {attesi}")
    previsti = {f: M.esempi_previsti(f) for f in M.MODULI}
    check("piano: 40 + 12 + 8 esempi per famiglia", all(p == {"addestramento": 40, "sviluppo-stili-noti": 12,
                                                              "sviluppo-stile-nuovo": 8} for p in previsti.values()),
          str(previsti))


def test_resa() -> None:
    cand, _ = M.flussi(11)
    visti = set()
    for c in cand:
        chiave = (c["famiglia"], c["genere"])
        if chiave in visti:
            continue
        esito = M.rendi_e_controlla(c)
        if not esito["ok"]:
            continue
        visti.add(chiave)
        nomi = {x["nome"] for cs in esito["controlli"] for x in cs}
        check(f"resa: {c['famiglia']} {c['genere']} conforme", esito["ok"], "; ".join(esito["motivi"]))
        check(f"resa: {c['famiglia']} {c['genere']} con i controlli comuni", "comune/cifre_e_maiuscole_almeno_10px" in nomi
              and "comune/gold_accettato_dalla_regola" in nomi)
        if c["genere"] == "coppia":
            check(f"resa: {c['famiglia']} coppia con la modifica visibile", esito["differenza"]["pixel_diversi"] > 0)
    check("resa: una istanza singola e una coppia conformi per famiglia", len(visti) == 6, str(sorted(visti)))


def test_layout_testo() -> None:
    from PIL import ImageFont

    from limite_vl import mm_comune as C

    pagina = P._Pagina(P.parametri_stile(random.Random(0), "sans/griglia"))
    base = ImageFont.Layout.BASIC
    check("layout: pagine col layout di base di Pillow", pagina.font("reg", 16.0).layout_engine == base)
    check("layout: altezze dei glifi col layout di base", C._font_pil(pagina.path["reg"], 16.0).layout_engine == base)


if __name__ == "__main__":
    test_layout_testo()
    test_formule()
    test_correttore()
    test_generatori()
    test_flussi()
    test_resa()
    print(f"\n{len(FAILS)} controlli falliti" if FAILS else "\ntutti i controlli superati")
    sys.exit(1 if FAILS else 0)
