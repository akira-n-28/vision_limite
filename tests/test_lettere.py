#!/usr/bin/env python3
"""Test CPU delle coppie con le lettere scambiate (limite_vl.lettere) e della loro generazione
(scripts/f1_continuazione.py), col generatore v4 e il disegno vero (matplotlib), senza dati del cluster. Controlla:
- candidate: stessa domanda, risposte diverse, gold ricalcolati uguali alle risposte del generatore, stessa istanza,
  contratto senza problemi; celle di bilanciamento;
- contratto: un punto spostato, tre lettere permutate, una domanda su lettere non scambiate, uno stile diverso, una
  risposta uguale sono rifiutati;
- generazione di poche coppie per compito e insieme con la verifica completa (disegno, checker, pixel, legame
  lettera-marcatore, correttore), celle a rotazione, istanze mai ripetute, nessuna istanza esclusa;
- regole senza immagine: nessuna coppia risolta; allocazione proporzionale con i resti maggiori.
Importa matplotlib: in un job CPU o sul portatile."""
from __future__ import annotations

import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import f1_continuazione as prep  # noqa: E402
from limite_vl import lettere, pilota1, synth  # noqa: E402

FAILS: list[str] = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


def test_candidate():
    n, bad = 0, []
    for task in lettere.TASKS:
        for k in range(12):
            for cand in lettere.candidates(task, f"prova-lettere-{task}-{k}"):
                n += 1
                a, b = cand["a"], cand["b"]
                L, M = cand["lettere"]
                probs = lettere.contratto(task, a, b, cand["q"], cand["answer_a"], cand["answer_b"], b"x", b"y")
                ok = (cand["answer_a"] != cand["answer_b"] and not probs
                      and pilota1.instance_digest(a) == pilota1.instance_digest(b)
                      and lettere.risposta_generatore(a, task, cand["q"]) == cand["answer_a"]
                      and lettere.risposta_generatore(b, task, cand["q"]) == cand["answer_b"]
                      and cand["q"] == lettere.domanda(task, L, M) and a["line"] is None)
                if not ok:
                    bad.append((task, k, probs))
    check("candidate: stessa domanda, risposte diverse, gold = generatore, stessa istanza, contratto senza problemi",
          n > 50 and not bad, f"{n} candidate, problemi {bad[:3]}")
    check("celle: 12 transizioni per quadrant, 2 risposte per pair_lr e pair_ud",
          len(lettere.CELLS["quadrant"]) == 12 and len(set(lettere.CELLS["quadrant"])) == 12
          and all(len(lettere.CELLS[t]) == 2 for t in ("pair_lr", "pair_ud")))


def test_contratto_negativi():
    cand = next(lettere.candidates("pair_lr", "prova-lettere-neg-0"))
    a, b, q = cand["a"], cand["b"], cand["q"]
    i, j = cand["punti"]
    moved = deepcopy(b)
    moved["points"][i]["x"] += 1
    others = [k for k in range(len(a["points"])) if k not in (i, j)]
    tre = deepcopy(b)
    if others:
        k = others[0]
        tre["points"][i]["label"], tre["points"][k]["label"] = tre["points"][k]["label"], tre["points"][i]["label"]
    style = deepcopy(b)
    style["font_family"] = "DejaVu Serif" if a["font_family"] != "DejaVu Serif" else "DejaVu Sans"
    other_q = None
    if others:
        L3 = a["points"][others[0]]["label"]
        other_q = lettere.domanda("pair_lr", L3, cand["lettere"][1])
    casi = {"punto spostato": (a, moved, q), "tre lettere permutate": (a, tre, q) if others else None,
            "stile diverso": (a, style, q), "domanda su una lettera non scambiata": (a, b, other_q) if other_q else None}
    for nome, c in casi.items():
        if c is None:
            continue
        probs = lettere.contratto("pair_lr", c[0], c[1], c[2], cand["answer_a"], cand["answer_b"], b"x", b"y")
        check(f"contratto: {nome} rifiutato", bool(probs), probs)
    check("contratto: risposte uguali o immagini uguali rifiutate",
          bool(lettere.contratto("pair_lr", a, b, q, "left", "left", b"x", b"y"))
          and bool(lettere.contratto("pair_lr", a, b, q, cand["answer_a"], cand["answer_b"], b"x", b"x")))


def test_generazione() -> list[dict]:
    args = SimpleNamespace(coppie_sviluppo=2, coppie_addestramento=4, versione=synth.GENERATOR_VERSION, max_chiavi=200)
    first, _, _, _ = prep.genera(args, {}, log=lambda s: None)
    escludere = next(p for p in first if p["insieme"] == "sviluppo" and p["compito"] == "quadrant")
    excluded = {"finta": {escludere["istanza_sha256"]}}  # la prima coppia scelta senza esclusioni non è più ammessa
    records, pngs, stats, fonts = prep.genera(args, excluded, log=lambda s: None)
    by = Counter((p["insieme"], p["compito"]) for p in records)
    check("generazione: coppie richieste per insieme e compito, senza carenze",
          all(by[(s, t)] == (2 if s == "sviluppo" else 4) for s in prep.SPLITS for t in lettere.TASKS)
          and not any(v for d in stats["carenze"].values() for v in d.values()), dict(by))
    checks = prep.controlli_coppie(records)
    check("generazione: controlli delle coppie superati (domanda, immagini, risposte, checker, pixel, contratto, istanza)",
          checks["ok"], checks["problemi"])
    inst = [p["istanza_sha256"] for p in records]
    check("generazione: istanze mai ripetute, l'istanza esclusa non compare, scarto registrato",
          len(set(inst)) == len(inst) and not set(inst) & excluded["finta"]
          and stats["scarti"]["sviluppo"]["quadrant"].get("istanza in finta", 0) >= 1, stats["scarti"]["sviluppo"]["quadrant"])
    cells_ok = all([tuple(p["cella"]) for p in records if p["insieme"] == s and p["compito"] == t]
                   == [lettere.CELLS[t][j % len(lettere.CELLS[t])] for j in range(by[(s, t)])]
                   for s in prep.SPLITS for t in lettere.TASKS)
    check("generazione: celle a rotazione nell'ordine", cells_ok)
    check("generazione: PNG nativi delle due varianti, membro <scena>.png",
          all(v["scena"] in pngs and v["png"]["membro"] == f"{v['scena']}.png" for p in records for v in p["varianti"]))
    check("generazione: legame di ogni lettera col proprio marcatore in tutte le immagini",
          all(v["pixel"]["ok_legame"] for p in records for v in p["varianti"]))
    rows = prep.righe_lettere(records)
    check("righe del mix: solo addestramento, compiti F1, opzioni con il gold",
          len(rows) == 2 * 4 * 3 and all(r["origine"] == "lettere-1" and r["compito"].startswith("coord/")
                                         and r["risposta"] in r["opzioni"] for r in rows))
    rules = prep.regole_banali(records)
    check("regola sul solo testo (risposta più frequente per lettera chiesta): nessuna coppia di sviluppo risolta",
          all(r["per_lettera"]["coppie"] == 0 for r in rules.values()), rules)
    return records


def test_allocazione():
    counts = Counter({"a": 714, "b": 2398, "c": 1101, "d": 3507})
    alloc = prep.allocazione(counts, 3200)
    n = sum(counts.values())
    check("allocazione: somma esatta, scarto da ciascuna quota sotto 1, deterministica",
          sum(alloc.values()) == 3200 and all(abs(alloc[t] - 3200 * c / n) < 1 for t, c in counts.items())
          and prep.allocazione(counts, 3200) == alloc, alloc)


if __name__ == "__main__":
    test_candidate()
    test_contratto_negativi()
    test_generazione()
    test_allocazione()
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
