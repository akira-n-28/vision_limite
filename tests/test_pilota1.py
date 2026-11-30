#!/usr/bin/env python3
"""Test delle coppie del primo pilota (limite_vl.pilota1) e dei controlli di scripts/pilota1_sviluppo.py.

Senza matplotlib: istanze, candidate e contratto (casi positivi e negativi), raggiungibilità delle celle di bilanciamento,
incroci delle spezzate su casi costruiti, quadrante dai pixel su un layout costruito. Con matplotlib (test_rendered):
sulle prime candidate di ogni compito, checker, controlli indipendenti e file di font registrati dal disegno. La parte
che disegna va in un job (o sul portatile), mai sul frontend."""
from __future__ import annotations

import math
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from limite_vl import pilota1, synth, synth_check  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILS.append(name)


def first(task: str, start: int = 0, n: int = 400):
    for i in range(start, start + n):
        for cand in pilota1.candidates(task, f"pilota1-prova-{task}-{i:05d}"):
            return cand
    return None


def test_instance():
    s = synth.make_spec("pilota1-prova-istanza", "coord")
    t = deepcopy(s)
    for p in t["points"]:
        p["label"] = p["label"].lower()
    t.update(ticks=not s["ticks"], line=None, font_family="X", lw=9, width=1, height=1)
    check("istanza coord: senza lettere, tacche, retta e stile", pilota1.instance(s) == pilota1.instance(t))
    t["points"][0]["x"] += 1
    check("istanza coord: cambia con le coordinate", pilota1.instance(s) != pilota1.instance(t))
    f = synth.make_spec("pilota1-prova-istanza-f", "function")
    g = deepcopy(f)
    g["curves"] = list(reversed(g["curves"]))
    for c in g["curves"]:
        c["name"], c["label_at"] = "z", None
    g.update(ticks=not f["ticks"])
    check("istanza function: coppia non ordinata, senza nomi, etichette e tacche", pilota1.instance(f) == pilota1.instance(g))
    g["curves"][0]["a"] = -g["curves"][0]["a"]
    check("istanza function: cambia con un coefficiente", pilota1.instance(f) != pilota1.instance(g))


def test_contract():
    for task in pilota1.TASKS:
        cand = first(task)
        check(f"{task}: esiste una candidata", cand is not None)
        if cand is None:
            continue
        a, b = cand["a"], cand["b"]
        qa_ = {"type": task, "q": cand["q"], "answer": cand["answer_a"]}
        qb = {"type": task, "q": cand["q"], "answer": cand["answer_b"]}
        check(f"{task}: contratto ok", pilota1.pair_contract(task, a, b, qa_, qb, b"a", b"b") == [],
              pilota1.pair_contract(task, a, b, qa_, qb, b"a", b"b"))
        check(f"{task}: stessa risposta rifiutata", pilota1.pair_contract(task, a, b, qa_, qa_, b"a", b"b") != [])
        check(f"{task}: stessa immagine rifiutata", pilota1.pair_contract(task, a, b, qa_, qb, b"a", b"a") != [])
        other = dict(qb, q=cand["q"] + " ")
        check(f"{task}: domanda diversa rifiutata", pilota1.pair_contract(task, a, b, qa_, other, b"a", b"b") != [])
        bad = deepcopy(b)
        if task == "intersections":  # h di una parabola, o a di una retta raddoppiato: cambi non previsti
            c = bad["curves"][0]
            if c["kind"] == "parabola":
                c["h"] += 1
            else:
                c["a"] *= 2
        else:
            i = next(j for j, (p, q) in enumerate(zip(a["points"], bad["points"])) if p != q)
            axis = cand["change"]["coordinata"]
            bad["points"][i][axis] = a["points"][i][axis] + 2 * (cand["change"]["a"] - cand["change"]["da"])
        check(f"{task}: cambio diverso da quello previsto rifiutato",
              pilota1.pair_contract(task, a, bad, qa_, qb, b"a", b"b") != [])
        twice = deepcopy(b)
        if task == "intersections":
            twice["curves"][1]["a"] = -twice["curves"][1]["a"]
        else:
            j = next(j for j, (p, q) in enumerate(zip(a["points"], b["points"])) if p == q)
            twice["points"][j]["x"] = -twice["points"][j]["x"]
        check(f"{task}: due dettagli cambiati rifiutati", pilota1.pair_contract(task, a, twice, qa_, qb, b"a", b"b") != [])
        if task == "quadrant" and "--senza-disegno" not in sys.argv:  # synth_candidate importa Pillow
            from synth_candidate import pair_contract as historical

            meta = {v: {"spec": s, "pair": {"id": "x", "variant": v, "q": cand["q"], "type": task, "options": None,
                                            "answer": cand[f"answer_{v}"]}} for v, s in (("a", a), ("b", b))}
            check("quadrant: anche il contratto storico è ok", historical(meta["a"], meta["b"], b"a", b"b") == [])


def test_cells():
    for task in pilota1.TASKS:
        cells: Counter = Counter()
        for i in range(3000):
            for cand in pilota1.candidates(task, f"pilota1-prova-celle-{task}-{i:05d}"):
                cells[(cand["cell"], cand["R"]) if task == "coords" else cand["cell"]] += 1
        want = [(c, r) for c in pilota1.CELLS[task] for r in pilota1.COORD_RADII] if task == "coords" else pilota1.CELLS[task]
        missing = [c for c in want if not cells[c]]
        check(f"{task}: tutte le celle raggiungibili in 3000 chiavi", not missing, f"mancano {missing}; {dict(cells)}")


def test_crossings():
    xs = [float(x) for x in range(11)]
    line = [x - 5 for x in xs]
    flat = [0.5] * 11
    n, at, why = pilota1.polyline_crossings(xs, line, xs, flat)
    check("spezzate: un incrocio fra due vertici", n == 1 and abs(at[0] - 5.5) < 1e-9, (n, at, why))
    hole = list(line)
    hole[5] = hole[6] = float("nan")
    check("spezzate: un incrocio in un buco del disegno non si conta", pilota1.polyline_crossings(xs, hole, xs, flat)[0] == 0)
    para = [(x - 5) ** 2 for x in xs]
    check("spezzate: parabola e retta, due incroci", pilota1.polyline_crossings(xs, para, xs, [4.5] * 11)[0] == 2)
    check("spezzate: contatto in un vertice non deciso", pilota1.polyline_crossings(xs, line, xs, [0.0] * 11)[0] is None)
    check("spezzate: x diversi rifiutati", pilota1.polyline_crossings(xs, line, [x + 0.1 for x in xs], flat)[0] is None)
    t = {"x0": 0.0, "y0": 0.0, "ux": 10.0, "uy": -10.0}
    gap = pilota1.min_gap_px(xs, [0.0] * 11, [1.0] * 11, t)
    check("pixel: distanza fra due orizzontali a 1 unità = 10 px", gap is not None and abs(gap - 10) < 1e-9, gap)
    steep = pilota1.min_gap_px([0.0, 1.0], [0.0, 3.0], [0.3, 3.3], t)  # stessa pendenza 3, scarto verticale 0.3
    check("pixel: con pendenza 3 lo scarto verticale di 0.3 unità è ~0.95 px", steep is not None
          and abs(steep - 3 / math.sqrt(10)) < 1e-9, steep)
    ang = pilota1.crossing_angles_px([0.0, 1.0, 2.0], [-1.05, -0.05, 0.95], [1.05, 0.05, -0.95], t)
    check("pixel: due diagonali opposte si incrociano a 90 gradi", len(ang) == 1 and abs(ang[0] - 90) < 1e-9, ang)


def test_quadrant_pixels():
    layout = {"transform": {"x0": 100.0, "y0": 100.0, "ux": 10.0, "uy": -10.0},
              "items": [{"gid": "point:L", "kind": "marker", "bbox": [126, 66, 134, 74]},
                        {"gid": "point:M", "kind": "marker", "bbox": [66, 126, 74, 134]},
                        {"gid": "point:N", "kind": "marker", "bbox": [98, 26, 106, 34]}]}
    check("pixel: primo quadrante", pilota1.quadrant_from_pixels(layout, "L")[0] == "first")
    check("pixel: terzo quadrante", pilota1.quadrant_from_pixels(layout, "M")[0] == "third")
    check("pixel: a meno di SIDE dall'asse non si decide", pilota1.quadrant_from_pixels(layout, "N")[0] is None)
    check("pixel: marcatore assente", pilota1.quadrant_from_pixels(layout, "Z")[0] is None)


def test_rendered():
    import pilota1_sviluppo as job

    for task in pilota1.TASKS:
        verified, discord, fonts, n = 0, [], set(), 0
        for i in range(60):
            for cand in pilota1.candidates(task, f"pilota1-prova-disegno-{task}-{i:05d}"):
                for v in ("a", "b"):
                    q = {"type": task, "q": cand["q"], "answer": cand[f"answer_{v}"]}
                    png, layout, used, lines = job.draw(cand[v])
                    sample = synth_check.check_sample({"spec": cand[v], "pair": q}, layout)
                    extra = job.independent(task, q, layout, lines)
                    verified += sample["verified"]
                    if sample["verified"] and not extra["ok"]:  # sulle varianti verificate deve concordare
                        discord.append((cand[v]["key"], v, extra))
                    fonts.update(p[0] for p in used)
                    n += 1
                break
            if n >= 6:
                break
        check(f"{task}: disegno, checker e controllo indipendente", n >= 6 and verified >= n - 1 and not discord,
              f"{verified}/{n} verificate; discordi {discord}")
        names = {Path(p).name for p in fonts}
        check(f"{task}: font registrati, solo DejaVu", bool(names) and all(x.startswith("DejaVu") for x in names), names)


if __name__ == "__main__":
    test_instance()
    test_contract()
    test_cells()
    test_crossings()
    test_quadrant_pixels()
    if "--senza-disegno" not in sys.argv:
        test_rendered()
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
