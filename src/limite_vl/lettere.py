"""Coppie con le lettere scambiate per la continuazione del run F1 (decisione di Davide del 2026-12-01).

Una coppia ha la stessa geometria, gli stessi assi, lo stesso stile e lo stesso testo della domanda; nella variante b
le lettere di due punti sono scambiate, e i due punti sono scelti in modo che lo scambio cambi la risposta. Tre
compiti, dalle domande del generatore v4 sulle scene coord (synth._coord_qa):
- quadrant, "In which quadrant is point L?": L e un altro punto M stanno in quadranti diversi; in b la lettera L è sul
  punto che in a era M, quindi la risposta è il quadrante di M;
- pair_lr, "Is point L to the left or to the right of point M?": |x_L - x_M| >= 2 come nel generatore; lo scambio
  inverte la risposta;
- pair_ud, "Is point L above or below point M?": |y_L - y_M| >= 2.

**Gold.** `gold` ricalcola entrambe le risposte dalle coordinate dei punti e dall'assegnazione delle lettere, senza le
funzioni del generatore; `candidates` le confronta con quelle di synth.questions sulle due specifiche, e la verifica
della coppia (scripts/f1_continuazione.py) le confronta col disegno: checker sul layout (synth_check) e controlli dai
pixel scritti qui (`da_pixel`), che non leggono le coordinate dei marcatori.

**Bilanciamento** (`CELLS`): per quadrant le 12 transizioni ordinate fra quadranti diversi, quindi ogni quadrante è
risposta di a e di b lo stesso numero di volte; per pair_lr e pair_ud la risposta della variante a (metà left o
above). Così né l'ordine delle varianti né la lettera chiesta predicono il gold: in ogni coppia la stessa domanda, con
la stessa lettera, ha le due risposte.

**Istanza.** pilota1.instance (R e coordinate, senza lettere) è per costruzione la stessa nelle due varianti, e serve a
separare le geometrie di training da quelle di valutazione.

Solo libreria standard: il disegno resta in synth.render.
"""
from __future__ import annotations

import re
from collections.abc import Iterator
from copy import deepcopy

from limite_vl import pilota1, synth, synth_check

TASKS = ("quadrant", "pair_lr", "pair_ud")
QUADRANTS = ("first", "second", "third", "fourth")
CELLS = {
    "quadrant": [(a, b) for a in QUADRANTS for b in QUADRANTS if a != b],
    "pair_lr": [("left",), ("right",)],
    "pair_ud": [("above",), ("below",)],
}
OPZIONI = {"quadrant": list(QUADRANTS), "pair_lr": ["left", "right"], "pair_ud": ["above", "below"]}
COMPITO_F1 = {t: f"coord/{t}" for t in TASKS}  # nomi dei compiti di limite_vl.f1_mix (correttore e capacità)
MIN_SCARTO = 2  # come il generatore per pair_lr e pair_ud


def quadrante(x: float, y: float) -> str | None:
    if x == 0 or y == 0:
        return None
    return {(True, True): "first", (False, True): "second", (False, False): "third", (True, False): "fourth"}[(x > 0, y > 0)]


def domanda(task: str, L: str, M: str) -> str:
    if task == "quadrant":
        return f"In which quadrant is point {L}?"
    if task == "pair_lr":
        return f"Is point {L} to the left or to the right of point {M}?"
    if task == "pair_ud":
        return f"Is point {L} above or below point {M}?"
    raise ValueError(task)


def gold(task: str, spec: dict, L: str, M: str) -> str | None:
    """Risposta dalla sola assegnazione lettera -> coordinate della specifica; None se la domanda non è ben posta."""
    pts = {p["label"]: (p["x"], p["y"]) for p in spec["points"]}
    if L not in pts or M not in pts or L == M:
        return None
    (xl, yl), (xm, ym) = pts[L], pts[M]
    if task == "quadrant":
        return quadrante(xl, yl)
    if task == "pair_lr":
        return None if abs(xl - xm) < MIN_SCARTO else ("left" if xl < xm else "right")
    if task == "pair_ud":
        return None if abs(yl - ym) < MIN_SCARTO else ("above" if yl > ym else "below")
    raise ValueError(task)


def risposta_generatore(spec: dict, task: str, testo: str) -> str | None:
    """La risposta di synth.questions alla domanda con questo testo, oppure None se il generatore non la pone."""
    found = [q["answer"] for q in synth.questions(spec) if q["type"] == task and q["q"] == testo]
    return found[0] if len(found) == 1 else None


def scambia(spec: dict, i: int, j: int) -> dict:
    out = deepcopy(spec)
    out["points"][i]["label"], out["points"][j]["label"] = spec["points"][j]["label"], spec["points"][i]["label"]
    return out


def candidates(task: str, key: str, version: int = synth.GENERATOR_VERSION) -> Iterator[dict]:
    """Coppie candidate della scena coord di `key`, in un ordine fissato dal seme di key + "/lettere1": per ogni coppia
    ordinata di punti (L sul punto i in a, M sul punto j), b = a con le lettere di i e j scambiate. Ognuna ha a, b,
    domanda, risposte (dal ricalcolo, uguali a quelle del generatore), lettere, punti e cella; da verificare col
    disegno. Come nel pilota, la retta di a si toglie (una retta per due punti nominati cambierebbe con le lettere)."""
    if task not in TASKS:
        raise ValueError(f"compito {task!r}: atteso uno di {TASKS}")
    a = synth.make_spec(key, "coord", version)
    a["line"] = None
    rng = synth.rng_for(key + "/lettere1")
    n = len(a["points"])
    orders = [(i, j) for i in range(n) for j in range(n) if i != j]
    rng.shuffle(orders)
    for i, j in orders:
        L, M = a["points"][i]["label"], a["points"][j]["label"]
        b = scambia(a, i, j)
        q = domanda(task, L, M)
        ans_a, ans_b = gold(task, a, L, M), gold(task, b, L, M)
        if ans_a is None or ans_b is None or ans_a == ans_b:
            continue
        gen_a, gen_b = risposta_generatore(a, task, q), risposta_generatore(b, task, q)
        if (gen_a, gen_b) != (ans_a, ans_b):
            continue
        cell = (ans_a, ans_b) if task == "quadrant" else (ans_a,)
        yield {"a": a, "b": b, "q": q, "answer_a": ans_a, "answer_b": ans_b, "lettere": [L, M], "punti": [i, j],
               "cell": cell, "R": a["R"]}


def contratto(task: str, a: dict, b: dict, q: str, ans_a: str, ans_b: str, png_a: bytes | None, png_b: bytes | None) -> list[str]:
    """Problemi della coppia, con controlli scritti qui: stesso testo della domanda e compito, risposte diverse,
    immagini diverse, specifiche uguali salvo le lettere di esattamente due punti scambiate (coordinate, assi, tacche,
    stile e retta assente identici), stessa istanza, gold ricalcolati uguali alle risposte."""
    out = []
    if ans_a == ans_b:
        out.append("stessa risposta in a e b")
    if not png_a or not png_b or png_a == png_b:
        out.append("immagini uguali o mancanti")
    if a.get("family") != "coord" or b.get("family") != "coord" or a.get("line") is not None or b.get("line") is not None:
        out.append("famiglia diversa da coord o retta presente")
    rest = lambda s: {k: v for k, v in s.items() if k != "points"}  # noqa: E731
    if rest(a) != rest(b) or len(a["points"]) != len(b["points"]):
        out.append("specifiche diverse fuori dai punti")
        return out
    diff = [k for k, (p, r) in enumerate(zip(a["points"], b["points"])) if p != r]
    pos_same = all((p["x"], p["y"]) == (r["x"], r["y"]) for p, r in zip(a["points"], b["points"]))
    if len(diff) != 2 or not pos_same:
        out.append(f"punti cambiati {diff}, coordinate uguali {pos_same}")
        return out
    i, j = diff
    if (a["points"][i]["label"], a["points"][j]["label"]) != (b["points"][j]["label"], b["points"][i]["label"]):
        out.append("le lettere dei due punti non sono scambiate")
    labels = re.findall(r"point (\w+)", q)
    swapped = {a["points"][i]["label"], a["points"][j]["label"]}
    wanted = 1 if task == "quadrant" else 2
    if task not in TASKS or len(labels) != wanted or not set(labels) <= swapped or len(set(labels)) != wanted:
        out.append("la domanda non nomina le lettere scambiate")
        return out
    L = labels[0]
    M = labels[1] if task != "quadrant" else (swapped - {L}).pop()
    if (gold(task, a, L, M), gold(task, b, L, M)) != (ans_a, ans_b):
        out.append("gold ricalcolati diversi dalle risposte")
    if pilota1.instance_digest(a) != pilota1.instance_digest(b):
        out.append("istanza diversa fra a e b")
    return out


def _centro(bbox) -> tuple[float, float]:
    return (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2


def da_pixel(task: str, layout: dict, L: str, M: str) -> dict:
    """Risposta dai centri in pixel dei marcatori nel disegno (quadrant: rispetto all'origine in pixel, con lo scarto
    minimo synth_check.SIDE in unità), senza le coordinate dei marcatori; in più il legame lettera-punto: il centro del
    testo di ogni lettera è più vicino al proprio marcatore che a ogni altro."""
    marks = {it["gid"].split(":", 1)[1]: it for it in layout["items"] if it["kind"] == "marker" and it["gid"].startswith("point:")}
    texts = {it["gid"].split(":", 1)[1]: it for it in layout["items"] if it["kind"] == "text" and it["gid"].startswith("label:")}
    t = layout["transform"]
    legami = {}
    for name, it in texts.items():
        cx, cy = _centro(it["bbox"])
        dist = {m: (cx - _centro(mk["bbox"])[0]) ** 2 + (cy - _centro(mk["bbox"])[1]) ** 2 for m, mk in marks.items()}
        legami[name] = min(dist, key=dist.get) if dist else None
    legame_ok = bool(texts) and set(texts) == set(marks) and all(legami[n] == n for n in texts)
    if L not in marks or M not in marks:
        return {"risposta": None, "ok_legame": legame_ok, "motivo": "marcatore mancante"}
    if task == "quadrant":
        q, margin, why = pilota1.quadrant_from_pixels(layout, L)
        return {"metodo": "centro in pixel del marcatore rispetto all'origine in pixel", "risposta": q,
                "scarto_unita": round(margin, 3), "ok_legame": legame_ok, "motivo": why}
    (xl, yl), (xm, ym) = _centro(marks[L]["bbox"]), _centro(marks[M]["bbox"])
    if task == "pair_lr":
        d, unit = xl - xm, abs(t["ux"])
        ans = "left" if d < 0 else "right"
    else:
        d, unit = yl - ym, abs(t["uy"])  # nell'immagine l'asse y scende: sopra = y in pixel minore
        ans = "above" if d < 0 else "below"
    margin = abs(d) / unit
    if margin < synth_check.SIDE:
        return {"risposta": None, "scarto_unita": round(margin, 3), "ok_legame": legame_ok, "motivo": "punti troppo vicini"}
    return {"metodo": "centri in pixel dei due marcatori", "risposta": ans, "scarto_unita": round(margin, 3),
            "ok_legame": legame_ok, "motivo": ""}
