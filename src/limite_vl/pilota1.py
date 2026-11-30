"""Coppie del primo pilota visivo: stessa domanda, un solo dettaglio della scena cambiato, risposta aperta diversa.

Riferimento: docs/SCHEDA_PILOTA_1.md sul branch claude/pilota-1 (9888c9e), §§1-2, 5.1 e 5.3. Tre compiti:
- quadrant, "In which quadrant is point L?": nella variante b il punto chiesto è riflesso su un asse (una coordinata
  cambia segno), come nelle coppie coord di synth.counterfactual, e la retta non c'è in nessuna delle due;
- coords, "What are the coordinates of point L?", solo nelle scene con le tacche: il punto chiesto si sposta di un passo
  numerato lungo un asse e resta nello stesso quadrante, dentro gli assi, a distanza >= 2 dagli assi e dagli altri
  punti, come in synth._coord_spec; anche qui senza retta;
- intersections, "How many times do the graphs of f and g intersect in the figure?": cambia un solo coefficiente di un
  solo grafico, il segno di a oppure il termine costante (b delle rette, k delle parabole) fra i valori del generatore,
  con l'intercetta nei limiti di synth._new_curve; le etichette dei nomi si ricalcolano come in synth.counterfactual e
  possono spostarsi.

Le scene vengono da synth.make_spec e domande e risposte da synth.questions sulle due specifiche: qui non si calcola
nessuna risposta. La verifica indipendente resta limite_vl.synth_check sul layout disegnato; qui ci sono due controlli
in più, scritti senza le funzioni del generatore che producono le risposte:
- `quadrant_from_pixels`: il quadrante dal centro in pixel del marcatore rispetto all'origine in pixel, invece che dalle
  coordinate del marcatore (proposta della scheda, §2);
- `polyline_crossings`: gli incroci delle due spezzate come le ha disegnate matplotlib, contati solo sui segmenti
  disegnati da entrambe.
`pair_contract` estende il contratto di scripts/synth_candidate.py (che resta invariato e vale ancora per le coppie
storiche) allo spostamento di un passo e al termine costante. `instance` è l'istanza per compito della scheda (§5.1.2):
serve a tenere le scene di sviluppo separate dal training e dalla futura valutazione.

Solo libreria standard: il disegno resta in synth.render.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator
from copy import deepcopy

from limite_vl import synth, synth_check

TASKS = ("quadrant", "coords", "intersections")
FAMILY = {"quadrant": "coord", "coords": "coord", "intersections": "function"}
QUADRANTS = ("first", "second", "third", "fourth")
CONSTANTS = tuple(v for v in range(-4, 5) if v)  # termini costanti di synth._new_curve (b delle rette, k delle parabole)
# Celle di bilanciamento (scheda §5.3): quadrante di a e coordinata cambiata; coordinata e verso dello spostamento, con
# R; transizione fra i conteggi di a e di b.
CELLS = {
    "quadrant": [(q, axis) for q in QUADRANTS for axis in ("x", "y")],
    "coords": [(axis, sign) for axis in ("x", "y") for sign in ("+", "-")],
    "intersections": [("0", "1"), ("0", "2"), ("1", "0"), ("1", "2"), ("2", "0"), ("2", "1")],
}
COORD_RADII = (5, 6, 8)  # valori di R del generatore coord: le coppie coords li alternano


def seed_of(key: str) -> int:
    """Seme intero del generatore per la chiave, come synth.rng_for: primi 8 byte di sha256(chiave), little-endian."""
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def instance(spec: dict) -> dict:
    """Istanza per compito (scheda §5.1.2), più larga dello stato esatto della scena:
    - coord: R e coordinate dei punti, senza lettere, tacche, retta e stile;
    - function: coppia non ordinata delle formule, senza nomi, etichette, tacche e stile."""
    if spec["family"] == "coord":
        return {"family": "coord", "R": spec["R"], "points": sorted([p["x"], p["y"]] for p in spec["points"])}
    if spec["family"] == "function":
        def formula(c: dict) -> list:
            return ["line", c["a"], c["b"]] if c["kind"] == "line" else ["parabola", c["a"], c["h"], c["k"]]
        return {"family": "function", "curves": sorted(formula(c) for c in spec["curves"])}
    raise ValueError(f"famiglia {spec['family']!r} senza istanza per il pilota")


def instance_digest(spec: dict) -> str:
    return hashlib.sha256(canonical(instance(spec)).encode()).hexdigest()


def _question(spec: dict, task: str, label: str | None = None) -> dict | None:
    """La domanda del generatore per il compito (sul punto `label` nelle coord), oppure None se la scena non la pone."""
    for q in synth.questions(spec):
        if q["type"] == task and (label is None or q["q"].endswith(f"point {label}?")):
            return q
    return None


def candidates(task: str, key: str, version: int = synth.GENERATOR_VERSION) -> Iterator[dict]:
    """Coppie candidate della scena di `key`, in un ordine fissato dal seme di key + "/pilota1". Ognuna ha:
    a e b (specifiche), q (testo della domanda), answer_a e answer_b (dal generatore), change (il dettaglio cambiato) e
    cell (cella di bilanciamento; per coords anche R). Sono da verificare col disegno."""
    if task not in TASKS:
        raise ValueError(f"compito {task!r}: atteso uno di {TASKS}")
    spec = synth.make_spec(key, FAMILY[task], version)
    rng = synth.rng_for(key + "/pilota1")
    if FAMILY[task] == "coord":
        yield from _coord_candidates(task, spec, rng)
    else:
        yield from _function_candidates(spec, rng)


def _coord_candidates(task: str, spec: dict, rng) -> Iterator[dict]:
    a = deepcopy(spec)
    a["line"] = None  # come synth.counterfactual: muovere un punto della retta ne cambierebbe i fatti
    if task == "coords" and not a["ticks"]:
        return
    R, step = a["R"], a["step"]
    moves = []
    for i, p in enumerate(a["points"]):
        for axis in ("x", "y"):
            if task == "quadrant":
                moves.append((i, axis, -p[axis]))
            else:
                moves.extend((i, axis, p[axis] + sign * step) for sign in (1, -1))
    rng.shuffle(moves)
    for i, axis, value in moves:
        p = a["points"][i]
        if not -R <= value <= R or abs(value) < 2:
            continue
        if task == "coords" and (value > 0) != (p[axis] > 0):
            continue
        b = deepcopy(a)
        moved = b["points"][i]
        moved[axis] = value
        if any(max(abs(moved["x"] - o["x"]), abs(moved["y"] - o["y"])) < 2 for j, o in enumerate(b["points"]) if j != i):
            continue
        qa, qb = _question(a, task, p["label"]), _question(b, task, p["label"])
        if qa is None or qb is None or qa["q"] != qb["q"] or qa["answer"] == qb["answer"]:
            continue
        cell = (qa["answer"], axis) if task == "quadrant" else (axis, "+" if value > p[axis] else "-")
        yield {"a": a, "b": b, "q": qa["q"], "answer_a": qa["answer"], "answer_b": qb["answer"],
               "change": {"punto": p["label"], "coordinata": axis, "da": p[axis], "a": value}, "cell": cell, "R": R}


def _function_candidates(spec: dict, rng) -> Iterator[dict]:
    if len(spec["curves"]) != 2:
        return
    qa = _question(spec, "intersections")
    if qa is None:
        return
    a, R = spec, spec["R"]
    mods = []
    for i, c in enumerate(a["curves"]):
        mods.append((i, "a", -c["a"]))
        const = "b" if c["kind"] == "line" else "k"
        mods.extend((i, const, v) for v in CONSTANTS if v != c[const])
    rng.shuffle(mods)
    for i, field, value in mods:
        b = deepcopy(a)
        cur = b["curves"][i]
        cur[field] = value
        if not 1 <= abs(synth._curve_value(cur, 0)) <= R - 0.5:  # intercetta come in synth._new_curve
            continue
        for o in b["curves"]:  # come synth.counterfactual: etichetta vicina al suo grafico e lontana dall'altro
            o["label_at"] = synth._label_pos(o, [x for x in b["curves"] if x is not o], R)
        if not all(o["label_at"] for o in b["curves"]):
            continue
        qb = _question(b, "intersections")
        if qb is None or qb["q"] != qa["q"] or qb["answer"] == qa["answer"]:
            continue
        yield {"a": a, "b": b, "q": qa["q"], "answer_a": qa["answer"], "answer_b": qb["answer"],
               "change": {"grafico": cur["name"], "coefficiente": field, "da": a["curves"][i][field], "a": value},
               "cell": (qa["answer"], qb["answer"]), "R": R}


def pair_contract(task: str, a: dict, b: dict, qa: dict, qb: dict, png_a: bytes | None, png_b: bytes | None) -> list[str]:
    """Problemi del contratto di una coppia del pilota, con controlli scritti qui: stessa domanda (testo e tipo del
    compito), risposte diverse, immagini diverse, un solo dettaglio cambiato secondo il compito (vedi il modulo)."""
    out = []
    if (qa.get("type"), qa.get("q")) != (qb.get("type"), qb.get("q")) or qa.get("type") != task:
        out.append("domanda o tipo diversi fra a e b, o tipo diverso dal compito")
    if qa.get("answer") == qb.get("answer"):
        out.append("stessa risposta in a e b")
    if not png_a or not png_b or png_a == png_b:
        out.append("immagini uguali o mancanti")
    fam = FAMILY[task]
    if a.get("family") != fam or b.get("family") != fam:
        return out + [f"famiglia diversa da {fam}"]

    def rest(spec: dict, field: str) -> dict:
        return {k: v for k, v in spec.items() if k != field}

    ok = False
    if fam == "coord":
        pa, pb = a["points"], b["points"]
        diff = [(p, q) for p, q in zip(pa, pb) if p != q]
        if len(pa) == len(pb) and len(diff) == 1 and a["line"] is None and rest(a, "points") == rest(b, "points"):
            p, q = diff[0]
            moved = [ax for ax in ("x", "y") if p[ax] != q[ax]]
            if p["label"] == q["label"] and len(moved) == 1 and qa.get("q", "").endswith(f"point {p['label']}?"):
                old, new = p[moved[0]], q[moved[0]]
                if task == "quadrant":
                    ok = new == -old
                else:
                    ok = bool(a["ticks"]) and abs(new - old) == a["step"] and (new > 0) == (old > 0) \
                        and 2 <= abs(new) <= a["R"] and new % a["step"] == 0
    else:
        ca, cb = a["curves"], b["curves"]

        def bare(c: dict) -> dict:
            return {k: v for k, v in c.items() if k != "label_at"}

        diff = [(c, d) for c, d in zip(ca, cb) if bare(c) != bare(d)]
        if len(ca) == len(cb) == 2 and len(diff) == 1 and rest(a, "curves") == rest(b, "curves") \
                and all(c.get("label_at") for c in cb):
            c, d = diff[0]
            changed = [k for k in bare(c) if bare(c)[k] != bare(d).get(k)]
            if len(changed) == 1 and set(bare(c)) == set(bare(d)):
                f, const = changed[0], ("b" if c["kind"] == "line" else "k")
                ok = (f == "a" and d["a"] == -c["a"]) or (f == const and d[f] in CONSTANTS)
    if not ok:
        out.append(f"{task}: il cambio fra a e b non è il solo dettaglio previsto")
    return out


def _marker(layout: dict, label: str) -> dict | None:
    marks = [it for it in layout["items"] if it["kind"] == "marker" and it["gid"] == f"point:{label}"]
    return marks[0] if len(marks) == 1 else None


def quadrant_from_pixels(layout: dict, label: str) -> tuple[str | None, float, str]:
    """(quadrante, scarto minimo dagli assi in unità del disegno, motivo se non si decide), dal centro in pixel del
    marcatore rispetto all'origine in pixel (`transform` del layout): non usa le coordinate del marcatore. Sotto
    synth_check.SIDE il quadrante non si decide."""
    mark = _marker(layout, label)
    if mark is None:
        return None, 0.0, f"marcatore di {label} assente o ripetuto"
    t = layout["transform"]
    x0, y0, x1, y1 = mark["bbox"]
    dx, dy = (x0 + x1) / 2 - t["x0"], t["y0"] - (y0 + y1) / 2  # nell'immagine l'asse y scende
    margin = min(abs(dx) / abs(t["ux"]), abs(dy) / abs(t["uy"]))
    if margin < synth_check.SIDE:
        return None, margin, f"marcatore a {margin:.2f} unità da un asse"
    q = {(True, True): "first", (False, True): "second", (False, False): "third", (True, False): "fourth"}[(dx > 0, dy > 0)]
    return q, margin, ""


def coords_reading(layout: dict, label: str) -> dict[str, str | None]:
    """Per asse, come si legge la coordinata del punto (synth_check.axis_value): "numero" se c'è un numero centrato
    sulla tacca sotto il marcatore, "conteggio" se il valore viene dalle tacche vicine, None senza tacca."""
    mark = _marker(layout, label)
    if mark is None:
        return {"x": None, "y": None}
    x0, y0, x1, y1 = mark["bbox"]
    out = {}
    for axis, pos in (("x", (x0 + x1) / 2), ("y", (y0 + y1) / 2)):
        ticks = synth_check._axis_ticks(layout, axis)
        at = [c for c in ticks if abs(c - pos) <= synth_check.TICK_PX]
        if not at:
            out[axis] = None
            continue
        labels = synth_check._axis_labels(layout, axis, ticks)
        out[axis] = "numero" if any(tc == at[0] for tc, _ in labels) else "conteggio"
    return out


def polyline_crossings(xs_f, ys_f, xs_g, ys_g) -> tuple[int | None, list[float], str]:
    """(numero di incroci, ascisse per interpolazione lineare, motivo se non si decide) di due spezzate come le ha
    disegnate matplotlib: vertici dei Line2D, NaN dove il tratto è tolto. Un segmento fra due vertici consecutivi è
    disegnato se lo sono i due vertici; un incrocio si conta dove, su un segmento disegnato da entrambe, la differenza
    delle ordinate cambia segno. Servono gli stessi x nelle due spezzate; un contatto in un vertice non si decide."""
    xs_f, ys_f, xs_g, ys_g = (list(map(float, v)) for v in (xs_f, ys_f, xs_g, ys_g))
    if xs_f != xs_g or len(ys_f) != len(xs_f) or len(ys_g) != len(xs_g):
        return None, [], "le spezzate non hanno gli stessi vertici in x"
    crossings, prev = [], None  # prev: (indice, differenza) del vertice precedente disegnato da entrambe
    for i, (yf, yg) in enumerate(zip(ys_f, ys_g)):
        if not (math.isfinite(yf) and math.isfinite(yg)):
            prev = None
            continue
        d = yf - yg
        if d == 0:
            return None, crossings, f"le spezzate si toccano nel vertice x = {xs_f[i]:.4f}"
        if prev is not None and prev[0] == i - 1 and (prev[1] > 0) != (d > 0):
            j, dj = prev
            crossings.append(xs_f[j] + dj / (dj - d) * (xs_f[i] - xs_f[j]))
        prev = (i, d)
    return len(crossings), crossings, ""


def _to_px(transform: dict, xs: list[float], ys: list[float]) -> list[tuple[float, float] | None]:
    """Vertici in pixel dell'immagine (None dove il tratto è tolto), con il `transform` del layout."""
    return [(transform["x0"] + x * transform["ux"], transform["y0"] + y * transform["uy"]) if math.isfinite(y) else None
            for x, y in zip(xs, ys)]


def _segments(pts: list) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    return [(p, q) for p, q in zip(pts, pts[1:]) if p is not None and q is not None]


def _point_segment(p, a, b) -> float:
    (px, py), (ax, ay), (bx, by) = p, a, b
    dx, dy = bx - ax, by - ay
    t = 0.0 if dx == dy == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - ax - t * dx, py - ay - t * dy)


def min_gap_px(xs, ys_f, ys_g, transform: dict) -> float | None:
    """Distanza minima in pixel fra i tratti disegnati di due spezzate che non si incrociano: per due segmenti disgiunti
    è raggiunta in un vertice, quindi bastano le distanze dei vertici di ciascuna dai segmenti dell'altra. Misura sul
    layout, utile per la leggibilità (synth.NEAR_MISS limita solo lo scarto verticale)."""
    pf, pg = _to_px(transform, xs, ys_f), _to_px(transform, xs, ys_g)
    sf, sg = _segments(pf), _segments(pg)
    if not sf or not sg:
        return None
    best = math.inf
    for pts, segs in ((pf, sg), (pg, sf)):
        for p in pts:
            if p is not None:
                best = min(best, min(_point_segment(p, a, b) for a, b in segs))
    return best


def crossing_angles_px(xs, ys_f, ys_g, transform: dict) -> list[float]:
    """Angoli in gradi (0-90), in pixel, fra i segmenti delle due spezzate disegnate dove si incrociano (come in
    polyline_crossings)."""
    pf, pg = _to_px(transform, xs, ys_f), _to_px(transform, xs, ys_g)
    out = []
    for i in range(1, len(xs)):
        if None in (pf[i - 1], pf[i], pg[i - 1], pg[i]):
            continue
        d0, d1 = ys_f[i - 1] - ys_g[i - 1], ys_f[i] - ys_g[i]
        if (d0 > 0) != (d1 > 0) and d0 != 0 and d1 != 0:
            u = (pf[i][0] - pf[i - 1][0], pf[i][1] - pf[i - 1][1])
            v = (pg[i][0] - pg[i - 1][0], pg[i][1] - pg[i - 1][1])
            cos = abs(u[0] * v[0] + u[1] * v[1]) / (math.hypot(*u) * math.hypot(*v))
            out.append(math.degrees(math.acos(min(1.0, cos))))
    return out
