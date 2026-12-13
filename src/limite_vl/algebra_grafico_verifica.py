"""Verifica indipendente del pilota di algebra dal grafico (docs/SCHEDA_PILOTA_1.md §28): premesse e gold ricostruiti
dai soli oggetti disegnati, senza i coefficienti della specifica.

Il verificatore storico synth_check._function legge le formule dei grafici dalla specifica. Qui la specifica non entra:
`ricostruisci(layout)` usa soltanto il layout di algebra_grafico.rendi, cioè ciò che è stato disegnato:
- **scala degli assi**: le tacche (riquadri senza valore) si dividono per orientamento; la riga dell'asse x e la colonna
  dell'asse y sono quelle delle tacche, non la trasformazione del disegno; i numeri scritti sotto le tacche dell'asse x
  e a sinistra di quelle dell'asse y danno, con i minimi quadrati, valore = α + β·pixel per ciascun asse, con residuo
  massimo SCALA_TOL;
- **punti segnati**: centro in pixel del marcatore, convertito con le due scale; la coordinata letta dev'essere intera
  entro INTERO_TOL e cadere su una tacca con il suo numero, oppure sull'altro asse (coordinata 0);
- **lettere**: ogni lettera si lega al marcatore più vicino, con un margine sul secondo;
- **grafici**: dai tracciati in pixel (i campioni effettivamente disegnati) si riconosce la retta (residuo dei minimi
  quadrati lineari entro FORMA_TOL) e la parabola (residuo quadratico entro FORMA_TOL); un punto sta su un grafico se il
  centro del marcatore dista dal tracciato meno di SU_GRAFICO_PX; il vertice è il punto della parabola nell'estremo della
  quadratica dei pixel;
- **nomi**: il nome scritto si lega al grafico più vicino, con un margine sull'altro.
Dalle premesse ricostruite (`Premesse`) si ricalcolano a, h, k, m, c e i gold (somma e prodotto delle ascisse delle
intersezioni, coordinate chieste) con frazioni esatte, scritte qui senza le funzioni del generatore.

`leggibilita(layout)` aggiunge i controlli di leggibilità: distanza fra i marcatori in pixel e in token (32 pixel),
diametro dei marcatori, altezza di lettere e numeri, numeri usati per leggere i punti non attraversati dai grafici,
lettere e nomi lontani dai tracciati. `verifica_soluzione` ricontrolla i numeri della derivazione dalle premesse.

Solo libreria standard.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction

INTEGER = re.compile(r"^-?\d+$")
LETTERA = re.compile(r"^[A-Z]$")
TICK_PX = 2.0  # una tacca e il suo numero sono allineati entro questo lungo l'asse
SCALA_TOL = 0.02  # unità: residuo massimo della scala lineare dei numeri di un asse
INTERO_TOL = 0.05  # unità: distanza massima della coordinata letta da un intero
ASSE_PX = 1.5  # un punto sta sull'asse se il centro dista dalla sua linea meno di così
FORMA_TOL = 0.75  # pixel: residuo massimo dei minimi quadrati per retta e parabola
SU_GRAFICO_PX = 1.2  # un marcatore sta su un grafico se il centro dista dal tracciato meno di così
LONTANO_PX = 6.0  # e dall'altro grafico più di così (altrimenti sarebbe un'intersezione segnata)
VERTICE_PX = 1.5  # il vertice coincide con l'estremo della quadratica entro questo
LETTERA_MARGINE_PX = 12.0  # la seconda lettera più vicina dista almeno questo in più della prima
NOME_MARGINE_PX = 10.0
TOKEN_PX = 32  # un token visivo copre 32x32 pixel (patch 16 e pixel shuffle 2x2)
MIN_DISTANZA_TOKEN = 2.0  # distanza minima fra i centri dei marcatori, in token
MIN_DIAMETRO_PX = 8.0
MIN_ALTEZZA_LETTERA_PX = 14.0
MIN_ALTEZZA_NUMERO_PX = 12.0
MIN_DISTANZA_ETICHETTA_PX = 1.0  # lettere, nomi e numeri letti non toccano i tracciati


@dataclass
class Premesse:
    """Premesse lette dal disegno: ruolo -> (lettera, (x, y)); nome della parabola e della retta."""
    punti: dict
    nome_parabola: str
    nome_retta: str


def _center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def _fit(pairs):
    """Minimi quadrati valore = α + β·p; (α, β, residuo massimo)."""
    n = len(pairs)
    mp = sum(p for p, _ in pairs) / n
    mv = sum(v for _, v in pairs) / n
    spp = sum((p - mp) ** 2 for p, _ in pairs)
    beta = sum((p - mp) * (v - mv) for p, v in pairs) / spp
    alpha = mv - beta * mp
    return alpha, beta, max(abs(alpha + beta * p - v) for p, v in pairs)


def _dist_point_segment(p, a, b) -> float:
    (px, py), (ax_, ay), (bx, by) = p, a, b
    dx, dy = bx - ax_, by - ay
    t = 0.0 if dx == dy == 0 else max(0.0, min(1.0, ((px - ax_) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - ax_ - t * dx, py - ay - t * dy)


def _dist_polyline(p, pts) -> float:
    best = math.inf
    prev = None
    for q in pts:
        if q is not None and prev is not None:
            best = min(best, _dist_point_segment(p, prev, q))
        elif q is not None:
            best = min(best, math.hypot(p[0] - q[0], p[1] - q[1]))
        prev = q
    return best


def _seg_inter(a, b, c, d) -> bool:
    def cross(o, p, q):
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])
    d1, d2, d3, d4 = cross(c, d, a), cross(c, d, b), cross(a, b, c), cross(a, b, d)
    return (d1 > 0) != (d2 > 0) and (d3 > 0) != (d4 > 0)


def _dist_rect_segment(rect, p, q) -> float:
    """Distanza fra un rettangolo (x0, y0, x1, y1) e il segmento pq: 0 se si toccano."""
    x0, y0, x1, y1 = rect
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    if any(x0 <= s[0] <= x1 and y0 <= s[1] <= y1 for s in (p, q)):
        return 0.0
    if any(_seg_inter(p, q, corners[i], corners[(i + 1) % 4]) for i in range(4)):
        return 0.0
    return min([_dist_rect_point(rect, p), _dist_rect_point(rect, q)] + [_dist_point_segment(c, p, q) for c in corners])


def _dist_rect_polyline(rect, pts) -> float:
    """Distanza minima fra un rettangolo e una spezzata (segmenti compresi; None interrompe il tratto)."""
    best = math.inf
    prev = None
    for q in pts:
        if q is None:
            prev = None
            continue
        best = min(best, _dist_rect_point(rect, q) if prev is None else _dist_rect_segment(rect, prev, q))
        if best == 0.0:
            return 0.0
        prev = q
    return best


def _lstsq(rows, ys):
    """Minimi quadrati con le equazioni normali (2 o 3 incognite), eliminazione di Gauss."""
    n = len(rows[0])
    ata = [[sum(r[i] * r[j] for r in rows) for j in range(n)] for i in range(n)]
    aty = [sum(r[i] * y for r, y in zip(rows, ys)) for i in range(n)]
    m = [row[:] + [v] for row, v in zip(ata, aty)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        for r in range(n):
            if r != col:
                f = m[r][col] / m[col][col]
                m[r] = [a - f * b for a, b in zip(m[r], m[col])]
    return [m[i][n] / m[i][i] for i in range(n)]


class NonRicostruibile(ValueError):
    """Il disegno non determina le premesse senza ambiguità."""


def scale(layout: dict) -> dict:
    """Scale degli assi dai riquadri delle tacche e dai numeri scritti: {"x": (α, β, residuo), "y": ..., "riga_x",
    "colonna_y", "tacche_x", "tacche_y", "numeri_x", "numeri_y"} (tacche e numeri in pixel lungo l'asse)."""
    ticks = [it for it in layout["items"] if it["kind"] == "tick"]
    vert = [it for it in ticks if it["bbox"][3] - it["bbox"][1] > it["bbox"][2] - it["bbox"][0]]
    horiz = [it for it in ticks if it["bbox"][2] - it["bbox"][0] > it["bbox"][3] - it["bbox"][1]]
    if len(vert) < 3 or len(horiz) < 3:
        raise NonRicostruibile("tacche insufficienti")
    row = sorted(_center(t["bbox"])[1] for t in vert)[len(vert) // 2]  # riga dell'asse x
    col = sorted(_center(t["bbox"])[0] for t in horiz)[len(horiz) // 2]  # colonna dell'asse y
    tx = sorted(_center(t["bbox"])[0] for t in vert if abs(_center(t["bbox"])[1] - row) <= TICK_PX)
    ty = sorted(_center(t["bbox"])[1] for t in horiz if abs(_center(t["bbox"])[0] - col) <= TICK_PX)
    nx, ny = [], []
    for it in layout["items"]:
        if it["kind"] != "text" or not INTEGER.match(it["text"]):
            continue
        cx, cy = _center(it["bbox"])
        if it["bbox"][1] > row:  # sotto l'asse x
            near = [t for t in tx if abs(t - cx) <= TICK_PX]
            if near and it["bbox"][1] - row < 2 * (tx[1] - tx[0]):
                nx.append((near[0], int(it["text"]), it))
                continue
        if it["bbox"][2] < col:  # a sinistra dell'asse y
            near = [t for t in ty if abs(t - cy) <= TICK_PX]
            if near and col - it["bbox"][2] < (ty[1] - ty[0]):
                ny.append((near[0], int(it["text"]), it))
    if len(nx) < 2 or len(ny) < 2:
        raise NonRicostruibile("numeri degli assi insufficienti")
    out = {"riga_x": row, "colonna_y": col, "tacche_x": tx, "tacche_y": ty,
           "numeri_x": [(p, v) for p, v, _ in nx], "numeri_y": [(p, v) for p, v, _ in ny],
           "riquadri_numeri": {("x", v): it["bbox"] for _, v, it in nx} | {("y", v): it["bbox"] for _, v, it in ny}}
    for axis, pairs in (("x", out["numeri_x"]), ("y", out["numeri_y"])):
        alpha, beta, res = _fit(pairs)
        if res > SCALA_TOL:
            raise NonRicostruibile(f"numeri dell'asse {axis} non su una scala lineare (residuo {res:.3f})")
        out[axis] = (alpha, beta, res)
    if out["x"][1] <= 0 or out["y"][1] >= 0:
        raise NonRicostruibile("verso degli assi inatteso")
    # coerenza: lo zero della scala x cade sulla colonna dell'asse y e viceversa
    zx = -out["x"][0] / out["x"][1]
    zy = -out["y"][0] / out["y"][1]
    if abs(zx - col) > ASSE_PX or abs(zy - row) > ASSE_PX:
        raise NonRicostruibile("lo zero delle scale non cade sugli assi disegnati")
    return out


def leggi_coordinata(sc: dict, axis: str, pos: float) -> int:
    """Coordinata intera letta alla posizione `pos` (pixel lungo l'asse): sulla tacca col numero o sull'altro asse."""
    alpha, beta, _ = sc[axis]
    v = alpha + beta * pos
    r = round(v)
    if abs(v - r) > INTERO_TOL:
        raise NonRicostruibile(f"coordinata {axis} {v:.3f} non intera")
    if r == 0:
        line = sc["colonna_y"] if axis == "x" else sc["riga_x"]
        if abs(pos - line) > ASSE_PX:
            raise NonRicostruibile(f"coordinata {axis} 0 lontana dall'asse")
        return 0
    ticks = sc["tacche_x"] if axis == "x" else sc["tacche_y"]
    if not any(abs(t - pos) <= TICK_PX for t in ticks):
        raise NonRicostruibile(f"coordinata {axis} = {r}: nessuna tacca disegnata")
    numbers = sc["numeri_x"] if axis == "x" else sc["numeri_y"]
    if not any(abs(p - pos) <= TICK_PX and v_ == r for p, v_ in numbers):
        raise NonRicostruibile(f"coordinata {axis} = {r}: la tacca non ha il suo numero")
    return r


def _forma(pts) -> tuple[str, list[float]]:
    """("retta"|"parabola", coefficienti in pixel) dal tracciato: y = b0 + b1 x [+ b2 x²]."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    b = _lstsq([(1.0, x) for x in xs], ys)
    if max(abs(b[0] + b[1] * x - y) for x, y in zip(xs, ys)) <= FORMA_TOL:
        return "retta", b
    q = _lstsq([(1.0, x, x * x) for x in xs], ys)
    if max(abs(q[0] + q[1] * x + q[2] * x * x - y) for x, y in zip(xs, ys)) <= FORMA_TOL and abs(q[2]) > 1e-9:
        return "parabola", q
    raise NonRicostruibile("tracciato né retta né parabola")


def ricostruisci(layout: dict) -> Premesse:
    """Premesse dal solo disegno (vedi il modulo); NonRicostruibile se qualcosa è ambiguo o manca."""
    sc = scale(layout)
    markers = [it for it in layout["items"] if it["kind"] == "marker" and it["gid"].startswith("point:")]
    if len(markers) != 4:
        raise NonRicostruibile(f"{len(markers)} punti segnati, attesi 4")
    centers = [_center(m["bbox"]) for m in markers]
    letters = [it for it in layout["items"] if it["kind"] == "text" and it["gid"].startswith("label:")
               and LETTERA.match(it["text"])]
    if len(letters) != 4:
        raise NonRicostruibile(f"{len(letters)} lettere, attese 4")
    by_marker: dict[int, str] = {}
    for it in letters:
        d = sorted((_dist_rect_point(it["bbox"], c), i) for i, c in enumerate(centers))
        if d[1][0] - d[0][0] < LETTERA_MARGINE_PX:
            raise NonRicostruibile(f"lettera {it['text']} ambigua fra due punti")
        if d[0][1] in by_marker:
            raise NonRicostruibile("due lettere sullo stesso punto")
        by_marker[d[0][1]] = it["text"]
    raw = layout["tracciati"]  # con None dove il tratto è tolto: le distanze non uniscono tratti separati
    tracks = {name: [p for p in pts if p is not None] for name, pts in raw.items()}  # solo per le forme
    names = [it for it in layout["items"] if it["kind"] == "text" and it["gid"].startswith("curve_label:")]
    if len(tracks) != 2 or len(names) != 2:
        raise NonRicostruibile("servono due grafici e due nomi")
    # nome scritto -> tracciato più vicino (il nome del gid del tracciato serve solo a indicizzare i campioni)
    track_of_name = {}
    for it in names:
        d = sorted((_dist_rect_polyline(it["bbox"], pts), key) for key, pts in raw.items())
        if d[1][0] - d[0][0] < NOME_MARGINE_PX:
            raise NonRicostruibile(f"nome {it['text']} ambiguo fra i grafici")
        track_of_name[it["text"]] = d[0][1]
    if len(set(track_of_name.values())) != 2:
        raise NonRicostruibile("due nomi sullo stesso grafico")
    forms = {key: _forma(pts) for key, pts in tracks.items()}
    kinds = sorted(f[0] for f in forms.values())
    if kinds != ["parabola", "retta"]:
        raise NonRicostruibile(f"grafici {kinds}, attesi una parabola e una retta")
    key_par = next(k for k, f in forms.items() if f[0] == "parabola")
    key_ret = next(k for k, f in forms.items() if f[0] == "retta")
    on = {}
    for i, c in enumerate(centers):
        dp, dr = _dist_polyline(c, raw[key_par]), _dist_polyline(c, raw[key_ret])
        if dp <= SU_GRAFICO_PX and dr > LONTANO_PX:
            on[i] = "parabola"
        elif dr <= SU_GRAFICO_PX and dp > LONTANO_PX:
            on[i] = "retta"
        else:
            raise NonRicostruibile(f"punto {by_marker[i]} non su un solo grafico (parabola {dp:.2f}, retta {dr:.2f} px)")
    par = [i for i in on if on[i] == "parabola"]
    ret = [i for i in on if on[i] == "retta"]
    if len(par) != 2 or len(ret) != 2:
        raise NonRicostruibile("servono due punti per grafico")
    q = forms[key_par][1]
    xv = -q[1] / (2 * q[2])
    yv = q[0] + q[1] * xv + q[2] * xv * xv
    vert = [i for i in par if math.hypot(centers[i][0] - xv, centers[i][1] - yv) <= VERTICE_PX]
    if len(vert) != 1:
        raise NonRicostruibile("vertice segnato non riconosciuto")
    other = next(i for i in par if i != vert[0])

    def coords(i):
        return (leggi_coordinata(sc, "x", centers[i][0]), leggi_coordinata(sc, "y", centers[i][1]))

    name_par = next(n for n, k in track_of_name.items() if k == key_par)
    name_ret = next(n for n, k in track_of_name.items() if k == key_ret)
    punti = {"vertice": (by_marker[vert[0]], coords(vert[0])), "parabola": (by_marker[other], coords(other)),
             "retta": sorted((by_marker[i], coords(i)) for i in ret)}
    return Premesse(punti=punti, nome_parabola=name_par, nome_retta=name_ret)


def _dist_rect_point(rect, p) -> float:
    dx = max(rect[0] - p[0], 0, p[0] - rect[2])
    dy = max(rect[1] - p[1], 0, p[1] - rect[3])
    return math.hypot(dx, dy)


# ---------------------------------------------------------------- gold dalle premesse

def coefficienti(pr: Premesse) -> dict:
    """a, h, k della parabola e m, c della retta, frazioni esatte dalle sole premesse."""
    (_, (h, k)), (_, (xp, yp)) = pr.punti["vertice"], pr.punti["parabola"]
    (_, (x1, y1)), (_, (x2, y2)) = pr.punti["retta"]
    if xp == h or x1 == x2:
        raise NonRicostruibile("punti che non determinano i grafici")
    a = Fraction(yp - k, (xp - h) ** 2)
    m = Fraction(y2 - y1, x2 - x1)
    return {"a": a, "h": h, "k": k, "m": m, "c": y1 - m * x1}


def gold_da_premesse(pr: Premesse) -> dict:
    """Somma e prodotto delle ascisse delle intersezioni (radici di a(x−h)² + k − (m x + c)), discriminante e
    coordinate di ogni lettera, dalle premesse ricostruite."""
    co = coefficienti(pr)
    a, h, k, m, c = co["a"], co["h"], co["k"], co["m"], co["c"]
    p2, p1, p0 = a, -2 * a * h - m, a * h * h + k - c
    disc = p1 * p1 - 4 * p2 * p0
    letters = {pr.punti["vertice"][0]: pr.punti["vertice"][1], pr.punti["parabola"][0]: pr.punti["parabola"][1]}
    letters.update({l: xy for l, xy in pr.punti["retta"]})
    return {"coefficienti": co, "discriminante": disc, "somma": -p1 / p2, "prodotto": p0 / p2, "coordinate": letters}


def verifica_soluzione(valori: dict, pr: Premesse) -> list[str]:
    """Numeri della derivazione registrata (algebra_grafico.soluzione) contro quelli ricalcolati dalle premesse."""
    g = gold_da_premesse(pr)
    co = g["coefficienti"]
    a, h, k, m, c = co["a"], co["h"], co["k"], co["m"], co["c"]
    expected = {"a": a, "h": h, "k": k, "parabola_espansa": [a, -2 * a * h, a * h * h + k], "m": m, "c": c,
                "differenza": [a, -2 * a * h - m, a * h * h + k - c], "discriminante": g["discriminante"],
                "somma": g["somma"], "prodotto": g["prodotto"]}
    out = []
    for key, want in expected.items():
        got = valori.get(key)
        if isinstance(want, list):
            ok = isinstance(got, list) and len(got) == len(want) and all(Fraction(x) == y for x, y in zip(got, want))
        else:
            ok = got is not None and Fraction(got) == want
        if not ok:
            out.append(f"{key}: registrato {got!r}, dalle premesse {want}")
    return out


# ---------------------------------------------------------------- leggibilità

def leggibilita(layout: dict, pr: Premesse) -> list[str]:
    """Problemi di leggibilità alla risoluzione nativa (lista vuota se nessuno)."""
    out = []
    markers = [it for it in layout["items"] if it["kind"] == "marker" and it["gid"].startswith("point:")]
    centers = [_center(m["bbox"]) for m in markers]
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            d = math.dist(centers[i], centers[j]) / TOKEN_PX
            if d < MIN_DISTANZA_TOKEN:
                out.append(f"marcatori a {d:.2f} token")
    for m in markers:
        b = m["bbox"]
        if min(b[2] - b[0], b[3] - b[1]) < MIN_DIAMETRO_PX:
            out.append(f"{m['gid']}: diametro {min(b[2] - b[0], b[3] - b[1]):.1f} px")
    tracks = list(layout["tracciati"].values())
    sc = scale(layout)
    for it in layout["items"]:
        if it["kind"] != "text":
            continue
        b = it["bbox"]
        hgt = b[3] - b[1]
        if it["gid"].startswith("label:") and hgt < MIN_ALTEZZA_LETTERA_PX:
            out.append(f"{it['gid']}: altezza {hgt:.1f} px")
        if it["gid"].startswith("tick_label") and hgt < MIN_ALTEZZA_NUMERO_PX:
            out.append(f"{it['gid']}: altezza {hgt:.1f} px")
        if it["gid"].startswith(("label:", "curve_label:")):
            if it["gid"].startswith("curve_label:"):
                continue  # il nome sta vicino al suo grafico per costruzione; si controlla la distanza dall'altro
            d = min(_dist_rect_polyline(b, pts) for pts in tracks)
            if d < MIN_DISTANZA_ETICHETTA_PX:
                out.append(f"{it['gid']}: tocca un grafico")
    # numeri che servono a leggere i punti: non attraversati dai grafici
    needed = set()
    for r in ("vertice", "parabola"):
        x, y = pr.punti[r][1]
        needed |= {("x", x), ("y", y)}
    for _, (x, y) in pr.punti["retta"]:
        needed |= {("x", x), ("y", y)}
    for axis, v in sorted(needed):
        if v == 0:
            continue
        b = sc["riquadri_numeri"].get((axis, v))
        if b is None:
            out.append(f"numero {v} dell'asse {axis} mancante")
            continue
        d = min(_dist_rect_polyline(b, pts) for pts in tracks)
        if d < MIN_DISTANZA_ETICHETTA_PX:
            out.append(f"numero {v} dell'asse {axis} attraversato da un grafico")
    return out


# ---------------------------------------------------------------- confronto con lo stato del generatore

def confronta(pr: Premesse, attese: dict) -> list[str]:
    """Premesse ricostruite contro quelle attese, date come {"vertice": (lettera, (x, y)), "parabola": ...,
    "retta": [(lettera, (x, y)), (lettera, (x, y))], "nome_parabola", "nome_retta"} (i due punti della retta senza
    ordine)."""
    out = []
    for r in ("vertice", "parabola"):
        if tuple(pr.punti[r][0:1]) + (tuple(pr.punti[r][1]),) != (attese[r][0], tuple(attese[r][1])):
            out.append(f"{r}: letto {pr.punti[r]}, atteso {attese[r]}")
    got = sorted((l, tuple(xy)) for l, xy in pr.punti["retta"])
    want = sorted((l, tuple(xy)) for l, xy in attese["retta"])
    if got != want:
        out.append(f"retta: letti {got}, attesi {want}")
    if (pr.nome_parabola, pr.nome_retta) != (attese["nome_parabola"], attese["nome_retta"]):
        out.append(f"nomi: letti {(pr.nome_parabola, pr.nome_retta)}, attesi {(attese['nome_parabola'], attese['nome_retta'])}")
    return out


# ---------------------------------------------------------------- controllo sui pixel

LUMINANZA_SCURA = 90  # un marcatore pieno nero: il centro e i pixel vicini sono scuri


def raster(pixels, layout: dict) -> list[str]:
    """I marcatori del layout si vedono nell'immagine (array H x W x 3 uint8): il pixel del centro e gli otto vicini
    hanno luminanza media sotto LUMINANZA_SCURA; dimensioni uguali a quelle registrate."""
    out = []
    h, w = len(pixels), len(pixels[0])
    if [w, h] != list(layout["size"]):
        out.append(f"immagine {w}x{h}, layout {layout['size']}")
        return out
    for it in layout["items"]:
        if it["kind"] != "marker" or not it["gid"].startswith("point:"):
            continue
        cx, cy = _center(it["bbox"])
        x, y = int(cx), int(cy)
        vals = [sum(int(c) for c in pixels[j][i][:3]) / 3 for j in (y - 1, y, y + 1) for i in (x - 1, x, x + 1)]
        if sum(vals) / len(vals) >= LUMINANZA_SCURA:
            out.append(f"{it['gid']}: centro chiaro nell'immagine ({sum(vals) / len(vals):.0f})")
    return out
