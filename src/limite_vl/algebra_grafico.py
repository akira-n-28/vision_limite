"""Primo pilota di algebra dal grafico (docs/SCHEDA_PILOTA_1.md §28): una parabola e una retta con punti segnati, una
domanda di lettura e una domanda algebrica per istanza, coppie controfattuali con la stessa domanda e gold diverso.

**Istanza matematica** (`Istanza`, solo libreria standard). La parabola è determinata dal vertice V(h, k) e da un altro
punto P(xP, yP) con xP ≠ h: a = (yP − k)/(xP − h)², f(x) = a(x − h)² + k. La retta è determinata da due punti A e B con
ascisse distinte: m = (yB − yA)/(xB − xA), c = yA − m·xA. I quattro punti sono segnati nella figura con una lettera e
hanno coordinate intere dentro le tacche (|x|, |y| ≤ R); i coefficienti sono frazioni esatte. Le intersezioni sono le
radici di f(x) − g(x) = a x² − (2ah + m) x + (ah² + k − c): in questo lotto due radici reali distinte e irrazionali (il
discriminante non è il quadrato di un razionale), così somma e prodotto non si leggono dal disegno e servono le
premesse. Somma = 2h + m/a, prodotto = h² + (k − c)/a (Viète), in `Fraction`.

**Identità** (`geometria`, `digest_geometria`): la coppia non ordinata delle formule, senza nomi, lettere, punti segnati,
colori e stile, nella stessa forma canonica di `pilota1.instance` (interi dove il valore è intero, float altrimenti),
quindi confrontabile con gli indici delle scene già viste dai modelli. `digest_problema` aggiunge i punti segnati con il
loro ruolo (le premesse), senza lettere né nomi né stile.

**Domande** (`domande`), in inglese e uguali in tutte le condizioni d'inferenza:
- lettura: «What are the coordinates of point X?», lo stesso testo del compito coords del pilota, su uno dei quattro
  punti (un fatto visivo necessario alla soluzione);
- somma o prodotto delle ascisse delle intersezioni, con la precisazione che f e g sono funzioni su tutti i reali,
  anche se un'intersezione cade fuori dalla figura.
Le premesse leggibili dalla figura (`premesse`) sono il testo della condizione trascritta: quale grafico è la parabola e
quale la retta, i punti segnati con le coordinate e il ruolo; niente equazioni, metodo o risposta. `soluzione` è la
derivazione breve con i numeri intermedi, ricontrollata da `algebra_grafico_verifica` dalle sole premesse.

**Controfattuali** (`controfattuale`): un solo fatto rilevante cambia, cioè una coordinata di un punto segnato, e la
domanda resta identica col gold diverso:
- `pendenza`: A sull'asse y resta, B si sposta in verticale (cambia solo m; il prodotto non cambia);
- `apertura`: V resta, P si sposta in verticale (cambia solo a);
- `vertice`: P resta, V si sposta in verticale (cambiano k e a).
La variante ha lo stesso stile, le stesse lettere e gli stessi nomi; la domanda di lettura chiede il punto spostato.

**Disegno** (`rendi`): piano di synth (R = 6, grafici disegnati per |x|, |y| ≤ R + 1 come synth._draw_function, 600
campioni, stessi colori), tacche a ogni unità con il numero su tutte tranne x = −1 (sull'asse x il −1 si sovrapporrebbe
al −1 dell'asse y: nessun punto segnato ha ascissa −1) e senza la «O». Caratteri più grandi dei sintetici storici
(tacche ≥ 10 pt, lati di 512-640 pixel). Lettere dei punti e nomi dei grafici si collocano nel primo posto libero fra
quelli candidati, senza toccare testi, marcatori, grafici, assi e bordo; se un'etichetta non trova posto la scena si
scarta. `rendi` restituisce l'immagine e il layout di synth._layout con, in più, i tracciati dei grafici in pixel come
sono stati disegnati, che la verifica indipendente usa al posto delle formule.

I generatori storici (synth, pilota1) non cambiano: qui se ne riusano funzioni e convenzioni.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, replace
from fractions import Fraction

from limite_vl import synth

FAMIGLIA = "algebra-grafico"
VERSIONE = 1
R = 6
LIMITE = R + 1  # synth.visible_bound: tratto disegnato per |x|, |y| <= R + 1
CAMPIONI = 600  # come synth._draw_function
NOMI = ("f", "g")
LETTERE = tuple(c for c in synth.LETTERS if c not in "FG")  # niente F e G: i grafici si chiamano f e g
LETTERE_CASUALI = tuple(c for c in LETTERE if c != "V")  # V solo nel controllo, dove segna il vertice: altrove sarebbe un falso indizio
RUOLI = ("vertice", "parabola", "retta_1", "retta_2")  # V, P, A, B
COMPITI = ("lettura", "somma", "prodotto")
ALGEBRICI = ("somma", "prodotto")
TIPI_CONTROFATTUALE = ("pendenza", "apertura", "vertice")
ASSE_X_SENZA_NUMERO = (-1,)  # tacche dell'asse x senza numero (sovrapposizione col -1 dell'asse y)
DISTANZA_MIN_PUNTI = 2.5  # unità: fra due punti segnati
SEPARAZIONE_RADICI = 0.6  # synth_check.CLOSE_ROOTS
MAX_GOLD = 30
FONT_TACCHE = 3  # le tacche hanno il carattere della scena meno 3 punti

DOMANDA_LETTURA = "What are the coordinates of point {p}?"
DOMANDA_ALGEBRICA = ("What is the {op} of the x-coordinates of the intersection points of the graphs of f and g? Treat f "
                     "and g as functions defined for all real x, including any intersection outside the plotted area.")
OPERAZIONE = {"somma": "sum", "prodotto": "product"}


# ---------------------------------------------------------------- frazioni e forme canoniche

def frazione_testo(q: Fraction) -> str:
    """Gold esatto: intero o p/q ridotta col segno davanti."""
    q = Fraction(q)
    return str(q.numerator) if q.denominator == 1 else f"{q.numerator}/{q.denominator}"


def numero_synth(q: Fraction):
    """Valore nella forma delle specifiche di synth (int se intero, float se il float è esatto, come 0.5 e 0.25), per
    pilota1.instance; altrimenti il testo «p/q», che nessuna specifica di synth contiene."""
    q = Fraction(q)
    if q.denominator == 1:
        return int(q)
    value = float(q)
    return value if Fraction(value) == q else frazione_testo(q)


def numero_testo(v: int) -> str:
    return str(int(v))  # trattino meno ASCII, come nelle tacche disegnate


def punto_testo(x: int, y: int) -> str:
    return f"({numero_testo(x)}, {numero_testo(y)})"


def canonico(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_testo(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def quadrato_razionale(q: Fraction) -> bool:
    q = Fraction(q)
    if q < 0:
        return False
    n, d = q.numerator, q.denominator
    return math.isqrt(n) ** 2 == n and math.isqrt(d) ** 2 == d


# ---------------------------------------------------------------- istanza

@dataclass(frozen=True)
class Istanza:
    """Premesse di un'istanza: punti segnati (interi) con il loro ruolo, nomi dei grafici, lettere, stile."""
    V: tuple[int, int]
    P: tuple[int, int]
    A: tuple[int, int]
    B: tuple[int, int]
    nome_parabola: str = "f"
    lettere: tuple[str, str, str, str] = ("V", "P", "A", "B")
    stile: dict = field(default_factory=dict, compare=False, hash=False)

    # coefficienti esatti
    @property
    def h(self) -> int:
        return self.V[0]

    @property
    def k(self) -> int:
        return self.V[1]

    @property
    def a(self) -> Fraction:
        dx = self.P[0] - self.V[0]
        if dx == 0:
            raise ValueError("P ha l'ascissa del vertice")
        return Fraction(self.P[1] - self.V[1], dx * dx)

    @property
    def m(self) -> Fraction:
        dx = self.B[0] - self.A[0]
        if dx == 0:
            raise ValueError("A e B hanno la stessa ascissa")
        return Fraction(self.B[1] - self.A[1], dx)

    @property
    def c(self) -> Fraction:
        return self.A[1] - self.m * self.A[0]

    @property
    def nome_retta(self) -> str:
        return NOMI[1] if self.nome_parabola == NOMI[0] else NOMI[0]

    def punti(self) -> dict[str, tuple[int, int]]:
        """ruolo -> punto."""
        return dict(zip(RUOLI, (self.V, self.P, self.A, self.B)))

    def lettera(self, ruolo: str) -> str:
        return self.lettere[RUOLI.index(ruolo)]

    def parabola(self, x) -> Fraction:
        return self.a * (x - self.h) ** 2 + self.k

    def retta(self, x) -> Fraction:
        return self.m * x + self.c

    def differenza(self) -> tuple[Fraction, Fraction, Fraction]:
        """(A2, A1, A0) di f(x) − g(x) con f la parabola: A2 x² + A1 x + A0."""
        a, h, k, m, c = self.a, self.h, self.k, self.m, self.c
        return a, -2 * a * h - m, a * h * h + k - c

    def discriminante(self) -> Fraction:
        a2, a1, a0 = self.differenza()
        return a1 * a1 - 4 * a2 * a0

    def somma(self) -> Fraction:
        a2, a1, _ = self.differenza()
        return -a1 / a2

    def prodotto(self) -> Fraction:
        a2, _, a0 = self.differenza()
        return a0 / a2

    def radici(self) -> tuple[float, float]:
        a2, a1, a0 = (float(v) for v in self.differenza())
        d = math.sqrt(float(self.discriminante()))
        return tuple(sorted(((-a1 - d) / (2 * a2), (-a1 + d) / (2 * a2))))

    def intersezioni(self) -> list[dict]:
        out = []
        for x in self.radici():
            y = float(self.retta(Fraction(x)))
            out.append({"x": x, "y": y, "nella_figura": abs(x) <= LIMITE and abs(y) <= LIMITE})
        return out


def gold(ist: Istanza, compito: str, ruolo: str | None = None) -> str:
    if compito == "somma":
        return frazione_testo(ist.somma())
    if compito == "prodotto":
        return frazione_testo(ist.prodotto())
    if compito == "lettura":
        return punto_testo(*ist.punti()[ruolo])
    raise ValueError(f"compito {compito!r}")


def domanda(ist: Istanza, compito: str, ruolo: str | None = None) -> str:
    if compito == "lettura":
        return DOMANDA_LETTURA.format(p=ist.lettera(ruolo))
    return DOMANDA_ALGEBRICA.format(op=OPERAZIONE[compito])


def premesse(ist: Istanza) -> str:
    """Premesse leggibili dalla figura, in inglese, senza equazioni, metodo né risposta: f per prima."""
    V, P, A, B = (ist.lettera(r) for r in RUOLI)
    par = (f"{ist.nome_parabola} is a parabola with vertex {V}{punto_testo(*ist.V)} that also passes through "
           f"{P}{punto_testo(*ist.P)}.")
    ret = f"{ist.nome_retta} is a line through {A}{punto_testo(*ist.A)} and {B}{punto_testo(*ist.B)}."
    return " ".join((par, ret) if ist.nome_parabola == "f" else (ret, par))


def soluzione(ist: Istanza) -> dict:
    """Derivazione breve con i numeri intermedi (testo e valori), dalle sole premesse."""
    a, h, k, m, c = ist.a, ist.h, ist.k, ist.m, ist.c
    a2, a1, a0 = ist.differenza()
    b2, c2 = -2 * a * h, a * h * h + k
    V, P, A, B = (ist.lettera(r) for r in RUOLI)
    fp, gr = ist.nome_parabola, ist.nome_retta
    q = frazione_testo
    testo = (f"From the vertex {V}{punto_testo(*ist.V)} and {P}{punto_testo(*ist.P)}: a = ({ist.P[1]} - ({k}))/"
             f"({ist.P[0]} - ({h}))^2 = {q(a)}, so {fp}(x) = {q(a)}(x - ({h}))^2 + ({k}) = {q(a)}x^2 + ({q(b2)})x + "
             f"({q(c2)}). From {A}{punto_testo(*ist.A)} and {B}{punto_testo(*ist.B)}: slope = {q(m)}, intercept = "
             f"{q(c)}, so {gr}(x) = {q(m)}x + ({q(c)}). {fp}(x) = {gr}(x) gives {q(a2)}x^2 + ({q(a1)})x + ({q(a0)}) = 0, "
             f"discriminant {q(ist.discriminante())} > 0, two distinct real roots. Sum of the roots = {q(ist.somma())}, "
             f"product = {q(ist.prodotto())}.")
    valori = {"a": q(a), "h": h, "k": k, "parabola_espansa": [q(a), q(b2), q(c2)], "m": q(m), "c": q(c),
              "differenza": [q(a2), q(a1), q(a0)], "discriminante": q(ist.discriminante()), "somma": q(ist.somma()),
              "prodotto": q(ist.prodotto())}
    return {"testo": testo, "valori": valori}


def geometria(ist: Istanza) -> dict:
    """Forma di pilota1.instance per due grafici (coppia non ordinata delle formule, senza nomi, punti e stile)."""
    curves = [["parabola", numero_synth(ist.a), ist.h, ist.k], ["line", numero_synth(ist.m), numero_synth(ist.c)]]
    return {"family": "function", "curves": sorted(curves)}


def digest_geometria(ist: Istanza) -> str:
    return sha256_testo(canonico(geometria(ist)))


def problema(ist: Istanza) -> dict:
    """Geometria più premesse (punti con ruolo), senza lettere, nomi e stile."""
    return {"famiglia": FAMIGLIA, "geometria": geometria(ist),
            "punti": {r: list(p) for r, p in ist.punti().items()}}


def digest_problema(ist: Istanza) -> str:
    return sha256_testo(canonico(problema(ist)))


def _valore_disegno(q: Fraction):
    return int(q) if q.denominator == 1 else float(q)


def curve_synth(ist: Istanza) -> list[dict]:
    """I due grafici nel formato di synth (kind, name, coefficienti numerici per il disegno), nell'ordine f, g."""
    par = {"kind": "parabola", "name": ist.nome_parabola, "a": _valore_disegno(ist.a), "h": ist.h, "k": ist.k}
    ret = {"kind": "line", "name": ist.nome_retta, "a": _valore_disegno(ist.m), "b": _valore_disegno(ist.c)}
    return sorted((par, ret), key=lambda c: c["name"])


def specifica(ist: Istanza) -> dict:
    """Stato esatto della scena (JSON): premesse, coefficienti esatti come testo, stile."""
    return {"famiglia": FAMIGLIA, "versione": VERSIONE, "R": R, "nome_parabola": ist.nome_parabola,
            "nome_retta": ist.nome_retta, "punti": {r: list(p) for r, p in ist.punti().items()},
            "lettere": dict(zip(RUOLI, ist.lettere)),
            "coefficienti": {"a": frazione_testo(ist.a), "h": ist.h, "k": ist.k, "m": frazione_testo(ist.m),
                             "c": frazione_testo(ist.c)},
            "stile": dict(ist.stile)}


def da_specifica(spec: dict) -> Istanza:
    if spec.get("famiglia") != FAMIGLIA or spec.get("versione") != VERSIONE:
        raise ValueError(f"specifica di {spec.get('famiglia')!r} versione {spec.get('versione')!r}")
    p = spec["punti"]
    ist = Istanza(V=tuple(p["vertice"]), P=tuple(p["parabola"]), A=tuple(p["retta_1"]), B=tuple(p["retta_2"]),
                  nome_parabola=spec["nome_parabola"], lettere=tuple(spec["lettere"][r] for r in RUOLI),
                  stile=dict(spec["stile"]))
    coeff = {"a": frazione_testo(ist.a), "h": ist.h, "k": ist.k, "m": frazione_testo(ist.m), "c": frazione_testo(ist.c)}
    if coeff != spec["coefficienti"]:
        raise ValueError(f"coefficienti registrati {spec['coefficienti']} diversi da quelli delle premesse {coeff}")
    return ist


# ---------------------------------------------------------------- vincoli matematici

def problemi_matematici(ist: Istanza) -> list[str]:
    """Motivi per cui l'istanza non entra nel lotto (lista vuota se ammessa). Solo premesse e coefficienti esatti."""
    out = []
    pts = ist.punti()
    for r, (x, y) in pts.items():
        if not (-R <= x <= R and -R <= y <= R):
            out.append(f"{r} fuori dalle tacche")
        if x in ASSE_X_SENZA_NUMERO:
            out.append(f"{r} con ascissa {x}, senza numero sull'asse x")
        if (x, y) == (0, 0):
            out.append(f"{r} nell'origine")
    vals = list(pts.values())
    for i in range(4):
        for j in range(i + 1, 4):
            if math.dist(vals[i], vals[j]) < DISTANZA_MIN_PUNTI:
                out.append(f"{RUOLI[i]} e {RUOLI[j]} a meno di {DISTANZA_MIN_PUNTI}")
    if len(set(ist.lettere)) != 4 or any(l not in LETTERE for l in ist.lettere):
        out.append("lettere non valide")
    if ist.nome_parabola not in NOMI:
        out.append("nome della parabola non valido")
    if ist.P[0] == ist.V[0] or ist.A[0] == ist.B[0]:
        return out + ["punti che non determinano i grafici"]
    if ist.m == 0:
        out.append("retta orizzontale")
    # i punti di un grafico non stanno sull'altro (sarebbero intersezioni segnate)
    for r in ("vertice", "parabola"):
        if ist.retta(pts[r][0]) == pts[r][1]:
            out.append(f"{r} anche sulla retta")
    for r in ("retta_1", "retta_2"):
        if ist.parabola(pts[r][0]) == pts[r][1]:
            out.append(f"{r} anche sulla parabola")
    d = ist.discriminante()
    if d <= 0:
        return out + ["meno di due intersezioni reali distinte"]
    if quadrato_razionale(d):
        out.append("intersezioni razionali (si leggerebbero dal disegno)")
    x1, x2 = ist.radici()
    if x2 - x1 < SEPARAZIONE_RADICI:
        out.append("intersezioni troppo vicine")
    for q in (ist.somma(), ist.prodotto()):
        if abs(q) > MAX_GOLD or q.denominator > 2:
            out.append(f"gold {frazione_testo(q)} fuori dai limiti")
    return out


# ---------------------------------------------------------------- stile

def stile(rng) -> dict:
    """Stile della scena: come synth._style, con caratteri e lati più grandi (lati 512-640, griglie di patch pari)."""
    return {"lw": round(rng.uniform(1.0, 2.2), 2), "font": rng.randint(13, 16),
            "font_family": rng.choice(["DejaVu Sans", "DejaVu Serif"]),
            "width": 32 * rng.randint(16, 20), "height": 32 * rng.randint(16, 20)}


def colori(st: dict) -> tuple[str, str]:
    """Colori di f e g, come synth._draw_function."""
    return ("black", "black") if st["lw"] < 1.5 else ("black", "#1f4e9c")


# ---------------------------------------------------------------- controfattuali

def controfattuale(ist: Istanza, tipo: str, nuovo: int) -> Istanza:
    """Variante con una sola coordinata cambiata: `nuovo` è la nuova ordinata del punto che si sposta."""
    if tipo == "pendenza":
        if ist.A[0] != 0:
            raise ValueError("pendenza: A deve stare sull'asse y, così l'intercetta resta")
        return replace(ist, B=(ist.B[0], nuovo))
    if tipo == "apertura":
        return replace(ist, P=(ist.P[0], nuovo))
    if tipo == "vertice":
        return replace(ist, V=(ist.V[0], nuovo))
    raise ValueError(f"tipo di controfattuale {tipo!r}")


RUOLO_SPOSTATO = {"pendenza": "retta_2", "apertura": "parabola", "vertice": "vertice"}


def fatti_cambiati(a: Istanza, b: Istanza) -> list[str]:
    """Coordinate dei punti segnati diverse fra due istanze (nomi «ruolo.x»/«ruolo.y»), più nomi e lettere."""
    out = []
    for r in RUOLI:
        pa, pb = a.punti()[r], b.punti()[r]
        out += [f"{r}.{ax}" for ax, u, v in (("x", pa[0], pb[0]), ("y", pa[1], pb[1])) if u != v]
    if a.nome_parabola != b.nome_parabola:
        out.append("nomi")
    if a.lettere != b.lettere:
        out.append("lettere")
    if a.stile != b.stile:
        out.append("stile")
    return out


# ---------------------------------------------------------------- disegno

def _rect_segment(rect, p, q) -> bool:
    """Il segmento pq interseca il rettangolo (x0, y0, x1, y1)?"""
    x0, y0, x1, y1 = rect
    (px, py), (qx, qy) = p, q
    if max(px, qx) < x0 or min(px, qx) > x1 or max(py, qy) < y0 or min(py, qy) > y1:
        return False
    if x0 <= px <= x1 and y0 <= py <= y1 or x0 <= qx <= x1 and y0 <= qy <= y1:
        return True

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def inter(a, b, c, d):
        d1, d2, d3, d4 = cross(c, d, a), cross(c, d, b), cross(a, b, c), cross(a, b, d)
        return (d1 > 0) != (d2 > 0) and (d3 > 0) != (d4 > 0)

    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return any(inter(p, q, corners[i], corners[(i + 1) % 4]) for i in range(4))


def _rect_rect(a, b) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _rect_circle(rect, c, r) -> bool:
    x0, y0, x1, y1 = rect
    dx = max(x0 - c[0], 0, c[0] - x1)
    dy = max(y0 - c[1], 0, c[1] - y1)
    return dx * dx + dy * dy < r * r


def _pad(rect, p):
    return (rect[0] - p, rect[1] - p, rect[2] + p, rect[3] + p)


def _dist_rect_polyline(rect, pts) -> float:
    """Distanza minima fra un rettangolo e i vertici di una spezzata (approssimazione sui campioni fitti)."""
    best = math.inf
    for p in pts:
        if p is None:
            continue
        dx = max(rect[0] - p[0], 0, p[0] - rect[2])
        dy = max(rect[1] - p[1], 0, p[1] - rect[3])
        best = min(best, math.hypot(dx, dy))
    return best


PAD_ETICHETTE = 3.0  # pixel liberi attorno a un'etichetta
DIREZIONI = (("left", "bottom", 1, 1), ("right", "bottom", -1, 1), ("left", "top", 1, -1), ("right", "top", -1, -1),
             ("left", "center", 1, 0), ("right", "center", -1, 0), ("center", "bottom", 0, 1),
             ("center", "top", 0, -1))  # NE, NW, SE, SW, E, W, N, S
ASCISSE_NOMI = (4.5, -4.5, 3.5, -3.5, 5.5, -5.5, 2.5, -2.5, 1.5, -1.5, 6.0, -6.0)
NOME_VICINO_PX = 14.0  # un nome sta a non più di così dal suo grafico...
NOME_LONTANO_PX = 24.0  # ...e ad almeno così dall'altro


def rendi(ist: Istanza):
    """(PIL.Image RGB, layout): il layout di synth._layout più `tracciati` (pixel dei campioni disegnati di ogni
    grafico, None dove il tratto è tolto), `raggio_marcatori_px` ed `etichette_collocate` (direzione scelta).
    ValueError se un'etichetta non trova un posto libero."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image

    st = ist.stile
    w, h = st["width"], st["height"]
    lw, fs, fam = st["lw"], st["font"], st["font_family"]
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    try:
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        ax.set_xlim(-R - 1.5, R + 1.5)
        ax.set_ylim(-R - 1.5, R + 1.5)
        ax.set_aspect("equal", adjustable="box", anchor="C")
        ax.apply_aspect()
        renderer = fig.canvas.get_renderer()
        cw, ch = fig.canvas.get_width_height()

        def to_px(x, y):
            X, Y = ax.transData.transform((x, y))
            return float(X), float(ch - Y)

        def bbox(artist):
            b = artist.get_window_extent(renderer)
            return (b.x0, ch - b.y1, b.x1, ch - b.y0)

        # assi come synth._draw_axes, tacche a ogni unità, numeri su tutte tranne ASSE_X_SENZA_NUMERO, niente «O»
        ax.annotate("", xy=(R + 1, 0), xytext=(-R - 1, 0), arrowprops={"arrowstyle": "->", "lw": lw * 0.8},
                    annotation_clip=False, gid="axis:x")
        ax.annotate("", xy=(0, R + 1), xytext=(0, -R - 1), arrowprops={"arrowstyle": "->", "lw": lw * 0.8},
                    annotation_clip=False, gid="axis:y")
        texts = [ax.text(R + 0.9, -0.7, "x", fontsize=fs, family=fam, style="italic", gid="axis_label:x"),
                 ax.text(0.3, R + 0.7, "y", fontsize=fs, family=fam, style="italic", gid="axis_label:y")]
        segments = [(to_px(-R - 1, 0), to_px(R + 1, 0)), (to_px(0, -R - 1), to_px(0, R + 1))]
        for t in range(-R, R + 1):
            if t == 0:
                continue
            ax.plot([t, t], [-0.12, 0.12], color="black", lw=lw * 0.6, gid="tick")
            ax.plot([-0.12, 0.12], [t, t], color="black", lw=lw * 0.6, gid="tick")
            if t not in ASSE_X_SENZA_NUMERO:
                texts.append(ax.text(t, -0.55, str(t), fontsize=fs - FONT_TACCHE, ha="center", va="top", family=fam,
                                     gid=f"tick_label:x:{t}"))
            texts.append(ax.text(-0.3, t, str(t), fontsize=fs - FONT_TACCHE, ha="right", va="center", family=fam,
                                 gid=f"tick_label:y:{t}"))
        # grafici come synth._draw_function
        xs = np.linspace(-LIMITE, LIMITE, CAMPIONI)
        tracciati, col = {}, dict(zip(NOMI, colori(st)))
        for c in curve_synth(ist):
            ys = np.array([synth._curve_value(c, float(x)) for x in xs])
            ys[np.abs(ys) > LIMITE] = np.nan
            (line,) = ax.plot(xs, ys, color=col[c["name"]], lw=lw, gid=f"curve:{c['name']}")
            line.drawn_ylim = float(LIMITE)
            tracciati[c["name"]] = [None if y != y else list(to_px(float(x), float(y))) for x, y in zip(xs, ys)]
        # punti segnati
        ms = 5 + lw
        radius = ms * fig.dpi / 72 / 2
        centers = {}
        for r, (x, y) in ist.punti().items():
            ax.plot(x, y, "o", color="black", ms=ms, zorder=5, gid=f"point:{ist.lettera(r)}")
            centers[ist.lettera(r)] = to_px(x, y)
        placed = [bbox(t) for t in texts]
        limits = (2.0, 2.0, cw - 2.0, ch - 2.0)
        curve_pts = [p for pts in tracciati.values() for p in pts]
        curve_segs = [(pts[i], pts[i + 1]) for pts in tracciati.values() for i in range(len(pts) - 1)
                      if pts[i] is not None and pts[i + 1] is not None]

        def free(rect, own_marker=None) -> bool:
            if not (rect[0] >= limits[0] and rect[1] >= limits[1] and rect[2] <= limits[2] and rect[3] <= limits[3]):
                return False
            pad = _pad(rect, PAD_ETICHETTE)
            if any(_rect_rect(pad, b) for b in placed):
                return False
            if any(_rect_circle(pad, c, radius + 1.0) for name, c in centers.items() if name != own_marker):
                return False
            if any(_rect_segment(pad, p, q) for p, q in segments):
                return False
            if any(_rect_segment(pad, p, q) for p, q in curve_segs):
                return False
            return True

        chosen = {}
        for r in RUOLI:  # lettere dei punti
            name = ist.lettera(r)
            x, y = ist.punti()[r]
            cx, cy = centers[name]
            gap = radius + 3.0
            ok = False
            for ha, va, sx, sy in DIREZIONI:
                X, Y = cx + sx * gap, cy - sy * gap  # pixel dell'immagine: y verso il basso
                dx, dy = ax.transData.inverted().transform((X, ch - Y))
                t = ax.text(float(dx), float(dy), name, fontsize=fs, family=fam, ha=ha, va=va, zorder=6,
                            gid=f"label:{name}")
                rect = bbox(t)
                if free(rect, own_marker=name):
                    placed.append(rect)
                    chosen[name] = f"{ha}/{va}"
                    ok = True
                    break
                t.remove()
            if not ok:
                raise ValueError(f"nessun posto libero per la lettera {name}")
        for c in curve_synth(ist):  # nomi dei grafici, vicino al proprio e lontano dall'altro
            own = [p for p in tracciati[c["name"]] if p is not None]
            other = [p for n, pts in tracciati.items() if n != c["name"] for p in pts if p is not None]
            ok = False
            for x0 in ASCISSE_NOMI:
                y0 = synth._curve_value(c, x0)
                if abs(y0) > R - 0.5:
                    continue
                px0, py0 = to_px(x0, y0)
                for ha, va, sx, sy in DIREZIONI[:4]:
                    X, Y = px0 + sx * 6.0, py0 - sy * 6.0
                    dx, dy = ax.transData.inverted().transform((X, ch - Y))
                    t = ax.text(float(dx), float(dy), c["name"], fontsize=fs, family=fam, style="italic",
                                color=col[c["name"]], ha=ha, va=va, zorder=6, gid=f"curve_label:{c['name']}")
                    rect = bbox(t)
                    if free(rect) and _dist_rect_polyline(rect, own) <= NOME_VICINO_PX \
                            and _dist_rect_polyline(rect, other) >= NOME_LONTANO_PX:
                        placed.append(rect)
                        chosen[c["name"]] = f"x={x0} {ha}/{va}"
                        ok = True
                        break
                    t.remove()
                if ok:
                    break
            if not ok:
                raise ValueError(f"nessun posto libero per il nome {c['name']}")
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        layout = synth._layout(fig, ax, (w, h))
    finally:
        plt.close(fig)
    image = Image.fromarray(rgb)
    if image.size != (w, h):
        raise ValueError(f"immagine {image.size}, attesa {(w, h)}")
    layout["tracciati"] = {n: [None if p is None else [round(p[0], 3), round(p[1], 3)] for p in pts]
                           for n, pts in tracciati.items()}
    layout["raggio_marcatori_px"] = round(radius, 3)
    layout["etichette_collocate"] = chosen
    return image, layout


# ---------------------------------------------------------------- campionamento e composizione del lotto

APERTURE = tuple(Fraction(s * n, d) for s in (1, -1) for n, d in ((1, 4), (1, 2), (1, 1), (2, 1)))
PENDENZE = tuple(Fraction(s * n, d) for s in (1, -1) for n, d in ((1, 2), (1, 1), (2, 1), (3, 1)))
ASCISSE_PUNTI = tuple(x for x in range(-R, R + 1) if x not in ASSE_X_SENZA_NUMERO)
CONTROLLO = {"V": (1, -4), "P": (4, 5), "A": (0, -1), "B": (2, 3), "tipo": "pendenza", "nuovo": 1, "compito": "somma"}
# f(x) = (x − 1)² − 4 e g(x) = 2x − 1 (somma 4, prodotto −2); con pendenza 1 la somma è 3 e il prodotto resta −2


def campiona(chiave: str, asse_y: bool | None = None) -> Istanza | None:
    """Istanza candidata dal generatore della chiave (synth.rng_for), o None se l'estrazione non dà punti validi.
    asse_y=True mette A sull'asse y (serve ai controfattuali di pendenza); None lo decide il generatore (1/3)."""
    rng = synth.rng_for(f"{FAMIGLIA}/{chiave}")
    a = rng.choice(APERTURE)
    h, k = rng.choice([x for x in range(-4, 5) if x not in ASSE_X_SENZA_NUMERO]), rng.randint(-5, 5)
    ds = [d for d in (-4, -3, -2, -1, 1, 2, 3, 4) if (a * d * d).denominator == 1 and 1 <= abs(a * d * d) <= 11
          and -R <= h + d <= R and h + d not in ASSE_X_SENZA_NUMERO and -R <= k + a * d * d <= R]
    if not ds:
        return None
    d = rng.choice(ds)
    P = (h + d, int(k + a * d * d))
    m = rng.choice(PENDENZE)
    on_axis = (rng.random() < 1 / 3) if asse_y is None else asse_y
    xa = 0 if on_axis else rng.choice([x for x in ASCISSE_PUNTI if x != 0])
    ya = rng.randint(-R, R)
    steps = [dx for dx in (-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6) if (m * dx).denominator == 1
             and -R <= xa + dx <= R and xa + dx not in ASSE_X_SENZA_NUMERO and -R <= ya + m * dx <= R]
    if not steps:
        return None
    dx = rng.choice(steps)
    B = (xa + dx, int(ya + m * dx))
    nome = "f" if rng.random() < 0.5 else "g"
    lettere = tuple(rng.sample(LETTERE_CASUALI, 4))
    return Istanza(V=(h, k), P=P, A=(xa, ya), B=B, nome_parabola=nome, lettere=lettere, stile=stile(rng))


def nuovi_valori(ist: Istanza, tipo: str) -> list[int]:
    """Ordinate candidate del punto che si sposta, dalla più vicina alla più lontana (a pari distanza la minore)."""
    old = ist.punti()[RUOLO_SPOSTATO[tipo]][1]
    return sorted((y for y in range(-R, R + 1) if y != old), key=lambda y: (abs(y - old), y))


def finestra(ist: Istanza) -> str:
    """"dentro" se entrambe le intersezioni cadono nel tratto disegnato, "una_fuori" o "fuori" altrimenti."""
    n = sum(p["nella_figura"] for p in ist.intersezioni())
    return {2: "dentro", 1: "una_fuori", 0: "fuori"}[n]


@dataclass
class Piano:
    """Quote registrate del lotto (scheda §28.2)."""
    basi: int = 24
    controfattuali: tuple = (  # (indice della base, tipo); il compito algebrico è quello della base (pari somma)
        (0, "pendenza"), (2, "pendenza"), (4, "apertura"), (6, "apertura"),
        (1, "apertura"), (3, "apertura"), (5, "vertice"), (7, "vertice"))
    finestre: dict = field(default_factory=lambda: {"dentro": 12, "una_fuori": 12})
    max_meta: int = 6  # basi col gold algebrico non intero (denominatore 2)
    prova: int = 6  # istanze della prova tecnica, fuori dal lotto
    tentativi: int = 20000


def compito_base(i: int) -> str:
    return "somma" if i % 2 == 0 else "prodotto"


def ruolo_letto(i: int, tipo_cf: str | None) -> str:
    """Punto della domanda di lettura: quello spostato nelle coppie, altrimenti a turno V, P, A, B."""
    return RUOLO_SPOSTATO[tipo_cf] if tipo_cf else RUOLI[i % 4]


def componi(valida, escluse: set[str] = frozenset(), piano: Piano | None = None, registro=None) -> dict:
    """Composizione deterministica del lotto e della prova tecnica.

    `valida(ist)` -> lista di problemi della resa e della verifica indipendente (vuota se l'istanza è ammessa);
    `escluse`: digest di geometria da non usare (scene viste da C3, insiemi riservati). Il controllo noto (CONTROLLO) è
    la base 0 anche se la sua geometria è fra le escluse (si segnala dopo); il suo stile è il primo, nell'ordine delle
    chiavi «controllo-stile-<j>», con cui base e variante passano `valida`. Le altre basi vengono dal flusso delle
    chiavi «base-<i>» nell'ordine, accettate se: problemi_matematici vuoto, `valida` vuoto, geometria nuova (non fra le
    escluse né già usata), quota della finestra e dei gold non interi libera; le basi con un controfattuale anche se
    esiste una variante del tipo previsto che cambia il gold del loro compito (prima ordinata valida in nuovi_valori).
    La prova tecnica prende poi PROVA istanze dalle chiavi «prova-<i>», con le stesse regole e geometrie diverse da
    tutte quelle del lotto. Restituisce basi, varianti, prova e scarti contati per motivo.

    **Chiavi.** La chiave del tentativo si conserva quando l'istanza viene accettata: `chiavi_basi[i]` per basi[i]
    («controllo» per la base 0, il cui stile viene da `chiave_stile_controllo`), `chiavi_prova[i]` per prova[i]. Sono le
    chiavi da esportare: `campiona(chiavi_prova[i])` rigenera prova[i]; `campiona(chiavi_basi[i], asse_y=True)` rigenera
    una base con controfattuale di pendenza, `campiona(chiavi_basi[i])` le altre. Nel pacchetto sviluppo-1 (job 32727)
    l'esportazione registrava per la prova la posizione («prova-5») invece della chiave («prova-00342»): scheda §28.10."""
    piano = piano or Piano()
    cf_of = dict(piano.controfattuali)
    used: set[str] = set()
    scarti: dict[str, int] = {}
    finestre = {w: 0 for w in piano.finestre}
    meta = 0

    def scarta(why: str) -> None:
        scarti[why] = scarti.get(why, 0) + 1

    def ammessa(ist: Istanza, controllo: bool = False) -> list[str]:
        out = problemi_matematici(ist)
        if out:
            return out
        d = digest_geometria(ist)
        if not controllo and d in escluse:
            return ["geometria esclusa (vista da C3 o riservata)"]
        if d in used:
            return ["geometria già nel lotto"]
        return valida(ist)

    def variante(ist: Istanza, tipo: str, compito: str) -> Istanza | None:
        if tipo == "pendenza" and ist.A[0] != 0:
            return None
        for y in nuovi_valori(ist, tipo):
            v = controfattuale(ist, tipo, y)
            try:
                if gold(v, compito) == gold(ist, compito):
                    continue
            except (ValueError, ZeroDivisionError):
                continue
            if not ammessa(v):
                return v
        return None

    basi, varianti, chiavi_basi = [], {}, []
    # base 0: il controllo noto
    c0, chiave_stile = None, None
    for j in range(200):
        chiave_stile = f"controllo-stile-{j}"
        st = stile(synth.rng_for(f"{FAMIGLIA}/{chiave_stile}"))
        cand = Istanza(V=CONTROLLO["V"], P=CONTROLLO["P"], A=CONTROLLO["A"], B=CONTROLLO["B"], nome_parabola="f",
                       lettere=("V", "P", "A", "B"), stile=st)
        if ammessa(cand, controllo=True):
            continue
        var = controfattuale(cand, CONTROLLO["tipo"], CONTROLLO["nuovo"])
        used.add(digest_geometria(cand))
        if ammessa(var, controllo=True):
            used.discard(digest_geometria(cand))
            continue
        c0 = cand
        varianti[0] = (CONTROLLO["tipo"], var)
        used.add(digest_geometria(var))
        break
    if c0 is None:
        raise RuntimeError("nessuno stile ammette il controllo noto e la sua variante")
    basi.append(c0)
    chiavi_basi.append("controllo")
    finestre[finestra(c0)] = finestre.get(finestra(c0), 0) + 1
    i = 0
    while len(basi) < piano.basi:
        if i >= piano.tentativi:
            raise RuntimeError(f"lotto incompleto dopo {i} tentativi: {len(basi)} basi")
        idx = len(basi)
        tipo = cf_of.get(idx)
        chiave = f"base-{i:05d}"
        ist = campiona(chiave, asse_y=True if tipo == "pendenza" else None)
        i += 1
        if ist is None:
            scarta("estrazione senza punti validi")
            continue
        w = finestra(ist) if ist.P[0] != ist.V[0] and ist.A[0] != ist.B[0] and ist.discriminante() > 0 else None
        if w is None or finestre.get(w, 0) >= piano.finestre.get(w, 0):
            scarta("quota della finestra piena o intersezioni non reali")
            continue
        compito = compito_base(idx)
        q = ist.somma() if compito == "somma" else ist.prodotto()
        if q.denominator != 1 and meta >= piano.max_meta:
            scarta("quota dei gold non interi piena")
            continue
        why = ammessa(ist)
        if why:
            scarta(why[0])
            continue
        used.add(digest_geometria(ist))
        if tipo:
            v = variante(ist, tipo, compito)
            if v is None:
                used.discard(digest_geometria(ist))
                scarta(f"nessuna variante {tipo} valida")
                continue
            varianti[idx] = (tipo, v)
            used.add(digest_geometria(v))
        basi.append(ist)
        chiavi_basi.append(chiave)
        finestre[w] += 1
        meta += q.denominator != 1
        if registro:
            registro(f"base {idx}: chiave {chiave}, {compito}, finestra {w}" + (f", controfattuale {tipo}" if tipo else ""))
    prova, chiavi_prova, j = [], [], 0
    while len(prova) < piano.prova:
        if j >= piano.tentativi:
            raise RuntimeError("prova tecnica incompleta")
        chiave = f"prova-{j:05d}"
        ist = campiona(chiave)
        j += 1
        if ist is None or ammessa(ist):
            continue
        used.add(digest_geometria(ist))
        prova.append(ist)
        chiavi_prova.append(chiave)
        if registro:
            registro(f"prova {len(prova) - 1}: chiave {chiave}")
    return {"basi": basi, "varianti": varianti, "prova": prova, "chiavi_basi": chiavi_basi, "chiavi_prova": chiavi_prova,
            "chiave_stile_controllo": chiave_stile, "scarti": dict(sorted(scarti.items())),
            "tentativi_basi": i, "tentativi_prova": j, "finestre": finestre, "gold_non_interi": meta}
