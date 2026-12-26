"""Controlli del lettore, serializzazione senza chiave e pannelli C3."""
from __future__ import annotations

import re
from fractions import Fraction as Q
from itertools import combinations
from math import comb

from . import algebra_grafico as G, algebra_grafico_correttore as correttore, recupero_pannelli as V
from .recupero_c3 import esigi

SEME = 20261225
VARIANTI = ("S", "V", "T", "VT")
LETTURA = ("Describe both graphs. Give the name and type of each curve, the labels and coordinates "
           "of the vertex and the other marked point on the parabola, and both marked points on the line. "
           "Use sentences such as 'f is a parabola with vertex L(x, y) that also passes through M(x, y).' "
           "and 'g is a line through N(x, y) and O(x, y).' Give only these facts.")
NUM = r"([+-]?\d{1,8}(?:/\d{1,8})?)"
PUNTO = rf"([A-Z])\s*\(\s*{NUM}\s*,\s*{NUM}\s*\)"
PAR = re.compile(rf"([fg]) is a parabola with vertex {PUNTO} that also passes through {PUNTO}")
RET = re.compile(rf"([fg]) is a line through {PUNTO} and {PUNTO}")


def estrai(testo):
    """Grammatica chiusa, nessuna consultazione di nomi/coordinate attesi."""
    parti = " ".join(testo.split()).removesuffix(".").split(". ")
    esigi(len(parti) == 2, "due frasi")
    p, r = ([m.groups() for s in parti if (m := pattern.fullmatch(s))] for pattern in (PAR, RET))
    esigi(len(p) == len(r) == 1 and p[0][0] != r[0][0], "tipi o testo residuo")
    def punto(s, j):
        return s[j], (Q(s[j+1]), Q(s[j+2]))
    v, u = punto(p[0], 1), punto(p[0], 4)
    a, b = sorted([punto(r[0], 1), punto(r[0], 4)], key=lambda t: (t[1], t[0]))
    lettere, xy = zip(v, u, a, b)
    esigi(len(set(lettere)) == 4, "lettere ripetute")
    return G.Istanza(*xy, nome_parabola=p[0][0], lettere=lettere)


def risolvi(i):
    """Due intersezioni reali distinte. Nessun filtro sul disegno o sul valore."""
    (h, k), (u, v), (x, y), (z, w) = i.V, i.P, i.A, i.B
    esigi(u != h and v != k and x != z, "curve non determinate o degeneri")
    a, m = Q(v-k, (u-h)**2), Q(w-y, z-x)
    c = y-m*x
    def d(t):
        return a*(t-h)**2 + k - (w + m*(t-z))
    b, e = (d(1)-d(-1))/2, d(0)
    esigi(b*b-4*a*e > 0, "dominio")
    esigi(-b/a == 2*h + m/a and e/a == h*h+(k-c)/a, "disaccordo")
    return dict(curve=tuple(map(str, (a, h, k, m, c))), somma=str(-b/a), prodotto=str(e/a))


def ingresso(testo, domanda):
    i = estrai(testo)
    v, p, a, b = [f"{i.lettera(r)}({x}, {y})" for r, (x, y) in i.punti().items()]
    frasi = [f"{i.nome_parabola} is a parabola with vertex {v} that also passes through {p}.",
             f"{i.nome_retta} is a line through {a} and {b}."]
    return " ".join(sorted(frasi)) + "\n" + domanda, risolvi(i)


def integra(parziale, valore, domanda):
    esigi(parziale.count("?") == 1 and re.fullmatch(NUM, valore.strip()), "dato mancante")
    return ingresso(parziale.replace("?", str(Q(valore.strip()))), domanda)


def completa(parziale, generata, domanda):
    """Usa soltanto l'ordinata prodotta, anche quando il suo valore è zero."""
    risposta, motivo = correttore.P.finale(generata)
    esigi(risposta is not None, f"lettura: {motivo}")
    valore, motivo = correttore.valore_razionale(risposta)
    esigi(valore is not None, f"lettura: {motivo}")
    canonico = str(valore)
    esigi(re.fullmatch(NUM, canonico), "lettura: fuori formato")
    return integra(parziale, canonico, domanda)


def valuta(testo, op, vera, risposta=None):
    """Solo scoring a valle. Un errore di campo può lasciare invariata la soluzione."""
    try:
        i = estrai(testo)
        r = risolvi(i)
    except (ValueError, ZeroDivisionError) as err:
        return dict(astensione=str(err), sufficiente=False, implicata=None, simbolico=False, solver=False)
    v = estrai(vera)
    gold = risolvi(v)
    return dict(astensione=None, fedele=i == v, lettere=i.lettere == v.lettere,
                punti=i.punti() == v.punti(), nomi=i.nome_parabola == v.nome_parabola,
                equivalente=r["curve"] == gold["curve"], sufficiente=True, implicata=r[op],
                simbolico=r[op] == gold[op], solver=risposta == gold[op], coerente=risposta == r[op])


def procedure(j):
    """Quattro schemi distinti dal 33400. Combinatoria riservata al trasferimento."""
    n = 3 + j
    x = Q(n*n+3, 2*n+1)
    y = (n-2*x)
    esigi(n*x*2 + x == n*n+3 and 2*x+y == n and x-n*y == 3, "sistema")
    yield "sistema", f"For real x and y, 2x + y = {n} and x - {n}y = 3. Find x.", str(x)
    x = Q(n*(n+1)-1, n+1)
    esigi(x/n + Q(1, n*(n+1)) == 1, "frazione")
    yield "frazione", f"Solve x/{n} + 1/{n*(n+1)} = 1 for real x.", str(x)
    x = n+1
    esigi(x*x-2*x == n*n-1 and 2-x < x and (2-x)**2-2*(2-x) == n*n-1, "quadratica")
    yield "quadratica", f"What is the larger real root of x^2 - 2x - {n*n-1} = 0?", str(x)
    esigi(comb(n+1, 3) == len(list(combinations(range(n+1), 3))), "combinatoria")
    yield "combinatoria", f"How many unordered teams of three can be selected from {n+1} distinct people?", str(comb(n+1, 3))


def pannello(rows, traiettoria=False):
    """Un ingresso di lettura per PNG. Le dipendenze su predizioni future restano vuote."""
    from .recupero_c3 import TIPI, impronta, verifica_coppia
    from itertools import groupby

    for fam, gruppo in groupby(rows, lambda r: r["famiglia"]):
        a, b = gruppo
        tipo, j = a["tipo"], a["indice"]
        op, ruolo = TIPI[tipo], G.RUOLO_SPOSTATO[tipo]
        u, v = (G.da_specifica(r["specifica"]) for r in (a, b))
        verifica_coppia(u, v, tipo)
        esigi(u.stile == v.stile and u.lettere == v.lettere and u.nome_parabola == v.nome_parabola
              and a["png"] != b["png"] and V.parziali(u, ruolo) == V.parziali(v, ruolo), "coppia")
        for r, i in ((a, u), (b, v)):
            q = G.domanda(i, op)
            f = G.premesse(i)
            testo, sol = ingresso(f, q)
            y = str(i.punti()[ruolo][1])
            par = V.parziali(i, ruolo)
            esigi(sol[op] == r["gold"][op] and integra(par, y, q) == (testo, sol), "percorso parziale")
            ident = impronta([SEME, r["png"]])[:24]
            griglia = [i.stile[k] for k in ("width", "height")]
            casi = dict(estrazione=LETTURA, ordinata=f"What is the y-coordinate of point {i.lettera(ruolo)}?")
            if j < (1 if traiettoria else 16):
                casi.update(integrata=q, Violetto_testo=testo, bianco=testo,
                            estratta=dict(da="estrazione", domanda=q),
                            parziale=dict(da="ordinata", premesse=par, domanda=q))
                if not traiettoria and j < 4:
                    casi.update(coerente=testo, irrilevante=testo)
                if tipo == "pendenza" and not traiettoria:
                    casi.update(invarianza=G.domanda(i, "prodotto"))
            yield (dict(id=ident, png=r["png"], dimensioni=griglia, casi=casi),
                   dict(id=ident, famiglia=fam, tipo=tipo, membro=r["membro"], operazione=op,
                        gold=sol[op], prodotto=sol["prodotto"], ordinata=y, fatti=f))
