"""Recupero C3. Contratto dei dati, identità delle famiglie e supervisione esatta."""
from __future__ import annotations

from fractions import Fraction

from . import algebra_grafico as G

SEME = 20261223
VARIANTI = "ABC"
TIPI = {"pendenza": "somma", "apertura": "prodotto"}
# (split, modifica, numero di famiglie, lato minimo). Le prime due coppie di
# calibrazione e quattro singole formano il lotto ordinario, poi il lotto lungo.
QUOTE = (("cal", "pendenza", 1, 512), ("cal", "apertura", 1, 512),
         ("cal", "singola", 4, 512), ("cal", "lunga", 8, 608),
         ("fig", "pendenza", 32, 512), ("fig", "apertura", 32, 512),
         ("testo", "singola", 16, 512), ("train", "singola", 1024, 512))


def esigi(ok, motivo):
    if not ok:
        raise ValueError(motivo)


def impronta(obj):
    return G.sha256_testo(G.canonico(obj))


def indici(i):
    """Impedisce anche parenti accidentali fra famiglie.

    Una variazione di pendenza conserva parabola e intercetta, una di
    apertura conserva vertice e retta. I nomi e i punti non distinguono
    ridisegni. Il digest esatto resta quello comune col pilota.
    """
    return {"g/" + G.digest_geometria(i), "p/" + G.digest_problema(i),
            "m/" + impronta([str(i.a), i.h, i.k, str(i.c)]),
            "a/" + impronta([i.h, i.k, str(i.m), str(i.c)])}


def famiglia(istanze):
    return impronta(sorted(G.digest_geometria(i) for i in istanze))


def verifica_coppia(a, b, tipo):
    ruolo = G.RUOLO_SPOSTATO[tipo]
    op = TIPI[tipo]
    esigi(G.fatti_cambiati(a, b) == [ruolo + ".y"], "fatti della coppia")
    esigi(G.domanda(a, op) == G.domanda(b, op) and G.gold(a, op) != G.gold(b, op), "gold della coppia")
    if tipo == "pendenza":
        esigi(a.A[0] == 0 and a.c == b.c and a.prodotto() == b.prodotto(), "invarianza")
    else:
        esigi(a.k != a.c and a.V == b.V, "vertice o intercetta")


def risposte(i, op):
    """Solo il risultato richiesto. EOS e prefill sono gestiti dal processor."""
    esigi(op in G.ALGEBRICI, "operazione")
    pre = G.premesse(i)
    fine = "\\boxed{" + G.gold(i, op) + "}"
    a, b, d = i.differenza()
    u, v = i.P
    (x, y), (z, w) = i.A, i.B
    q = "sum = -(" + str(b) + ")" if op == "somma" else "product = (" + str(d) + ")"
    deriv = (f"a = ({v} - ({i.k}))/({u} - ({i.h}))^2 = {a}, "
             f"so {i.nome_parabola}(x) = ({a})(x - ({i.h}))^2 + ({i.k}).\n"
             f"m = ({w} - ({y}))/({z} - ({x})) = {i.m}, c = {y} - ({i.m})({x}) = {i.c}, "
             f"so {i.nome_retta}(x) = ({i.m})x + ({i.c}).\n"
             f"Setting {i.nome_parabola}(x) = {i.nome_retta}(x) gives "
             f"({a})x^2 + ({b})x + ({d}) = 0, discriminant {i.discriminante()} > 0.\n"
             f"By Vieta, {q}/({a}) = ")
    return {"A": fine, "B": pre + "\n" + fine, "C": pre + "\n" + deriv + fine}


def verifica_risposte(i, op, testi):
    """Sostituzione dei quattro punti e interpolazione in 0, ±1.

    La verifica ricostruisce anche i passaggi in chiaro e le due forme di
    Viète senza richiamare risposte, differenza, soluzione o gold.
    """
    (h, k), (u, v), (x, y), (z, w) = i.V, i.P, i.A, i.B
    a = Fraction(v - k, (u - h)**2)
    m = Fraction(y - w, x - z)
    c = w - z*m
    def scarto(t):
        return a*(t-h)**2 + k - m*t - c
    d = scarto(0)
    b = (scarto(1) - scarto(-1))/2
    delta = b*b - 4*a*d
    esigi((scarto(1)+scarto(-1))/2-d == a and delta > 0 and
          -b/a == 2*h + m/a and d/a == h*h + (k-c)/a, "coefficienti")
    s = op == "somma"
    box = "\\boxed{" + str(-b/a if s else d/a) + "}"
    p, r = i.nome_parabola, i.nome_retta
    pre = G.premesse(i)
    ultima = f"sum = -({b})" if s else f"product = ({d})"
    righe = [pre, f"a = ({v} - ({k}))/({u} - ({h}))^2 = {a}, so {p}(x) = ({a})(x - ({h}))^2 + ({k}).",
             f"m = ({w} - ({y}))/({z} - ({x})) = {m}, c = {y} - ({m})({x}) = {c}, so {r}(x) = ({m})x + ({c}).",
             f"Setting {p}(x) = {r}(x) gives ({a})x^2 + ({b})x + ({d}) = 0, discriminant {delta} > 0.",
             f"By Vieta, {ultima}/({a}) = {box}"]
    esigi(testi == {"A": box, "B": pre+"\n"+box, "C": "\n".join(righe)}, "passaggi o conclusione")


def verifica_famiglia(righe, usati):
    ist = [G.da_specifica(r["specifica"]) for r in righe]
    primo = righe[0]
    tipo = primo["tipo"]
    esigi(len(ist) == (2 if tipo in TIPI else 1), "famiglia incompleta")
    if tipo in TIPI:
        verifica_coppia(*ist, tipo)
    famiglia_id = famiglia(ist)
    nuovi = set()
    for n, (r, i) in enumerate(zip(righe, ist)):
        esigi(not G.problemi_matematici(i) and G.specifica(i) == r["specifica"], "specifica")
        esigi(r["famiglia"] == famiglia_id and r["membro"] == n and
              all(r[k] == primo[k] for k in ("split", "tipo", "indice", "chiave")), "famiglia")
        esigi(r["geometria"] == G.digest_geometria(i) and r["problema"] == G.digest_problema(i), "digest")
        esigi(r["gold"] == {op: G.gold(i, op) for op in G.ALGEBRICI}, "gold")
        chiavi = indici(i) | {"png/" + r["png"]}
        esigi(not chiavi & usati and "png/" + r["png"] not in nuovi, "collisione storica o fra famiglie/split")
        nuovi.update(chiavi)
    usati.update(nuovi)
    return ist
