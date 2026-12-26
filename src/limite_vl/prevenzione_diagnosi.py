"""Solo descrittivo. Stadi espliciti del formato di recupero_c3.risposte, nessun effetto sul voto."""
import ast
from fractions import Fraction as R
import re

from . import prevenzione as A
from .recupero_c3 import esigi


def polinomio(s):
    """Piccola grammatica per i membri scritti in x, grado <=2. Coefficienti decrescenti."""
    esigi(len(s) <= 180, "lunghezza")
    s = re.sub(r"\\frac\{([+-]?\d+)\}\{(\d+)\}", r"(\1/\2)", s)
    s = s.replace(" ", "").replace("−", "-").replace("^", "**")
    s = re.sub(r"(?<=[\d)x])(?=[(x])|(?<=\))(?=\d)", "*", s)
    esigi(re.fullmatch(r"[x\d()+*/.-]+", s), "espressione")

    def visita(t):
        if isinstance(t, ast.Constant) and type(t.value) in (int, float):
            literal = ast.get_source_segment(s, t)
            esigi(re.fullmatch(r"\d{1,12}(?:\.\d{1,12})?", literal), "numero")
            return R(0), R(0), R(literal)
        if isinstance(t, ast.Name) and t.id == "x":
            return R(0), R(1), R(0)
        if isinstance(t, ast.UnaryOp) and isinstance(t.op, (ast.USub, ast.UAdd)):
            return tuple((-x if isinstance(t.op, ast.USub) else x) for x in visita(t.operand))
        esigi(isinstance(t, ast.BinOp), "sintassi")
        a, b, c = u = visita(t.left)
        d, e, f = v = visita(t.right)
        if isinstance(t.op, (ast.Add, ast.Sub)):
            return tuple(x+y if isinstance(t.op, ast.Add) else x-y for x, y in zip(u, v))
        if isinstance(t.op, ast.Div):
            esigi(not d and not e and f, "divisore")
            return tuple(x/f for x in u)
        if isinstance(t.op, ast.Pow):
            esigi(not a and v == (0, 0, 2), "quadrato")
            return b*b, 2*b*c, c*c
        esigi(isinstance(t.op, ast.Mult) and not a*d and not (b*d+a*e), "grado")
        return a*f+b*e+c*d, b*f+c*e, c*f
    return visita(ast.parse(s, mode="eval").body)


def leggi(s, scalare=False):
    if s:
        try:
            a, b, c = polinomio(s.strip().rstrip("."))
            if not scalare:
                return a, b, c
            if not a and not b:
                return c
        except (ValueError, SyntaxError, ZeroDivisionError, RecursionError, OverflowError):
            pass
    return None


def funzioni(i):
    return {i.nome_parabola: (i.a, -2*i.a*i.h, i.a*i.h**2+i.k), i.nome_retta: (R(0), i.m, i.c)}


def delta(p):
    a, b, c = p
    return b*b-4*a*c


def normalizza(p):
    if p and p[0]:
        return tuple(v/p[0] for v in p)
    return None


def stato(presente, leggibile, esatto):
    return ("esatto" if esatto else "errato") if leggibile else ("non interpretabile" if presente else "assente")


def analizza(testo, k, voto):
    """Un'unica dichiarazione per stadio. Le forme non riconosciute restano fuori dal denominatore osservabile."""
    vera = A.estrai(k["fatti"])
    attese = funzioni(vera)
    t = testo.strip()
    out = {}
    prima = t.splitlines()[0] if t else ""
    lette = {}
    try:
        letta = A.estrai(prima)
    except (ValueError, ZeroDivisionError):
        out["fatti"] = stato(bool(re.search(r"parabola|line through|vertex", t)), False, False)
    else:
        out["fatti"] = stato(True, True, letta == vera)
        try:
            lette = funzioni(letta)
        except (ValueError, ZeroDivisionError):
            pass
    scritte = {}
    for nome in ("f", "g"):
        # Esclude le uguaglianze fra funzioni nella riga "Setting ...".
        forme = re.findall(rf"(?m)(?:^|,\s*so\s+){nome}\(x\)\s*=\s*([^\n,]+)", t)
        p = leggi(forme[0]) if len(forme) == 1 else None
        stadio = "parabola" if nome == vera.nome_parabola else "retta"
        out[stadio] = stato(bool(forme) or f"so {nome}(" in t, p is not None, p == attese[nome])
        out[stadio+"_dai_fatti"] = (p == lette[nome]) if p and lette else None
        if p:
            scritte[nome] = p
    poli = re.findall(r"(?:gives\s+|^)([^=\n,]*x[^=\n,]*)\s*=\s*0(?:\s*[,.\n]|$)", t, re.M)
    p = leggi(poli[0]) if len(poli) == 1 else None
    vero = vera.differenza()
    esatto = normalizza(p) == normalizza(vero)
    out["polinomio"] = stato(bool(poli) or "Setting" in t, p is not None, esatto)
    out["coeff"] = list(map(str, p)) if p else None
    out["dalle_funzioni"] = None
    if p and len(scritte) == 2:
        diff = tuple(a-b for a,b in zip(scritte["f"], scritte["g"]))
        out["dalle_funzioni"] = normalizza(diff) is not None and normalizza(diff) == normalizza(p)
    dd = re.findall(r"discriminant\s*=?\s*([^<>=,\n]+)", t, re.I)
    d = leggi(dd[0], True) if len(dd) == 1 else None
    # Se il polinomio corretto è stato riscalato, anche il discriminante scala al quadrato.
    atteso = delta(vero)*(p[0]/vero[0])**2 if esatto else delta(vero)
    out["discriminante"] = stato("discriminant" in t.lower(), d is not None, d == atteso)
    out["delta_scritto"] = str(d) if d is not None else None
    out["delta_atteso"] = str(atteso)
    out["delta_dai_coefficienti"] = str(delta(p)) if p else None
    out["delta_coerente"] = d == delta(p) if p and d is not None else None
    vv = re.findall(r"\b(sum|product)\s*=\s*([^=\n]+)=", t, re.I)
    v = leggi(vv[0][1], True) if len(vv) == 1 else None
    somma = k["operazione"] == "somma"
    op = "sum" if somma else "product"
    giusto = v is not None and vv[0][0].lower() == op
    out["viete"] = stato(bool(vv) or "viet" in t.lower(), v is not None, giusto and v == R(k["gold"]))
    out["viete_scritto"] = str(v) if v is not None else None
    out["viete_coerente"] = (giusto and v == (-p[1] if somma else p[2])/p[0]) if normalizza(p) and v is not None else None
    out["conclusione_coerente"] = (str(v) == voto["valore"]) if v is not None and voto["valore"] is not None else None
    return out
