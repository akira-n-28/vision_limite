"""Formule stampate brevi del campione multimodale (famiglia «formule»): scrittura canonica, regola di confronto delle
trascrizioni, generatore, domande, coppie con una sola modifica e resa con mathtext di matplotlib.

**Regola di confronto** (`stessa_scrittura`). Due trascrizioni valgono uguali se descrivono gli stessi simboli nella
stessa disposizione, cioè se coincidono i loro alberi canonici (`analizza`). Si ignorano solo le differenze che non
cambiano i simboli stampati né la loro disposizione:
- spazi e comandi di spaziatura (`\\,`, `\\;`, `\\quad`, `~`, ...) e comandi di stile (`\\displaystyle`, ...);
- graffe facoltative: `x^2` = `x^{2}`, `\\frac12` = `\\frac{1}{2}`, `{x}^{2}` = `x^2`; un gruppo dentro una sequenza
  si apre (`{ab}c` = `abc`), e un apice dopo un gruppo va sull'ultimo simbolo (`{ab}^2` = `ab^2`);
- ordine di apice e pedice (`x_i^2` = `x^2_i`), `x'` = `x^{\\prime}`;
- dimensione: `\\dfrac`, `\\tfrac` e `\\cfrac` = `\\frac`; `\\left(`, `\\right)`, `\\big(` e simili = `(`, `)`;
- sinonimi che danno lo stesso glifo (`\\le` = `\\leq`, `\\ne` = `\\neq`, `\\not=` = `\\neq`, `\\ast` = `*`, ...) e i
  caratteri Unicode equivalenti (`−` = `-`, `×` = `\\times`, `·` = `\\cdot`, `²` = `^2`, ...);
- delimitatori matematici intorno alla risposta (`$...$`, `\\(...\\)`, `\\[...\\]`).
Tutto il resto conta: `x+x` e `2x` sono scritture diverse, come `2x` e `2\\cdot x`, `x^{21}` e `x^21` (che è x²
seguito da 1), `\\frac{a}{bc}` e `\\frac{ab}{c}`, una lettera in corsivo e la stessa dentro `\\mathrm{}`. Una
trascrizione che non si analizza (graffe sbilanciate, doppio apice, comando senza argomenti) non vale.

**Gold.** La scrittura canonica (`scrivi`): graffe solo dove servono negli apici e nei pedici, sempre negli argomenti di
`\\frac`, spazio solo fra una parola di controllo e una lettera. La sorgente data a mathtext è la stessa formula con
`\\dfrac` al posto di `\\frac` (frazioni a grandezza piena, apici a 0,7 del corpo invece di 0,49): è una variante con la
stessa scrittura, e il record conserva entrambe.

Solo libreria standard per regola, generatore e domande; matplotlib (mathtext, backend Agg), numpy e Pillow solo nella
resa.
"""
from __future__ import annotations

import os
import random
import re
import unicodedata

# ------------------------------------------------------------------------------------------------ regola di confronto

SPAZIATURA = {r"\,", r"\;", r"\:", r"\!", r"\quad", r"\qquad", "\\ ", "~", r"\enspace", r"\thinspace", r"\medspace",
              r"\thickspace", r"\negthinspace", r"\negmedspace", r"\negthickspace"}
SPAZIATURA_ARG = {r"\hspace", r"\vspace", r"\phantom", r"\hphantom", r"\vphantom"}  # col loro argomento
STILE = {r"\displaystyle", r"\textstyle", r"\scriptstyle", r"\scriptscriptstyle", r"\limits", r"\nolimits"}
DIMENSIONE = {r"\left", r"\right", r"\middle", r"\big", r"\Big", r"\bigg", r"\Bigg", r"\bigl", r"\bigr", r"\Bigl",
              r"\Bigr", r"\biggl", r"\biggr", r"\Biggl", r"\Biggr", r"\bigm", r"\Bigm"}
FRAZIONI = {r"\frac", r"\dfrac", r"\tfrac", r"\cfrac"}
FONT_TRASPARENTI = {r"\mathit", r"\mathnormal"}  # corsivo: l'aspetto di default delle lettere
FONT = {r"\mathrm": "rm", r"\text": "rm", r"\textrm": "rm", r"\textnormal": "rm", r"\mathup": "rm",
        r"\mathbf": "bf", r"\textbf": "bf", r"\boldsymbol": "bf", r"\bm": "bf", r"\mathsf": "sf", r"\textsf": "sf",
        r"\mathtt": "tt", r"\texttt": "tt", r"\mathcal": "cal", r"\mathbb": "bb", r"\mathfrak": "frak"}
FUNZIONI = {"sin", "cos", "tan", "cot", "sec", "csc", "log", "ln", "exp", "lim", "max", "min", "det", "gcd", "sinh",
            "cosh", "tanh", "arcsin", "arccos", "arctan"}
SINONIMI = {r"\le": r"\leq", r"\ge": r"\geq", r"\ne": r"\neq", r"\lt": "<", r"\gt": ">", r"\ast": "*",
            r"\lbrace": r"\{", r"\rbrace": r"\}", r"\vert": "|", r"\lvert": "|", r"\rvert": "|", r"\Vert": r"\|",
            r"\lVert": r"\|", r"\rVert": r"\|", r"\to": r"\rightarrow", r"\gets": r"\leftarrow", r"\dots": r"\ldots",
            r"\dotsc": r"\ldots", r"\dotsb": r"\cdots", r"\land": r"\wedge", r"\lor": r"\vee", r"\lnot": r"\neg",
            r"\colon": ":", r"\centerdot": r"\cdot"}
UNICODE = {"−": "-", "‒": "-", "–": "-", "—": "-", "﹣": "-", "－": "-", "＋": "+", "＝": "=", "×": r"\times ",
           "·": r"\cdot ", "⋅": r"\cdot ", "∙": r"\cdot ", "≤": r"\leq ", "≥": r"\geq ", "≠": r"\neq ",
           "±": r"\pm ", "∓": r"\mp ", "÷": r"\div ", "′": "'", "″": "''", "∞": r"\infty ", "→": r"\rightarrow ",
           "α": r"\alpha ", "β": r"\beta ", "γ": r"\gamma ", "δ": r"\delta ", "θ": r"\theta ", "λ": r"\lambda ",
           "μ": r"\mu ", "π": r"\pi ", "σ": r"\sigma ", "τ": r"\tau ", "φ": r"\varphi ", "ω": r"\omega ",
           "Δ": r"\Delta ", "Σ": r"\Sigma ", "Ω": r"\Omega "}
APICI = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿⁱ", "0123456789+-ni"))
PEDICI = dict(zip("₀₁₂₃₄₅₆₇₈₉₊₋ₙᵢₖ", "0123456789+-nik"))
PRIMO = r"\prime"
VUOTO = ("vuoto",)
_TOKEN = re.compile(r"\\[A-Za-z]+|\\.|\S", re.S)
_PAROLA_FINALE = re.compile(r"\\[A-Za-z]+$")


class NonAnalizzabile(ValueError):
    """Trascrizione che non descrive una formula (graffe sbilanciate, doppio apice, argomenti mancanti, ...)."""


def S(t: str) -> tuple:
    return ("sym", t)


def _spoglia(testo: str) -> str:
    """Toglie i delimitatori matematici esterni e gli spazi ai bordi."""
    t = testo.strip()
    for a, b in (("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)"), ("$", "$")):
        if len(t) >= len(a) + len(b) and t.startswith(a) and t.endswith(b):
            return t[len(a):len(t) - len(b)].strip()
    m = re.fullmatch(r"\\begin\{(equation\*?|displaymath|math)\}(.*)\\end\{\1\}", t, re.S)
    return m.group(2).strip() if m else t


def _unicode(testo: str) -> str:
    """Caratteri Unicode equivalenti in LaTeX; sequenze di apici e pedici Unicode in ^{..} e _{..}."""
    out, i = [], 0
    while i < len(testo):
        c = testo[i]
        for tab, op in ((APICI, "^"), (PEDICI, "_")):
            if c in tab:
                j = i
                while j < len(testo) and testo[j] in tab:
                    j += 1
                out.append(op + "{" + "".join(tab[x] for x in testo[i:j]) + "}")
                i = j
                break
        else:
            out.append(UNICODE.get(c, c))
            i += 1
    return "".join(out)


def token(testo: str) -> list[str]:
    return _TOKEN.findall(_unicode(_spoglia(testo)))


class _Parser:
    def __init__(self, toks: list[str]):
        self.t, self.i = toks, 0

    def guarda(self, k: int = 0) -> str | None:
        j = self.i + k
        return self.t[j] if j < len(self.t) else None

    def prendi(self) -> str:
        if self.i >= len(self.t):
            raise NonAnalizzabile("fine inattesa")
        self.i += 1
        return self.t[self.i - 1]

    def sequenza(self, fine: str | None) -> list:
        items: list = []
        while True:
            t = self.guarda()
            if t is None:
                if fine is not None:
                    raise NonAnalizzabile(f"manca {fine!r}")
                return items
            if t == fine:
                self.i += 1
                return items
            if t == "}":
                raise NonAnalizzabile("'}' inatteso")
            if t == "]":  # chiude solo l'indice di \sqrt[..]; altrimenti è un simbolo
                self.i += 1
                items.append(S("]"))
                continue
            if t in ("^", "_"):
                self.i += 1
                self._indice(items, t, self.argomento())
                continue
            if t == "'":
                self.i += 1
                self._primo(items)
                continue
            if t in ("&", "\\\\"):
                raise NonAnalizzabile("allineamento non ammesso")
            items.extend(self.atomo())

    def argomento(self) -> tuple:
        """Argomento di un comando, di un apice o di un pedice: un gruppo o un solo atomo."""
        t = self.guarda()
        if t is None:
            raise NonAnalizzabile("argomento mancante")
        if t == "{":
            self.i += 1
            return tuple(self.sequenza("}"))
        if t in ("}", "^", "_", "&"):
            raise NonAnalizzabile("argomento mancante")
        return tuple(self.atomo())

    def _indice(self, items: list, op: str, arg: tuple) -> None:
        base = items.pop() if items else VUOTO
        if base[0] != "scr":
            base = ("scr", base, None, None)
        _, b, sup, sub = base
        if op == "^":
            if sup is not None and any(n != S(PRIMO) for n in sup):
                raise NonAnalizzabile("doppio apice")
            sup = (sup or ()) + arg
        else:
            if sub is not None:
                raise NonAnalizzabile("doppio pedice")
            sub = arg
        items.append(("scr", b, sup, sub))

    def _primo(self, items: list) -> None:
        base = items.pop() if items else VUOTO
        if base[0] != "scr":
            base = ("scr", base, None, None)
        _, b, sup, sub = base
        if sup is not None and any(n != S(PRIMO) for n in sup):
            raise NonAnalizzabile("primo dopo un apice")
        items.append(("scr", b, (sup or ()) + (S(PRIMO),), sub))

    def atomo(self) -> list:
        t = self.prendi()
        if t == "{":
            return self.sequenza("}")
        if t in SPAZIATURA or t in STILE:
            return []
        if t in SPAZIATURA_ARG:
            self.argomento()
            return []
        if t in DIMENSIONE:
            d = self.prendi()
            if d in ("{", "}"):
                raise NonAnalizzabile("delimitatore mancante")
            return [] if d == "." else [S(SINONIMI.get(d, d))]
        if t in FRAZIONI:
            num = self.argomento()
            den = self.argomento()
            return [("frac", num, den)]
        if t == r"\sqrt":
            idx = None
            if self.guarda() == "[":
                self.i += 1
                idx = tuple(self.sequenza("]"))
            return [("sqrt", idx, self.argomento())]
        if t in FONT_TRASPARENTI:
            return list(self.argomento())
        if t in FONT or t == r"\operatorname":
            arg = self.argomento()
            parola = "".join(n[1] for n in arg if n[0] == "sym")
            if all(n[0] == "sym" and len(n[1]) == 1 and n[1].isalpha() for n in arg) and parola in FUNZIONI \
                    and t in (r"\operatorname", r"\mathrm", r"\text", r"\textrm"):
                return [S("\\" + parola)]
            if t == r"\operatorname":
                return [("font", "op", arg)]
            if all(n[0] == "sym" and not n[1].isalpha() and not n[1].startswith("\\") for n in arg):
                return list(arg)  # cifre e segni sono dritti comunque
            return [("font", FONT[t], arg)]
        if t == r"\not":
            d = self.prendi()
            return [S({"=": r"\neq", r"\in": r"\notin", "<": r"\nless", ">": r"\ngtr"}.get(d, r"\not" + d))]
        if t in ("^", "_", "}"):
            raise NonAnalizzabile(f"{t!r} inatteso")
        return [S(SINONIMI.get(t, t))]


def analizza(testo: str) -> tuple:
    """Albero canonico di una trascrizione (tupla di nodi); NonAnalizzabile se non descrive una formula."""
    p = _Parser(token(testo))
    seq = tuple(p.sequenza(None))
    if not seq:
        raise NonAnalizzabile("trascrizione vuota")
    return seq


def prova_analisi(testo: str | None) -> tuple | None:
    if testo is None:
        return None
    try:
        return analizza(testo)
    except NonAnalizzabile:
        return None


def stessa_scrittura(a: str | None, b: str | None) -> bool:
    ta, tb = prova_analisi(a), prova_analisi(b)
    return ta is not None and ta == tb


def _arg(seq: tuple, frac: str, graffe: bool = False) -> str:
    s = scrivi(seq, frac)
    if not graffe and len(seq) == 1 and seq[0][0] == "sym" and (len(seq[0][1]) == 1 or seq[0][1].startswith("\\")):
        return s
    return "{" + s + "}"


def _nodo(n: tuple, frac: str) -> str:
    kind = n[0]
    if kind == "sym":
        return n[1]
    if kind == "vuoto":
        return "{}"
    if kind == "frac":
        return f"{frac}{{{scrivi(n[1], frac)}}}{{{scrivi(n[2], frac)}}}"
    if kind == "sqrt":
        return r"\sqrt" + (f"[{scrivi(n[1], frac)}]" if n[1] else "") + "{" + scrivi(n[2], frac) + "}"
    if kind == "font":
        cmd = {"rm": r"\mathrm", "bf": r"\mathbf", "sf": r"\mathsf", "tt": r"\mathtt", "cal": r"\mathcal",
               "bb": r"\mathbb", "frak": r"\mathfrak", "op": r"\operatorname"}[n[1]]
        return cmd + "{" + scrivi(n[2], frac) + "}"
    if kind == "scr":
        _, base, sup, sub = n
        b = _nodo(base, frac)
        if base[0] in ("frac", "sqrt", "scr"):
            b = "{" + b + "}"
        if sup is not None and sub is None and all(x == S(PRIMO) for x in sup):
            return b + "'" * len(sup)
        out = b
        if sub is not None:
            out += "_" + _arg(sub, frac)
        if sup is not None:
            out += "^" + _arg(sup, frac)
        return out
    raise ValueError(f"nodo sconosciuto {n!r}")


def scrivi(seq: tuple, frac: str = r"\frac") -> str:
    """Scrittura LaTeX di un albero, con graffe minime e lo spazio solo dove serve."""
    out = ""
    for n in seq:
        piece = _nodo(n, frac)
        if out and _PAROLA_FINALE.search(out) and piece[:1].isalpha():
            out += " "
        out += piece
    return out


def canonica(testo: str) -> str:
    return scrivi(analizza(testo))


def simboli_visibili(seq: tuple) -> list[str]:
    """Simboli che la formula stampa, in ordine di albero (per il controllo dei glifi disegnati)."""
    out: list[str] = []
    for n in seq:
        kind = n[0]
        if kind == "sym":
            out.append(n[1])
        elif kind == "frac":
            out += simboli_visibili(n[1]) + simboli_visibili(n[2])
        elif kind == "sqrt":
            out += simboli_visibili(n[1] or ()) + [r"\sqrt"] + simboli_visibili(n[2])
        elif kind == "font":
            out += simboli_visibili(n[2])
        elif kind == "scr":
            out += simboli_visibili((n[1],) if n[1] != VUOTO else ())
            out += simboli_visibili(n[2] or ()) + simboli_visibili(n[3] or ())
    return out


def profondita_indici(seq: tuple, d: int = 0) -> int:
    best = d
    for n in seq:
        if n[0] == "scr":
            best = max(best, profondita_indici((n[1],), d), profondita_indici(n[2] or (), d + 1),
                       profondita_indici(n[3] or (), d + 1))
        elif n[0] == "frac":
            best = max(best, profondita_indici(n[1], d), profondita_indici(n[2], d))
        elif n[0] in ("sqrt", "font"):
            best = max(best, profondita_indici(n[-1], d))
    return best


# ------------------------------------------------------------------------------------------------ generatore

LETTERE = "abcmnpqrstuvwxyz"  # senza d, e, f, g, h, i, j, k, l, o: differenziali, funzioni, numeri, cifre simili
GRECHE = (r"\alpha", r"\beta", r"\theta", r"\lambda", r"\mu", r"\pi", r"\sigma", r"\omega")
RELAZIONI = ("=", "=", "=", "<", ">", r"\leq", r"\geq", r"\neq")
COMPITI = ("formule/trascrizione", "formule/dettaglio")
STRATI_TRASCRIZIONE = ("polinomio", "indici", "frazione", "potenza", "segni")
STRATI_DETTAGLIO = ("esponente", "pedice", "numeratore", "denominatore")
COPPIE = {"somma-prodotto": "formule/trascrizione", "segno": "formule/trascrizione",
          "frazione-invertita": "formule/trascrizione", "apice-pedice": "formule/trascrizione",
          "esponente": "formule/dettaglio", "pedice": "formule/dettaglio"}
DOMANDA_TRASCRIZIONE = "Transcribe the formula in the image into LaTeX."
MAX_CARATTERI = 34  # lunghezza massima della scrittura canonica (il limite vero è in token, misurato nel job)


def num(k: int) -> list:
    return ([S("-")] if k < 0 else []) + [S(c) for c in str(abs(k))]


def pot(base: tuple, esp: list) -> tuple:
    return ("scr", base, tuple(esp), None)


def potenza_di(k: int, esp: list) -> list:
    """k^{esp} per un intero k: in LaTeX l'apice va sull'ultima cifra (10^n è 1 seguito da 0^n)."""
    cifre = num(k)
    return cifre[:-1] + [pot(cifre[-1], esp)]


def ind(base: tuple, sub: list) -> tuple:
    return ("scr", base, None, tuple(sub))


def ind_pot(base: tuple, sub: list, esp: list) -> tuple:
    return ("scr", base, tuple(esp), tuple(sub))


def frac(n: list, d: list) -> tuple:
    return ("frac", tuple(n), tuple(d))


def _lettera(rng: random.Random, escluse=()) -> str:
    return rng.choice([c for c in LETTERE if c not in escluse])


def _coef(rng: random.Random, lo: int = 2, hi: int = 9) -> list:
    return num(rng.randint(lo, hi))


def _segno(rng: random.Random) -> tuple:
    return S(rng.choice("+-"))


def _rhs(rng: random.Random, v: str | None = None) -> list:
    r = rng.random()
    if r < 0.55:
        return num(rng.randint(0, 20))
    if r < 0.75 and v:
        return _coef(rng) + [S(v)]
    if r < 0.9:
        return [frac(num(rng.randint(1, 9)), num(rng.randint(2, 9)))]
    return num(-rng.randint(1, 12))


def _polinomio(rng: random.Random) -> list:
    v = _lettera(rng)
    gradi = rng.choice([(2, 1, 0), (3, 1, 0), (3, 2, 0), (4, 2, 0), (2, 0), (3, 1), (5, 3)])
    out: list = []
    for k, g in enumerate(gradi):
        c = rng.randint(1, 9)
        if k == 0:
            if rng.random() < 0.25:
                out.append(S("-"))
        else:
            out.append(_segno(rng))
        term = ([] if c == 1 and g > 0 else num(c))
        if g == 1:
            term.append(S(v))
        elif g > 1:
            term.append(pot(S(v), num(g)))
        out += term
    if rng.random() < 0.6:
        out += [S(rng.choice(RELAZIONI))] + _rhs(rng)
    return out


def _indici(rng: random.Random) -> list:
    v = _lettera(rng, "n")
    forma = rng.randrange(4)
    if forma == 0:  # ricorrenza a_{n+1} = c a_n ± k
        return [ind(S(v), [S("n"), S("+"), S("1")]), S("=")] + _coef(rng) + [ind(S(v), [S("n")]), _segno(rng)] \
            + num(rng.randint(1, 9))
    if forma == 1:  # x_1 + x_2 = k
        return [ind(S(v), num(1)), _segno(rng), ind(S(v), num(2)), S(rng.choice(RELAZIONI))] + num(rng.randint(1, 20))
    if forma == 2:  # s_k = s_{k-1} + c
        w = rng.choice("nmt")
        return [ind(S(v), [S(w)]), S("="), ind(S(v), [S(w), S("-"), S("1")]), _segno(rng)] + _coef(rng, 2, 9)
    # x_i^2 + y_j^2
    w = _lettera(rng, v + "n")
    return [ind_pot(S(v), [S("n")], num(2)), _segno(rng), ind_pot(S(w), [S("n")], num(2)), S("=")] \
        + num(rng.randint(1, 30))


def _frazione(rng: random.Random) -> list:
    v = _lettera(rng)
    forma = rng.randrange(4)
    if forma == 0:  # (x+a)/(x-b) = k
        n_ = [S(v), _segno(rng)] + num(rng.randint(1, 9))
        d_ = [S(v), _segno(rng)] + num(rng.randint(1, 9))
        return [frac(n_, d_), S(rng.choice(RELAZIONI))] + num(rng.randint(0, 9))
    if forma == 1:  # a/b v ± c/d
        return [frac(num(rng.randint(1, 9)), num(rng.randint(2, 9))), S(v), _segno(rng),
                frac(num(rng.randint(1, 9)), num(rng.randint(2, 9)))]
    if forma == 2:  # y = c/x + k
        w = _lettera(rng, v)
        return [S(w), S("="), frac(_coef(rng, 1, 9), [S(v)]), _segno(rng)] + num(rng.randint(1, 9))
    # v^2/c
    return [frac([pot(S(v), num(rng.randint(2, 4)))], num(rng.randint(2, 9))), _segno(rng), S(v), S("=")] \
        + num(rng.randint(0, 9))


def _potenza(rng: random.Random) -> list:
    forma = rng.randrange(4)
    v, w = _lettera(rng), None
    if forma == 0:  # (a - b)^k
        w = _lettera(rng, v)
        out = [S("("), S(v), _segno(rng), S(w), pot(S(")"), num(rng.randint(2, 5)))]
        return out + ([S(rng.choice((r"\geq", "=", r"\neq"))), S("0")] if rng.random() < 0.5 else [])
    if forma == 1:  # 2^{n+1} - 2^n
        b = rng.choice((2, 3, 5, 10))
        return potenza_di(b, [S("n"), S("+"), S("1")]) + [_segno(rng)] + potenza_di(b, [S("n")])
    if forma == 2:  # 10^{-k}
        return [S(v), S("=")] + _coef(rng, 2, 9) + [S(r"\cdot")] + potenza_di(10, num(-rng.randint(2, 9)))
    # (v + c)^2
    return [S("("), S(v), _segno(rng)] + num(rng.randint(1, 9)) + [pot(S(")"), num(2)), S("=")] \
        + num(rng.randint(1, 49))


def _segni(rng: random.Random) -> list:
    v = _lettera(rng)
    w = _lettera(rng, v)
    forma = rng.randrange(4)
    if forma == 0:
        return [S(v), S(r"\cdot"), S(w), S(r"\neq"), S("0")]
    if forma == 1:
        return [S(v), S(r"\pm"), S(w), S("=")] + num(rng.randint(1, 9))
    if forma == 2:
        a, b = rng.randint(2, 9), rng.randint(2, 9)
        return num(a) + [S(r"\times")] + num(b) + [S("="), S(rng.choice((v, w)))]
    g = rng.choice(GRECHE)
    return [S(g), S(rng.choice((r"\leq", r"\geq", "<", ">")))] + num(rng.randint(1, 9)) + [S(r"\cdot"), S(v)]


GENERATORI = {"polinomio": _polinomio, "indici": _indici, "frazione": _frazione, "potenza": _potenza,
              "segni": _segni}


def _conta(seq: tuple, pred) -> int:
    k = 0
    for n in seq:
        if pred(n):
            k += 1
        if n[0] == "frac":
            k += _conta(n[1], pred) + _conta(n[2], pred)
        elif n[0] == "scr":
            k += _conta((n[1],), pred) + _conta(n[2] or (), pred) + _conta(n[3] or (), pred)
        elif n[0] in ("sqrt", "font"):
            k += _conta(n[-1], pred)
    return k


def occorrenze_lettera(seq: tuple, v: str) -> int:
    return _conta(seq, lambda n: n == S(v))


def _con_indice(seq: tuple, v: str, quale: int) -> list[tuple]:
    """Nodi scr con base v e l'indice richiesto (2 = apice, 3 = pedice), a ogni livello."""
    out = []
    for n in seq:
        if n[0] == "scr":
            if n[1] == S(v) and n[quale] is not None:
                out.append(n)
            out += _con_indice(n[2] or (), v, quale) + _con_indice(n[3] or (), v, quale)
        elif n[0] == "frac":
            out += _con_indice(n[1], v, quale) + _con_indice(n[2], v, quale)
    return out


def frazioni(seq: tuple) -> list[tuple]:
    out = []
    for n in seq:
        if n[0] == "frac":
            out.append(n)
            out += frazioni(n[1]) + frazioni(n[2])
        elif n[0] == "scr":
            out += frazioni(n[2] or ()) + frazioni(n[3] or ())
    return out


def risposta_dettaglio(seq: tuple, tipo: str, v: str | None) -> str | None:
    """Gold di una domanda di dettaglio calcolato dall'albero, oppure None se la domanda non è univoca: la lettera deve
    comparire una sola volta e avere l'indice chiesto; la frazione deve essere una sola."""
    if tipo in ("esponente", "pedice"):
        if v is None or occorrenze_lettera(seq, v) != 1:
            return None
        nodi = _con_indice(seq, v, 2 if tipo == "esponente" else 3)
        if len(nodi) != 1:
            return None
        arg = nodi[0][2 if tipo == "esponente" else 3]
        if tipo == "esponente" and any(x == S(PRIMO) for x in arg):
            return None
        return scrivi(arg)
    fr = frazioni(seq)
    if len(fr) != 1:
        return None
    return scrivi(fr[0][1] if tipo == "numeratore" else fr[0][2])


def domanda_dettaglio(tipo: str, v: str | None) -> str:
    if tipo == "esponente":
        return f"In the formula, what is the exponent of {v}?"
    if tipo == "pedice":
        return f"In the formula, what is the subscript of {v}?"
    return f"What is the {'numerator' if tipo == 'numeratore' else 'denominator'} of the fraction in the formula?"


def _lettere_con(seq: tuple, quale: int) -> list[str]:
    out = []
    for v in LETTERE:
        if occorrenze_lettera(seq, v) == 1 and len(_con_indice(seq, v, quale)) == 1:
            out.append(v)
    return out


ESPONENTI = (lambda rng: num(rng.randint(2, 9)), lambda rng: num(-rng.randint(1, 5)),
             lambda rng: [S("n"), S("+"), S("1")], lambda rng: [S("2"), S("n")], lambda rng: [S("n"), S("-"), S("1")])
PEDICI_FORME = (lambda rng: num(rng.randint(0, 9)), lambda rng: [S("n"), S("+"), S("1")],
                lambda rng: [S("k"), S("-"), S("1")], lambda rng: [S("i"), S("j")], lambda rng: num(rng.randint(10, 19)))
CIFRE_INDICE = {2: "23456789", 3: "0123456789"}


def _con_indici(rng: random.Random, quale: int, cifra: bool = False) -> tuple[list, str]:
    """(formula, lettera chiesta): due o tre lettere diverse, ciascuna una volta e con un proprio indice (esponente se
    quale = 2, pedice se 3), tutti diversi fra loro; la lettera chiesta è una qualsiasi, con un indice di una cifra se
    `cifra`. Misura l'associazione fra l'indice e la sua base."""
    lettere = rng.sample([c for c in LETTERE if c not in "nk"], rng.choice((2, 2, 3)))
    chiesta = rng.randrange(len(lettere))
    forme = ESPONENTI if quale == 2 else PEDICI_FORME
    termini, usati = [], set()
    for k, v in enumerate(lettere):
        for _ in range(20):
            idx = [S(rng.choice(CIFRE_INDICE[quale]))] if cifra and k == chiesta else rng.choice(forme)(rng)
            if scrivi(tuple(idx)) not in usati:
                break
        else:
            return [], lettere[chiesta]
        usati.add(scrivi(tuple(idx)))
        c = _coef(rng) if rng.random() < 0.4 else []
        termini.append(c + [pot(S(v), idx) if quale == 2 else ind(S(v), idx)])
    out = list(termini[0])
    for t in termini[1:]:
        out += [_segno(rng)] + t
    return out + [S(rng.choice(RELAZIONI))] + num(rng.randint(0, 20)), lettere[chiesta]


def _accettabile(seq: tuple) -> bool:
    if not seq:
        return False
    s = scrivi(seq)
    return len(s) <= MAX_CARATTERI and profondita_indici(seq) <= 1 and analizza(s) == seq


def _variante(seq: tuple, compito: str, domanda: str, gold: str, **extra) -> dict:
    return {"compito": compito, "domanda": domanda, "gold": gold,
            "record": {"latex": scrivi(seq), "sorgente_mathtext": scrivi(seq, r"\dfrac"), **extra}}


def candidato(rng: random.Random, compito: str, strato: str) -> dict | None:
    """Un'istanza singola (una variante) per compito e strato, o None se il tentativo non va."""
    if compito == "formule/trascrizione":
        seq = tuple(GENERATORI[strato](rng))
        if not _accettabile(seq):
            return None
        gold = scrivi(seq)
        return {"varianti": [_variante(seq, compito, DOMANDA_TRASCRIZIONE, gold)], "chiavi": [gold]}
    v = None
    if strato in ("esponente", "pedice"):
        lista, v = _con_indici(rng, 2 if strato == "esponente" else 3)
        seq = tuple(lista)
    else:
        seq = tuple(_frazione(rng))
    if not _accettabile(seq):
        return None
    gold = risposta_dettaglio(seq, strato, v)
    if gold is None:
        return None
    return {"varianti": [_variante(seq, compito, domanda_dettaglio(strato, v), gold, dettaglio=strato, lettera=v)],
            "chiavi": [scrivi(seq)]}


RELAZIONI_O_APERTA = {S(r) for r in RELAZIONI} | {S("(")}


def candidato_coppia(rng: random.Random, tipo: str) -> dict | None:
    """Coppia con una sola modifica visiva che cambia il gold, con la stessa domanda per le due varianti."""
    compito = COPPIE[tipo]
    if tipo in ("esponente", "pedice"):
        quale = 2 if tipo == "esponente" else 3
        lista, v = _con_indici(rng, quale, cifra=True)
        a = tuple(lista)
        if not _accettabile(a):
            return None
        nodo = _con_indice(a, v, quale)[0]
        vecchio = nodo[quale][0][1]
        nuovo = rng.choice([c for c in CIFRE_INDICE[quale] if c != vecchio])
        b = tuple(("scr", n[1], (S(nuovo),), None) if n is nodo and quale == 2 else
                  ("scr", n[1], None, (S(nuovo),)) if n is nodo else n for n in a)
        domanda = domanda_dettaglio(tipo, v)
        ga, gb = risposta_dettaglio(a, tipo, v), risposta_dettaglio(b, tipo, v)
        if not _accettabile(b) or ga is None or gb is None or ga == gb:
            return None
        return {"varianti": [_variante(a, compito, domanda, ga, dettaglio=tipo, lettera=v),
                             _variante(b, compito, domanda, gb, dettaglio=tipo, lettera=v)],
                "chiavi": [scrivi(a), scrivi(b)],
                "modifica": f"{'esponente' if quale == 2 else 'pedice'} di {v}: {vecchio} diventa {nuovo}"}
    if tipo == "somma-prodotto":  # v + v  ->  2v: stesso valore, scrittura diversa
        v = _lettera(rng)
        resto = [] if rng.random() < 0.5 else [_segno(rng)] + num(rng.randint(1, 9))
        rel = [S(rng.choice(("=", "=", r"\leq", r"\geq")))] + num(rng.randint(2, 20))
        a = tuple([S(v), S("+"), S(v)] + resto + rel)
        b = tuple([S("2"), S(v)] + resto + rel)
        mod = f"«{v}+{v}» diventa «2{v}»"
    elif tipo == "segno":  # un segno binario + o − al primo livello
        a = tuple(GENERATORI[rng.choice(("polinomio", "indici", "frazione", "potenza"))](rng))
        pos = [i for i, n in enumerate(a) if n in (S("+"), S("-")) and i > 0 and a[i - 1] not in RELAZIONI_O_APERTA]
        if not pos:
            return None
        i = rng.choice(pos)
        b = a[:i] + (S("-") if a[i] == S("+") else S("+"),) + a[i + 1:]
        mod = f"il segno davanti a «{scrivi(a[i + 1:i + 2])}»: {a[i][1]} diventa {b[i][1]}"
    elif tipo == "frazione-invertita":
        a = tuple(_frazione(rng))
        fr = frazioni(a)
        if len(fr) != 1 or fr[0][1] == fr[0][2]:
            return None
        b = tuple(("frac", n[2], n[1]) if n is fr[0] else n for n in a)
        if b == a:
            return None
        mod = "numeratore e denominatore scambiati"
    elif tipo == "apice-pedice":
        v = _lettera(rng)
        k = rng.randint(2, 4)
        resto = [_segno(rng)] + num(rng.randint(1, 9)) + [S("=")] + num(rng.randint(1, 30))
        c = _coef(rng, 2, 9) if rng.random() < 0.5 else []
        a = tuple(c + [pot(S(v), num(k))] + resto)
        b = tuple(c + [ind(S(v), num(k))] + resto)
        mod = f"l'apice {k} di {v} diventa un pedice"
    else:
        raise ValueError(f"coppia sconosciuta {tipo!r}")
    if not (_accettabile(a) and _accettabile(b)) or a == b:
        return None
    ga, gb = scrivi(a), scrivi(b)
    if stessa_scrittura(ga, gb):
        return None
    return {"varianti": [_variante(a, compito, DOMANDA_TRASCRIZIONE, ga),
                         _variante(b, compito, DOMANDA_TRASCRIZIONE, gb)],
            "chiavi": [ga, gb], "modifica": mod}


# ------------------------------------------------------------------------------------------------ stili e resa

FONTSET_ADDESTRAMENTO = ("cm", "stix", "dejavusans", "dejavuserif")
FONTSET_RISERVATO = "stixsans"
IMPAGINAZIONI = ("centrata", "sinistra-carta", "riquadro")
STILI_ADDESTRAMENTO = tuple(f"{f}/{i}" for f in FONTSET_ADDESTRAMENTO for i in IMPAGINAZIONI)
STILE_RISERVATO = f"{FONTSET_RISERVATO}/quadretti"
INCHIOSTRO = (17, 17, 17)


def parametri_stile(rng: random.Random, stile_id: str) -> dict:
    fontset, impaginazione = stile_id.split("/")
    return {"id": stile_id, "fontset": fontset, "impaginazione": impaginazione,
            "corpo_pt": rng.choice((18, 20, 22, 24)),
            "margine_x": rng.choice((24, 32, 40, 48, 64)), "margine_y": rng.choice((16, 20, 24, 32)),
            "spazio_destra": rng.choice((32, 64, 96, 128, 160)),
            "sfondo": {"centrata": (255, 255, 255), "sinistra-carta": (248, 246, 239), "riquadro": (255, 255, 255),
                       "quadretti": (255, 255, 255)}[impaginazione]}


def _su32(x: float) -> int:
    import math

    return max(32, math.ceil(x / 32 - 1e-9) * 32)


def misura_glifi(sorgente: str, fontset: str, corpo_pt: float, dpi: int = 100) -> dict:
    """Glifi disegnati da mathtext: per ognuno carattere (NFKC), corpo e altezza dell'inchiostro in pixel; minimi per
    cifre e maiuscole e per le minuscole senza aste (altezza x)."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.mathtext import MathTextParser

    w, h, d, glyphs, rects = MathTextParser("path").parse("$" + sorgente + "$", dpi=dpi,
                                                         prop=FontProperties(size=corpo_pt, math_fontfamily=fontset))
    out = []
    for font, size, code, _gidx, ox, oy in glyphs:
        font.set_size(size, dpi)
        g = font.load_char(code)
        ch = unicodedata.normalize("NFKC", chr(code))
        out.append({"carattere": ch, "font": os.path.basename(font.fname), "corpo_pt": round(float(size), 3),
                    "altezza_px": round(g.height / 64, 2)})
    alte = [g["altezza_px"] for g in out if _alfanumerico(g["carattere"]) and (g["carattere"].isdigit()
                                                                             or g["carattere"].isupper())]
    basse = [g["altezza_px"] for g in out if len(g["carattere"]) == 1 and g["carattere"] in "acemnorsuvwxz"]
    return {"glifi": out, "linee": len(rects), "larghezza": float(w), "altezza": float(h), "profondita": float(d),
            "min_cifre_maiuscole_px": min(alte) if alte else None, "min_altezza_x_px": min(basse) if basse else None}


def rendi(record: dict, stile: dict) -> tuple[bytes, dict]:
    """PNG (lati multipli di 32, senza metadati) e layout della formula: riquadro dell'inchiostro, regione della formula,
    glifi misurati."""
    import io

    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle
    from PIL import Image

    src = record["sorgente_mathtext"]
    fs, corpo = stile["fontset"], stile["corpo_pt"]
    # prima passata: dimensioni della formula
    fig = Figure(figsize=(12, 4), dpi=100)
    canvas = FigureCanvasAgg(fig)
    t = fig.text(0.5, 0.5, "$" + src + "$", fontsize=corpo, math_fontfamily=fs, ha="center", va="center")
    canvas.draw()
    bb = t.get_window_extent(canvas.get_renderer())
    fw, fh = bb.width, bb.height
    imp = stile["impaginazione"]
    pad = 16 if imp == "riquadro" else 0
    W = _su32(fw + 2 * (stile["margine_x"] + pad) + (stile["spazio_destra"] if imp in ("sinistra-carta", "quadretti") else 0))
    H = _su32(fh + 2 * (stile["margine_y"] + pad))
    if stile.get("geometria"):  # coppia: stesse dimensioni per le due varianti
        W, H = max(W, stile["geometria"]["larghezza"]), max(H, stile["geometria"]["altezza"])
    from . import mm_comune as C

    fig, canvas = C.figura(W, H)
    bg = tuple(c / 255 for c in stile["sfondo"])
    fig.patch.set_facecolor(bg)
    if imp == "quadretti":
        for x in range(0, W + 1, 16):
            fig.add_artist(Rectangle((x / W, 0), 0.0001, 1, transform=fig.transFigure, linewidth=0.8,
                                     edgecolor=(0.80, 0.87, 0.96), facecolor="none"))
        for y in range(0, H + 1, 16):
            fig.add_artist(Rectangle((0, y / H), 1, 0.0001, transform=fig.transFigure, linewidth=0.8,
                                     edgecolor=(0.80, 0.87, 0.96), facecolor="none"))
    if imp in ("sinistra-carta", "quadretti"):
        x0 = (stile["margine_x"]) / W
        t = fig.text(x0, 0.5, "$" + src + "$", fontsize=corpo, math_fontfamily=fs, ha="left", va="center",
                     color=tuple(c / 255 for c in INCHIOSTRO))
    else:
        t = fig.text(0.5, 0.5, "$" + src + "$", fontsize=corpo, math_fontfamily=fs, ha="center", va="center",
                     color=tuple(c / 255 for c in INCHIOSTRO))
    canvas.draw()
    bb = t.get_window_extent(canvas.get_renderer())
    regione = [bb.x0, H - bb.y1, bb.x1, H - bb.y0]
    cornice = None
    if imp == "riquadro":
        cx0, cy0 = bb.x0 - pad, bb.y0 - pad
        cw, ch = bb.width + 2 * pad, bb.height + 2 * pad
        fig.add_artist(Rectangle((cx0 / W, cy0 / H), cw / W, ch / H, transform=fig.transFigure, linewidth=1.5,
                                 edgecolor=(0.6, 0.6, 0.6), facecolor="none"))
        cornice = [cx0, H - (cy0 + ch), cx0 + cw, H - cy0]
        canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())
    if rgba.shape[:2] != (H, W):
        raise ValueError(f"figura di {rgba.shape[1]}×{rgba.shape[0]} invece di {W}×{H}")
    img = Image.fromarray(rgba[:, :, :3].copy(), "RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    # inchiostro della formula: pixel scuri (le righe dei quadretti e la cornice sono chiare o fuori dalla regione)
    arr = rgba[:, :, :3].astype(int)
    scuri = (arr.max(axis=2) < 110)
    ys, xs = np.nonzero(scuri)
    ink = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None
    glifi = misura_glifi(src, fs, corpo)
    layout = {"larghezza": W, "altezza": H, "regione_formula": [round(v, 2) for v in regione],
              "inchiostro": ink, "cornice": [round(v, 2) for v in cornice] if cornice else None,
              "glifi": glifi, "geometria": {"larghezza": W, "altezza": H},
              "testi": [{"ruolo": "formula", "testo": record["latex"],
                                         "bbox": [round(v, 2) for v in regione],
                                         "altezza_cifre_maiuscole": glifi["min_cifre_maiuscole_px"],
                                         "altezza_x": glifi["min_altezza_x_px"]}]}
    return buf.getvalue(), layout


def unisci_geometria(geometrie: list[dict]) -> dict:
    return {"larghezza": max(g["larghezza"] for g in geometrie), "altezza": max(g["altezza"] for g in geometrie)}


def _alfanumerico(c: str) -> bool:
    return len(c) == 1 and c.isascii() and c.isalnum()


def _caratteri_attesi(seq: tuple) -> list[str]:
    """Cifre e lettere latine che la formula deve stampare (i glifi di operatori, delimitatori e lettere greche hanno
    codici che dipendono dal font: nei font BaKoMa \\omega è il carattere «!»)."""
    out = []
    for s in simboli_visibili(seq):
        if _alfanumerico(s):
            out.append(s)
        elif s.startswith("\\") and s[1:] in FUNZIONI:
            out += list(s[1:])
    return sorted(out)


def controlli(variante: dict, layout: dict) -> list[dict]:
    """Controlli della famiglia: gold uguale alla scrittura canonica della sorgente disegnata, risposta di dettaglio
    ricalcolata dalla sorgente, cifre e lettere disegnate uguali a quelle del gold, formula dentro l'immagine."""
    rec = variante["record"]
    out = []
    try:
        seq_src = analizza(rec["sorgente_mathtext"])
        ok = scrivi(seq_src) == rec["latex"] and stessa_scrittura(rec["sorgente_mathtext"], rec["latex"])
    except NonAnalizzabile as e:
        seq_src, ok = None, False
        out.append({"nome": "formule/sorgente_analizzabile", "ok": False, "dettaglio": str(e)})
    out.append({"nome": "formule/sorgente_stessa_scrittura_del_latex", "ok": ok})
    if variante["compito"] == "formule/trascrizione":
        out.append({"nome": "formule/gold_canonico", "ok": seq_src is not None and variante["gold"] == scrivi(seq_src)})
    else:
        ric = risposta_dettaglio(seq_src, rec["dettaglio"], rec.get("lettera")) if seq_src is not None else None
        out.append({"nome": "formule/dettaglio_ricalcolato", "ok": ric is not None and stessa_scrittura(ric, variante["gold"]),
                    "dettaglio": {"ricalcolato": ric}})
    disegnati = sorted(g["carattere"] for g in layout["glifi"]["glifi"]
                       if _alfanumerico(g["carattere"]) and g["font"] not in ("cmsy10.ttf", "cmex10.ttf"))
    attesi = _caratteri_attesi(seq_src) if seq_src is not None else None
    out.append({"nome": "formule/cifre_e_lettere_disegnate", "ok": disegnati == attesi,
                "dettaglio": {"disegnati": "".join(disegnati), "attesi": "".join(attesi or [])}})
    W, H = layout["larghezza"], layout["altezza"]
    ink = layout["inchiostro"]
    out.append({"nome": "formule/inchiostro_dentro_con_margine", "ok": ink is not None and ink[0] >= 6 and ink[1] >= 6
                and ink[2] <= W - 6 and ink[3] <= H - 6, "dettaglio": {"inchiostro": ink, "dimensioni": [W, H]}})
    return out
