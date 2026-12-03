"""Regole di confronto del campione multimodale: una risposta e il gold di un esempio -> esito.

Tipi di risposta (`tipo_risposta` nel manifest):
- `numero`: un solo valore numerico, confrontato come numero decimale esatto (2.0 = 2, 44,2 = 44.2); le menzioni dei
  nomi del contesto (categorie, serie, righe e colonne, che possono contenere cifre come «Week 3» o «2023») si tolgono
  prima di cercare i numeri; due numeri diversi rendono la risposta contraddittoria;
- `nome`: una sola fra le opzioni (nomi della legenda o categorie), senza distinguere maiuscole e minuscole; nominarne
  più di una rende la risposta contraddittoria;
- `formula`: stessa scrittura secondo mm_formule.stessa_scrittura (x+x e 2x restano diverse), dopo la stessa estrazione
  della risposta finale su risposta e gold (un punto finale si toglie da entrambi);
- `valore_unita`: numero uguale e unità uguale; lo spazio fra valore e unità è facoltativo, le unità si confrontano
  esatte salvo le scritture equivalenti in UNITA_EQUIVALENTI (l = L, ml = mL, º = °);
- `testo`: stringa uguale dopo NFKC, trattini uniformati, spazi compattati, senza distinguere maiuscole e minuscole.

La risposta finale si prende come nel correttore del pilota (pilota1_correttore.finale): dopo l'ultimo </think>, dentro
l'ultimo \\boxed{} se c'è, prima riga non vuota. Per le formule non si tolgono i comandi LaTeX né gli apici finali.

La galleria (scripts/campione_mm_web/logica.js) applica le stesse regole; i casi di prova condivisi sono in
CASI_CONDIVISI e nel file casi_correttore.json scritto dalla preparazione.

Solo libreria standard.
"""
from __future__ import annotations

import re
import unicodedata
from decimal import Decimal, InvalidOperation

from . import mm_formule
from .pilota1_correttore import MINUS, finale

TIPI = ("numero", "nome", "formula", "valore_unita", "testo")
ESITI = ("corretto", "errato", "non interpretabile", "contraddittoria")
UNITA_EQUIVALENTI = {"l": "L", "ml": "mL", "ºC": "°C", "° C": "°C", "deg C": "°C", "percent": "%"}
_NUMERO = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?![\d])")
_VALORE_UNITA = re.compile(r"^\s*([-+]?\d+(?:[.,]\d+)?)\s*(.*?)\s*$")


def _trattini(testo: str) -> str:
    return testo.translate({ord(c): "-" for c in MINUS + "‐‑"})


def _decimale(s: str) -> Decimal | None:
    try:
        return Decimal(s)
    except InvalidOperation:
        return None


def _virgole(testo: str) -> str:
    """Separatori delle migliaia tolti (1,240 -> 1240), virgola decimale in punto (44,2 -> 44.2)."""
    testo = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", testo)
    return re.sub(r"(?<=\d),(?=\d)", ".", testo)


def _togli_nomi(testo: str, nomi: list[str]) -> str:
    for n in sorted(nomi or [], key=len, reverse=True):
        testo = re.sub(r"(?<![\w])" + re.escape(n) + r"(?![\w])", " ", testo, flags=re.IGNORECASE)
    return testo


def finale_formula(testo: str) -> tuple[str | None, str]:
    """(risposta finale per una trascrizione, motivo se manca): come pilota1_correttore.finale, ma senza togliere i
    comandi LaTeX, le virgolette e gli apici, che in una formula contano."""
    if "</think>" in testo:
        testo = testo.rsplit("</think>", 1)[1]
    if "<think>" in testo:
        return None, "ragionamento non chiuso"
    start = testo.rfind("\\boxed{")
    if start >= 0:
        i, depth = start + len("\\boxed{"), 1
        for j in range(i, len(testo)):
            depth += {"{": 1, "}": -1}.get(testo[j], 0)
            if depth == 0:
                testo = testo[i:j]
                break
        else:
            return None, "\\boxed non chiuso"
    righe = [r.strip() for r in testo.splitlines() if r.strip()]
    if not righe:
        return "", ""
    r = righe[0].strip("`").strip()
    return (r[:-1].rstrip() if r.endswith(".") else r), ""


def entro_tolleranza(v: Decimal, gold: Decimal, tolleranza_relativa: Decimal | None) -> bool:
    """|v - gold| <= t·|gold|, estremi inclusi, in aritmetica decimale esatta. Senza tolleranza, uguaglianza esatta.
    Gold zero: t·|gold| = 0, quindi è corretta solo una risposta uguale a zero (anche con la tolleranza)."""
    if tolleranza_relativa is None:
        return v == gold
    return abs(v - gold) <= tolleranza_relativa * abs(gold)


def valuta(tipo: str, risposta: str | None, gold: str, opzioni: list[str] | None = None,
           contesto: list[str] | None = None, tolleranza_relativa: str | float | None = None) -> dict:
    """{esito, letta, motivo}: esito corretto / errato / non interpretabile / contraddittoria. `tolleranza_relativa`
    vale solo per il tipo `numero` (supplemento 32090, compito «valore»: 0,05); vedi entro_tolleranza."""
    if tipo not in TIPI:
        raise ValueError(f"tipo di risposta sconosciuto {tipo!r}")
    if risposta is None:
        return {"esito": "non interpretabile", "letta": None, "motivo": "risposta mancante"}
    if tipo == "formula":
        r, motivo = finale_formula(risposta)
        if r is None:
            return {"esito": "non interpretabile", "letta": None, "motivo": motivo}
        if mm_formule.prova_analisi(r) is None:
            return {"esito": "non interpretabile", "letta": r, "motivo": "trascrizione non analizzabile"}
        # stessa estrazione sul gold: un punto finale (gold di UniMER come «2\\pi.») si toglie da entrambi
        g, _ = finale_formula(gold)
        ok = mm_formule.stessa_scrittura(r, g if g else gold)
        return {"esito": "corretto" if ok else "errato", "letta": mm_formule.canonica(r), "motivo": ""}
    r, motivo = finale(risposta)
    if r is None:
        return {"esito": "non interpretabile", "letta": None, "motivo": motivo}
    r = _trattini(unicodedata.normalize("NFKC", r))
    if tipo == "numero":
        testo = _virgole(_togli_nomi(r, contesto or []))
        valori = {_decimale(x) for x in _NUMERO.findall(testo)}
        valori.discard(None)
        if not valori:
            return {"esito": "non interpretabile", "letta": r, "motivo": "nessun numero"}
        if len(valori) > 1:
            return {"esito": "contraddittoria", "letta": r, "motivo": "più numeri diversi"}
        (v,) = valori
        tol = None if tolleranza_relativa is None else Decimal(str(tolleranza_relativa))
        if tol is not None and (not tol.is_finite() or tol < 0):
            raise ValueError(f"tolleranza relativa {tolleranza_relativa!r}")
        g = _decimale(gold)
        if g is None:
            raise ValueError(f"gold numerico illeggibile {gold!r}")
        return {"esito": "corretto" if entro_tolleranza(v, g, tol) else "errato", "letta": str(v), "motivo": ""}
    if tipo == "nome":
        # un punto finale del nome («Yemen, Rep.») può mancare: l'estrazione toglie il punto finale della risposta
        trovati = [o for o in (opzioni or [])
                   if re.search(r"(?<![\w])" + re.escape(o.rstrip(".") or o) + r"(?![\w])", r, re.IGNORECASE)]
        if not trovati:
            return {"esito": "non interpretabile", "letta": r, "motivo": "nessuna opzione nominata"}
        if len({t.casefold() for t in trovati}) > 1:
            return {"esito": "contraddittoria", "letta": r, "motivo": "più opzioni nominate"}
        return {"esito": "corretto" if trovati[0].casefold() == gold.casefold() else "errato", "letta": trovati[0],
                "motivo": ""}
    if tipo == "valore_unita":
        m, g = _VALORE_UNITA.match(_virgole(r)), _VALORE_UNITA.match(gold)
        if not m or not m.group(2):
            return {"esito": "non interpretabile", "letta": r, "motivo": "manca il valore o l'unità"}
        ur = UNITA_EQUIVALENTI.get(m.group(2), m.group(2))
        ug = UNITA_EQUIVALENTI.get(g.group(2), g.group(2))
        ok = _decimale(m.group(1)) == _decimale(g.group(1)) and ur == ug
        return {"esito": "corretto" if ok else "errato", "letta": f"{m.group(1)} {ur}", "motivo": ""}
    norm = lambda s: " ".join(_trattini(unicodedata.normalize("NFKC", s)).split()).casefold()  # noqa: E731
    return {"esito": "corretto" if norm(r) == norm(gold) else "errato", "letta": r, "motivo": ""}


# Casi condivisi con la galleria: (tipo, risposta, gold, opzioni, contesto, esito atteso).
CASI_CONDIVISI = [
    ("numero", "40", "40", None, None, "corretto"), ("numero", "40.0", "40", None, None, "corretto"),
    ("numero", "44,2", "44.2", None, None, "corretto"), ("numero", "−5", "-5", None, None, "corretto"),
    ("numero", "In 2023 the value is 25", "25", None, ["2023"], "corretto"),
    ("numero", "25 or 30", "25", None, None, "contraddittoria"), ("numero", "about", "25", None, None,
                                                                    "non interpretabile"),
    ("numero", "1,240", "1240", None, None, "corretto"), ("numero", "41", "40", None, None, "errato"),
    ("numero", "40mm", "40", None, None, "corretto"), ("numero", "Q2: 40", "40", None, ["Q2"], "corretto"),
    ("nome", "north", "North", ["North", "South"], None, "corretto"),
    ("nome", "North and South", "North", ["North", "South"], None, "contraddittoria"),
    ("nome", "Line 2", "Line 1", ["Line 1", "Line 2"], None, "errato"),
    ("nome", "the blue one", "North", ["North", "South"], None, "non interpretabile"),
    ("formula", "x^{2}+1", "x^2+1", None, None, "corretto"), ("formula", "$x^2 + 1$", "x^2+1", None, None, "corretto"),
    ("formula", "x+x=6", "2x=6", None, None, "errato"), ("formula", "2x=6", "2x=6", None, None, "corretto"),
    ("formula", r"\dfrac{a}{b}", r"\frac{a}{b}", None, None, "corretto"),
    ("formula", r"\frac12", r"\frac{1}{2}", None, None, "corretto"),
    ("formula", "x^{21}", "x^21", None, None, "errato"), ("formula", r"a\le b", r"a\leq b", None, None, "corretto"),
    ("formula", "x_n^2", "x^2_n", None, None, "corretto"), ("formula", "x^{2", "x^2", None, None, "non interpretabile"),
    ("formula", r"2\cdot x", "2x", None, None, "errato"), ("formula", "a−b", "a-b", None, None, "corretto"),
    ("formula", r"\left(a+b\right)^2", "(a+b)^2", None, None, "corretto"),
    ("formula", r"\mathrm{x}", "x", None, None, "errato"), ("formula", "y'", r"y^{\prime}", None, None, "corretto"),
    ("valore_unita", "74 %", "74 %", None, None, "corretto"), ("valore_unita", "74%", "74 %", None, None, "corretto"),
    ("valore_unita", "340 mm", "340 cm", None, None, "errato"), ("valore_unita", "359 ml", "359 mL", None, None,
                                                                 "corretto"),
    ("valore_unita", "147.5", "147.5 g", None, None, "non interpretabile"),
    ("valore_unita", "147,5 g", "147.5 g", None, None, "corretto"), ("valore_unita", "828 KW", "828 kW", None, None,
                                                                    "errato"),
    ("testo", "by-3993", "BY-3993", None, None, "corretto"), ("testo", "BY 3993", "BY-3993", None, None, "errato"),
    ("testo", "1  Aug 2026", "1 Aug 2026", None, None, "corretto"), ("testo", "BY‑3993", "BY-3993", None, None,
                                                                     "corretto"),
]
