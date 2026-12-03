"""Correttore delle risposte brevi dei compiti F1 (limite_vl.f1_mix): stesse regole di pilota1_correttore per la
risposta finale (`finale`), le menzioni escluse da una negazione e le risposte in conflitto (`_menzioni`, `_decidi`).

Per tipo di giudizio (`f1_mix.GIUDIZIO`):
- **quadrante, coordinate, conteggio:** i parser del pilota (quadrant, coords, intersections), quindi gli stessi esiti
  sui tre compiti del confronto col run 31912;
- **opzione** (sopra/sotto, sinistra/destra, sì/no, nomi delle forme, …): menzioni delle opzioni della domanda come parole
  intere, senza maiuscole; un'opzione contenuta in un'altra più lunga e trovata insieme a lei non conta;
- **etichetta** (vertice, lato): le opzioni come token interi con le maiuscole del gold («B», «DE»);
- **numero** (lunghezza, angolo): i numeri della risposta, con o senza unità; due numeri diversi sono in conflitto;
- **elenco** (`coord/elenco`): limite_vl.elenco.valuta, sequenza esatta delle lettere con le misure delle lettere
  riconosciute.

Esiti come pilota1_correttore.valuta: corretto, errato, non interpretabile, mancante.
"""
from __future__ import annotations

import re

from . import elenco, f1_mix
from . import pilota1_correttore as pc

_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.]|\.\d)")
_PILOTA = {"quadrante": "quadrant", "coordinate": "coords", "conteggio": "intersections"}


def _opzione(answer: str, options: list[str]) -> tuple[str | None, str]:
    text, spans, taken = answer.lower(), [], []
    for opt in sorted(options, key=len, reverse=True):
        rx = re.compile(r"(?<![a-z0-9])" + re.escape(opt.lower()) + r"(?![a-z0-9])")
        for m in rx.finditer(text):
            if any(a <= m.start() and m.end() <= b for a, b in taken):
                continue  # dentro un'opzione più lunga già trovata
            taken.append(m.span())
            spans.append((m.start(), m.end(), opt))
    return pc._decidi(pc._menzioni(text, spans))


def _etichetta(answer: str, options: list[str]) -> tuple[str | None, str]:
    spans, taken = [], []
    for opt in sorted(options, key=len, reverse=True):
        for m in re.finditer(r"(?<![A-Za-z0-9])" + re.escape(opt) + r"(?![A-Za-z0-9])", answer):
            if any(a <= m.start() and m.end() <= b for a, b in taken):
                continue
            taken.append(m.span())
            spans.append((m.start(), m.end(), opt))
    return pc._decidi(pc._menzioni(answer.lower(), spans))


def _numero(answer: str) -> tuple[float | None, str]:
    text = answer.lower()
    spans = [(m.start(), m.end(), float(m.group(0))) for m in _NUMBER.finditer(text)]
    return pc._decidi(pc._menzioni(text, spans))


def atteso(compito: str, gold: str):
    kind = f1_mix.GIUDIZIO[compito]
    if kind in _PILOTA:
        return pc.valore_atteso(_PILOTA[kind], gold)
    if kind == "elenco":
        return elenco.atteso(gold)
    if kind == "numero":
        value, why = _numero(gold)
        if value is None:
            raise ValueError(f"{compito}: gold {gold!r} non numerico ({why})")
        return value
    return gold


def valuta(compito: str, generated: str | None, gold: str, opzioni: list[str] | None = None) -> dict:
    """Esito di una risposta generata per un compito F1 (famiglia/tipo)."""
    if compito not in f1_mix.GIUDIZIO:
        raise ValueError(f"compito {compito!r}")
    kind = f1_mix.GIUDIZIO[compito]
    if kind == "mm":
        raise ValueError(f"{compito}: compito multimodale, si giudica con limite_vl.mm_punteggio")
    if kind in _PILOTA:
        out = pc.valuta(_PILOTA[kind], generated, gold)
        return {**out, "giudizio": kind}
    if kind == "elenco":
        return elenco.valuta(generated, gold)
    expected = atteso(compito, gold)
    if kind in ("opzione", "etichetta") and (not opzioni or gold not in opzioni):
        raise ValueError(f"{compito}: opzioni {opzioni} senza il gold {gold!r}")
    if generated is None:
        return {"esito": "mancante", "valore": None, "atteso": expected, "motivo": "nessuna predizione",
                "estratta": None, "giudizio": kind}
    answer, why = pc.finale(generated)
    if answer is None:
        return {"esito": "non interpretabile", "valore": None, "atteso": expected, "motivo": why, "estratta": None,
                "giudizio": kind}
    value, why = {"opzione": lambda a: _opzione(a, opzioni), "etichetta": lambda a: _etichetta(a, opzioni),
                  "numero": _numero}[kind](answer)
    if value is None:
        outcome = "errato" if why == pc.CONFLITTO else "non interpretabile"
        return {"esito": outcome, "valore": None, "atteso": expected, "motivo": why, "estratta": answer, "giudizio": kind}
    ok = value == expected
    return {"esito": "corretto" if ok else "errato", "valore": value, "atteso": expected, "motivo": "" if ok else "diversa",
            "estratta": answer, "giudizio": kind}
