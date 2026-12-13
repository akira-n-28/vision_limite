"""Correttore del pilota di algebra dal grafico (docs/SCHEDA_PILOTA_1.md §28), fissato prima di osservare le predizioni
del lotto e collaudato in tests/test_algebra_grafico.py.

**Risposta finale**: `pilota1_correttore.finale`, la regola del pilota 1 senza modifiche. Testo dopo l'ultimo </think>;
un <think> non chiuso lascia la risposta mancante; contenuto dell'ultimo \\boxed{...} (un \\boxed{ non chiuso lascia la
risposta mancante); poi la prima riga non vuota, senza virgolette e punteggiatura finale, con i meno Unicode resi '-' e
\\text{}, \\mathrm{}, \\left, \\right e $ tolti. Conta solo la risposta finale: una soluzione corretta più breve della
derivazione registrata, o senza derivazione, vale come quella lunga.

**Lettura** (compito coords del pilota): `pilota1_correttore.valuta("coords", ...)`, cioè coppia di interi (x, y) fra
parentesi o coordinate etichettate, ordine (x, y), alternative negate escluse, decimali non interpretabili. In un testo
di più righe senza \\boxed la prima riga vale come risposta solo se è una coppia di coordinate (`coppia_sola`: «(1, 5)»,
«D(1, 5)», «D = (1, 5)», «(x, y) = (1, 5)», «x = 1, y = 5»); altrimenti è una derivazione senza conclusione e la
risposta finale manca, come nell'algebra. Così una derivazione troncata che ripete le premesse non vale né errata per
contraddizione né corretta perché la sua prima riga nomina il solo punto chiesto (prova tecnica 32728, scheda §28.8).

**Somma e prodotto** (`valore_razionale`): la risposta finale deve indicare un solo numero razionale esatto.
- Si tengono le parti dopo l'ultimo «=» (per esempio «x_1 + x_2 = 4») o, se non c'è «=», dopo l'ultimo « is »
  («The sum is 4»), e si tolgono spazi, \\(, \\), \\[, \\], parentesi e graffe esterne.
- Resta un razionale scritto come intero, decimale finito (3.5 vale 7/2; 0.333 non vale 1/3), frazione «p/q» o
  \\frac{p}{q} (anche \\dfrac e \\tfrac), col segno davanti o dentro.
- Il valore si confronta col gold in `Fraction`, esattamente.
Esiti come nel pilota 1 (`ESITI`): corretto; errato (valore diverso); non interpretabile, con motivo «senza risposta
finale» (risposta finale mancante o vuota: ragionamento o \\boxed non chiusi, testo vuoto; oppure nessun \\boxed in un
testo di più righe la cui prima riga non è un numero, cioè una derivazione senza conclusione nella forma chiesta) o
«formato» (risposta finale che non è un solo razionale: parole, più numeri, radici, espressioni da calcolare); mancante
(nessuna predizione).
Errati, non interpretabili e mancanti contano come errori e si riportano separati, con i troncamenti al limite di token
(arresto «limite») contati a parte dal punteggio.

Solo libreria standard.
"""
from __future__ import annotations

import re
from fractions import Fraction

from . import pilota1_correttore as P

ESITI = P.ESITI
COMPITI = ("lettura", "somma", "prodotto")
SENZA_RISPOSTA = "senza risposta finale"
FORMATO = "formato"

_NUM = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
_INT = r"[+-]?\d+"
_COPPIA_SOLA = re.compile(rf"^(?:[a-z]\s*)?(?:\(\s*x\s*,\s*y\s*\)\s*)?[=:]?\s*\(\s*{_INT}\s*[,;]\s*{_INT}\s*\)$")
_ETICHETTATE_SOLE = re.compile(rf"^x\s*[=:]\s*{_INT}\s*(?:[,;]|and|,\s*and)?\s*y\s*[=:]\s*{_INT}$")
_RAZ_SEMPLICE = re.compile(rf"^({_NUM})(?:/({_NUM}))?$")
_FRAC = re.compile(r"^([+-]?)\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}$")
_FRAC_CIFRE = re.compile(r"^([+-]?)\\[dt]?frac(\d)(\d)$")  # \frac72


def _decimale(text: str) -> Fraction | None:
    if not re.fullmatch(_NUM, text):
        return None
    return Fraction(text)


def _spoglia(text: str) -> str:
    text = text.replace(" ", "").replace("\\(", "").replace("\\)", "").replace("\\[", "").replace("\\]", "")
    changed = True
    while changed and len(text) >= 2:
        changed = False
        for a, b in (("(", ")"), ("{", "}")):
            if text.startswith(a) and text.endswith(b) and _bilanciata(text[1:-1], a, b):
                text, changed = text[1:-1], True
    return text


def _bilanciata(text: str, a: str, b: str) -> bool:
    depth = 0
    for ch in text:
        depth += (ch == a) - (ch == b)
        if depth < 0:
            return False
    return depth == 0


def _razionale(text: str) -> Fraction | None:
    """Il razionale scritto in `text` (già spogliato), o None."""
    m = _RAZ_SEMPLICE.match(text)
    if m:
        num = _decimale(m.group(1))
        if m.group(2) is None:
            return num
        den = _decimale(m.group(2))
        return None if num is None or den is None or den == 0 else num / den
    m = _FRAC.match(text) or _FRAC_CIFRE.match(text)
    if m:
        num, den = _decimale(_spoglia(m.group(2))), _decimale(_spoglia(m.group(3)))
        if num is None or den is None or den == 0:
            return None
        return -(num / den) if m.group(1) == "-" else num / den
    return None


def valore_razionale(answer: str) -> tuple[Fraction | None, str]:
    """(valore, motivo se manca) dalla risposta finale già estratta da `finale`."""
    text = P.normalizza(answer).strip()
    if not text:
        return None, SENZA_RISPOSTA
    if "=" in text:
        text = text.rsplit("=", 1)[1]
    elif re.search(r"\sis\s", text):
        text = re.split(r"\sis\s", text)[-1]
    value = _razionale(_spoglia(text.strip().rstrip(".!;:")))
    return (value, "") if value is not None else (None, FORMATO)


def _coda(text: str) -> str:
    text = P.normalizza(text)
    return text.rsplit("</think>", 1)[1] if "</think>" in text else text


def ha_boxed(text: str) -> bool:
    """La risposta finale (dopo l'ultimo </think>) contiene un \\boxed{."""
    return "\\boxed{" in _coda(text)


def righe(text: str) -> list[str]:
    return [r for r in _coda(text).splitlines() if r.strip()]


def coppia_sola(answer: str) -> bool:
    """La risposta estratta da `finale` è soltanto una coppia di coordinate, col nome del punto al più."""
    text = P.normalizza(answer).lower()
    for s in ("\\(", "\\)", "\\[", "\\]", "*", "$"):
        text = text.replace(s, "")
    text = text.strip().rstrip(".!;:").strip()
    return bool(_COPPIA_SOLA.match(text) or _ETICHETTATE_SOLE.match(text))


def valore_atteso(compito: str, gold: str):
    if compito == "lettura":
        return P.valore_atteso("coords", gold)
    if compito in ("somma", "prodotto"):
        return Fraction(gold)
    raise ValueError(f"compito {compito!r}")


def valuta(compito: str, generated: str | None, gold: str) -> dict:
    """Esito della risposta generata (None = predizione mancante) rispetto al gold del compito."""
    if compito == "lettura":
        out = P.valuta("coords", generated, gold)
        if (generated is not None and out["estratta"] is not None and not ha_boxed(generated)
                and len(righe(generated)) > 1 and not coppia_sola(out["estratta"])):
            out = {**out, "esito": "non interpretabile", "valore": None,
                   "motivo": f"{SENZA_RISPOSTA} (nessun \\boxed e la prima riga non è una coppia di coordinate)"}
        elif out["esito"] == "non interpretabile" and out["estratta"] is None and generated is not None:
            out = {**out, "motivo": f"{SENZA_RISPOSTA} ({out['motivo']})"}
        out["valore"] = None if out["valore"] is None else list(out["valore"])
        out["atteso"] = list(out["atteso"])
        return out
    expected = valore_atteso(compito, gold)
    if generated is None:
        return {"esito": "mancante", "valore": None, "atteso": str(expected), "motivo": "nessuna predizione",
                "estratta": None}
    answer, why = P.finale(generated)
    if answer is None:
        return {"esito": "non interpretabile", "valore": None, "atteso": str(expected), "motivo": f"{SENZA_RISPOSTA} ({why})",
                "estratta": None}
    value, why = valore_razionale(answer)
    if value is None:
        if why == FORMATO and not ha_boxed(generated) and len(righe(generated)) > 1:
            why = f"{SENZA_RISPOSTA} (nessun \\boxed e la prima riga non è un numero)"
        return {"esito": "non interpretabile", "valore": None, "atteso": str(expected), "motivo": why, "estratta": answer}
    outcome = "corretto" if value == expected else "errato"
    return {"esito": outcome, "valore": str(value), "atteso": str(expected), "motivo": "" if outcome == "corretto" else "diversa",
            "estratta": answer}
