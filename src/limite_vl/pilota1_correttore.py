"""Correttore deterministico delle risposte aperte del pilota 1 e metrica primaria per coppie (docs/SCHEDA_PILOTA_1.md
§7.4). Le regole sono fissate prima di vedere gli esiti dei modelli e collaudate in tests/test_pilota1_correttore.py.

**Estrazione** (`estrai`): dal testo generato si prende il contenuto dell'ultimo \\boxed{...}, se c'è, altrimenti il testo
dopo l'ultimo </think>. Poi si tengono la prima riga non vuota senza spazi esterni, virgolette, apici inversi e
punteggiatura finale. I trattini Unicode usati come meno (U+2212 e simili) diventano '-'.

**Per compito** (`valuta`):
- **quadrant:** valgono first, second, third e fourth, gli ordinali 1st..4th e un numerale romano o una cifra accanto a
  «quadrant» o come risposta intera (I, II, III, IV, 1-4). Due quadranti diversi nella stessa risposta danno errato
  (contraddittoria).
- **coords:** serve una coppia di interi con segno nell'ordine (x, y), cioè "(x, y)" con o senza parentesi e spazi,
  oppure "x = .., y = ..". Due coppie diverse danno errato (contraddittoria); l'ordine inverso dà errato con motivo
  «coordinate invertite». Decimali o un numero solo danno non determinato.
- **intersections:** un intero in cifre o in parole (zero..five, none, once, twice, thrice, «no intersections»).
  «two graphs/curves/functions/lines/parabolas» non conta come numero. Due numeri diversi danno errato
  (contraddittoria). Conta solo il tratto disegnato, come nel gold.

**Esiti:** corretto, errato, non determinato (formato non riconosciuto) ed errore tecnico (nessun testo generato). I
non determinati contano come errori e si riportano a parte.

`metriche_coppie` dà, per compito, la quota di coppie con entrambe le risposte corrette, con intervallo esatto di
Clopper-Pearson bilaterale (limite_vl.estimate), più l'accuratezza per variante e la quota di coppie in cui la risposta
cambia. `immagine_neutra` è l'immagine bianca della stessa dimensione per il controllo T2.

Solo libreria standard; Pillow serve solo a immagine_neutra.
"""
from __future__ import annotations

import re
from collections import defaultdict
from fractions import Fraction

TASKS = ("quadrant", "coords", "intersections")
ESITI = ("corretto", "errato", "non determinato", "errore tecnico")
QUADRANTS = ("first", "second", "third", "fourth")
MINUS = "−‒–—―﹣－"  # meno e trattini che un modello può usare come meno
_Q_WORDS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4}
_Q_NUMERALS = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "1": 1, "2": 2, "3": 3, "4": 4}
_N_WORDS = {"zero": 0, "none": 0, "one": 1, "once": 1, "two": 2, "twice": 2, "three": 3, "thrice": 3, "four": 4,
            "five": 5}
_INT = r"[+-]?\d+"
_PAIR_PAREN = re.compile(rf"\(\s*({_INT})\s*[,;]\s*({_INT})\s*\)")
_PAIR_BARE = re.compile(rf"(?<![\w.])({_INT})\s*[,;]\s*({_INT})(?![\w.])")
_LABELED = {axis: re.compile(rf"\b{axis}\s*[=:]\s*({_INT})(?![\w.])") for axis in ("x", "y")}
_PLURAL_SUBJECT = re.compile(r"\btwo\s+(graphs|curves|functions|lines|parabolas)\b")
_NO_INTERSECTION = re.compile(r"\bno\s+(intersections?|intersection\s+points?|points?|times)\b")
ALPHA = Fraction(1, 20)


def normalizza(text: str) -> str:
    return text.translate({ord(c): "-" for c in MINUS})


def _boxed(text: str) -> str | None:
    """Contenuto dell'ultimo \\boxed{...}, con le graffe annidate; None se non c'è o non si chiude."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i, depth = start + len("\\boxed{"), 1
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i:j]
    return None


def estrai(text: str) -> str:
    """La risposta da valutare nel testo generato (vedi il modulo)."""
    text = normalizza(text)
    boxed = _boxed(text)
    if boxed is not None:
        text = boxed
    elif "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    answer = lines[0].strip().strip("`\"'“”‘’").strip()
    return answer.rstrip(".!;:").strip()


def _quadrant(answer: str) -> tuple[int | None, str]:
    tokens = re.findall(r"[a-z0-9]+", answer.lower())
    found = {_Q_WORDS[t] for t in tokens if t in _Q_WORDS}
    for i, t in enumerate(tokens):
        if t == "quadrant":
            for j in (i - 1, i + 1):
                if 0 <= j < len(tokens) and tokens[j] in _Q_NUMERALS:
                    found.add(_Q_NUMERALS[tokens[j]])
    if not found and len(tokens) == 1 and tokens[0] in _Q_NUMERALS:
        found.add(_Q_NUMERALS[tokens[0]])
    if len(found) > 1:
        return None, "contraddittoria"
    if not found:
        return None, "non riconosciuta"
    return found.pop(), ""


def _coords(answer: str) -> tuple[tuple[int, int] | None, str]:
    text = answer.lower()
    labeled = {axis: rx.findall(text) for axis, rx in _LABELED.items()}
    if all(len(v) == 1 for v in labeled.values()):
        return (int(labeled["x"][0]), int(labeled["y"][0])), ""
    if re.search(r"\d\.\d", text):
        return None, "decimali"
    pairs = {(int(a), int(b)) for a, b in _PAIR_PAREN.findall(text)}
    if not pairs and len(re.findall(_INT, text)) == 2:
        pairs = {(int(a), int(b)) for a, b in _PAIR_BARE.findall(text)}
    if len(pairs) > 1:
        return None, "contraddittoria"
    if not pairs:
        return None, "non riconosciuta"
    return pairs.pop(), ""


def _count(answer: str) -> tuple[int | None, str]:
    text = _PLURAL_SUBJECT.sub(" ", answer.lower())
    if re.search(r"\d\.\d", text):
        return None, "decimali"
    found = {int(x) for x in re.findall(r"(?<![\w.])\d+(?![\w.])", text)}
    found |= {_N_WORDS[t] for t in re.findall(r"[a-z]+", text) if t in _N_WORDS}
    if _NO_INTERSECTION.search(text):
        found.add(0)
    if len(found) > 1:
        return None, "contraddittoria"
    if not found:
        return None, "non riconosciuta"
    return found.pop(), ""


PARSERS = {"quadrant": _quadrant, "coords": _coords, "intersections": _count}


def valore_atteso(task: str, gold: str):
    """La risposta del gold nella forma confrontabile (quadrante 1-4, coppia di interi, conteggio)."""
    value, why = PARSERS[task](normalizza(gold))
    if value is None:
        raise ValueError(f"{task}: gold {gold!r} non leggibile ({why})")
    return value


def valuta(task: str, generated: str | None, gold: str) -> dict:
    """Esito di una risposta generata rispetto al gold del compito."""
    if task not in TASKS:
        raise ValueError(f"compito {task!r}")
    expected = valore_atteso(task, gold)
    if generated is None:
        return {"esito": "errore tecnico", "valore": None, "atteso": expected, "motivo": "nessun testo generato",
                "estratta": None}
    answer = estrai(generated)
    value, why = PARSERS[task](answer)
    if value is None:
        outcome = "errato" if why == "contraddittoria" else "non determinato"
        return {"esito": outcome, "valore": None, "atteso": expected, "motivo": why, "estratta": answer}
    if value == expected:
        return {"esito": "corretto", "valore": value, "atteso": expected, "motivo": "", "estratta": answer}
    why = "coordinate invertite" if task == "coords" and value == expected[::-1] and value[0] != value[1] else "diversa"
    return {"esito": "errato", "valore": value, "atteso": expected, "motivo": why, "estratta": answer}


def _interval(n: int, k: int, alpha: Fraction = ALPHA) -> tuple[float, float]:
    """Intervallo esatto di Clopper-Pearson bilaterale per k successi su n, al livello 1 - alpha."""
    from limite_vl import estimate

    half = alpha / 2
    upper = estimate.clopper_pearson_upper(n, k, half)
    lower = 1.0 - estimate.clopper_pearson_upper(n, n - k, half)
    return max(0.0, lower), upper


def metriche_coppie(rows: list[dict]) -> dict:
    """rows: una per immagine, con coppia, compito, variante ("a" o "b") ed esito di valuta() (più "valore"). Per compito:
    coppie, coppie con entrambe corrette, quota con intervallo al 95%, accuratezza per variante, non determinati,
    contraddittorie, coordinate invertite e coppie in cui la risposta riconosciuta cambia fra a e b. Una coppia senza
    entrambe le varianti conta come sbagliata ed è riportata come incompleta."""
    by_pair: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    for r in rows:
        if r["variante"] in by_pair[(r["compito"], r["coppia"])]:
            raise ValueError(f"variante ripetuta: {r['coppia']} {r['variante']}")
        by_pair[(r["compito"], r["coppia"])][r["variante"]] = r
    out = {}
    for task in TASKS:
        pairs = [v for (t, _), v in by_pair.items() if t == task]
        if not pairs:
            continue
        n = len(pairs)
        both = sum(all(v.get(x, {}).get("esito") == "corretto" for x in "ab") for v in pairs)
        incomplete = sum(set(v) != {"a", "b"} for v in pairs)
        items = [r for v in pairs for r in v.values()]
        changed = sum(1 for v in pairs if set(v) == {"a", "b"} and v["a"].get("valore") is not None
                      and v["b"].get("valore") is not None and v["a"]["valore"] != v["b"]["valore"])
        lo, hi = _interval(n, both)
        out[task] = {
            "coppie": n, "coppie_corrette": both, "quota": both / n, "ic95": [lo, hi], "incomplete": incomplete,
            "accuratezza_variante": {x: sum(v.get(x, {}).get("esito") == "corretto" for v in pairs) / n for x in "ab"},
            "esiti": {e: sum(r["esito"] == e for r in items) for e in ESITI},
            "contraddittorie": sum(r.get("motivo") == "contraddittoria" for r in items),
            "coordinate_invertite": sum(r.get("motivo") == "coordinate invertite" for r in items),
            "risposta_cambia": changed / n}
    return out


def immagine_neutra(width: int, height: int):
    """Controllo T2: immagine bianca RGB della stessa dimensione dell'immagine vera."""
    from PIL import Image

    return Image.new("RGB", (width, height), (255, 255, 255))
