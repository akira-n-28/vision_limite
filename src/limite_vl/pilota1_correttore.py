"""Correttore deterministico delle risposte aperte del pilota 1 e metrica primaria per coppie (docs/SCHEDA_PILOTA_1.md
§7.4). Le regole sono fissate prima di vedere gli esiti dei modelli e collaudate in tests/test_pilota1_correttore.py.

**Risposta finale** (`finale`, `estrai`). Prima si isola la risposta finale, poi si cerca \\boxed{}:
- se c'è </think>, la risposta finale è il testo dopo l'ultimo </think>; un \\boxed{} dentro il ragionamento non conta;
- un <think> senza chiusura (anche dopo l'ultimo </think>) lascia la risposta mancante: «ragionamento non chiuso»;
- nella risposta finale si prende il contenuto dell'ultimo \\boxed{...}, se c'è; un \\boxed{ senza chiusura lascia la
  risposta mancante;
- poi la prima riga non vuota, senza spazi esterni, virgolette, apici inversi e punteggiatura finale. I trattini Unicode
  usati come meno (U+2212 e simili) diventano '-'; \\text{}, \\mathrm{}, \\textbf{}, \\mathbf{}, \\left, \\right e $
  si tolgono lasciando il contenuto.

**Menzioni ed esclusioni.** In ogni compito si cercano le menzioni di un valore (quadrante, coppia o coordinata
etichettata, conteggio). Una menzione è *esclusa* se la precede una negazione (not, no, never, neither, nor, except,
excluding, cannot, le forme in n't, rather than, instead of, other than) separata da lei solo da parole di raccordo
(`RACCORDO`: articoli, preposizioni, «is», «quadrant», «or», «and», …) o da altre menzioni. Punteggiatura e ogni altra
parola chiudono la portata della negazione. Poi:
- un solo valore affermato: è la risposta (le alternative escluse non contano: «second quadrant, not the third» → 2);
- due o più valori affermati diversi, o un valore insieme affermato ed escluso: «contraddittoria», cioè due risposte in
  conflitto, che vale errato;
- nessun valore affermato ma qualcuno escluso: «solo alternative escluse», non interpretabile («Not in the second
  quadrant» da solo non identifica un quadrante);
- nessuna menzione: «non riconosciuta», non interpretabile.

**Per compito** (`valuta`):
- **quadrant:** first..fourth, 1st..4th; un numerale romano o una cifra accanto a «quadrant» (I solo se dopo
  «quadrant» e in fondo alla frase o prima di un segno, perché altrimenti è il pronome); ii, iii e iv anche altrove se la
  risposta nomina «quadrant»; un numerale o una cifra come risposta intera.
- **coords:** coppie di interi con segno fra parentesi, coordinate etichettate «x = .., y = ..» e, se mancano entrambe,
  una coppia senza parentesi quando la risposta ha esattamente due interi. L'ordine è (x, y): l'inverso vale errato con
  motivo «coordinate invertite». Valori diversi (per esempio «x=-4, y=-6 or (1, 2)») sono in conflitto. Una coordinata
  etichettata da sola deve concordare con la coppia affermata: «(-4, -6), but x = 1» è in conflitto, «(-4, -6), so
  x = -4» vale (-4, -6). Un numero decimale rende la risposta non interpretabile.
- **intersections:** cifre o parole (zero..five, none, once, twice, thrice), «no intersections» e simili, «do not
  intersect», «never intersect». «two/2 graphs, curves, functions, lines, parabolas» non è un conteggio; coppie fra
  parentesi e coordinate etichettate (punti d'intersezione) non sono conteggi. Un intero negativo («-2») rende la
  risposta non interpretabile, come un decimale, e così un conteggio non esatto: un qualificatore prima del numero
  (more/fewer/less/greater than, at least, at most, up to, over, under, about, around, approximately, roughly, nearly,
  almost) o «or more», «or fewer», «+» dopo («more than 2 intersections» non riceve credito, «exactly 2
  intersections» vale 2). Conta solo il tratto disegnato, come nel gold.

**Esiti** (`ESITI`): corretto; errato, cioè risposta diversa dal gold o in conflitto; non interpretabile, cioè formato
non riconosciuto, solo alternative escluse, decimali, conteggio negativo o non esatto, risposta finale mancante; mancante, cioè
nessuna predizione per quell'ID. Errati, non interpretabili e mancanti contano come errori e si riportano separati.

**Metrica primaria** (`metriche_esecuzione`). Si parte dall'elenco degli ID opachi attesi per insieme e compito, letto
dalla chiave (`attesi_da_chiave`): 150 coppie per compito sullo sviluppo, 300 sul riservato, meno le coppie di
ESCLUSE (sul riservato `pilota1-riservato-quadrant-0000`, esposta per errore: 299 coppie di quadrant). Una coppia è corretta solo
se entrambe le varianti sono corrette; il denominatore resta il numero di coppie attese anche se mancano predizioni.
Un'esecuzione con predizioni mancanti, anche di una coppia intera, risulta «incompleta». ID duplicati o inattesi e campi
diversi da `CAMPI_PREDIZIONE` fanno rifiutare le predizioni (ValueError). Per compito: coppie corrette con intervallo
esatto di Clopper-Pearson bilaterale al 95% (limite_vl.estimate), accuratezza per variante, esiti, motivi e quota di
coppie in cui la risposta riconosciuta cambia fra a e b. Con `sottogruppi` (nome -> insieme di coppie attese, per
esempio le coppie segnalate per incroci stretti o quasi contatti) la stessa metrica si riporta anche su ciascun gruppo,
col suo denominatore; il punteggio primario resta su tutte le coppie.

`immagine_neutra` è l'immagine bianca della stessa dimensione per il controllo T2.

Solo libreria standard; Pillow serve solo a immagine_neutra.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from fractions import Fraction

TASKS = ("quadrant", "coords", "intersections")
ESITI = ("corretto", "errato", "non interpretabile", "mancante")
COPPIE_ATTESE = {"sviluppo": 150, "riservato": 300}  # coppie per compito nei pacchetti del job 31880
# Coppie escluse dal punteggio cieco, con entrambe le varianti; gli artefatti del job 31880 restano intatti.
ESCLUSE = {"riservato": {"pilota1-riservato-quadrant-0000": {
    "compito": "quadrant",
    "motivo": "esposta per errore il 2026-12-03T16:59:27Z: durante la verifica del supplemento 32090 sono stati "
              "mostrati i primi 900 byte della prima riga di insiemi-1/coppie.jsonl (domanda e modifica di questa "
              "coppia); scheda §17.6"}}}


def coppie_attese(insieme: str, compito: str) -> int:
    """Coppie attese per compito nel punteggio: COPPIE_ATTESE meno le coppie escluse di quel compito."""
    return COPPIE_ATTESE[insieme] - sum(e["compito"] == compito for e in ESCLUSE.get(insieme, {}).values())


def escluse_da_chiave(righe: list[dict], insieme: str) -> dict[str, str]:
    """ID della chiave che appartengono alle coppie escluse -> coppia. Errore se una coppia esclusa non c'è con
    entrambe le varianti e il compito registrato: l'esclusione deve colpire esattamente quelle due immagini."""
    out, found = {}, defaultdict(set)
    for r in righe:
        e = ESCLUSE.get(insieme, {}).get(r["coppia"])
        if e is not None:
            if r["compito"] != e["compito"]:
                raise ValueError(f"coppia esclusa {r['coppia']} col compito {r['compito']!r}")
            found[r["coppia"]].add(r["variante"])
            out[r["id"]] = r["coppia"]
    for c in ESCLUSE.get(insieme, {}):
        if found.get(c) != {"a", "b"}:
            raise ValueError(f"coppia esclusa {c}: varianti trovate {sorted(found.get(c, ()))}")
    return out
CAMPI_PREDIZIONE = {"id", "testo", "eos", "token_generati"}  # obbligatori id e testo
QUADRANTS = ("first", "second", "third", "fourth")
MINUS = "−‒–—―﹣－"  # meno e trattini che un modello può usare come meno
CONFLITTO = "contraddittoria"
ALPHA = Fraction(1, 20)

_Q_WORDS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4}
_Q_NUMERALS = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "1": 1, "2": 2, "3": 3, "4": 4}
_N_WORDS = {"zero": 0, "none": 0, "one": 1, "once": 1, "two": 2, "twice": 2, "three": 3, "thrice": 3, "four": 4,
            "five": 5}
_INT = r"[+-]?\d+"

_Q_ORDINAL = re.compile(r"\b(first|second|third|fourth|1st|2nd|3rd|4th)\b")
_Q_AFTER = re.compile(r"\bquadrants?\s+(iv|iii|ii|[1-4])\b")
_Q_AFTER_I = re.compile(r"\bquadrants?\s+(i)\s*(?=$|[^\w\s])")
_Q_BEFORE = re.compile(r"\b(iv|iii|ii|[1-4])\s+quadrants?\b")
_Q_ROMAN = re.compile(r"\b(iv|iii|ii)\b")
_Q_ALONE = re.compile(r"^\W*(iv|iii|ii|i|[1-4])\W*$")

_PAIR_PAREN = re.compile(rf"\(\s*({_INT})\s*[,;]\s*({_INT})\s*\)")
_PAIR_BARE = re.compile(rf"(?<![\w.])({_INT})\s*[,;]\s*({_INT})(?![\w.])")
_LABELED = re.compile(rf"\b([xy])\s*[=:]\s*({_INT})(?![\w.])")
_DECIMAL = re.compile(r"\d\.\d")

_PLURAL_SUBJECT = re.compile(r"\b(?:two|2)\s+(?:graphs|curves|functions|lines|parabolas)\b")
_ZERO_PHRASE = re.compile(
    r"\bno\s+(?:common\s+points?|intersection\s+points?|points?\s+of\s+intersection|intersections?|points?|times)\b"
    r"|\b(?:do|does|did)\s+not\s+(?:intersect|cross|meet)\b"
    r"|\b(?:don|doesn|didn)['’]t\s+(?:intersect|cross|meet)\b"
    r"|\bnever\s+(?:intersect|cross|meet)\b")
_COUNT_DIGITS = re.compile(r"(?<![\w.])(-?)(\d+)(?![\w.])")
_COUNT_WORDS = re.compile(r"\b(" + "|".join(_N_WORDS) + r")\b")
_COUNT_TOKEN = r"(?:\d+|" + "|".join(_N_WORDS) + r")\b"
_INEXACT = re.compile(
    r"(?:\b(?:more|fewer|less|greater)\s+than|\bat\s+(?:least|most)|\bup\s+to|"
    r"\b(?:over|under|about|around|approximately|approx|roughly|nearly|almost))"
    r"(?:\s+(?:the|a|an))*\s+" + _COUNT_TOKEN
    + r"|(?<![\w.])" + _COUNT_TOKEN + r"(?:\s+or\s+(?:more|fewer|less)\b|\s*\+(?![\d]))")

_NEG_PHRASES = re.compile(r"\b(?:rather\s+than|instead\s+of|other\s+than)\b")
_NEG_WORDS = {"not", "no", "never", "neither", "nor", "except", "excluding", "cannot"}
RACCORDO = frozenset({
    "the", "a", "an", "in", "on", "at", "of", "to", "is", "are", "was", "were", "be", "being", "it", "its", "it's",
    "that", "this", "point", "located", "lies", "lie", "lying", "quadrant", "quadrants", "or", "and", "either",
    "inside", "within", "also", "exactly", "just", "only", "equal", "equals", "times", "time", "intersection",
    "intersections", "coordinate", "coordinates", "answer", "really", "actually", "even"})
_TOKEN = re.compile(r"[a-z0-9]+(?:['’][a-z]+)?|[^\s*_`\"'“”‘’]")
_LATEX_WRAP = re.compile(r"\\(?:text|textbf|mathrm|mathbf|operatorname)\s*\{([^{}]*)\}")


def normalizza(text: str) -> str:
    return text.translate({ord(c): "-" for c in MINUS})


def _boxed(text: str) -> tuple[str | None, bool]:
    """(contenuto dell'ultimo \\boxed{...} con le graffe annidate, chiuso): (None, True) se non c'è, (None, False) se
    l'ultimo non si chiude."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None, True
    i, depth = start + len("\\boxed{"), 1
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i:j], True
    return None, False


def _latex(text: str) -> str:
    prev = None
    while prev != text:
        prev, text = text, _LATEX_WRAP.sub(r"\1", text)
    text = re.sub(r"\\(?:left|right)(?![A-Za-z])", "", text)
    return text.replace("$", "").replace("\\,", " ").replace("\\!", "").replace("\\ ", " ")


def finale(text: str) -> tuple[str | None, str]:
    """(risposta finale da valutare, motivo se manca): vedi il modulo."""
    text = normalizza(text)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    if "<think>" in text:
        return None, "ragionamento non chiuso"
    boxed, closed = _boxed(text)
    if not closed:
        return None, "\\boxed non chiuso"
    if boxed is not None:
        text = boxed
    lines = [line.strip() for line in _latex(text).splitlines() if line.strip()]
    if not lines:
        return "", ""
    answer = lines[0].strip().strip("`\"'“”‘’").strip()
    return answer.rstrip(".!;:").strip(), ""


def estrai(text: str) -> str:
    """La risposta da valutare nel testo generato ("" se la risposta finale manca)."""
    answer, _ = finale(text)
    return answer or ""


def _menzioni(text: str, spans: list[tuple[int, int, object]]) -> list[tuple[object, bool]]:
    """[(valore, escluso)] per le menzioni (inizio, fine, valore), in ordine di posizione. Esclusa = preceduta da una
    negazione da cui la separano solo parole di RACCORDO o altre menzioni."""
    out: list[tuple[object, bool]] = []
    negating = False

    def gap(segment: str) -> None:
        nonlocal negating
        for tok in _TOKEN.findall(_NEG_PHRASES.sub(" not ", segment)):
            if tok in _NEG_WORDS or tok.endswith(("n't", "n’t")):
                negating = True
            elif tok not in RACCORDO:
                negating = False

    pos = 0
    for start, end, value in sorted(spans, key=lambda s: s[0]):
        gap(text[pos:start])
        out.append((value, negating))
        pos = end
    gap(text[pos:])
    return out


def _decidi(mentions: list[tuple[object, bool]]) -> tuple[object | None, str]:
    affirmed = {v for v, excluded in mentions if not excluded}
    excluded = {v for v, ex in mentions if ex}
    if len(affirmed) > 1 or affirmed & excluded:
        return None, CONFLITTO
    if affirmed:
        return affirmed.pop(), ""
    if excluded:
        return None, "solo alternative escluse"
    return None, "non riconosciuta"


def _spans(rx: re.Pattern, text: str, value, taken: set[int], group: int = 1) -> list[tuple[int, int, object]]:
    out = []
    for m in rx.finditer(text):
        if m.start(group) not in taken:
            taken.add(m.start(group))
            out.append((m.start(group), m.end(group), value(m)))
    return out


def _quadrant(answer: str) -> tuple[int | None, str]:
    text, taken = answer.lower(), set()
    spans = _spans(_Q_ORDINAL, text, lambda m: _Q_WORDS[m.group(1)], taken)
    for rx in (_Q_AFTER, _Q_AFTER_I, _Q_BEFORE):
        spans += _spans(rx, text, lambda m: _Q_NUMERALS[m.group(1)], taken)
    if re.search(r"\bquadrants?\b", text):
        spans += _spans(_Q_ROMAN, text, lambda m: _Q_NUMERALS[m.group(1)], taken)
    if not spans:
        spans = _spans(_Q_ALONE, text, lambda m: _Q_NUMERALS[m.group(1)], taken)
    return _decidi(_menzioni(text, spans))


def _coords(answer: str) -> tuple[tuple[int, int] | None, str]:
    text, taken = answer.lower(), set()
    if _DECIMAL.search(text):
        return None, "decimali"
    spans = _spans(_PAIR_PAREN, text, lambda m: ("coppia", (int(m.group(1)), int(m.group(2)))), taken, 0)
    spans += _spans(_LABELED, text, lambda m: (m.group(1), int(m.group(2))), taken, 0)
    if not spans and len(re.findall(_INT, text)) == 2:
        spans = _spans(_PAIR_BARE, text, lambda m: ("coppia", (int(m.group(1)), int(m.group(2)))), taken, 0)
    mentions = _menzioni(text, spans)
    labeled = {axis: {(v, ex) for (k, v), ex in mentions if k == axis} for axis in "xy"}
    pairs = [(v, ex) for (k, v), ex in mentions if k == "coppia"]
    xs = {v for v, ex in labeled["x"] if not ex}
    ys = {v for v, ex in labeled["y"] if not ex}
    if len(xs) > 1 or len(ys) > 1:
        return None, CONFLITTO
    if xs and ys:
        pairs.append(((xs.pop(), ys.pop()), False))
    elif xs or ys:  # una sola coordinata etichettata: deve concordare con ogni coppia affermata
        affirmed = {v for v, ex in pairs if not ex}
        axis, value = (0, next(iter(xs))) if xs else (1, next(iter(ys)))
        if any(p[axis] != value for p in affirmed):
            return None, CONFLITTO
    elif any(ex for v, ex in labeled["x"] | labeled["y"]) and not pairs:
        return None, "solo alternative escluse"
    return _decidi(pairs)


def _count(answer: str) -> tuple[int | None, str]:
    text = answer.lower()
    if _DECIMAL.search(text):
        return None, "decimali"
    blocked = [m.span() for rx in (_PLURAL_SUBJECT, _PAIR_PAREN, _LABELED) for m in rx.finditer(text)]

    def free(m: re.Match) -> bool:
        return not any(a < m.end() and m.start() < b for a, b in blocked)

    if any(free(m) for m in _INEXACT.finditer(text)):
        return None, "conteggio non esatto"
    zero = [(m.start(), m.end(), 0) for m in _ZERO_PHRASE.finditer(text) if free(m)]
    blocked += [(a, b) for a, b, _ in zero]
    digits = [m for m in _COUNT_DIGITS.finditer(text) if free(m)]
    if any(m.group(1) for m in digits):
        return None, "conteggio negativo"
    spans = zero + [(m.start(), m.end(), int(m.group(2))) for m in digits]
    spans += [(m.start(), m.end(), _N_WORDS[m.group(1)]) for m in _COUNT_WORDS.finditer(text) if free(m)]
    return _decidi(_menzioni(text, spans))


PARSERS = {"quadrant": _quadrant, "coords": _coords, "intersections": _count}


def valore_atteso(task: str, gold: str):
    """La risposta del gold nella forma confrontabile (quadrante 1-4, coppia di interi, conteggio)."""
    value, why = PARSERS[task](normalizza(gold))
    if value is None:
        raise ValueError(f"{task}: gold {gold!r} non leggibile ({why})")
    return value


def valuta(task: str, generated: str | None, gold: str) -> dict:
    """Esito di una risposta generata rispetto al gold del compito; generated=None vale predizione mancante."""
    if task not in TASKS:
        raise ValueError(f"compito {task!r}")
    expected = valore_atteso(task, gold)
    if generated is None:
        return {"esito": "mancante", "valore": None, "atteso": expected, "motivo": "nessuna predizione",
                "estratta": None}
    answer, why = finale(generated)
    if answer is None:
        return {"esito": "non interpretabile", "valore": None, "atteso": expected, "motivo": why, "estratta": None}
    value, why = PARSERS[task](answer)
    if value is None:
        outcome = "errato" if why == CONFLITTO else "non interpretabile"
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


def attesi_da_chiave(righe: list[dict], insieme: str) -> dict[str, dict]:
    """ID opachi attesi di un insieme, dalla chiave del pacchetto di valutazione: id -> {coppia, compito, variante,
    risposta}. Rifiuta (ValueError) ID ripetuti, compiti o varianti ignoti, gold illeggibili, coppie senza entrambe le
    varianti o in due compiti e un numero di coppie per compito diverso da COPPIE_ATTESE[insieme]."""
    if insieme not in COPPIE_ATTESE:
        raise ValueError(f"insieme {insieme!r}, ammessi {sorted(COPPIE_ATTESE)}")
    escluse = escluse_da_chiave(righe, insieme)
    righe = [r for r in righe if r["id"] not in escluse]
    out: dict[str, dict] = {}
    pairs: dict[str, dict[str, str]] = defaultdict(dict)
    task_of: dict[str, str] = {}
    for r in righe:
        rid, task, pair, variant = r["id"], r["compito"], r["coppia"], r["variante"]
        if rid in out:
            raise ValueError(f"chiave: ID ripetuto {rid}")
        if task not in TASKS or variant not in ("a", "b"):
            raise ValueError(f"chiave: {rid} con compito {task!r} o variante {variant!r}")
        if task_of.setdefault(pair, task) != task:
            raise ValueError(f"chiave: la coppia {pair} è in due compiti")
        if variant in pairs[pair]:
            raise ValueError(f"chiave: variante {variant} ripetuta nella coppia {pair}")
        valore_atteso(task, r["risposta"])
        pairs[pair][variant] = rid
        out[rid] = {"coppia": pair, "compito": task, "variante": variant, "risposta": r["risposta"]}
    broken = sorted(p for p, v in pairs.items() if set(v) != {"a", "b"})
    if broken:
        raise ValueError(f"chiave: coppie senza entrambe le varianti: {broken[:5]}")
    per_task = Counter(task_of.values())
    want = {t: coppie_attese(insieme, t) for t in TASKS}
    if any(per_task.get(t, 0) != want[t] for t in TASKS) or set(per_task) - set(TASKS):
        raise ValueError(f"chiave: coppie per compito {dict(per_task)}, attese {want}")
    return out


def controlla_predizioni(predizioni: list[dict], attesi: dict[str, dict]) -> dict[str, str]:
    """id -> testo. Rifiuta (ValueError) campi diversi da CAMPI_PREDIZIONE, id o testo non stringa, ID duplicati e ID
    inattesi; le predizioni mancanti non sono un errore qui."""
    out: dict[str, str] = {}
    dup, extra = set(), set()
    for r in predizioni:
        if not {"id", "testo"} <= set(r) or set(r) - CAMPI_PREDIZIONE:
            raise ValueError(f"predizione con campi {sorted(r)}: servono id e testo, ammessi {sorted(CAMPI_PREDIZIONE)}")
        if not isinstance(r["id"], str) or not isinstance(r["testo"], str):
            raise ValueError(f"predizione {r.get('id')!r}: id e testo devono essere stringhe")
        if r["id"] in out:
            dup.add(r["id"])
        if r["id"] not in attesi:
            extra.add(r["id"])
        out[r["id"]] = r["testo"]
    if dup:
        raise ValueError(f"ID duplicati nelle predizioni: {sorted(dup)[:10]} ({len(dup)})")
    if extra:
        raise ValueError(f"ID inattesi nelle predizioni: {sorted(extra)[:10]} ({len(extra)})")
    return out


def metriche_esecuzione(attesi: dict[str, dict], predizioni: list[dict], insieme: str,
                        sottogruppi: dict[str, set[str]] | None = None) -> dict:
    """Metrica per coppie di un'esecuzione su un insieme: vedi il modulo. `attesi` viene da attesi_da_chiave;
    `sottogruppi`: nome -> coppie (tutte fra quelle attese), riportate anche a parte."""
    texts = controlla_predizioni(predizioni, attesi)
    items: dict[str, dict] = {}
    for rid, k in attesi.items():
        r = valuta(k["compito"], texts.get(rid), k["risposta"])
        items[rid] = {**k, "id": rid, "esito": r["esito"], "motivo": r["motivo"], "valore": r["valore"]}
    by_pair: dict[str, dict[str, dict]] = defaultdict(dict)
    for it in items.values():
        by_pair[it["coppia"]][it["variante"]] = it
    per_task = {}
    for task in TASKS:
        want = coppie_attese(insieme, task)
        pairs = [v for v in by_pair.values() if v["a"]["compito"] == task]
        if len(pairs) != want:
            raise ValueError(f"{task}: {len(pairs)} coppie attese, servono {want}")
        rows = [it for v in pairs for it in v.values()]
        both = sum(v["a"]["esito"] == v["b"]["esito"] == "corretto" for v in pairs)
        incomplete = [p for p, v in by_pair.items() if v["a"]["compito"] == task
                      and "mancante" in (v["a"]["esito"], v["b"]["esito"])]
        whole = sum(v["a"]["esito"] == v["b"]["esito"] == "mancante" for v in pairs)
        changed = sum(v["a"]["valore"] is not None and v["b"]["valore"] is not None and v["a"]["valore"] != v["b"]["valore"]
                      for v in pairs)
        lo, hi = _interval(want, both)
        per_task[task] = {
            "coppie_attese": want, "coppie_corrette": both, "quota": both / want, "ic95": [lo, hi],
            "accuratezza_variante": {x: sum(v[x]["esito"] == "corretto" for v in pairs) / want for x in "ab"},
            "immagini_corrette": sum(it["esito"] == "corretto" for it in rows),
            "accuratezza_immagini": sum(it["esito"] == "corretto" for it in rows) / (2 * want),
            "esiti": {e: sum(it["esito"] == e for it in rows) for e in ESITI},
            "motivi": dict(Counter(it["motivo"] for it in rows if it["motivo"])),
            "coppie_incomplete": len(incomplete), "coppie_senza_predizioni": whole,
            "risposta_cambia": changed / want}
    groups = {}
    for name, members in (sottogruppi or {}).items():
        unknown = sorted(set(members) - set(by_pair))
        if unknown:
            raise ValueError(f"sottogruppo {name}: coppie non attese {unknown[:5]}")
        groups[name] = {}
        for task in TASKS:
            pairs = [by_pair[c] for c in sorted(members) if by_pair[c]["a"]["compito"] == task]
            if not pairs:
                continue
            k = sum(v["a"]["esito"] == v["b"]["esito"] == "corretto" for v in pairs)
            lo, hi = _interval(len(pairs), k)
            images = sum(v[x]["esito"] == "corretto" for v in pairs for x in "ab")
            groups[name][task] = {"coppie": len(pairs), "coppie_corrette": k, "quota": k / len(pairs), "ic95": [lo, hi],
                                  "immagini_corrette": images, "accuratezza_immagini": images / (2 * len(pairs)),
                                  "coppie_incomplete": sum("mancante" in (v["a"]["esito"], v["b"]["esito"]) for v in pairs)}
    missing = sorted(rid for rid, it in items.items() if it["esito"] == "mancante")
    return {"insieme": insieme, "id_attesi": len(attesi), "predizioni": len(texts), "mancanti": len(missing),
            "id_mancanti": missing[:50], "completa": not missing, "esecuzione": "completa" if not missing else "incompleta",
            "per_compito": per_task, "sottogruppi": groups, "per_id": [items[rid] for rid in sorted(items)]}


def immagine_neutra(width: int, height: int):
    """Controllo T2: immagine bianca RGB della stessa dimensione dell'immagine vera."""
    from PIL import Image

    return Image.new("RGB", (width, height), (255, 255, 255))
