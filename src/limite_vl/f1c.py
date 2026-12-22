"""Dati di F1c: domande visive brevi con risposte verificabili e testi senza informazioni non visibili.

- Domande e risposte: una richiesta con 1-5 domande numerate e una risposta breve per riga (`qa_messages`). Le
  domande MAVIS provengono da f1_mavis o mavis_c9.
- STEM: `visible_caption` tiene solo le sezioni sul contenuto visibile delle descrizioni di Qwen3-VL e toglie le
  frasi che parlano della domanda, del problema o di proprietà dedotte.
- Formule su più righe: `array_rows` divide un ambiente array nelle sue righe, `split_lines` taglia l'immagine nei
  n-1 spazi bianchi più alti se sono nettamente più alti degli altri (scripts/shard_unimer.py --lines).
"""
from __future__ import annotations

import hashlib
import random
import re

from .f2 import _IMAGE_TITLE
from .latex import visible_tokens

QA_ONE = "Answer the question with a short answer.\n"
QA_MANY = "Answer each question with a short answer.\n"


def key_rng(key: str) -> random.Random:
    return random.Random(int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "little"))


def qa_messages(questions: list[dict]) -> tuple[str, str]:
    """(richiesta, risposta) per una o più domande {"q", "answer"}."""
    if len(questions) == 1:
        return QA_ONE + questions[0]["q"], questions[0]["answer"]
    prompt = QA_MANY + "\n".join(f"{i}. {q['q']}" for i, q in enumerate(questions, 1))
    return prompt, "\n".join(f"{i}. {q['answer']}" for i, q in enumerate(questions, 1))


def pick_questions(key: str, items: list[dict]) -> list[dict]:
    """Da 1 a 5 domande diverse, scelte in modo deterministico dalla chiave."""
    if not items:
        raise ValueError(f"{key}: nessuna domanda")
    rng = key_rng(key + "/pick")
    k = min(len(items), rng.choice([1, 2, 3, 3, 4, 5]))
    return rng.sample(items, k)


# ---------------------------------------------------------------- STEM

_ANY_SECTION = re.compile(r"^\s*\*\*\s*([^*:]{2,60}?)\s*:?\s*\*\*\s*:?\s*")
KEEP_SECTIONS = {"scene summary", "explicit component breakdown", "interactions and relationships"}
NON_VISUAL = re.compile(r"\b(question|problem|solv\w*|theorem|infer\w*|implie[sd]|imply|implicit\w*|derived?|assum\w*|"
                        r"likely|suggest\w*|intended|probably|presumabl\w*|answers?|asked|unknown|determine|calculat\w*)\b",
                        re.IGNORECASE)
_PROBLEM_FIGURE = re.compile(r"\b(?:problem|question)\s+(diagram|figure|illustration|image|graph)\b", re.IGNORECASE)
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z*`$(])")
_TAIL = re.compile(r",?\s+(?:used to|accompanied by|for (?:a|the) (?:geometry |math |physics )?(?:problem|question|task)|"
                   r"to (?:determine|find|solve|calculate)|illustrating (?:a|the) (?:problem|question)).*$", re.IGNORECASE)


def visible_caption(caption: str) -> str:
    """Descrizione STEM senza la riga del tipo di immagine, senza titoli, senza le sezioni non visive (proprietà
    dedotte, ambiguità, contesto della domanda) e senza le frasi che citano domanda, problema o deduzioni."""
    out, keep = [], True
    for line in caption.splitlines():
        if _IMAGE_TITLE.match(line):
            keep = True
            continue
        m = _ANY_SECTION.match(line)
        if m and line.strip().startswith("**") and m.group(1).strip().lower() in KEEP_SECTIONS | {
                "implicit and inferred properties", "identified ambiguities", "inferred properties", "question context",
                "problem context", "answer inference", "correct inference", "answer choices"}:
            keep = m.group(1).strip().lower() in KEEP_SECTIONS
            line = line[m.end():]
            if not line.strip():
                continue
        if not keep:
            continue
        sentences = []
        line = _PROBLEM_FIGURE.sub(r"\1", line)  # "a geometry problem diagram" descrive comunque la figura
        for s in _SENT.split(line.rstrip()):
            s = _TAIL.sub(".", s) if _TAIL.search(s) else s
            if not NON_VISUAL.search(s):
                sentences.append(s)
        text = " ".join(sentences).rstrip()
        if text.strip() in ("*", "-", "* .", "."):
            continue
        if text or not line.strip():
            out.append(text)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


# ---------------------------------------------------------------- formule su più righe

_ARRAY = re.compile(r"^\s*\\begin\{array\}\{[^{}]*\}(.*)\\end\{array\}\s*$", re.DOTALL)


def array_rows(label: str) -> list[str] | None:
    """Righe (senza &) di una formula che è un solo ambiente array con almeno 2 righe visibili, altrimenti None."""
    m = _ARRAY.match(label)
    if not m:
        return None
    body, rows, cur, depth, i = m.group(1), [], "", 0, 0
    while i < len(body):
        if body.startswith("\\\\", i) and depth == 0:
            rows.append(cur)
            cur, i = "", i + 2
            continue
        if body[i] == "\\" and i + 1 < len(body):
            cur += body[i:i + 2]
            i += 2
            continue
        depth += {"{": 1, "}": -1}.get(body[i], 0)
        cur += body[i]
        i += 1
    rows.append(cur)
    rows = [r.replace("&", "").strip() for r in rows]
    rows = [r for r in rows if visible_tokens(r)]
    return rows if len(rows) >= 2 else None


def split_lines(ink_rows: list[bool], n: int, ratio: float = 1.5) -> list[list[int]] | None:
    """Fasce [y0, y1) di n righe di testo da un profilo di righe di pixel con inchiostro: si taglia nei n-1 spazi
    bianchi più alti, solo se il più basso dei tagli è alto almeno `ratio` volte il più alto degli altri spazi
    (quelli fra numeratore e linea di frazione, fra apici e base) e nessuna riga è più bassa del 30% della più alta.
    Altrimenti None: il numero di righe del LaTeX dà il numero di tagli, l'immagine deve confermarlo."""
    ys = [i for i, v in enumerate(ink_rows) if v]
    if not ys or n < 1:
        return None
    top, bottom = ys[0], ys[-1] + 1
    gaps, y = [], top
    while y < bottom:
        if ink_rows[y]:
            y += 1
            continue
        s0 = y
        while y < bottom and not ink_rows[y]:
            y += 1
        gaps.append((y - s0, s0, y))
    if len(gaps) < n - 1:
        return None
    gaps.sort(reverse=True)
    chosen, rest = gaps[: n - 1], gaps[n - 1:]
    if chosen and rest and chosen[-1][0] < ratio * rest[0][0]:
        return None
    bands, start = [], top
    for _, s0, e0 in sorted(chosen, key=lambda g: g[1]):
        bands.append([start, s0])
        start = e0
    bands.append([start, bottom])
    heights = [b - a for a, b in bands]
    return bands if min(heights) >= 0.3 * max(heights) else None
