"""Formato delle domande archiviate e parser sintattici. Non stabiliscono l'ammissione."""
from __future__ import annotations

import re

INSTRUCTION = "\nPlease reason step by step, and put your final answer within \\boxed{}."
_IMAGE_TITLE = re.compile(r"^\s*\**\s*#{1,6}\s*Image\s*[\[(]?[\d\s,-]*[\])]?\s*:.*$", re.IGNORECASE)


def training_question(question: str) -> str:
    """Testo della domanda negli esempi di F2 (con l'immagine al posto della descrizione)."""
    return question.strip() + INSTRUCTION


def last_boxed(text: str) -> str | None:
    """Contenuto dell'ultimo \\boxed{...}, con le graffe annidate."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i = start + len("\\boxed{")
    depth = 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j].strip()
    return None


def split_completion(text: str) -> tuple[str | None, str]:
    """(ragionamento, risposta finale) di una generazione di Violetto; ragionamento None se manca </think>."""
    if "</think>" not in text:
        return None, text
    head, _, tail = text.rpartition("</think>")
    return head.removeprefix("<think>"), tail
