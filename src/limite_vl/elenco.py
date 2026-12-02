"""Domanda dell'elenco delle etichette per il confronto F1 da zero (docs/SCHEDA_PILOTA_1.md §14; decisione di Davide del
2026-12-02): «List the labels of the points from left to right.» sulle scene coord già esistenti, con risposta la
sequenza delle lettere dei punti ordinate per ascissa crescente, separate da virgola e spazio («B, A, D»).

**Idoneità** (`idonea`): almeno due punti e tutte le ascisse distanti almeno MIN_SCARTO_X unità, cioè per ogni coppia
di punti |x_i - x_j| >= 2. Così l'ordine orizzontale non dipende da un pixel. Le scene coord del generatore v4 hanno da
2 a 5 punti con coordinate intere.

**Gold** (`gold`): dalle sole coordinate e lettere della specifica. **Verifica sul disegno** (`da_pixel`), che non
legge le coordinate dei marcatori: ordine dei centri in pixel dei marcatori, distanza minima fra ascisse consecutive in
unità del disegno (|Δx_px| / |ux|), legame di ogni lettera col proprio marcatore (il centro del testo è più vicino al
proprio marcatore che a ogni altro) e ordine orizzontale dei testi uguale a quello dei marcatori.

**Correttore** (`valuta`, usato da f1_correttore per il compito `coord/elenco`): la risposta finale come in
pilota1_correttore.finale, poi le lettere maiuscole isolate nell'ordine in cui compaiono (separatori qualsiasi: virgole,
spazi, trattini, «and»); una risposta di sole maiuscole attaccate («BAD») vale come sequenza di lettere. Esito
corretto solo per la sequenza esatta. In più, per misurare le lettere riconosciute indipendentemente dall'ordine:
lettere attese trovate, lettere in più, ripetizioni, insieme esatto (stesse lettere, nessuna ripetuta).

Solo libreria standard.
"""
from __future__ import annotations

import re

from . import pilota1_correttore as pc

COMPITO = "coord/elenco"
DOMANDA = "List the labels of the points from left to right."
MIN_SCARTO_X = 2
TOLLERANZA_PIXEL = 0.25  # in unità: le ascisse intere disegnate distano 2 unità a meno dell'arrotondamento dei bbox
SEPARATORE = ", "
_LETTERA = re.compile(r"(?<![A-Za-z0-9])[A-Z](?![A-Za-z0-9])")
_ATTACCATE = re.compile(r"[A-Z]{2,}")


def idonea(spec: dict) -> bool:
    if spec.get("family") != "coord":
        return False
    xs = sorted(p["x"] for p in spec["points"])
    return len(xs) >= 2 and all(b - a >= MIN_SCARTO_X for a, b in zip(xs, xs[1:]))


def sequenza(spec: dict) -> list[str]:
    """Lettere dei punti per ascissa crescente; errore se la scena non è idonea."""
    if not idonea(spec):
        raise ValueError("scena non idonea all'elenco")
    return [p["label"] for p in sorted(spec["points"], key=lambda p: p["x"])]


def gold(spec: dict) -> str:
    return SEPARATORE.join(sequenza(spec))


def _centro(bbox) -> tuple[float, float]:
    return (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2


def da_pixel(layout: dict) -> dict:
    """Sequenza dai centri in pixel dei marcatori, distanza minima in unità fra ascisse consecutive, legame
    lettera-marcatore e ordine dei testi; `ok` se il legame regge, i testi hanno l'ordine dei marcatori e la distanza
    minima è almeno MIN_SCARTO_X - TOLLERANZA_PIXEL."""
    marks = {it["gid"].split(":", 1)[1]: it for it in layout["items"] if it["kind"] == "marker" and it["gid"].startswith("point:")}
    texts = {it["gid"].split(":", 1)[1]: it for it in layout["items"] if it["kind"] == "text" and it["gid"].startswith("label:")}
    ux = abs(layout["transform"]["ux"])
    centers = {n: _centro(m["bbox"]) for n, m in marks.items()}
    order = sorted(centers, key=lambda n: centers[n][0])
    gaps = [(centers[b][0] - centers[a][0]) / ux for a, b in zip(order, order[1:])]
    legami = {}
    for name, it in texts.items():
        cx, cy = _centro(it["bbox"])
        dist = {m: (cx - c[0]) ** 2 + (cy - c[1]) ** 2 for m, c in centers.items()}
        legami[name] = min(dist, key=dist.get) if dist else None
    legame_ok = bool(texts) and set(texts) == set(marks) and all(legami[n] == n for n in texts)
    text_order = sorted(texts, key=lambda n: _centro(texts[n]["bbox"])[0])
    min_gap = min(gaps) if gaps else 0.0
    ok = legame_ok and text_order == order and len(order) >= 2 and min_gap >= MIN_SCARTO_X - TOLLERANZA_PIXEL
    return {"sequenza": order, "scarto_min_unita": round(float(min_gap), 3), "ok_legame": bool(legame_ok),
            "ordine_testi_uguale": text_order == order, "ok": bool(ok)}


def leggi(answer: str) -> list[str]:
    """Lettere maiuscole isolate nell'ordine; se non ce ne sono e la risposta è una sola parola di maiuscole, le sue
    lettere."""
    found = _LETTERA.findall(answer)
    if found:
        return found
    words = answer.split()
    if len(words) == 1 and _ATTACCATE.fullmatch(words[0]):
        return list(words[0])
    return []


def atteso(gold_text: str) -> tuple[str, ...]:
    letters = leggi(gold_text)
    if not letters or gold_text != SEPARATORE.join(letters):
        raise ValueError(f"gold dell'elenco {gold_text!r} non nel formato «A, B, C»")
    return tuple(letters)


def misure_lettere(pred: list[str], expected: tuple[str, ...]) -> dict:
    s_pred, s_exp = set(pred), set(expected)
    return {"lettere_attese": len(s_exp), "lettere_trovate": len(s_pred & s_exp), "lettere_in_piu": len(s_pred - s_exp),
            "lettere_date": len(s_pred), "ripetizioni": len(pred) - len(s_pred),
            "insieme_esatto": s_pred == s_exp and len(pred) == len(s_pred)}


def valuta(generated: str | None, gold_text: str) -> dict:
    """Esito sulla sequenza esatta, con le misure delle lettere riconosciute."""
    expected = atteso(gold_text)
    base = {"atteso": expected, "giudizio": "elenco"}
    if generated is None:
        return {**base, "esito": "mancante", "valore": None, "motivo": "nessuna predizione", "estratta": None,
                **misure_lettere([], expected)}
    answer, why = pc.finale(generated)
    if answer is None:
        return {**base, "esito": "non interpretabile", "valore": None, "motivo": why, "estratta": None,
                **misure_lettere([], expected)}
    pred = leggi(answer)
    if not pred:
        return {**base, "esito": "non interpretabile", "valore": None, "motivo": "nessuna lettera", "estratta": answer,
                **misure_lettere([], expected)}
    ok = tuple(pred) == expected
    return {**base, "esito": "corretto" if ok else "errato", "valore": tuple(pred), "motivo": "" if ok else "diversa",
            "estratta": answer, **misure_lettere(pred, expected)}
