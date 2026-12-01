"""Confronti appaiati del pilota 1 sulle stesse coppie (docs/SCHEDA_PILOTA_1.md §8, protocollo registrato il 2026-12-01).

Ogni esecuzione dà, per compito, un vettore di esiti per coppia: 1 se entrambe le varianti sono corrette, 0 altrimenti,
sulle stesse coppie attese (150 per compito sullo sviluppo). Due esecuzioni A e B si confrontano coppia per coppia:
- **per compito** (`differenza_appaiata`): differenza delle quote di coppie corrette A − B con intervallo al 95% score
  di Newcombe per dati appaiati (Newcombe 1998, metodo 10: intervalli di Wilson delle due quote combinati con la
  correlazione phi della tabella 2x2), più il test esatto di McNemar bilaterale sulle coppie discordanti;
- **media dei tre compiti** (`differenza_media`): media semplice delle tre differenze, con intervallo MOVER (Zou e
  Donner 2008) costruito dagli intervalli di Newcombe dei compiti, che sono campioni indipendenti;
- **decisione col margine** (`decisione`): sulla media, con un margine pratico (5 punti): se l'intervallo sta tutto
  sopra il margine il vantaggio giustifica l'encoder più costoso; se sta tutto sotto, no; se lo attraversa la scelta
  resta aperta.

Solo libreria standard. Le quote sono frazioni in [0, 1]; i punti percentuali si ottengono moltiplicando per 100.
"""
from __future__ import annotations

import math
from fractions import Fraction

Z95 = 1.959963984540054  # quantile 0,975 della normale standard


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Intervallo di Wilson per k successi su n."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"wilson: k={k}, n={n}")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_esatto(b: int, c: int) -> float:
    """p bilaterale esatto di McNemar sulle coppie discordanti (b: solo A corretta, c: solo B corretta)."""
    m = b + c
    if m == 0:
        return 1.0
    k = min(b, c)
    tail = sum(Fraction(math.comb(m, i), 2 ** m) for i in range(k + 1))
    return float(min(Fraction(1), 2 * tail))


def differenza_appaiata(xa: list[int], xb: list[int], z: float = Z95) -> dict:
    """Differenza A − B delle quote di successi su unità appaiate (liste di 0/1 della stessa lunghezza), con
    l'intervallo di Newcombe (metodo 10) e McNemar."""
    if len(xa) != len(xb) or not xa or any(x not in (0, 1) for x in list(xa) + list(xb)):
        raise ValueError("servono due liste di 0/1 della stessa lunghezza, non vuote")
    n = len(xa)
    a = sum(1 for x, y in zip(xa, xb) if x and y)
    b = sum(1 for x, y in zip(xa, xb) if x and not y)
    c = sum(1 for x, y in zip(xa, xb) if not x and y)
    d = n - a - b - c
    pa, pb = (a + b) / n, (a + c) / n
    la, ua = wilson(a + b, n, z)
    lb, ub = wilson(a + c, n, z)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    phi = (a * d - b * c) / math.sqrt(den) if den else 0.0
    delta = pa - pb
    low = delta - math.sqrt(max(0.0, (pa - la) ** 2 - 2 * phi * (pa - la) * (ub - pb) + (ub - pb) ** 2))
    high = delta + math.sqrt(max(0.0, (ua - pa) ** 2 - 2 * phi * (ua - pa) * (pb - lb) + (pb - lb) ** 2))
    return {"n": n, "entrambe": a, "solo_a": b, "solo_b": c, "nessuna": d, "quota_a": pa, "quota_b": pb,
            "differenza": delta, "ic95": [max(-1.0, low), min(1.0, high)], "phi": phi,
            "mcnemar_p": mcnemar_esatto(b, c), "metodo": "Newcombe 1998, metodo 10 (score, dati appaiati)"}


def differenza_media(per_compito: list[dict]) -> dict:
    """Media semplice delle differenze dei compiti, con intervallo MOVER dagli intervalli dei compiti."""
    if not per_compito:
        raise ValueError("nessun compito")
    w = 1 / len(per_compito)
    est = sum(w * r["differenza"] for r in per_compito)
    low = est - math.sqrt(sum((w * (r["differenza"] - r["ic95"][0])) ** 2 for r in per_compito))
    high = est + math.sqrt(sum((w * (r["ic95"][1] - r["differenza"])) ** 2 for r in per_compito))
    return {"differenza": est, "ic95": [low, high], "compiti": len(per_compito),
            "metodo": "media semplice; intervallo MOVER (Zou e Donner 2008) dagli intervalli di Newcombe"}


def media_quote(conteggi: list[tuple[int, int]]) -> dict:
    """Media semplice di quote indipendenti (k su n per compito), con intervallo MOVER dagli intervalli di Wilson."""
    rows = [{"differenza": k / n, "ic95": list(wilson(k, n))} for k, n in conteggi]
    m = differenza_media(rows)
    return {"quota": m["differenza"], "ic95": [max(0.0, m["ic95"][0]), min(1.0, m["ic95"][1])],
            "metodo": "media semplice; intervallo MOVER dagli intervalli di Wilson dei compiti"}


def decisione(media: dict, margine: float = 0.05) -> str:
    """Esito sulla media A − B, con A l'encoder più costoso: «giustificato», «non giustificato» o «aperta»."""
    low, high = media["ic95"]
    if low > margine:
        return "giustificato"
    if high < margine:
        return "non giustificato"
    return "aperta"
