#!/usr/bin/env python3
"""Test dei confronti appaiati del pilota 1 (limite_vl.pilota1_confronto): intervallo di Wilson e McNemar esatto su
valori noti, intervallo di Newcombe per dati appaiati (proprietà, simmetria, accordo con Wald per n grande), media con
MOVER e decisione col margine. Solo libreria standard."""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from limite_vl import pilota1_confronto as cf  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


def pairs(a: int, b: int, c: int, d: int, seed: int = 0) -> tuple[list[int], list[int]]:
    rows = [(1, 1)] * a + [(1, 0)] * b + [(0, 1)] * c + [(0, 0)] * d
    random.Random(seed).shuffle(rows)
    return [x for x, _ in rows], [y for _, y in rows]


def test_wilson_mcnemar():
    lo, hi = cf.wilson(0, 10)
    check("Wilson 0/10: (0; 0,2775)", lo == 0.0 and abs(hi - 0.27753) < 1e-4, (lo, hi))
    lo, hi = cf.wilson(5, 10)
    check("Wilson 5/10: (0,2366; 0,7634)", abs(lo - 0.23659) < 1e-4 and abs(hi - 0.76341) < 1e-4, (lo, hi))
    check("McNemar esatto: 5 contro 0 → 0,0625; pari → 1; nessuna discordante → 1",
          abs(cf.mcnemar_esatto(5, 0) - 0.0625) < 1e-12 and cf.mcnemar_esatto(4, 4) == 1.0 and cf.mcnemar_esatto(0, 0) == 1.0)
    check("McNemar esatto: 10 contro 2 → 0,0386", abs(cf.mcnemar_esatto(10, 2) - 0.03857) < 1e-4, cf.mcnemar_esatto(10, 2))


def test_newcombe():
    xa, xb = pairs(60, 20, 10, 60)
    r = cf.differenza_appaiata(xa, xb)
    lo, hi = r["ic95"]
    check("Newcombe: tabella 2x2, differenza e intervallo che la contiene",
          (r["entrambe"], r["solo_a"], r["solo_b"], r["nessuna"]) == (60, 20, 10, 60)
          and abs(r["differenza"] - 10 / 150) < 1e-12 and lo < r["differenza"] < hi, r["ic95"])
    s = cf.differenza_appaiata(xb, xa)
    check("Newcombe: scambiando A e B l'intervallo si ribalta",
          abs(s["ic95"][0] + hi) < 1e-12 and abs(s["ic95"][1] + lo) < 1e-12)
    same = cf.differenza_appaiata(xa, xa)
    check("Newcombe: esecuzioni identiche → differenza 0, intervallo che contiene 0",
          same["differenza"] == 0 and same["ic95"][0] <= 0 <= same["ic95"][1] and same["mcnemar_p"] == 1.0, same["ic95"])
    ext = cf.differenza_appaiata(*pairs(0, 150, 0, 0))
    check("Newcombe: A sempre giusta, B sempre sbagliata → differenza 1, limiti in [-1, 1]",
          ext["differenza"] == 1 and ext["ic95"][1] <= 1 and 0 < ext["ic95"][0] < 1, ext["ic95"])
    big = cf.differenza_appaiata(*pairs(6000, 2000, 1000, 6000))
    n, b, c = 15000, 2000, 1000
    se = math.sqrt(((b + c) / n - ((b - c) / n) ** 2) / n)
    wald = (1000 / n - cf.Z95 * se, 1000 / n + cf.Z95 * se)
    check("Newcombe: con n grande coincide con Wald entro 0,002",
          abs(big["ic95"][0] - wald[0]) < 0.002 and abs(big["ic95"][1] - wald[1]) < 0.002, (big["ic95"], wald))
    try:
        cf.differenza_appaiata([1, 0], [1])
        check("Newcombe: lunghezze diverse rifiutate", False)
    except ValueError:
        check("Newcombe: lunghezze diverse rifiutate", True)


def test_mover_decision():
    r = {"differenza": 0.1, "ic95": [0.02, 0.2]}
    m = cf.differenza_media([r, r, r])
    check("MOVER: tre compiti uguali → stessa differenza, semiampiezze divise per √3",
          abs(m["differenza"] - 0.1) < 1e-12 and abs((0.1 - m["ic95"][0]) - 0.08 / math.sqrt(3)) < 1e-12
          and abs((m["ic95"][1] - 0.1) - 0.1 / math.sqrt(3)) < 1e-12, m["ic95"])
    m2 = cf.differenza_media([{"differenza": 0.3, "ic95": [0.2, 0.4]}, {"differenza": -0.1, "ic95": [-0.2, 0.0]},
                              {"differenza": 0.1, "ic95": [0.0, 0.2]}])
    check("MOVER: media semplice dei tre compiti", abs(m2["differenza"] - 0.1) < 1e-12 and m2["ic95"][0] < 0.1 < m2["ic95"][1])
    check("decisione col margine di 5 punti: sopra, sotto, attraverso",
          cf.decisione({"ic95": [0.06, 0.2]}) == "giustificato" and cf.decisione({"ic95": [-0.1, 0.04]}) == "non giustificato"
          and cf.decisione({"ic95": [0.01, 0.09]}) == "aperta" and cf.decisione({"ic95": [0.05, 0.09]}) == "aperta")


if __name__ == "__main__":
    test_wilson_mcnemar()
    test_newcombe()
    test_mover_decision()
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
