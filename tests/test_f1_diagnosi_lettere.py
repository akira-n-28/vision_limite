#!/usr/bin/env python3
"""Test CPU della diagnosi delle lettere (scripts/f1_diagnosi_lettere.py) su coppie e predizioni finte:
- selezione: coppie intere, celle uguali all'obiettivo dello sviluppo, deterministica, errore se una cella non basta;
- uso nel run: una scena mai consumata o consumata due volte è segnalata;
- analisi: un modello che dice sempre `right` ha 0 coppie pair_lr, 0 risposte che cambiano e `right` su tutti i gold
  `left`; un modello perfetto risolve tutto; le risposte non interpretabili si contano a parte;
- completezza degli ID delle predizioni.
Solo libreria standard e il codice del progetto."""
from __future__ import annotations

import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import f1_diagnosi_lettere as D  # noqa: E402
from limite_vl import lettere  # noqa: E402

FAILS: list[str] = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


def raises(fn) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


def coppie_finte(per_cella: int = 4) -> list[dict]:
    out = []
    for t in D.COMPITI:
        for cella in lettere.CELLS[t]:
            for j in range(per_cella):
                cp = f"l-{t}-{'/'.join(cella)}-{j}"
                a = cella[0]
                b = cella[1] if t == "quadrant" else lettere.OPZIONI[t][1 - lettere.OPZIONI[t].index(a)]
                out.append({"coppia": cp, "compito": t, "compito_f1": f"coord/{t}", "cella": list(cella),
                            "opzioni": lettere.OPZIONI[t], "varianti": [{"variante": "a", "scena": f"{cp}-a", "risposta": a},
                                                                        {"variante": "b", "scena": f"{cp}-b", "risposta": b}]})
    return out


def obiettivo() -> dict:
    q = Counter({"/".join(c): (3 if i < 6 else 2) for i, c in enumerate(lettere.CELLS["quadrant"])})
    return {"pair_lr": Counter({"left": 15, "right": 15}), "pair_ud": Counter({"above": 15, "below": 15}), "quadrant": q}


def test_selezione():
    coppie = coppie_finte(per_cella=20)
    s1, s2 = D.seleziona(coppie, obiettivo()), D.seleziona(coppie, obiettivo())
    per = {t: Counter("/".join(p["cella"]) for p in s1 if p["compito"] == t) for t in D.COMPITI}
    check("selezione: 30 coppie per compito con le celle dell'obiettivo, deterministica",
          [p["coppia"] for p in s1] == [p["coppia"] for p in s2] and all(per[t] == obiettivo()[t] for t in D.COMPITI)
          and len(s1) == 90, {t: dict(v) for t, v in per.items()})
    check("selezione: coppie intere (due varianti)", all(len(p["varianti"]) == 2 for p in s1))
    check("selezione: cella con meno coppie dell'obiettivo rifiutata", raises(lambda: D.seleziona(coppie_finte(per_cella=2), obiettivo())))
    return s1


def test_uso(scelte, tmp: Path):
    righe = ["passo\tscena"] + [f"{i}\t{v['scena']}" for i, p in enumerate(scelte) for v in p["varianti"]]
    f = tmp / "consumati.tsv"
    f.write_text("\n".join(righe) + "\n")
    u = D.uso_nel_run(scelte, f)
    check("uso: tutte le 180 scene consumate una volta", u["consumate_una_volta"] == 180 and not u["problemi"])
    f.write_text("\n".join(righe[:-1] + [righe[1]]) + "\n")
    u = D.uso_nel_run(scelte, f)
    check("uso: una scena mancante e una doppia segnalate", len(u["problemi"]) == 2, u["problemi"])


def chiave_da(scelte) -> list[dict]:
    return [{"id": v["scena"], "coppia": p["coppia"], "compito": p["compito_f1"], "variante": v["variante"],
             "risposta": v["risposta"], "opzioni": p["opzioni"]} for p in scelte for v in p["varianti"]]


def test_analisi(scelte):
    key = chiave_da(scelte)
    sempre_right = [{"id": k["id"], "testo": "right" if k["compito"] == "coord/pair_lr" else k["risposta"]} for k in key]
    a = D.analizza(key, sempre_right)["pair_lr"]
    check("analisi: sempre `right` → 30/60 immagini, 0/30 coppie, nessuna risposta che cambia, right su tutti i left",
          a["immagini"]["corrette"] == 30 and a["coppie"]["corrette"] == 0 and a["coppie_con_risposta_che_cambia"]["n"] == 0
          and a["right_con_gold_left"] == 30 and a["gold_left"] == 30 and a["left_con_gold_right"] == 0, a)
    perfetto = D.analizza(key, [{"id": k["id"], "testo": k["risposta"]} for k in key])
    check("analisi: modello perfetto → tutte le coppie e le risposte che cambiano",
          all(perfetto[t]["coppie"]["corrette"] == 30 and perfetto[t]["coppie_con_risposta_che_cambia"]["n"] == 30 for t in D.COMPITI))
    rotto = D.analizza(key, [{"id": k["id"], "testo": "non lo so" if k["compito"] == "coord/pair_ud" else k["risposta"]} for k in key])
    check("analisi: risposte non interpretabili contate a parte", rotto["pair_ud"]["esiti"].get("non interpretabile") == 60
          and rotto["pair_ud"]["risposte"] == {"non interpretabile": 60})
    c = D.completezza(sempre_right[:-1], {k["id"] for k in key})
    check("completezza: un ID mancante → incompleta", not c["completa"] and c["mancanti"] == 1)


if __name__ == "__main__":
    scelte = test_selezione()
    with tempfile.TemporaryDirectory() as d:
        test_uso(scelte, Path(d))
    test_analisi(scelte)
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
