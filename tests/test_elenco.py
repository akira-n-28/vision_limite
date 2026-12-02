#!/usr/bin/env python3
"""Test CPU della domanda dell'elenco delle etichette (src/limite_vl/elenco.py) e del suo correttore in f1_correttore:
- idoneità sulle ascisse (distanza 2 ammessa, 1 no; un solo punto no; famiglia diversa no);
- gold dalle coordinate, indipendente dall'ordine dei punti nella specifica;
- da_pixel su scene disegnate dal generatore v4: sequenza uguale al gold, legame e ordine dei testi; su un layout
  costruito a mano: testi scambiati e marcatori troppo vicini rifiutati;
- correttore: sequenza esatta con separatori diversi, maiuscole attaccate, \\boxed, ordine sbagliato (insieme esatto ma
  sequenza errata), lettera mancante o in più, ripetizioni, nessuna lettera, predizione mancante; gold mal formato
  rifiutato; f1_correttore.valuta e atteso per coord/elenco; il compito è nelle tabelle di f1_mix senza cambiare le
  quote della selezione.
Solo libreria standard e il codice del progetto (il disegno usa synth.render)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from limite_vl import elenco, f1_correttore, f1_mix, synth  # noqa: E402

FAILS: list[str] = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


def raises(fn, exc=ValueError) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def spec(points):
    return {"family": "coord", "points": [{"label": l, "x": x, "y": y} for l, x, y in points]}


def test_idoneita_e_gold():
    check("idonea: ascisse a distanza 2 e 3", elenco.idonea(spec([("A", -3, 2), ("B", -1, 4), ("C", 2, -3)])))
    check("non idonea: due ascisse a distanza 1", not elenco.idonea(spec([("A", -3, 2), ("B", -2, 4)])))
    check("non idonea: ascisse uguali", not elenco.idonea(spec([("A", 3, 2), ("B", 3, -4)])))
    check("non idonea: un solo punto", not elenco.idonea(spec([("A", 3, 2)])))
    check("non idonea: famiglia diversa", not elenco.idonea({**spec([("A", -3, 2), ("B", 3, 4)]), "family": "polygon"}))
    s = spec([("K", 4, 2), ("B", -5, 3), ("D", 0, -4)])
    check("gold per ascissa crescente", elenco.gold(s) == "B, D, K", elenco.gold(s))
    check("gold di una scena non idonea rifiutato", raises(lambda: elenco.gold(spec([("A", 1, 2), ("B", 2, 3)]))))


def test_da_pixel():
    import pilota1_sviluppo as base

    n, ok = 0, 0
    for i in range(0, 600, 4):
        s = synth.make_spec(f"synth-{i:07d}", "coord", 4)
        if not elenco.idonea(s):
            continue
        _, layout, _, _ = base.draw(s)
        pix = elenco.da_pixel(layout)
        n += 1
        ok += pix["ok"] and pix["sequenza"] == elenco.sequenza(s)
    check("da_pixel: sequenza uguale al gold sulle scene disegnate idonee", n > 30 and ok == n, f"{ok}/{n}")
    layout = {"transform": {"ux": 20.0, "uy": -20.0}, "items": [
        {"kind": "marker", "gid": "point:A", "bbox": [95, 95, 105, 105]},
        {"kind": "marker", "gid": "point:B", "bbox": [135, 95, 145, 105]},
        {"kind": "text", "gid": "label:A", "bbox": [104, 80, 112, 90]},
        {"kind": "text", "gid": "label:B", "bbox": [144, 80, 152, 90]}]}
    pix = elenco.da_pixel(layout)
    check("da_pixel: layout a mano, A a sinistra di B a 2 unità", pix["ok"] and pix["sequenza"] == ["A", "B"]
          and pix["scarto_min_unita"] == 2.0, pix)
    close = {**layout, "items": [dict(it, bbox=[it["bbox"][0] - 20, it["bbox"][1], it["bbox"][2] - 20, it["bbox"][3]])
                                 if it["gid"].endswith(":B") else it for it in layout["items"]]}
    check("da_pixel: marcatori a 1 unità rifiutati", not elenco.da_pixel(close)["ok"])
    swapped = {**layout, "items": layout["items"][:2] + [dict(layout["items"][2], gid="label:B"), dict(layout["items"][3], gid="label:A")]}
    check("da_pixel: testi scambiati rifiutati (legame)", not elenco.da_pixel(swapped)["ok_legame"])


def test_correttore():
    g = "B, D, K"
    cases = {"B, D, K": "corretto", "B D K": "corretto", "B-D-K": "corretto", "BDK": "corretto", "B, D, and K": "corretto",
             "\\boxed{B, D, K}": "corretto", "B, D, K.": "corretto", "D, B, K": "errato", "B, D": "errato",
             "B, D, K, M": "errato", "B, B, D, K": "errato", "nessuna": "non interpretabile", "": "non interpretabile"}
    bad = {t: (elenco.valuta(t, g)["esito"], e) for t, e in cases.items() if elenco.valuta(t, g)["esito"] != e}
    check("correttore: esiti attesi", not bad, bad)
    r = elenco.valuta("D, B, K", g)
    check("ordine sbagliato: insieme esatto, 3 lettere trovate", r["insieme_esatto"] and r["lettere_trovate"] == 3
          and r["esito"] == "errato", r)
    r = elenco.valuta("B, D", g)
    check("lettera mancante: 2 trovate su 3, insieme non esatto", r["lettere_trovate"] == 2 and r["lettere_attese"] == 3
          and not r["insieme_esatto"], r)
    r = elenco.valuta("B, D, K, M", g)
    check("lettera in più: 1 in più, insieme non esatto", r["lettere_in_piu"] == 1 and not r["insieme_esatto"], r)
    r = elenco.valuta("B, B, D, K", g)
    check("ripetizione: insieme non esatto", r["ripetizioni"] == 1 and not r["insieme_esatto"], r)
    check("predizione mancante", elenco.valuta(None, g)["esito"] == "mancante")
    check("gold mal formato rifiutato", raises(lambda: elenco.valuta("B", "B,D")) and raises(lambda: elenco.atteso("")))
    check("f1_correttore.valuta per coord/elenco", f1_correttore.valuta("coord/elenco", "B, D, K", g, [])["esito"] == "corretto"
          and f1_correttore.valuta("coord/elenco", "K, D, B", g, None)["esito"] == "errato")
    check("f1_correttore.atteso per coord/elenco", f1_correttore.atteso("coord/elenco", g) == ("B", "D", "K"))
    check("f1_mix: compito con capacità e giudizio, fuori dalle quote della selezione",
          f1_mix.CAPACITA_DI["coord/elenco"] == "etichette e ordine" and f1_mix.GIUDIZIO["coord/elenco"] == "elenco"
          and "coord/elenco" not in f1_mix.obiettivi() and len(f1_mix.obiettivi()) == 31)


if __name__ == "__main__":
    test_idoneita_e_gold()
    test_da_pixel()
    test_correttore()
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
