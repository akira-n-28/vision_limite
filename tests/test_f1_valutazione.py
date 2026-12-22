#!/usr/bin/env python3
"""Test CPU della valutazione F1 su chiavi, predizioni e registri sintetici.

Controlla immagini scambiate, coppie di lettere a domanda identica, completezza degli ID,
scelta del tentativo completato e costo della ripresa. Solo libreria standard e codice del progetto.
"""
from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
import test_pilota1_correttore as tcorr  # noqa: E402
from limite_vl import f1_valutazione as V  # noqa: E402
from limite_vl import valutazione_run as R  # noqa: E402

FAILS: list[str] = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


def raises(fn, exc=Exception) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def test_scambiate():
    key = [{**k, "domanda": f"domanda della coppia {k['coppia']}"} for k in tcorr.fake_key("sviluppo", seed=3)]
    rng = random.Random(0)
    preds = [{"id": k["id"], "testo": k["risposta"] if rng.random() < 0.6 else "boh", "eos": True, "token_generati": 3}
             for k in key]
    derived, info = V.scambiate_da_coppie(key, preds)
    by = {(k["coppia"], k["variante"]): k for k in key}
    texts = {p["id"]: p["testo"] for p in preds}
    altra = {k["id"]: by[(k["coppia"], "b" if k["variante"] == "a" else "a")] for k in key}
    attesi = {i: texts[k["id"]] for i, k in altra.items()}
    check("scambiate: per ogni ID il testo dell'altra variante della coppia",
          [(p["id"], p["testo"]) for p in derived] == list(attesi.items()) and info["ricavate"] == len(key))
    sw_key = [{**k, "risposta_immagine_mostrata": altra[k["id"]]["risposta"]} for k in key]
    reale = V.punteggio_pilota(key, preds)
    scambiate = V.punteggio_scambiate(sw_key, derived, reale)
    check("scambiate: risposte leggibili corrette solo per l'immagine mostrata, illeggibili sempre errate",
          scambiate["_per_id"] == {i: (0, int(t != "boh")) for i, t in attesi.items()})
    bad = [dict(k) for k in key]
    bad[0]["domanda"] = bad[0]["domanda"] + " altra"
    check("scambiate: coppia con domande diverse rifiutata",
          raises(lambda: V.scambiate_da_coppie(bad, preds), ValueError))


def test_lettere():
    chiave, preds = [], []
    for t, opts in (("coord/pair_lr", ["left", "right"]), ("coord/quadrant", ["first", "second", "third", "fourth"])):
        for c in range(2):
            for v, ans in (("a", opts[0]), ("b", opts[1])):
                i = f"{t[-2:]}{c}{v}"
                chiave.append({"id": i, "coppia": f"{t}-{c}", "compito": t, "variante": v, "risposta": ans,
                               "domanda": f"domanda {t}-{c}", "opzioni": opts})
                ok = not (c == 1 and v == "b")  # la seconda coppia di ogni compito ha una variante sbagliata
                preds.append({"id": i, "testo": ans if ok else opts[0]})
    r = V.punteggio_lettere(chiave, preds)
    check("lettere: coppia corretta solo con entrambe le varianti, per compito e in totale",
          all(v["coppie_corrette"] == 1 and v["coppie"] == 2 for v in r["per_compito"].values())
          and r["totale"]["coppie_corrette"] == 2 and r["completa"], r["per_compito"])

    coppia = chiave[:2]  # stessa domanda, gold left e right
    pacchetto = "lettere-sviluppo"
    for testi, attesi in [
        (("right", "right"), (0.5, 0, 1, 0, 0.0)),
        (("left", "right"), (1.0, 1, 1, 1, 1.0)),
        (("right", "left"), (0.0, 0, 1, 1, 1.0)),
        (("left", "boh"), (0.5, 0, 0, 0, 0.0)),
    ]:
        pred = [{"id": k["id"], "testo": t} for k, t in zip(coppia, testi)]
        p = V.punteggio_lettere(coppia, pred)["per_compito"]["coord/pair_lr"]
        vis = V.coppie_domanda_identica({"_preds": {pacchetto: pred}}, {pacchetto: coppia})[pacchetto]["coord/pair_lr"]
        esiti = (p["accuratezza_immagini"], p["coppie_corrette"], vis["leggibili"], vis["cambi"], vis["quota_cambi"])
        check(f"lettere {testi}: accuratezza, coppie corrette, coppie leggibili, cambi, quota cambi",
              esiti == attesi and vis["coppie_corrette"] == p["coppie_corrette"], esiti)


    diversa = [coppia[0], {**coppia[1], "domanda": "altra"}]
    vis = V.coppie_domanda_identica({"_preds": {pacchetto: pred}}, {pacchetto: diversa}, {pacchetto: True})
    g = vis[pacchetto]["coord/pair_lr"]
    check("domanda diversa esclusa", g["domanda_diversa"] == 1 and g["corretta_meno_scambiata"] is None)


def test_completezza_e_scambiate_incomplete():
    want = {"A1", "A2", "A3"}
    casi = {"esatta": (["A1", "A2", "A3"], True), "mancante": (["A1", "A2"], False),
            "duplicato": (["A1", "A2", "A3", "A3"], False), "inatteso": (["A1", "A2", "A3", "ZZ"], False)}
    for nome, (lst, atteso) in casi.items():
        c = V.completezza([{"id": i, "testo": "x"} for i in lst], want)
        check(f"completezza: {nome}", c["completa"] is atteso, {k: c[k] for k in ("duplicati", "mancanti", "inattesi")})
    key = [{**k, "domanda": f"q {k['coppia']}"} for k in tcorr.fake_key("sviluppo", seed=5)]
    preds = [{"id": k["id"], "testo": k["risposta"]} for k in key][1:]
    derived, info = V.scambiate_da_coppie(key, preds)
    check("scambiate: una predizione mancante le rende incomplete", not info["completa"] and info["senza_altra_variante"] == 1
          and len(derived) == len(key) - 1, info)


def scrivi(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def esito(job: int, conforme: bool, completo: bool, finale: int, totale: int) -> dict:
    return {"job_id": str(job), "esito": "conforme" if conforme else "non conforme",
            "addestramento": {"completo": completo, "ok": conforme, "passo_iniziale": 0, "passo_finale": finale,
                              "passi_totali": totale, "consumati": {"sha256_sequenza": "s" * 64}}}


def run_finto(d: Path, totale: int, esiti: list[tuple[int, dict]], tentativi: list[tuple[int, int]], passi_ok: bool = True) -> Path:
    d.mkdir(parents=True)
    for job, e in esiti:
        (d / f"esito-{job}.json").write_text(json.dumps(e))
    ev = []
    for i, (a, b) in enumerate(tentativi):
        ev.append({"tentativo": i, "evento": "inizio", "passo_iniziale": a})
        if b is not None:
            ev.append({"tentativo": i, "evento": "fine", "passo_finale": b})
    scrivi(d / "tentativi.jsonl", ev)
    n = totale if passi_ok else totale - 1
    starts = [a for a, _ in tentativi]  # un tentativo tiene i passi dal suo inizio all'inizio del successivo
    att = [max(i for i, a in enumerate(starts) if a <= q) for q in range(n)]
    scrivi(d / "passi.jsonl", [{"passo": q, "tentativo": att[q],
                                "secondi": 1.0 + (0.5 if q < 5 else 0.0), "secondi_ottimizzatore": 0.002,
                                "memoria_picco_byte": 2**30} for q in range(n)])
    return d


def test_tentativo_completato(tmp: Path):
    r = run_finto(tmp / "ripreso", 20, [(31980, esito(31980, False, False, 12, 20)), (31985, esito(31985, True, True, 20, 20))],
                  [(0, None), (10, 20)])
    e = R.esito_completato(r)
    vecchia = sorted(r.glob("esito-*.json"))[0].name  # la selezione precedente: primo file in ordine alfabetico
    check("tentativo completato: scelto 31985 (completo), non 31980 (interrotto, scelto dalla selezione precedente)",
          e["valido"] and e["scelto"]["job"] == 31985 and vecchia == "esito-31980.json"
          and e["tentativi_registrati"] == 2 and e["tentativi_senza_fine"] == 1, e["scelto"])
    r2 = run_finto(tmp / "ordine", 20, [(9999, esito(9999, True, True, 20, 20)), (10002, esito(10002, True, True, 20, 20))],
                   [(0, 20)])
    check("tentativo completato: ordine numerico dei job (10002 dopo 9999)",
          R.esito_completato(r2)["scelto"]["job"] == 10002)
    r3 = run_finto(tmp / "interrotto", 20, [(31980, esito(31980, False, False, 12, 20))], [(0, None)])
    check("tentativo completato: solo un tentativo interrotto → run non valido", not R.esito_completato(r3)["valido"])
    r4 = run_finto(tmp / "registri", 20, [(31985, esito(31985, True, True, 20, 20))], [(0, 20)], passi_ok=False)
    check("tentativo completato: passi.jsonl incompleto → run non valido", not R.esito_completato(r4)["valido"])
    c = R.costo(r)
    check("costo: senza i primi 5 passi di ciascun tentativo", c["passi"] == 10 and c["tentativi"] == 2
          and c["secondi_mediana"] == 1.0, c)


def chiavi_finte(root: Path) -> tuple[Path, Path, list[dict]]:
    key_p = [{**k, "domanda": f"q {k['coppia']}"} for k in tcorr.fake_key("sviluppo", seed=7)]
    scrivi(root / "pilota-chiave/sviluppo/chiave.jsonl", key_p)
    other = {(k["coppia"], k["variante"]): k for k in key_p}
    scrivi(root / "chiave/pilota-sviluppo-scambiate/chiave.jsonl",
           [{**k, "risposta_immagine_mostrata": other[(k["coppia"], "b" if k["variante"] == "a" else "a")]["risposta"]}
            for k in key_p])
    f1 = []
    for t, gold, opts in (("shapes/count", "3", []), ("coord/pair_lr", "left", ["left", "right"]),
                          ("polygon/side_len", "7", [])):
        for i in range(6):
            f1.append({"id": f"F{t[:3]}{i}", "compito": t, "risposta": gold, "opzioni": opts, "istanza_in_train": False})
    for n in ("f1-sviluppo", "f1-sviluppo-campione", "f1-addestramento-campione"):
        scrivi(root / f"chiave/{n}/chiave.jsonl", f1)
    lett = []
    for t, opts in (("coord/quadrant", ["first", "second", "third", "fourth"]), ("coord/pair_lr", ["left", "right"]),
                    ("coord/pair_ud", ["above", "below"])):
        for c in range(2):
            for v, ans in (("a", opts[0]), ("b", opts[1])):
                lett.append({"id": f"L{t[-2:]}{c}{v}", "coppia": f"{t}-{c}", "compito": t, "variante": v, "risposta": ans,
                             "opzioni": opts})
    scrivi(root / "chiave/lettere-sviluppo/chiave.jsonl", lett)
    return root / "chiave", root / "pilota-chiave", key_p


if __name__ == "__main__":
    test_scambiate()
    test_lettere()
    test_completezza_e_scambiate_incomplete()
    with tempfile.TemporaryDirectory() as d:
        test_tentativo_completato(Path(d) / "tentativi")
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
