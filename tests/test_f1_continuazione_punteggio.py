#!/usr/bin/env python3
"""Test CPU del punteggio della continuazione F1 (scripts/f1_continuazione_punteggio.py, coi punteggi comuni di
limite_vl.f1_valutazione) su chiavi e predizioni finte:
- immagini scambiate ricavate dalle coppie: testo dell'altra variante, punteggio uguale a quello delle predizioni
  generate quando queste coincidono; una coppia con domande diverse ferma la derivazione; una predizione mancante le
  rende incomplete;
- coppie delle lettere: corrette solo con entrambe le varianti, per compito e in totale;
- confronti appaiati B − A e regola di scelta registrata in tutti i rami;
- completezza degli ID: esatta, con un ID mancante, duplicato o inatteso;
- tentativo completato (limite_vl.valutazione_run, comune alla valutazione dei run): fra un tentativo interrotto e
  quello che completa il run si sceglie il secondo, anche quando il primo viene prima in ordine alfabetico; senza un
  tentativo completo o con i registri incoerenti il run non vale;
- costo senza i primi 5 passi di ciascun tentativo;
- punteggio di punta a punta su due run finti da 500 passi: valido e con decisione; non valido con un pacchetto
  incompleto, un ID duplicato, config diverse oltre l'ottimizzatore; valido con un tentativo interrotto prima di quello
  completo.
Solo libreria standard e il codice del progetto."""
from __future__ import annotations

import json
import random
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import f1_continuazione_punteggio as P  # noqa: E402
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
    ok = all(d["testo"] == texts[by[(k["coppia"], "b" if k["variante"] == "a" else "a")]["id"]] for d, k in zip(derived, key))
    check("scambiate: per ogni ID il testo dell'altra variante della coppia", ok and info["ricavate"] == len(key))
    other = {(k["coppia"], k["variante"]): k for k in key}
    sw_key = [{**k, "risposta_immagine_mostrata": other[(k["coppia"], "b" if k["variante"] == "a" else "a")]["risposta"]}
              for k in key]
    reale = V.punteggio_pilota(key, preds)
    generated = derived  # un run deterministico genererebbe esattamente questi testi
    a = V.punteggio_scambiate(sw_key, generated, reale)
    b = V.punteggio_scambiate(sw_key, derived, reale)
    check("scambiate: punteggio uguale a quello delle predizioni generate", a == b)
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


def test_confronti_e_regola():
    xa = {"quadrant": {f"c{i}": int(i < 10) for i in range(100)}}
    xb = {"quadrant": {f"c{i}": int(i < 30) for i in range(100)}}
    d = P.appaiato(xb, xa)
    check("appaiato: B − A positivo quando B risolve più coppie", abs(d["per_compito"]["quadrant"]["differenza"] - 0.2) < 1e-12)
    costi = lambda r: {"adamw": {"secondi_mediana": 1.0}, "normuon": {"secondi_mediana": r}}  # noqa: E731
    casi = [
        ({"differenza": 0.08, "ic95": [0.02, 0.14]}, {"ic95": [-0.01, 0.02]}, costi(1.01), True, "NorMuon"),
        ({"differenza": -0.08, "ic95": [-0.14, -0.02]}, {"ic95": [-0.01, 0.02]}, costi(1.01), True, "AdamW: migliore"),
        ({"differenza": 0.08, "ic95": [0.02, 0.14]}, {"ic95": [-0.05, 0.0]}, costi(1.01), True, "AdamW: NorMuon non supera la tenuta"),
        ({"differenza": 0.08, "ic95": [0.02, 0.14]}, {"ic95": [-0.01, 0.02]}, costi(1.2), True, "AdamW: NorMuon non supera il costo"),
        ({"differenza": 0.03, "ic95": [-0.01, 0.07]}, {"ic95": [-0.01, 0.02]}, costi(1.01), True, "nessun vincitore"),
        ({"differenza": 0.08, "ic95": [0.02, 0.14]}, {"ic95": [-0.01, 0.02]}, costi(1.01), False, "nessuna decisione"),
    ]
    for prim, ten, c, validi, atteso in casi:
        e = P.decisione(prim, ten, c, validi)["esito"]
        check(f"regola: {atteso}", e.startswith(atteso), e)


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


def esito(job: int, conforme: bool, completo: bool, finale: int, totale: int = 500, seq: str = "s" * 64) -> dict:
    return {"job_id": str(job), "esito": "conforme" if conforme else "non conforme",
            "addestramento": {"completo": completo, "ok": conforme, "passo_iniziale": 0, "passo_finale": finale,
                              "passi_totali": totale, "consumati": {"sha256_sequenza": seq}}}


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


def predizioni(key: list[dict], quota: float, seed: int) -> list[dict]:
    rng = random.Random(seed)
    return [{"id": k["id"], "testo": k["risposta"] if rng.random() < quota else "nessuna", "eos": True, "token_generati": 2}
            for k in key]


def run_completo(root: Path, nome: str, keys: dict, quota: float, seed: int, cfg_extra: dict | None = None,
                 esiti: list[tuple[int, dict]] | None = None) -> Path:
    d = root / nome
    tent = [(0, 500)] if not esiti or len(esiti) == 1 else [(0, None), (300, 500)]
    run_finto(d, 500, esiti or [(32000 + seed, esito(32000 + seed, True, True, 500))], tent)
    cfg = {"formato": "limite-vl-f1/2", "seme": 0, "valuta_ai_passi": [250],
           "valutazioni_intermedie": ["f1-sviluppo-campione", "pilota-sviluppo", "lettere-sviluppo"],
           "valutazioni_finali": ["f1-addestramento-campione", "f1-sviluppo", "pilota-sviluppo", "lettere-sviluppo"],
           "ottimizzatore": {"tipo": nome}, **(cfg_extra or {})}
    (d / "config.json").write_text(json.dumps(cfg))
    for step, names in ((250, cfg["valutazioni_intermedie"]), (500, cfg["valutazioni_finali"])):
        for n in names:
            scrivi(d / f"predizioni/{n}-passo-{step:06d}.jsonl", predizioni(keys[n], quota, seed + step))
    return d


def test_punteggio_completo(tmp: Path):
    ck, pk, key_p = chiavi_finte(tmp)
    keys = V.carica_chiavi(ck, pk, P.PACCHETTI_CHIAVE)
    base = tmp / "base"
    for n in ("pilota-sviluppo", "f1-sviluppo"):
        scrivi(base / f"predizioni/{n}-passo-003080.jsonl", predizioni(keys[n], 0.3, 1))
    scrivi(tmp / "base-lettere.jsonl", predizioni(keys["lettere-sviluppo"], 0.3, 2))

    def punteggio(a: Path, b: Path, out: str) -> tuple[int, dict]:
        args = Namespace(adamw=a, normuon=b, base_f1=base, base_lettere=tmp / "base-lettere.jsonl", chiave=ck,
                         chiave_pilota=pk, out=tmp / out)
        code = P.cmd_punteggio(args)
        return code, json.loads((tmp / out / "punteggi.json").read_text())

    a = run_completo(tmp / "ok", "adamw", keys, 0.4, 10)
    b = run_completo(tmp / "ok", "normuon", keys, 0.7, 20)
    code, res = punteggio(a, b, "p-ok")
    check("punteggio di punta a punta: valido, decisione, confronti col passo 3080",
          code == 0 and res["validi"] and "decisione" in res and res["decisione"]["esito"] != "nessuna decisione: run o valutazioni non conformi"
          and "normuon_meno_3080" in res["confronti_passo_500"] and res["base_3080"]["completa"],
          {k: v for k, v in res["controlli"].items() if not v})
    b2 = run_completo(tmp / "manca", "normuon", keys, 0.7, 20)
    rows = V.leggi(b2 / "predizioni/f1-sviluppo-passo-000500.jsonl")[1:]
    (b2 / "predizioni/f1-sviluppo-passo-000500.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    code, res = punteggio(a, b2, "p-manca")
    check("punteggio: un ID mancante in f1-sviluppo al passo 500 → nessuna decisione, mancanza riportata",
          code == 1 and not res["validi"] and res["decisione"]["esito"].startswith("nessuna decisione")
          and any(m["pacchetto"] == "f1-sviluppo" and m["mancanti"] == 1 for m in res["mancanze"]["normuon"]), res["mancanze"])
    a3 = run_completo(tmp / "dup", "adamw", keys, 0.4, 10)
    rows = V.leggi(a3 / "predizioni/lettere-sviluppo-passo-000500.jsonl")
    (a3 / "predizioni/lettere-sviluppo-passo-000500.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows + rows[:1]))
    code, res = punteggio(a3, b, "p-dup")
    check("punteggio: un ID duplicato nelle lettere al passo 500 → nessuna decisione",
          code == 1 and not res["validi"] and any(m["pacchetto"] == "lettere-sviluppo" and m["duplicati"] == 1
                                                  for m in res["mancanze"]["adamw"]))
    b4 = run_completo(tmp / "cfg", "normuon", keys, 0.7, 20, cfg_extra={"seme": 1})
    code, res = punteggio(a, b4, "p-cfg")
    check("punteggio: config diverse oltre l'ottimizzatore → nessuna decisione",
          code == 1 and res["config_diverse"] == ["ottimizzatore", "seme"] and not res["validi"])
    b5 = run_completo(tmp / "ripreso", "normuon", keys, 0.7, 20,
                      esiti=[(31980, esito(31980, False, False, 300)), (31985, esito(31985, True, True, 500))])
    code, res = punteggio(a, b5, "p-ripreso")
    check("punteggio: tentativo interrotto e tentativo completo → valido, scelto il completo",
          code == 0 and res["validi"] and res["tentativi"]["normuon"]["scelto"]["job"] == 31985)


if __name__ == "__main__":
    test_scambiate()
    test_lettere()
    test_confronti_e_regola()
    test_completezza_e_scambiate_incomplete()
    with tempfile.TemporaryDirectory() as d:
        test_tentativo_completato(Path(d) / "tentativi")
        test_punteggio_completo(Path(d) / "punteggio")
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
