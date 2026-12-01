#!/usr/bin/env python3
"""Test CPU dei controlli T0 (scripts/pilota1_controlli.py) e della tabella comparativa (scripts/pilota1_tabella.py) con
chiavi e predizioni di prova, senza dati veri:
- compito riconosciuto dalla domanda; prior dal solo addestramento (maggioranza e per domanda, con la maggioranza come
  ripiego); un predittore che dipende solo dalla domanda ha accuratezza di coppia 0;
- tabella: coppie corrette, quote reali e con l'immagine bianca, differenza appaiata, media dei tre compiti, confronto
  dal più costoso al meno costoso con la decisione col margine, coppie segnalate, qualità delle uscite, costi dai
  registri del run e ore GPU da sacct; rifiuto dei punteggi del riservato.
Solo libreria standard."""
from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import pilota1_controlli as ctl  # noqa: E402
import pilota1_punteggio as punteggio  # noqa: E402
import pilota1_tabella as tab  # noqa: E402
import test_pilota1_correttore as tcorr  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402

FAILS = []
Q = {"quadrant": "In which quadrant is point L?", "coords": "What are the coordinates of point L?",
     "intersections": "How many times do the graphs of f and g intersect in the figure?"}


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


def raises(fn) -> bool:
    try:
        fn()
    except (ValueError, SystemExit):
        return True
    return False


def test_t0():
    check("compito dalla domanda", all(ctl.compito_da_domanda(q) == t for t, q in Q.items())
          and ctl.compito_da_domanda("In which quadrant is point B?") == "quadrant"
          and raises(lambda: ctl.compito_da_domanda("What is the area?")))
    scenes = ([{"compito": "quadrant", "domanda": "In which quadrant is point L?", "risposta": r} for r in
               ["first"] * 3 + ["second"]] + [{"compito": "quadrant", "domanda": "In which quadrant is point B?",
                                               "risposta": "third"}] * 2
              + [{"compito": "coords", "domanda": Q["coords"], "risposta": "(2, 3)"}]
              + [{"compito": "intersections", "domanda": Q["intersections"], "risposta": r} for r in ("0", "1", "1", "2")])
    pr = ctl.prior(scenes)
    check("prior: maggioranza per compito, per domanda e uniforme dalle risposte distinte",
          pr["per_compito"]["quadrant"]["maggioranza"] == "first" and pr["per_domanda"]["In which quadrant is point B?"]["risposta"]
          == "third" and pr["per_compito"]["intersections"]["maggioranza"] == "1"
          and pr["per_compito"]["quadrant"]["uniforme_immagine"] == 1 / 3 and pr["per_compito"]["quadrant"]["uniforme_coppia"] == 1 / 9)
    rows = [{"id": "A", "domanda": "In which quadrant is point B?", "immagine": "x"},
            {"id": "B", "domanda": "In which quadrant is point Z?", "immagine": "y"}]
    p = ctl.predizioni_t0(rows, pr)
    check("T0: per domanda, con la maggioranza se la domanda non è nell'addestramento",
          [x["testo"] for x in p["per_domanda"]] == ["third", "first"] and [x["testo"] for x in p["maggioranza"]] == ["first"] * 2)


def fake_scores(tmp: Path):
    """Chiave di prova e predizioni: 'grande' quasi tutto giusto, 'piccolo' più debole, immagini bianche peggiori, T0
    costante. Restituisce i punteggi con le coppie segnalate."""
    key = tcorr.fake_key("sviluppo", seed=5)
    kp = tmp / "chiave.jsonl"
    kp.write_text("".join(json.dumps(r) + "\n" for r in key))
    flagged_pairs = sorted({r["coppia"] for r in key if r["compito"] == "intersections"})[:5]
    coppie = tmp / "coppie.jsonl"
    with open(coppie, "w") as fh:
        for pair in sorted({r["coppia"] for r in key if r["compito"] == "intersections"}):
            angles = [3.0] if pair in flagged_pairs else [40.0]
            fh.write(json.dumps({"coppia": pair, "insieme": "sviluppo", "compito": "intersections", "varianti": [
                {"indipendente": {"angoli_incrocio_gradi": angles, "distanza_minima_px": None}},
                {"indipendente": {"angoli_incrocio_gradi": [40.0], "distanza_minima_px": None}}]}) + "\n")
    rng = random.Random(0)
    wrong = {"quadrant": "fourth", "coords": "(9, 9)", "intersections": "1"}

    def preds(p_ok: float, name: str, eos: bool = True):
        out = []
        for r in key:
            ok = rng.random() < p_ok
            out.append({"id": r["id"], "testo": r["risposta"] if ok else wrong[r["compito"]], "eos": eos, "token_generati": 3})
        path = tmp / f"{name}.jsonl"
        dati.scrivi_predizioni(path, out)
        return path
    scores = {}
    for name, p in (("grande/reale", 0.95), ("grande/neutre", 0.5), ("piccolo/reale", 0.8), ("piccolo/neutre", 0.5)):
        scores[name] = punteggio.punteggio(kp, preds(p, name.replace("/", "-")), "sviluppo", coppie)
    t0 = tmp / "t0.jsonl"
    dati.scrivi_predizioni(t0, [{"id": r["id"], "testo": {"quadrant": "first", "coords": "(2, 3)",
                                                          "intersections": "0"}[r["compito"]]} for r in key])
    scores["t0/maggioranza"] = punteggio.punteggio(kp, t0, "sviluppo")
    return scores, flagged_pairs


def fake_run(tmp: Path, name: str, step_s: float) -> Path:
    run = tmp / f"run-{name}"
    run.mkdir()
    (run / "passi.jsonl").write_text("".join(json.dumps({"passo": i, "secondi": step_s, "memoria_picco_byte": 30 * 2**30 + i,
                                                         "memoria_riservata_picco_byte": 60 * 2**30}) + "\n" for i in range(10)))
    (run / "tentativi.jsonl").write_text(json.dumps({"tentativo": 0, "evento": "inizio"}) + "\n"
                                         + json.dumps({"tentativo": 0, "evento": "fine"}) + "\n")
    (run / "esito-777.json").write_text(json.dumps({"job_id": "777" if name == "grande" else "778", "durata_s": 100,
                                                    "addestramento": {"secondi": 10 * step_s + 5},
                                                    "predizioni": [{"file": "a.jsonl", "secondi": 40.0, "senza_eos": 0,
                                                                    "memoria_picco_byte": 5 * 2**30}]}))
    return run


def test_table(tmp: Path):
    scores, flagged = fake_scores(tmp)
    check("punteggio: accuratezza per immagine e qualità delle uscite per compito",
          all("accuratezza_immagini" in v for v in scores["grande/reale"]["per_compito"].values())
          and scores["grande/reale"]["qualita_uscite"]["quadrant"]["troncate"] == 0
          and scores["t0/maggioranza"]["qualita_uscite"]["quadrant"]["eos_registrato"] == 0)
    runs = {"grande": fake_run(tmp, "grande", 2.0), "piccolo": fake_run(tmp, "piccolo", 1.0)}
    sacct = {"777": "00:30:00", "778": "00:20:00"}
    res = tab.tabella(scores, runs, sacct)
    g = res["encoder"]["grande"]["per_compito"]["quadrant"]
    check("tabella: coppie corrette, quote reali e bianche, differenza appaiata",
          g["coppie"] == 150 and 0 < g["quota"] <= 1 and g["quota"] > g["quota_neutre"]
          and g["reale_meno_neutre"]["differenza"] == g["quota"] - g["quota_neutre"], g["reale_meno_neutre"]["ic95"])
    check("tabella: T0 costante → 0 coppie corrette per compito",
          all(v["coppie_corrette"] == 0 for v in res["controlli"]["t0/maggioranza"].values()))
    k = next(iter(res["confronti"]))
    c = res["confronti"][k]
    check("confronto: dal più costoso (più secondi di training) al meno costoso, con decisione",
          c["piu_costoso"] == "grande" and c["meno_costoso"] == "piccolo" and c["decisione"] in ("giustificato", "aperta",
                                                                                                 "non giustificato")
          and abs(c["media"]["differenza"] - sum(v["differenza"] for v in c["per_compito"].values()) / 3) < 1e-12, c["decisione"])
    s = res["encoder"]["grande"]["segnalate"]
    check("coppie segnalate: 5 di intersections col loro denominatore", s and s["intersections"]["coppie"] == 5, s)
    cs = res["costi"]["grande"]
    check("costi: passi, secondi, memoria, valutazione, ore GPU da sacct",
          cs["passi"] == 10 and cs["secondi_passi"] == 20.0 and cs["memoria_picco_training_gib"] == 30.0
          and cs["secondi_valutazione"] == 40.0 and cs["ore_gpu"] == 0.5, cs)
    md = tab.markdown(res)
    check("markdown: le cinque sezioni", all(h in md for h in ("## 1.", "## 2.", "## 3.", "## 4.", "## 5.")))
    check("sacct: righe JobID|State|Elapsed", tab.leggi_sacct(None) == {} and tab._hms("1-01:00:00") == 90000)


if __name__ == "__main__":
    test_t0()
    with tempfile.TemporaryDirectory() as d:
        test_table(Path(d))
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
