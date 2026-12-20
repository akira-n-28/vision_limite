#!/usr/bin/env python3
"""Test del primo run F1 su CPU, senza pesi né dati veri:
- regola del mix (limite_vl.f1_mix): un record per gruppo, una domanda per scena, quote, esclusioni, riproducibilità;
- correttore dei compiti F1 (limite_vl.f1_correttore), anche sui gold di tutte le domande del generatore v4;
- selezione per il trainer (limite_vl.f1_dati);
- trainer nel formato F1 con modello finto: config, checkpoint e predizioni ai passi di valutazione e alla fine,
  ripresa che salta le predizioni complete;
- preparazione (scripts/f1_mix.py prepara) con lettore e manifest iniettati: uscite, pacchetti ciechi, immagini
  scambiate, separazione dal pilota;
- punteggio (limite_vl.f1_valutazione) e confronto col 31912 (scripts/f1_punteggio.py) su chiavi finte."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import sys
import tarfile
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]
import f1_mix as prep  # noqa: E402  (scripts/f1_mix.py)
import f1_punteggio as score  # noqa: E402
import pilota1_addestramento as trainer  # noqa: E402
import test_pilota1_addestramento as tad  # noqa: E402
import test_pilota1_correttore as tcorr  # noqa: E402
from limite_vl import f1_correttore as fc, f1_dati, f1_mix, synth  # noqa: E402
from limite_vl import f1_valutazione as V  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


def raises(fn) -> bool:
    try:
        fn()
    except (Exception, SystemExit):
        return True
    return False


def png(seed: int, w: int = 64, h: int = 48) -> bytes:
    rng = np.random.RandomState(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.randint(0, 256, (h, w, 3), dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------- record finti

TYPES = {"coord": ["quadrant", "side_x", "side_y", "coords", "pair_lr", "pair_ud", "count", "exists"],
         "function": ["exists", "opens", "slope", "intercept", "vertex_lr", "vertex_ud", "intersections"],
         "polygon": ["side_len", "count", "exists", "highest", "shape_type"],
         "shapes": ["count", "count_type", "exists", "has_type", "label_type"]}


def fake_records(n: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        fam = list(TYPES)[i % 4]
        qa, compiti = [], []
        for t in TYPES[fam]:
            k = 12 if t in ("pair_lr", "pair_ud") else rng.randint(1, 3)  # coppie di punti molto frequenti
            if t == "coords" and rng.random() < 0.4:
                continue
            qa += [{"tipo": t, "sha256": f"{i}-{t}-{j}"} for j in range(k)]
            state = "escluso" if (fam, t) == ("function", "exists") else "ammesso"
            compiti.append({"compito": f"{fam}/{t}", "domande": k, "stato": state})
        out.append({"record": f"synth-{i:07d}", "famiglia": fam, "gruppo": f"g-{fam}-{i // 8 if fam == 'function' else i}",
                    "qa": qa, "compiti": compiti, "record_id": f"rid{i}", "split": "train", "stato": "ammesso"})
    return out


def test_mix():
    t = f1_mix.obiettivi()
    check("obiettivi: somma 1, mezza quota alle etichette presenti", abs(sum(t.values()) - 1) < 1e-12
          and abs(t["coord/exists"] * 2 * 3 - t["coord/coords"] * 3) < 1e-12)
    check("ogni compito ha un giudizio e una capacità", set(f1_mix.GIUDIZIO) == set(f1_mix.CAPACITA_DI))
    recs = fake_records(800)
    keep, info = f1_mix.un_record_per_gruppo(recs)
    check("un record per gruppo: le funzioni a coppie si dimezzano", len(keep) == 700 and info["gruppi"] == 700
          and info["scene_per_famiglia"]["function"] == 100, info)
    keep2, _ = f1_mix.un_record_per_gruppo(list(reversed(recs)))
    check("un record per gruppo: indipendente dall'ordine", {r["record"] for r in keep} == {r["record"] for r in keep2})
    sel, sinfo = f1_mix.seleziona(keep)
    sel2, _ = f1_mix.seleziona(list(reversed(keep)))
    check("selezione riproducibile e indipendente dall'ordine dei record", sel == sel2)
    check("una domanda per scena, nessuna esclusa", len(sel) == len(keep) and len({s["record"] for s in sel}) == len(sel)
          and not any(s["compito"] in f1_mix.ESCLUSI for s in sel))
    by = {r["record"]: r for r in keep}
    check("indice: posizione di una domanda del tipo scelto", all(by[s["record"]]["qa"][s["indice"]]["tipo"] == s["compito"].split("/")[1]
                                                                for s in sel))
    pc = sinfo["per_compito"]
    check("pair_lr con 12 domande per record non domina: come gli altri compiti della capacità",
          pc["coord/pair_lr"] <= pc["coord/count"] * 3 and sinfo["quota_massima_compito"] < 0.12, pc)
    none = {**keep[0], "record": "synth-vuoto", "gruppo": "gv", "compiti": [{"compito": "function/exists", "domande": 2, "stato": "ammesso"}]}
    _, i2 = f1_mix.seleziona(keep + [none])
    check("record senza compiti candidati: saltato e contato", i2["senza_compito"] == 1)
    camp = f1_mix.campione_per_compito(sel, 3, "prova")
    check("campione per compito: al più 3 per compito, fisso", max(Counter(s["compito"] for s in camp).values()) <= 3
          and camp == f1_mix.campione_per_compito(list(reversed(sel)), 3, "prova"))


def test_correttore():
    cases = [
        ("coord/side_x", "Above.", "above", ["above", "below"], "corretto"),
        ("coord/side_x", "It is below the x-axis", "above", ["above", "below"], "errato"),
        ("coord/side_x", "Not below, it is above", "above", ["above", "below"], "corretto"),
        ("coord/side_x", "above or below", "above", ["above", "below"], "errato"),
        ("coord/side_x", "<think>maybe below</think>above", "above", ["above", "below"], "corretto"),
        ("polygon/shape_type", "Isosceles triangle", "isosceles triangle",
         ["right triangle", "isosceles triangle", "equilateral triangle"], "corretto"),
        ("polygon/shape_type", "a right triangle", "isosceles triangle",
         ["right triangle", "isosceles triangle", "equilateral triangle"], "errato"),
        ("shapes/label_type", "a square", "square", ["circle", "triangle", "square", "rectangle"], "corretto"),
        ("shapes/has_type", "No", "no", ["yes", "no"], "corretto"),
        ("polygon/highest", "Vertex D", "D", ["A", "B", "C", "D"], "corretto"),
        ("polygon/highest", "B", "D", ["A", "B", "C", "D"], "errato"),
        ("polygon/highest", "A and D", "D", ["A", "B", "C", "D"], "errato"),
        ("polygon/m_side", "side DE", "DE", ["CD", "DE", "EC"], "corretto"),
        ("polygon/m_side", "D", "DE", ["CD", "DE", "EC"], "non interpretabile"),
        ("polygon/side_len", "10 units", "10", None, "corretto"),
        ("polygon/side_len", "12", "10", None, "errato"),
        ("polygon/side_len", "5.5", "5.5", None, "corretto"),
        ("polygon/angle_val", "42 degrees", "42°", None, "corretto"),
        ("polygon/angle_val", "48°", "42°", None, "errato"),
        ("coord/quadrant", "First quadrant", "first", None, "corretto"),
        ("coord/coords", "(2, -3)", "(2, -3)", None, "corretto"),
        ("function/intersections", "two", "2", None, "corretto"),
        ("shapes/count_type", "0", "0", None, "corretto"),
        ("coord/side_x", "", "above", ["above", "below"], "non interpretabile"),
    ]
    bad = [(t, g, fc.valuta(t, g, gold, o)["esito"], want) for t, g, gold, o, want in cases
           if fc.valuta(t, g, gold, o)["esito"] != want]
    check(f"correttore F1: {len(cases)} casi", not bad, bad)
    check("correttore F1: predizione mancante", fc.valuta("coord/side_x", None, "above", ["above", "below"])["esito"] == "mancante")
    check("correttore F1: opzioni senza il gold rifiutate", raises(lambda: fc.valuta("coord/side_x", "above", "up", ["above", "below"])))
    # i gold del generatore v4 si giudicano corretti con le loro opzioni, e un'altra opzione no
    wrong, n = [], 0
    for k in range(200):
        fam = ["coord", "polygon", "function", "shapes"][k % 4]
        spec = synth.make_spec(f"prova-f1-{k}", fam, 4)
        for q in synth.questions(spec):
            task = f"{fam}/{q['type']}"
            if task not in f1_mix.GIUDIZIO:
                continue
            n += 1
            if fc.valuta(task, q["answer"], q["answer"], q["options"])["esito"] != "corretto":
                wrong.append((task, q["answer"]))
            other = next((o for o in q["options"] if o != q["answer"]), None)
            if other is not None and fc.valuta(task, other, q["answer"], q["options"])["esito"] == "corretto":
                wrong.append((task, q["answer"], other))
    check(f"correttore F1 sui gold del generatore v4 ({n} domande): gold corretto, altre opzioni no", not wrong, wrong[:5])


# ---------------------------------------------------------------- dati F1 finti per il trainer

def fake_f1(root: Path, n: int = 10) -> tuple[Path, list[dict]]:
    out = root / "f1"
    (out / "png").mkdir(parents=True)
    rows = []
    tasks = ["coord/side_x", "coord/coords", "polygon/highest", "shapes/count"]
    answers = {"coord/side_x": ("above", ["above", "below"]), "coord/coords": ("(2, 3)", []),
               "polygon/highest": ("B", ["A", "B", "C"]), "shapes/count": ("3", [])}
    with tarfile.open(out / "png/addestramento.tar", "w") as tar:
        for i in range(n):
            t = tasks[i % 4]
            data = tad.png(64, 96 if i % 2 else 64, i)
            tad.tar_add(tar, f"synth-{i:07d}.png", data)
            a, o = answers[t]
            rows.append({"scena": f"synth-{i:07d}", "record_id": f"r{i}", "gruppo": f"g{i}", "famiglia": t.split("/")[0],
                         "compito": t, "capacita": f1_mix.CAPACITA_DI[t], "indice": 0, "domanda": f"Question {i}?",
                         "risposta": a, "opzioni": o, "membro": f"synth-{i:07d}.png", "sha256": sha(data),
                         "dimensioni": [96 if i % 2 else 64, 64]})
    (out / "selezione.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for name in f1_dati.PACCHETTI_F1:
        d = out / "valutazione" / name
        d.mkdir(parents=True)
        k = 3 if name != "f1-sviluppo" else 4
        (d / "ingressi.jsonl").write_text("".join(json.dumps({"id": f"{name[:2].upper()}{j}", "immagine": f"immagini/{j}.png",
                                                                "domanda": f"Q{j}?"}) + "\n" for j in range(k)))
        with tarfile.open(d / "immagini.tar", "w") as tar:
            for j in range(k):
                tad.tar_add(tar, f"immagini/{j}.png", tad.png(64, 64, 100 + j))
    files = [{"file": str(p.relative_to(out)), "sha256": sha(p.read_bytes())} for p in sorted(out.rglob("*")) if p.is_file()]
    (out / "manifest.json").write_text(json.dumps({"job_id": "prova", "esito": "conforme", "file": files}))
    return out, rows


def config_f1(**over) -> dict:
    cfg = {k: v for k, v in tad.config(encoder="siglip2", epoche=1, esempi_per_passo=2, checkpoint_ogni_passi=10).items()
           if k != "valuta_sviluppo_alla_fine"}
    cfg.update({"formato": trainer.FORMATO_F1, "valuta_ai_passi": [2],
                "valutazioni_intermedie": ["f1-addestramento-campione", "f1-sviluppo-campione"],
                "valutazioni_finali": ["f1-addestramento-campione", "f1-sviluppo", "pilota-sviluppo-scambiate"]})
    cfg.update(over)
    return cfg


def test_dati_e_trainer(tmp: Path):
    f1, rows = fake_f1(tmp)
    scenes, counts = f1_dati.scene_selezione(f1 / "selezione.jsonl")
    check("selezione: scene e conteggi", counts["scene"] == 10 and counts["immagini_distinte"] == 10, counts)
    bad = tmp / "bad.jsonl"
    bad.write_text(json.dumps({**rows[0], "compito": "function/exists"}) + "\n")
    check("selezione: compito escluso rifiutato", raises(lambda: f1_dati.scene_selezione(bad)))
    bad.write_text(json.dumps(rows[0]) + "\n" + json.dumps(rows[0]) + "\n")
    check("selezione: scena ripetuta rifiutata", raises(lambda: f1_dati.scene_selezione(bad)))
    check("config F1 valida", trainer.valida_config(config_f1()) is not None)
    check("config F1: pacchetto sconosciuto, passi non ordinati, chiave del pilota rifiutati",
          raises(lambda: trainer.valida_config(config_f1(valutazioni_finali=["boh"])))
          and raises(lambda: trainer.valida_config(config_f1(valuta_ai_passi=[3, 2])))
          and raises(lambda: trainer.valida_config({**config_f1(), "valuta_sviluppo_alla_fine": True})))
    check("config del pilota ancora valida (run 31912)", trainer.carica_config(ROOT / "config/runs/pilota1-confronto-1-siglip2.json")
          ["formato"] == trainer.FORMATO_CONFIG)
    check("config del run F1 valida", trainer.carica_config(ROOT / "config/runs/f1-proiettore-1-siglip2.json")["formato"]
          == trainer.FORMATO_F1)
    pngs = dati.carica_png(f1 / "png/addestramento.tar", scenes)
    cfg = config_f1()
    total = len(dati.lotti(dati.ordine(scenes, cfg["seme"], cfg["epoche"]), cfg["esempi_per_passo"]))
    calls = []

    def fake_predici(model, processor, rows_, images, cfg_, device):
        calls.append(len(rows_))
        return [{"id": r["id"], "testo": "x", "eos": True, "token_generati": 1} for r in rows_], {"righe": len(rows_), "secondi": 0.0}

    run = tmp / "run"
    run.mkdir()
    esito: dict = {}
    model = tad.stub_model("siglip2_vision_model")
    proc = tad.FakeProcessor("rows")
    v = trainer.valutatore(model, proc, cfg, run, f1, tmp, total, "cpu", esito, log=lambda s: None, predici_fn=fake_predici)
    out = trainer.addestra(model, proc, scenes, pngs, cfg, run, "cpu", log=lambda s: None, valuta=v)
    names = sorted(p.name for p in (run / "predizioni").glob("*.jsonl"))
    want = sorted([f"{n}-passo-000002.jsonl" for n in cfg["valutazioni_intermedie"]]
                  + [f"{n}-passo-{total:06d}.jsonl" for n in cfg["valutazioni_finali"]])
    check("F1: predizioni ai passi di valutazione e alla fine, pacchetti giusti", out["ok"] and names == want, names)
    check("F1: checkpoint al passo di valutazione e alla fine", sorted(p.name for p in (run / "checkpoint").iterdir() if p.is_dir())
          == ["passo-000002", f"passo-{total:06d}"])
    check("F1: parametri addestrabili e congelamento come nel pilota", out["congelati_identici"] == {"vision": True, "language_model": True}
          and out["consumati"]["ok"])
    check("F1: modello di nuovo in addestramento dopo la valutazione intermedia (passi dopo il 2 registrati)",
          len(dati.leggi_jsonl(run / "passi.jsonl")) == total)
    calls.clear()
    esito2: dict = {}
    model2 = tad.stub_model("siglip2_vision_model")
    v2 = trainer.valutatore(model2, proc, cfg, run, f1, tmp, total, "cpu", esito2, log=lambda s: None, predici_fn=fake_predici)
    out2 = trainer.addestra(model2, proc, scenes, pngs, cfg, run, "cpu", log=lambda s: None, riprendi=True, valuta=v2)
    check("F1: ripresa di un run completo, nessun passo e nessuna predizione rifatta",
          out2["passo_iniziale"] == total and not calls and all(r.get("gia_presenti") for r in esito2["valutazioni"]))


# ---------------------------------------------------------------- preparazione con lettore iniettato

def fake_pilota(root: Path) -> tuple[Path, Path, dict]:
    ins, key = root / "insiemi", root / "insiemi-chiave"
    (ins / "valutazione/sviluppo").mkdir(parents=True)
    (key / "sviluppo").mkdir(parents=True)
    rows, krows, coppie, imgs = [], [], [], {}
    for j in range(3):
        variants = []
        for v in "ab":
            rid, data = f"P{j}{v}", png(500 + 2 * j + (v == "b"))
            imgs[f"immagini/{rid}.png"] = data
            rows.append({"id": rid, "immagine": f"immagini/{rid}.png", "domanda": f"In which quadrant is point L{j}?"})
            krows.append({"id": rid, "immagine": f"immagini/{rid}.png", "scena": f"pilota-{j}-{v}", "coppia": f"pilota-{j}",
                          "compito": "quadrant", "variante": v, "risposta": "first" if v == "a" else "second",
                          "domanda": rows[-1]["domanda"]})
            variants.append({"variante": v, "istanza_sha256": f"ist-{j}-{v}", "png": {"sha256": sha(data)}})
        coppie.append({"insieme": "sviluppo", "coppia": f"pilota-{j}", "varianti": variants})
    coppie.append({"insieme": "riservato", "varianti": [{"istanza_sha256": "ist-ris", "png": {"sha256": "png-ris"}}]})
    coppie.append({"insieme": "addestramento", "varianti": "non letto"})
    (ins / "coppie.jsonl").write_text("".join(json.dumps(r) + "\n" for r in coppie))
    (ins / "valutazione/sviluppo/ingressi.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with tarfile.open(ins / "valutazione/sviluppo/immagini.tar", "w") as tar:
        for n, d in imgs.items():
            prep.tar_add(tar, n, d)
    (key / "sviluppo/chiave.jsonl").write_text("".join(json.dumps(r) + "\n" for r in krows))
    (ins / "manifest.json").write_text("{}")
    return ins, key, imgs


def test_prepara(tmp: Path):
    recs = fake_records(120, seed=1)
    for r in recs:  # split per gruppo, come nel manifest
        r["split"] = "dev" if int(sha(r["gruppo"].encode()), 16) % 10 == 0 else "train"
    man = SimpleNamespace(meta={"politica_domande": {"compiti_bloccati": {"function/exists": {}}}, "derivati": {}, "shards": []},
                          by_shard={"s": {r["record"]: r for r in recs}}, manifest_sha256="finto", folder=tmp)
    ins, key, imgs = fake_pilota(tmp)
    overlap = {"on": False}

    def reader(split, scelte, by_key, problems):
        out = {}
        target = next(s["record"] for s in scelte if s["famiglia"] in ("coord", "function"))
        for s in scelte:
            r = by_key[s["record"]]
            data = png(int(s["record"].split("-")[1]))
            ans = {"coords": "(1, 2)", "count": "3", "side_len": "4", "highest": "A", "shape_type": "square",
                   "label_type": "circle", "count_type": "1", "intersections": "2"}.get(s["compito"].split("/")[1], "above")
            out[s["record"]] = {"scena": s["record"], "record_id": r["record_id"], "gruppo": r["gruppo"], "famiglia": r["famiglia"],
                                "compito": s["compito"], "capacita": s["capacita"], "indice": s["indice"],
                                "domanda": f"{s['compito']}?", "risposta": ans, "opzioni": [ans, "other"], "membro": f"{s['record']}.png",
                                "sha256": sha(data), "dimensioni": [64, 48], "_png": data,
                                "_istanza": ("ist-0-a" if overlap["on"] and split == "train" and s["record"] == target
                                             else f"i-{s['record']}")
                                if r["famiglia"] in ("coord", "function") else None}
        return out

    args = argparse.Namespace(manifest=tmp, insiemi=ins, chiave_pilota=key, out=tmp / "f1out", chiave=tmp / "f1key",
                              campione_addestramento=2, campione_sviluppo=1)
    rc = prep.cmd_prepara(args, reader=reader, man=man)
    m = json.loads((tmp / "f1out/manifest.json").read_text())
    check("preparazione: esito conforme", rc == 0 and m["esito"] == "conforme", m["problemi"])
    scenes, counts = f1_dati.scene_selezione(tmp / "f1out/selezione.jsonl")
    split_of = {r["record"]: r["split"] for r in recs}
    check("preparazione: una scena per gruppo di train, nessuna di dev", counts["scene"] == m["conteggi"]["train"]["scene"]
          and all(split_of[s["scena"]] == "train" for s in scenes) and counts["gruppi"] == counts["scene"])
    check("preparazione: PNG nel tar con gli sha256", len(dati.carica_png(tmp / "f1out/png/addestramento.tar", scenes)) == len(scenes))
    ok_files = all(sha((tmp / "f1out" / f["file"]).read_bytes()) == f["sha256"] for f in m["file"])
    check("preparazione: sha256 dei file nel manifest", ok_files and f1_dati.verifica_file(tmp / "f1out", ["selezione.jsonl"]))
    sw_rows = [json.loads(x) for x in (tmp / "f1out/valutazione/pilota-sviluppo-scambiate/ingressi.jsonl").read_text().splitlines()]
    sw_key = [json.loads(x) for x in (tmp / "f1key/pilota-sviluppo-scambiate/chiave.jsonl").read_text().splitlines()]
    with tarfile.open(tmp / "f1out/valutazione/pilota-sviluppo-scambiate/immagini.tar") as tar:
        shown = {m_.name: sha(tar.extractfile(m_).read()) for m_ in tar}
    other = {"a": "b", "b": "a"}
    ok_sw = ([r["id"] for r in sw_rows] == [f"P{j}{v}" for j in range(3) for v in "ab"]
             and all(shown[r["immagine"]] == sha(imgs[f"immagini/P{r['id'][1]}{other[r['id'][2]]}.png"]) for r in sw_rows)
             and all(k["risposta_immagine_mostrata"] != k["risposta"] for k in sw_key))
    check("immagini scambiate: stessi ID e domande, immagine dell'altra variante, risposta mostrata nella chiave", ok_sw)
    dev_key = [json.loads(x) for x in (tmp / "f1key/f1-sviluppo/chiave.jsonl").read_text().splitlines()]
    camp_key = [json.loads(x) for x in (tmp / "f1key/f1-sviluppo-campione/chiave.jsonl").read_text().splitlines()]
    check("campione di sviluppo: sottoinsieme con gli stessi ID", {k["id"] for k in camp_key} <= {k["id"] for k in dev_key}
          and max(Counter(k["compito"] for k in camp_key).values()) == 1)
    check("chiave dello sviluppo con istanza_in_train (vero, falso o nullo per famiglia senza istanza)",
          all("istanza_in_train" in k for k in dev_key)
          and {k["istanza_in_train"] for k in dev_key if k["famiglia"] in ("polygon", "shapes")} <= {None})
    ingressi = (tmp / "f1out/valutazione/f1-sviluppo/ingressi.jsonl").read_text()
    check("pacchetti senza risposte né scene negli ingressi", not any(k["scena"] in ingressi for k in dev_key))
    overlap["on"] = True
    args2 = argparse.Namespace(**{**vars(args), "out": tmp / "f1out2", "chiave": tmp / "f1key2"})
    rc2 = prep.cmd_prepara(args2, reader=reader, man=man)
    m2 = json.loads((tmp / "f1out2/manifest.json").read_text())
    check("preparazione: un'istanza dello sviluppo del pilota in train ferma tutto", rc2 == 1 and m2["esito"] == "non conforme"
          and m2["controlli"]["separazione"]["istanze train ∩ pilota sviluppo"] == 1)


def test_punteggio():
    key = [{"id": f"I{i}", "compito": t, "risposta": a, "opzioni": o} for i, (t, a, o) in enumerate(
        [("coord/side_x", "above", ["above", "below"]), ("coord/side_x", "below", ["above", "below"]),
         ("polygon/side_len", "10", ["10", "12"]), ("shapes/count", "3", [])])]
    preds = [{"id": "I0", "testo": "above"}, {"id": "I1", "testo": "above"}, {"id": "I2", "testo": "10"}, {"id": "I3", "testo": "3"}]
    key[0]["istanza_in_train"] = True
    r = V.punteggio_f1(key, preds)
    check("punteggio F1: sottoinsieme a geometria nuova senza le scene con la geometria di train",
          r["geometria_nuova"]["escluse"] == 1 and r["geometria_nuova"]["per_compito"]["coord/side_x"]["n"] == 1)
    check("punteggio F1 per compito e capacità", r["per_compito"]["coord/side_x"]["corrette"] == 1
          and r["per_capacita"]["conteggio"]["quota"] == 1.0 and r["mancanti"] == 0, r["per_capacita"])
    pk = tcorr.fake_key("sviluppo", seed=5)
    other = {(k["coppia"], k["variante"]): k for k in pk}
    sw = [{**k, "risposta_immagine_mostrata": other[(k["coppia"], "b" if k["variante"] == "a" else "a")]["risposta"]} for k in pk]
    real = V.punteggio_pilota(pk, [{"id": k["id"], "testo": k["risposta"]} for k in pk])
    s = V.punteggio_scambiate(sw, [{"id": k["id"], "testo": k["risposta_immagine_mostrata"]} for k in sw], real)
    q = s["per_compito"]["quadrant"]
    check("scambiate: il modello segue l'immagine → 0% sulla domanda originale, 100% sull'immagine, differenza +100 punti",
          q["quota_originale"] == 0 and q["quota_immagine_mostrata"] == 1 and q["corretta_meno_scambiata"]["differenza"] == 1)
    c = score.confronto_31912(real, real)
    check("confronto col 31912: differenza nulla con sé stesso", all(v["differenza"] == 0 for v in c["per_compito"].values())
          and c["media"]["differenza"] == 0)


if __name__ == "__main__":
    test_mix()
    test_correttore()
    with tempfile.TemporaryDirectory() as d:
        test_dati_e_trainer(Path(d))
    with tempfile.TemporaryDirectory() as d:
        test_prepara(Path(d))
    test_punteggio()
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
