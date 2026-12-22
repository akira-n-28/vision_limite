#!/usr/bin/env python3
"""Test del primo run F1 su CPU, senza pesi né dati veri:
- regola del mix (limite_vl.f1_mix): un record per gruppo, una domanda per scena, quote, esclusioni, riproducibilità;
- correttore dei compiti F1 (limite_vl.f1_correttore), anche sui gold di tutte le domande del generatore v4;
- selezione per il trainer (limite_vl.f1_dati);
- preparazione con un piccolo shard sintetico, manifest, chiavi, pacchetti ciechi e separazione dal pilota;
- punteggio (limite_vl.f1_valutazione) su chiavi finte, con gli esiti per ID delle immagini scambiate."""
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

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]
import f1_continuazione as continuazione  # noqa: E402
import f1_mix as prep  # noqa: E402  (scripts/f1_mix.py)
import synth_qa_policy as policy  # noqa: E402
from synth_manifest import gzip_lines  # noqa: E402
from limite_vl import pilota1, manifest as mf  # noqa: E402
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
    except ValueError:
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


# ---------------------------------------------------------------- preparazione da shard

def fake_manifest(root: Path) -> list[dict]:
    shard = root / "train.tar"
    records = []
    digests = mf.Digests()
    with tarfile.open(shard, "w") as tar:
        for i in range(64):
            k = f"synth-{i:07d}"
            fam = list(TYPES)[i % 4]
            spec = synth.make_spec(k, fam, 4)
            qa = synth.questions(spec)
            js = json.dumps({"family": fam, "spec": spec, "qa": qa}).encode()
            image = png(i)
            prep.provenance.add_member(tar, k + ".json", js, mtime=prep.TAR_MTIME)
            prep.provenance.add_member(tar, k + ".png", image, mtime=prep.TAR_MTIME)
            r = {"record": k, "record_id": mf.record_id(digests, "synth", "v4", k), "sorgente": "synth",
                 "revisione": "v4", "shard": str(shard), "insieme": "train", "famiglia": fam,
                 "gruppo": sha(k.encode()), "split": "train" if i < 20 else "dev" if i < 63 else "test",
                 "stato": "quarantena" if i == 19 else "ammesso", "json_sha256": sha(js),
                 "immagini": [{"sha256": sha(image)}],
                 "qa": [{"tipo": q["type"], "sha256": mf.qa_digest(digests, q)} for q in qa]}
            r["compiti"] = policy.compiti_of(r)
            records.append(r)
    blob = gzip_lines([json.dumps(r) for r in records])
    (root / "records.jsonl.gz").write_bytes(blob)
    (root / "keys").mkdir()
    train = root / "keys/train.txt"
    train.write_text("".join(r["record"] + "\n" for r in records if r["split"] == "train" and r["stato"] == "ammesso"))
    meta = {"schema": mf.SCHEMA, "sorgente": "synth", "revisione": "v4",
            "politica_domande": {"versione": policy.POLICY_VERSION, "compiti_bloccati": policy.BLOCKED},
            "derivati": {"keys/train.txt": {"sha256": sha(train.read_bytes())}},
            "shards": [{"insieme": "train", "nome": shard.name, "percorso": str(shard), "record": len(records),
                        "sha256": sha(shard.read_bytes()), "bytes": shard.stat().st_size}],
            "records": {"file": "records.jsonl.gz", "sha256": sha(blob), "righe": len(records)}}
    (root / "manifest.json").write_text(json.dumps(meta))
    return records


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
                          "domanda": rows[-1]["domanda"], "sha256": sha(data)})
            variants.append({"variante": v, "istanza_sha256": f"ist-{j}-{v}", "png": {"sha256": sha(data)}})
        coppie.append({"insieme": "sviluppo", "coppia": f"pilota-{j}", "varianti": variants})
    coppie.append({"insieme": "riservato", "varianti": [{"istanza_sha256": "ist-ris", "png": {"sha256": "png-ris"}}]})
    coppie.append({"insieme": "addestramento", "varianti": "non letto"})
    (ins / "coppie.jsonl").write_text("".join(json.dumps(r) + "\n" for r in coppie))
    (ins / "valutazione/sviluppo/ingressi.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with tarfile.open(ins / "valutazione/sviluppo/immagini.tar", "w") as tar:
        for n, d in imgs.items():
            prep.provenance.add_member(tar, n, d, mtime=prep.TAR_MTIME)
    (key / "sviluppo/chiave.jsonl").write_text("".join(json.dumps(r) + "\n" for r in krows))
    manifest_pilota(ins, key)
    return ins, key, imgs


def manifest_pilota(ins: Path, key: Path):
    files = [{"file": n, "sha256": sha((ins / n).read_bytes())}
             for n in ("coppie.jsonl", *f1_dati.file_pacchetto("pilota-sviluppo"))]
    rel = "sviluppo/chiave.jsonl"
    chiavi = [{"file": rel, "sha256": sha((key / rel).read_bytes())}]
    (ins / "manifest.json").write_text(json.dumps({"file": files, "file_chiave": chiavi}))


def test_prepara(tmp: Path):
    recs = fake_manifest(tmp)
    ins, key, imgs = fake_pilota(tmp)
    args = argparse.Namespace(manifest=tmp, insiemi=ins, chiave_pilota=key, out=tmp / "f1out", chiave=tmp / "f1key",
                              campione_addestramento=2, campione_sviluppo=1)
    path = key / "sviluppo/chiave.jsonl"
    originale = path.read_bytes()
    path.write_bytes(originale.replace(b'"first"', b'"third"', 1))
    check("rifiutata la sola risposta alterata nella chiave del pilota", raises(lambda: prep.cmd_prepara(args)))
    path.write_bytes(originale)
    manifest = ins / "manifest.json"
    registrato = manifest.read_bytes()
    manifest.write_text(json.dumps({**json.loads(registrato), "file_chiave": []}))
    check("rifiutata la chiave del pilota non registrata", raises(lambda: prep.cmd_prepara(args)))
    manifest.write_bytes(registrato)
    rc = prep.cmd_prepara(args)
    m = json.loads((tmp / "f1out/manifest.json").read_text())
    check("preparazione: esito conforme", rc == 0 and m["esito"] == "conforme", m["problemi"])
    check("provenienza: impronta della chiave di sviluppo verificata",
          m["ingressi"]["chiave_pilota_sviluppo_sha256"] == sha(originale))
    scenes, counts = f1_dati.scene_selezione(tmp / "f1out/selezione.jsonl")
    train = {r["record"]: r for r in recs if r["split"] == "train" and r["stato"] == "ammesso"}
    check("train: solo record ammessi, una scena per gruppo e conteggi per compito del manifest",
          {s["scena"] for s in scenes} == set(train) and counts["gruppi"] == counts["scene"] == m["conteggi"]["train"]["scene"]
          and counts["per_compito"] == {t: v["domande"] for t, v in m["conteggi"]["train"]["per_compito"].items()})

    def conforme(s):
        r = train[s["scena"]]
        q = {"type": s["compito"].split("/")[1], "q": s["domanda"], "answer": s["risposta"], "options": s["opzioni"]}
        return (s["record_id"] == r["record_id"] and s["gruppo"] == r["gruppo"]
                and s["compito"] in f1_mix.compiti_candidati(r) and s["indice"] == f1_mix.indice_domanda(r, s["compito"])
                and r["qa"][s["indice"]] == {"tipo": q["type"], "sha256": mf.qa_digest(mf.Digests(), q)})

    check("selezione: record, gruppo, compito ammesso e domanda all'indice del manifest", all(map(conforme, scenes)))
    bad = tmp / "bad.jsonl"
    bad.write_text(json.dumps({**scenes[0], "compito": "function/exists"}) + "\n")
    check("selezione: compito escluso rifiutato", raises(lambda: f1_dati.scene_selezione(bad)))
    bad.write_text((json.dumps(scenes[0]) + "\n") * 2)
    check("selezione: scena ripetuta rifiutata", raises(lambda: f1_dati.scene_selezione(bad)))
    check("preparazione: PNG nel tar con gli sha256", len(dati.carica_png(tmp / "f1out/png/addestramento.tar", scenes)) == len(scenes))
    names = ["selezione.jsonl", "png/addestramento.tar"] + [f for p in m["pacchetti"] for f in f1_dati.file_pacchetto(p)]
    check("preparazione: sha256 dei file nel manifest", len(f1_dati.verifica_file(args.out, names)["file"]) == 10)
    chiave = args.chiave / "f1-sviluppo/chiave.jsonl"
    dati_chiave = chiave.read_bytes()
    chiave.write_bytes(dati_chiave + b" ")
    check("chiave di proiettore-1 alterata", raises(lambda: continuazione.verifica_proiettore(args.out, args.chiave)))
    chiave.write_bytes(dati_chiave)
    verificati = continuazione.verifica_proiettore(args.out, args.chiave)
    check("proiettore-1 conforme accettato", set(verificati["file"]) == set(names))
    manifest = args.out / "manifest.json"
    registrato = manifest.read_bytes()
    manifest.write_text(json.dumps({**m, "esito": "non conforme"}))
    check("proiettore-1 non conforme con digest intatti rifiutato",
          raises(lambda: continuazione.verifica_proiettore(args.out, args.chiave)))
    manifest.write_bytes(registrato)
    packs = {n: prep.leggi_pacchetto(n, args.out, (args.chiave / n / "chiave.jsonl").read_bytes()) for n in m["pacchetti"]}
    for nome, (rows, keys, images) in packs.items():
        check(f"{nome}: ingressi ciechi in ordine, domande e PNG verificati contro le chiavi",
              len(rows) == len(keys) == len(images) == m["pacchetti"][nome]["immagini"] > 0
              and all(set(r) == {"id", "immagine", "domanda"} for r in rows))
    sw_rows, sw_key, shown = packs["pilota-sviluppo-scambiate"]
    other = {"a": "b", "b": "a"}
    ok_sw = (sw_rows == dati.leggi_jsonl(ins / "valutazione/sviluppo/ingressi.jsonl")
             and all(shown[r["immagine"]] == imgs[f"immagini/P{r['id'][1]}{other[r['id'][2]]}.png"] for r in sw_rows)
             and all(k["risposta_immagine_mostrata"] != k["risposta"] for k in sw_key))
    check("immagini scambiate: stessi ID e domande, immagine dell'altra variante, risposta mostrata nella chiave", ok_sw)
    dev_key = packs["f1-sviluppo"][1]
    camp_key = packs["f1-sviluppo-campione"][1]
    check("sviluppo: tutte e sole le scene di dev", {k["scena"] for k in dev_key} == {r["record"] for r in recs if r["split"] == "dev"})
    check("campione di sviluppo: sottoinsieme con gli stessi ID", {k["id"] for k in camp_key} < {k["id"] for k in dev_key}
          and max(Counter(k["compito"] for k in camp_key).values()) == 1)
    check("chiave dello sviluppo con istanza_in_train (vero, falso o nullo per famiglia senza istanza)",
          all("istanza_in_train" in k for k in dev_key)
          and {k["istanza_in_train"] for k in dev_key if k["famiglia"] in ("polygon", "shapes")} <= {None})
    ingressi = (tmp / "f1out/valutazione/f1-sviluppo/ingressi.jsonl").read_text()
    check("pacchetti senza risposte né scene negli ingressi", not any(k["scena"] in ingressi for k in dev_key))
    path = args.chiave / "f1-sviluppo/chiave.jsonl"
    for label, altered in (("ordine", dev_key[::-1]), ("domanda", [{**dev_key[0], "domanda": "?"}, *dev_key[1:]]),
                           ("digest", [{**dev_key[0], "sha256": "errato"}, *dev_key[1:]])):
        path.write_text("".join(json.dumps(k) + "\n" for k in altered))
        check(f"pacchetto rifiutato dopo modifica di {label} nella chiave",
              raises(lambda: prep.leggi_pacchetto("f1-sviluppo", args.out, path.read_bytes())))
    # Togli una chiave e aggiorna il digest: la sola verifica dei byte non basta.
    keys = tmp / "keys/train.txt"
    original = keys.read_text()
    keys.write_text("".join(original.splitlines(keepends=True)[1:]))
    meta = json.loads((tmp / "manifest.json").read_text())
    meta["derivati"]["keys/train.txt"]["sha256"] = sha(keys.read_bytes())
    (tmp / "manifest.json").write_text(json.dumps(meta))
    args.out, args.chiave = tmp / "out2", tmp / "key2"
    check("scena assente da keys/train.txt con sha256 aggiornato rifiutata", prep.cmd_prepara(args) == 1
          and json.loads((args.out / "manifest.json").read_text())["problemi"] == ["scene di train assenti da keys/train.txt"])
    keys.write_text(original)
    meta["derivati"]["keys/train.txt"]["sha256"] = sha(keys.read_bytes())
    (tmp / "manifest.json").write_text(json.dumps(meta))
    coppie = dati.leggi_jsonl(ins / "coppie.jsonl")
    coppie[0]["varianti"][0]["istanza_sha256"] = pilota1.instance_digest(synth.make_spec("synth-0000000", "coord", 4))
    coppie[3]["varianti"][0]["png"]["sha256"] = sha(png(20))
    (ins / "coppie.jsonl").write_text("".join(json.dumps(r) + "\n" for r in coppie))
    manifest_pilota(ins, key)
    args.out, args.chiave = tmp / "out3", tmp / "key3"
    rc = prep.cmd_prepara(args)
    sep = json.loads((args.out / "manifest.json").read_text())["controlli"]["separazione"]
    check("rilevate istanza di sviluppo in train e immagine riservata in dev",
          rc == 1 and sep["istanze train ∩ pilota sviluppo"] == sep["png dev ∩ pilota riservato"] == 1)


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
    check("scambiate: esiti per ID (domanda originale, immagine mostrata) = (0, 1) per ogni ID",
          sorted(s["_per_id"]) == sorted(k["id"] for k in sw) and set(s["_per_id"].values()) == {(0, 1)})


if __name__ == "__main__":
    test_mix()
    test_correttore()
    with tempfile.TemporaryDirectory() as d:
        test_prepara(Path(d))
    test_punteggio()
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
