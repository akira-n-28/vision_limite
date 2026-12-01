#!/usr/bin/env python3
"""Test delle varianti diagnostiche delle coordinate (limite_vl.pilota1_varianti, scripts/pilota1_coords_varianti.py)
e di `predici --pacchetto` (pacchetto_diagnostico):
- originale identico al renderer;
- anello solo attorno al punto nominato, layout e pixel invariati fuori dall'anello;
- numeri ingranditi col fattore, resto invariato, lettura delle coordinate uguale alla risposta;
- conflitti fra numeri e regola del fattore su riquadri costruiti a mano;
- metriche per immagine e per coppia, intervallo per coppie e quantile t;
- preparazione e analisi complete su un mini-insieme di due coppie, con predizioni finte e un punteggio di riferimento.
Su CPU, senza GPU né pesi."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from limite_vl import pilota1, synth  # noqa: E402
from limite_vl import pilota1_varianti as pv  # noqa: E402
import pilota1_coords_varianti as cv  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


def coppie_coords(n: int) -> list[tuple[str, dict]]:
    out, k = [], 0
    while len(out) < n:
        key = f"test-varianti-coords-{k:06d}"
        k += 1
        cand = next(pilota1.candidates("coords", key, 4), None)
        if cand:
            out.append((key, cand))
    return out


def test_disegno(cands):
    for key, cand in cands[:2]:
        spec, label = cand["a"], pv.etichetta(cand["q"])
        o_png, o_lay = pv.disegna(spec, "originale")
        check(f"{key}: originale = synth.render", o_png == synth.png_bytes(synth.render(spec)))
        e_png, e_lay = pv.disegna(spec, "evidenziato", label=label)
        ring = [it for it in e_lay["items"] if it["gid"] == "evidenza"]
        check(f"{key}: un solo anello", len(ring) == 1)
        cx, cy = pv.centro(e_lay, label)
        rx = (ring[0]["bbox"][0] + ring[0]["bbox"][2]) / 2, (ring[0]["bbox"][1] + ring[0]["bbox"][3]) / 2
        check(f"{key}: anello centrato sul punto nominato", abs(rx[0] - cx) < 0.6 and abs(rx[1] - cy) < 0.6, (rx, (cx, cy)))
        check(f"{key}: layout invariato salvo l'anello", pv.confronta_layout(o_lay, e_lay, lambda g: g == "evidenza") == [])
        px = pv.pixel_fuori_zona(o_png, e_png, [ring[0]["bbox"]])
        check(f"{key}: pixel cambiati solo nell'anello", px["diversi"] > 0 and px["fuori"] == 0, px)
        an = pv.esame_anello(e_lay, label)
        check(f"{key}: anello presente, distanze registrate", an["anello_presente"] and an["distanza_lettera_px"] > 0, an)
        ep = pv.esame_pixel_anello(spec, label, o_png, e_png)
        check(f"{key}: lettera e marcatore visibili ai pixel", ep["visibili"] and ep["pixel_lettera"] > 20
              and ep["pixel_marcatore"] > 20 and ep["pixel_anello"] > 50, ep)
        check(f"{key}: senza etichetta o fattore, errore",
              _raises(lambda: pv.disegna(spec, "evidenziato")) and _raises(lambda: pv.disegna(spec, "numeri")))
        f = 1.5
        n_png, n_lay = pv.disegna(spec, "numeri", fattore=f)
        check(f"{key}: layout invariato salvo i numeri",
              pv.confronta_layout(o_lay, n_lay, lambda g: g.startswith("tick_label:")) == [])
        zone = [it["bbox"] for it in o_lay["items"] + n_lay["items"] if it["gid"].startswith("tick_label:")]
        check(f"{key}: pixel cambiati solo nei numeri", pv.pixel_fuori_zona(o_png, n_png, zone)["fuori"] == 0)
        h = lambda lay: {it["gid"]: it["bbox"][3] - it["bbox"][1] for it in lay["items"] if it["gid"].startswith("tick_label:")}  # noqa: E731
        ho, hn = h(o_lay), h(n_lay)
        ratios = [hn[g] / ho[g] for g in ho]
        check(f"{key}: numeri {f}× più alti (stessi numeri)", set(ho) == set(hn) and all(abs(r - f) < 0.08 for r in ratios),
              (min(ratios), max(ratios)))
        centers = lambda lay: {it["gid"]: round((it["bbox"][0] + it["bbox"][2]) / 2) for it in lay["items"] if it["gid"].startswith("tick_label:x:")}  # noqa: E731
        co, cn = centers(o_lay), centers(n_lay)
        check(f"{key}: numeri dell'asse x ancora centrati sulla tacca", all(abs(co[g] - cn[g]) <= 1 for g in co))
        gold = tuple(int(v) for v in cand["answer_a"].strip("()").split(","))
        check(f"{key}: lettura dal disegno = risposta, originale e numeri",
              pv.lettura(o_lay, label)[:2] == gold == pv.lettura(n_lay, label)[:2])
        check(f"{key}: stesse dimensioni del PNG", o_lay["size"] == e_lay["size"] == n_lay["size"])


def test_pixel_anello():
    import numpy as np

    a = np.zeros((10, 10), dtype=bool)
    b = np.zeros((10, 10), dtype=bool)
    a[2, 2] = True
    b[3, 3] = True
    check("distanza fra maschere: pixel diagonali adiacenti", abs(pv.distanza_maschere(a, b) - 2 ** 0.5) < 1e-9)
    b[:] = False
    b[2, 4] = True
    check("distanza fra maschere: un pixel libero in mezzo", pv.distanza_maschere(a, b) == 2.0)
    check("distanza fra maschere vuote", pv.distanza_maschere(a, np.zeros((10, 10), dtype=bool)) is None)
    check("soglia del pixel pieno: metà dell'intensità", pv.SOGLIA_PIENO == 128 and pv.DISTANZA_MINIMA_PX == 2.0)
    # punto sul bordo destro (x = R): lettera a sinistra, il caso del job 31925
    k = 0
    while True:
        key = f"test-varianti-bordo-{k:06d}"
        k += 1
        cand = next(pilota1.candidates("coords", key, 4), None)
        if not cand:
            continue
        label = pv.etichetta(cand["q"])
        p = next(p for p in cand["a"]["points"] if p["label"] == label)
        if p["x"] >= cand["a"]["R"] - 0.5:
            break
    o_png, _ = pv.disegna(cand["a"], "originale")
    e_png, e_lay = pv.disegna(cand["a"], "evidenziato", label=label)
    ep = pv.esame_pixel_anello(cand["a"], label, o_png, e_png)
    check(f"{key}: punto sul bordo, lettera a sinistra visibile ai pixel", ep["visibili"] and pv.pixel_coperti(o_png, e_png) == 0,
          (ep, pv.esame_anello(e_lay, label)["distanza_lettera_px"]))


def _raises(fn) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


def _t(gid, bbox):
    return {"gid": gid, "kind": "text", "text": "x", "bbox": bbox}


def test_conflitti():
    # em = altezza / 1,164: riquadri alti 11,64 px -> em 10 px, spazio richiesto 3 px, fascia d'inchiostro y 2,64-9,93
    lay = {"size": [200, 200], "items": [
        _t("tick_label:x:-2", [10, 0, 30, 11.64]), _t("tick_label:x:-1", [32, 0, 52, 11.64]),  # 2 px < 3 px: stesso asse
        _t("tick_label:y:3", [100, 0, 120, 11.64]), _t("label:A", [119, 0, 130, 11.64]),  # si intersecano
        _t("tick_label:y:4", [100, 50, 120, 61.64]), _t("label:B", [121, 50, 130, 61.64]),  # 1 px: vicinanza
        _t("tick_label:y:5", [100, 100, 120, 111.64]), _t("label:C", [100, 110.5, 130, 122]),  # solo fuori dall'inchiostro
    ]}
    c = pv.conflitti_numeri(lay)
    check("conflitti: due numeri dello stesso asse troppo vicini", c["stesso_asse"] == {("tick_label:x:-1", "tick_label:x:-2")}, c)
    check("conflitti: numero che interseca una lettera", c["intersezione"] == {("label:A", "tick_label:y:3")}, c)
    check("conflitti: vicinanza senza intersezione", c["vicinanza"] == {("label:B", "tick_label:y:4")}, c)
    check("conflitti: riquadri sovrapposti fuori dalla fascia d'inchiostro non contano",
          not any("label:C" in p for v in c.values() for p in v))
    lay2 = {"size": [100, 100], "items": [_t("tick_label:x:1", [-2, 0, 10, 11.64])]}
    check("numeri fuori dall'immagine", pv.numeri_fuori(lay2) == ["tick_label:x:1"])
    base = {"size": [200, 200], "items": []}
    e = pv.esame_fattore(base, lay)
    check("esame: bloccante se stesso asse o intersezione", not e["pulito"] and e["con_vicinanza"], e)
    clean = {"pulito": True, "con_vicinanza": False}
    dirty = {"pulito": False, "con_vicinanza": False}
    f, info = pv.scegli_fattore({2.0: [clean, dirty], 1.75: [clean, clean], 1.5: [clean, clean], 1.25: [clean, clean]})
    check("fattore: il più grande senza conflitti bloccanti", f == 1.75 and info["pulito"], info)
    f, info = pv.scegli_fattore({2.0: [dirty], 1.75: [dirty], 1.5: [dirty], 1.25: [dirty]})
    check("fattore: senza candidati puliti, il più piccolo", f == 1.25 and not info["pulito"], info)


def test_metriche():
    check("t975: 149 gradi di libertà", abs(cv.t975(149) - 1.976013) < 1e-5 and abs(cv.t975(30) - 2.042272) < 1e-5)
    m = cv.misure_immagine("The coordinates are (3, -2).", "(3, -2)")
    check("immagine esatta", m["x"] and m["y"] and m["segni"] and m["esatta"], m)
    m = cv.misure_immagine("(2, -5)", "(3, -2)")
    check("immagine: segni giusti, valori sbagliati", not m["x"] and not m["y"] and m["segni"] and not m["esatta"], m)
    m = cv.misure_immagine("(3, 2)", "(3, -2)")
    check("immagine: x giusta, segno di y sbagliato", m["x"] and not m["y"] and not m["segni"], m)
    m = cv.misure_immagine("non so", "(3, -2)")
    check("immagine non interpretabile: niente di giusto", not (m["x"] or m["y"] or m["segni"]) and m["valore"] is None, m)
    per_id = [{"id": "A", "coppia": "c1", "variante": "a", "risposta": "(1, 2)"},
              {"id": "B", "coppia": "c1", "variante": "b", "risposta": "(2, 2)"},
              {"id": "C", "coppia": "c2", "variante": "a", "risposta": "(-1, 3)"},
              {"id": "D", "coppia": "c2", "variante": "b", "risposta": "(-1, 4)"}]
    preds = {"A": {"testo": "(3, 3)"}, "B": {"testo": "(4, 3)"}, "C": {"testo": "(-2, 2)"}, "D": {"testo": "(-2, 2)"}}
    c = cv.misure_condizione(per_id, preds)
    check("coppia: spostamento riprodotto senza valori esatti", c["per_coppia"]["c1"]["spostamento"]
          and not c["per_coppia"]["c1"]["ripete"] and not c["per_coppia"]["c1"]["esatta"], c["per_coppia"]["c1"])
    check("coppia: stessa risposta", c["per_coppia"]["c2"]["ripete"] and not c["per_coppia"]["c2"]["spostamento"])
    preds2 = {"A": {"testo": "(1, 2)"}, "B": {"testo": "(2, 2)"}, "C": {"testo": "(-1, 3)"}, "D": {"testo": "(-2, 2)"}}
    v = cv.misure_condizione(per_id, preds2)
    check("coppia esatta e conteggi", v["conteggi_coppie"]["esatta"] == 1 and v["conteggi_immagini"]["esatta"] == 3, v["conteggi_immagini"])


def test_intervallo():
    import random

    rng = random.Random(1)
    per_id, pb, pv_ = [], {}, {}
    for i in range(150):
        for var in "ab":
            iid = f"{i}{var}"
            per_id.append({"id": iid, "coppia": f"c{i:03d}", "variante": var, "risposta": f"({i % 7 - 3}, {i % 5 - 2 + (var == 'b')})"})
            gold = per_id[-1]["risposta"]
            pb[iid] = {"testo": gold if rng.random() < 0.1 else "(9, 9)"}
            pv_[iid] = {"testo": gold if rng.random() < 0.3 else "(9, 9)"}
    base, var = cv.misure_condizione(per_id, pb), cv.misure_condizione(per_id, pv_)
    coppie = sorted({r["coppia"] for r in per_id})
    c = cv.confronto(base, var, coppie)
    ie = c["immagini_esatte"]
    diff = (var["conteggi_immagini"]["esatta"] - base["conteggi_immagini"]["esatta"]) / 300
    check("intervallo per coppie: stima = differenza delle quote", abs(ie["differenza"] - diff) < 1e-12, ie)
    check("intervallo per coppie: contiene la stima, larghezza plausibile",
          ie["ic95"][0] < ie["differenza"] < ie["ic95"][1] and 0.05 < ie["ic95"][1] - ie["ic95"][0] < 0.25, ie["ic95"])
    check("guadagni - peggioramenti = differenza dei conteggi",
          c["esatta_guadagni"] - c["esatta_peggioramenti"] == var["conteggi_immagini"]["esatta"] - base["conteggi_immagini"]["esatta"])
    check("coppie esatte: Newcombe sulle 150 coppie", c["coppie_esatte"]["n"] == 150)


def _tar(path: Path, files: dict[str, bytes]) -> None:
    with tarfile.open(path, "w") as tar:
        for name, data in files.items():
            cv.tar_add(tar, name, data)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_completo(cands, d: Path):
    """Mini-insieme di due coppie coords nello stesso formato degli insiemi del job 31880; prepara e analisi."""
    ins, kdir = d / "insiemi", d / "chiave" / "sviluppo"
    (ins / "png").mkdir(parents=True)
    (ins / "valutazione/sviluppo").mkdir(parents=True)
    kdir.mkdir(parents=True)
    rows, set_png, eval_png, key, visible = [], {}, {}, [], []
    ids = iter(["Q7K2M", "B4N8P", "Z3X9C", "H6T1R"])
    order = []
    for j, (k, cand) in enumerate(cands[:2]):
        pair = f"pilota1-sviluppo2-coords-{j:04d}"
        rec = {"coppia": pair, "insieme": "sviluppo", "compito": "coords", "varianti": []}
        for name in "ab":
            spec = json.loads(json.dumps(cand[name]))  # come in coppie.jsonl
            png = synth.png_bytes(synth.render(spec))
            scene = f"{pair}-{name}"
            rec["varianti"].append({"variante": name, "scena": scene, "spec": spec, "domanda": cand["q"],
                                    "risposta": cand[f"answer_{name}"], "png": {"membro": f"{scene}.png"}})
            set_png[f"{scene}.png"] = png
            order.append((next(ids), scene, pair, name, cand["q"], cand[f"answer_{name}"], png))
        rows.append(rec)
    rows.append({"coppia": "x", "insieme": "sviluppo", "compito": "quadrant", "varianti": []})
    order = [order[i] for i in (2, 0, 3, 1)]  # ordine mescolato, come nei pacchetti
    for pos, (iid, scene, pair, name, q, ans, png) in enumerate(order, 1):
        img = f"immagini/{iid}.png"
        visible.append({"id": iid, "immagine": img, "domanda": q})
        eval_png[img] = png
        key.append({"id": iid, "posizione": pos, "immagine": img, "domanda": q, "scena": scene, "coppia": pair,
                    "compito": "coords", "variante": name, "risposta": ans, "sorgente": "", "sha256": hashlib.sha256(png).hexdigest()})
    (ins / "coppie.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    _tar(ins / "png/sviluppo.tar", set_png)
    (ins / "valutazione/sviluppo/ingressi.jsonl").write_text("".join(json.dumps(v) + "\n" for v in visible))
    _tar(ins / "valutazione/sviluppo/immagini.tar", eval_png)
    (kdir / "chiave.jsonl").write_text("".join(json.dumps(k) + "\n" for k in key))
    (ins / "manifest.json").write_text(json.dumps({"file": [{"file": f, "sha256": _sha(ins / f)} for f in cv.FILE_INSIEMI]}))
    out = d / "varianti"
    args = argparse.Namespace(insiemi=ins, chiave=kdir / "chiave.jsonl", out=out, attese=(4, 2))
    rc = cv.cmd_prepara(args)
    man = json.loads((out / "manifest.json").read_text())
    check("prepara: esito conforme", rc == 0 and man["esito"] == "conforme", man["problemi"])
    check("prepara: fattore fra i candidati e registrato con la regola",
          man["numeri"]["fattore"] in pv.FATTORI_CANDIDATI and man["numeri"]["scelta"]["regola"] == pv.REGOLA_FATTORE)
    check("prepara: tutti i controlli superati", all(v["falliti"] == 0 for v in man["controlli"].values()), man["controlli"])
    pk = {c: [json.loads(x) for x in (out / c / "ingressi.jsonl").read_text().splitlines()] for c in pv.CONDIZIONI}
    check("pacchetti: stessi ID e domande nello stesso ordine degli ingressi originali",
          all(pk[c] == [{"id": v["id"], "immagine": f"immagini/{v['id']}.png", "domanda": v["domanda"]} for v in visible]
              for c in pv.CONDIZIONI))
    check("pacchetti: nessuna risposta negli ingressi",
          not any(k["risposta"] in (out / c / "ingressi.jsonl").read_text() for k in key for c in pv.CONDIZIONI))
    with tarfile.open(out / "originale/immagini.tar") as tar:
        same = all(tar.extractfile(f"immagini/{k['id']}.png").read() == eval_png[k["immagine"]] for k in key)
    check("pacchetto originale: stessi byte del pacchetto di valutazione", same)
    check("affiancamento scritto", (out / "affiancamento.png").stat().st_size > 1000)
    check("prepara: cartella esistente rifiutata", _raises_any(lambda: cv.cmd_prepara(args)))

    import pilota1_addestramento as tr
    rows_e, images_e, info = tr.pacchetto_diagnostico(out / "evidenziato")
    check("predici --pacchetto: righe e immagini verificate col manifest",
          [r["id"] for r in rows_e] == [v["id"] for v in visible] and len(images_e) == 4 and info["condizione"] == "evidenziato")
    bad = json.loads((out / "manifest.json").read_text())
    bad["esito"] = "non conforme"
    alt = d / "alt"
    (alt / "evidenziato").mkdir(parents=True)
    for f in ("ingressi.jsonl", "immagini.tar"):
        (alt / "evidenziato" / f).write_bytes((out / "evidenziato" / f).read_bytes())
    (alt / "manifest.json").write_text(json.dumps(bad))
    check("predici --pacchetto: manifest non conforme rifiutato", _raises_any(lambda: tr.pacchetto_diagnostico(alt / "evidenziato")))

    gold = {k["id"]: k["risposta"] for k in key}
    preds = {}
    for c, wrong in (("originale", {"Q7K2M", "B4N8P", "Z3X9C"}), ("evidenziato", {"Q7K2M"}), ("numeri", set())):
        p = d / f"pred-{c}.jsonl"
        p.write_text("".join(json.dumps({"id": i, "testo": "(9, 9)" if i in wrong else gold[i], "eos": True,
                                         "token_generati": 8}) + "\n" for i in gold)
                     + json.dumps({"id": "ALTRO", "testo": "2", "eos": True, "token_generati": 1}) + "\n")
        preds[c] = p
    ref = d / "riferimento.json"
    ref.write_text(json.dumps({"per_id": [{"id": i, "compito": "coords", "esito": "errato" if i in {"Q7K2M", "B4N8P", "Z3X9C"} else "corretto",
                                           "valore": [9, 9] if i in {"Q7K2M", "B4N8P", "Z3X9C"} else list(json.loads(gold[i].replace("(", "[").replace(")", "]")))}
                                          for i in gold] + [{"id": "ALTRO", "compito": "quadrant", "esito": "corretto"}]}))
    ctrl = d / "controllo.jsonl"
    ctrl.write_text(json.dumps({"id": "Q7K2M", "testo": "(9, 9)", "eos": True, "token_generati": 8}) + "\n"
                    + json.dumps({"id": "H6T1R", "testo": "(0, 0)", "eos": True, "token_generati": 8}) + "\n")
    aargs = argparse.Namespace(chiave=kdir / "chiave.jsonl", manifest=out / "manifest.json", riferimento=ref,
                               predizioni=[f"{c}={p}" for c, p in preds.items()], out=d / "analisi", controllo=ctrl)
    rc = cv.cmd_analisi(aargs)
    res = json.loads((d / "analisi/analisi.json").read_text())
    check("analisi: originale uguale al riferimento", rc == 0 and res["riferimento_originale"]["coincide"], res["riferimento_originale"])
    cp = res["controllo_percorso"]
    check("analisi: controllo del percorso, testi identici e diversi", cp["id"] == 2 and cp["identici"] == 1
          and cp["diversi"][0]["id"] == "H6T1R", cp)
    ce = {c: v["conteggi_immagini"]["esatta"] for c, v in res["condizioni"].items()}
    check("analisi: immagini esatte per condizione", ce == {"originale": 1, "evidenziato": 3, "numeri": 4}, ce)
    ie = res["confronti"]["numeri"]["immagini_esatte"]
    check("analisi: guadagni e differenza dei numeri", res["confronti"]["numeri"]["esatta_guadagni"] == 3
          and abs(ie["differenza"] - 0.75) < 1e-12, ie)
    check("analisi: tabella con le tre condizioni", all(f"| {c} |" in (d / "analisi/TABELLA.md").read_text() for c in pv.CONDIZIONI))
    dargs = argparse.Namespace(insiemi=ins, chiave=kdir / "chiave.jsonl", attese=(4, 2), permutazioni=50,
                               esiti=[f"{c}={d / 'analisi' / f'esiti-{c}.jsonl'}" for c in pv.CONDIZIONI], out=d / "descrittive")
    rc = cv.cmd_descrivi(dargs)
    dres = json.loads((d / "descrittive/descrittive.json").read_text())
    tot = {c: v["totale"] for c, v in dres["condizioni"].items()}
    check("descrivi: totali per condizione coerenti con l'analisi", rc == 0 and tot["numeri"]["esatte"] == 4
          and tot["originale"]["esatte"] == 1 and all(v["immagini"] == 4 for v in tot.values()), tot)
    check("descrivi: le risposte esatte non contano come altro punto", tot["numeri"]["altro_punto"] == 0, tot["numeri"])
    ref.write_text(json.dumps({"per_id": [{"id": i, "compito": "coords", "esito": "corretto", "valore": None} for i in gold]}))
    aargs.out = d / "analisi2"
    check("analisi: riferimento diverso -> esito 1", cv.cmd_analisi(aargs) == 1)


def _raises_any(fn) -> bool:
    try:
        fn()
    except (Exception, SystemExit):
        return True
    return False


if __name__ == "__main__":
    cands = coppie_coords(3)
    test_disegno(cands)
    test_conflitti()
    test_pixel_anello()
    test_metriche()
    test_intervallo()
    with tempfile.TemporaryDirectory() as d:
        test_completo(cands, Path(d))
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
