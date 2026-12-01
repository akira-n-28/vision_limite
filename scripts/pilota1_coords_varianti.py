#!/usr/bin/env python3
"""Esperimento di sola inferenza sulle coordinate del pilota 1 (docs/SCHEDA_PILOTA_1.md §10.3): perché SigLIP2 sbaglia
`coords`? Si confrontano tre condizioni sulle stesse 300 immagini di sviluppo (150 coppie) e lo stesso checkpoint
(run 31912, passo 675): originale, punto nominato evidenziato da un anello, numeri delle tacche ingranditi
(limite_vl.pilota1_varianti).

Sottocomandi (CPU, in un job):
- `prepara --insiemi D --chiave K --out OUT`: per ogni immagine `coords` dello sviluppo ridisegna la scena dalla
  specifica di coppie.jsonl e controlla che l'originale sia uguale byte per byte al PNG degli insiemi e del pacchetto di
  valutazione. Poi:
  - disegna l'anello e i numeri ingranditi per ogni fattore candidato; il fattore si sceglie con la regola fissata in
    `pilota1_varianti.scegli_fattore`, prima di qualunque inferenza, e si registra nel manifest;
  - verifica layout, pixel, anello e lettura delle coordinate dal disegno;
  - scrive tre pacchetti con gli stessi ID opachi e le stesse domande, `OUT/<condizione>/ingressi.jsonl` e
    `immagini.tar`, che non contengono risposte;
  - in `OUT/manifest.json` registra la corrispondenza ID, scena, coppia, domanda e risposta attesa con lo sha256 di ogni
    immagine nelle tre condizioni, i controlli e la scelta del fattore; in `OUT/affiancamento.png` le tre versioni di
    una stessa scena, alla scala 1:1.
  Esce con 1 se un controllo bloccante fallisce. Le immagini con un anello che raggiunge un altro oggetto o ricopre
  pixel già disegnati, o con numeri ingranditi troppo vicini ad altri oggetti (pilota1_varianti), si segnalano per
  variante, senza bloccare.
- `analisi --chiave K --manifest OUT/manifest.json --predizioni COND=FILE ... [--riferimento PUNTEGGI]
  [--controllo FILE] --out DIR`: con --riferimento, gli esiti e i valori dell'originale devono coincidere con quelli del
  punteggio già calcolato (job 31915); con --controllo, i testi generati di nuovo dal checkpoint su alcune immagini
  originali col percorso `predici --pacchetto` si confrontano con quelli dell'originale (stesso percorso delle varianti
  contro modello in memoria a fine run). Per condizione x corretta,
  y corretta, entrambi i segni corretti, coordinate esatte (su 300), coppie esatte (su 150), coppie con la stessa
  risposta e coppie che riproducono lo spostamento del punto (su 150). Confronta ogni variante con l'originale sugli
  stessi ID:
  - guadagni e peggioramenti;
  - differenza della quota di immagini esatte con intervallo al 95% che tiene insieme le due immagini di ogni coppia
    (differenze per coppia, t con 149 gradi di libertà) e test dei segni esatto sulle coppie;
  - differenza delle coppie esatte con l'intervallo di Newcombe;
  - sensibilità senza le coppie segnalate per quella variante.
  Scrive `analisi.json` e `TABELLA.md`.
- `descrivi --insiemi D --chiave K --esiti COND=FILE ... --out DIR` (analisi descrittiva decisa dopo i risultati, non
  registrata prima): per condizione e per R, risposte uguali alle coordinate di un altro punto della scena, con una
  linea di base a permutazione fra immagini con lo stesso R; R della specifica contro la regola R = (5, 6, 8)[j % 3].
  Scrive `descrittive.json` e `DESCRITTIVE.md`.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from limite_vl import pilota1_correttore as corr  # noqa: E402
from limite_vl import pilota1_confronto as cf  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402
from limite_vl import pilota1_varianti as pv  # noqa: E402
from limite_vl import provenance  # noqa: E402

TAR_MTIME = 1764460800
FILE_INSIEMI = ("coppie.jsonl", "png/sviluppo.tar", "valutazione/sviluppo/ingressi.jsonl",
                "valutazione/sviluppo/immagini.tar")


def t975(df: int) -> float:
    """Quantile 0,975 della t di Student con df gradi di libertà: bisezione sulla funzione di ripartizione, integrata
    con Simpson dalla densità (1,976013 per df = 149; 12,7062 per df = 1)."""
    if df < 1:
        raise ValueError("servono almeno due coppie")
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)

    def area(x: float, n: int = 4000) -> float:  # P(0 < T < x)
        h = x / n
        f = [c * (1 + (i * h) ** 2 / df) ** (-(df + 1) / 2) for i in range(n + 1)]
        return h / 3 * (f[0] + f[-1] + 4 * sum(f[1:-1:2]) + 2 * sum(f[2:-1:2]))

    lo, hi = 1.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if area(mid) < 0.475 else (lo, mid)
    return (lo + hi) / 2


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tar_add(tar, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size, info.mtime, info.mode, info.uid, info.gid, info.uname, info.gname = len(data), TAR_MTIME, 0o644, 0, 0, "", ""
    tar.addfile(info, io.BytesIO(data))


def verifica_file(insiemi: Path) -> dict:
    manifest = json.loads((insiemi / "manifest.json").read_text())
    recorded = {f["file"]: f["sha256"] for f in manifest["file"]}
    out = {}
    for name in FILE_INSIEMI:
        digest = provenance.sha256_file(insiemi / name)
        if recorded.get(name) != digest:
            raise ValueError(f"{name}: sha256 diverso dal manifest degli insiemi")
        out[name] = digest
    return out


def leggi_scene(insiemi: Path, chiave: Path, attese: tuple[int, int] = (300, 150)) -> list[dict]:
    """Le immagini coords dello sviluppo nell'ordine degli ingressi: ID, scena, coppia, variante, domanda, risposta,
    specifica e byte del PNG (dagli insiemi e dal pacchetto di valutazione)."""
    key = {k["id"]: k for k in dati.leggi_jsonl(chiave) if k["compito"] == "coords"}
    specs = {}
    with open(insiemi / "coppie.jsonl", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row["insieme"] != "sviluppo" or row["compito"] != "coords":
                continue
            for v in row["varianti"]:
                specs[v["scena"]] = (row, v)
    rows = [r for r in dati.ingressi_valutazione(insiemi / "valutazione/sviluppo/ingressi.jsonl") if r["id"] in key]
    eval_png = dati.immagini_tar(insiemi / "valutazione/sviluppo/immagini.tar", {r["immagine"] for r in rows})
    members = {specs[key[r["id"]]["scena"]][1]["png"]["membro"] for r in rows}
    with tarfile.open(insiemi / "png/sviluppo.tar") as tar:
        set_png = {m.name: tar.extractfile(m).read() for m in tar if m.name in members}
    out = []
    for r in rows:
        k = key[r["id"]]
        row, v = specs[k["scena"]]
        if r["domanda"] != k["domanda"] or v["domanda"] != k["domanda"] or v["risposta"] != k["risposta"]:
            raise ValueError(f"{r['id']}: domanda o risposta diverse fra ingressi, chiave e coppie.jsonl")
        out.append({"id": r["id"], "scena": k["scena"], "coppia": k["coppia"], "variante": k["variante"],
                    "domanda": k["domanda"], "risposta": k["risposta"], "spec": v["spec"], "sha256_chiave": k["sha256"],
                    "png_insiemi": set_png[v["png"]["membro"]], "png_valutazione": eval_png[r["immagine"]]})
    pairs = Counter(s["coppia"] for s in out)
    if len(out) != attese[0] or len(pairs) != attese[1] or set(pairs.values()) != {2}:
        raise ValueError(f"attese {attese[0]} immagini in {attese[1]} coppie, trovate {len(out)} in {len(pairs)}")
    return out


def cmd_prepara(args) -> int:
    from PIL import Image

    t0 = time.time()
    provenance.refuse_existing(args.out)
    files = verifica_file(args.insiemi)
    scenes = leggi_scene(args.insiemi, args.chiave, getattr(args, "attese", (300, 150)))  # i test ne usano meno
    problems: list[str] = []
    renders, esami = {}, {f: [] for f in pv.FATTORI_CANDIDATI}
    for s in scenes:
        label = pv.etichetta(s["domanda"])
        o_png, o_lay = pv.disegna(s["spec"], "originale")
        if not (o_png == s["png_insiemi"] == s["png_valutazione"] and sha(o_png) == s["sha256_chiave"]):
            problems.append(f"{s['id']}: originale ridisegnato diverso dal PNG degli insiemi o della valutazione")
        e_png, e_lay = pv.disegna(s["spec"], "evidenziato", label=label)
        num = {}
        for f in pv.FATTORI_CANDIDATI:
            n_png, n_lay = pv.disegna(s["spec"], "numeri", fattore=f)
            esami[f].append(pv.esame_fattore(o_lay, n_lay))
            num[f] = (n_png, n_lay)
        renders[s["id"]] = {"label": label, "o": (o_png, o_lay), "e": (e_png, e_lay), "n": num}
    fattore, scelta = pv.scegli_fattore(esami)
    flagged = {"numeri": sorted(s["id"] for s, e in zip(scenes, esami[fattore]) if not e["pulito"] or e["con_vicinanza"]),
               "evidenziato": []}
    checks: dict[str, list] = {k: [] for k in ("layout_evidenziato", "pixel_evidenziato", "anello_visibilita",
                                               "layout_numeri", "pixel_numeri", "lettura_originale", "lettura_numeri",
                                               "dimensioni")}
    per_id = []
    out_png = {c: {} for c in pv.CONDIZIONI}
    for s, e_f in zip(scenes, esami[fattore]):
        r = renders[s["id"]]
        label, (o_png, o_lay), (e_png, e_lay) = r["label"], r["o"], r["e"]
        n_png, n_lay = r["n"][fattore]
        ring = [it for it in e_lay["items"] if it["gid"] == "evidenza"]
        if pv.confronta_layout(o_lay, e_lay, lambda g: g == "evidenza") or len(ring) != 1:
            checks["layout_evidenziato"].append(s["id"])
        if ring and pv.pixel_fuori_zona(o_png, e_png, [ring[0]["bbox"]])["fuori"]:
            checks["pixel_evidenziato"].append(s["id"])
        an = {**pv.esame_anello(e_lay, label), "pixel_coperti": pv.pixel_coperti(o_png, e_png),
              "pixel": pv.esame_pixel_anello(s["spec"], label, o_png, e_png)}
        if not an["pixel"]["visibili"]:
            checks["anello_visibilita"].append(s["id"])
        if not an["altri_liberi"] or an["pixel_coperti"]:
            flagged["evidenziato"].append(s["id"])
        if pv.confronta_layout(o_lay, n_lay, lambda g: g.startswith("tick_label:")):
            checks["layout_numeri"].append(s["id"])
        zone = [it["bbox"] for it in o_lay["items"] + n_lay["items"] if it["gid"].startswith("tick_label:")]
        if pv.pixel_fuori_zona(o_png, n_png, zone)["fuori"]:
            checks["pixel_numeri"].append(s["id"])
        gold = corr.valore_atteso("coords", s["risposta"])
        ro, rn = pv.lettura(o_lay, label), pv.lettura(n_lay, label)
        if (ro[0], ro[1]) != gold:
            checks["lettura_originale"].append(s["id"])
        if (rn[0], rn[1]) != gold:
            checks["lettura_numeri"].append(s["id"])
        sizes = {Image.open(io.BytesIO(b)).size for b in (o_png, e_png, n_png)}
        if len(sizes) != 1:
            checks["dimensioni"].append(s["id"])
        out_png["originale"][s["id"]], out_png["evidenziato"][s["id"]], out_png["numeri"][s["id"]] = o_png, e_png, n_png
        per_id.append({"id": s["id"], "scena": s["scena"], "coppia": s["coppia"], "variante": s["variante"],
                       "domanda": s["domanda"], "risposta": s["risposta"], "punto": label,
                       "sha256": {c: sha(out_png[c][s["id"]]) for c in pv.CONDIZIONI},
                       "anello": an, "conflitti_numeri": e_f,
                       "segnalata": {c: s["id"] in flagged[c] for c in ("evidenziato", "numeri")}})
    for name, bad in checks.items():
        if bad:
            problems.append(f"controllo {name}: {len(bad)} immagini, per esempio {bad[:3]}")
    args.out.mkdir(parents=True)
    pkg_files = {}
    for c in pv.CONDIZIONI:
        d = args.out / c
        d.mkdir()
        with open(d / "ingressi.jsonl", "x", encoding="utf-8") as fh:
            for s in scenes:
                fh.write(json.dumps({"id": s["id"], "immagine": f"immagini/{s['id']}.png", "domanda": s["domanda"]},
                                    ensure_ascii=False) + "\n")
        with tarfile.open(d / "immagini.tar", "w") as tar:
            for s in scenes:
                tar_add(tar, f"immagini/{s['id']}.png", out_png[c][s["id"]])
        pkg_files[c] = {n: provenance.sha256_file(d / n) for n in ("ingressi.jsonl", "immagini.tar")}
    problems += rileggi(args.out, scenes, per_id)
    example = sorted(scenes, key=lambda s: (s["coppia"], s["variante"]))[0]
    affiancamento(args.out / "affiancamento.png", [out_png[c][example["id"]] for c in pv.CONDIZIONI],
                  ["originale", "punto evidenziato", f"numeri ×{fattore:g}"])
    manifest = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT),
                "scopo": "varianti diagnostiche delle immagini coords dello sviluppo (sola inferenza)",
                "insiemi": files, "chiave": {"file": str(args.chiave), "sha256": provenance.sha256_file(args.chiave)},
                "condizioni": list(pv.CONDIZIONI), "anello": pv.ANELLO,
                "numeri": {"fattore": fattore, "scelta": scelta, "spazio_em": pv.SPAZIO_EM},
                "segnalate": {c: {"immagini": v, "coppie": sorted({s["coppia"] for s in scenes if s["id"] in v})}
                              for c, v in flagged.items()},
                "controlli": {k: {"falliti": len(v), "esempi": v[:10]} for k, v in checks.items()},
                "pacchetti": pkg_files, "affiancamento": {"id": example["id"], "scena": example["scena"]},
                "per_id": per_id, "esito": "conforme" if not problems else "non conforme", "problemi": problems,
                "durata_s": round(time.time() - t0, 1)}
    provenance.write_new_json(args.out / "manifest.json", manifest)
    print(f"fattore dei numeri: {fattore} ({scelta['per_fattore']}); immagini segnalate "
          f"{ {c: len(v) for c, v in flagged.items()} }", flush=True)
    for k, v in checks.items():
        print(f"{'ok  ' if not v else 'NO  '}{k}: {len(v)} immagini fallite", flush=True)
    print(f"ESITO: {manifest['esito']}; problemi {problems or 'nessuno'} -> {args.out}", flush=True)
    return 0 if not problems else 1


def rileggi(out: Path, scenes: list[dict], per_id: list[dict]) -> list[str]:
    """I tre pacchetti riletti dal disco: stessi ID nello stesso ordine e stesse domande, un PNG per ID con lo sha256
    del manifest; domanda e risposta attesa uguali alla chiave."""
    problems = []
    want = [(s["id"], s["domanda"]) for s in scenes]
    for c in pv.CONDIZIONI:
        rows = dati.ingressi_valutazione(out / c / "ingressi.jsonl")
        if [(r["id"], r["domanda"]) for r in rows] != want:
            problems.append(f"{c}: ID o domande diversi dalla chiave")
            continue
        images = dati.immagini_tar(out / c / "immagini.tar", {r["immagine"] for r in rows})
        with tarfile.open(out / c / "immagini.tar") as tar:
            n_members = len(tar.getmembers())
        bad = [p["id"] for r, p in zip(rows, per_id) if r["id"] != p["id"] or sha(images[r["immagine"]]) != p["sha256"][c]]
        if bad or n_members != len(rows):
            problems.append(f"{c}: {len(bad)} immagini con sha256 diverso, {n_members} membri per {len(rows)} righe")
    return problems


def affiancamento(path: Path, pngs: list[bytes], titles: list[str]) -> None:
    from PIL import Image, ImageDraw

    ims = [Image.open(io.BytesIO(b)).convert("RGB") for b in pngs]
    w, h = ims[0].size
    gap, top = 16, 28
    out = Image.new("RGB", (len(ims) * w + (len(ims) - 1) * gap, h + top), "white")
    draw = ImageDraw.Draw(out)
    for i, (im, t) in enumerate(zip(ims, titles)):
        x = i * (w + gap)
        out.paste(im, (x, top))
        draw.text((x + 4, 6), t, fill=(0, 0, 0))
        draw.rectangle([x, top, x + w - 1, top + h - 1], outline=(180, 180, 180))
    out.save(path)


# ---------------------------------------------------------------- analisi

def segno(v: int) -> int:
    return (v > 0) - (v < 0)


def misure_immagine(testo: str, gold: str) -> dict:
    r = corr.valuta("coords", testo, gold)
    g, v = r["atteso"], r["valore"]
    return {"esito": r["esito"], "motivo": r["motivo"], "valore": list(v) if v else None,
            "x": bool(v) and v[0] == g[0], "y": bool(v) and v[1] == g[1],
            "segni": bool(v) and segno(v[0]) == segno(g[0]) and segno(v[1]) == segno(g[1]),
            "esatta": r["esito"] == "corretto"}


def misure_condizione(per_id: list[dict], preds: dict[str, dict]) -> dict:
    rows = []
    for k in per_id:
        p = preds[k["id"]]
        rows.append({**k, **misure_immagine(p["testo"], k["risposta"]), "testo": p["testo"], "eos": p.get("eos")})
    by_pair: dict[str, dict] = {}
    for r in rows:
        by_pair.setdefault(r["coppia"], {})[r["variante"]] = r
    pairs = {}
    for c, v in by_pair.items():
        a, b = v["a"], v["b"]
        ga, gb = corr.valore_atteso("coords", a["risposta"]), corr.valore_atteso("coords", b["risposta"])
        both = a["valore"] is not None and b["valore"] is not None
        pairs[c] = {"esatta": a["esatta"] and b["esatta"],
                    "ripete": both and a["valore"] == b["valore"],
                    "spostamento": both and [b["valore"][0] - a["valore"][0], b["valore"][1] - a["valore"][1]]
                    == [gb[0] - ga[0], gb[1] - ga[1]],
                    "esatte_immagini": int(a["esatta"]) + int(b["esatta"])}
    n_img = {m: sum(r[m] for r in rows) for m in ("x", "y", "segni", "esatta")}
    n_pair = {m: sum(p[m] for p in pairs.values()) for m in ("esatta", "ripete", "spostamento")}
    return {"immagini": len(rows), "coppie": len(pairs), "conteggi_immagini": n_img, "conteggi_coppie": n_pair,
            "non_interpretabili": sum(r["esito"] == "non interpretabile" for r in rows),
            "senza_eos": sum(r["eos"] is False for r in rows), "per_id": rows, "per_coppia": pairs}


def confronto(base: dict, var: dict, coppie: list[str]) -> dict:
    """Variante contro originale sulle coppie date: guadagni e peggioramenti, differenza della quota di immagini esatte
    con intervallo per coppie (t a n-1 gradi di libertà), test dei segni esatto, differenza delle coppie esatte
    (Newcombe)."""
    n = len(coppie)
    ids = {r["id"]: r for r in base["per_id"] if r["coppia"] in coppie}
    vids = {r["id"]: r for r in var["per_id"] if r["coppia"] in coppie}
    out = {"coppie": n, "immagini": len(ids)}
    for m in ("x", "y", "segni", "esatta"):
        out[f"{m}_guadagni"] = sum(vids[i][m] and not ids[i][m] for i in ids)
        out[f"{m}_peggioramenti"] = sum(ids[i][m] and not vids[i][m] for i in ids)
    for m in ("esatta", "ripete", "spostamento"):
        out[f"coppie_{m}_guadagni"] = sum(var["per_coppia"][c][m] and not base["per_coppia"][c][m] for c in coppie)
        out[f"coppie_{m}_peggioramenti"] = sum(base["per_coppia"][c][m] and not var["per_coppia"][c][m] for c in coppie)
    d = [var["per_coppia"][c]["esatte_immagini"] - base["per_coppia"][c]["esatte_immagini"] for c in coppie]
    mean = sum(d) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1)) if n > 1 else 0.0
    est = mean / 2
    half = t975(n - 1) * sd / math.sqrt(n) / 2 if n > 1 else None
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    out["immagini_esatte"] = {"base": sum(ids[i]["esatta"] for i in ids), "variante": sum(vids[i]["esatta"] for i in ids),
                              "differenza": est, "ic95": [est - half, est + half] if half is not None else None,
                              "metodo": "differenze per coppia (0-2 immagini esatte), media / 2, t con n-1 gradi di libertà",
                              "coppie_migliorate": pos, "coppie_peggiorate": neg,
                              "test_segni_p": cf.mcnemar_esatto(pos, neg)}
    out["coppie_esatte"] = cf.differenza_appaiata([int(var["per_coppia"][c]["esatta"]) for c in coppie],
                                                  [int(base["per_coppia"][c]["esatta"]) for c in coppie])
    return out


def cmd_analisi(args) -> int:
    man = json.loads(args.manifest.read_text())
    if man["esito"] != "conforme":
        sys.exit(f"{args.manifest}: preparazione non conforme")
    per_id = [{k: v for k, v in r.items() if k in ("id", "scena", "coppia", "variante", "domanda", "risposta", "punto")}
              for r in man["per_id"]]
    key = {k["id"]: k for k in dati.leggi_jsonl(args.chiave)}
    bad = [r["id"] for r in per_id if key[r["id"]]["risposta"] != r["risposta"] or key[r["id"]]["scena"] != r["scena"]]
    if bad:
        sys.exit(f"manifest e chiave non concordano: {bad[:5]}")
    want = {r["id"] for r in per_id}
    conds, checks = {}, {}
    for spec in args.predizioni:
        name, path = spec.split("=", 1)
        rows = dati.leggi_jsonl(Path(path))
        ids = [p["id"] for p in rows if p["id"] in want]
        checks[name] = {"file": path, "sha256": provenance.sha256_file(path), "righe": len(rows),
                        "id_coords": len(ids), "unici": len(set(ids)) == len(ids), "completi": set(ids) == want}
        if not (checks[name]["unici"] and checks[name]["completi"]):
            sys.exit(f"{name}: ID mancanti o ripetuti fra le immagini coords")
        conds[name] = misure_condizione(per_id, {p["id"]: p for p in rows if p["id"] in want})
    coppie = sorted({r["coppia"] for r in per_id})
    riferimento = confronta_riferimento(args.riferimento, conds["originale"]) if args.riferimento else None
    res = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT),
           "manifest": {"file": str(args.manifest), "sha256": provenance.sha256_file(args.manifest)},
           "predizioni": checks, "fattore_numeri": man["numeri"]["fattore"],
           "condizioni": {k: {kk: vv for kk, vv in v.items() if kk not in ("per_id", "per_coppia")} for k, v in conds.items()},
           "riferimento_originale": riferimento, "controllo_percorso": controllo(args.controllo, conds["originale"]),
           "segnalate": man["segnalate"],
           "confronti": {}, "sensibilita_senza_coppie_segnalate": {}}
    for name in conds:
        if name == "originale":
            continue
        res["confronti"][name] = confronto(conds["originale"], conds[name], coppie)
        clean = sorted(set(coppie) - set(man["segnalate"][name]["coppie"]))
        if len(clean) < len(coppie):
            res["sensibilita_senza_coppie_segnalate"][name] = confronto(conds["originale"], conds[name], clean)
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    provenance.write_new_json(args.out / "analisi.json", res)
    for name, c in conds.items():
        with open(args.out / f"esiti-{name}.jsonl", "x", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in c["per_id"])
    (args.out / "TABELLA.md").write_text(tabella(res), encoding="utf-8")
    print(tabella(res), flush=True)
    if riferimento and not riferimento["coincide"]:
        print(f"ERRORE: l'originale non riproduce il punteggio di riferimento: {riferimento}", flush=True)
        return 1
    return 0


def controllo(path: Path | None, originale: dict) -> dict | None:
    """Testi rigenerati col percorso delle varianti su immagini originali, contro i testi dell'originale."""
    if path is None:
        return None
    rows = dati.leggi_jsonl(path)
    ref = {r["id"]: r["testo"] for r in originale["per_id"]}
    diff = [{"id": r["id"], "nuovo": r["testo"], "originale": ref.get(r["id"])} for r in rows if ref.get(r["id"]) != r["testo"]]
    return {"file": str(path), "sha256": provenance.sha256_file(path), "id": len(rows), "identici": len(rows) - len(diff),
            "diversi": diff}


def confronta_riferimento(path: Path, originale: dict) -> dict:
    """Esiti e valori dell'originale contro il per_id del punteggio di riferimento (coords)."""
    ref = {r["id"]: r for r in json.loads(Path(path).read_text())["per_id"] if r["compito"] == "coords"}
    rows = {r["id"]: r for r in originale["per_id"]}
    diff = [i for i in rows if i not in ref or ref[i]["esito"] != rows[i]["esito"]
            or (ref[i].get("valore") or None) != rows[i]["valore"]]
    return {"file": str(path), "sha256": provenance.sha256_file(path), "id": len(ref),
            "stessi_id": set(ref) == set(rows), "diversi": diff[:10], "n_diversi": len(diff),
            "coincide": set(ref) == set(rows) and not diff}


def tabella(res: dict) -> str:
    def pct(k, n):
        return f"{k}/{n} ({100 * k / n:.1f}%)"

    ctrl = res.get("controllo_percorso")
    lines = ["# Coordinate: originale, punto evidenziato, numeri ingranditi (sviluppo, SigLIP2 passo 675)", "",
             f"Numeri ingranditi del fattore {res['fattore_numeri']:g}."
             + (f" Controllo del percorso: {ctrl['identici']}/{ctrl['id']} testi rigenerati identici all'originale."
                if ctrl else ""), "",
             "| Condizione | x corretta | y corretta | Entrambi i segni | Coordinate esatte | Coppie esatte | Coppie con la stessa risposta | Coppie con lo spostamento giusto |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, c in res["condizioni"].items():
        ci, cp, n, m = c["conteggi_immagini"], c["conteggi_coppie"], c["immagini"], c["coppie"]
        lines.append(f"| {name} | {pct(ci['x'], n)} | {pct(ci['y'], n)} | {pct(ci['segni'], n)} | {pct(ci['esatta'], n)} | "
                     f"{pct(cp['esatta'], m)} | {pct(cp['ripete'], m)} | {pct(cp['spostamento'], m)} |")
    lines += ["", "| Variante − originale | Immagini esatte: differenza, punti [IC95] | Guadagni / peggioramenti (immagini esatte) | Test dei segni sulle coppie, p | Coppie esatte: differenza, punti [IC95] | x: guadagni / peggioramenti | y | Segni | Stessa risposta | Spostamento giusto |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    rows = [(name, c, "tutte le coppie") for name, c in res["confronti"].items()]
    rows += [(name, c, "senza le coppie segnalate") for name, c in res["sensibilita_senza_coppie_segnalate"].items()]
    for name, c, title in rows:
        title = f"{title}: {c['coppie']}"
        ie, ce = c["immagini_esatte"], c["coppie_esatte"]
        ci = f"[{100 * ie['ic95'][0]:+.1f}; {100 * ie['ic95'][1]:+.1f}]" if ie["ic95"] else "[n.d.]"
        lines.append(f"| {name} ({title}) | {100 * ie['differenza']:+.1f} {ci} | "
                     f"{c['esatta_guadagni']} / {c['esatta_peggioramenti']} | {ie['test_segni_p']:.3f} | "
                     f"{100 * ce['differenza']:+.1f} [{100 * ce['ic95'][0]:+.1f}; {100 * ce['ic95'][1]:+.1f}] | "
                     f"{c['x_guadagni']} / {c['x_peggioramenti']} | {c['y_guadagni']} / {c['y_peggioramenti']} | "
                     f"{c['segni_guadagni']} / {c['segni_peggioramenti']} | "
                     f"{c['coppie_ripete_guadagni']} / {c['coppie_ripete_peggioramenti']} | "
                     f"{c['coppie_spostamento_guadagni']} / {c['coppie_spostamento_peggioramenti']} |")
    return "\n".join(lines) + "\n"


def altri_punti(scene: dict, valore) -> bool:
    return valore is not None and any((p["x"], p["y"]) == tuple(valore) for p in scene["punti"] if p["label"] != scene["punto"])


def cmd_descrivi(args) -> int:
    import random

    scenes = leggi_scene(args.insiemi, args.chiave, getattr(args, "attese", (300, 150)))
    info = {s["id"]: {"R": s["spec"]["R"], "punto": pv.etichetta(s["domanda"]), "coppia": s["coppia"],
                      "punti": [{"label": p["label"], "x": p["x"], "y": p["y"]} for p in s["spec"]["points"]]}
            for s in scenes}
    regola = sum(v["R"] == pilota1_radii()[int(v["coppia"].rsplit("-", 1)[1]) % 3] for v in info.values())
    res = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT),
           "nota": "analisi descrittiva decisa dopo i risultati dell'analisi registrata",
           "R_regola_j_mod_3": {"coincide": regola, "immagini": len(info)},
           "punti_per_scena": dict(sorted(Counter(len(v["punti"]) for v in info.values()).items())), "condizioni": {}}
    rng = random.Random(0)
    by_r = {}
    for i, v in info.items():
        by_r.setdefault(v["R"], []).append(i)
    for spec in args.esiti:
        name, path = spec.split("=", 1)
        rows = {r["id"]: r for r in dati.leggi_jsonl(Path(path))}
        out = {"file": path, "sha256": provenance.sha256_file(path), "per_R": {}}
        for R, ids in sorted(by_r.items()):
            hit = sum(altri_punti(info[i], rows[i]["valore"]) for i in ids)
            perm = []
            for _ in range(args.permutazioni):
                sh = ids[:]
                rng.shuffle(sh)
                perm.append(sum(altri_punti(info[j], rows[i]["valore"]) for i, j in zip(ids, sh)))
            out["per_R"][str(R)] = {"immagini": len(ids), "esatte": sum(rows[i]["esatta"] for i in ids),
                                    "segni": sum(rows[i]["segni"] for i in ids), "altro_punto": hit,
                                    "altro_punto_permutazioni_media": sum(perm) / len(perm),
                                    "altro_punto_permutazioni_p": (1 + sum(x >= hit for x in perm)) / (1 + len(perm))}
        tot = {k: sum(v[k] for v in out["per_R"].values()) for k in ("immagini", "esatte", "segni", "altro_punto")}
        tot["altro_punto_permutazioni_media"] = sum(v["altro_punto_permutazioni_media"] for v in out["per_R"].values())
        out["totale"] = tot
        res["condizioni"][name] = out
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    provenance.write_new_json(args.out / "descrittive.json", res)
    lines = ["# Coordinate: analisi descrittiva per R (decisa dopo i risultati)", "",
             f"R della specifica uguale alla regola (5, 6, 8)[j % 3] in {regola}/{len(info)} immagini; punti per scena "
             f"{res['punti_per_scena']}.", "",
             "| Condizione | R | Immagini | Esatte | Segni giusti | Coordinate di un altro punto | Attese per caso (permutazioni) | p |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, c in res["condizioni"].items():
        for R, v in c["per_R"].items():
            lines.append(f"| {name} | {R} | {v['immagini']} | {v['esatte']} | {v['segni']} | {v['altro_punto']} | "
                         f"{v['altro_punto_permutazioni_media']:.1f} | {v['altro_punto_permutazioni_p']:.3f} |")
        t = c["totale"]
        lines.append(f"| {name} | tutti | {t['immagini']} | {t['esatte']} | {t['segni']} | {t['altro_punto']} | "
                     f"{t['altro_punto_permutazioni_media']:.1f} | |")
    (args.out / "DESCRITTIVE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return 0


def pilota1_radii() -> tuple[int, ...]:
    from limite_vl import pilota1

    return pilota1.COORD_RADII


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepara")
    a.add_argument("--insiemi", type=Path, required=True)
    a.add_argument("--chiave", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("analisi")
    b.add_argument("--chiave", type=Path, required=True)
    b.add_argument("--manifest", type=Path, required=True)
    b.add_argument("--predizioni", action="append", required=True, help="COND=FILE")
    b.add_argument("--riferimento", type=Path, help="punteggio dell'originale già calcolato (per_id)")
    b.add_argument("--controllo", type=Path, help="predizioni rigenerate su alcune immagini originali (predici --pacchetto)")
    c = sub.add_parser("descrivi")
    c.add_argument("--insiemi", type=Path, required=True)
    c.add_argument("--chiave", type=Path, required=True)
    c.add_argument("--esiti", action="append", required=True, help="COND=esiti-<cond>.jsonl dell'analisi")
    c.add_argument("--permutazioni", type=int, default=2000)
    c.add_argument("--out", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("pilota1_coords_varianti.py va eseguito in un job SLURM")
    if "riservato" in str(args.chiave):
        sys.exit("solo sviluppo: il riservato resta chiuso")
    return {"prepara": cmd_prepara, "analisi": cmd_analisi, "descrivi": cmd_descrivi}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
