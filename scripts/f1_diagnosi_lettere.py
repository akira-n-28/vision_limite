#!/usr/bin/env python3
"""Diagnosi delle coppie con le lettere scambiate sul checkpoint AdamW della continuazione F1 (job 31981, passo 500):
il modello ha imparato le lettere sugli esempi di training? (docs/SCHEDA_PILOTA_1.md §13).

`prepara --dati C --run R --out D --chiave DK`:
- **Selezione** di 90 coppie di training intere fra le 600 di `lettere-addestramento.jsonl`, prima di qualunque
  predizione: 30 pair_lr, 30 pair_ud, 30 quadrant, con la stessa distribuzione delle celle dello sviluppo delle
  lettere (dal campo `lettere.bilanciamento` del manifest dei dati, non dalla chiave): metà left e metà right per la
  variante a di pair_lr, metà above e metà below per pair_ud, le 12 transizioni di quadrant con 2 o 3 coppie come nello
  sviluppo. Dentro ogni cella, le coppie con lo sha256 più basso di SEME + coppia.
- **Uso nel run:** entrambe le immagini di ogni coppia compaiono in `consumati.tsv` del run, esattamente una volta; il
  run è quello completato (esito conforme e completo).
- **Pacchetto** `D/addestramento-90/` con ID opachi (limite_vl.cieco, varianti separate): ingressi.jsonl con soli ID,
  immagine e domanda, immagini.tar coi byte originali del tar di training; `D/manifest.json` conforme con gli sha256,
  che `scripts/pilota1_addestramento.py predici --pacchetto` richiede. La chiave sta in `DK/addestramento-90/`.
  Domande e risposte sono quelle delle righe di training di `selezione.jsonl`.

`tabella --pred-addestramento P --chiave-addestramento K --pred-sviluppo P --chiave-sviluppo K [--contesto NOME=FILE]
--out DIR`: tabella train/sviluppo per compito (immagini e coppie corrette coi denominatori, coppie in cui la risposta
cambia con lo scambio delle lettere, distribuzione delle risposte e non interpretabili, matrice gold → risposta), dopo
aver controllato che gli ID delle predizioni coincidano con la chiave. `--contesto` aggiunge altre predizioni sullo
sviluppo (stessa chiave), solo descrittive.

Solo in un job SLURM; il riservato non si apre.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import secrets
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from limite_vl import cieco, f1_correttore, f1_dati, provenance  # noqa: E402
from limite_vl import pilota1_confronto as cf  # noqa: E402

SEME = "f1-diagnosi-lettere-1"
PACCHETTO = "addestramento-90"
TAR_MTIME = 1764460800
COMPITI = ("pair_lr", "pair_ud", "quadrant")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def leggi(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def tar_add(tar, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size, info.mtime, info.mode, info.uid, info.gid, info.uname, info.gname = len(payload), TAR_MTIME, 0o644, 0, 0, "", ""
    tar.addfile(info, io.BytesIO(payload))


# ---------------------------------------------------------------- selezione

def celle_sviluppo(manifest: dict) -> dict[str, Counter]:
    """compito -> Counter(cella) delle coppie di sviluppo delle lettere, dal manifest dei dati."""
    b = manifest["lettere"]["bilanciamento"]
    return {t: Counter(b[f"sviluppo/{t}"]["celle"]) for t in COMPITI}


def seleziona(coppie: list[dict], obiettivo: dict[str, Counter], seme: str = SEME) -> list[dict]:
    """Coppie intere: per compito e cella, le prime k in ordine di sha256(seme/coppia). Errore se una cella non basta."""
    per_cella: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for p in coppie:
        per_cella[(p["compito"], "/".join(p["cella"]))].append(p)
    out = []
    for t in COMPITI:
        for cella, k in sorted(obiettivo[t].items()):
            pool = sorted(per_cella[(t, cella)], key=lambda p: sha(f"{seme}/{p['coppia']}".encode()))
            if len(pool) < k:
                raise ValueError(f"{t} {cella}: {len(pool)} coppie di training, ne servono {k}")
            out += pool[:k]
    return out


def uso_nel_run(scelte: list[dict], consumati: Path) -> dict:
    """Per ogni coppia scelta, i passi in cui le due immagini sono state consumate (devono esserci una volta ciascuna)."""
    righe = [x.split("\t") for x in consumati.read_text(encoding="utf-8").splitlines()[1:] if x]
    passi: dict[str, list[int]] = defaultdict(list)
    for a, b in righe:
        passi[b].append(int(a))
    problemi, uso = [], {}
    for p in scelte:
        for v in p["varianti"]:
            q = passi.get(v["scena"], [])
            if len(q) != 1:
                problemi.append(f"{v['scena']}: consumata {len(q)} volte")
            uso[v["scena"]] = q[0] if len(q) == 1 else None
    return {"scene": len(uso), "consumate_una_volta": sum(x is not None for x in uso.values()), "problemi": problemi,
            "passo_per_scena": uso, "passo_min": min((x for x in uso.values() if x is not None), default=None),
            "passo_max": max((x for x in uso.values() if x is not None), default=None)}


def cmd_prepara(args) -> int:
    t0 = time.time()
    provenance.refuse_existing(args.out, args.chiave)
    if args.chiave.resolve().is_relative_to(args.out.resolve()):
        sys.exit("--chiave deve stare fuori da --out")
    problems: list[str] = []
    ident = f1_dati.verifica_file(args.dati, ["lettere-addestramento.jsonl", "png/addestramento.tar", "selezione.jsonl"])
    manifest = json.loads((args.dati / "manifest.json").read_text(encoding="utf-8"))
    coppie = leggi(args.dati / "lettere-addestramento.jsonl")
    if len(coppie) != 600 or any(p["insieme"] != "addestramento" for p in coppie):
        problems.append(f"lettere-addestramento.jsonl: {len(coppie)} coppie o insieme diverso da addestramento")
    obiettivo = celle_sviluppo(manifest)
    scelte = seleziona(coppie, obiettivo)
    # righe di training del mix per le scene scelte
    sel = {r["scena"]: r for r in leggi(args.dati / "selezione.jsonl") if r["origine"] == "lettere-1"}
    for p in scelte:
        for v in p["varianti"]:
            r = sel.get(v["scena"])
            if r is None or (r["domanda"], r["risposta"], r["sha256"]) != (v["domanda"], v["risposta"], v["png"]["sha256"]):
                problems.append(f"{v['scena']}: riga di training diversa dalla coppia")
    # uso nel run
    sys.path.insert(0, str(ROOT / "scripts"))
    import f1_continuazione_punteggio as fcp  # noqa: E402

    tentativo = fcp.esito_completato(args.run)
    if not tentativo["valido"]:
        problems.append(f"{args.run}: nessun tentativo completato valido")
    uso = uso_nel_run(scelte, args.run / "consumati.tsv")
    problems += uso["problemi"]
    # immagini dal tar di training
    want = {v["png"]["membro"]: v for p in scelte for v in p["varianti"]}
    pngs: dict[str, bytes] = {}
    with tarfile.open(args.dati / "png/addestramento.tar") as tar:
        for m in tar:
            if m.name in want:
                data = tar.extractfile(m).read()
                if sha(data) != want[m.name]["png"]["sha256"]:
                    problems.append(f"{m.name}: sha256 diverso")
                pngs[want[m.name]["scena"]] = data
    if len(pngs) != 180:
        problems.append(f"{len(pngs)} immagini lette su 180")
    # pacchetto cieco
    items, extra = [], {}
    for p in scelte:
        for v in p["varianti"]:
            items.append({"scena": v["scena"], "coppia": p["coppia"], "compito": p["compito_f1"], "variante": v["variante"],
                          "risposta": v["risposta"], "domanda": v["domanda"], "sorgente": f"png/addestramento.tar:{v['png']['membro']}",
                          "sha256": v["png"]["sha256"]})
            extra[v["scena"]] = {"opzioni": list(p["opzioni"]), "compito_lettere": p["compito"], "cella": p["cella"],
                                 "lettere": p["lettere"], "passo_consumato": uso["passo_per_scena"][v["scena"]]}
    seed = secrets.randbits(64)
    visible, key = cieco.blind(items, seed, min_gap=1)
    root, kroot = args.out / PACCHETTO, args.chiave / PACCHETTO
    root.mkdir(parents=True)
    kroot.mkdir(parents=True)
    cieco.write_model_inputs(root, visible)
    with tarfile.open(root / "immagini.tar", "w") as tar:
        for k in key:
            tar_add(tar, k["immagine"], pngs[k["scena"]])
    with open(kroot / "chiave.jsonl", "x", encoding="utf-8") as fh:
        for k in key:
            fh.write(json.dumps({**k, **extra[k["scena"]]}, ensure_ascii=False) + "\n")
    provenance.write_new_json(kroot / "seme.json", {"pacchetto": PACCHETTO, "seme": seed, "min_gap": 1, "regola": "limite_vl.cieco.blind"})
    text = (root / "ingressi.jsonl").read_text(encoding="utf-8")
    vis = leggi(root / "ingressi.jsonl")
    segreti = {p["coppia"] for p in scelte} | {v["scena"] for p in scelte for v in p["varianti"]}
    if any(set(v) != set(cieco.VISIBLE_FIELDS) for v in vis) or any(s in text for s in segreti) \
            or any(w in text.lower() for w in cieco.FORBIDDEN_WORDS):
        problems.append("ingressi con campi o identificativi della chiave")
    with tarfile.open(root / "immagini.tar") as tar:
        members = {m.name: tar.extractfile(m).read() for m in tar.getmembers()}
    if any(sha(members[v["immagine"]]) != k["sha256"] or set(cieco.png_chunks(members[v["immagine"]])) & cieco.TEXT_CHUNKS
           for v, k in zip(vis, key)):
        problems.append("immagini del pacchetto diverse dagli originali o con metadati")
    conteggi = {t: {"coppie": sum(p["compito"] == t for p in scelte),
                    "celle": dict(sorted(Counter("/".join(p["cella"]) for p in scelte if p["compito"] == t).items())),
                    "celle_sviluppo": dict(sorted(obiettivo[t].items()))} for t in COMPITI}
    if any(c["celle"] != c["celle_sviluppo"] or c["coppie"] != 30 for c in conteggi.values()):
        problems.append(f"selezione diversa dall'obiettivo: {conteggi}")
    manifest_out = {
        "job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT),
        "scopo": "diagnosi delle lettere: 90 coppie di training per l'inferenza del checkpoint AdamW del job 31981",
        "seme_selezione": SEME, "ingressi": {"dati": ident, "run": str(args.run), "tentativo": tentativo["scelto"]},
        "selezione": {"coppie": [p["coppia"] for p in scelte], "per_compito": conteggi}, "uso_nel_run": {k: v for k, v in uso.items() if k != "passo_per_scena"},
        "pacchetti": {PACCHETTO: {n: provenance.sha256_file(root / n) for n in ("ingressi.jsonl", "immagini.tar")}},
        "esito": "conforme" if not problems else "non conforme", "problemi": problems[:50], "durata_s": round(time.time() - t0, 1)}
    provenance.write_new_json(args.out / "manifest.json", manifest_out)
    print(json.dumps({"per_compito": conteggi, "uso": {k: v for k, v in uso.items() if k not in ("passo_per_scena",)}}, ensure_ascii=False))
    print(f"ESITO: {manifest_out['esito']}; problemi {problems[:5] or 'nessuno'} -> {args.out}", flush=True)
    return 0 if not problems else 1


# ---------------------------------------------------------------- tabella

def completezza(preds: list[dict], attesi: set[str]) -> dict:
    ids = [p["id"] for p in preds]
    dup = sorted(i for i, n in Counter(ids).items() if n > 1)
    return {"righe": len(ids), "duplicati": len(dup), "mancanti": len(attesi - set(ids)), "inattesi": len(set(ids) - attesi),
            "completa": not dup and set(ids) == attesi}


def analizza(chiave: list[dict], preds: list[dict]) -> dict:
    """Per compito: immagini e coppie corrette, coppie in cui la risposta cambia fra le due varianti, distribuzione delle
    risposte ed esiti, matrice gold -> risposta interpretata."""
    texts = {p["id"]: p["testo"] for p in preds}
    per: dict[str, dict] = {}
    for t in COMPITI:
        rows = [k for k in chiave if k["compito"] == f"coord/{t}"]
        valutati = {}
        for k in rows:
            r = f1_correttore.valuta(k["compito"], texts.get(k["id"]), k["risposta"], k["opzioni"])
            valutati[k["id"]] = {**r, "gold": k["risposta"], "coppia": k["coppia"], "variante": k["variante"]}
        by_pair: dict[str, dict[str, dict]] = defaultdict(dict)
        for v in valutati.values():
            by_pair[v["coppia"]][v["variante"]] = v
        n_img, n_pair = len(valutati), len(by_pair)
        corr_img = sum(v["esito"] == "corretto" for v in valutati.values())
        corr_pair = sum(all(x["esito"] == "corretto" for x in d.values()) and len(d) == 2 for d in by_pair.values())
        cambia = sum(len(d) == 2 and d["a"]["valore"] is not None and d["b"]["valore"] is not None
                     and d["a"]["valore"] != d["b"]["valore"] for d in by_pair.values())
        confusione: dict[str, Counter] = defaultdict(Counter)
        for v in valutati.values():
            confusione[v["gold"]][str(v["valore"]) if v["valore"] is not None else "non interpretabile"] += 1
        per[t] = {
            "immagini": {"corrette": corr_img, "di": n_img, "ic95": list(cf.wilson(corr_img, n_img))},
            "coppie": {"corrette": corr_pair, "di": n_pair, "ic95": list(cf.wilson(corr_pair, n_pair))},
            "coppie_con_risposta_che_cambia": {"n": cambia, "di": n_pair},
            "risposte": dict(Counter(str(v["valore"]) if v["valore"] is not None else "non interpretabile"
                                     for v in valutati.values()).most_common()),
            "esiti": dict(Counter(v["esito"] for v in valutati.values())),
            "confusione_gold_risposta": {g: dict(c) for g, c in sorted(confusione.items())}}
        if t == "pair_lr":
            per[t]["right_con_gold_left"] = confusione["left"].get("right", 0)
            per[t]["left_con_gold_right"] = confusione["right"].get("left", 0)
            per[t]["gold_left"] = sum(confusione["left"].values())
            per[t]["gold_right"] = sum(confusione["right"].values())
    return per


def tabella_md(res: dict) -> str:
    lines = ["# Diagnosi delle lettere: checkpoint AdamW del job 31981 (passo 500)", "",
             "Coppie di training (90, scelte prima dell'inferenza, viste una volta nel run) e coppie di sviluppo (90).", "",
             "| Compito | Insieme | Immagini corrette | Coppie corrette | Coppie con risposta che cambia | Risposte | Non interpretabili |",
             "| --- | --- | ---: | ---: | ---: | --- | ---: |"]
    for t in COMPITI:
        for nome in ("addestramento", "sviluppo"):
            a = res["insiemi"][nome][t]
            lines.append(f"| {t} | {nome} | {a['immagini']['corrette']}/{a['immagini']['di']} | {a['coppie']['corrette']}/{a['coppie']['di']} | "
                         f"{a['coppie_con_risposta_che_cambia']['n']}/{a['coppie_con_risposta_che_cambia']['di']} | "
                         + ", ".join(f"{k} {v}" for k, v in a["risposte"].items()) + f" | {a['esiti'].get('non interpretabile', 0)} |")
    lines += ["", "**pair_lr, risposte opposte al gold:**", ""]
    for nome in ("addestramento", "sviluppo"):
        a = res["insiemi"][nome]["pair_lr"]
        lines.append(f"- {nome}: `right` con gold `left` {a['right_con_gold_left']}/{a['gold_left']}; `left` con gold `right` "
                     f"{a['left_con_gold_right']}/{a['gold_right']}")
    lines += ["", "**Matrici gold → risposta:**", ""]
    for nome in ("addestramento", "sviluppo"):
        for t in COMPITI:
            lines.append(f"- {nome} {t}: " + "; ".join(f"{g} → {dict(c)}" for g, c in res["insiemi"][nome][t]["confusione_gold_risposta"].items()))
    if res.get("contesto"):
        lines += ["", "**Contesto, solo sviluppo:**", ""]
        for nome, per in res["contesto"].items():
            lines.append(f"- {nome}: " + "; ".join(f"{t} coppie {per[t]['coppie']['corrette']}/{per[t]['coppie']['di']}, risposte "
                                                  + ", ".join(f"{k} {v}" for k, v in per[t]["risposte"].items()) for t in COMPITI))
    return "\n".join(lines) + "\n"


def cmd_tabella(args) -> int:
    sets = {"addestramento": (args.pred_addestramento, args.chiave_addestramento), "sviluppo": (args.pred_sviluppo, args.chiave_sviluppo)}
    res: dict = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT), "insiemi": {}, "completezza": {},
                 "file": {n: {"predizioni": str(p), "sha256": provenance.sha256_file(p), "chiave_sha256": provenance.sha256_file(k)}
                          for n, (p, k) in sets.items()}}
    ok = True
    for nome, (p, k) in sets.items():
        preds, key = leggi(p), leggi(k)
        res["completezza"][nome] = completezza(preds, {x["id"] for x in key})
        ok = ok and res["completezza"][nome]["completa"]
        res["insiemi"][nome] = analizza(key, preds)
    key_dev = leggi(args.chiave_sviluppo)
    for spec in args.contesto or []:
        nome, path = spec.split("=", 1)
        preds = leggi(Path(path))
        c = completezza(preds, {x["id"] for x in key_dev})
        res.setdefault("contesto", {})[nome] = analizza(key_dev, preds)
        res["completezza"][f"contesto {nome}"] = c
        ok = ok and c["completa"]
    res["esito"] = "conforme" if ok else "non conforme"
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    provenance.write_new_json(args.out / "tabella.json", res)
    (args.out / "TABELLA.md").write_text(tabella_md(res), encoding="utf-8")
    print(tabella_md(res), flush=True)
    print(f"ESITO: {res['esito']} -> {args.out}", flush=True)
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepara")
    p.add_argument("--dati", type=Path, required=True, help="data/f1/continuazione-1")
    p.add_argument("--run", type=Path, required=True, help="outputs/f1-continuazione-1/adamw")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chiave", type=Path, required=True)
    t = sub.add_parser("tabella")
    t.add_argument("--pred-addestramento", type=Path, required=True)
    t.add_argument("--chiave-addestramento", type=Path, required=True)
    t.add_argument("--pred-sviluppo", type=Path, required=True)
    t.add_argument("--chiave-sviluppo", type=Path, required=True)
    t.add_argument("--contesto", action="append", help="NOME=FILE di altre predizioni sullo sviluppo")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--senza-slurm", action="store_true", help="solo per i test")
    p.add_argument("--senza-slurm", action="store_true", help="solo per i test")
    args = ap.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID") and not args.senza_slurm:
        sys.exit("f1_diagnosi_lettere.py va eseguito in un job SLURM")
    return cmd_prepara(args) if args.cmd == "prepara" else cmd_tabella(args)


if __name__ == "__main__":
    sys.exit(main())
