#!/usr/bin/env python3
"""Preparazione del mix del primo run F1 (docs/SCHEDA_PILOTA_1.md §11; regole in limite_vl.f1_mix), in un job CPU.

`prepara --manifest M --insiemi D --chiave-pilota K --out F1 --chiave F1K`:
1. **Manifest.** `manifest.load` verifica record, gruppi e split. Si verificano anche i file derivati (keys/) contro
   manifest.json, la politica delle domande (function/exists escluso) e la presenza degli shard. Il filtro dei reader
   (`Manifest.admission`, tipo synth_qa) verifica gli sha256 degli shard su disco.
2. **Scene.** Record ammessi di train e di dev, uno per gruppo; una domanda per scena con `f1_mix.seleziona`.
3. **Lettura vera.** Gli shard si leggono con `data.iter_shard`, solo le chiavi ammesse dallo split (`allows`). Per ogni
   scena scelta:
   - byte di JSON e PNG uguali al manifest (`check`);
   - decisione del manifest allegata (`attach`);
   - pool delle domande uguale a quello registrato (digest dell'elenco, come data.synth_qa_sample);
   - compito ammesso e famiglia;
   - digest della domanda scelta uguale a quello del record.
4. **Separazione.**
   - Gruppi e chiavi di train disgiunti da dev e da test.
   - Istanze (pilota1.instance_digest, coordinate e funzioni) e PNG di train e di dev disgiunti da quelli dello
     sviluppo e del riservato del pilota. Dal riservato si leggono solo gli sha256 dell'istanza e del PNG, non le
     domande né le risposte.
   - Istanze di train contro quelle di dev, a titolo informativo: il manifest separa i gruppi per stato completo della
     scena (lettere e disegno compresi), non per geometria. La chiave dello sviluppo segna le scene con la geometria di
     una scena di train (`istanza_in_train`), così il punteggio riporta anche il sottoinsieme a geometria nuova.
5. **Uscite in F1**, cartella nuova:
   - `selezione.jsonl` e `png/addestramento.tar`;
   - pacchetti con ID opachi (limite_vl.cieco) in `valutazione/<pacchetto>/`: campione fisso di training
     (`--campione-addestramento` per compito), sviluppo completo e suo campione (`--campione-sviluppo` per compito,
     stessi ID), sviluppo del pilota con l'immagine dell'altra variante della coppia (`pilota-sviluppo-scambiate`, stessi
     ID e domande del pacchetto del pilota);
   - `manifest.json` con conteggi, controlli e sha256 dei file.
   Le chiavi vanno in F1K, cartella nuova separata.

Esce con 1 se un controllo bloccante fallisce. Solo in un job SLURM; il riservato del pilota resta chiuso.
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
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from limite_vl import cieco, data, f1_dati, f1_mix, pilota1, provenance  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402
from limite_vl import manifest as mf  # noqa: E402

TAR_MTIME = 1764460800
FAMIGLIE_PILOTA = ("coord", "function")  # pilota1.instance_digest le copre; le altre non sono nello sviluppo del pilota


def sha(data_: bytes) -> str:
    return hashlib.sha256(data_).hexdigest()


def record_ammessi(man, split: str) -> list[dict]:
    return [r for recs in man.by_shard.values() for r in recs.values() if r["split"] == split and r["stato"] == "ammesso"]


def png_size(payload: bytes) -> list[int]:
    from PIL import Image

    with Image.open(io.BytesIO(payload)) as im:
        return list(im.size)


def leggi_scelte(scelte: list[dict], records: dict[str, dict], adm, shards: list[Path], problems: list[str]) -> dict:
    """chiave -> riga completa (domanda, risposta, opzioni, PNG, istanza) per le scene scelte, dalla lettura vera."""
    want = {s["record"]: s for s in scelte}
    out: dict[str, dict] = {}
    for shard in shards:
        for key, files in data.iter_shard(shard):
            s = want.get(key)
            if s is None or not adm.allows(key):
                continue
            if key in out:
                problems.append(f"{key}: letto due volte")
                continue
            why = adm.check(key, files)
            if why:
                problems.append(f"{key}: {why}")
                continue
            files = adm.attach(key, files)
            adm_doc = data.admission_of(files)
            meta = json.loads(files["json"])
            pool = list(meta["qa"]) + ([meta["pair"]] if "pair" in meta else [])
            listed = mf.qa_list_sha256((q["type"], mf.qa_item_sha256(q, data.SYNTH_QA_FIELDS)) for q in pool)
            r = records[key]
            if not 0 <= s["indice"] < len(pool):
                problems.append(f"{key}: indice della domanda fuori dal pool")
                continue
            q = pool[s["indice"]]
            checks = {"pool": listed == adm_doc.get("qa_sha256"), "famiglia": adm_doc.get("famiglia") == meta.get("family") == r["famiglia"],
                      "compito_ammesso": s["compito"] in adm_doc["compiti_ammessi"],
                      "domanda": (len(pool) == len(r["qa"]) and r["qa"][s["indice"]]["sha256"] == mf.qa_digest(mf.Digests(), q)
                                  and f"{meta['family']}/{q['type']}" == s["compito"])}
            if not all(checks.values()):
                problems.append(f"{key}: controlli {sorted(k for k, v in checks.items() if not v)}")
                continue
            inst = pilota1.instance_digest(meta["spec"]) if meta["family"] in FAMIGLIE_PILOTA else None
            out[key] = {"scena": key, "record_id": r["record_id"], "gruppo": r["gruppo"], "famiglia": r["famiglia"],
                        "compito": s["compito"], "capacita": s["capacita"], "indice": s["indice"], "domanda": q["q"],
                        "risposta": q["answer"], "opzioni": list(q["options"]), "membro": f"{key}.png",
                        "sha256": sha(files["png"]), "dimensioni": png_size(files["png"]), "_png": files["png"],
                        "_istanza": inst}
    missing = sorted(set(want) - set(out))
    if missing:
        problems.append(f"{len(missing)} scene scelte non lette, per esempio {missing[:3]}")
    return out


def pilota_impronte(insiemi: Path) -> dict[str, dict[str, set[str]]]:
    """insieme -> {istanze, png}: sha256 delle istanze e dei PNG delle varianti di sviluppo e riservato (solo questi
    due campi)."""
    out = {s: {"istanze": set(), "png": set()} for s in ("sviluppo", "riservato")}
    with open(insiemi / "coppie.jsonl", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row["insieme"] not in out:
                continue
            for v in row["varianti"]:
                out[row["insieme"]]["istanze"].add(v["istanza_sha256"])
                out[row["insieme"]]["png"].add(v["png"]["sha256"])
    return out


def pacchetto_cieco(nome: str, rows: list[dict], out: Path, keydir: Path) -> dict:
    """Pacchetto con ID opachi e la sua chiave (cieco.blind), dalle righe lette (con il PNG in _png)."""
    items = [{"scena": r["scena"], "coppia": r["scena"], "compito": r["compito"], "variante": "a", "risposta": r["risposta"],
              "domanda": r["domanda"], "sorgente": f"{r['scena']}.png", "sha256": r["sha256"]} for r in rows]
    by_scene = {r["scena"]: r for r in rows}
    seed = secrets.randbits(64)
    visible, key = cieco.blind(items, seed, min_gap=0)
    root, kroot = out / "valutazione" / nome, keydir / nome
    root.mkdir(parents=True)
    kroot.mkdir(parents=True)
    cieco.write_model_inputs(root, visible)
    with tarfile.open(root / "immagini.tar", "w") as tar:
        for k in key:
            provenance.add_member(tar, k["immagine"], by_scene[k["scena"]]["_png"], mtime=TAR_MTIME)
    with open(kroot / "chiave.jsonl", "x", encoding="utf-8") as fh:
        for k in key:
            r = by_scene[k["scena"]]
            fh.write(json.dumps({**k, "capacita": r["capacita"], "famiglia": r["famiglia"], "opzioni": r["opzioni"],
                                 "gruppo": r["gruppo"], "istanza_in_train": r.get("_in_train")}, ensure_ascii=False) + "\n")
    provenance.write_new_json(kroot / "seme.json", {"pacchetto": nome, "seme": seed, "regola": "limite_vl.cieco.blind"})
    return {"immagini": len(key), "per_compito": dict(sorted(Counter(r["compito"] for r in rows).items()))}


def leggi_pacchetto(nome: str, out: Path, chiave: bytes):
    """Ingressi ciechi e PNG nell'ordine della chiave, anche per le immagini scambiate."""
    root = out / "valutazione" / nome
    rows = dati.ingressi_valutazione(root / "ingressi.jsonl")
    key = [json.loads(x) for x in chiave.decode("utf-8").splitlines() if x.strip()]
    if rows != [{f: k[f] for f in cieco.VISIBLE_FIELDS} for k in key]:
        raise ValueError(f"{nome}: ID, ordine, immagini o domande diversi dalla chiave")
    images = dati.immagini_tar(root / "immagini.tar", {r["immagine"] for r in rows})
    digest = "sha256_mostrata" if nome == "pilota-sviluppo-scambiate" else "sha256"
    for k in key:
        if sha(images[k["immagine"]]) != k[digest]:
            raise ValueError(f"{nome}: immagine di {k['id']} diversa dalla chiave")
    return rows, key, images


def sottopacchetto(nome: str, madre: str, scene: set[str], out: Path, keydir: Path) -> dict:
    """Pacchetto con un sottoinsieme delle righe di un altro, con gli stessi ID, immagini e chiave."""
    rows, key, images = leggi_pacchetto(madre, out, (keydir / madre / "chiave.jsonl").read_bytes())
    keep = [(r, k) for r, k in zip(rows, key) if k["scena"] in scene]
    root, kroot = out / "valutazione" / nome, keydir / nome
    root.mkdir(parents=True)
    kroot.mkdir(parents=True)
    cieco.write_model_inputs(root, [r for r, _ in keep])
    with tarfile.open(root / "immagini.tar", "w") as tar:
        for r, _ in keep:
            provenance.add_member(tar, r["immagine"], images[r["immagine"]], mtime=TAR_MTIME)
    with open(kroot / "chiave.jsonl", "x", encoding="utf-8") as fh:
        fh.writelines(json.dumps(k, ensure_ascii=False) + "\n" for _, k in keep)
    return {"immagini": len(keep), "madre": madre, "per_compito": dict(sorted(Counter(k["compito"] for _, k in keep).items()))}


def pacchetto_scambiato(insiemi: Path, chiave_pilota: bytes, out: Path, keydir: Path) -> dict:
    """Sviluppo del pilota con, per ogni ID, l'immagine dell'altra variante della stessa coppia: stessi ID, domande e
    nomi delle immagini del pacchetto del pilota. La chiave aggiunge la risposta dell'immagine mostrata."""
    rows, key, images = leggi_pacchetto("sviluppo", insiemi, chiave_pilota)
    other = {(k["coppia"], k["variante"]): k for k in key}
    if not key or len(other) != len(key):
        raise ValueError("sviluppo del pilota vuoto o con varianti duplicate")
    root, kroot = out / "valutazione" / "pilota-sviluppo-scambiate", keydir / "pilota-sviluppo-scambiate"
    root.mkdir(parents=True)
    kroot.mkdir(parents=True)
    cieco.write_model_inputs(root, rows)
    swapped = []
    with tarfile.open(root / "immagini.tar", "w") as tar:
        for k in key:
            o = other[(k["coppia"], {"a": "b", "b": "a"}[k["variante"]])]
            if k["sha256"] == o["sha256"]:
                raise ValueError(f"{k['coppia']}: immagini delle due varianti identiche")
            provenance.add_member(tar, k["immagine"], images[o["immagine"]], mtime=TAR_MTIME)
            swapped.append({**k, "immagine_mostrata": o["scena"], "sha256_mostrata": o["sha256"],
                            "risposta_immagine_mostrata": o["risposta"]})
    with open(kroot / "chiave.jsonl", "x", encoding="utf-8") as fh:
        fh.writelines(json.dumps(k, ensure_ascii=False) + "\n" for k in swapped)
    same = sum(k["risposta"] == k["risposta_immagine_mostrata"] for k in swapped)
    return {"immagini": len(rows), "domande_con_la_stessa_risposta_dell_immagine_mostrata": same,
            "per_compito": dict(sorted(Counter(k["compito"] for k in swapped).items()))}


def verifica_derivati(man, folder: Path) -> dict:
    out = {}
    for rel, d in man.meta.get("derivati", {}).items():
        p = folder / rel
        out[rel] = p.is_file() and provenance.sha256_file(p) == d["sha256"]
    return out


def cmd_prepara(args) -> int:
    t0 = time.time()
    provenance.refuse_existing(args.out, args.chiave)
    problems: list[str] = []
    checks: dict[str, object] = {}
    if args.chiave.resolve().is_relative_to(args.out.resolve()):
        sys.exit("--chiave deve stare fuori da --out")
    man = mf.load(args.manifest)
    insiemi = f1_dati.leggi_manifest(args.insiemi)
    f1_dati.sha256_registrati(args.insiemi, insiemi, ["coppie.jsonl", *f1_dati.file_pacchetto("pilota-sviluppo")],
                              "degli insiemi")
    rel = "sviluppo/chiave.jsonl"
    registrate = {f["file"]: f["sha256"] for f in insiemi[0].get("file_chiave", [])}
    if rel not in registrate:
        raise ValueError(f"{rel}: chiave non registrata nel manifest degli insiemi")
    path = args.chiave_pilota / rel
    if "riservato" in path.resolve().parts:
        raise ValueError("la chiave del riservato non si apre")
    chiave = path.read_bytes()
    chiave_sha256 = sha(chiave)
    if chiave_sha256 != registrate[rel]:
        raise ValueError(f"{rel}: sha256 diverso dal manifest degli insiemi")
    policy = man.meta.get("politica_domande", {})
    checks["politica_function_exists_esclusa"] = "function/exists" in policy.get("compiti_bloccati", {})
    checks["derivati_keys"] = verifica_derivati(man, args.manifest)
    train_shards = sorted(str(mf.shard_path(s["percorso"])) for s in man.meta["shards"] if s["insieme"] == "train")
    shards_presenti = {s["percorso"]: mf.shard_path(s["percorso"]).is_file() for s in man.meta["shards"]}
    checks["shard_presenti"] = shards_presenti
    recs = {split: record_ammessi(man, split) for split in ("train", "dev")}
    scene, dedup, scelte, info = {}, {}, {}, {}
    for split in ("train", "dev"):
        scene[split], dedup[split] = f1_mix.un_record_per_gruppo(recs[split])
        scelte[split], info[split] = f1_mix.seleziona(scene[split])
    by_key = {r["record"]: r for split in recs for r in recs[split]}
    rows: dict[str, dict] = {}
    adm_info = {}
    for split in ("train", "dev"):
        adm = man.admission(train_shards, split, "synth_qa")
        adm_info[split] = adm.describe()
        rows[split] = leggi_scelte(scelte[split], by_key, adm, [Path(p) for p in train_shards], problems)
    train_rows = [rows["train"][s["record"]] for s in scelte["train"] if s["record"] in rows["train"]]
    dev_rows = [rows["dev"][s["record"]] for s in scelte["dev"] if s["record"] in rows["dev"]]
    # separazione
    test_groups = {r["gruppo"] for recs_ in man.by_shard.values() for r in recs_.values() if r["split"] == "test"}
    groups = {"train": {r["gruppo"] for r in train_rows}, "dev": {r["gruppo"] for r in dev_rows}}
    train_keys = set((args.manifest / "keys/train.txt").read_text(encoding="utf-8").split())
    if not rows["train"].keys() <= train_keys:
        problems.append("scene di train assenti da keys/train.txt")
    if len(groups["train"]) != len(train_rows):
        problems.append("gruppi ripetuti nella selezione di train")
    pil = pilota_impronte(args.insiemi)
    inst = {k: {r["_istanza"] for r in v if r["_istanza"]} for k, v in (("train", train_rows), ("dev", dev_rows))}
    pngs = {k: {r["sha256"] for r in v} for k, v in (("train", train_rows), ("dev", dev_rows))}
    sep = {"gruppi train ∩ dev": len(groups["train"] & groups["dev"]), "gruppi train ∩ test": len(groups["train"] & test_groups),
           "gruppi dev ∩ test": len(groups["dev"] & test_groups)}
    for s in ("train", "dev"):
        for p in ("sviluppo", "riservato"):
            sep[f"istanze {s} ∩ pilota {p}"] = len(inst[s] & pil[p]["istanze"])
            sep[f"png {s} ∩ pilota {p}"] = len(pngs[s] & pil[p]["png"])
    for r in dev_rows:
        r["_in_train"] = (r["_istanza"] in inst["train"]) if r["_istanza"] else None
    sep_info = {"istanze train ∩ dev (informativo)": len(inst["train"] & inst["dev"]),
                "scene dev con la geometria di una scena di train, per compito": dict(sorted(Counter(
                    r["compito"] for r in dev_rows if r["_in_train"]).items())),
                "istanze calcolate": {"train": len(inst["train"]), "dev": len(inst["dev"])},
                "istanze del pilota": {p: len(v["istanze"]) for p, v in pil.items()}}
    checks["separazione"] = sep
    if any(sep.values()):
        problems.append(f"separazione: {sep}")
    if not checks["politica_function_exists_esclusa"] or not all(checks["derivati_keys"].values()):
        problems.append("politica delle domande o file derivati del manifest non verificati")
    if not all(shards_presenti.values()):
        problems.append("shard mancanti: " + str(sorted(k for k, v in shards_presenti.items() if not v)))
    excluded = [r["scena"] for r in train_rows + dev_rows if r["compito"] in f1_mix.ESCLUSI]
    yes_no_function = [r["scena"] for r in train_rows if r["famiglia"] == "function" and r["risposta"] in ("yes", "no")]
    checks["compiti_esclusi_nella_selezione"] = len(excluded)
    checks["risposte_si_no_nelle_funzioni"] = len(yes_no_function)
    if excluded or yes_no_function:
        problems.append("compiti esclusi o risposte sì/no delle funzioni nella selezione")
    distinct_png = len({r["sha256"] for r in train_rows})
    checks["immagini_distinte_train"] = distinct_png == len(train_rows)
    # uscite
    args.out.mkdir(parents=True)
    args.chiave.mkdir(parents=True)
    (args.out / "png").mkdir()
    with open(args.out / "selezione.jsonl", "x", encoding="utf-8") as fh:
        for r in train_rows:
            fh.write(json.dumps({k: r[k] for k in f1_dati.CAMPI_SELEZIONE}, ensure_ascii=False) + "\n")
    with tarfile.open(args.out / "png" / "addestramento.tar", "w") as tar:
        for r in train_rows:
            provenance.add_member(tar, r["membro"], r["_png"], mtime=TAR_MTIME)
    packs = {}
    sample_train = f1_mix.campione_per_compito([{"record": r["scena"], "compito": r["compito"]} for r in train_rows],
                                               args.campione_addestramento, f1_mix.SEME + "/campione-addestramento")
    packs["f1-addestramento-campione"] = pacchetto_cieco("f1-addestramento-campione",
                                                         [rows["train"][s["record"]] for s in sample_train], args.out, args.chiave)
    packs["f1-sviluppo"] = pacchetto_cieco("f1-sviluppo", dev_rows, args.out, args.chiave)
    sample_dev = f1_mix.campione_per_compito([{"record": r["scena"], "compito": r["compito"]} for r in dev_rows],
                                             args.campione_sviluppo, f1_mix.SEME + "/campione-sviluppo")
    packs["f1-sviluppo-campione"] = sottopacchetto("f1-sviluppo-campione", "f1-sviluppo", {s["record"] for s in sample_dev},
                                                   args.out, args.chiave)
    packs["pilota-sviluppo-scambiate"] = pacchetto_scambiato(args.insiemi, chiave, args.out, args.chiave)
    for nome in packs:
        if nome != "f1-sviluppo":  # già riletto e verificato da sottopacchetto
            leggi_pacchetto(nome, args.out, (args.chiave / nome / "chiave.jsonl").read_bytes())
    counts = {
        "record_ammessi": {s: len(recs[s]) for s in recs}, "un_record_per_gruppo": dedup,
        "selezione": info,
        "train": {"scene": len(train_rows), "immagini_distinte": distinct_png, "gruppi": len(groups["train"]),
                  "per_compito": {t: {"immagini_distinte": len({r["sha256"] for r in train_rows if r["compito"] == t}),
                                      "domande": sum(r["compito"] == t for r in train_rows)}
                                  for t in sorted({r["compito"] for r in train_rows})},
                  "per_capacita": dict(Counter(r["capacita"] for r in train_rows)),
                  "per_famiglia": dict(sorted(Counter(r["famiglia"] for r in train_rows).items())),
                  "patch_medie": sum((w // 16) * (h // 16) for w, h in (r["dimensioni"] for r in train_rows)) / max(1, len(train_rows)),
                  "risposte_distinte_per_compito": {t: len({r["risposta"] for r in train_rows if r["compito"] == t})
                                                    for t in sorted({r["compito"] for r in train_rows})}},
        "dev": {"scene": len(dev_rows), "per_compito": dict(sorted(Counter(r["compito"] for r in dev_rows).items()))}}
    files = sorted(p for p in args.out.rglob("*") if p.is_file())
    manifest = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": {**provenance.code_identity(ROOT),
                "sha256": {n: provenance.sha256_file(ROOT / n) for n in
                           ("scripts/f1_mix.py", "src/limite_vl/f1_mix.py", "src/limite_vl/provenance.py",
                            "src/limite_vl/f1_dati.py", "src/limite_vl/cieco.py")}},
                "scopo": "mix del primo run F1 (proiettore e delimitatori), una domanda per scena",
                "regole": {"seme": f1_mix.SEME, "capacita": f1_mix.CAPACITA, "pesi": f1_mix.PESI, "esclusi": sorted(f1_mix.ESCLUSI),
                           "obiettivi": f1_mix.obiettivi(), "campione_addestramento_per_compito": args.campione_addestramento,
                           "campione_sviluppo_per_compito": args.campione_sviluppo},
                "ingressi": {"manifest": str(args.manifest), "manifest_sha256": man.manifest_sha256,
                             "insiemi_manifest_sha256": insiemi[1],
                             "chiave_pilota_sviluppo_sha256": chiave_sha256},
                "filtro_reader": adm_info, "conteggi": counts, "pacchetti": packs, "controlli": checks,
                "separazione_informativa": sep_info,
                "file_chiave": [{"file": str(p.relative_to(args.chiave)), "sha256": provenance.sha256_file(p)}
                                for p in sorted(args.chiave.rglob("*")) if p.is_file()],
                "file": [{"file": str(p.relative_to(args.out)), "sha256": provenance.sha256_file(p), "byte": p.stat().st_size}
                         for p in files],
                "esito": "conforme" if not problems else "non conforme", "problemi": problems[:50],
                "durata_s": round(time.time() - t0, 1)}
    provenance.write_new_json(args.out / "manifest.json", manifest)
    print(f"train: {len(train_rows)} scene, {distinct_png} immagini distinte; dev: {len(dev_rows)}; pacchetti "
          f"{ {k: v['immagini'] for k, v in packs.items()} }", flush=True)
    print(f"separazione: {sep}", flush=True)
    print(f"ESITO: {manifest['esito']}; problemi {problems[:5] or 'nessuno'} -> {args.out}", flush=True)
    return 0 if not problems else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepara")
    a.add_argument("--manifest", type=Path, required=True)
    a.add_argument("--insiemi", type=Path, required=True, help="insiemi del pilota (job 31880)")
    a.add_argument("--chiave-pilota", type=Path, required=True, help="chiavi degli insiemi del pilota (si legge solo lo sviluppo)")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--chiave", type=Path, required=True)
    a.add_argument("--campione-addestramento", type=int, default=6)
    a.add_argument("--campione-sviluppo", type=int, default=20)
    args = ap.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("f1_mix.py va eseguito in un job SLURM")
    return cmd_prepara(args)


if __name__ == "__main__":
    sys.exit(main())
