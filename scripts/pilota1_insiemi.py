#!/usr/bin/env python3
"""Insiemi del pilota 1 per il confronto dei tre encoder (docs/SCHEDA_PILOTA_1.md §§7-8). Per quadrant, coords e
intersections genera coppie con la stessa domanda e risposte aperte brevi diverse, dal generatore v4. Gli insiemi
sono tre: addestramento (600 coppie per compito), sviluppo (150 nuove) e riservato (300). Le due varianti di una
coppia stanno nello stesso insieme. Gli stessi dati valgono per i tre encoder: PNG nativi, una domanda per scena.
function/exists e gli altri compiti non ci sono. Le 30 coppie del job 31850 restano diagnostica a parte.

**Separazione per geometria.** Conta l'istanza di entrambe le varianti, calcolata con pilota1.instance_digest:
- c'è un solo `used` per tutti gli insiemi e i compiti, quindi nessuna istanza si ripete;
- sono escluse le istanze del corpus v4 (training, test e coppie, ricostruiti dalle chiavi), del dev di
  synth-v4-candidato-3 (keys/dev.txt) e delle coppie dei manifest passati con --escludi (di default l'insieme di
  sviluppo del job 31850);
- ogni insieme ha il suo prefisso di chiave (<base>-riservato, <base>-sviluppo2, <base>-addestramento), diverso da
  pilota1-sviluppo del job 31850. Cambiare solo la cartella d'uscita, come nello script storico, non può più riprodurre
  scene già usate: le istanze di insiemi precedenti si passano con --escludi.
Sul manifest finale le istanze si ricalcolano dalle specifiche salvate, e le intersezioni fra gli insiemi di digest
devono essere vuote.

**Controlli per coppia**, quelli del job 31850 (pilota1_sviluppo.verify):
- variante a riprodotta dalla chiave e PNG uguale a un secondo disegno;
- checker sul layout;
- controllo indipendente: quadrante dai pixel, tacche e numeri sotto il marcatore, incroci delle spezzate nel solo tratto
  disegnato;
- contratto della coppia, cioè stessa domanda, immagini diverse, risposte diverse e un solo dettaglio cambiato; per
  quadrant anche il contratto storico.
In più il gold di ogni scena dev'essere leggibile dal correttore, e il correttore giudica errata la risposta dell'altra
variante. Per coords si contano a parte le letture che richiedono di contare tacche senza numero.

**Uscite** in --out (nuova):
- manifest.json: riepilogo, conteggi e scarti per insieme e compito, controlli, hash dei file;
- coppie.jsonl: una riga per coppia, con specifiche, domanda, risposte, istanze, controlli e PNG;
- scene.tsv e png/<insieme>.tar, cioè i PNG col nome della scena;
- valutazione/<insieme>/ per sviluppo e riservato: ingressi.jsonl con ID opachi, immagine e domanda, più immagini.tar;
  ingressi_neutri.jsonl e neutre.tar per il controllo con un'immagine bianca della stessa dimensione.
La chiave va in --chiave (nuova, fuori da --out): <insieme>/chiave.jsonl, che lega ID, scena, coppia, compito,
variante, risposta e sha256, e <insieme>/seme.json.

Esce con 1 se un controllo fallisce. Un insieme incompleto non è un errore: il manifest ne riporta numero e motivo.
Solo in un job CPU (slurm/pilota1_insiemi.sbatch).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import secrets
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pilota1_sviluppo as base  # noqa: E402  (verify, draw, misure, font e ambiente del job 31850)
from limite_vl import cieco, pilota1, pilota1_correttore, provenance, synth  # noqa: E402

SPLITS = ("riservato", "sviluppo", "addestramento")  # ordine di generazione: prima gli insiemi di valutazione
TAG = {"riservato": "riservato", "sviluppo": "sviluppo2", "addestramento": "addestramento"}
EVAL_SPLITS = ("sviluppo", "riservato")
TAR_MTIME = 1764460800  # 2025-11-30 00:00 UTC: data fissa dei membri, tar riproducibili
SCHEDA = "docs/SCHEDA_PILOTA_1.md (branch claude/pilota-1-sviluppo), §§7-8"


# ---------------------------------------------------------------- esclusioni

def dev_candidate_instances(path: Path, version: int) -> tuple[set[str], dict]:
    """Istanze delle scene coord e function del dev di synth-v4-candidato-3, dalle chiavi (famiglia dall'indice, come
    nel corpus)."""
    digests, counts = set(), Counter()
    keys = path.read_text(encoding="utf-8").split()
    for key in keys:
        if not key.startswith("synth-") or not key[6:].isdigit():
            counts["altre chiavi"] += 1
            continue
        family = synth.FAMILIES[int(key[6:]) % len(synth.FAMILIES)]
        counts[family] += 1
        if family in ("coord", "function"):
            digests.add(pilota1.instance_digest(synth.make_spec(key, family, version)))
    return digests, {"file": str(path), "chiavi": len(keys), "famiglie": dict(counts), "istanze_distinte": len(digests)}


def manifest_instances(path: Path) -> tuple[set[str], dict]:
    """Istanze di entrambe le varianti delle coppie di un insieme del pilota, ricalcolate dalle specifiche e confrontate
    con quelle registrate: manifest.json col campo "coppie" (job 31850) o coppie.jsonl di questo script."""
    if path.suffix == ".jsonl":
        pairs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        recorded = {v["istanza_sha256"] for p in pairs for v in p["varianti"]}
    else:
        man = json.loads(path.read_text(encoding="utf-8"))
        pairs = man["coppie"]
        recorded = set(man.get("separazione", {}).get("istanze_sha256", []))
    recomputed = {pilota1.instance_digest(v["spec"]) for p in pairs for v in p["varianti"]}
    return recomputed, {"file": str(path), "coppie": len(pairs), "istanze": len(recomputed),
                        "uguali_a_quelle_registrate": recomputed == recorded if recorded else None}


def exclusion_reason(da: str, db: str, excluded: dict[str, set[str]], used: dict[str, str]) -> str:
    """Motivo dello scarto per istanza, o "": prima la stessa istanza in a e b, poi le esclusioni nell'ordine dato (dal
    più specifico), poi gli insiemi già generati qui."""
    if da == db:
        return "stessa istanza in a e b"
    for name, digests in excluded.items():
        if da in digests or db in digests:
            return f"istanza in {name}"
    for d in (da, db):
        if d in used:
            return f"istanza già usata ({used[d].split('/')[0]})"
    return ""


# ---------------------------------------------------------------- scrittura

def tar_add(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size, info.mtime, info.mode, info.uid, info.gid, info.uname, info.gname = len(data), TAR_MTIME, 0o644, 0, 0, "", ""
    tar.addfile(info, io.BytesIO(data))


def png_white(width: int, height: int) -> bytes:
    buf = io.BytesIO()
    pilota1_correttore.immagine_neutra(width, height).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def blind_package(split: str, records: list[dict], pngs: dict[str, bytes], out: Path, key_dir: Path) -> dict:
    """Pacchetto di valutazione con la regola di limite_vl.cieco: ID opachi da un seme che sta solo nella chiave, ordine
    mescolato, ingressi.jsonl con soli ID, immagine e domanda; immagini e immagini neutre in tar; chiave altrove."""
    items = [{"scena": v["scena"], "coppia": p["coppia"], "compito": p["compito"], "variante": v["variante"],
              "risposta": v["risposta"], "domanda": p["domanda"], "sorgente": f"png/{split}.tar:{v['png']['membro']}",
              "sha256": v["png"]["sha256"], "dimensioni": v["png"]["dimensioni"]} for p in records for v in p["varianti"]]
    seed = secrets.randbits(64)
    visible, key = cieco.blind(items, seed, min_gap=1)  # per il modello basta un ordine mescolato
    size_of = {it["scena"]: it["dimensioni"] for it in items}
    root, kroot = out / "valutazione" / split, key_dir / split
    root.mkdir(parents=True)
    kroot.mkdir(parents=True)
    cieco.write_model_inputs(root, visible)
    with tarfile.open(root / "immagini.tar", "w") as tar:
        for k in key:
            tar_add(tar, k["immagine"], pngs[k["scena"]])
    sizes = sorted({tuple(s) for s in size_of.values()})
    with tarfile.open(root / "neutre.tar", "w") as tar:
        for w, h in sizes:
            tar_add(tar, f"neutre/{w}x{h}.png", png_white(w, h))
    with open(root / "ingressi_neutri.jsonl", "x", encoding="utf-8") as fh:
        for v, k in zip(visible, key):
            w, h = size_of[k["scena"]]
            fh.write(json.dumps({"id": v["id"], "immagine": f"neutre/{w}x{h}.png", "domanda": v["domanda"]},
                                ensure_ascii=False) + "\n")
    with open(kroot / "chiave.jsonl", "x", encoding="utf-8") as fh:
        for k in key:
            fh.write(json.dumps(k, ensure_ascii=False) + "\n")
    provenance.write_new_json(kroot / "seme.json", {"insieme": split, "seme": seed, "min_gap": 1,
                                                    "regola": "limite_vl.cieco.blind"})
    return {"immagini": len(key), "coppie": len(records), "dimensioni_neutre": len(sizes)}


def check_package(split: str, out: Path, key_dir: Path, records: list[dict], pngs: dict[str, bytes]) -> list[str]:
    """La regola di cieco sul pacchetto scritto: ID opachi unici, campi visibili, nessuna parola o identificativo della
    chiave, stessi byte degli originali, PNG senza metadati, entrambe le varianti di ogni coppia, chiave separata.
    T2 cambia solo l'immagine, che dev'essere bianca e delle stesse dimensioni."""
    from PIL import Image

    problems = []
    root, kroot = out / "valutazione" / split, key_dir / split
    original = (root / "ingressi.jsonl").read_text(encoding="utf-8")
    neutral = (root / "ingressi_neutri.jsonl").read_text(encoding="utf-8")
    visible = [json.loads(x) for x in original.splitlines()]
    key = [json.loads(x) for x in (kroot / "chiave.jsonl").read_text(encoding="utf-8").splitlines()]
    ids = [v["id"] for v in visible]
    if len(set(ids)) != len(ids) or any(len(i) != cieco.ID_LEN or set(i) - set(cieco.ALPHABET) for i in ids):
        problems.append(f"{split}: ID non opachi o ripetuti")
    if visible != [{field: k[field] for field in cieco.VISIBLE_FIELDS} for k in key]:
        problems.append(f"{split}: chiave e ingressi non allineati")
    secrets_ = {p["coppia"] for p in records} | {v["scena"] for p in records for v in p["varianti"]} | {
        v["png"]["sha256"] for p in records for v in p["varianti"]} | {p["chiave"] for p in records}
    text = original + neutral
    if any(s in text for s in secrets_) or any(w in text.lower() for w in cieco.FORBIDDEN_WORDS):
        problems.append(f"{split}: identificativi o parole della chiave negli ingressi")
    with tarfile.open(root / "immagini.tar") as tar:
        members = {m.name: tar.extractfile(m).read() for m in tar}
        if len(members) != len(tar.getmembers()):
            problems.append(f"{split}: nomi duplicati nel tar delle immagini")
    expected, sizes = [], {}
    for k in key:
        data = members.get(k["immagine"])
        if data is None or hashlib.sha256(data).hexdigest() != k["sha256"] or data != pngs[k["scena"]]:
            problems.append(f"{split}: immagine {k['id']} diversa dall'originale")
            break
        if set(cieco.png_chunks(data)) & cieco.TEXT_CHUNKS:
            problems.append(f"{split}: PNG con metadati testuali")
            break
        with Image.open(io.BytesIO(data)) as image:
            w, h = image.size
        name = f"neutre/{w}x{h}.png"
        sizes[name] = (w, h)
        expected.append({"id": k["id"], "domanda": k["domanda"], "immagine": name})
    if [json.loads(x) for x in neutral.splitlines()] != expected:
        problems.append(f"{split}: ingressi neutri diversi dagli originali per numero, ordine, campi o dimensioni")
    with tarfile.open(root / "neutre.tar") as tar:
        if sorted(tar.getnames()) != sorted(sizes):
            problems.append(f"{split}: elenco delle immagini neutre diverso dall'atteso")
        else:
            for name, size in sizes.items():
                with Image.open(tar.extractfile(name)) as image:
                    if image.size != size or image.mode != "RGB" or image.getextrema() != ((255, 255),) * 3:
                        problems.append(f"{split}: {name} non bianca RGB o di dimensioni errate")
    if len(members) != len(visible) or len(visible) != 2 * len(records):
        problems.append(f"{split}: {len(members)} immagini, {len(visible)} ingressi per {len(records)} coppie")
    pairs = Counter(k["coppia"] for k in key)
    if any(n != 2 for n in pairs.values()) or set(pairs) != {p["coppia"] for p in records}:
        problems.append(f"{split}: coppie senza entrambe le varianti nel pacchetto")
    if kroot.resolve().is_relative_to(out.resolve()):
        problems.append(f"{split}: la chiave sta dentro la cartella degli ingressi")
    return problems


# ---------------------------------------------------------------- controlli finali

def separation_report(records: list[dict], excluded: dict[str, set[str]]) -> dict:
    """Istanze di entrambe le varianti ricalcolate dalle specifiche salvate: ripetizioni, intersezioni fra insiemi e
    con le esclusioni."""
    by_split: dict[str, set[str]] = defaultdict(set)
    all_digests: list[str] = []
    for p in records:
        for v in p["varianti"]:
            d = pilota1.instance_digest(v["spec"])
            if d != v["istanza_sha256"]:
                by_split["__discordi__"].add(d)
            by_split[p["insieme"]].add(d)
            all_digests.append(d)
    splits = [s for s in SPLITS if s in by_split]
    out = {"istanze": len(all_digests), "distinte": len(set(all_digests)),
           "ripetute": len(all_digests) - len(set(all_digests)), "discordi_dal_registrato": len(by_split["__discordi__"]),
           "per_insieme": {s: len(by_split[s]) for s in splits},
           "fra_insiemi": {f"{a} ∩ {b}": len(by_split[a] & by_split[b]) for i, a in enumerate(splits) for b in splits[i + 1:]},
           "con_esclusioni": {f"{s} ∩ {name}": len(by_split[s] & digests) for s in splits
                              for name, digests in excluded.items()}}
    out["vuote"] = (out["ripetute"] == 0 and out["discordi_dal_registrato"] == 0
                    and all(v == 0 for v in out["fra_insiemi"].values())
                    and all(v == 0 for v in out["con_esclusioni"].values()))
    return out


def pair_checks(records: list[dict]) -> dict:
    """Stessa domanda, immagini diverse, risposte diverse, checker, controllo indipendente, contratto, gold leggibile
    dal correttore e risposta dell'altra variante giudicata errata."""
    bad: dict[str, list[str]] = defaultdict(list)
    for p in records:
        a, b = p["varianti"]
        if not (a["domanda"] == b["domanda"] == p["domanda"]):
            bad["domanda diversa"].append(p["coppia"])
        if a["png"]["sha256"] == b["png"]["sha256"]:
            bad["immagini uguali"].append(p["coppia"])
        if a["risposta"] == b["risposta"]:
            bad["risposte uguali"].append(p["coppia"])
        if not (a["checker"]["verificato"] and b["checker"]["verificato"]):
            bad["checker"].append(p["coppia"])
        if not (a["indipendente"]["ok"] and b["indipendente"]["ok"]):
            bad["controllo indipendente"].append(p["coppia"])
        if p["contratto"] or p.get("contratto_storico"):
            bad["contratto"].append(p["coppia"])
        for v, other in ((a, b), (b, a)):
            if pilota1_correttore.valuta(p["compito"], v["risposta"], v["risposta"])["esito"] != "corretto":
                bad["gold non letto dal correttore"].append(v["scena"])
            if pilota1_correttore.valuta(p["compito"], other["risposta"], v["risposta"])["esito"] != "errato":
                bad["risposta dell'altra variante non giudicata errata"].append(v["scena"])
    return {"coppie": len(records), "problemi": {k: v[:10] for k, v in bad.items()}, "ok": not bad}


def summary(records: list[dict], tried: dict, discards: dict, shortfalls: dict, targets: dict) -> dict:
    out = {}
    for split in SPLITS:
        out[split] = {}
        for task in pilota1.TASKS:
            ps = [p for p in records if p["insieme"] == split and p["compito"] == task]
            vs = [v for p in ps for v in p["varianti"]]
            readings = Counter(f"{v['lettura_coords']['x']}/{v['lettura_coords']['y']}" for v in vs) if task == "coords" else None
            out[split][task] = {
                "coppie": len(ps), "richieste": targets[split], "scene": len(vs),
                "carenze": shortfalls[split][task],
                "risposte": dict(Counter(v["risposta"] for v in vs)),
                "celle": dict(Counter("/".join(map(str, p["cella"])) for p in ps)),
                "R": dict(Counter(str(p["R"]) for p in ps)) if task == "coords" else None,
                "transizioni": dict(Counter(p["transizione"] for p in ps)),
                "lettura_coords": dict(readings) if readings is not None else None,
                "scene_con_tacche_da_contare": sum("conteggio" in r for r in readings.elements()) if readings else None,
                "stili": dict(Counter(v["font_family"] for v in vs)),
                "testo_min_px": min((v["misure_layout"]["testo_min_px"] for v in vs if v["misure_layout"]["testo_min_px"]),
                                    default=None),
                "tacca_min_px": min((v["misure_layout"]["tacca_min_px"] for v in vs if v["misure_layout"]["tacca_min_px"]),
                                    default=None),
                "distanza_min_px_senza_incroci": min((v["indipendente"].get("distanza_minima_px") for v in vs
                                                      if v["indipendente"].get("distanza_minima_px") is not None),
                                                     default=None),
                "angolo_min_incrocio_gradi": min((x for v in vs for x in v["indipendente"].get("angoli_incrocio_gradi", [])),
                                                 default=None),
                "chiavi_provate": tried[split][task], "scarti": dict(discards[split][task])}
    return out


# ---------------------------------------------------------------- generazione

def generate(args, excluded: dict[str, set[str]], historical, log=print) -> tuple[list[dict], dict, dict, dict, dict]:
    targets = {"addestramento": args.coppie_addestramento, "sviluppo": args.coppie_sviluppo,
               "riservato": args.coppie_riservato}
    used: dict[str, str] = {}
    records: list[dict] = []
    pngs: dict[str, bytes] = {}
    fonts_used: set[str] = set()
    tried = defaultdict(Counter)
    discards = defaultdict(lambda: defaultdict(Counter))
    shortfalls = defaultdict(lambda: defaultdict(list))
    (args.out / "png").mkdir(parents=True)
    for split in SPLITS:
        prefix = f"{args.base}-{TAG[split]}"
        with tarfile.open(args.out / "png" / f"{split}.tar", "w") as tar:
            for task in pilota1.TASKS:
                cells, k, exhausted = pilota1.CELLS[task], 0, set()
                t0 = time.time()
                for j in range(targets[split]):
                    want = cells[j % len(cells)]
                    want_r = pilota1.COORD_RADII[j % len(pilota1.COORD_RADII)] if task == "coords" else None
                    if (want, want_r) in exhausted:
                        shortfalls[split][task].append({"coppia": j, "cella": list(want), "R": want_r,
                                                        "motivo": "cella esaurita in questo insieme"})
                        continue
                    found, start = None, k
                    while found is None and k - start < args.max_chiavi:
                        key = f"{prefix}-{task}-{k:06d}"
                        k += 1
                        seen = False
                        for cand in pilota1.candidates(task, key, args.versione):
                            if cand["cell"] != want or (want_r is not None and cand["R"] != want_r):
                                continue
                            seen = True
                            da, db = pilota1.instance_digest(cand["a"]), pilota1.instance_digest(cand["b"])
                            why = exclusion_reason(da, db, excluded, used)
                            if why:
                                discards[split][task][why] += 1
                                continue
                            result, why = base.verify(task, key, cand, args.versione, set(), set(), historical)
                            if result is None:
                                discards[split][task][why] += 1
                                continue
                            found = (key, cand, *result)
                            break
                        if not seen:
                            discards[split][task]["nessuna candidata nella cella"] += 1
                    if found is None:
                        exhausted.add((want, want_r))
                        shortfalls[split][task].append({"coppia": j, "cella": list(want), "R": want_r,
                                                        "motivo": f"nessuna coppia valida in {args.max_chiavi} chiavi"})
                        continue
                    key, cand, variants, contract, old = found
                    pair_id = f"{prefix}-{task}-{j:04d}"
                    record = {"coppia": pair_id, "insieme": split, "compito": task, "chiave": key,
                              "semi": {"scena": pilota1.seed_of(key), "domande": pilota1.seed_of(key + "/qa"),
                                       "coppia": pilota1.seed_of(key + "/pilota1")},
                              "cella": list(want), "R": cand["R"], "cambio": cand["change"],
                              "cambio_testo": base.change_text(task, cand["change"]), "domanda": cand["q"],
                              "transizione": f"{cand['answer_a']} -> {cand['answer_b']}", "contratto": contract,
                              "contratto_storico": old, "varianti": []}
                    for name in "ab":
                        v = variants[name]
                        scene_id = f"{pair_id}-{name}"
                        tar_add(tar, f"{scene_id}.png", v["png"])
                        pngs[scene_id] = v["png"]
                        primary = sorted({paths[0] for paths in v["fonts"]})
                        fonts_used.update(primary)
                        q = v["sample"]["questions"][0]
                        reading = v["independent"].get("lettura")
                        record["varianti"].append({
                            "variante": name, "scena": scene_id, "spec": v["spec"], "domanda": cand["q"],
                            "risposta": v["qa"]["answer"],
                            "png": {"tar": f"png/{split}.tar", "membro": f"{scene_id}.png",
                                    "sha256": hashlib.sha256(v["png"]).hexdigest(), "byte": len(v["png"]),
                                    "dimensioni": v["layout"]["size"]},
                            "istanza_sha256": v["digest"],
                            "checker": {"stato": q["status"], "verificato": v["sample"]["verified"],
                                        "violazioni": len(v["sample"]["violations"])},
                            "indipendente": {kk: vv for kk, vv in v["independent"].items() if kk != "lettura"},
                            "lettura_coords": reading, "misure_layout": base.layout_facts(v["layout"], v["qa"]),
                            "font_family": v["spec"]["font_family"], "font": primary})
                        used[v["digest"]] = f"{split}/{task}/{pair_id}/{name}"
                    records.append(record)
                tried[split][task] = k
                n = sum(1 for p in records if p["insieme"] == split and p["compito"] == task)
                log(f"{split} {task}: {n}/{targets[split]} coppie, {k} chiavi, scarti {dict(discards[split][task])}, "
                    f"carenze {len(shortfalls[split][task])} ({time.time() - t0:.0f} s)")
    return records, pngs, {"targets": targets, "tried": tried, "discards": discards, "shortfalls": shortfalls}, used, \
        {"fonts": fonts_used}


def write_scene_tsv(path: Path, records: list[dict]) -> None:
    with open(path, "x", encoding="utf-8") as fh:
        fh.write("coppia\tinsieme\tcompito\tvariante\tscena\tchiave\tR\tcambio\tdomanda\trisposta\tlettura_coords\t"
                 "font_family\tpng_sha256\tistanza_sha256\n")
        for p in records:
            for v in p["varianti"]:
                reading = f"{v['lettura_coords']['x']}/{v['lettura_coords']['y']}" if v["lettura_coords"] else "-"
                fh.write("\t".join(str(x) for x in (
                    p["coppia"], p["insieme"], p["compito"], v["variante"], v["scena"], p["chiave"], p["R"],
                    p["cambio_testo"], v["domanda"], v["risposta"], reading, v["font_family"], v["png"]["sha256"],
                    v["istanza_sha256"])) + "\n")


def file_entry(root: Path, path: Path) -> dict:
    return {"file": str(path.relative_to(root)), "sha256": provenance.sha256_file(path), "byte": path.stat().st_size}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="cartella nuova degli insiemi")
    ap.add_argument("--chiave", type=Path, required=True, help="cartella nuova della chiave, fuori da --out")
    ap.add_argument("--base", default="pilota1", help="inizio dei prefissi di chiave")
    ap.add_argument("--coppie-addestramento", type=int, default=600)
    ap.add_argument("--coppie-sviluppo", type=int, default=150)
    ap.add_argument("--coppie-riservato", type=int, default=300)
    ap.add_argument("--versione", type=int, default=synth.GENERATOR_VERSION, choices=synth.VERSIONS)
    ap.add_argument("--max-chiavi", type=int, default=20000, help="chiavi provate al più per una coppia")
    ap.add_argument("--corpus", type=Path, default=ROOT / "data/shards/synth/v4", help="corpus v4 (manifest e shard)")
    ap.add_argument("--dev-candidato", type=Path, default=ROOT / "data/manifests/synth-v4-candidato-3/keys/dev.txt")
    ap.add_argument("--escludi", type=Path, action="append",
                    help="manifest di altri insiemi del pilota (di default data/pilota-1/sviluppo-1/manifest.json)")
    ap.add_argument("--campione-shard", type=int, default=200, help="0: senza confronto col primo shard del corpus")
    ap.add_argument("--senza-slurm", action="store_true", help="solo per i test")
    args = ap.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID") and not args.senza_slurm:
        sys.exit("pilota1_insiemi.py va eseguito in un job SLURM")
    provenance.refuse_existing(args.out, args.chiave)
    if args.chiave.resolve().is_relative_to(args.out.resolve()):
        sys.exit("--chiave deve stare fuori da --out")
    if args.base == "pilota1-sviluppo" or any(f"{args.base}-{t}".startswith("pilota1-sviluppo-") for t in TAG.values()):
        sys.exit("prefisso già usato dall'insieme di sviluppo del job 31850")
    escludi = args.escludi or [ROOT / "data/pilota-1/sviluppo-1/manifest.json"]
    from synth_candidate import pair_contract as historical  # noqa: E402  (scripts/, contratto delle coppie storiche)

    t0 = time.time()
    problems: list[str] = []
    corpus, corpus_info = base.corpus_instances(args.corpus)
    sample = base.shard_sample(args.corpus, corpus_info["versione"], args.campione_shard) if args.campione_shard else None
    if sample is not None and (sample["diverse"] or not sample["confrontate"]):
        problems.append(f"specifiche del corpus non riprodotte dalle chiavi: {sample['diverse']}")
    dev, dev_info = dev_candidate_instances(args.dev_candidato, corpus_info["versione"])
    excluded: dict[str, set[str]] = {}
    excluded_info: dict[str, dict] = {}
    for path in escludi:
        digests, info = manifest_instances(path)
        if info["uguali_a_quelle_registrate"] is False:
            problems.append(f"{path}: istanze ricalcolate diverse da quelle registrate")
        name = f"insieme {path.parent.name}"
        if name in excluded:
            name = f"insieme {path}"
        excluded[name] = digests
        excluded_info[name] = info
    excluded["dev di candidato-3"] = dev
    excluded_info["dev di candidato-3"] = {**dev_info, "dentro_il_corpus_v4": len(dev & corpus)}
    excluded["corpus v4"] = corpus
    excluded_info["corpus v4"] = {**corpus_info, "campione_shard": sample}
    print(f"esclusioni: {', '.join(f'{k} {len(v)}' for k, v in excluded.items())} ({time.time() - t0:.0f} s)", flush=True)

    records, pngs, stats, used, extra = generate(args, excluded, historical, log=lambda s: print(s, flush=True))
    separation = separation_report(records, excluded)
    if not separation["vuote"]:
        problems.append(f"separazione: {separation}")
    checks = pair_checks(records)
    if not checks["ok"]:
        problems.append(f"controlli delle coppie: {checks['problemi']}")
    write_scene_tsv(args.out / "scene.tsv", records)
    with open(args.out / "coppie.jsonl", "x", encoding="utf-8") as fh:
        for p in records:
            fh.write(json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n")
    packages = {}
    for split in EVAL_SPLITS:
        recs = [p for p in records if p["insieme"] == split]
        if not recs:
            continue
        packages[split] = blind_package(split, recs, pngs, args.out, args.chiave)
        package_problems = check_package(split, args.out, args.chiave, recs, pngs)
        packages[split]["controlli"] = package_problems or "superati"
        problems.extend(package_problems)
    fonts = base.font_records(extra["fonts"])
    for f in fonts:
        if f["famiglia"] not in base.FONT_FAMILIES:
            problems.append(f"font inatteso: {f['famiglia']} {f['stile']} ({f['percorso']})")
    counts = summary(records, stats["tried"], stats["discards"], stats["shortfalls"], stats["targets"])
    files = sorted(p for p in args.out.rglob("*") if p.is_file())
    key_files = sorted(p for p in args.chiave.rglob("*") if p.is_file())
    code_files = ("scripts/pilota1_insiemi.py", "scripts/pilota1_sviluppo.py", "scripts/synth_candidate.py",
                  "src/limite_vl/pilota1.py", "src/limite_vl/pilota1_correttore.py", "src/limite_vl/synth.py",
                  "src/limite_vl/synth_check.py", "src/limite_vl/cieco.py", "src/limite_vl/provenance.py")
    manifest = {
        "nome": args.out.name, "job_id": os.environ.get("SLURM_JOB_ID"),
        "scopo": "insiemi del pilota 1 per il confronto dei tre encoder: addestramento, sviluppo e riservato",
        "scheda": SCHEDA, "esito": "conforme" if not problems else "non conforme", "problemi": problems,
        "generatore": {"modulo": "limite_vl.synth", "versione": args.versione, "default": synth.GENERATOR_VERSION,
                       "compiti": list(pilota1.TASKS), "esclusi": "function/exists e ogni altro compito"},
        "codice": {**provenance.code_identity(ROOT), "sha256": {n: provenance.sha256_file(ROOT / n) for n in code_files}},
        "ambiente": base.environment(), "font": fonts,
        "regole": {"insiemi": {s: {"prefisso": f"{args.base}-{TAG[s]}-", "coppie_richieste": stats["targets"][s]}
                               for s in SPLITS},
                   "ordine_di_generazione": list(SPLITS), "celle": {t: ["/".join(map(str, c)) for c in pilota1.CELLS[t]]
                                                                   for t in pilota1.TASKS},
                   "R_coords": list(pilota1.COORD_RADII), "max_chiavi_per_coppia": args.max_chiavi,
                   "una_domanda_per_scena": True, "risposte": "aperte brevi, senza opzioni; coords in ordine (x, y)",
                   "incroci": "solo nel tratto visibile e disegnato (gold e controllo indipendente)",
                   "varianti": "le due varianti di una coppia nello stesso insieme"},
        "separazione": {"regola": "pilota1.instance_digest di entrambe le varianti; un solo insieme di istanze usate per "
                                  "tutti gli insiemi e i compiti; esclusioni sotto; prefissi diversi per insieme",
                        "esclusioni": excluded_info, "controllo_finale": separation},
        "controlli_coppie": checks, "insiemi": counts, "valutazione": packages,
        "file": [file_entry(args.out, p) for p in files if p.name != "manifest.json"],
        "file_chiave": [file_entry(args.chiave, p) for p in key_files],
        "durata_s": round(time.time() - t0, 1)}
    provenance.write_new_json(args.out / "manifest.json", manifest)
    for split in SPLITS:
        for task in pilota1.TASKS:
            c = counts[split][task]
            print(f"{split} {task}: {c['coppie']}/{c['richieste']} coppie, carenze {len(c['carenze'])}, chiavi "
                  f"{c['chiavi_provate']}, scarti {c['scarti']}", flush=True)
    print(f"separazione: {separation}", flush=True)
    print(f"ESITO: {manifest['esito']}; problemi: {problems or 'nessuno'} ({manifest['durata_s']} s) -> {args.out}",
          flush=True)
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
