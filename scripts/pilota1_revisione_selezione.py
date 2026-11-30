#!/usr/bin/env python3
"""Selezione per la revisione visiva cieca delle intersezioni del pilota 1 (docs/SCHEDA_PILOTA_1.md §7.1.6): le coppie di
sviluppo con un incrocio stretto o un quasi contatto, mescolate poi sul portatile con coppie ordinarie di controllo
(scripts/revisione_conteggio.py).

- **Solo sviluppo, solo intersections.** Di coppie.jsonl si leggono le righe con `insieme == "sviluppo"` e
  `compito == "intersections"`; le altre si saltano dopo aver letto quei due campi. Le coppie segnalate del riservato
  restano intatte e non si leggono.
- **Segnalate:** almeno una variante con un angolo d'incrocio sotto --soglia-gradi (10°) o, senza incroci, una
  distanza minima fra i tratti sotto --soglia-px (5 px), misurati dal controllo indipendente del job 31880
  (`indipendente.angoli_incrocio_gradi`, `indipendente.distanza_minima_px`). Devono essere --attese (5), come nel
  rapporto del job 31880.
- **Controllo:** per ogni coppia segnalata una coppia non segnalata con la stessa transizione di risposte (a -> b), a
  caso col seme (casuale se manca, registrato), così risposte e conteggi hanno la stessa distribuzione nei due gruppi.
- **PNG** dal png/sviluppo.tar, con lo sha256 registrato; file e tar uguali al manifest degli insiemi.

Scrive in --out (cartella nuova): png/<scena>.png e selezione.json con seme, regola, soglie, misure, motivo, transizione,
domanda e risposta di ogni immagine. È materiale della chiave: il pacchetto per il revisore si costruisce sul portatile
e non mostra motivo, misure né risposte. Solo in un job CPU (slurm/pilota1_percorso_cpu.sbatch).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import secrets
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pilota1_addestramento as trainer  # noqa: E402  (verifica_file_insiemi)
from limite_vl import pilota1_dati as dati, provenance  # noqa: E402

FORMATO = "pilota1-revisione-intersezioni-selezione/1"


def misure(v: dict) -> dict:
    ind = v["indipendente"]
    return {"angoli_incrocio_gradi": ind.get("angoli_incrocio_gradi", []), "distanza_minima_px": ind.get("distanza_minima_px")}


def segnalata(pair: dict, gradi: float, px: float) -> bool:
    for v in pair["varianti"]:
        m = misure(v)
        if any(a < gradi for a in m["angoli_incrocio_gradi"]) or (m["distanza_minima_px"] is not None
                                                                   and m["distanza_minima_px"] < px):
            return True
    return False


def coppie_sviluppo_intersezioni(path: Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["insieme"] != "sviluppo" or row["compito"] != "intersections":
                continue
            out.append(row)
    return out


def scegli(pairs: list[dict], gradi: float, px: float, seed: int) -> tuple[list[dict], list[dict]]:
    flagged = [p for p in pairs if segnalata(p, gradi, px)]
    pool = sorted((p for p in pairs if not segnalata(p, gradi, px)), key=lambda p: p["coppia"])
    rng = random.Random(seed)
    controls = []
    for p in sorted(flagged, key=lambda p: p["coppia"]):
        same = [q for q in pool if q["transizione"] == p["transizione"] and q not in controls]
        controls.append(rng.choice(same or [q for q in pool if q not in controls]))
    return flagged, controls


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--insiemi", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seme", type=int)
    ap.add_argument("--soglia-gradi", type=float, default=10.0)
    ap.add_argument("--soglia-px", type=float, default=5.0)
    ap.add_argument("--attese", type=int, default=5)
    args = ap.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("pilota1_revisione_selezione.py va eseguito in un job SLURM")
    provenance.refuse_existing(args.out)
    ident = trainer.verifica_file_insiemi(args.insiemi, ("coppie.jsonl", "png/sviluppo.tar"))
    pairs = coppie_sviluppo_intersezioni(args.insiemi / "coppie.jsonl")
    seed = args.seme if args.seme is not None else secrets.randbits(64)
    flagged, controls = scegli(pairs, args.soglia_gradi, args.soglia_px, seed)
    problems = []
    if len(pairs) != 150:
        problems.append(f"{len(pairs)} coppie di sviluppo per intersections, attese 150")
    if len(flagged) != args.attese:
        problems.append(f"{len(flagged)} coppie segnalate, attese {args.attese} (rapporto del job 31880)")
    if [p["transizione"] for p in sorted(flagged, key=lambda p: p["coppia"])] != [q["transizione"] for q in controls]:
        problems.append("controlli con transizioni diverse dalle segnalate")
    items = []
    for group, ps in (("segnalata", flagged), ("controllo", controls)):
        for p in ps:
            for v in p["varianti"]:
                items.append({"scena": v["scena"], "coppia": p["coppia"], "compito": p["compito"], "variante": v["variante"],
                              "domanda": v["domanda"], "risposta": v["risposta"], "motivo": group,
                              "transizione": p["transizione"], "misure": misure(v), "membro": v["png"]["membro"],
                              "sha256": v["png"]["sha256"], "dimensioni": v["png"]["dimensioni"]})
    (args.out / "png").mkdir(parents=True)
    want = {it["membro"]: it for it in items}
    with tarfile.open(args.insiemi / "png/sviluppo.tar") as tar:
        for member in tar:
            it = want.get(member.name)
            if it is None:
                continue
            data = tar.extractfile(member).read()
            if dati.sha256_bytes(data) != it["sha256"]:
                problems.append(f"{member.name}: sha256 diverso")
            (args.out / "png" / f"{it['scena']}.png").write_bytes(data)
            it["file"] = f"png/{it['scena']}.png"
    missing = [it["scena"] for it in items if "file" not in it]
    if missing:
        problems.append(f"PNG mancanti: {missing}")
    record = {"formato": FORMATO, "job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT),
              "insiemi": ident, "seme": seed,
              "regola": {"insieme": "sviluppo", "compito": "intersections", "soglia_gradi": args.soglia_gradi,
                         "soglia_px": args.soglia_px,
                         "segnalata": "almeno una variante con un angolo d'incrocio < soglia_gradi o, senza incroci, "
                                      "distanza minima fra i tratti < soglia_px (controllo indipendente del job 31880)",
                         "controllo": "una coppia non segnalata con la stessa transizione per ogni segnalata, a caso "
                                      "col seme", "riservato": "non letto"},
              "coppie_sviluppo_intersections": len(pairs), "segnalate": [p["coppia"] for p in flagged],
              "controlli": [p["coppia"] for p in controls], "voci": items,
              "esito": "conforme" if not problems else "non conforme", "problemi": problems}
    provenance.write_new_json(args.out / "selezione.json", record)
    for p in flagged:
        print(f"segnalata {p['coppia']} {p['transizione']}: " + "; ".join(
            f"{v['variante']} {misure(v)}" for v in p["varianti"]), flush=True)
    print(f"controlli: {[p['coppia'] for p in controls]}", flush=True)
    print(f"ESITO: {record['esito']}; {len(items)} immagini; problemi {problems or 'nessuno'} -> {args.out}", flush=True)
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
