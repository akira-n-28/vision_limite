#!/usr/bin/env python3
"""Punteggio di un file di predizioni su un pacchetto multimodale del mix F1 (`mm-sviluppo`, `mm-sviluppo-stile-nuovo`,
`supplemento-32090`; scheda §17). È l'ingresso unico per le predizioni del modello (il file
predizioni/<pacchetto>-passo-<passo>.jsonl scritto dal trainer) e per i file di prova del collaudo.

- Legge la chiave del pacchetto da --chiave (cartella delle chiavi del mix, separata dai dati) e le predizioni nel
  formato del trainer (id, testo, eventualmente eos e token_generati).
- Regole e metriche in limite_vl.mm_punteggio: nomi ammessi dal contesto quando la chiave non ha opzioni, tolleranza
  relativa del 5% estremi inclusi sul «valore» del supplemento (gold zero: solo zero), confronto esatto altrove,
  stessa scrittura per le formule. PlotQA e UniMER si riportano separati.
- Con ID mancanti, duplicati o inattesi, o campi non ammessi, non emette metriche: scrive `valido: false` con i difetti
  ed esce con 2.

Scrive --out (JSON nuovo). Solo libreria standard.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from limite_vl import mm_punteggio, provenance  # noqa: E402


def leggi(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def valuta_file(pacchetto: str, chiave: Path, predizioni: Path) -> dict:
    key_file = chiave / pacchetto / "chiave.jsonl"
    out = mm_punteggio.punteggio(pacchetto, leggi(key_file), leggi(predizioni))
    out["file"] = {"chiave": {"percorso": str(key_file), "sha256": provenance.sha256_file(key_file)},
                   "predizioni": {"percorso": str(predizioni), "sha256": provenance.sha256_file(predizioni)}}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pacchetto", choices=sorted(mm_punteggio.GRUPPI), required=True)
    ap.add_argument("--chiave", type=Path, required=True, help="cartella delle chiavi del mix (data/f1/mm-1-chiave)")
    ap.add_argument("--predizioni", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    provenance.refuse_existing(args.out)
    res = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT),
           **valuta_file(args.pacchetto, args.chiave, args.predizioni)}
    provenance.write_new_json(args.out, res)
    if not res["valido"]:
        print(f"NON VALIDO: completezza {res['completezza']} -> {args.out}")
        return 2
    g = [k for k in res if k.startswith("per_") and "_e_" not in k and k != "per_id"][0]
    for a, m in res[g].items():
        print(f"{a}: {m['corretti']}/{m['n']} ({m['quota']:.3f}), IC95 [{m['ic95'][0]:.3f}, {m['ic95'][1]:.3f}]"
              + (f"; coppie {m['coppie']['corretti']}/{m['coppie']['n']}" if "coppie" in m else ""))
    print(f"VALIDO -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
