"""Dati del primo run F1 per il trainer comune (scripts/pilota1_addestramento.py, formato di config `limite-vl-f1/1`),
dalla cartella scritta da scripts/f1_mix.py prepara:
- `selezione.jsonl`: una riga per scena di training, con la sola domanda scelta e la sua risposta;
- `png/addestramento.tar`: i PNG delle scene, col nome `<scena>.png`;
- `valutazione/<pacchetto>/ingressi.jsonl` e `immagini.tar`: pacchetti con ID opachi, senza risposte (le chiavi stanno
  in una cartella separata);
- `manifest.json`: sha256 di ogni file (`file`) ed esito della preparazione.

Le scene hanno gli stessi campi di quelle del pilota (pilota1_dati.scene_addestramento), quindi ordine, lotti, esempi,
PNG e verifica delle scene consumate sono quelli del pilota.

Solo libreria standard.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from . import f1_mix
from . import provenance

CAMPI_SELEZIONE = ("scena", "record_id", "gruppo", "famiglia", "compito", "capacita", "indice", "domanda", "risposta",
                   "opzioni", "membro", "sha256", "dimensioni")
PACCHETTI_F1 = ("f1-addestramento-campione", "f1-sviluppo-campione", "f1-sviluppo", "pilota-sviluppo-scambiate")
PACCHETTI_PILOTA = ("pilota-sviluppo", "pilota-sviluppo-neutre")  # dagli insiemi del job 31880


def scene_selezione(path: Path) -> tuple[list[dict], dict]:
    """(scene di training nell'ordine del file, conteggi). Errore per campi mancanti o in più, scene ripetute, compiti
    esclusi o sconosciuti, membro del tar diverso da <scena>.png."""
    scenes, problems = [], []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if tuple(sorted(row)) != tuple(sorted(CAMPI_SELEZIONE)):
                problems.append(f"riga {n}: campi {sorted(row)}")
                continue
            if row["scena"] in seen:
                problems.append(f"riga {n}: scena {row['scena']} ripetuta")
            seen.add(row["scena"])
            if row["compito"] in f1_mix.ESCLUSI or row["compito"] not in f1_mix.CAPACITA_DI:
                problems.append(f"riga {n}: compito {row['compito']}")
            if row["membro"] != f"{row['scena']}.png" or row["capacita"] != f1_mix.CAPACITA_DI.get(row["compito"]):
                problems.append(f"riga {n}: membro o capacità incoerenti")
            scenes.append(row)
    if problems:
        raise ValueError(f"{path}: {len(problems)} problemi, per esempio {problems[:3]}")
    counts = {"scene": len(scenes), "per_compito": dict(sorted(Counter(s["compito"] for s in scenes).items())),
              "per_capacita": dict(sorted(Counter(s["capacita"] for s in scenes).items())),
              "per_famiglia": dict(sorted(Counter(s["famiglia"] for s in scenes).items())),
              "immagini_distinte": len({s["sha256"] for s in scenes}), "gruppi": len({s["gruppo"] for s in scenes})}
    return scenes, counts


def verifica_file(cartella: Path, nomi) -> dict:
    """sha256 dei file indicati uguali al manifest della preparazione, che deve essere conforme."""
    manifest = json.loads((cartella / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("esito") != "conforme":
        raise ValueError(f"{cartella}/manifest.json: esito {manifest.get('esito')!r}")
    recorded = {f["file"]: f["sha256"] for f in manifest["file"]}
    out = {"manifest_sha256": provenance.sha256_file(cartella / "manifest.json"), "job_preparazione": manifest.get("job_id"),
           "file": {}}
    for name in nomi:
        digest = provenance.sha256_file(cartella / name)
        if recorded.get(name) != digest:
            raise ValueError(f"{name}: sha256 {digest[:16]} diverso dal manifest della preparazione")
        out["file"][name] = digest
    return out


def file_pacchetto(nome: str) -> tuple[str, str]:
    return f"valutazione/{nome}/ingressi.jsonl", f"valutazione/{nome}/immagini.tar"
