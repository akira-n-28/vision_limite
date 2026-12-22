"""Provenienza delle liste storiche esplicite e dei manifest, senza imporre le scelte di F1-clean."""
from __future__ import annotations

from pathlib import Path

from .provenance import file_entry


def family(shards: str) -> str | None:
    """Famiglia di una sorgente dal glob degli shard: la cartella dopo `shards/`."""
    parts = Path(shards).parts
    return parts[parts.index("shards") + 1] if "shards" in parts and parts.index("shards") + 1 < len(parts) else None


def _entry(path: str) -> dict:
    with open(path) as fh:
        lines = sum(1 for line in fh if line.strip())
    return {**file_entry(path), "lines": lines}


def provenance(specs: list[dict]) -> dict:
    """{sorgente: {"exclude": [...], "relabel": [...], "manifest": {...}}} con percorso, byte, sha256 e righe di ogni
    lista; per una sorgente con manifest delle ammissioni (limite_vl.manifest), manifest.json con lo split letto."""
    out = {}
    for spec in specs:
        entry = {"family": family(spec["shards"]),
                 "exclude": [_entry(p) for p in spec.get("exclude", [])],
                 "relabel": [_entry(p) for p in spec.get("relabel", [])]}
        if spec.get("manifest"):
            entry["manifest"] = {**file_entry(Path(spec["manifest"]) / "manifest.json"), "split": spec.get("split"),
                                 "sha256_dichiarato": spec.get("manifest_sha256")}
        out[spec["name"]] = entry
    return out
