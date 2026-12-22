"""Identità e lettura di MMFineReason. Gli ID si ripetono fra sorgenti, la chiave include split e fonte."""
from __future__ import annotations

import re
from pathlib import Path


def mmfine_key(split: str, source: str | None, id_: object) -> str:
    source_tag = re.sub(r"[^A-Za-z0-9]+", "_", source or "nosource").strip("_")
    return f"{split}-{source_tag}-{id_}"


def split_of(path: Path) -> str:
    """`sft` o `rl` dal nome originale del parquet (percorsi dello snapshot, non dei blob)."""
    name = Path(path).name
    if "-" not in name or len(name.split("-")[0]) > 8:
        raise ValueError(f"{name}: serve il percorso dello snapshot (es. data/sft-00000-of-00193.parquet)")
    return name.split("-")[0]


def scan_problems(paths: list[Path]) -> list[dict]:
    """Prima passata: chiave, sorgente, pass_rate di Qwen3-VL-4B, file e riga, per i problemi con domanda,
    risposta e descrizione non vuote."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    out = []
    for path in paths:
        split = split_of(path)
        table = pq.read_table(path, columns=["id", "source", "pass_rate", "question", "answer", "caption"])
        ok = None
        for col in ("question", "answer", "caption"):
            filled = pc.fill_null(pc.greater(pc.utf8_length(pc.utf8_trim_whitespace(table[col])), 0), False)
            ok = filled if ok is None else pc.and_(ok, filled)
        ids, sources, rates = table["id"].to_pylist(), table["source"].to_pylist(), table["pass_rate"].to_pylist()
        for row, good in enumerate(ok.to_pylist()):
            if good:
                out.append({"key": mmfine_key(split, sources[row], ids[row]), "source_dataset": sources[row],
                            "qwen4b_pass_rate": rates[row], "file": str(path), "row": row})
        del table
    return out


def load_texts(chosen: list[dict]) -> list[dict]:
    """Seconda passata: domanda (senza il segnaposto <image>), risposta e descrizione dei problemi scelti."""
    import pyarrow.parquet as pq

    by_file: dict[str, list[dict]] = {}
    for p in chosen:
        by_file.setdefault(p["file"], []).append(p)
    out = []
    for path, items in by_file.items():
        table = pq.read_table(path, columns=["question", "answer", "caption"])
        rows = table.take([p["row"] for p in items]).to_pylist()
        for p, r in zip(items, rows):
            question = r["question"].replace("<image>", "").strip()
            if not question:  # la domanda era solo il segnaposto dell'immagine
                continue
            out.append({**{k: p[k] for k in ("key", "source_dataset", "qwen4b_pass_rate")},
                        "question": question, "answer": r["answer"].strip(), "caption": r["caption"].strip()})
        del table
    return out
