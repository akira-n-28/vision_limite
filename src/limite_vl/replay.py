"""Lettori delle fonti testuali con chiavi di provenienza, senza scelta del replay."""
from __future__ import annotations

import json
from pathlib import Path


def load_deepscaler(path: Path) -> list[dict]:
    rows = json.loads(Path(path).read_text())
    if not isinstance(rows, list) or not rows or not {"problem", "answer"} <= set(rows[0]):
        raise ValueError(f"{path}: attesa una lista di oggetti con problem e answer")
    return [{"key": f"dsr-{i:06d}", "source": "deepscaler", "question": r["problem"], "answer": str(r["answer"]),
             "difficulty": None, "topic": None}
            for i, r in enumerate(rows)]


def load_deepmath(paths: list[Path]) -> list[dict]:
    import pyarrow.parquet as pq

    out = []
    for path in sorted(paths):
        table = pq.read_table(path, columns=["question", "final_answer", "difficulty", "topic"])
        stem = Path(path).name.split("-of-")[0].removeprefix("train-")  # train-00003-of-00010 -> 00003
        for i, r in enumerate(table.to_pylist()):
            out.append({"key": f"dm-{stem}-{i:05d}", "source": "deepmath", "question": r["question"],
                        "answer": str(r["final_answer"]), "difficulty": r["difficulty"], "topic": r["topic"]})
    return out


def load_problems(deepscaler: Path | None, deepmath: list[Path]) -> list[dict]:
    problems = (load_deepscaler(deepscaler) if deepscaler else []) + (load_deepmath(deepmath) if deepmath else [])
    keys = [p["key"] for p in problems]
    if len(set(keys)) != len(keys):
        raise ValueError("chiavi duplicate fra le sorgenti del replay")
    return problems
