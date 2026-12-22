#!/usr/bin/env python3
"""Crea snapshots/<commit>/<path> (link simbolici ai blob) per le specifiche di hf_manifest.py.

Solo operazioni sui metadati del filesystem (stat, symlink): va bene sul frontend.
Collega soltanto i file il cui blob esiste con la dimensione attesa; elenca i mancanti.

    scripts/link_hf_snapshot.py                       # tutte le specifiche
    scripts/link_hf_snapshot.py SPEC.json [SPEC.json]
Esce con codice 1 se qualche file manca.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # anche con python -I
from download_paths import destinazione, stato  # noqa: E402

STATE_DIR = stato()
SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def link_one(spec_path: Path) -> int:
    spec = json.loads(spec_path.read_text())
    repo_dir = destinazione(spec["cache_repo"])
    atteso = f'{spec["type"]}s--{spec["repo"].replace("/", "--")}'
    if repo_dir.name != atteso or repo_dir.parent.name != "hub":
        raise ValueError(f"cache incoerente con lo snapshot: {repo_dir}")
    commit = spec["commit"]
    if not SHA_RE.fullmatch(commit):
        raise ValueError(f"revisione non valida: {commit}")
    snap = destinazione(str(repo_dir / "snapshots" / commit))
    req = spec.get("requested_revision", "")
    if req and not SHA_RE.fullmatch(req):
        ref = destinazione(f"{repo_dir}/refs/{req}", repo_dir / "refs")
    for rel, meta in spec["files"].items():
        if not re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", meta["etag"]):
            raise ValueError(f"etag non valido: {rel}")
        destinazione(str(repo_dir / "blobs" / meta["etag"]))
        if not rel or str(Path(rel)) != rel or Path(rel).is_absolute() or ".." in Path(rel).parts or rel == ".":
            raise ValueError(f"percorso non valido: {rel}")
        destinazione(str((snap / rel).parent))
    missing = 0
    for rel, meta in sorted(spec["files"].items()):
        blob = repo_dir / "blobs" / meta["etag"]
        if not blob.is_file() or blob.stat().st_size != meta["size"]:
            print(f"  manca: {rel}")
            missing += 1
            continue
        link = snap / rel
        link.parent.mkdir(parents=True, exist_ok=True)
        target = os.path.relpath(blob, link.parent)
        if link.is_symlink():
            if os.readlink(link) == target:
                continue
            link.unlink()
        elif link.exists():
            print(f"  esiste un file non-link, lo lascio: {link}")
            missing += 1
            continue
        link.symlink_to(target)
    if req and not SHA_RE.fullmatch(req):
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text(commit)
    status = "completo" if missing == 0 else f"{missing} file mancanti"
    print(f"{spec['repo']}@{commit[:8]}: {status} -> {snap}")
    return missing


def main() -> None:
    specs = [Path(p) for p in sys.argv[1:]] or sorted((STATE_DIR / "snapshot-specs").glob("*.json"))
    if not specs:
        sys.exit("nessuna specifica trovata")
    missing = sum(link_one(p) for p in specs)
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
