"""Percorsi dei trasferimenti. Nessun accesso alla rete, nessun import del venv."""
from __future__ import annotations

import os
import sys
from pathlib import Path

STORICA = Path("/home/prignano/vision_limite")
ROOT = Path(os.environ.get("PROJECT_ROOT") or os.environ.get("FETCH_ALLOWED_ROOT") or "/home/lebone/vision_limite")
ALLOWED = Path(os.environ.get("FETCH_ALLOWED_ROOT") or ROOT)
if (not ROOT.is_absolute() or ROOT == Path("/") or ".." in ROOT.parts or ROOT.is_relative_to(STORICA)
        or not ALLOWED.is_relative_to(ROOT) or ".." in ALLOWED.parts):
    raise ValueError(f"radice dei trasferimenti non valida: {ROOT}, {ALLOWED}")


def destinazione(nome: str, radice: Path = ALLOWED) -> Path:
    """Rimappa prima di qualsiasi stat. Rifiuta alias, traversal e link esterni anche per file già presenti."""
    p = Path(nome)
    if not p.is_absolute() or str(p) != nome or ".." in p.parts or any(c in nome for c in "\t\r\n"):
        raise ValueError(f"percorso ambiguo: {nome!r}")
    if p.is_relative_to(STORICA):
        p = ROOT / p.relative_to(STORICA)
    if not radice.is_absolute() or radice == Path("/") or not p.is_relative_to(radice) or p == radice:
        raise ValueError(f"fuori da {radice}: {nome}")
    if p.resolve() != ROOT.resolve() / p.relative_to(ROOT):
        raise ValueError(f"link nella destinazione: {p}")
    return p


def stato() -> Path:
    return destinazione(os.environ.get("FETCH_STATE_DIR") or os.environ.get("DATA_ROOT") or str(ROOT / "data"), ROOT)


def righe(manifest: Path):
    seen = {}
    with manifest.open() as f:
        for i, line in enumerate(f, 1):
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 5 or not all(fields[:3]):
                raise ValueError(f"{manifest}:{i}: riga TSV non valida")
            fields[1] = str(destinazione(fields[1]))
            identity = fields[2:4]
            if seen.setdefault(fields[1], identity) != identity:
                raise ValueError(f"{manifest}:{i}: dimensioni o digest discordanti per {fields[1]}")
            yield fields


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["stato"]:
            print(stato())
        elif len(sys.argv) == 3 and sys.argv[1] == "dest":
            print(destinazione(sys.argv[2]))
        elif len(sys.argv) == 3 and sys.argv[1] == "manifest":
            for row in righe(Path(sys.argv[2])):
                print("\t".join(row))
        else:
            sys.exit(2)
    except ValueError as exc:
        sys.exit(str(exc))
