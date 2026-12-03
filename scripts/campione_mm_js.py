#!/usr/bin/env python3
"""Autotest JavaScript della galleria del campione multimodale con jsc (JavaScriptCore del Mac), sul pacchetto scritto:
casi condivisi del correttore, gold accettati dalla loro regola, coppie e percorso dell'interfaccia con un DOM finto.

    python scripts/campione_mm_js.py rapporti/campione-mm-<job>/galleria

Stampa le righe dei controlli falliti e «ESITO JS: n/m»; esce con 1 se un controllo fallisce o jsc manca.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JSC = ("/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc",)
WEB = ROOT / "scripts" / "campione_mm_web"


def main() -> int:
    galleria = Path(sys.argv[1])
    jsc = shutil.which("jsc") or next((p for p in JSC if Path(p).is_file()), None)
    if jsc is None:
        print("jsc non trovato")
        return 1
    ids = re.findall(r'id="([^"]+)"', (galleria / "index.html").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        id_file = Path(tmp) / "id.js"
        id_file.write_text("var ID_PAGINA = " + repr(ids).replace("'", '"') + ";\n", encoding="utf-8")
        cmd = [jsc, str(id_file), str(WEB / "jsc" / "ambiente.js")] + [
            str(galleria / f) for f in ("dati/pacchetto.js", "dati/soluzioni.js", "dati/casi_correttore.js",
                                        "logica.js", "app.js", "test.js")] + [str(WEB / "jsc" / "esegui.js")]
        r = subprocess.run(cmd, capture_output=True, text=True)
    testo = r.stdout + r.stderr
    print(testo.strip())
    m = re.search(r"ESITO JS: (\d+)/(\d+)", testo)
    return 0 if m and m.group(1) == m.group(2) and r.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
