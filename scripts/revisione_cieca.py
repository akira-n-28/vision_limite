#!/usr/bin/env python3
"""Pacchetto di revisione cieca dalle immagini di un insieme del pilota, con la chiave in una cartella a parte
(regola in limite_vl.cieco).

Legge il manifest di scripts/pilota1_sviluppo.py e i PNG elencati, con gli sha256 controllati. Assegna gli ID opachi con
un seme casuale (oppure --seme) e mescola l'ordine, con le due immagini di una coppia ad almeno --distanza-minima
posizioni. Scrive due cartelle nuove.

Nel pacchetto (--pacchetto), tutti con la stessa data di modifica:
- index.html, la revisione;
- verifica.html e test.js, l'autotest nel browser;
- app.js, logica.js e stile.css;
- dati/pacchetto.js, con le sole voci ID, immagine e domanda;
- immagini/<ID>.png e LEGGIMI.md.

Nella chiave (--chiave), fuori dal pacchetto:
- chiave.json e chiave.tsv: ID, posizione, scena, coppia, compito, variante, risposta attesa, originale e sha256;
- seme, verifiche della regola e sha256 dei file del pacchetto;
- esito del test JavaScript, se c'è jsc;
- LEGGIMI.md.

Esce con 1 se una verifica non passa. Gira sul portatile, con la sola libreria standard.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from limite_vl import cieco  # noqa: E402

WEB_DIR = ROOT / "scripts" / "revisione_cieca_web"
WEB = ("index.html", "verifica.html", "app.js", "logica.js", "test.js", "stile.css")
DATA_FILE = "dati/pacchetto.js"
FIXED = set(WEB) | {DATA_FILE, "LEGGIMI.md"}
FORMATO = "revisione-cieca/1"
JSC = ("/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc",)


def items_from_manifest(path: Path) -> tuple[dict, list[dict]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    items = []
    for p in manifest["coppie"]:
        for v in p["varianti"]:
            src = (path.parent / v["png"]["file"]).resolve()
            digest = hashlib.sha256(src.read_bytes()).hexdigest()
            if digest != v["png"]["sha256"]:
                raise SystemExit(f"{src}: sha256 {digest[:16]} diverso dal manifest")
            items.append({"scena": v["scena"], "coppia": p["coppia"], "compito": p["compito"], "variante": v["variante"],
                          "risposta": v["domanda"]["risposta"], "domanda": v["domanda"]["testo"], "sorgente": str(src),
                          "sha256": digest})
    return manifest, items


def scheda(index_html: str) -> str:
    """Blocco della scheda di index.html, da copiare identico in verifica.html."""
    m = re.search(r"<!-- SCHEDA INIZIO -->\n(.*?)<!-- SCHEDA FINE -->", index_html, re.S)
    if not m:
        raise SystemExit("index.html senza i marcatori della scheda")
    return m.group(1)


def jsc_path() -> str | None:
    return shutil.which("jsc") or next((p for p in JSC if Path(p).is_file()), None)


def run_js(package: Path, jsc: str) -> dict:
    """Autotest di test.js con jsc, sul pacchetto scritto, con il DOM finto di revisione_cieca_web/jsc. Gli elementi sono
    quelli del blocco della scheda, lo stesso che verifica.html usa nel browser."""
    ids = re.findall(r'\bid="([^"]+)"', scheda((package / "index.html").read_text(encoding="utf-8")))
    with tempfile.TemporaryDirectory() as tmp:
        id_file = Path(tmp) / "id_pagina.js"
        id_file.write_text("var ID_PAGINA = " + json.dumps(ids) + ";\n", encoding="utf-8")
        cmd = [jsc, str(id_file), str(WEB_DIR / "jsc/ambiente.js"), str(package / DATA_FILE), str(package / "logica.js"),
               str(package / "app.js"), str(package / "test.js"), str(WEB_DIR / "jsc/esegui.js")]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    text = out.stdout + out.stderr
    m = re.search(r"ESITO JS: (\d+)/(\d+)", text)
    ok = out.returncode == 0 and m is not None and m.group(1) == m.group(2) and "FAIL" not in text
    return {"ok": ok, "jsc": jsc, "esito": m.group(0) if m else None, "uscita": text.strip().splitlines()}


def ids_used(js: str) -> set[str]:
    return set(re.findall(r'\$\("([^"]+)"\)', js)) | set(re.findall(r'ascolta\("([^"]+)"', js))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True, help="manifest.json di scripts/pilota1_sviluppo.py")
    ap.add_argument("--pacchetto", type=Path, required=True, help="cartella nuova del pacchetto per il revisore")
    ap.add_argument("--chiave", type=Path, required=True, help="cartella nuova della chiave, fuori dal pacchetto")
    ap.add_argument("--seme", type=int, help="seme degli ID e dell'ordine (default: casuale, registrato nella chiave)")
    ap.add_argument("--distanza-minima", type=int, default=10, help="posizioni fra le due immagini di una coppia")
    args = ap.parse_args()
    package, keydir = args.pacchetto.resolve(), args.chiave.resolve()
    for d in (package, keydir):
        if d.exists():
            raise SystemExit(f"{d} esiste già: scegliere una cartella nuova")
    if package in keydir.parents or keydir in package.parents or package == keydir:
        raise SystemExit("pacchetto e chiave devono stare in cartelle separate, nessuna dentro l'altra")

    manifest, items = items_from_manifest(args.manifest.resolve())
    seed = args.seme if args.seme is not None else secrets.randbits(64)
    visible, key = cieco.blind(items, seed, args.distanza_minima)
    package_id = hashlib.sha256(f"{seed}/pacchetto".encode()).hexdigest()[:8]
    created = datetime.now().astimezone()

    package.mkdir(parents=True)
    for name in WEB:
        shutil.copyfile(WEB_DIR / name, package / name)
    index = (package / "index.html").read_text(encoding="utf-8")
    verifica = (package / "verifica.html").read_text(encoding="utf-8")
    (package / "verifica.html").write_text(verifica.replace("<!-- SCHEDA -->", scheda(index)), encoding="utf-8")
    (package / "dati").mkdir()
    (package / DATA_FILE).write_text("window.REVISIONE_DATI = " + json.dumps(
        {"formato": FORMATO, "pacchetto": package_id, "voci": visible}, ensure_ascii=False, indent=1) + ";\n",
        encoding="utf-8")
    readme = (WEB_DIR / "LEGGIMI.md").read_text(encoding="utf-8")
    (package / "LEGGIMI.md").write_text(readme.replace("{N}", str(len(visible))).replace("{PACCHETTO}", package_id)
                                        .replace("{DATA}", created.strftime("%Y-%m-%d alle %H:%M")), encoding="utf-8")
    cieco.write_images(package, key)
    cieco.set_times(package, float(int(time.time()) // 60 * 60))

    checks = cieco.verify(package, visible, key, items, args.distanza_minima, FIXED, DATA_FILE)
    used = ids_used((package / "app.js").read_text(encoding="utf-8"))
    for page in ("index.html", "verifica.html"):
        present = set(re.findall(r'\bid="([^"]+)"', (package / page).read_text(encoding="utf-8")))
        checks[f"elementi_della_pagina_{page}"] = {"ok": used <= present, "dettaglio": {"mancanti": sorted(used - present)}}
    jsc = jsc_path()
    js = run_js(package, jsc) if jsc else {"ok": None, "esito": "jsc assente: test JavaScript non eseguito"}
    if js["ok"] is not None:
        checks["test_javascript_jsc"] = {"ok": js["ok"], "dettaglio": js["esito"]}

    files = sorted(p for p in package.rglob("*") if p.is_file())
    sums = {p.relative_to(package).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    ok = all(c["ok"] for c in checks.values())
    keydir.mkdir(parents=True)
    record = {"formato": "revisione-cieca-chiave/1", "pacchetto": package_id, "creato": created.isoformat(timespec="seconds"),
              "esito": "conforme" if ok else "non conforme", "cartella_pacchetto": str(package),
              "file_da_aprire": "index.html", "seme": seed, "distanza_minima": args.distanza_minima,
              "regola": "limite_vl.cieco (ID opachi casuali dal seme, ordine mescolato, file col solo ID e data uniforme, "
                        "PNG senza metadati, voci mostrate con soli id/immagine/domanda, chiave separata)",
              "sorgente": {"manifest": str(args.manifest.resolve()),
                           "sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                           "job_id": manifest.get("job_id"), "insieme": manifest.get("nome"), "split": manifest.get("split")},
              "verifiche": checks, "test_javascript": js, "sha256_pacchetto": sums, "voci": key}
    (keydir / "chiave.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    with open(keydir / "chiave.tsv", "w", encoding="utf-8") as fh:
        fh.write("\t".join(cieco.KEY_FIELDS) + "\n")
        for k in key:
            fh.write("\t".join(str(k[f]) for f in cieco.KEY_FIELDS) + "\n")
    with open(keydir / "SHA256SUMS-pacchetto", "w", encoding="utf-8") as fh:
        fh.writelines(f"{d}  {name}\n" for name, d in sums.items())
    (keydir / "LEGGIMI.md").write_text(
        f"# Chiave della revisione cieca `{package_id}`\n\n"
        "Non mostrarla al revisore prima che abbia consegnato le risposte: lega ogni ID opaco a scena, coppia, compito, "
        "variante e risposta attesa.\n\n"
        f"- Pacchetto: `{package}` (si apre `index.html`).\n"
        f"- Sorgente: `{args.manifest.resolve()}` (job {manifest.get('job_id')}).\n"
        f"- `chiave.json`: seme, regola, verifiche, sha256 dei file del pacchetto, voci della chiave.\n"
        "- `chiave.tsv`: una riga per immagine nell'ordine mostrato.\n"
        "- `SHA256SUMS-pacchetto`: dal pacchetto, `shasum -a 256 -c` su questo file.\n", encoding="utf-8")

    for name, c in checks.items():
        print(f"{'ok' if c['ok'] else 'NO'}  {name}: {json.dumps(c['dettaglio'], ensure_ascii=False)[:300]}")
    print(f"ESITO: {record['esito']}; pacchetto {package_id}; apri {package / 'index.html'}; chiave in {keydir}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
