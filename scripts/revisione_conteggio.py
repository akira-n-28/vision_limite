#!/usr/bin/env python3
"""Pacchetto di revisione cieca dei conteggi (intersezioni del pilota 1), con la chiave in una cartella a parte (regola in
limite_vl.cieco), dalla selezione di scripts/pilota1_revisione_selezione.py (job CPU).

Il revisore vede un'immagine alla volta, alla risoluzione nativa, con la sola domanda, e risponde con un conteggio intero
oppure «indeterminabile» (pagina in scripts/revisione_conteggio_web/, stile.css da scripts/revisione_cieca_web/). ID
opachi e ordine vengono da un seme casuale (oppure --seme), con le due immagini di una coppia ad almeno
--distanza-minima posizioni. Coppie segnalate e di controllo sono mescolate: il motivo della selezione, le misure e le
risposte stanno solo nella chiave.

Nel pacchetto (--pacchetto), tutti con la stessa data di modifica: index.html, verifica.html e test.js (autotest),
app.js, logica.js, stile.css, dati/pacchetto.js con le sole voci ID, immagine e domanda, immagini/<ID>.png, LEGGIMI.md.

Nella chiave (--chiave), fuori dal pacchetto: chiave.json e chiave.tsv (ID, posizione, scena, coppia, variante,
risposta, motivo, transizione, misure, originale e sha256), seme, verifiche, sha256 dei file del pacchetto, esito del
test JavaScript con jsc, LEGGIMI.md.

Oltre alle verifiche di limite_vl.cieco, nei testi del pacchetto non devono comparire parole che rivelino la selezione
(`PAROLE_DELLA_SELEZIONE`). Esce con 1 se una verifica non passa. Gira sul portatile, con la sola libreria standard.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import secrets
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import revisione_cieca as rc  # noqa: E402  (scheda, jsc, run_js, ids_used)
from limite_vl import cieco, provenance  # noqa: E402

WEB_DIR = ROOT / "scripts" / "revisione_conteggio_web"
WEB = ("index.html", "verifica.html", "app.js", "logica.js", "test.js")
SHARED = {"stile.css": rc.WEB_DIR / "stile.css"}
DATA_FILE = "dati/pacchetto.js"
FIXED = set(WEB) | set(SHARED) | {DATA_FILE, "LEGGIMI.md"}
FORMATO = "revisione-conteggio/1"
PAROLE_DELLA_SELEZIONE = ("segnal", "motivo", "controllo ", "di controllo", "stretto", "stretti", "contatto", "angol",
                          "soglia", "limite", "31880", "31895", "transizion")
KEY_EXTRA = ("motivo", "transizione", "misure")


def items_from_selection(path: Path) -> tuple[dict, list[dict]]:
    sel = json.loads(path.read_text(encoding="utf-8"))
    if sel.get("esito") != "conforme":
        raise SystemExit(f"{path}: selezione non conforme ({sel.get('problemi')})")
    items = []
    for v in sel["voci"]:
        src = (path.parent / v["file"]).resolve()
        digest = hashlib.sha256(src.read_bytes()).hexdigest()
        if digest != v["sha256"]:
            raise SystemExit(f"{src}: sha256 {digest[:16]} diverso dalla selezione")
        items.append({"scena": v["scena"], "coppia": v["coppia"], "compito": v["compito"], "variante": v["variante"],
                      "risposta": v["risposta"], "domanda": v["domanda"], "sorgente": str(src), "sha256": digest,
                      "motivo": v["motivo"], "transizione": v["transizione"], "misure": v["misure"]})
    return sel, items


def selection_words(package: Path) -> dict:
    found = {}
    for p in sorted(package.rglob("*")):
        if p.is_file() and p.suffix != ".png":
            text = p.read_text(encoding="utf-8").lower()
            hits = [w for w in PAROLE_DELLA_SELEZIONE if w in text]
            if hits:
                found[p.relative_to(package).as_posix()] = hits
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selezione", type=Path, required=True, help="selezione.json di pilota1_revisione_selezione.py")
    ap.add_argument("--pacchetto", type=Path, required=True, help="cartella nuova del pacchetto per il revisore")
    ap.add_argument("--chiave", type=Path, required=True, help="cartella nuova della chiave, fuori dal pacchetto")
    ap.add_argument("--seme", type=int, help="seme degli ID e dell'ordine (default: casuale, registrato nella chiave)")
    ap.add_argument("--distanza-minima", type=int, default=4, help="posizioni fra le due immagini di una coppia")
    args = ap.parse_args()
    package, keydir = args.pacchetto.resolve(), args.chiave.resolve()
    for d in (package, keydir):
        if d.exists():
            raise SystemExit(f"{d} esiste già: scegliere una cartella nuova")
    if package in keydir.parents or keydir in package.parents or package == keydir:
        raise SystemExit("pacchetto e chiave devono stare in cartelle separate, nessuna dentro l'altra")

    sel, items = items_from_selection(args.selezione.resolve())
    seed = args.seme if args.seme is not None else secrets.randbits(64)
    visible, key = cieco.blind(items, seed, args.distanza_minima)
    extra = {it["scena"]: {k: it[k] for k in KEY_EXTRA} for it in items}
    for k in key:
        k.update(extra[k["scena"]])
    package_id = hashlib.sha256(f"{seed}/pacchetto-conteggio".encode()).hexdigest()[:8]
    created = datetime.now().astimezone()

    package.mkdir(parents=True)
    for name in WEB:
        shutil.copyfile(WEB_DIR / name, package / name)
    for name, src in SHARED.items():
        shutil.copyfile(src, package / name)
    index = (package / "index.html").read_text(encoding="utf-8")
    verifica = (package / "verifica.html").read_text(encoding="utf-8")
    (package / "verifica.html").write_text(verifica.replace("<!-- SCHEDA -->", rc.scheda(index)), encoding="utf-8")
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
    used = rc.ids_used((package / "app.js").read_text(encoding="utf-8"))
    for page in ("index.html", "verifica.html"):
        present = set(re.findall(r'\bid="([^"]+)"', (package / page).read_text(encoding="utf-8")))
        checks[f"elementi_della_pagina_{page}"] = {"ok": used <= present, "dettaglio": {"mancanti": sorted(used - present)}}
    words = selection_words(package)
    checks["nessuna_parola_della_selezione"] = {"ok": not words, "dettaglio": words}
    groups = {}
    for k in key:
        groups.setdefault(k["motivo"], set()).add(k["coppia"])
    checks["gruppi_mescolati"] = {"ok": len(groups) == 2 and len({len(v) for v in groups.values()}) == 1,
                                  "dettaglio": {g: len(v) for g, v in groups.items()}}
    jsc = rc.jsc_path()
    js = rc.run_js(package, jsc) if jsc else {"ok": None, "esito": "jsc assente: test JavaScript non eseguito"}
    if js["ok"] is not None:
        checks["test_javascript_jsc"] = {"ok": js["ok"], "dettaglio": js["esito"]}

    files = sorted(p for p in package.rglob("*") if p.is_file())
    sums = {p.relative_to(package).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    ok = all(c["ok"] for c in checks.values())
    keydir.mkdir(parents=True)
    fields = cieco.KEY_FIELDS + KEY_EXTRA
    record = {"formato": "revisione-conteggio-chiave/1", "pacchetto": package_id,
              "creato": created.isoformat(timespec="seconds"), "esito": "conforme" if ok else "non conforme",
              "codice": provenance.code_identity(ROOT),
              "cartella_pacchetto": str(package), "file_da_aprire": "index.html", "seme": seed,
              "distanza_minima": args.distanza_minima,
              "regola": "limite_vl.cieco (ID opachi casuali dal seme, ordine mescolato, file col solo ID e data uniforme, "
                        "PNG senza metadati, voci mostrate con soli id/immagine/domanda, chiave separata); coppie "
                        "segnalate e di controllo mescolate, motivo e misure solo nella chiave",
              "risposte_ammesse": "conteggio intero oppure «indeterminabile»",
              "sorgente": {"selezione": str(args.selezione.resolve()),
                           "sha256": hashlib.sha256(args.selezione.read_bytes()).hexdigest(), "job_id": sel.get("job_id"),
                           "seme_selezione": sel.get("seme"), "regola_selezione": sel.get("regola")},
              "verifiche": checks, "test_javascript": js, "sha256_pacchetto": sums, "voci": key}
    (keydir / "chiave.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    with open(keydir / "chiave.tsv", "w", encoding="utf-8") as fh:
        fh.write("\t".join(fields) + "\n")
        for k in key:
            fh.write("\t".join(json.dumps(k[f], ensure_ascii=False) if f == "misure" else str(k[f]) for f in fields) + "\n")
    with open(keydir / "SHA256SUMS-pacchetto", "w", encoding="utf-8") as fh:
        fh.writelines(f"{d}  {name}\n" for name, d in sums.items())
    (keydir / "LEGGIMI.md").write_text(
        f"# Chiave della revisione cieca dei conteggi `{package_id}`\n\n"
        "Non mostrarla al revisore prima che abbia consegnato le risposte: lega ogni ID opaco a scena, coppia, variante, "
        "risposta attesa, motivo della selezione (coppia segnalata o di controllo) e misure del controllo indipendente.\n\n"
        f"- Pacchetto: `{package}` (si apre `index.html`).\n"
        f"- Selezione: `{args.selezione.resolve()}` (job {sel.get('job_id')}).\n"
        "- `chiave.json`: seme, regola, verifiche, sha256 dei file del pacchetto, voci della chiave.\n"
        "- `chiave.tsv`: una riga per immagine nell'ordine mostrato.\n"
        "- `SHA256SUMS-pacchetto`: dal pacchetto, `shasum -a 256 -c` su questo file.\n", encoding="utf-8")

    for name, c in checks.items():
        print(f"{'ok' if c['ok'] else 'NO'}  {name}: {json.dumps(c['dettaglio'], ensure_ascii=False)[:300]}")
    print(f"ESITO: {record['esito']}; pacchetto {package_id}; apri {package / 'index.html'}; chiave in {keydir}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
