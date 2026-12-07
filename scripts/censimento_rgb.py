#!/usr/bin/env python3
"""Censimento delle conversioni in RGB sulle immagini del progetto: rgb-su-bianco/1 (processing.to_rgb_v1, la to_rgb
fino al commit 0512c18) contro rgb-su-bianco/2 (processing.to_rgb corrente), immagine per immagine, prima di qualsiasi
altra trasformazione (rapporto correzioni-revisione-0512c18-50b1afa). Solo in un job SLURM CPU; ingressi in sola
lettura, uscite in una cartella nuova.

Sorgenti:
- mm1: ogni archivio .tar sotto --mm1 (data/f1/mm-1: png/addestramento.tar del training di C3 e immagini.tar dei
  pacchetti di valutazione), membro per membro;
- pannello: le immagini del pannello-v3 rilette dagli snapshot coi lettori di scripts/panel_index.py (benchmark_files,
  source_rows), gli stessi che hanno costruito l'indice. Copertura: ogni immagine deve ritrovare la propria voce
  dell'indice (--indice, data/decontam/pannello-v3/index.json) con lo stesso sha256 dei pixel nella /1, e nessuna voce
  con immagine deve restare senza immagine;
- pixmo: gli originali di PixMo-Cap non sono più sul cluster dopo il ripristino (resta lo shard, già convertito), quindi
  si leggono formato e modo registrati dall'inventario del job 30813 (--pixmo-inventario, records.jsonl.gz). La
  trasparenza a chiave non vi è registrata: per i modi 1, L, RGB e P dei formati che la ammettono il conteggio dice
  solo quanti originali andrebbero riletti.

Per ogni immagine: formato, modo, dimensioni, tipo della chiave di trasparenza, modo della palette e, per i PNG,
profondità, tipo di colore e tRNS dall'intestazione; classe a rischio (classe_rischio: i casi in cui to_rgb segue un
ramo diverso da to_rgb_v1); poi le due conversioni sui pixel decodificati e l'esito: uguale, diverso, errore della /2,
errore della /1, errore di entrambe, illeggibile. Il confronto dei pixel decide; la classe serve a controllare che la
regola non lasci fuori nessun caso (diverso o errore senza classe = incoerenza, riportata). Per le immagini diverse:
sha256 dei pixel nelle due convenzioni, pHash e distanza di Hamming, quota di pixel cambiati e differenza massima.

Uscite in --out (nuova): censimento.json (conteggi per sorgente e contenitore, copertura del pannello, inventario di
PixMo, identità del codice) e casi.jsonl (una riga per immagine a rischio, diversa, in errore o illeggibile).

    srun $RUN_PYTHON -u -B scripts/censimento_rgb.py --out DIR --mm1 data/f1/mm-1 \\
        --indice data/decontam/pannello-v3/index.json --pixmo-inventario .../records.jsonl.gz [--workers 8]
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import struct
import sys
import tarfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from limite_vl.decontam import phash, pixel_sha256  # noqa: E402
from limite_vl.processing import GRAY16_MODES, RGB_CONVENTION, RGB_CONVENTION_V1, to_rgb, to_rgb_v1  # noqa: E402
from limite_vl.provenance import code_identity, write_new_json  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
SCHEMA = "censimento-rgb/1"
PNG_SIG = b"\x89PNG\r\n\x1a\n"
PNG_COLORE = {0: "grigio", 2: "RGB", 3: "palette", 4: "grigio+alfa", 6: "RGBA"}
TAR_BLOCCO = 2000  # membri per unità di lavoro negli archivi grandi
# modi che la /2 tratta diversamente dalla /1 a prescindere dalla chiave (nell'inventario di PixMo)
MODI_A_RISCHIO = (*GRAY16_MODES, "I", "F", "La", "PA", "RGBa")
# modi in cui la /2 cambia solo con una chiave di trasparenza (1, L, RGB) o una palette RGBA (P), nei formati che le
# ammettono: l'inventario di PixMo non registra né l'una né l'altra
MODI_CON_CHIAVE = ("1", "L", "RGB", "P")
FORMATI_CON_CHIAVE = ("PNG", "GIF", "WEBP", "TIFF", "BMP", "ICO", "PPM")


def png_header(data: bytes) -> dict | None:
    """Profondità, tipo di colore e presenza di tRNS dai chunk prima di IDAT; None se non è un PNG."""
    if not data.startswith(PNG_SIG):
        return None
    pos, depth, ctype, trns = 8, None, None, False
    while pos + 8 <= len(data):
        n, kind = struct.unpack(">I4s", data[pos:pos + 8])
        if kind == b"IHDR" and pos + 18 <= len(data):
            depth, ctype = data[pos + 16], data[pos + 17]
        elif kind == b"tRNS":
            trns = True
        elif kind in (b"IDAT", b"IEND"):
            break
        pos += 12 + n
    return {"profondita": depth, "colore": PNG_COLORE.get(ctype, ctype), "trns": trns}


def classe_rischio(im: Image.Image) -> str | None:
    """Ramo di to_rgb diverso da quello di to_rgb_v1 (None = stesso codice: convert("RGB") o composizione su bianco
    di RGBA, LA e P con chiave in entrambe). Una classe non implica pixel diversi: una chiave che nessun pixel usa o una
    palette RGBA tutta opaca danno la stessa immagine."""
    mode, key = im.mode, im.info.get("transparency")
    if mode in ("I", "F", "La"):
        return f"errore-{mode}"
    if mode in GRAY16_MODES:
        return "grigio-16" if key is None else "grigio-16-chiave"
    if mode in ("1", "L", "RGB") and key is not None:
        return f"chiave-{mode}"
    if mode in ("PA", "RGBa"):
        return mode
    if mode == "P" and key is None and im.palette is not None and im.palette.mode == "RGBA":
        return "palette-RGBA"
    return None


def _converti(fn, im: Image.Image):
    try:
        return fn(im), None
    except Exception as exc:  # noqa: BLE001 - l'errore è un esito del censimento
        return None, f"{type(exc).__name__}: {exc}"[:200]


def esamina(data: bytes) -> dict:
    """Esame di un'immagine dai suoi byte: intestazione, classe, le due conversioni e l'esito."""
    out: dict = {"byte": len(data)}
    hdr = png_header(data)
    if hdr:
        out["png"] = hdr
    try:
        with Image.open(io.BytesIO(data)) as im:
            out.update(formato=im.format, modo=im.mode, dimensioni=[im.width, im.height],
                       chiave=(type(im.info["transparency"]).__name__ if "transparency" in im.info else None),
                       palette=(im.palette.mode if im.mode in ("P", "PA") and im.palette is not None else None))
            im.load()
            out["rischio"] = classe_rischio(im)  # dopo load: per alcuni formati la palette si completa qui
            v1, e1 = _converti(to_rgb_v1, im)
            v2, e2 = _converti(to_rgb, im)
    except Exception as exc:  # noqa: BLE001 - come gli indici: illeggibile, col motivo
        out["esito"] = "illeggibile"
        out["errore"] = f"{type(exc).__name__}: {exc}"[:200]
        return out
    if v1 is not None:
        out["sha_v1"] = pixel_sha256(v1)
    if e1 and e2:
        out.update(esito="errore-entrambe", errore_v1=e1, errore_v2=e2)
    elif e2:
        out.update(esito="errore-v2", errore_v2=e2)
    elif e1:
        out.update(esito="errore-v1", errore_v1=e1)
    elif v1.size == v2.size and v1.tobytes() == v2.tobytes():
        out["esito"] = "uguale"
    else:
        out["esito"] = "diverso"
        a, b = np.asarray(v1, dtype=np.int16), np.asarray(v2, dtype=np.int16)
        h1, h2 = phash(v1), phash(v2)
        out["diff"] = {"sha_v2": pixel_sha256(v2), "phash_v1": f"{h1:016x}", "phash_v2": f"{h2:016x}",
                       "hamming": (h1 ^ h2).bit_count()}
        if a.shape == b.shape:
            changed = np.any(a != b, axis=-1)
            out["diff"].update(quota_pixel_cambiati=round(float(changed.mean()), 6),
                               max_abs=int(np.abs(a - b).max()))
    return out


def chiave_formato(e: dict) -> str:
    png = e.get("png")
    parti = [str(e.get("formato")), str(e.get("modo"))]
    if png:
        parti.append(f"png {png['colore']}/{png['profondita']}" + (" tRNS" if png["trns"] else ""))
    if e.get("chiave"):
        parti.append(f"chiave {e['chiave']}")
    if e.get("palette"):
        parti.append(f"palette {e['palette']}")
    return " | ".join(parti)


def accumula(acc: dict, ident: dict, e: dict) -> None:
    acc["immagini"] += 1
    acc["formati"][chiave_formato(e)] += 1
    acc["esiti"][e["esito"]] += 1
    r = e.get("rischio")
    acc["rischio"][r or "-"] += 1
    acc["rischio_esito"][f"{r or '-'} -> {e['esito']}"] += 1
    if r or e["esito"] != "uguale":
        acc["casi"].append({**ident, **{k: v for k, v in e.items()}})


def nuovo_acc() -> dict:
    return {"immagini": 0, "formati": Counter(), "esiti": Counter(), "rischio": Counter(), "rischio_esito": Counter(),
            "casi": []}


# ---------------------------------------------------------------- mm-1: archivi tar
def membri_tar(path: Path) -> list[tuple[str, int, int]]:
    with tarfile.open(path) as tar:
        return [(m.name, m.offset_data, m.size) for m in tar.getmembers() if m.isfile()]


def unita_tar(task: tuple) -> dict:
    sorgente, path, members = task
    acc = nuovo_acc()
    with open(path, "rb") as fh:
        for name, offset, size in members:
            fh.seek(offset)
            e = esamina(fh.read(size))
            accumula(acc, {"sorgente": sorgente, "contenitore": str(path), "membro": name}, e)
    return {"sorgente": sorgente, "contenitore": str(path), **acc}


def compiti_mm1(root: Path) -> list[tuple]:
    tasks = []
    for path in sorted(root.rglob("*.tar")):
        members = membri_tar(path)
        for i in range(0, max(len(members), 1), TAR_BLOCCO):
            tasks.append(("mm1", str(path), members[i:i + TAR_BLOCCO]))
    return tasks


# ---------------------------------------------------------------- pannello-v3: lettori di panel_index
def unita_pannello(task: tuple) -> dict:
    import panel_index as P

    benchmark, rel = task
    acc = nuovo_acc()
    letti = []  # (id della voce, sha256 dei pixel nella /1) per la copertura
    for item, _, images, _, _ in P.source_rows(benchmark, rel):
        for pos, data in enumerate(images):
            ident = item if len(images) == 1 else f"{item}#{pos}"
            e = esamina(data)
            letti.append((ident, e.get("sha_v1")))
            accumula(acc, {"sorgente": "pannello", "contenitore": f"{benchmark}/{rel}", "membro": ident}, e)
    return {"sorgente": "pannello", "contenitore": f"{benchmark}/{rel}", "benchmark": benchmark, "file": rel,
            "letti": letti, **acc}


def compiti_pannello() -> tuple[list[tuple], list[str]]:
    import panel_index as P

    tasks, missing = [], []
    for name in [*P.BENCHMARKS, "mvmath", "unimer_test"]:  # i JSONL sono di solo testo
        files, absent = P.benchmark_files(name)
        missing += [f"{name}: {f}" for f in absent]
        tasks += [(name, f) for f in files]
    return tasks, missing


def copertura_pannello(indice: dict, risultati: list[dict]) -> dict:
    """Ogni voce con immagine dell'indice ritrovata una volta, con lo stesso sha256 dei pixel nella /1."""
    attese = {}
    for it in indice["items"]:
        if it.get("pos") is not None:
            attese[(it["benchmark"], it["file"], it["id"])] = it.get("pixel_sha256")
    trovate, diverse, extra, doppie = set(), [], [], []
    for res in risultati:
        for ident, sha in res["letti"]:
            k = (res["benchmark"], res["file"], ident)
            if k in trovate:
                doppie.append("/".join(k))
                continue
            trovate.add(k)
            if k not in attese:
                extra.append("/".join(k))
            elif attese[k] != sha:  # None == None per un'immagine illeggibile in entrambi
                diverse.append("/".join(k))
    mancanti = sorted("/".join(k) for k in set(attese) - trovate)
    ok = not (diverse or extra or doppie or mancanti)
    return {"voci_con_immagine": len(attese), "immagini_lette": sum(len(r["letti"]) for r in risultati),
            "ritrovate_con_lo_stesso_sha": len(trovate & set(attese)) - len(diverse), "sha_diversi": diverse[:50],
            "n_sha_diversi": len(diverse), "extra": extra[:50], "n_extra": len(extra), "doppie": doppie[:50],
            "mancanti": mancanti[:50], "n_mancanti": len(mancanti), "conforme": ok}


# ---------------------------------------------------------------- PixMo: inventario del job 30813
def pixmo_da_inventario(path: Path) -> dict:
    formati, a_rischio, da_rileggere, letture = Counter(), [], Counter(), Counter()
    righe = 0
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            righe += 1
            rec = json.loads(line)
            o = rec.get("originale") or {}
            letture[o.get("lettura") or "-"] += 1
            fmt, mode = o.get("formato") or "-", o.get("modo") or "-"
            formati[f"{fmt} | {mode}"] += 1
            if mode in MODI_A_RISCHIO:
                a_rischio.append({"chiave": rec.get("chiave"), "parquet": rec.get("parquet"), "formato": fmt,
                                  "modo": mode, "dimensioni": o.get("dimensioni"), "byte_sha256": o.get("byte_sha256"),
                                  "pixel_sha256_v1": o.get("pixel_sha256"), "phash_v1": o.get("phash"),
                                  "shard": rec.get("shard"), "esito_sharding": rec.get("esito_sharding")})
            elif mode in MODI_CON_CHIAVE and fmt in FORMATI_CON_CHIAVE:
                da_rileggere[f"{fmt} | {mode}"] += 1
    return {"inventario": str(path), "righe": righe, "letture": dict(letture), "formati": dict(formati.most_common()),
            "modi_a_rischio": a_rischio, "n_modi_a_rischio": len(a_rischio),
            "da_rileggere_per_la_chiave_o_la_palette": dict(da_rileggere.most_common()),
            "n_da_rileggere": sum(da_rileggere.values()),
            "nota": "originali non presenti sul cluster: classi dai modi registrati, pixel non confrontati"}


# ---------------------------------------------------------------- riepilogo
def riassumi(risultati: list[dict]) -> dict:
    per = {}
    for res in risultati:
        c = per.setdefault(res["contenitore"], {"immagini": 0, "formati": Counter(), "esiti": Counter(),
                                                "rischio": Counter(), "rischio_esito": Counter(), "casi": 0})
        c["immagini"] += res["immagini"]
        for k in ("formati", "esiti", "rischio", "rischio_esito"):
            c[k].update(res[k])
        c["casi"] += len(res["casi"])
    tot = {"immagini": 0, "formati": Counter(), "esiti": Counter(), "rischio": Counter(), "rischio_esito": Counter(),
           "casi": 0}
    for c in per.values():
        tot["immagini"] += c["immagini"]
        for k in ("formati", "esiti", "rischio", "rischio_esito"):
            tot[k].update(c[k])
        tot["casi"] += c["casi"]

    def plain(c):
        return {k: (dict(v.most_common()) if isinstance(v, Counter) else v) for k, v in c.items()}

    incoerenze = sum(n for k, n in tot["rischio_esito"].items() if k.startswith("- -> ") and k != "- -> uguale"
                     and k != "- -> illeggibile")
    return {"totale": plain(tot), "incoerenze_classe": incoerenze,
            "per_contenitore": {k: plain(v) for k, v in sorted(per.items())}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mm1", type=Path, help="cartella del mix (data/f1/mm-1)")
    ap.add_argument("--indice", type=Path, help="index.json di pannello-v3: rilegge il pannello e ne controlla la copertura")
    ap.add_argument("--pixmo-inventario", type=Path, help="records.jsonl.gz dell'inventario di PixMo-Cap (job 30813)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    args = ap.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("censimento_rgb.py va eseguito in un job SLURM")
    if args.out.exists() and any(args.out.iterdir()):
        sys.exit(f"{args.out} non è vuota")
    tasks, report = [], {"schema": SCHEMA, "job_id": os.environ.get("SLURM_JOB_ID"), "codice": code_identity(),
                         "convenzioni": {"v1": RGB_CONVENTION_V1, "v2": RGB_CONVENTION},
                         "args": {k: (str(v) if v is not None else None) for k, v in vars(args).items()}}
    if args.mm1:
        if not args.mm1.is_dir():
            sys.exit(f"{args.mm1}: cartella mancante")
        tasks += compiti_mm1(args.mm1)
    indice = None
    if args.indice:
        indice = json.loads(args.indice.read_text(encoding="utf-8"))
        if indice.get("convenzione_immagini") != RGB_CONVENTION_V1:
            sys.exit(f"{args.indice}: convenzione {indice.get('convenzione_immagini')!r}, attesa {RGB_CONVENTION_V1!r}")
        pt, missing = compiti_pannello()
        if missing:
            sys.exit("snapshot o file del pannello mancanti, nessun download nei job: " + "; ".join(missing))
        tasks += [("pannello", t) for t in pt]
    args.out.mkdir(parents=True, exist_ok=True)
    risultati = []
    with Pool(args.workers) as pool:
        for res in pool.imap_unordered(_esegui, tasks):
            risultati.append(res)
            print(f"{res['contenitore']}: {res['immagini']} immagini, esiti {dict(res['esiti'])}, "
                  f"classi {dict(res['rischio'])}", flush=True)
    for s in ("mm1", "pannello"):
        rs = [r for r in risultati if r["sorgente"] == s]
        if rs:
            report[s] = riassumi(rs)
    if indice is not None:
        report["pannello"]["copertura"] = copertura_pannello(indice, [r for r in risultati if r["sorgente"] == "pannello"])
    if args.pixmo_inventario:
        report["pixmo"] = pixmo_da_inventario(args.pixmo_inventario)
    casi = sorted((c for r in risultati for c in r["casi"]), key=lambda c: (c["sorgente"], c["contenitore"], c["membro"]))
    with open(args.out / "casi.jsonl", "x", encoding="utf-8") as fh:
        for c in casi:
            fh.write(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n")
    report["casi"] = len(casi)
    # conforme = letto tutto e, per il pannello, copertura esatta dell'indice. Le immagini diverse sono il risultato,
    # non un errore; un'incoerenza della classe (diversa o in errore senza classe) si riporta a parte: decidono i pixel
    report["conforme"] = indice is None or report["pannello"]["copertura"]["conforme"]
    write_new_json(args.out / "censimento.json", report)
    print(json.dumps({s: {"immagini": report[s]["totale"]["immagini"], "esiti": report[s]["totale"]["esiti"],
                          "classi": report[s]["totale"]["rischio"]} for s in ("mm1", "pannello") if s in report},
                     ensure_ascii=False))
    if "pixmo" in report:
        print(json.dumps({k: report["pixmo"][k] for k in ("righe", "n_modi_a_rischio", "n_da_rileggere")}))
    if indice is not None:
        print(json.dumps({k: v for k, v in report["pannello"]["copertura"].items() if not isinstance(v, list)}))
    sys.exit(0 if report["conforme"] else 1)


def _esegui(t: tuple) -> dict:
    return unita_pannello(t[1]) if t[0] == "pannello" else unita_tar(t)


if __name__ == "__main__":
    main()
