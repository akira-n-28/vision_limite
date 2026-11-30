#!/usr/bin/env python3
"""Test della regola di cecità (limite_vl.cieco) e del pacchetto di revisione cieca (scripts/revisione_cieca.py).

Solo libreria standard: PNG costruiti qui, cartelle temporanee. Casi positivi (ID, ordine, PNG, insieme cieco verificato,
ingressi del modello) e negativi (nome con la variante, PNG con metadati, data diversa, campo in più, originale ripetuto,
identificativo in un file di testo); poi il costruttore su un manifest finto, col test JavaScript se c'è jsc."""
from __future__ import annotations

import hashlib
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from limite_vl import cieco  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILS.append(name)


def png(w: int, h: int, color: tuple[int, int, int], text: bytes | None = None) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + bytes(color) * w for _ in range(h))
    out = cieco.PNG_SIGNATURE + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    if text is not None:
        out += chunk(b"tEXt", text)
    return out + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def fake_items(folder: Path, pairs: int = 4) -> list[dict]:
    items = []
    for j in range(pairs):
        for k, v in enumerate("ab"):
            scene = f"pilota1-sviluppo-quadrant-{j:02d}-{v}"
            path = folder / f"{scene}.png"
            path.write_bytes(png(8 + j, 6, (10 * j, 40 * k, 200)))
            items.append({"scena": scene, "coppia": f"pilota1-sviluppo-quadrant-{j:02d}", "compito": "quadrant",
                          "variante": v, "risposta": ["first", "second"][k], "domanda": f"In which quadrant is point P{j}?",
                          "sorgente": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return items


def build(folder: Path, items: list[dict], seed: int = 3, gap: int = 2) -> tuple[Path, list, list]:
    root = folder / "pacchetto"
    visible, key = cieco.blind(items, seed, gap)
    root.mkdir()
    (root / "index.html").write_text("<p>Revisione</p>\n", encoding="utf-8")
    (root / "dati").mkdir()
    (root / "dati/pacchetto.js").write_text("window.REVISIONE_DATI = " + json.dumps(
        {"formato": "x", "pacchetto": "p", "voci": visible}) + ";\n", encoding="utf-8")
    cieco.write_images(root, key)
    cieco.set_times(root, 1_700_000_000.0)
    return root, visible, key


FIXED = {"index.html", "dati/pacchetto.js"}


def test_ids_and_order():
    rng = random.Random(0)
    ids = cieco.opaque_ids(500, rng)
    check("ID: 500 diversi, 5 caratteri dell'alfabeto", len(set(ids)) == 500
          and all(len(i) == 5 and set(i) <= set(cieco.ALPHABET) for i in ids))
    groups = [f"g{j // 2}" for j in range(60)]
    order = cieco.shuffled_order(groups, random.Random(1), 10)
    pos = {}
    for p, i in enumerate(order):
        pos.setdefault(groups[i], []).append(p)
    check("ordine: permutazione con i gruppi a distanza >= 10", sorted(order) == list(range(60))
          and min(max(v) - min(v) for v in pos.values()) >= 10)
    try:
        cieco.shuffled_order(["g", "g"], random.Random(0), 5, tries=50)
        impossible = False
    except RuntimeError:
        impossible = True
    check("ordine: distanza impossibile segnalata", impossible)


def test_png_chunks():
    check("PNG: chunk di un PNG semplice", cieco.png_chunks(png(2, 2, (0, 0, 0))) == ["IHDR", "IDAT", "IEND"])
    check("PNG: tEXt riconosciuto", "tEXt" in cieco.png_chunks(png(2, 2, (0, 0, 0), b"Comment\x00variante b")))
    try:
        cieco.png_chunks(b"non un png")
        bad = False
    except ValueError:
        bad = True
    check("PNG: file non PNG rifiutato", bad)


def test_blind_ok_and_leaks():
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        items = fake_items(folder)
        root, visible, key = build(folder, items)
        checks = cieco.verify(root, visible, key, items, 2, FIXED, "dati/pacchetto.js")
        check("insieme cieco: tutte le verifiche passano", all(c["ok"] for c in checks.values()),
              {k: v["dettaglio"] for k, v in checks.items() if not v["ok"]})
        check("insieme cieco: voci mostrate coi soli id, immagine, domanda",
              all(set(v) == set(cieco.VISIBLE_FIELDS) for v in visible))
        check("chiave: scena, coppia, variante e risposta per ogni ID", all(set(k) == set(cieco.KEY_FIELDS) for k in key))

        target = root / visible[0]["immagine"]
        leaky = target.with_name(f"{visible[0]['id']}-a.png")
        os.rename(target, leaky)
        c = cieco.verify(root, visible, key, items, 2, FIXED, "dati/pacchetto.js")
        check("negativo: un nome con la variante è segnalato", not c["nomi_e_percorsi"]["ok"])
        os.rename(leaky, target)

        original = target.read_bytes()
        target.write_bytes(png(3, 3, (1, 2, 3), b"Comment\x00x"))
        c = cieco.verify(root, visible, key, items, 2, FIXED, "dati/pacchetto.js")
        check("negativo: PNG con metadati testuali segnalato", not c["png_senza_metadati"]["ok"])
        check("negativo: byte diversi dall'originale segnalati", not c["originali_una_volta"]["ok"])
        target.write_bytes(original)
        cieco.set_times(root, 1_700_000_000.0)

        os.utime(root / "index.html", (1_700_000_100.0, 1_700_000_100.0))
        c = cieco.verify(root, visible, key, items, 2, FIXED, "dati/pacchetto.js")
        check("negativo: una data diversa è segnalata", not c["date_uniformi"]["ok"])
        cieco.set_times(root, 1_700_000_000.0)

        extra = [dict(v, compito="quadrant") for v in visible]
        (root / "dati/pacchetto.js").write_text("window.REVISIONE_DATI = " + json.dumps(
            {"formato": "x", "pacchetto": "p", "voci": extra}) + ";\n", encoding="utf-8")
        c = cieco.verify(root, visible, key, items, 2, FIXED, "dati/pacchetto.js")
        check("negativo: un campo in più nei dati mostrati è segnalato", not c["contenuti_mostrati"]["ok"])

        (root / "dati/pacchetto.js").write_text("window.REVISIONE_DATI = " + json.dumps(
            {"formato": "x", "pacchetto": "p", "voci": visible}) + ";\n", encoding="utf-8")
        (root / "index.html").write_text(f"<p>{items[3]['scena']}</p>\n", encoding="utf-8")
        c = cieco.verify(root, visible, key, items, 2, FIXED, "dati/pacchetto.js")
        check("negativo: un identificativo di scena in un file mostrato è segnalato", not c["contenuti_mostrati"]["ok"])

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        items = fake_items(folder)
        items[1] = dict(items[1], sorgente=items[0]["sorgente"], sha256=items[0]["sha256"])
        root, visible, key = build(folder, items)
        c = cieco.verify(root, visible, key, items, 2, FIXED, "dati/pacchetto.js")
        check("negativo: lo stesso originale due volte è segnalato", not c["originali_una_volta"]["ok"])


def test_model_inputs():
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        items = fake_items(folder)
        visible, key = cieco.blind(items, 11, 2)
        root = folder / "ingressi"
        root.mkdir()
        cieco.write_model_inputs(root, visible)
        cieco.write_images(root, key)
        cieco.set_times(root, 1_700_000_000.0)
        c = cieco.verify(root, visible, key, items, 2, {"ingressi.jsonl"}, "ingressi.jsonl")
        check("ingressi del modello: stessa regola, tutte le verifiche passano", all(x["ok"] for x in c.values()),
              {k: v["dettaglio"] for k, v in c.items() if not v["ok"]})


def test_builder():
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "scene").mkdir()
        items = fake_items(folder / "scene", pairs=6)
        pairs = {}
        for it in items:
            pairs.setdefault(it["coppia"], {"coppia": it["coppia"], "compito": it["compito"], "varianti": []})["varianti"].append(
                {"variante": it["variante"], "scena": it["scena"], "png": {"file": f"scene/{Path(it['sorgente']).name}",
                 "sha256": it["sha256"]}, "domanda": {"testo": it["domanda"], "risposta": it["risposta"]}})
        manifest = folder / "manifest.json"
        manifest.write_text(json.dumps({"nome": "prova", "split": "sviluppo", "job_id": "0", "coppie": list(pairs.values())}),
                            encoding="utf-8")
        out = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/revisione_cieca.py"), "--manifest", str(manifest),
                              "--pacchetto", str(folder / "rev"), "--chiave", str(folder / "rev-chiave"), "--seme", "7",
                              "--distanza-minima", "3"], capture_output=True, text=True)
        check("costruttore: esce con 0", out.returncode == 0, (out.stdout + out.stderr)[-1500:])
        if out.returncode != 0:
            return
        record = json.loads((folder / "rev-chiave/chiave.json").read_text(encoding="utf-8"))
        check("costruttore: chiave conforme e fuori dal pacchetto", record["esito"] == "conforme"
              and not (folder / "rev/chiave.json").exists())
        names = sorted(p.relative_to(folder / "rev").as_posix() for p in (folder / "rev").rglob("*") if p.is_file())
        check("costruttore: nel pacchetto solo pagina, dati e immagini con l'ID", all(
            n in {"index.html", "verifica.html", "app.js", "logica.js", "test.js", "stile.css", "LEGGIMI.md",
                  "dati/pacchetto.js"} or (n.startswith("immagini/") and len(Path(n).stem) == 5) for n in names), names)
        js = record["test_javascript"]
        check("costruttore: test JavaScript con jsc superato (o jsc assente)", js["ok"] in (True, None), js.get("esito"))


if __name__ == "__main__":
    test_ids_and_order()
    test_png_chunks()
    test_blind_ok_and_leaks()
    test_model_inputs()
    test_builder()
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
