#!/usr/bin/env python3
"""Test CPU di scripts/censimento_rgb.py su immagini costruite qui:
- esamina: intestazione PNG, classe e esito su ogni modo (RGB, RGBA, L, P con e senza chiave, GIF, JPEG RGB e CMYK,
  grigi a 16 bit con e senza chiave, chiave di 1, L e RGB usata e non usata, chiave a 16 bit in un PNG RGB a 16 bit,
  TIFF I e F, byte guasti); classe_rischio anche su PA e RGBa in memoria;
- archivi: unita_tar e compiti_mm1 (blocchi di membri), riassumi senza incoerenze;
- pannello: unita_pannello con un panel_index finto e copertura_pannello (conforme; sha diverso, voce mancante,
  immagine in più);
- PixMo: pixmo_da_inventario su un inventario finto;
- main con --mm1 e --pixmo-inventario in un sottoprocesso (SLURM_JOB_ID finto): uscite e codice d'uscita.
Solo numpy, Pillow e imagehash: sul portatile o in un job CPU."""
from __future__ import annotations

import gzip
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import types
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import censimento_rgb as C  # noqa: E402
from limite_vl.decontam import pixel_sha256  # noqa: E402
from limite_vl.processing import to_rgb_v1  # noqa: E402

FAILS: list[str] = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


def salva(image: Image.Image, fmt: str = "PNG", **kw) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format=fmt, **kw)
    return buf.getvalue()


def png_manuale(w, h, depth, ctype, rows, trns=None) -> bytes:
    def chunk(t, body):
        return struct.pack(">I", len(body)) + t + body + struct.pack(">I", zlib.crc32(t + body) & 0xFFFFFFFF)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, ctype, 0, 0, 0))
    if trns is not None:
        data += chunk(b"tRNS", trns)
    return data + chunk(b"IDAT", zlib.compress(b"".join(b"\x00" + r for r in rows))) + chunk(b"IEND", b"")


rng = np.random.default_rng(0)
rgba = Image.fromarray(rng.integers(0, 256, (12, 10, 4), dtype=np.uint8), "RGBA")
rgb = rgba.convert("RGB")
v16 = np.array([[0, 255, 256, 1000, 32768, 65280, 65535]], dtype=np.uint16)
p_trns = Image.new("P", (2, 1))
p_trns.putpalette([10, 20, 30, 200, 100, 50])
p_trns.putpixel((1, 0), 1)
gif = rgb.quantize(8)
CASI = {  # nome: (byte, classe attesa, esito atteso)
    "RGB": (salva(rgb), None, "uguale"),
    "RGBA": (salva(rgba), None, "uguale"),
    "L": (salva(rgb.convert("L")), None, "uguale"),
    "P": (salva(rgb.quantize(16)), None, "uguale"),
    "P con tRNS": (salva(p_trns, transparency=bytes([0, 128])), None, "uguale"),
    "GIF con trasparenza": (salva(gif, "GIF", transparency=0), None, "uguale"),
    "JPEG RGB": (salva(rgb, "JPEG", quality=90), None, "uguale"),
    "JPEG CMYK": (salva(rgb.convert("CMYK"), "JPEG", quality=90), None, "uguale"),
    "grigio a 16 bit": (salva(Image.fromarray(v16)), "grigio-16", "diverso"),
    "grigio a 16 bit con chiave": (salva(Image.fromarray(v16), transparency=1000), "grigio-16-chiave", "diverso"),
    "L con chiave usata": (salva(Image.fromarray(np.array([[0, 128, 255]], dtype=np.uint8)), transparency=0),
                           "chiave-L", "diverso"),
    "L con chiave non usata": (salva(Image.fromarray(np.array([[10, 128, 255]], dtype=np.uint8)), transparency=0),
                               "chiave-L", "uguale"),
    "RGB con chiave usata": (salva(Image.fromarray(np.array([[[0, 0, 0], [200, 100, 50]]], dtype=np.uint8)),
                                   transparency=(0, 0, 0)), "chiave-RGB", "diverso"),
    "1 con chiave": (salva(Image.fromarray(np.array([[0, 255]], dtype=np.uint8)).convert("1"), transparency=0),
                     "chiave-1", "diverso"),
    "RGB a 16 bit con chiave 65535": (png_manuale(2, 1, 16, 2, [struct.pack(">HHHHHH", 65535, 0, 0, 0, 0, 255)],
                                                  trns=struct.pack(">HHH", 65535, 0, 0)), "chiave-RGB", "errore-v2"),
    "TIFF I": (salva(Image.new("I", (3, 2), 30000), "TIFF"), "errore-I", "errore-v2"),
    "TIFF F": (salva(Image.new("F", (3, 2), 0.5), "TIFF"), "errore-F", "errore-v2"),
    "byte guasti": (b"\x89PNG\r\n\x1a\nguasto", None, "illeggibile"),
}

# ---------------------------------------------------------------- esamina
esami = {}
for nome, (data, classe, esito) in CASI.items():
    e = C.esamina(data)
    esami[nome] = e
    check(f"esamina {nome}: classe {classe}, esito {esito}", e.get("rischio") == classe and e["esito"] == esito,
          f"{e.get('rischio')}, {e['esito']}, {e.get('errore') or e.get('errore_v2') or ''}")
e = esami["grigio a 16 bit"]
check("intestazione PNG del grigio a 16 bit", e["png"] == {"profondita": 16, "colore": "grigio", "trns": False}
      and e["modo"].startswith("I;16"), e.get("png"))
check("intestazione PNG con chiave: tRNS", esami["grigio a 16 bit con chiave"]["png"]["trns"] is True)
check("PNG RGB a 16 bit: profondità 16 e chiave tuple", esami["RGB a 16 bit con chiave 65535"]["png"]["profondita"] == 16
      and esami["RGB a 16 bit con chiave 65535"]["chiave"] == "tuple")
d = esami["L con chiave usata"]["diff"]
check("diverso: quota dei pixel cambiati, differenza massima, sha e pHash", abs(d["quota_pixel_cambiati"] - 1 / 3) < 1e-6
      and d["max_abs"] == 255 and len(d["sha_v2"]) == 64 and isinstance(d["hamming"], int), d)
check("sha_v1 = pixel_sha256(to_rgb_v1) come negli indici",
      esami["RGBA"]["sha_v1"] == pixel_sha256(to_rgb_v1(Image.open(io.BytesIO(CASI["RGBA"][0])))))
check("JPEG senza intestazione PNG", "png" not in esami["JPEG RGB"] and esami["JPEG RGB"]["formato"] == "JPEG")
pa = Image.frombytes("PA", (2, 1), bytes([0, 0, 1, 128]))
pa.putpalette([10, 20, 30, 200, 100, 50])
p_rgba = Image.new("P", (2, 1))
p_rgba.putpalette([10, 20, 30, 0, 200, 100, 50, 128], rawmode="RGBA")
check("classe_rischio in memoria: PA, RGBa, palette RGBA, La, RGBA e LA",
      (C.classe_rischio(pa), C.classe_rischio(Image.new("RGBa", (1, 1))), C.classe_rischio(p_rgba),
       C.classe_rischio(Image.new("RGBA", (1, 1)).convert("La")), C.classe_rischio(rgba),
       C.classe_rischio(rgba.convert("LA"))) == ("PA", "RGBa", "palette-RGBA", "errore-La", None, None))

# ---------------------------------------------------------------- archivi
tmp = Path(tempfile.mkdtemp())
mm1 = tmp / "mm-1"
(mm1 / "png").mkdir(parents=True)
(mm1 / "valutazione" / "x").mkdir(parents=True)
scelti = ["RGB", "RGBA", "L con chiave usata", "grigio a 16 bit", "JPEG RGB", "TIFF I", "byte guasti"]
with tarfile.open(mm1 / "png" / "addestramento.tar", "w") as tar:
    for i, nome in enumerate(scelti):
        info = tarfile.TarInfo(f"img-{i}.png")
        info.size = len(CASI[nome][0])
        tar.addfile(info, io.BytesIO(CASI[nome][0]))
with tarfile.open(mm1 / "valutazione" / "x" / "immagini.tar", "w") as tar:
    info = tarfile.TarInfo("a.png")
    info.size = len(CASI["RGB"][0])
    tar.addfile(info, io.BytesIO(CASI["RGB"][0]))
blocco = C.TAR_BLOCCO
C.TAR_BLOCCO = 3
tasks = C.compiti_mm1(mm1)
C.TAR_BLOCCO = blocco
check("compiti_mm1: blocchi da 3 membri (3 + 1 compiti)", len(tasks) == 4 and [len(t[2]) for t in tasks] == [3, 3, 1, 1],
      [len(t[2]) for t in tasks])
res = [C.unita_tar(t) for t in tasks]
riass = C.riassumi(res)
tot = riass["totale"]
check("riassumi: 8 immagini, esiti per conteggio", tot["immagini"] == 8 and tot["esiti"] ==
      {"uguale": 4, "diverso": 2, "errore-v2": 1, "illeggibile": 1}, tot["esiti"])
check("riassumi: nessuna incoerenza della classe", riass["incoerenze_classe"] == 0, riass["incoerenze_classe"])
check("casi: a rischio, diversi, in errore e illeggibili (4)", tot["casi"] == 4, tot["casi"])
check("per contenitore: due archivi", len(riass["per_contenitore"]) == 2, list(riass["per_contenitore"]))
casi = sorted(c["membro"] for r in res for c in r["casi"])
check("casi coi nomi dei membri", casi == ["img-2.png", "img-3.png", "img-5.png", "img-6.png"], casi)

# un'incoerenza (diverso senza classe) si conta
falso = {"immagini": 1, "formati": {}, "esiti": {"diverso": 1}, "rischio": {"-": 1}, "rischio_esito": {"- -> diverso": 1},
         "casi": [{}], "contenitore": "z", "sorgente": "mm1"}
from collections import Counter  # noqa: E402
falso = {k: (Counter(v) if isinstance(v, dict) else v) for k, v in falso.items()}
check("riassumi conta un diverso senza classe come incoerenza", C.riassumi([falso])["incoerenze_classe"] == 1)

# ---------------------------------------------------------------- pannello con un panel_index finto
immagini_finte = {("bench", "f1.parquet"): [("it-0", [CASI["RGB"][0]]), ("it-1", [CASI["L con chiave usata"][0],
                                                                                  CASI["RGBA"][0]])],
                  ("bench", "f2.parquet"): [("it-2", [])]}
finto = types.ModuleType("panel_index")
finto.BENCHMARKS = {"bench": {}}
finto.benchmark_files = lambda name: ((["f1.parquet", "f2.parquet"], []) if name == "bench" else ([], []))
finto.source_rows = lambda b, f: ((item, "", imgs, {}, 0) for item, imgs in immagini_finte[(b, f)])
sys.modules["panel_index"] = finto
pt, mancanti = C.compiti_pannello()
check("compiti_pannello: file dei benchmark con immagini", pt == [("bench", "f1.parquet"), ("bench", "f2.parquet")]
      and mancanti == [], (pt, mancanti))
rp = [C.unita_pannello(t) for t in pt]
check("unita_pannello: tre immagini, id come l'indice (item, item#pos)",
      [x[0] for x in rp[0]["letti"]] == ["it-0", "it-1#0", "it-1#1"] and rp[1]["immagini"] == 0, rp[0]["letti"])


def sha(nome):
    return pixel_sha256(to_rgb_v1(Image.open(io.BytesIO(CASI[nome][0]))))


voci = [{"benchmark": "bench", "file": "f1.parquet", "id": "it-0", "pos": 0, "pixel_sha256": sha("RGB")},
        {"benchmark": "bench", "file": "f1.parquet", "id": "it-1#0", "pos": 0, "pixel_sha256": sha("L con chiave usata")},
        {"benchmark": "bench", "file": "f1.parquet", "id": "it-1#1", "pos": 1, "pixel_sha256": sha("RGBA")},
        {"benchmark": "bench", "file": "f2.parquet", "id": "it-2", "pos": None, "pixel_sha256": None}]
cop = C.copertura_pannello({"items": voci}, rp)
check("copertura conforme: 3 voci con immagine, 3 ritrovate", cop["conforme"] and cop["voci_con_immagine"] == 3
      and cop["ritrovate_con_lo_stesso_sha"] == 3, cop)
v2 = [dict(v) for v in voci]
v2[0]["pixel_sha256"] = "0" * 64
cop2 = C.copertura_pannello({"items": v2}, rp)
check("copertura: sha diverso -> non conforme", not cop2["conforme"] and cop2["n_sha_diversi"] == 1, cop2)
cop3 = C.copertura_pannello({"items": voci + [{"benchmark": "bench", "file": "f1.parquet", "id": "it-9", "pos": 0,
                                               "pixel_sha256": "1" * 64}]}, rp)
check("copertura: voce mancante -> non conforme", not cop3["conforme"] and cop3["n_mancanti"] == 1, cop3)
cop4 = C.copertura_pannello({"items": voci[1:]}, rp)
check("copertura: immagine in più -> non conforme", not cop4["conforme"] and cop4["n_extra"] == 1, cop4)
del sys.modules["panel_index"]

# ---------------------------------------------------------------- PixMo
inv = tmp / "records.jsonl.gz"
recs = [{"chiave": "pixmo-0-0", "originale": {"lettura": "letta", "formato": "JPEG", "modo": "RGB"}},
        {"chiave": "pixmo-0-1", "originale": {"lettura": "letta", "formato": "PNG", "modo": "I;16",
                                              "pixel_sha256": "ab", "phash": "cd"}, "shard": {"nome": "s0"}},
        {"chiave": "pixmo-0-2", "originale": {"lettura": "letta", "formato": "PNG", "modo": "L"}},
        {"chiave": "pixmo-0-3", "originale": {"lettura": "letta", "formato": "GIF", "modo": "P"}},
        {"chiave": "pixmo-0-4", "originale": {"lettura": "letta", "formato": "PNG", "modo": "RGBA"}},
        {"chiave": "pixmo-0-5", "originale": {"lettura": "illeggibile"}}]
with gzip.open(inv, "wt", encoding="utf-8") as fh:
    for r in recs:
        fh.write(json.dumps(r) + "\n")
px = C.pixmo_da_inventario(inv)
check("PixMo: righe, un modo a rischio (I;16) con la chiave", px["righe"] == 6 and px["n_modi_a_rischio"] == 1
      and px["modi_a_rischio"][0]["chiave"] == "pixmo-0-1" and px["modi_a_rischio"][0]["shard"] == {"nome": "s0"}, px)
check("PixMo: da rileggere i PNG L e GIF P (2), non JPEG né RGBA", px["n_da_rileggere"] == 2
      and px["da_rileggere_per_la_chiave_o_la_palette"] == {"PNG | L": 1, "GIF | P": 1}, px)
check("PixMo: letture", px["letture"] == {"letta": 5, "illeggibile": 1}, px["letture"])

# ---------------------------------------------------------------- main
out = tmp / "uscita"
env = {**os.environ, "SLURM_JOB_ID": os.environ.get("SLURM_JOB_ID", "test")}
p = subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / "censimento_rgb.py"), "--out", str(out), "--mm1",
                    str(mm1), "--pixmo-inventario", str(inv), "--workers", "2"], capture_output=True, text=True, env=env)
check("main: uscita 0", p.returncode == 0, p.stderr[-300:])
if p.returncode == 0:
    rep = json.loads((out / "censimento.json").read_text(encoding="utf-8"))
    righe = (out / "casi.jsonl").read_text(encoding="utf-8").splitlines()
    check("main: censimento.json con mm1 e pixmo, conforme", rep["conforme"] and rep["mm1"]["totale"]["immagini"] == 8
          and rep["pixmo"]["n_modi_a_rischio"] == 1 and rep["schema"] == C.SCHEMA, rep.get("conforme"))
    check("main: casi.jsonl (4 righe)", len(righe) == 4 and rep["casi"] == 4, len(righe))
p2 = subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / "censimento_rgb.py"), "--out", str(out), "--mm1",
                     str(mm1)], capture_output=True, text=True, env=env)
check("main: rifiuta una cartella d'uscita non vuota", p2.returncode != 0 and "non è vuota" in p2.stderr, p2.stderr[-200:])

shutil.rmtree(tmp)
print("falliti:", ", ".join(FAILS) if FAILS else "nessuno")
sys.exit(1 if FAILS else 0)
