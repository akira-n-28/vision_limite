#!/usr/bin/env python3
"""Test di scripts/pannello_voce.py: identità delle immagini e conteggio dei vicini, su immagini sintetiche."""
from __future__ import annotations

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import pannello_voce as V  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from limite_vl.decontam import IMAGE_CONVENTION  # noqa: E402

FALLITI = []


def controlla(nome: str, cond: bool) -> None:
    print(("ok  " if cond else "NO  ") + nome)
    if not cond:
        FALLITI.append(nome)


def png(disegna, modo="RGB", fondo="white") -> bytes:
    im = Image.new(modo, (96, 48), fondo)
    disegna(ImageDraw.Draw(im))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


a = png(lambda d: d.line((10, 24, 80, 24), fill="black", width=3))
b = png(lambda d: d.line((10, 24, 80, 24), fill="black", width=3), modo="RGBA", fondo=(255, 255, 255, 0))
c = png(lambda d: d.ellipse((30, 5, 66, 43), outline="black", width=3))
ia, ib, ic = (V.identita(x, IMAGE_CONVENTION) for x in (a, b, c))
controlla("trasparenza su bianco: stessi pixel normalizzati", ia["pixel_sha256"] == ib["pixel_sha256"])
controlla("byte diversi restano distinti", ia["sha256_byte"] != ib["sha256_byte"])
controlla("formato e modo letti", (ia["formato"], ia["modo"], ib["modo"]) == ("PNG", "RGB", "RGBA"))
controlla("dimensioni", ia["dimensioni"] == [96, 48])
ha, hc = int(ia["phash"], 16), int(ic["phash"], 16)
v = V.vicini(ha, [(0, ha), (1, hc), (2, ha ^ 0b111)])
controlla("vicini: minima 0", v["minima"] == 0)
controlla("vicini: entro 4 contano l'identica e quella a distanza 3", v["entro_4"] == 2 + (V.vicini(ha, [(0, hc)])["entro_4"]))
controlla("vicini: raggi crescenti", v["entro_4"] <= v["entro_6"] <= v["entro_8"] <= v["entro_10"] <= 3)

if FALLITI:
    print("falliti:", ", ".join(FALLITI))
    sys.exit(1)
print("falliti: nessuno")
