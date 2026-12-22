#!/usr/bin/env python3
"""Test CPU della conversione in RGB (processing.to_rgb, convenzione rgb-su-bianco/2) e dei chiamanti che ne fanno
hash, pHash e altezza dell'inchiostro, dopo la revisione al commit 0512c18:
- valori attesi espliciti: grigi a 16 bit (I;16 e I;16B da PNG e in memoria, con e senza chiave), palette con alfa
  (PA, P con tRNS parziale, P con palette RGBA), chiave di 1, L e RGB da PNG, RGBa;
- errore informativo per I, F, La e per una chiave RGB oltre gli 8 bit (PNG RGB a 16 bit scritto a mano);
- resa uguale a to_rgb_v1 nei modi già gestiti (RGB, RGBA, LA, L, P con e senza chiave, 1, CMYK, YCbCr, RGBX) su
  immagini casuali; to_rgb_v1 conserva la resa della /1 anche dove sbaglia (16 bit tagliati, chiave ignorata);
- decontam: la convenzione rgb-su-bianco/1 normalizza con to_rgb_v1, quindi pHash e sha256 dei pixel degli indici
  storici non cambiano;
- supplemento: prepara e altezza_inchiostro con la convenzione esplicita (None = la corrente); un grigio a 16 bit
  diventa bianco con la /1 (inchiostro 0) e si legge con la /2; un RGBA come quelli di PlotQA dà gli stessi pixel con
  le due; rgb_conversion rifiuta un nome sconosciuto.
Solo numpy, Pillow e imagehash: sul portatile o in un job CPU."""
from __future__ import annotations

import io
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from limite_vl import decontam as dc  # noqa: E402
from limite_vl import supplemento as S  # noqa: E402
from limite_vl.processing import (RGB_CONVENTION, RGB_CONVENTION_V1, image_to_patches, rgb_conversion,  # noqa: E402
                                  to_rgb, to_rgb_v1)

FAILS: list[str] = []
W = (255, 255, 255)


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


def raises(fn, exc=Exception, text=""):
    try:
        fn()
    except exc as e:  # noqa: BLE001
        return text in str(e)
    return False


def pixels(image: Image.Image) -> list:
    return [tuple(int(c) for c in p) for p in np.asarray(image).reshape(-1, 3)]


def png_roundtrip(image: Image.Image, **kw) -> Image.Image:
    buf = io.BytesIO()
    image.save(buf, format="PNG", **kw)
    out = Image.open(io.BytesIO(buf.getvalue()))
    out.load()
    return out


def png_manual(width, height, depth, ctype, rows, trns=None) -> bytes:
    """PNG con profondità e tRNS scelti (Pillow non scrive RGB a 16 bit)."""
    def chunk(t, body):
        return struct.pack(">I", len(body)) + t + body + struct.pack(">I", zlib.crc32(t + body) & 0xFFFFFFFF)
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, depth, ctype, 0, 0, 0))
    if trns is not None:
        out += chunk(b"tRNS", trns)
    return out + chunk(b"IDAT", zlib.compress(b"".join(b"\x00" + r for r in rows))) + chunk(b"IEND", b"")


def test_valori_attesi():
    v16 = np.array([[0, 255, 256, 1000, 32768, 65280, 65535]], dtype=np.uint16)
    atteso = [0, 0, 1, 3, 128, 255, 255]  # byte alto: v >> 8
    im16 = png_roundtrip(Image.fromarray(v16))
    check("16 bit: il PNG grigio a 16 bit si apre come I;16", im16.mode == "I;16", im16.mode)
    check("16 bit: I;16 da PNG -> byte alto", pixels(to_rgb(im16)) == [(g, g, g) for g in atteso], pixels(to_rgb(im16)))
    big = Image.frombytes("I;16B", (7, 1), v16.astype(">u2").tobytes())
    check("16 bit: I;16B in memoria -> stessi valori", pixels(to_rgb(big)) == [(g, g, g) for g in atteso])
    k16 = png_roundtrip(Image.fromarray(v16), transparency=1000)
    check("16 bit: chiave a 16 bit (1000) letta da Pillow", k16.mode == "I;16" and k16.info.get("transparency") == 1000)
    check("16 bit con chiave: il pixel 1000 va su bianco, gli altri restano",
          pixels(to_rgb(k16)) == [(0,) * 3, (0,) * 3, (1,) * 3, W, (128,) * 3, (255,) * 3, (255,) * 3], pixels(to_rgb(k16)))
    check("16 bit, /1 storica: valori oltre 255 tagliati (1000 e 32768 diventano 255)",
          pixels(to_rgb_v1(im16)) == [(0,) * 3, (255,) * 3, (255,) * 3, (255,) * 3, (255,) * 3, (255,) * 3, (255,) * 3])

    # palette con alfa
    pa = Image.frombytes("PA", (3, 1), bytes([0, 0, 1, 128, 1, 255]))
    pa.putpalette([10, 20, 30, 200, 100, 50])
    check("PA: alfa 0 -> bianco, alfa 128 composto su bianco, alfa 255 il colore",
          pixels(to_rgb(pa)) == [W, (227, 177, 152), (200, 100, 50)], pixels(to_rgb(pa)))
    check("PA, /1 storica: alfa ignorato", pixels(to_rgb_v1(pa)) == [(10, 20, 30), (200, 100, 50), (200, 100, 50)],
          pixels(to_rgb_v1(pa)))
    p = Image.new("P", (2, 1))
    p.putpalette([10, 20, 30, 200, 100, 50])
    p.putpixel((1, 0), 1)
    pt = png_roundtrip(p, transparency=bytes([0, 128]))
    check("P con tRNS parziale (già gestita): stessi valori nelle due convenzioni",
          pixels(to_rgb(pt)) == pixels(to_rgb_v1(pt)) == [W, (227, 177, 152)], pixels(to_rgb(pt)))
    pr = Image.new("P", (2, 1))
    pr.putpalette([10, 20, 30, 0, 200, 100, 50, 128], rawmode="RGBA")
    pr.putpixel((1, 0), 1)
    check("P con palette RGBA senza info: composta su bianco", pr.palette.mode == "RGBA" and "transparency" not in pr.info
          and pixels(to_rgb(pr)) == [W, (227, 177, 152)], pixels(to_rgb(pr)))
    ra = Image.frombytes("RGBa", (1, 1), bytes([100, 50, 0, 128]))
    check("RGBa: premoltiplicato composto su bianco (c + 255 - α)", pixels(to_rgb(ra)) == [(227, 177, 127)], pixels(to_rgb(ra)))

    gif = io.BytesIO()
    palette = Image.new("P", (2, 1))
    palette.putpalette([10, 20, 30, 200, 100, 50])
    palette.putpixel((1, 0), 1)
    palette.save(gif, "GIF", transparency=0)
    with Image.open(io.BytesIO(gif.getvalue())) as im:
        check("GIF con trasparenza", pixels(to_rgb(im)) == pixels(to_rgb_v1(im)) == [W, (200, 100, 50)])

    # trasparenza a chiave da PNG
    lk = png_roundtrip(Image.fromarray(np.array([[0, 128, 255]], dtype=np.uint8)), transparency=0)
    check("L con chiave 0 da PNG: il nero trasparente va su bianco", lk.mode == "L"
          and pixels(to_rgb(lk)) == [W, (128,) * 3, W], pixels(to_rgb(lk)))
    check("L con chiave, /1 storica: resta nero", pixels(to_rgb_v1(lk))[0] == (0, 0, 0))
    rk = png_roundtrip(Image.fromarray(np.array([[[0, 0, 0], [200, 100, 50]]], dtype=np.uint8)), transparency=(0, 0, 0))
    check("RGB con chiave (0, 0, 0) da PNG: su bianco", rk.mode == "RGB"
          and pixels(to_rgb(rk)) == [W, (200, 100, 50)], pixels(to_rgb(rk)))
    check("RGB con chiave, /1 storica: resta nero", pixels(to_rgb_v1(rk))[0] == (0, 0, 0))
    bk = png_roundtrip(Image.fromarray(np.array([[0, 255]], dtype=np.uint8)).convert("1"), transparency=0)
    check("1 con chiave 0 da PNG: su bianco", bk.mode == "1" and pixels(to_rgb(bk)) == [W, W], pixels(to_rgb(bk)))


def test_errori():
    check("I: ValueError informativo", raises(lambda: to_rgb(Image.new("I", (2, 2), 30000)), ValueError, "interi a 32 bit"))
    check("F: ValueError informativo", raises(lambda: to_rgb(Image.new("F", (2, 2), 0.5)), ValueError, "virgola mobile"))
    la = Image.new("RGBA", (1, 1), (0, 0, 0, 0)).convert("La")
    check("La: ValueError informativo", raises(lambda: to_rgb(la), ValueError, "premoltiplicato"))
    data = png_manual(2, 1, 16, 2, [struct.pack(">HHHHHH", 65535, 0, 0, 0, 0, 255)], trns=struct.pack(">HHH", 65535, 0, 0))
    rgb16 = Image.open(io.BytesIO(data))
    rgb16.load()
    check("RGB a 16 bit con chiave oltre 255: Pillow riduce i pixel ma non la chiave",
          rgb16.mode == "RGB" and rgb16.info.get("transparency") == (65535, 0, 0))
    check("RGB a 16 bit con chiave oltre 255: ValueError", raises(lambda: to_rgb(rgb16), ValueError, "oltre gli 8 bit"))
    check("rgb_conversion: nomi registrati e rifiuto di un nome sconosciuto",
          rgb_conversion(None) is to_rgb and rgb_conversion(RGB_CONVENTION) is to_rgb
          and rgb_conversion(RGB_CONVENTION_V1) is to_rgb_v1 and raises(lambda: rgb_conversion("rgb-su-nero"), ValueError))


def test_modi_invariati():
    rng = np.random.default_rng(0)
    base = Image.fromarray(rng.integers(0, 256, (37, 53, 4), dtype=np.uint8), "RGBA")
    rgb = base.convert("RGB")
    p_int = rgb.quantize(16)
    p_int.info["transparency"] = 3
    p_bytes = rgb.quantize(16)
    p_bytes.info["transparency"] = bytes(rng.integers(0, 256, 16, dtype=np.uint8))
    casi = {"RGB": rgb, "RGBA": base, "LA": base.convert("LA"), "L": rgb.convert("L"), "P": rgb.quantize(64),
            "P con chiave intera": p_int, "P con tRNS a byte": p_bytes, "1": rgb.convert("1"), "CMYK": rgb.convert("CMYK"),
            "YCbCr": rgb.convert("YCbCr"), "RGBX": rgb.convert("RGBX"),
            "RGBA da PNG": png_roundtrip(base), "L da JPEG": Image.open(io.BytesIO(_jpeg(rgb.convert("L"))))}
    diversi = [k for k, im in casi.items() if to_rgb(im).tobytes() != to_rgb_v1(im).tobytes()]
    check(f"modi già gestiti: to_rgb uguale a to_rgb_v1 byte per byte ({len(casi)} casi)", not diversi, diversi)
    img, grid = image_to_patches(png_roundtrip(base), 64)
    ref, ref_grid = image_to_patches(to_rgb_v1(png_roundtrip(base)), 64)
    check("image_to_patches: patch di un RGBA uguali a quelle della /1", grid == ref_grid and np.array_equal(img, ref))


def _jpeg(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_chiamanti():
    v = np.full((64, 200), 65535, dtype=np.uint16)
    v[20:40, 30:170] = 1000  # tratto scuro su fondo bianco, a 16 bit
    buf = io.BytesIO()
    Image.fromarray(v).save(buf, format="PNG")
    data16 = buf.getvalue()
    im16 = Image.open(io.BytesIO(data16))
    im16.load()
    check("decontam: rgb-su-bianco/1 normalizza con to_rgb_v1",
          dc.IMAGE_CONVENTION == RGB_CONVENTION_V1
          and dc.normalize_image(im16, dc.IMAGE_CONVENTION).tobytes() == to_rgb_v1(im16).tobytes()
          and dc.normalize_image(im16, dc.IMAGE_CONVENTION).tobytes() != to_rgb(im16).tobytes())
    _, pix, size = dc.hash_image_bytes(data16, dc.IMAGE_CONVENTION)
    check("decontam: sha256 dei pixel della /1 invariato (immagine a 16 bit bianca come prima)",
          pix == dc.pixel_sha256(to_rgb_v1(im16)) and size == [200, 64])
    check("supplemento: altezza_inchiostro del 16 bit, 0 con la /1 e 20 x 140 con la corrente",
          S.altezza_inchiostro(data16, convenzione=RGB_CONVENTION_V1) == (0, 0)
          and S.altezza_inchiostro(data16) == S.altezza_inchiostro(data16, convenzione=RGB_CONVENTION) == (20, 140),
          (S.altezza_inchiostro(data16, convenzione=RGB_CONVENTION_V1), S.altezza_inchiostro(data16)))
    p1, i1 = S.prepara(data16, convenzione=RGB_CONVENTION_V1)
    p2, i2 = S.prepara(data16)
    check("supplemento: prepara del 16 bit, pixel diversi fra /1 e corrente, stessa geometria",
          i1["pixel_sha256"] != i2["pixel_sha256"] and {k: v for k, v in i1.items() if k != "pixel_sha256"}
          == {k: v for k, v in i2.items() if k != "pixel_sha256"})
    rng = np.random.default_rng(1)
    rgba = rng.integers(0, 256, (300, 900, 4), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG")
    a, ia = S.prepara(buf.getvalue(), convenzione=RGB_CONVENTION_V1)
    b, ib = S.prepara(buf.getvalue())
    check("supplemento: un RGBA (come PlotQA) dà gli stessi byte con la /1 e con la corrente", a == b and ia == ib)


if __name__ == "__main__":
    for fn in (test_valori_attesi, test_errori, test_modi_invariati, test_chiamanti):
        print(f"--- {fn.__name__}")
        fn()
    print(f"\n{'FALLITI: ' + ', '.join(FAILS) if FAILS else 'tutti i controlli superati'}")
    sys.exit(1 if FAILS else 0)
