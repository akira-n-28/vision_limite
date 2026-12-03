"""Strumenti comuni ai tre generatori del campione multimodale (scripts/campione_mm.py): figure matplotlib con lati
esatti, PNG senza metadati, riquadri dei testi in coordinate dell'immagine, altezze dei glifi, sovrapposizioni e
differenze fra le due varianti di una coppia.

Coordinate: pixel dell'immagine, origine in alto a sinistra, riquadri [x0, y0, x1, y1] con x1 e y1 esclusi.
"""
from __future__ import annotations

import io
import math
from functools import lru_cache

DPI = 100
UNITA = 32  # lati multipli di 32: patch 16 e merge 2×2 senza ridimensionare (processing.exact_patches)
SOGLIA_CIFRE_PX = 10.0  # cifre e maiuscole: soglia proposta nella scheda §4.3
SOGLIA_X_PX = 7.0  # altezza x delle minuscole: soglia aggiunta per questo campione
MARGINE_BORDO_PX = 4  # testo e dati almeno a 4 px dal bordo dell'immagine


def su32(x: float) -> int:
    return max(UNITA, math.ceil(x / UNITA - 1e-9) * UNITA)


def figura(larghezza: int, altezza: int):
    """(Figure, canvas Agg) di esattamente larghezza × altezza pixel a DPI 100: il millesimo di pixel in più evita che il
    troncamento di matplotlib tolga un pixel quando larghezza/100 non è esatto in binario."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=((larghezza + 1e-3) / DPI, (altezza + 1e-3) / DPI), dpi=DPI)
    return fig, FigureCanvasAgg(fig)


def rgb_da_canvas(canvas, larghezza: int, altezza: int):
    import numpy as np

    canvas.draw()
    arr = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
    if arr.shape != (altezza, larghezza, 3):
        raise ValueError(f"figura di {arr.shape[1]}×{arr.shape[0]} invece di {larghezza}×{altezza}")
    return arr


def png(arr) -> bytes:
    """PNG RGB senza metadati (nessun chunk di testo, data o software)."""
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def bbox_artista(artista, renderer, altezza: int) -> list[float]:
    """Riquadro di un artista matplotlib in coordinate dell'immagine."""
    bb = artista.get_window_extent(renderer)
    return [round(float(bb.x0), 2), round(float(altezza - bb.y1), 2), round(float(bb.x1), 2),
            round(float(altezza - bb.y0), 2)]


# Layout del testo di Pillow, fissato: il layout raqm (HarfBuzz), che Pillow attiva da sé se il sistema ha FriBiDi,
# cambia gli avanzamenti dei glifi e quindi i pixel. Sul cluster FriBiDi c'è, sul Mac no: col layout di base (solo
# FreeType) la stessa resa dà gli stessi pixel sulle due macchine.
LAYOUT_PIL = "basic"


def font_pil(percorso: str, px: float):
    """Font di Pillow col layout LAYOUT_PIL."""
    from PIL import ImageFont

    return ImageFont.truetype(percorso, px, layout_engine=ImageFont.Layout.BASIC)


@lru_cache(maxsize=64)
def _font_pil(percorso: str, px: float):
    return font_pil(percorso, px)


def altezze_glifi(testo: str, percorso_font: str, px: float) -> dict:
    """Altezza minima dell'inchiostro di cifre e maiuscole e delle minuscole senza aste presenti nel testo, misurate con
    FreeType al corpo di px pixel."""
    f = _font_pil(percorso_font, round(px * 4) / 4)
    alte, basse = [], []
    for c in set(testo):
        if not c.isascii():
            continue
        if c.isdigit() or c.isupper():
            b = f.getbbox(c)
            alte.append(b[3] - b[1])
        elif c in "acemnorsuvwxz":
            b = f.getbbox(c)
            basse.append(b[3] - b[1])
    return {"altezza_cifre_maiuscole": min(alte) if alte else None, "altezza_x": min(basse) if basse else None}


def font_matplotlib(proprieta) -> str:
    from matplotlib import font_manager

    return font_manager.findfont(proprieta, fallback_to_default=False)


def interseca(a: list[float], b: list[float], tolleranza: float = 0.0) -> bool:
    return min(a[2], b[2]) - max(a[0], b[0]) > tolleranza and min(a[3], b[3]) - max(a[1], b[1]) > tolleranza


def sovrapposizioni(riquadri: list[tuple[str, list[float]]], tolleranza: float = 0.5) -> list[tuple[str, str]]:
    out = []
    for i in range(len(riquadri)):
        for j in range(i + 1, len(riquadri)):
            if interseca(riquadri[i][1], riquadri[j][1], tolleranza):
                out.append((riquadri[i][0], riquadri[j][0]))
    return out


def dentro(r: list[float], larghezza: int, altezza: int, margine: float = MARGINE_BORDO_PX) -> bool:
    return r[0] >= margine and r[1] >= margine and r[2] <= larghezza - margine and r[3] <= altezza - margine


def differenza(png_a: bytes, png_b: bytes) -> dict:
    """Pixel diversi fra due PNG delle stesse dimensioni e loro riquadro."""
    import numpy as np
    from PIL import Image

    a = np.asarray(Image.open(io.BytesIO(png_a)).convert("RGB")).astype(int)
    b = np.asarray(Image.open(io.BytesIO(png_b)).convert("RGB")).astype(int)
    if a.shape != b.shape:
        return {"stesse_dimensioni": False, "pixel_diversi": None, "riquadro": None}
    diff = np.abs(a - b).max(axis=2)
    ys, xs = np.nonzero(diff > 0)
    forti = int((diff >= 64).sum())
    if not len(xs):
        return {"stesse_dimensioni": True, "pixel_diversi": 0, "pixel_diversi_forti": 0, "riquadro": None,
                "frazione_area": 0.0}
    r = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    area = (r[2] - r[0]) * (r[3] - r[1]) / (a.shape[0] * a.shape[1])
    return {"stesse_dimensioni": True, "pixel_diversi": int(len(xs)), "pixel_diversi_forti": forti, "riquadro": r,
            "frazione_area": round(area, 4)}


def immagine_differenza(png_a: bytes, png_b: bytes) -> bytes:
    """Variante a in grigio chiaro con i pixel cambiati in magenta: per la galleria."""
    import numpy as np
    from PIL import Image

    a = np.asarray(Image.open(io.BytesIO(png_a)).convert("RGB")).astype(int)
    b = np.asarray(Image.open(io.BytesIO(png_b)).convert("RGB")).astype(int)
    grigio = (a.mean(axis=2, keepdims=True) * 0.35 + 255 * 0.65).repeat(3, axis=2)
    mask = np.abs(a - b).max(axis=2) > 0
    grigio[mask] = (214, 0, 120)
    return png(grigio.clip(0, 255).astype("uint8"))
