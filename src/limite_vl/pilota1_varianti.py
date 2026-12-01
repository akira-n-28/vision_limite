"""Varianti diagnostiche delle scene `coords` del pilota 1 (esperimento di sola inferenza del 2026-12-01, scheda §10.3).

Le scene si ridisegnano dalla loro specifica con lo stesso renderer (`synth.render`), aggiungendo un intervento dopo il
disegno (`post_draw`); senza intervento il disegno è identico all'originale, byte per byte.

**Condizioni:**
- `originale`: la scena com'è;
- `evidenziato`: un anello sottile attorno al solo punto nominato nella domanda, con lo stesso stile in pixel per tutti
  gli esempi (`ANELLO`). Il marcatore e la lettera restano visibili: l'anello è vuoto e non tocca il riquadro della
  lettera;
- `numeri`: i numeri delle tacche di entrambi gli assi, segno meno compreso, con la dimensione del carattere
  moltiplicata per un unico fattore. Posizione d'ancoraggio dei numeri (centrati sulla tacca), tacche, scala, punti,
  lettere e dimensioni del PNG non cambiano.

**Scelta del fattore, fissata qui prima di guardare le immagini di sviluppo e prima dell'inferenza** (`scegli_fattore`):
il più grande fra `FATTORI_CANDIDATI` senza conflitti bloccanti nuovi in nessuna delle immagini; se nessun candidato è
pulito, il più piccolo, con le immagini interessate elencate. Conflitti (`conflitti_numeri`), rispetto all'originale:
- **bloccanti:** due numeri dello stesso asse separati da meno di `SPAZIO_EM` em, la larghezza di uno spazio
  tipografico, perché numeri accostati senza spazio («-6-5-4») si leggono come una stringa sola; un numero che tocca un
  altro testo o un marcatore; un numero fuori dall'immagine;
- **vicinanze segnalate, non bloccanti:** un numero entro `SPAZIO_EM` em da una lettera, da un marcatore o da un numero
  dell'altro asse senza intersecarlo. L'analisi si ripete escludendo le coppie con un conflitto o una vicinanza
  nuovi.

I testi si confrontano per la fascia d'inchiostro (`_inchiostro`), non per il riquadro di layout, che comprende anche
la discendente e la parte alta della riga, vuote per maiuscole, cifre e segno meno. Con le metriche di DejaVu Sans e
Serif (riquadro di `ALTEZZA_EM` em = ascendente 0,928 + discendente 0,236) la fascia va dalla linea di base, 0,236 em
sopra il fondo del riquadro, all'altezza delle maiuscole, 0,729 em più su. I marcatori usano il loro riquadro.

**Controlli** (per ogni immagine): layout uguale all'originale salvo gli oggetti modificati (stessa trasformazione,
stessi riquadri di tacche, marcatori, lettere e assi); pixel diversi solo nella zona dell'intervento; per l'anello,
lettera e marcatore del punto visibili (`esame_pixel_anello`, bloccante). I pixel di lettera e marcatore si ricavano
ridisegnando la scena senza l'oggetto, quelli dell'anello dal confronto con l'originale. Fra le parti piene (pixel
cambiati di almeno `SOGLIA_PIENO` su 255, metà dell'intensità) servono almeno `DISTANZA_MINIMA_PX` px, cioè almeno un
pixel libero; fra le sfumature dell'antialiasing nessun pixel in comune. Si registrano anche la distanza dalla fascia d'inchiostro della lettera (`esame_anello`), quella dagli altri
testi e marcatori e i pixel già disegnati che l'anello ricopre (`pixel_coperti`): se l'anello raggiunge un altro oggetto
o ricopre un pixel non bianco, l'immagine si segnala e l'analisi si ripete senza la sua coppia. Per i numeri, la lettura
indipendente delle coordinate dal disegno (`synth_check.axis_value`) uguale alla risposta attesa.

*Emendamento del 2026-12-01, prima di ogni inferenza.* Il primo controllo bloccante della lettera usava la fascia
d'inchiostro, un rettangolo che comprende anche gli spazi laterali del carattere. Il job 31925 ha fermato la
preparazione su 3 immagini su 300: punti sul bordo destro, con la lettera spostata a sinistra, dove l'anello passava
nell'angolo vuoto del rettangolo senza ricoprire alcun pixel. Il controllo passa ai pixel effettivi; lo stile
dell'anello non cambia. Le parti piene si distinguono dalle sfumature perché quelle del marcatore e dell'anello, che ha
raggio interno di 6,4 px, distano 1 px in ogni immagine anche con uno spazio bianco ben visibile.
"""
from __future__ import annotations

import io
import re

from . import synth, synth_check

CONDIZIONI = ("originale", "evidenziato", "numeri")
ANELLO = {"raggio_px": 7.0, "spessore_px": 1.2, "colore": "#d62728"}  # raggio della linea mediana dell'anello
FATTORI_CANDIDATI = (2.0, 1.75, 1.5, 1.25)
REGOLA_FATTORE = ("il più grande fra i candidati senza conflitti bloccanti nuovi (numeri dello stesso asse a meno di uno "
                  "spazio tipografico, intersezioni fra un numero e un altro testo o marcatore, numeri fuori "
                  "dall'immagine) in nessuna delle immagini; altrimenti il più piccolo")
MARGINE_PIXEL = 2  # tolleranza attorno alle zone modificate nel confronto dei pixel (antialiasing)
SPAZIO_EM = 0.3  # spazio libero richiesto attorno a un numero di tacca, in em del suo carattere
ALTEZZA_EM = 1.164  # altezza del riquadro di testo di DejaVu (ascendente + discendente) in em
DISCENDENTE_EM, MAIUSCOLE_EM = 0.236, 0.729  # discendente e altezza delle maiuscole (e delle cifre) di DejaVu, in em
DISTANZA_MINIMA_PX = 2.0  # fra parti piene dell'anello e di lettera e marcatore: almeno un pixel libero in mezzo
SOGLIA_PIENO = 128  # pixel «pieno»: cambiato di almeno metà dell'intensità


def etichetta(domanda: str) -> str:
    m = re.search(r"point (\w+)\?$", domanda)
    if not m:
        raise ValueError(f"domanda senza punto: {domanda!r}")
    return m.group(1)


def post_anello(label: str):
    def draw(ax, spec):
        p = next(p for p in spec["points"] if p["label"] == label)
        k = 72 / ax.figure.dpi  # pixel -> punti
        ax.plot(p["x"], p["y"], marker="o", ms=2 * ANELLO["raggio_px"] * k, mfc="none", mec=ANELLO["colore"],
                mew=ANELLO["spessore_px"] * k, ls="none", zorder=2.5, gid="evidenza")
    return draw


def post_numeri(fattore: float):
    def draw(ax, spec):
        for t in ax.texts:
            if (t.get_gid() or "").startswith("tick_label:"):
                t.set_fontsize(t.get_fontsize() * fattore)
    return draw


def disegna(spec: dict, condizione: str, label: str | None = None, fattore: float | None = None) -> tuple[bytes, dict]:
    """(PNG, layout) della scena nella condizione data."""
    post = {"originale": None, "evidenziato": post_anello(label) if label else None,
            "numeri": post_numeri(fattore) if fattore else None}[condizione]
    if condizione != "originale" and post is None:
        raise ValueError(f"{condizione}: manca l'etichetta o il fattore")
    image, layout = synth.render(spec, layout=True, post_draw=post)
    return synth.png_bytes(image), layout


# ---------------------------------------------------------------- controlli

def _overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _items(layout: dict) -> list[dict]:
    return [it for it in layout["items"] if it["kind"] in ("text", "marker")]


def _allarga(bbox: list[float], m: float) -> list[float]:
    return [bbox[0] - m, bbox[1] - m, bbox[2] + m, bbox[3] + m]


def _asse(gid: str) -> str | None:
    return gid.split(":")[1] if gid.startswith("tick_label:") else None


def _em(it: dict) -> float:
    return (it["bbox"][3] - it["bbox"][1]) / ALTEZZA_EM


def _inchiostro(it: dict) -> list[float]:
    """Fascia d'inchiostro di un testo (maiuscole, cifre, segno meno) o riquadro di un marcatore, in pixel."""
    if it["kind"] != "text":
        return it["bbox"]
    em, (x0, _, x1, y1) = _em(it), it["bbox"]
    base = y1 - DISCENDENTE_EM * em
    return [x0, base - MAIUSCOLE_EM * em, x1, base]


def conflitti_numeri(layout: dict) -> dict[str, set[tuple[str, str]]]:
    """Coppie (numero di tacca, altro oggetto) per tipo: «stesso_asse» (due numeri dello stesso asse a meno di SPAZIO_EM
    em, misurati coi riquadri allargati di metà spazio ciascuno), «intersezione» (riquadri che si intersecano davvero) e
    «vicinanza» (entro lo spazio senza intersezione, con lettere, marcatori o numeri dell'altro asse)."""
    items = _items(layout)
    ink = [_inchiostro(it) for it in items]
    boxes = [_allarga(b, SPAZIO_EM * _em(it) / 2) if it["gid"].startswith("tick_label:") else b
             for it, b in zip(items, ink)]
    out: dict[str, set] = {"stesso_asse": set(), "intersezione": set(), "vicinanza": set()}
    for i, a in enumerate(items):
        if not a["gid"].startswith("tick_label:"):
            continue
        for j, b in enumerate(items):
            if i == j:
                continue
            pair = tuple(sorted((a["gid"], b["gid"])))
            if _overlap(ink[i], ink[j]):
                out["stesso_asse" if _asse(a["gid"]) == _asse(b["gid"]) else "intersezione"].add(pair)
            elif _overlap(boxes[i], boxes[j]):
                out["stesso_asse" if _asse(a["gid"]) == _asse(b["gid"]) else "vicinanza"].add(pair)
    return out


def numeri_fuori(layout: dict) -> list[str]:
    w, h = layout["size"]
    return [it["gid"] for it in layout["items"] if it["gid"].startswith("tick_label:")
            and (it["bbox"][0] < 0 or it["bbox"][1] < 0 or it["bbox"][2] > w or it["bbox"][3] > h)]


def esame_fattore(layout_orig: dict, layout_var: dict) -> dict:
    """Conflitti nuovi rispetto all'originale: bloccanti (stesso asse, intersezioni, numeri fuori) e vicinanze."""
    o, v = conflitti_numeri(layout_orig), conflitti_numeri(layout_var)
    new = {k: sorted(v[k] - o[k]) for k in v}
    out_of = numeri_fuori(layout_var)
    return {"stesso_asse": [list(x) for x in new["stesso_asse"]], "intersezione": [list(x) for x in new["intersezione"]],
            "vicinanza": [list(x) for x in new["vicinanza"]], "numeri_fuori": out_of,
            "pulito": not new["stesso_asse"] and not new["intersezione"] and not out_of,
            "con_vicinanza": bool(new["vicinanza"])}


def scegli_fattore(esami: dict[float, list[dict]]) -> tuple[float, dict]:
    """esami: fattore -> esame_fattore per immagine. Restituisce il fattore e il riepilogo (regola REGOLA_FATTORE)."""
    summary = {str(f): {"immagini": len(v), "con_conflitti_bloccanti": sum(not e["pulito"] for e in v),
                        "con_vicinanze": sum(e["con_vicinanza"] for e in v)} for f, v in esami.items()}
    clean = [f for f in sorted(esami, reverse=True) if all(e["pulito"] for e in esami[f])]
    chosen = clean[0] if clean else min(esami)
    return chosen, {"regola": REGOLA_FATTORE, "candidati": list(FATTORI_CANDIDATI), "per_fattore": summary,
                    "scelto": chosen, "pulito": bool(clean)}


def confronta_layout(orig: dict, var: dict, modificato) -> list[str]:
    """Differenze fra i layout negli oggetti non modificati (`modificato(gid)` vero per quelli toccati
    dall'intervento) e nella trasformazione; gli oggetti aggiunti dall'intervento non contano se modificati."""
    diffs = [k for k in ("size", "xlim", "ylim", "axes_px", "transform") if orig[k] != var[k]]
    a = [(it["gid"], it["kind"], it.get("bbox"), it.get("xy")) for it in orig["items"] if not modificato(it["gid"])]
    b = [(it["gid"], it["kind"], it.get("bbox"), it.get("xy")) for it in var["items"] if not modificato(it["gid"])]
    if a != b:
        sa, sb = set(map(str, a)), set(map(str, b))
        diffs.append(f"oggetti diversi: {sorted(sa - sb)[:3]} / {sorted(sb - sa)[:3]}")
    return diffs


def pixel_fuori_zona(png_a: bytes, png_b: bytes, zone: list[list[float]], margine: int = MARGINE_PIXEL) -> dict:
    """Pixel diversi fra due PNG della stessa dimensione e quanti cadono fuori dalle zone date (riquadri in pixel,
    allargati del margine)."""
    import numpy as np
    from PIL import Image

    a = np.asarray(Image.open(io.BytesIO(png_a)).convert("RGB"), dtype=np.int16)
    b = np.asarray(Image.open(io.BytesIO(png_b)).convert("RGB"), dtype=np.int16)
    if a.shape != b.shape:
        return {"diversi": None, "fuori": None, "dimensioni_diverse": True}
    diff = (np.abs(a - b).max(axis=2) > 0)
    allowed = np.zeros(diff.shape, dtype=bool)
    h, w = diff.shape
    for x0, y0, x1, y1 in zone:
        allowed[max(0, int(y0) - margine):min(h, int(y1) + 1 + margine), max(0, int(x0) - margine):min(w, int(x1) + 1 + margine)] = True
    return {"diversi": int(diff.sum()), "fuori": int((diff & ~allowed).sum()), "dimensioni_diverse": False}


def pixel_coperti(png_orig: bytes, png_var: bytes) -> int:
    """Pixel non bianchi dell'originale che la variante cambia: per l'anello, inchiostro di altri oggetti ricoperto."""
    import numpy as np
    from PIL import Image

    a = np.asarray(Image.open(io.BytesIO(png_orig)).convert("RGB"), dtype=np.int16)
    b = np.asarray(Image.open(io.BytesIO(png_var)).convert("RGB"), dtype=np.int16)
    return int(((a.min(axis=2) < 255) & (np.abs(a - b).max(axis=2) > 0)).sum())


def _differenza(png_a: bytes, png_b: bytes):
    """Differenza per pixel (massimo sui canali, 0-255) fra due PNG della stessa dimensione."""
    import numpy as np
    from PIL import Image

    a = np.asarray(Image.open(io.BytesIO(png_a)).convert("RGB"), dtype=np.int16)
    b = np.asarray(Image.open(io.BytesIO(png_b)).convert("RGB"), dtype=np.int16)
    return np.abs(a - b).max(axis=2)


def _nascondi(gid: str):
    def draw(ax, spec):
        for artist in list(ax.texts) + list(ax.lines):
            if artist.get_gid() == gid:
                artist.set_visible(False)
    return draw


def distanza_maschere(a, b) -> float | None:
    """Distanza euclidea minima fra i centri dei pixel veri di due maschere (None se una è vuota)."""
    import numpy as np

    ya, xa = np.nonzero(a)
    yb, xb = np.nonzero(b)
    if not len(ya) or not len(yb):
        return None
    d2 = (ya[:, None] - yb[None, :]) ** 2 + (xa[:, None] - xb[None, :]) ** 2
    return float(np.sqrt(d2.min()))


def esame_pixel_anello(spec: dict, label: str, png_orig: bytes, png_anello: bytes) -> dict:
    """Pixel dell'anello (differenza fra variante e originale) contro i pixel della lettera e del marcatore del punto
    (differenza fra l'originale e la stessa scena senza l'oggetto): distanze fra parti piene e fra sfumature, e
    visibilità secondo DISTANZA_MINIMA_PX e SOGLIA_PIENO."""
    ring = _differenza(png_orig, png_anello)
    out: dict = {"pixel_anello": int((ring > 0).sum())}
    ok = True
    for name, gid in (("lettera", f"label:{label}"), ("marcatore", f"point:{label}")):
        obj = _differenza(png_orig, synth.png_bytes(synth.render(spec, post_draw=_nascondi(gid))))
        full = distanza_maschere(ring >= SOGLIA_PIENO, obj >= SOGLIA_PIENO)
        any_ = distanza_maschere(ring > 0, obj > 0)
        out[f"pixel_{name}"] = int((obj > 0).sum())
        out[f"distanza_{name}_px"] = full
        out[f"distanza_{name}_sfumature_px"] = any_
        ok = ok and full is not None and full >= DISTANZA_MINIMA_PX and any_ is not None and any_ >= 1
    out["visibili"] = ok
    return out


def _marker(layout: dict, label: str) -> dict:
    return next(it for it in layout["items"] if it["gid"] == f"point:{label}" and it["kind"] == "marker")


def centro(layout: dict, label: str) -> tuple[float, float]:
    x0, y0, x1, y1 = _marker(layout, label)["bbox"]
    return (x0 + x1) / 2, (y0 + y1) / 2


def _dist_rect(c: tuple[float, float], r: list[float]) -> float:
    dx = max(r[0] - c[0], 0, c[0] - r[2])
    dy = max(r[1] - c[1], 0, c[1] - r[3])
    return (dx * dx + dy * dy) ** 0.5


def esame_anello(layout_var: dict, label: str) -> dict:
    """L'anello non tocca la fascia d'inchiostro della lettera del punto; distanza minima dagli altri testi (fascia
    d'inchiostro) e marcatori (riquadro)."""
    c = centro(layout_var, label)
    outer = ANELLO["raggio_px"] + ANELLO["spessore_px"] / 2
    letter = next(it for it in layout_var["items"] if it["gid"] == f"label:{label}")
    others = [it for it in _items(layout_var) if it["gid"] not in (f"label:{label}", f"point:{label}", "evidenza")]
    d_letter = float(_dist_rect(c, _inchiostro(letter)))  # i riquadri del layout possono essere float di numpy
    d_others = min((float(_dist_rect(c, _inchiostro(it))) for it in others), default=None)
    ring = [it for it in layout_var["items"] if it["gid"] == "evidenza"]
    return {"anello_presente": len(ring) == 1, "raggio_esterno_px": outer, "distanza_lettera_px": round(d_letter, 2),
            "distanza_altri_px": None if d_others is None else round(d_others, 2),
            "lettera_libera": bool(d_letter > outer), "altri_liberi": bool(d_others is None or d_others > outer)}


def lettura(layout: dict, label: str) -> tuple[int | None, int | None, str]:
    """Coordinate lette dal disegno sotto il marcatore (synth_check.axis_value) e il motivo se non si leggono."""
    cx, cy = centro(layout, label)
    (vx, wx), (vy, wy) = synth_check.axis_value(layout, "x", cx), synth_check.axis_value(layout, "y", cy)
    return vx, vy, "; ".join(w for w in (wx, wy) if w)
