"""Supplemento di sviluppo con immagini di provenienza indipendente (incarico di Davide del 2026-12-03): grafici di
PlotQA (split ufficiale di validazione) e formule stampate di UniMER-1M (split di sviluppo del manifest
`unimer-candidato-2`). Misura se una scelta architetturale che regge sui nostri generatori regge anche su immagini
prodotte altrove. I test ufficiali (PlotQA test, UniMER-Test) e il riservato del pilota restano chiusi.

**PlotQA.** L'unità è il grafico: una sola domanda per grafico, così le domande sulla stessa figura non contano come
osservazioni indipendenti. Quattro compiti, ciascuno da un gruppo di modelli di domanda di PlotQA, con la risposta
ricalcolata dalla tabella annotata (`tabella`) e confrontata con quella di PlotQA:
- `valore` (D14, D15): valore di una serie in una categoria; numero, corretto entro il 5% come nella metrica del
  lavoro originale («within 5% of the correct answer»);
- `serie` (D0-D3): quale serie rappresenta la n-esima barra di un gruppo; nome della legenda;
- `massimo` (M2, M3, M6, M7): categoria del massimo o del minimo di una serie;
- `confronto` (C3, C6): se il valore in una categoria è minore che in un'altra; Yes o No.
La domanda deve potersi risolvere a vista alla risoluzione data al modello: banda del 5%, distacco dal secondo e
differenza fra i due valori di almeno MARGINE_PX pixel; ogni barra del gruppo lunga almeno MARGINE_PX. I pixel
confermano l'annotazione: colore della serie al centro della barra o del punto, vicino al punto di una linea e nel
campione della legenda.

**UniMER-1M.** Formula su una riga di un record di sviluppo ammesso del manifest, senza trasformazioni né
rietichettature e senza segnalazioni (controlli di run4, formule brevi del test, pannello). Gold: la riga
`train.txt` dello stesso indice senza gli spazi del formato im2latex (`latex.despace`), il cui sha256 è
l'`etichetta_sha256` del manifest. Solo stampate: lati multipli di 32 (le immagini manoscritte di CROHME non lo
sono) e verifica a vista. La regola di confronto è quella del campione (`mm_formule.stessa_scrittura`), quindi la
formula deve analizzarsi.

**Immagine data al modello.** Il percorso F1 vuole lati multipli di 32 alla risoluzione nativa (`pilota1_dati.esempio`).
PlotQA: RGB su bianco, riduzione LANCZOS alla scala più grande entro BUDGET_TOKEN token dopo il 2×2, poi margine
bianco fino ai multipli di 32. UniMER: già a multipli di 32, solo RGB.

Ordine di estrazione: sha256 di «seme/sorgente/compito/strato/chiave», fissato prima di guardare le immagini.
"""
from __future__ import annotations

import hashlib
import io
import math
import re
from decimal import Decimal

SEME = 20261203
BUDGET_TOKEN = 768
MARGINE_PX = 3
TOLLERANZA = 0.05
ALTEZZA_TESTO_MIN = 12  # riquadro del testo nella risoluzione data al modello, PlotQA
ALTEZZA_INCHIOSTRO_MIN = 16  # formula, UniMER
COLORE_TOLLERANZA = 40

TIPI_GRAFICO = ("vbar_categorical", "hbar_categorical", "line", "dot_line")
PIANO_PLOTQA = {
    "serie": {"vbar_categorical": 8, "hbar_categorical": 8},
    "valore": {t: 4 for t in TIPI_GRAFICO},
    "massimo": {t: 4 for t in TIPI_GRAFICO},
    "confronto": {t: 4 for t in TIPI_GRAFICO},
}
MODELLI_PLOTQA = {"valore": ("D14", "D15"), "serie": ("D0", "D1", "D2", "D3"), "massimo": ("M2", "M3", "M6", "M7"),
                  "confronto": ("C3", "C6")}
COMPITO_DI = {q: c for c, qs in MODELLI_PLOTQA.items() for q in qs}
TIPI_FORMULA = ("radici", "frazioni", "operatori", "indici", "lineari")
PIANO_UNIMER = {t: 12 for t in TIPI_FORMULA}
RISERVA = {"plotqa": 16, "unimer": 6}  # riserve per strato, prese nell'ordine del seme dopo la verifica a vista
DOMANDA_FORMULA = "Transcribe the formula in the image into LaTeX."


class Scarto(Exception):
    """Candidato non ammesso: il messaggio è il motivo."""


def rango(seme: int, *parti) -> str:
    return hashlib.sha256("/".join(str(p) for p in (seme, *parti)).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------------- PlotQA

def _unici(valori: list) -> list[str]:
    """Etichette di un asse: nelle annotazioni la lista è ripetuta due volte."""
    v = [str(x) for x in valori]
    if v and len(v) % 2 == 0 and v[: len(v) // 2] == v[len(v) // 2:]:
        v = v[: len(v) // 2]
    if len(set(v)) != len(v):
        raise Scarto("etichette ripetute sull'asse delle categorie")
    return v


def _numero(s) -> float | None:
    try:
        x = float(str(s).replace(",", ""))
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def tabella(ann: dict) -> dict:
    """Tabella di un grafico dall'annotazione: categorie, serie (nome, colore, valori, riquadri), assi."""
    t = ann["type"]
    if t not in TIPI_GRAFICO:
        raise Scarto(f"tipo di grafico {t}")
    g = ann["general_figure_info"]
    asse_cat, asse_val = ("y_axis", "x_axis") if t == "hbar_categorical" else ("x_axis", "y_axis")
    categorie = _unici(g[asse_cat]["major_labels"]["values"])
    serie = []
    for m in ann["models"]:
        nome = m.get("label") or m.get("labels") or m.get("name")
        colore = m.get("color") or m.get("colors")
        if t in ("line", "dot_line"):
            cats, vals = [categorie[int(i)] for i in m["x"]], m["y"]
        elif t == "vbar_categorical":
            cats, vals = [str(c) for c in m["x"]], m["y"]
        else:
            cats, vals = [str(c) for c in m["y"]], m["x"]
        if len(cats) != len(vals) or len(set(cats)) != len(cats):
            raise Scarto("serie con categorie ripetute o valori mancanti")
        valori = {c: _numero(v) for c, v in zip(cats, vals)}
        if any(v is None for v in valori.values()):
            raise Scarto("valore non numerico")
        serie.append({"nome": str(nome), "colore": colore, "valori": valori, "categorie": cats,
                      "riquadri": m.get("bboxes") or []})
    nomi = [s["nome"] for s in serie]
    if len(set(n.lower() for n in nomi)) != len(nomi):
        raise Scarto("nomi di serie ripetuti")
    etichette_val = [str(x) for x in g[asse_val]["major_labels"]["values"]]
    return {"tipo": t, "categorie": categorie, "serie": serie, "asse_valori": asse_val, "asse_categorie": asse_cat,
            "etichette_valori": etichette_val, "riquadri_valori": g[asse_val]["major_labels"]["bboxes"],
            "titolo": (g.get("title") or {}).get("text", ""),
            "nome_asse_valori": (g[asse_val].get("label") or {}).get("text", ""),
            "nome_asse_categorie": (g[asse_cat].get("label") or {}).get("text", ""),
            "legenda": (g.get("legend") or {}).get("items", []),
            "figura": g["figure_info"]["bbox"]["bbox"], "area": g["plot_info"]["bbox"]}


def scala_valori(tab: dict) -> tuple[float, float]:
    """(coordinata dello zero, pixel per unità) lungo l'asse dei valori, dalle etichette delle tacche; errore se le
    etichette non sono numeriche, sono in notazione E o non stanno su una retta (scarto massimo 2 px)."""
    orizz = tab["asse_valori"] == "x_axis"
    punti = {}
    for s, b in zip(tab["etichette_valori"], tab["riquadri_valori"]):
        if "e" in s.lower():
            raise Scarto("tacche in notazione E")
        v = _numero(s)
        if v is None:
            raise Scarto("tacca non numerica")
        punti[v] = b["x"] + b["w"] / 2 if orizz else b["y"] + b["h"] / 2
    if len(punti) < 2:
        raise Scarto("meno di due tacche numeriche")
    vs = sorted(punti)
    pend = (punti[vs[-1]] - punti[vs[0]]) / (vs[-1] - vs[0])
    zero = punti[vs[0]] - pend * vs[0]
    if any(abs(zero + pend * v - punti[v]) > 2 for v in vs):
        raise Scarto("asse dei valori non lineare")
    if abs(pend) < 1e-12:
        raise Scarto("asse dei valori degenere")
    return zero, pend


def serie_nel_testo(testo: str, tab: dict) -> dict:
    """La serie nominata in una domanda: unica se il grafico ne ha una, altrimenti il solo nome che compare come parola
    intera (un nome contenuto in un altro trovato non conta)."""
    if len(tab["serie"]) == 1:
        return tab["serie"][0]
    trovate = []
    for s in tab["serie"]:
        for m in re.finditer(r"(?<![\w])" + re.escape(s["nome"].lower()) + r"(?![\w])", testo.lower()):
            trovate.append((m.start(), m.end(), s))
    massime = [x for x in trovate if not any(y[0] <= x[0] and x[1] <= y[1] and (y[1] - y[0]) > (x[1] - x[0])
                                              for y in trovate)]
    nomi = {id(x[2]) for x in massime}
    if len(nomi) != 1:
        raise Scarto("serie non identificata nella domanda" if not nomi else "più serie nella domanda")
    return massime[0][2]


def _categoria_finale(testo: str, tab: dict, prefisso: str = " in ") -> tuple[str, str]:
    """(testo prima, categoria) per una domanda che finisce con « in <categoria>»: la categoria più lunga."""
    ok = [c for c in tab["categorie"] if testo.endswith(prefisso + c)]
    if not ok:
        raise Scarto("categoria non trovata nella domanda")
    c = max(ok, key=len)
    return testo[: -len(prefisso + c)], c


def _senza_punto(q: str) -> str:
    q = q.strip()
    if not q.endswith("?"):
        raise Scarto("domanda senza punto interrogativo")
    return q[:-1].rstrip()


ORDINALE = re.compile(r"^What does the (\d+)(?:st|nd|rd|th) bar from the (left|right|top|bottom) in (.+) represents?$")


def ricalcola(qid: str, domanda: str, tab: dict) -> dict:
    """Risposta dalla tabella: {gold, compito, serie, categorie, valori}; Scarto se la domanda non si interpreta."""
    compito = COMPITO_DI.get(qid)
    q = _senza_punto(domanda)
    if compito == "valore":
        if not q.startswith("What is the "):
            raise Scarto("forma della domanda")
        resto, cat = _categoria_finale(q[len("What is the "):], tab)
        s = serie_nel_testo(resto, tab)
        if cat not in s["valori"]:
            raise Scarto("categoria assente nella serie")
        return {"compito": compito, "gold": s["valori"][cat], "serie": s["nome"], "categorie": [cat],
                "valori": [s["valori"][cat]]}
    if compito == "serie":
        m = ORDINALE.match(q)
        if not m:
            raise Scarto("forma della domanda")
        n, lato, cat = int(m.group(1)), m.group(2), m.group(3)
        if cat not in tab["categorie"]:
            raise Scarto("categoria non trovata nella domanda")
        barre = []
        for s in tab["serie"]:
            if cat not in s["categorie"]:
                continue
            b = s["riquadri"][s["categorie"].index(cat)]
            centro = b["x"] + b["w"] / 2 if lato in ("left", "right") else b["y"] + b["h"] / 2
            barre.append((centro, s, b))
        barre.sort(key=lambda x: x[0], reverse=lato in ("right", "bottom"))
        if not 1 <= n <= len(barre) or len({round(c, 3) for c, _, _ in barre}) != len(barre):
            raise Scarto("posizione della barra non definita")
        s = barre[n - 1][1]
        return {"compito": compito, "gold": s["nome"], "serie": s["nome"], "categorie": [cat],
                "valori": [s["valori"][cat]], "barre_del_gruppo": [(x[1]["nome"], x[2]) for x in barre]}
    if compito == "massimo":
        m = re.match(r"^In which (.+?) was the (.+) (maximum|minimum)$", q)
        if not m:
            raise Scarto("forma della domanda")
        s = serie_nel_testo(m.group(2), tab)
        ordine = sorted(s["valori"].items(), key=lambda kv: kv[1], reverse=m.group(3) == "maximum")
        if len(ordine) < 2:
            raise Scarto("una sola categoria")
        return {"compito": compito, "gold": ordine[0][0], "serie": s["nome"], "categorie": [ordine[0][0], ordine[1][0]],
                "valori": [ordine[0][1], ordine[1][1]]}
    if compito == "confronto":
        m = re.match(r"^Is the (.+) less than that in (.+)$", q)
        if not m or m.group(2) not in tab["categorie"]:
            raise Scarto("forma della domanda")
        resto, a = _categoria_finale(m.group(1), tab)
        b = m.group(2)
        s = serie_nel_testo(resto, tab)
        if a not in s["valori"] or b not in s["valori"] or a == b:
            raise Scarto("categoria assente nella serie")
        va, vb = s["valori"][a], s["valori"][b]
        return {"compito": compito, "gold": "Yes" if va < vb else "No", "serie": s["nome"], "categorie": [a, b],
                "valori": [va, vb]}
    raise Scarto(f"modello di domanda {qid} fuori dal piano")


def concorda(gold, risposta) -> bool:
    """Risposta di PlotQA uguale a quella ricalcolata: numeri entro 1e-6 relativo, testi uguali."""
    if isinstance(gold, float):
        r = _numero(risposta)
        return r is not None and abs(r - gold) <= 1e-6 * max(1.0, abs(gold))
    return str(risposta).strip() == str(gold)


def scrivi_numero(v: float) -> str:
    """Valore annotato senza gli artefatti del float32 (6 cifre significative), senza notazione E."""
    d = Decimal(f"{v:.6g}")
    s = format(d, "f")
    return s.rstrip("0").rstrip(".") if "." in s else s


def margini(ric: dict, tab: dict, scala: float) -> dict:
    """Distanze in pixel, nella risoluzione data al modello, che rendono la risposta leggibile a vista."""
    _, pend = scala_valori(tab)
    px = abs(pend) * scala
    c = ric["compito"]
    if c == "valore":
        return {"banda_5_per_cento_px": TOLLERANZA * abs(ric["valori"][0]) * px}
    if c in ("massimo", "confronto"):
        return {"differenza_px": abs(ric["valori"][0] - ric["valori"][1]) * px}
    lun = [(b["h"] if tab["tipo"] == "vbar_categorical" else b["w"]) * scala for _, b in ric["barre_del_gruppo"]]
    return {"barra_piu_corta_px": min(lun)}


def margine_sufficiente(ric: dict, m: dict) -> bool:
    if ric["compito"] == "valore":
        return ric["valori"][0] > 0 and m["banda_5_per_cento_px"] >= MARGINE_PX
    return min(m.values()) >= MARGINE_PX


def _rgb(colore: str) -> tuple[int, int, int]:
    from PIL import ImageColor

    return ImageColor.getrgb(colore)[:3]


def colore_vicino(img, x: float, y: float, colore: str, raggio: int = 0) -> bool:
    """C'è un pixel del colore della serie (scarto massimo COLORE_TOLLERANZA per canale) entro `raggio` da (x, y)?"""
    rgb = _rgb(colore)
    xi, yi = int(round(x)), int(round(y))
    for dy in range(-raggio, raggio + 1):
        for dx in range(-raggio, raggio + 1):
            u, v = xi + dx, yi + dy
            if 0 <= u < img.width and 0 <= v < img.height:
                p = img.getpixel((u, v))[:3]
                if max(abs(a - b) for a, b in zip(p, rgb)) <= COLORE_TOLLERANZA:
                    return True
    return False


def controlli_pixel(img, ric: dict, tab: dict) -> list[str]:
    """Violazioni fra annotazione e immagine originale (RGB su bianco) per la serie e le categorie della domanda."""
    out = []
    fig = tab["figura"]
    if (img.width, img.height) != (round(fig["w"]), round(fig["h"])):
        out.append("dimensioni diverse dall'annotazione")
        return out
    s = next(x for x in tab["serie"] if x["nome"] == ric["serie"])
    zero, pend = scala_valori(tab)
    for cat in ric["categorie"]:
        v = s["valori"][cat]
        if tab["tipo"] != "line":
            if len(s["riquadri"]) != len(s["categorie"]):
                out.append("riquadri della serie inattesi")
                continue
            b = s["riquadri"][s["categorie"].index(cat)]
        if tab["tipo"] in ("vbar_categorical", "hbar_categorical"):
            lun = b["h"] if tab["tipo"] == "vbar_categorical" else b["w"]
            if abs(lun - abs(v * pend)) > MARGINE_PX:
                out.append(f"barra di {cat}: lunghezza diversa dal valore")
            if lun >= 3 and not colore_vicino(img, b["x"] + b["w"] / 2, b["y"] + b["h"] / 2, s["colore"], 1):
                out.append(f"barra di {cat}: colore della serie assente")
        elif tab["tipo"] == "dot_line":
            cy = b["y"] + b["h"] / 2
            if abs(cy - (zero + pend * v)) > MARGINE_PX:
                out.append(f"punto di {cat}: posizione diversa dal valore")
            if not colore_vicino(img, b["x"] + b["w"] / 2, cy, s["colore"], 2):
                out.append(f"punto di {cat}: colore della serie assente")
        else:  # line: riquadri dei segmenti fra punti consecutivi
            if len(s["riquadri"]) != len(s["categorie"]) - 1:
                out.append("linea: riquadri dei segmenti inattesi")
                continue
            i = s["categorie"].index(cat)
            seg = s["riquadri"][min(i, len(s["riquadri"]) - 1)]
            x = seg["x"] if i < len(s["riquadri"]) else seg["x"] + seg["w"]
            if not colore_vicino(img, x, zero + pend * v, s["colore"], MARGINE_PX):
                out.append(f"linea in {cat}: colore della serie assente vicino al valore")
    voce = [it for it in tab["legenda"] if str(it.get("label", {}).get("text")) == s["nome"]]
    if len(tab["serie"]) > 1:
        if len(voce) != 1:
            out.append("serie non trovata nella legenda")
        else:
            b = voce[0]["preview"]["bbox"]
            if not colore_vicino(img, b["x"] + b["w"] / 2, b["y"] + b["h"] / 2, s["colore"], 3):
                out.append("legenda: colore della serie assente nel campione")
    return out


def riquadri_testo(tab: dict, ann: dict) -> list[tuple[str, dict, str]]:
    """(nome, riquadro, testo) dei testi annotati: titolo, nomi degli assi, etichette delle tacche, legenda."""
    g = ann["general_figure_info"]
    out = [("titolo", g["title"]["bbox"], g["title"].get("text", ""))] if g.get("title", {}).get("bbox") else []
    for ax in ("x_axis", "y_axis"):
        lab = g[ax].get("label") or {}
        if lab.get("bbox"):
            out.append((f"nome {ax}", lab["bbox"], lab.get("text", "")))
        out += [(f"tacca {ax}", b, str(t)) for b, t in zip(g[ax]["major_labels"]["bboxes"], g[ax]["major_labels"]["values"])]
    out += [("legenda", it["label"]["bbox"], str(it["label"].get("text", ""))) for it in tab["legenda"]
            if it.get("label", {}).get("bbox")]
    return out


def altezza_testo(b: dict, testo: str) -> float:
    """Altezza del carattere: l'altezza del riquadro, o la larghezza per un testo ruotato (più alto che largo con
    almeno due caratteri)."""
    return b["w"] if len(testo) >= 2 and b["h"] > b["w"] else b["h"]


def controlli_testo(tab: dict, ann: dict, scala: float) -> tuple[list[str], float]:
    """(violazioni, altezza minima dei testi in pixel nella risoluzione data al modello): ogni testo dentro la figura
    e alto almeno ALTEZZA_TESTO_MIN (altezza del riquadro di riga, non del glifo)."""
    fig = tab["figura"]
    out, altezze = [], []
    for nome, b, testo in riquadri_testo(tab, ann):
        if b["x"] < -0.5 or b["y"] < -0.5 or b["x"] + b["w"] > fig["w"] + 0.5 or b["y"] + b["h"] > fig["h"] + 0.5:
            out.append(f"{nome} fuori dalla figura")
        altezze.append(altezza_testo(b, testo) * scala)
    minima = min(altezze) if altezze else 0.0
    if minima < ALTEZZA_TESTO_MIN:
        out.append(f"testo alto {minima:.1f} px")
    return out, minima


def testi_visibili(tab: dict) -> str:
    parti = [tab["titolo"], tab["nome_asse_valori"], tab["nome_asse_categorie"]] + tab["categorie"]
    return " ".join(parti + [s["nome"] for s in tab["serie"]])


# --------------------------------------------------------------------------------------------- immagini e token

def dimensioni_preparate(w: int, h: int, budget: int = BUDGET_TOKEN) -> tuple[float, int, int, int, int]:
    """(scala, larghezza e altezza ridotte, larghezza e altezza col margine a multipli di 32) con al più `budget` token
    dopo il 2×2 (32×32 pixel per token); scala 1 se l'immagine ci sta già."""
    def tok(a: int, b: int) -> int:
        return math.ceil(a / 32) * math.ceil(b / 32)

    scala = min(1.0, math.sqrt(budget * 1024 / (w * h)))
    while True:
        rw, rh = max(1, math.floor(w * scala)), max(1, math.floor(h * scala))
        if tok(rw, rh) <= budget:
            return scala, rw, rh, math.ceil(rw / 32) * 32, math.ceil(rh / 32) * 32
        scala *= 0.995


def prepara(data: bytes, budget: int = BUDGET_TOKEN, convenzione: str | None = None) -> tuple[bytes, dict]:
    """PNG dato al modello: RGB su bianco nella convenzione data (processing.rgb_conversion; None = la corrente,
    rgb-su-bianco/2; il supplemento del 32090 è rgb-su-bianco/1), riduzione LANCZOS se serve, margine bianco centrato
    fino ai multipli di 32."""
    from PIL import Image

    from .processing import rgb_conversion

    with Image.open(io.BytesIO(data)) as im:
        im.load()
        rgb = rgb_conversion(convenzione)(im)
    originale = [rgb.width, rgb.height]
    scala, rw, rh, pw, ph = dimensioni_preparate(rgb.width, rgb.height, budget)
    if (rw, rh) != rgb.size:
        rgb = rgb.resize((rw, rh), Image.Resampling.LANCZOS)
    tela = Image.new("RGB", (pw, ph), "white")
    ox, oy = (pw - rw) // 2, (ph - rh) // 2
    tela.paste(rgb, (ox, oy))
    buf = io.BytesIO()
    tela.save(buf, format="PNG", optimize=False, compress_level=6)
    info = {"originale": originale, "scala": round(scala, 6), "ridotta": [rw, rh], "data": [pw, ph],
            "margine": [ox, oy], "token": (pw // 32) * (ph // 32), "pixel_sha256": pixel_sha(tela)}
    return buf.getvalue(), info


def pixel_sha(rgb) -> str:
    return hashlib.sha256(f"{rgb.size[0]}x{rgb.size[1]}:".encode() + rgb.convert("RGB").tobytes()).hexdigest()


def altezza_inchiostro(data: bytes, soglia: int = 128, convenzione: str | None = None) -> tuple[int, int]:
    """(altezza, larghezza) del riquadro dei pixel scuri di una formula, dopo la conversione in RGB della convenzione
    data (come prepara)."""
    import numpy as np
    from PIL import Image

    from .processing import rgb_conversion

    with Image.open(io.BytesIO(data)) as im:
        a = np.asarray(rgb_conversion(convenzione)(im).convert("L"))
    righe, colonne = np.where((a < soglia).any(axis=1))[0], np.where((a < soglia).any(axis=0))[0]
    if not len(righe):
        return 0, 0
    return int(righe[-1] - righe[0] + 1), int(colonne[-1] - colonne[0] + 1)


# ---------------------------------------------------------------------------------------------------- UniMER

RIGHE_MULTIPLE = ("\\begin", "\\\\", "\\hline", "&", "\\end", "\\newline", "\\cr")
OPERATORI = ("\\sum", "\\int", "\\prod", "\\lim", "\\oint", "\\iint", "\\bigcup", "\\bigcap")


def tipo_formula(latex: str) -> str:
    if "\\sqrt" in latex:
        return "radici"
    if re.search(r"\\[dtc]?frac", latex):
        return "frazioni"
    if any(op in latex for op in OPERATORI):
        return "operatori"
    if "^" in latex or "_" in latex:
        return "indici"
    return "lineari"


def filtra_formula(gold: str, token_visibili: int | None) -> str | None:
    """Motivo di esclusione di una formula di UniMER, o None."""
    from . import mm_formule

    if any(x in gold for x in RIGHE_MULTIPLE):
        return "più righe o allineamenti"
    if token_visibili is not None and token_visibili < 3:
        return "meno di tre simboli"
    if len(gold) > 60:
        return "più di 60 caratteri"
    if mm_formule.prova_analisi(gold) is None:
        return "non analizzabile dalla regola di confronto"
    return None
