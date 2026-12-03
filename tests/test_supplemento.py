#!/usr/bin/env python3
"""Test di limite_vl.supplemento su annotazioni e immagini sintetiche (nessun dato esterno)."""
from __future__ import annotations

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image, ImageDraw  # noqa: E402

from limite_vl import supplemento as S  # noqa: E402

FALLITI = []


def controlla(nome: str, cond: bool) -> None:
    print(("ok  " if cond else "NO  ") + nome)
    if not cond:
        FALLITI.append(nome)


def scarta(f, *a) -> str | None:
    try:
        f(*a)
    except S.Scarto as e:
        return str(e)
    return None


def asse(valori, riquadri, nome):
    return {"major_labels": {"values": valori + valori, "bboxes": riquadri + riquadri}, "label": {"text": nome}}


def vbar() -> tuple[dict, Image.Image]:
    """Due serie (Male rosso, Female blu) su 2001 e 2002; asse dei valori 0-50 con 10 px per unità, zero a y=600."""
    img = Image.new("RGB", (400, 650), "white")
    d = ImageDraw.Draw(img)
    serie = {"Male": ("#FF0000", [30.0, 10.0], [100, 220]), "Female": ("#0000FF", [20.0, 40.0], [130, 250])}
    models = []
    for nome, (col, vals, xs) in serie.items():
        bb = []
        for v, x in zip(vals, xs):
            h = v * 10
            d.rectangle([x, 600 - h, x + 29, 599], fill=col)
            bb.append({"x": x, "y": 600 - h, "w": 30, "h": h})
        models.append({"name": nome, "labels": nome, "colors": col, "bboxes": bb, "y": vals, "x": ["2001", "2002"]})
    d.rectangle([330, 20, 349, 39], fill="#FF0000")
    d.rectangle([330, 50, 349, 69], fill="#0000FF")
    tacche = [{"x": 10, "y": 600 - 100 * k - 7, "w": 20, "h": 14} for k in range(6)]
    ann = {"type": "vbar_categorical", "image_index": 0, "models": models, "general_figure_info": {
        "title": {"text": "Employment", "bbox": {"x": 50, "y": 2, "w": 200, "h": 18}},
        "x_axis": asse(["2001", "2002"], [{"x": 110, "y": 610, "w": 35, "h": 14}, {"x": 230, "y": 610, "w": 35, "h": 14}],
                       "Year"),
        "y_axis": asse([str(10 * k) for k in range(6)], tacche, "Employment ratio(%)"),
        "legend": {"items": [{"model": "Male", "preview": {"bbox": {"x": 330, "y": 20, "w": 20, "h": 20}},
                              "label": {"text": "Male", "bbox": {"x": 355, "y": 20, "w": 30, "h": 20}}},
                             {"model": "Female", "preview": {"bbox": {"x": 330, "y": 50, "w": 20, "h": 20}},
                              "label": {"text": "Female", "bbox": {"x": 355, "y": 50, "w": 40, "h": 20}}}]},
        "figure_info": {"bbox": {"bbox": {"x": 0, "y": 0, "w": 400, "h": 650}}},
        "plot_info": {"bbox": {"x": 40, "y": 30, "w": 280, "h": 570}}}}
    return ann, img


ann, img = vbar()
tab = S.tabella(ann)
controlla("tabella: categorie senza la ripetizione", tab["categorie"] == ["2001", "2002"])
controlla("tabella: valori per serie", tab["serie"][1]["valori"] == {"2001": 20.0, "2002": 40.0})
zero, pend = S.scala_valori(tab)
controlla("scala dalle tacche", abs(zero - 600) < 1e-6 and abs(pend + 10) < 1e-6)

r = S.ricalcola("D15", "What is the employment ratio(female) in 2002 ?", tab)
controlla("valore: Female e non Male dentro female", r["gold"] == 40.0 and r["serie"] == "Female")
r = S.ricalcola("D15", "What is the employment ratio(male) in 2001 ?", tab)
controlla("valore: Male con la parola intera", r["gold"] == 30.0)
controlla("valore: serie mancante scartata",
          scarta(S.ricalcola, "D15", "What is the employment ratio in 2001 ?", tab) == "serie non identificata nella domanda")
r = S.ricalcola("D0", "What does the 2nd bar from the left in 2001 represents ?", tab)
controlla("serie: seconda barra da sinistra", r["gold"] == "Female")
r = S.ricalcola("D1", "What does the 1st bar from the right in 2002 represents ?", tab)
controlla("serie: prima barra da destra", r["gold"] == "Female")
r = S.ricalcola("M6", "In which year was the employment ratio(male) maximum?", tab)
controlla("massimo: categoria e distacco", r["gold"] == "2001" and r["valori"] == [30.0, 10.0])
r = S.ricalcola("C6", "Is the employment ratio(female) in 2001 less than that in 2002 ?", tab)
controlla("confronto: Yes", r["gold"] == "Yes" and r["categorie"] == ["2001", "2002"])
controlla("concordanza numerica float32", S.concorda(53.9000015258789, "53.9000015258789") and not S.concorda(48.0, 0))
controlla("concordanza di testo", S.concorda("Yes", "Yes") and not S.concorda("Yes", "No"))
controlla("numero senza artefatti", [S.scrivi_numero(x) for x in (53.9000015258789, 6008000.0, 0.000123456, 48.0)]
          == ["53.9", "6008000", "0.000123456", "48"])

m = S.margini(S.ricalcola("C6", "Is the employment ratio(female) in 2001 less than that in 2002 ?", tab), tab, 1.0)
controlla("margine del confronto in pixel", abs(m["differenza_px"] - 200) < 1e-6)
m = S.margini(S.ricalcola("D0", "What does the 2nd bar from the left in 2001 represents ?", tab), tab, 0.5)
controlla("barra più corta alla scala data", abs(m["barra_piu_corta_px"] - 100) < 1e-6)

ric = S.ricalcola("D15", "What is the employment ratio(female) in 2002 ?", tab)
controlla("pixel: annotazione confermata", S.controlli_pixel(img, ric, tab) == [])
tab_falsa = dict(tab, serie=[dict(tab["serie"][1], colore="#FF0000") if s["nome"] == "Female" else s for s in tab["serie"]])
controlla("pixel: colore di un'altra serie rilevato", len(S.controlli_pixel(img, ric, tab_falsa)) >= 1)
tab_valore = dict(tab, serie=[dict(s, valori={k: v + 5 for k, v in s["valori"].items()}) if s["nome"] == "Female" else s
                              for s in tab["serie"]])
controlla("pixel: valore diverso dalla barra rilevato",
          any("lunghezza" in x for x in S.controlli_pixel(img, ric, tab_valore)))
viol, alt = S.controlli_testo(tab, ann, 1.0)
controlla("testi dentro la figura, altezza minima 14", viol == [] and alt == 14)
controlla("testo ruotato: altezza dalla larghezza", S.altezza_testo({"w": 14, "h": 28}, "1997") == 14
          and S.altezza_testo({"w": 8, "h": 14}, "0") == 14)

controlla("dimensioni: PlotQA 1241x650 entro 768 token", (lambda d: (d[3] // 32) * (d[4] // 32) <= 768
                                                         and d[3] % 32 == 0 and d[4] % 32 == 0)(
    S.dimensioni_preparate(1241, 650)))
controlla("dimensioni: piccola resta a scala 1", S.dimensioni_preparate(300, 70)[:5] == (1.0, 300, 70, 320, 96))
buf = io.BytesIO()
Image.new("RGBA", (300, 70), (0, 0, 0, 0)).save(buf, format="PNG")
prep, info = S.prepara(buf.getvalue())
p = Image.open(io.BytesIO(prep))
controlla("prepara: margine bianco ai multipli di 32, trasparenza su bianco",
          p.size == (320, 96) and p.mode == "RGB" and p.getpixel((0, 0)) == (255, 255, 255) and info["token"] == 30)
controlla("prepara: sha256 dei pixel", info["pixel_sha256"] == S.pixel_sha(p))

controlla("tipi di formula", [S.tipo_formula(x) for x in (r"\sqrt{x}+1", r"\frac{a}{b}", r"\sum_{i}x_i", "x^2+y",
                                                          r"a+b=c")]
          == ["radici", "frazioni", "operatori", "indici", "lineari"])
controlla("filtro: più righe", S.filtra_formula(r"\begin{array}{c}x\end{array}", 5) == "più righe o allineamenti")
controlla("filtro: troppo corta", S.filtra_formula(r"\mu", 1) == "meno di tre simboli")
controlla("filtro: ammessa", S.filtra_formula(r"x_{n}^{2}+1=0", 7) is None)
controlla("filtro: non analizzabile", S.filtra_formula(r"x^{2", 3) == "non analizzabile dalla regola di confronto")
controlla("ordine del seme stabile", S.rango(1, "a", 2) == S.rango(1, "a", 2) != S.rango(2, "a", 2))

if FALLITI:
    print("falliti:", ", ".join(FALLITI))
    sys.exit(1)
print("falliti: nessuno")
