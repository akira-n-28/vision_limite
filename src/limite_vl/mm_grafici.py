"""Grafici di dati del campione multimodale (famiglia «grafici»): tabella sorgente, domande con la risposta ricavata
dalla tabella, coppie con una sola modifica, resa con matplotlib e controllo del layout disegnato.

**Tabella sorgente** (`record`): tipo (barre o linee), titolo, etichetta dell'asse y con l'unità, categorie (4-6),
una o due serie con nome e valori interi, passo della griglia, etichette dei valori sì o no. Senza etichette i valori
sono multipli del passo della griglia, quindi stanno su una linea della griglia e si leggono esattamente.

**Domande** (il gold viene sempre dalla tabella):
- `grafici/valore`: il valore di una serie in una categoria (numero);
- `grafici/serie`: quale serie ha il valore più alto o più basso in una categoria (nome dalla legenda);
- `grafici/confronto`: in quale categoria una serie ha il valore massimo o minimo, oppure di quanto differiscono due
  categorie (nome della categoria o numero).
I confronti chiedono uno scarto di almeno due passi della griglia, così la risposta non dipende da un pixel.

**Coppie** (stessa domanda, una sola modifica visiva):
- `legenda-serie`, `legenda-valore`: i nomi delle due voci della legenda scambiati; dati e colori restano;
- `valore-cambiato`: un solo valore della tabella cambiato (una barra o un punto, con la sua etichetta);
- `categorie-scambiate`: due etichette dell'asse x scambiate; i dati restano dove sono.

**Controllo del layout** (`controlli`): dagli artisti disegnati si ricavano altezze delle barre e posizioni dei punti;
la scala dell'asse y si ricostruisce dalle etichette delle tacche (posizione e testo) e i valori letti così devono
coincidere con la tabella; i colori della legenda devono essere quelli delle serie col nome che la legenda dà loro;
il pixel al centro di ogni barra e di ogni marcatore ha il colore della sua serie; nessun testo si sovrappone ad altri
testi o esce dall'immagine.

Solo libreria standard per tabella, domande e coppie; matplotlib, numpy e Pillow nella resa.
"""
from __future__ import annotations

import random

COMPITI = ("grafici/valore", "grafici/serie", "grafici/confronto")
COPPIE = {"legenda-serie": "grafici/serie", "legenda-valore": "grafici/valore",
          "valore-cambiato": "grafici/valore", "categorie-scambiate": "grafici/valore"}
TEMI = (  # titolo, asse y con unità, categorie possibili, coppie di nomi delle serie
    ("Monthly rainfall", "Rainfall (mm)", ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep"),
     (("North", "South"), ("Coast", "Inland"), ("Site A", "Site B"))),
    ("Units produced", "Units (thousands)", ("Jan", "Feb", "Mar", "Apr", "May", "Jun"),
     (("Line 1", "Line 2"), ("Plant X", "Plant Y"), ("Day shift", "Night shift"))),
    ("Average temperature", "Temperature (°C)", ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"),
     (("Station K", "Station M"), ("Roof", "Ground"), ("Inside", "Outside"))),
    ("Visitors per day", "Visitors", ("Week 1", "Week 2", "Week 3", "Week 4", "Week 5", "Week 6"),
     (("Museum", "Gallery"), ("Hall East", "Hall West"), ("Adults", "Students"))),
    ("Energy use", "Energy (kWh)", ("2019", "2020", "2021", "2022", "2023", "2024", "2025"),
     (("Building P", "Building R"), ("Heating", "Lighting"), ("Lab", "Office"))),
    ("Test scores", "Score (points)", ("Set 1", "Set 2", "Set 3", "Set 4", "Set 5", "Set 6"),
     (("Group red", "Group blue"), ("Morning", "Evening"), ("Class 3A", "Class 3B"))),
    ("Water flow", "Flow (L/s)", ("Gate 1", "Gate 2", "Gate 3", "Gate 4", "Gate 5", "Gate 6"),
     (("Spring", "Autumn"), ("Upper", "Lower"), ("Pump on", "Pump off"))),
)
PASSI = (5, 10, 20, 25, 50)
MAX_TACCHE = 9


def _scala(rng: random.Random, etichette: bool) -> tuple[int, int]:
    """(passo della griglia, massimo dell'asse): 4-8 intervalli."""
    passo = rng.choice(PASSI)
    intervalli = rng.randint(4, 8)
    return passo, passo * intervalli


def _valori(rng: random.Random, n: int, passo: int, massimo: int, etichette: bool) -> list[int]:
    if etichette:  # valori qualsiasi, letti dalle etichette
        lo = max(1, passo // 2)
        return [rng.randint(lo, massimo - passo // 2) for _ in range(n)]
    return [passo * rng.randint(1, massimo // passo - 1) for _ in range(n)]


def record(rng: random.Random, tipo: str, n_serie: int, etichette: bool | None = None) -> dict:
    titolo, asse, cats, nomi = rng.choice(TEMI)
    k = min(len(cats), rng.randint(4, 6) if tipo == "barre" else rng.randint(5, 7))
    start = rng.randint(0, len(cats) - k)
    categorie = list(cats[start:start + k])
    if etichette is None:
        etichette = rng.random() < 0.5
    if n_serie == 2 and etichette and (tipo == "linee" or k > 5):  # etichette di due serie solo su barre larghe
        if tipo == "barre":
            k = 5
            categorie = categorie[:k]
        else:
            etichette = False
    passo, massimo = _scala(rng, etichette)
    coppia = list(rng.choice(nomi))
    rng.shuffle(coppia)
    serie = [{"nome": coppia[i], "valori": _valori(rng, k, passo, massimo, etichette)} for i in range(n_serie)]
    if n_serie == 2 and tipo == "linee":  # marcatori delle due serie mai sovrapposti: almeno un passo di distanza
        for _ in range(200):
            if all(abs(a - b) >= passo for a, b in zip(serie[0]["valori"], serie[1]["valori"])):
                break
            serie[1]["valori"] = _valori(rng, k, passo, massimo, etichette)
        else:
            serie[1]["valori"] = [v + passo if v + passo < massimo else v - passo for v in serie[0]["valori"]]
    return {"tipo": tipo, "titolo": titolo, "asse_y": asse, "categorie": categorie, "serie": serie,
            "passo": passo, "massimo": massimo, "etichette_valori": etichette}


def chiave(rec: dict) -> str:
    """Chiave dell'istanza: tabella sorgente senza lo stile (due istanze con la stessa tabella sono la stessa)."""
    s = "|".join(f"{x['nome']}:{','.join(map(str, x['valori']))}" for x in rec["serie"])
    return f"{rec['tipo']}|{rec['titolo']}|{','.join(rec['categorie'])}|{s}"


def _serie(rec: dict, nome: str) -> dict:
    return next(s for s in rec["serie"] if s["nome"] == nome)


def _unico_estremo(valori: list[int], massimo: bool, margine: int) -> int | None:
    """Indice del valore estremo se supera tutti gli altri di almeno margine."""
    ordinati = sorted(range(len(valori)), key=lambda i: valori[i], reverse=massimo)
    a, b = ordinati[0], ordinati[1]
    return a if abs(valori[a] - valori[b]) >= margine else None


def domanda(rng: random.Random, rec: dict, compito: str) -> dict | None:
    """{domanda, gold, tipo_risposta, dettaglio} per il compito, o None se la tabella non dà una domanda univoca."""
    cats, ss, passo = rec["categorie"], rec["serie"], rec["passo"]
    due = len(ss) == 2
    if compito == "grafici/valore":
        s = rng.choice(ss)
        i = rng.randrange(len(cats))
        q = (f"What is the value of {s['nome']} in {cats[i]}?" if due else f"What is the value for {cats[i]}?")
        return {"domanda": q, "gold": str(s["valori"][i]), "tipo_risposta": "numero",
                "dettaglio": {"serie": s["nome"], "categoria": cats[i]}}
    if compito == "grafici/serie":
        if not due:
            return None
        ordine = list(range(len(cats)))
        rng.shuffle(ordine)
        alto = rng.random() < 0.6
        for i in ordine:
            a, b = ss[0]["valori"][i], ss[1]["valori"][i]
            if abs(a - b) >= 2 * passo:
                vince = ss[0] if (a > b) == alto else ss[1]
                q = f"Which series has the {'higher' if alto else 'lower'} value in {cats[i]}?"
                return {"domanda": q, "gold": vince["nome"], "tipo_risposta": "nome",
                        "opzioni": [x["nome"] for x in ss], "dettaglio": {"categoria": cats[i], "alto": alto}}
        return None
    if compito == "grafici/confronto":
        s = rng.choice(ss)
        if rng.random() < 0.6:
            alto = rng.random() < 0.6
            i = _unico_estremo(s["valori"], alto, 2 * passo)
            if i is None:
                return None
            chi = f" for {s['nome']}" if due else ""
            q = f"In which category is the value{chi} {'highest' if alto else 'lowest'}?"
            return {"domanda": q, "gold": cats[i], "tipo_risposta": "nome", "opzioni": list(cats),
                    "dettaglio": {"serie": s["nome"], "alto": alto}}
        i, j = rng.sample(range(len(cats)), 2)
        if s["valori"][i] - s["valori"][j] < 2 * passo:
            i, j = j, i
        if s["valori"][i] - s["valori"][j] < 2 * passo:
            return None
        chi = f" of {s['nome']}" if due else ""
        q = f"How much higher is the value{chi} in {cats[i]} than in {cats[j]}?"
        return {"domanda": q, "gold": str(s["valori"][i] - s["valori"][j]), "tipo_risposta": "numero",
                "dettaglio": {"serie": s["nome"], "categorie": [cats[i], cats[j]]}}
    raise ValueError(compito)


def ricalcola(rec: dict, d: dict, compito: str) -> str | None:
    """Gold ricalcolato dalla tabella (registrata dopo la resa) per la domanda già scelta."""
    cats, ss = rec["categorie"], rec["serie"]
    det = d["dettaglio"]
    if compito == "grafici/valore":
        return str(_serie(rec, det["serie"])["valori"][cats.index(det["categoria"])])
    if compito == "grafici/serie":
        i = cats.index(det["categoria"])
        a, b = ss[0]["valori"][i], ss[1]["valori"][i]
        if a == b:
            return None
        return (ss[0] if (a > b) == det["alto"] else ss[1])["nome"]
    s = _serie(rec, det["serie"])
    if "categorie" in det:
        i, j = (cats.index(c) for c in det["categorie"])
        return str(s["valori"][i] - s["valori"][j])
    i = _unico_estremo(s["valori"], det["alto"], 1)
    return None if i is None else cats[i]


def _copia(rec: dict) -> dict:
    return {**rec, "categorie": list(rec["categorie"]), "serie": [{**s, "valori": list(s["valori"])} for s in rec["serie"]]}


def candidato(rng: random.Random, compito: str, tipo: str | None = None) -> dict | None:
    tipo = tipo or rng.choice(("barre", "linee"))
    n = 2 if compito == "grafici/serie" else rng.choice((1, 2))
    rec = record(rng, tipo, n)
    d = domanda(rng, rec, compito)
    if d is None:
        return None
    return {"varianti": [{"compito": compito, **d, "record": rec}], "chiavi": [chiave(rec)]}


def candidato_coppia(rng: random.Random, tipo_coppia: str) -> dict | None:
    compito = COPPIE[tipo_coppia]
    tipo = rng.choice(("barre", "linee"))
    if tipo_coppia in ("legenda-serie", "legenda-valore"):
        a = record(rng, tipo, 2)
        b = _copia(a)
        b["serie"][0]["nome"], b["serie"][1]["nome"] = a["serie"][1]["nome"], a["serie"][0]["nome"]
        da = domanda(rng, a, compito)
        if da is None:
            return None
        if tipo_coppia == "legenda-valore":
            i = a["categorie"].index(da["dettaglio"]["categoria"])
            if abs(a["serie"][0]["valori"][i] - a["serie"][1]["valori"][i]) < 2 * a["passo"]:
                return None
        mod = "nomi delle due voci della legenda scambiati"
    elif tipo_coppia == "valore-cambiato":
        a = record(rng, tipo, rng.choice((1, 2)))
        da = domanda(rng, a, compito)
        b = _copia(a)
        s = next(x for x in b["serie"] if x["nome"] == da["dettaglio"]["serie"])
        i = b["categorie"].index(da["dettaglio"]["categoria"])
        passo, massimo = a["passo"], a["massimo"]
        possibili = ([v for v in range(passo, massimo, passo)] if not a["etichette_valori"]
                     else list(range(max(1, passo // 2), massimo - passo // 2 + 1)))
        possibili = [v for v in possibili if abs(v - s["valori"][i]) >= 2 * passo]
        if not possibili:
            return None
        vecchio = s["valori"][i]
        s["valori"][i] = rng.choice(possibili)
        mod = f"{s['nome']} in {a['categorie'][i]}: {vecchio} diventa {s['valori'][i]}"
    elif tipo_coppia == "categorie-scambiate":
        a = record(rng, tipo, rng.choice((1, 2)))
        da = domanda(rng, a, compito)
        b = _copia(a)
        i = b["categorie"].index(da["dettaglio"]["categoria"])
        s = _serie(a, da["dettaglio"]["serie"])
        altri = [j for j in range(len(b["categorie"])) if j != i and abs(s["valori"][j] - s["valori"][i]) >= 2 * a["passo"]]
        if not altri:
            return None
        j = rng.choice(altri)
        b["categorie"][i], b["categorie"][j] = b["categorie"][j], b["categorie"][i]
        mod = f"etichette «{a['categorie'][i]}» e «{a['categorie'][j]}» scambiate sull'asse x"
    else:
        raise ValueError(tipo_coppia)
    if da is None:
        return None
    gb = ricalcola(b, da, compito)
    if gb is None or gb == da["gold"]:
        return None
    db = {**da, "gold": gb}
    return {"varianti": [{"compito": compito, **da, "record": a}, {"compito": compito, **db, "record": b}],
            "chiavi": [chiave(a), chiave(b)], "modifica": mod}


# ------------------------------------------------------------------------------------------------ stili e resa

PALETTE = (("#1f5fa8", "#e07b00"), ("#0b7a5a", "#c2185b"), ("#6a3d9a", "#2e8b57"), ("#b22222", "#1f6fb2"),
           ("#00695c", "#ef6c00"))
STILI_ADDESTRAMENTO = ("colori/legenda-sopra", "colori/legenda-destra", "colori-serif/legenda-sopra",
                       "colori-serif/legenda-destra")
STILE_RISERVATO = "stampa-grigia/legenda-sotto"
FONT = {"colori": "DejaVu Sans", "colori-serif": "DejaVu Serif", "stampa-grigia": "STIXGeneral"}


def parametri_stile(rng: random.Random, stile_id: str) -> dict:
    resa, legenda = stile_id.split("/")
    return {"id": stile_id, "resa": resa, "legenda": legenda, "font": FONT[resa],
            "palette": list(rng.choice(PALETTE)) if resa != "stampa-grigia" else ["#202020", "#8c8c8c"],
            "larghezza": rng.choice((512, 576, 640)), "altezza": rng.choice((384, 416, 448)),
            "corpo_tacche_px": rng.choice((15.0, 16.0, 17.0)), "corpo_titolo_px": rng.choice((18.0, 19.0, 20.0)),
            "griglia": True, "marcatore": rng.choice(("o", "s", "D")) if resa != "stampa-grigia" else None}


def rendi(rec: dict, stile: dict) -> tuple[bytes, dict]:
    """PNG e layout disegnato: riquadri dei testi, barre, punti, legenda, scala dell'asse y."""
    import matplotlib
    from matplotlib.font_manager import FontProperties

    from . import mm_comune as C

    W, H = stile["larghezza"], stile["altezza"]
    fig, canvas = C.figura(W, H)
    pt = 72 / C.DPI
    fam = stile["font"]
    fp_t = FontProperties(family=fam, size=stile["corpo_tacche_px"] * pt)
    fp_title = FontProperties(family=fam, size=stile["corpo_titolo_px"] * pt)
    grigio = stile["resa"] == "stampa-grigia"
    leg = stile["legenda"]
    due = len(rec["serie"]) == 2
    # area degli assi in frazioni della figura, con spazio per titolo, legenda e etichette
    sx, dx, basso, alto = 0.13, 0.97, 0.13, 0.86
    if due and leg == "legenda-destra":
        dx = 0.74
    if due and leg == "legenda-sopra":
        alto = 0.78
    if due and leg == "legenda-sotto":
        basso = 0.24
    ax = fig.add_axes((sx, basso, dx - sx, alto - basso))
    n = len(rec["categorie"])
    xs = list(range(n))
    artisti = []
    with matplotlib.rc_context({"hatch.linewidth": 1.0}):
        if rec["tipo"] == "barre":
            larg = 0.4 if due else 0.6
            for k, s in enumerate(rec["serie"]):
                off = (k - (len(rec["serie"]) - 1) / 2) * larg
                barre = ax.bar([x + off for x in xs], s["valori"], width=larg * 0.92, color=stile["palette"][k],
                               edgecolor="black" if grigio else stile["palette"][k], linewidth=0.8,
                               hatch=("" if not grigio else ("" if k == 0 else "///")), label=s["nome"], zorder=3)
                artisti.append(barre)
        else:
            for k, s in enumerate(rec["serie"]):
                (linea,) = ax.plot(xs, s["valori"], color=stile["palette"][k], linewidth=2.2,
                                   linestyle="-" if (not grigio or k == 0) else "--",
                                   marker=stile["marcatore"] or ("o" if k == 0 else "s"), markersize=7,
                                   label=s["nome"], zorder=3)
                artisti.append(linea)
    ax.set_ylim(0, rec["massimo"])
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_yticks(list(range(0, rec["massimo"] + 1, rec["passo"])))
    ax.set_xticks(xs)
    ax.set_xticklabels(rec["categorie"], fontproperties=fp_t)
    ax.set_yticklabels([str(v) for v in range(0, rec["massimo"] + 1, rec["passo"])], fontproperties=fp_t)
    ax.grid(axis="y", color="#c8c8c8", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for lato in ("top", "right"):
        ax.spines[lato].set_visible(False)
    ax.set_ylabel(rec["asse_y"], fontproperties=fp_t)
    titolo = fig.text(0.5, 0.955, rec["titolo"], ha="center", va="top", fontproperties=fp_title)
    etichette = []
    if rec["etichette_valori"]:
        larg = (0.4 if due else 0.6) if rec["tipo"] == "barre" else 0
        for k, s in enumerate(rec["serie"]):
            off = (k - (len(rec["serie"]) - 1) / 2) * larg
            for i, v in enumerate(s["valori"]):
                t = ax.annotate(str(v), (i + off, v), xytext=(0, 4 if rec["tipo"] == "barre" else 7),
                                textcoords="offset pixels", ha="center", va="bottom",
                                fontproperties=FontProperties(family=fam, size=(stile["corpo_tacche_px"] - 1) * pt),
                                color="#111111", zorder=4)
                etichette.append((k, i, t))
    legenda = None
    if due:
        if leg == "legenda-sopra":
            legenda = fig.legend(handles=artisti, loc="upper center", bbox_to_anchor=(0.5, 0.895), ncol=2,
                                 prop=fp_t, frameon=False, handlelength=2.2)
        elif leg == "legenda-destra":
            legenda = fig.legend(handles=artisti, loc="center left", bbox_to_anchor=(0.755, 0.5), ncol=1,
                                 prop=fp_t, frameon=True, handlelength=2.2)
        else:
            legenda = fig.legend(handles=artisti, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=2,
                                 prop=fp_t, frameon=False, handlelength=2.6)
    geo = stile.get("geometria")
    if geo:  # coppia: stessa geometria per le due varianti (unisci_geometria)
        x0, y0, x1, y1 = geo["assi"]
        ax.set_position((x0, y0, x1 - x0, y1 - y0))
        if legenda is not None and leg == "legenda-destra" and geo.get("legenda_x") is not None:
            legenda.set_bbox_to_anchor((geo["legenda_x"], 0.5), transform=fig.transFigure)
    else:
        _adatta(fig, canvas, ax, legenda, titolo, leg, W, H)
    arr = C.rgb_da_canvas(canvas, W, H)
    r = canvas.get_renderer()
    testi = [("titolo", rec["titolo"], C.bbox_artista(titolo, r, H), titolo.get_fontproperties())]
    for t in ax.get_xticklabels():
        testi.append(("tacca_x", t.get_text(), C.bbox_artista(t, r, H), t.get_fontproperties()))
    tacche_y = []
    for t, v in zip(ax.get_yticklabels(), ax.get_yticks()):
        bb = C.bbox_artista(t, r, H)
        testi.append(("tacca_y", t.get_text(), bb, t.get_fontproperties()))
        tacche_y.append({"testo": t.get_text(), "y_centro": round((bb[1] + bb[3]) / 2, 2)})
    testi.append(("asse_y", rec["asse_y"], C.bbox_artista(ax.yaxis.label, r, H), ax.yaxis.label.get_fontproperties()))
    for k, i, t in etichette:
        testi.append((f"etichetta_{k}_{i}", t.get_text(), C.bbox_artista(t, r, H), t.get_fontproperties()))
    voci = []
    if legenda is not None:
        for testo, maniglia in zip(legenda.get_texts(), legenda.legend_handles):
            testi.append(("legenda", testo.get_text(), C.bbox_artista(testo, r, H), testo.get_fontproperties()))
            col = maniglia.get_facecolor() if rec["tipo"] == "barre" else maniglia.get_color()
            voci.append({"testo": testo.get_text(), "colore": matplotlib.colors.to_hex(col),
                         "riquadro_maniglia": C.bbox_artista(maniglia, r, H)})
    # dati disegnati, in coordinate dell'immagine
    trans = ax.transData
    dati = []
    for k, art in enumerate(artisti):
        if rec["tipo"] == "barre":
            for i, rect in enumerate(art.patches):
                bb = C.bbox_artista(rect, r, H)
                dati.append({"serie": k, "indice": i, "altezza_dati": float(rect.get_height()), "riquadro": bb,
                             "colore": matplotlib.colors.to_hex(rect.get_facecolor()),
                             "punto": [round((bb[0] + bb[2]) / 2, 2), round((bb[1] + bb[3]) / 2, 2)],
                             "y_cima": bb[1]})
        else:
            for i, (x, y) in enumerate(zip(*art.get_data())):
                px, py = trans.transform((x, y))
                dati.append({"serie": k, "indice": i, "altezza_dati": float(y),
                             "colore": matplotlib.colors.to_hex(art.get_color()),
                             "punto": [round(float(px), 2), round(float(H - py), 2)], "y_cima": round(float(H - py), 2)})
    ax_bb = C.bbox_artista(ax, r, H)
    layout = {"larghezza": W, "altezza": H, "assi": ax_bb, "tacche_y": tacche_y, "voci_legenda": voci,
              "dati": dati, "testi": []}
    for ruolo, testo, bb, fp in testi:
        px = fp.get_size_in_points() / pt
        alt = C.altezze_glifi(testo, C.font_matplotlib(fp), px)
        layout["testi"].append({"ruolo": ruolo, "testo": testo, "bbox": bb, "corpo_px": round(px, 2), **alt})
    layout["legenda_riquadro"] = C.bbox_artista(legenda, r, H) if legenda is not None else None
    pos = ax.get_position()
    lx = None
    if legenda is not None and leg == "legenda-destra":
        lx = float(legenda.get_bbox_to_anchor().transformed(fig.transFigure.inverted()).x0)
    layout["geometria"] = {"assi": [float(pos.x0), float(pos.y0), float(pos.x1), float(pos.y1)], "legenda_x": lx}
    return C.png(arr), layout


def unisci_geometria(geometrie: list[dict]) -> dict:
    """Geometria comune alle due varianti di una coppia: l'intersezione delle aree degli assi, così le etichette di
    entrambe restano nello spazio che ciascuna aveva."""
    xs0, ys0, xs1, ys1 = zip(*(g["assi"] for g in geometrie))
    lx = [g["legenda_x"] for g in geometrie if g.get("legenda_x") is not None]
    return {"assi": [max(xs0), max(ys0), min(xs1), min(ys1)], "legenda_x": min(lx) if lx else None}


def _adatta(fig, canvas, ax, legenda, titolo, leg, W, H, margine: float = 8.0) -> None:
    """Sposta i bordi degli assi (e la legenda a destra) finché etichette, legenda e titolo stanno nell'immagine con un
    margine e senza toccarsi: due passate bastano, perché le misure dei testi non dipendono dalla posizione."""
    for _ in range(3):
        canvas.draw()
        r = canvas.get_renderer()
        pos = ax.get_position()
        x0, y0, x1, y1 = pos.x0, pos.y0, pos.x1, pos.y1
        sinistra = min(t.get_window_extent(r).x0 for t in ax.get_yticklabels() + [ax.yaxis.label])
        sotto = min(t.get_window_extent(r).y0 for t in ax.get_xticklabels())
        cambia = False
        if sinistra < margine:
            x0 += (margine - sinistra) / W
            cambia = True
        if legenda is not None and leg == "legenda-destra":
            lb = legenda.get_window_extent(r)
            if lb.x1 > W - margine:
                nuovo = (W - margine - lb.width) / W
                legenda.set_bbox_to_anchor((nuovo, 0.5), transform=fig.transFigure)
                x1 = min(x1, nuovo - 0.02)
                cambia = True
            elif lb.x0 < x1 * W + 10:
                x1 = (lb.x0 - 10) / W
                cambia = True
        if legenda is not None and leg == "legenda-sotto":
            lb = legenda.get_window_extent(r)
            if sotto < lb.y1 + 6:
                y0 += (lb.y1 + 6 - sotto) / H
                cambia = True
        elif sotto < margine:
            y0 += (margine - sotto) / H
            cambia = True
        tetto = titolo.get_window_extent(r).y0
        if legenda is not None and leg == "legenda-sopra":
            tetto = legenda.get_window_extent(r).y0
        cima_dati = max([t.get_window_extent(r).y1 for t in ax.texts] + [y1 * H])
        if cima_dati > tetto - 6:
            y1 -= (cima_dati - tetto + 6) / H
            cambia = True
        if not cambia:
            return
        ax.set_position((x0, y0, x1 - x0, y1 - y0))


def _hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(int(v) for v in rgb)


def controlli(variante: dict, layout: dict, png_bytes: bytes) -> list[dict]:
    """Controlli della famiglia sul layout disegnato e sui pixel (vedi il modulo)."""
    import io

    import numpy as np
    from PIL import Image

    rec = variante["record"]
    out = []
    # scala dell'asse y dalle etichette delle tacche: y_pixel = a + b · valore
    tv = [(float(t["testo"]), t["y_centro"]) for t in layout["tacche_y"]]
    vs = np.array([v for v, _ in tv])
    ys = np.array([y for _, y in tv])
    b, a = np.polyfit(vs, ys, 1)
    residuo = float(np.abs(a + b * vs - ys).max())
    out.append({"nome": "grafici/scala_y_lineare", "ok": residuo < 1.0 and b < 0,
                "dettaglio": {"residuo_px": round(residuo, 3)}})
    # valori letti dai pixel con la scala ricostruita, confrontati con la tabella
    letti, errati = [], []
    for d in layout["dati"]:
        v = (d["y_cima"] - a) / b
        atteso = rec["serie"][d["serie"]]["valori"][d["indice"]]
        letti.append(round(v, 2))
        if abs(v - atteso) > 0.25 * rec["passo"] or d["altezza_dati"] != atteso:
            errati.append({"serie": d["serie"], "indice": d["indice"], "letto": round(v, 2), "atteso": atteso})
    out.append({"nome": "grafici/valori_disegnati_uguali_alla_tabella", "ok": not errati, "dettaglio": errati[:5]})
    # senza etichette i valori stanno su una linea della griglia
    if not rec["etichette_valori"]:
        fuori = [v for s in rec["serie"] for v in s["valori"] if v % rec["passo"]]
        out.append({"nome": "grafici/valori_sulla_griglia", "ok": not fuori, "dettaglio": fuori[:5]})
    else:
        attese = {f"etichetta_{k}_{i}": str(v) for k, s in enumerate(rec["serie"]) for i, v in enumerate(s["valori"])}
        scritte = {t["ruolo"]: t["testo"] for t in layout["testi"] if t["ruolo"].startswith("etichetta_")}
        out.append({"nome": "grafici/etichette_dei_valori", "ok": scritte == attese})
    # etichette dell'asse x nell'ordine delle categorie
    tx = [t["testo"] for t in sorted((t for t in layout["testi"] if t["ruolo"] == "tacca_x"), key=lambda t: t["bbox"][0])]
    out.append({"nome": "grafici/categorie_in_ordine", "ok": tx == rec["categorie"], "dettaglio": tx})
    # legenda: nome → colore della serie con quel nome
    if len(rec["serie"]) == 2:
        attese = {s["nome"]: None for s in rec["serie"]}
        colori = {}
        for d in layout["dati"]:
            colori.setdefault(d["serie"], d["colore"])
        attese = {s["nome"]: colori[k] for k, s in enumerate(rec["serie"])}
        lette = {v["testo"]: v["colore"] for v in layout["voci_legenda"]}
        out.append({"nome": "grafici/legenda_nome_colore", "ok": lette == attese,
                    "dettaglio": {"legenda": lette, "serie": attese}})
        lr = layout["legenda_riquadro"]
        sopra_dati = [d for d in layout["dati"] if lr and lr[0] <= d["punto"][0] <= lr[2] and lr[1] <= d["punto"][1] <= lr[3]]
        out.append({"nome": "grafici/legenda_fuori_dai_dati", "ok": not sopra_dati})
    # pixel: al centro di ogni barra o marcatore il colore della serie (nessun oggetto copre i dati)
    arr = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB")).astype(int)
    coperti = []
    for d in layout["dati"]:
        x, y = int(round(d["punto"][0])), int(round(d["punto"][1]))
        if rec["tipo"] == "barre":
            y = int(round((d["riquadro"][1] + d["riquadro"][3]) / 2))
        if d["altezza_dati"] == 0:
            continue
        col = np.array([int(d["colore"][i:i + 2], 16) for i in (1, 3, 5)])
        finestra = arr[max(0, y - 1):y + 2, max(0, x - 1):x + 2].reshape(-1, 3)
        if np.abs(finestra - col).max(axis=1).min() > 40:
            coperti.append({"serie": d["serie"], "indice": d["indice"], "pixel": _hex(arr[y, x])})
    out.append({"nome": "grafici/colore_dei_dati_visibile", "ok": not coperti, "dettaglio": coperti[:5]})
    return out
