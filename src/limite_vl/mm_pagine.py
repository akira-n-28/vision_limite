"""Tabelle e documenti a pagina singola del campione multimodale (famiglia «pagine»): record strutturato, domande con
la risposta presa dal record, coppie con una sola modifica, resa con Pillow e controllo del layout disegnato.

**Record** (`tipo`):
- `tabella`: titolo, intestazioni delle colonne, righe con etichetta e celle;
- `scheda`: dati tecnici di un oggetto, voci con nome, valore e unità;
- `documento`: genere (fattura, bolla, rapporto, prenotazione), campi con nome e valore, eventuali righe di dettaglio.

Ogni record è coerente (`coerenza`): nella classifica giocate = vinte + pari + perse e punti = 3 · vinte + pari; nei
documenti scadenza = data + termini di pagamento, analisi dopo il ricevimento, partenza dopo l'arrivo.

**Domande**:
- `pagine/cella`: il valore nella cella di una riga e di una colonna date per nome;
- `pagine/unita`: il valore di una voce con la sua unità; l'unità può stare accanto al valore, in una colonna propria
  o nell'intestazione;
- `pagine/campo`: il valore di un campo nominato, in un punto della pagina che cambia da documento a documento.

**Coppie**: `cella-valore` (una cella cambiata, mai nella classifica, dove giocate e punti dipendono dalle altre
celle), `righe-scambiate` (due etichette di riga scambiate, celle ferme), `unita-cambiata` (l'unità della voce
chiesta), `campo-valore` (una cifra del valore chiesto, mai in una data o nei termini di pagamento),
`etichette-scambiate` (i nomi di due campi con un codice scambiati, valori fermi: il formato del valore non aiuta).
Entrambe le varianti restano coerenti.

**Controllo del layout** (`controlli`): ogni testo dentro la pagina e, nelle tabelle, dentro la sua cella; nessuna
sovrapposizione fra testi né fra un testo e una riga; il gold ricalcolato dal record coincide con la stringa disegnata
nel punto che il record indica.

Solo libreria standard per record, domande e coppie; Pillow nella resa (font DejaVu e STIX della distribuzione di
matplotlib, come nella scheda §6), col layout del testo di base (mm_comune.LAYOUT_PIL).
"""
from __future__ import annotations

import itertools
import os
import random
from datetime import date, timedelta

COMPITI = ("pagine/cella", "pagine/unita", "pagine/campo")
COPPIE = {"cella-valore": "pagine/cella", "righe-scambiate": "pagine/cella", "unita-cambiata": "pagine/unita",
          "campo-valore": "pagine/campo", "etichette-scambiate": "pagine/campo"}
ISTRUZIONE_COPIA = "Answer with the value exactly as written."

TEMI_TABELLA = (  # titolo, etichette di riga, colonne, formato dei valori, intervallo
    ("Stock by store", ("Bolts", "Nuts", "Washers", "Hinges", "Clamps", "Rivets", "Springs", "Brackets"),
     ("Store 1", "Store 2", "Store 3", "Store 4", "Store 5"), "int", (12, 980)),
    ("Rainfall by site (mm)", ("Site A", "Site B", "Site C", "Site D", "Site E", "Site F", "Site G"),
     ("Jan", "Feb", "Mar", "Apr", "May", "Jun"), "dec", (0.5, 99.5)),
    ("Lab measurements", ("Sample 1", "Sample 2", "Sample 3", "Sample 4", "Sample 5", "Sample 6", "Sample 7"),
     ("Run 1", "Run 2", "Run 3", "Run 4", "Run 5"), "dec", (1.0, 60.0)),
    ("League table", ("Team A", "Team B", "Team C", "Team D", "Team E", "Team F", "Team G", "Team H"),
     ("Played", "Won", "Drawn", "Lost", "Points"), "int", (0, 40)),
    ("Orders per week", ("Week 10", "Week 11", "Week 12", "Week 13", "Week 14", "Week 15"),
     ("North", "East", "South", "West"), "int", (40, 900)),
)
OGGETTI = ("Pump KX-40", "Drill unit D7", "Fan model F-22", "Heater H300", "Mixer M5", "Compressor C-18",
           "Valve block V9", "Motor unit E-61")
VOCI_SCHEDA = (  # nome, unità possibili, intervallo, decimali
    ("Weight", ("kg", "g"), (1, 250), 1), ("Length", ("mm", "cm", "m"), (5, 900), 0),
    ("Width", ("mm", "cm"), (5, 600), 0), ("Power", ("W", "kW"), (2, 950), 0),
    ("Voltage", ("V", "mV"), (3, 400), 0), ("Current", ("A", "mA"), (1, 95), 1),
    ("Capacity", ("L", "mL"), (1, 750), 0), ("Pressure", ("kPa", "bar"), (1, 600), 1),
    ("Speed", ("rpm",), (300, 9000), 0), ("Frequency", ("Hz", "kHz"), (5, 500), 0),
    ("Max. temperature", ("°C",), (30, 180), 0), ("Run time", ("h", "min"), (2, 240), 0),
    ("Efficiency", ("%",), (40, 98), 0), ("Noise level", ("dB",), (30, 95), 0),
)
GENERI = {
    "invoice": ("INVOICE", ("Invoice no.", "Order no.", "Date", "Due date", "Customer ID", "Total", "VAT no.",
                            "Payment terms")),
    "delivery note": ("DELIVERY NOTE", ("Note no.", "Order no.", "Date", "Depot", "Vehicle", "Parcels", "Weight",
                                        "Carrier code")),
    "lab report": ("LAB REPORT", ("Report no.", "Sample ID", "Date received", "Date tested", "Method", "Result",
                                  "Analyst code", "Batch")),
    "booking form": ("BOOKING FORM", ("Booking ref.", "Room", "Arrival", "Departure", "Guests", "Rate", "Account no.",
                                      "Desk code")),
}
MESI = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
CAMPI_DATA = ("Date", "Due date", "Date received", "Date tested", "Arrival", "Departure")
CAMPI_CODICE = ("Invoice no.", "Order no.", "Customer ID", "VAT no.", "Note no.", "Depot", "Vehicle", "Carrier code",
                "Report no.", "Sample ID", "Analyst code", "Batch", "Booking ref.", "Account no.", "Desk code")
LETTERE_CODICE = "ABCDEFGHJKLMNPRSTUVWXYZ"  # senza I, O, Q: non si confondono con 1 e 0


def _num(rng: random.Random, fmt: str, lo: float, hi: float) -> str:
    if fmt == "int":
        return str(rng.randint(int(lo), int(hi)))
    return f"{rng.uniform(lo, hi):.1f}"


def _codice(rng: random.Random, prefisso: str = "") -> str:
    lettere = "".join(rng.choice(LETTERE_CODICE) for _ in range(rng.choice((1, 2))))
    return f"{prefisso}{lettere}-{rng.randint(100, 9999)}"


def _scrivi_data(d: date) -> str:
    return f"{d.day} {MESI[d.month - 1]} {d.year}"


def _leggi_data(s: str) -> date:
    giorno, mese, anno = s.split()
    return date(int(anno), MESI.index(mese) + 1, int(giorno))


def _valore_campo(rng: random.Random, nome: str) -> str:
    """Valore di un campo che non dipende dagli altri (le date e i termini di pagamento li fissa record_documento)."""
    if nome in CAMPI_DATA or nome == "Payment terms":
        raise ValueError(f"campo {nome!r} legato agli altri")
    n = nome.lower()
    if n in ("total", "rate"):
        return f"EUR {rng.randint(20, 4999)}.{rng.randint(0, 99):02d}"
    if n == "weight":
        return f"{rng.randint(2, 900)} kg"
    if n in ("parcels", "guests"):
        return str(rng.randint(1, 24))
    if n == "room":
        return str(rng.randint(101, 499))
    if n == "result":
        return f"{rng.uniform(0.1, 9.9):.2f} mg/L"
    if n == "method":
        return f"M-{rng.randint(10, 99)}"
    if nome not in CAMPI_CODICE:
        raise ValueError(f"campo sconosciuto {nome!r}")
    return _codice(rng)


def _classifica(rng: random.Random) -> list[str]:
    """Riga coerente di una classifica: giocate = vinte + pari + perse, punti = 3 · vinte + pari."""
    v, n, p = rng.randint(0, 14), rng.randint(0, 9), rng.randint(0, 14)
    return [str(v + n + p), str(v), str(n), str(p), str(3 * v + n)]


def record_tabella(rng: random.Random) -> dict:
    titolo, righe, colonne, fmt, (lo, hi) = rng.choice(TEMI_TABELLA)
    nr, nc = rng.randint(4, min(6, len(righe))), rng.randint(3, min(5, len(colonne)))
    r0 = rng.randint(0, len(righe) - nr)
    c0 = rng.randint(0, len(colonne) - nc)
    if titolo == "League table":
        celle = [_classifica(rng)[c0:c0 + nc] for _ in range(nr)]
    else:
        celle = [[_num(rng, fmt, lo, hi) for _ in range(nc)] for _ in range(nr)]
    return {"tipo": "tabella", "titolo": titolo, "intestazione_righe": "", "colonne": list(colonne[c0:c0 + nc]),
            "righe": [{"etichetta": righe[r0 + i], "celle": celle[i]} for i in range(nr)]}


def _valore_voce(rng: random.Random, lo: float, hi: float, dec: int) -> str:
    return f"{rng.uniform(lo, hi):.{dec}f}" if dec else str(rng.randint(int(lo), int(hi)))


def record_scheda(rng: random.Random) -> dict:
    voci = rng.sample(VOCI_SCHEDA, rng.randint(5, 7))
    return {"tipo": "scheda", "titolo": f"Technical data: {rng.choice(OGGETTI)}",
            "voci": [{"nome": n, "valore": _valore_voce(rng, lo, hi, d), "unita": rng.choice(u)}
                     for n, u, (lo, hi), d in voci]}


def record_documento(rng: random.Random) -> dict:
    genere = rng.choice(sorted(GENERI))
    intest, nomi = GENERI[genere]
    scelti = rng.sample(nomi, rng.randint(5, 7))
    base = date(rng.choice((2025, 2026)), rng.randint(1, 12), rng.randint(1, 28))
    termini, dopo = rng.choice((15, 30, 45, 60)), rng.randint(1, 14)
    legati = {"Date": base, "Date received": base, "Arrival": base, "Due date": base + timedelta(days=termini),
              "Date tested": base + timedelta(days=dopo), "Departure": base + timedelta(days=dopo)}
    valori: set[str] = set()
    campi = []
    for n in scelti:
        if n in legati:
            v = _scrivi_data(legati[n])
        elif n == "Payment terms":
            v = f"{termini} days"
        else:
            for _ in range(20):
                v = _valore_campo(rng, n)
                if v not in valori:
                    break
        valori.add(v)
        campi.append({"nome": n, "valore": v})
    return {"tipo": "documento", "genere": genere, "intestazione": intest,
            "emittente": f"Depot {rng.randint(2, 98)} / Unit {rng.choice(LETTERE_CODICE)}",
            "campi": campi, "nota": rng.choice(("Keep this page for your records.", "Values checked at dispatch.",
                                                "Questions: contact the issuing desk.", "Printed copy, page 1 of 1."))}


def chiave(rec: dict) -> str:
    if rec["tipo"] == "tabella":
        return "tabella|" + rec["titolo"] + "|" + ",".join(rec["colonne"]) + "|" + ";".join(
            r["etichetta"] + ":" + ",".join(r["celle"]) for r in rec["righe"])
    if rec["tipo"] == "scheda":
        return "scheda|" + rec["titolo"] + "|" + ";".join(f"{v['nome']}={v['valore']} {v['unita']}" for v in rec["voci"])
    return "documento|" + rec["genere"] + "|" + ";".join(f"{c['nome']}={c['valore']}" for c in rec["campi"])


COLONNE_CLASSIFICA = ("Played", "Won", "Drawn", "Lost", "Points")


def _riga_possibile(visibili: dict) -> bool:
    """Esiste una riga intera e non negativa con giocate = vinte + pari + perse e punti = 3 · vinte + pari che abbia
    i valori visibili? Le colonne nascoste (al più due: la tabella ne mostra almeno tre) si cercano fra 0 e 60."""
    nascoste = [c for c in COLONNE_CLASSIFICA if c not in visibili]
    for valori in itertools.product(range(61), repeat=len(nascoste)):
        x = {**visibili, **dict(zip(nascoste, valori))}
        if x["Played"] == x["Won"] + x["Drawn"] + x["Lost"] and x["Points"] == 3 * x["Won"] + x["Drawn"]:
            return True
    return False


def coerenza(rec: dict) -> list[str]:
    """Violazioni della coerenza interna del record; lista vuota se è coerente. Nella classifica conta anche ciò che
    le colonne visibili escludono (per esempio punti − pari non multiplo di 3 senza la colonna delle vinte)."""
    errori = []
    if rec["tipo"] == "tabella" and rec["titolo"] == "League table":
        for r in rec["righe"]:
            if not _riga_possibile({c: int(x) for c, x in zip(rec["colonne"], r["celle"])}):
                errori.append(f"{r['etichetta']}: nessuna classifica possibile con questi valori")
    if rec["tipo"] == "documento":
        campi = {c["nome"]: c["valore"] for c in rec["campi"]}
        try:
            d = {n: _leggi_data(campi[n]) for n in CAMPI_DATA if n in campi}
        except (ValueError, IndexError) as e:
            return [f"data non valida: {e}"]
        if "Date" in d and "Due date" in d:
            attesa = int(campi["Payment terms"].split()[0]) if "Payment terms" in campi else None
            giorni = (d["Due date"] - d["Date"]).days
            if giorni <= 0 or (attesa is not None and giorni != attesa):
                errori.append(f"scadenza {giorni} giorni dopo la data (termini {attesa})")
        for prima, poi in (("Date received", "Date tested"), ("Arrival", "Departure")):
            if prima in d and poi in d and d[poi] <= d[prima]:
                errori.append(f"{poi} non dopo {prima}")
    return errori


def domanda(rng: random.Random, rec: dict, compito: str, riga: int | None = None, col: int | None = None) -> dict | None:
    if compito == "pagine/cella":
        i = rng.randrange(len(rec["righe"])) if riga is None else riga
        j = rng.randrange(len(rec["colonne"])) if col is None else col
        r, c = rec["righe"][i]["etichetta"], rec["colonne"][j]
        return {"domanda": f"In the table, what is the value in row \"{r}\", column \"{c}\"?",
                "gold": rec["righe"][i]["celle"][j], "tipo_risposta": "numero",
                "dettaglio": {"riga": r, "colonna": c}}
    if compito == "pagine/unita":
        v = rng.choice(rec["voci"])
        oggetto = rec["titolo"].split(": ", 1)[1]
        return {"domanda": f"What is the {v['nome'].lower()} of the {oggetto}? Give the value with its unit.",
                "gold": f"{v['valore']} {v['unita']}", "tipo_risposta": "valore_unita",
                "dettaglio": {"voce": v["nome"]}}
    if compito == "pagine/campo":
        c = rng.choice(rec["campi"])
        return {"domanda": f"What is the value of the field \"{c['nome']}\" on this {rec['genere']}? {ISTRUZIONE_COPIA}",
                "gold": c["valore"], "tipo_risposta": "testo", "dettaglio": {"campo": c["nome"]}}
    raise ValueError(compito)


def ricalcola(rec: dict, d: dict, compito: str) -> str | None:
    det = d["dettaglio"]
    if compito == "pagine/cella":
        j = rec["colonne"].index(det["colonna"])
        righe = [r for r in rec["righe"] if r["etichetta"] == det["riga"]]
        return righe[0]["celle"][j] if len(righe) == 1 else None
    if compito == "pagine/unita":
        v = [x for x in rec["voci"] if x["nome"] == det["voce"]]
        return f"{v[0]['valore']} {v[0]['unita']}" if len(v) == 1 else None
    c = [x for x in rec["campi"] if x["nome"] == det["campo"]]
    return c[0]["valore"] if len(c) == 1 else None


def _copia(rec: dict) -> dict:
    import copy

    return copy.deepcopy(rec)


RECORD = {"pagine/cella": record_tabella, "pagine/unita": record_scheda, "pagine/campo": record_documento}


def candidato(rng: random.Random, compito: str) -> dict | None:
    rec = RECORD[compito](rng)
    d = domanda(rng, rec, compito)
    if d is None or ricalcola(rec, d, compito) != d["gold"]:
        return None
    return {"varianti": [{"compito": compito, **d, "record": rec}], "chiavi": [chiave(rec)]}


def _cambia_carattere(rng: random.Random, s: str) -> str | None:
    pos = [i for i, ch in enumerate(s) if ch.isdigit()]
    if not pos:
        return None
    i = rng.choice(pos)
    nuovo = rng.choice([d for d in "123456789" if d != s[i]] if i == 0 or not s[i - 1].isdigit() else
                       [d for d in "0123456789" if d != s[i]])
    return s[:i] + nuovo + s[i + 1:]


def candidato_coppia(rng: random.Random, tipo: str) -> dict | None:
    compito = COPPIE[tipo]
    a = RECORD[compito](rng)
    da = domanda(rng, a, compito)
    b = _copia(a)
    det = da["dettaglio"]
    if tipo == "cella-valore":
        if b["titolo"] == "League table":
            return None
        i = [r["etichetta"] for r in b["righe"]].index(det["riga"])
        j = b["colonne"].index(det["colonna"])
        nuovo = _cambia_carattere(rng, b["righe"][i]["celle"][j])
        if nuovo is None:
            return None
        mod = f"cella ({det['riga']}, {det['colonna']}): {a['righe'][i]['celle'][j]} diventa {nuovo}"
        b["righe"][i]["celle"][j] = nuovo
    elif tipo == "righe-scambiate":
        i = [r["etichetta"] for r in b["righe"]].index(det["riga"])
        j = b["colonne"].index(det["colonna"])
        altri = [k for k in range(len(b["righe"])) if k != i and b["righe"][k]["celle"][j] != b["righe"][i]["celle"][j]]
        if not altri:
            return None
        k = rng.choice(altri)
        b["righe"][i]["etichetta"], b["righe"][k]["etichetta"] = b["righe"][k]["etichetta"], b["righe"][i]["etichetta"]
        mod = f"etichette di riga «{a['righe'][i]['etichetta']}» e «{a['righe'][k]['etichetta']}» scambiate"
    elif tipo == "unita-cambiata":
        v = next(x for x in b["voci"] if x["nome"] == det["voce"])
        unita = next(u for n, u, _, _ in VOCI_SCHEDA if n == v["nome"])
        altre = [u for u in unita if u != v["unita"]]
        if not altre:
            return None
        nuova = rng.choice(altre)
        mod = f"unità di «{v['nome']}»: {v['unita']} diventa {nuova}"
        v["unita"] = nuova
    elif tipo == "campo-valore":
        if det["campo"] in CAMPI_DATA or det["campo"] == "Payment terms":
            return None
        c = next(x for x in b["campi"] if x["nome"] == det["campo"])
        nuovo = _cambia_carattere(rng, c["valore"])
        if nuovo is None or any(x["valore"] == nuovo for x in b["campi"]):
            return None
        mod = f"campo «{c['nome']}»: {c['valore']} diventa {nuovo}"
        c["valore"] = nuovo
    elif tipo == "etichette-scambiate":
        i = [c["nome"] for c in b["campi"]].index(det["campo"])
        altri = [x for x in range(len(b["campi"])) if x != i and b["campi"][x]["nome"] in CAMPI_CODICE]
        if det["campo"] not in CAMPI_CODICE or not altri:
            return None
        k = rng.choice(altri)
        b["campi"][i]["nome"], b["campi"][k]["nome"] = b["campi"][k]["nome"], b["campi"][i]["nome"]
        mod = f"nomi di campo «{a['campi'][i]['nome']}» e «{a['campi'][k]['nome']}» scambiati"
    else:
        raise ValueError(tipo)
    gb = ricalcola(b, da, compito)
    if gb is None or gb == da["gold"] or coerenza(a) or coerenza(b):
        return None
    return {"varianti": [{"compito": compito, **da, "record": a}, {"compito": compito, **da, "gold": gb, "record": b}],
            "chiavi": [chiave(a), chiave(b)], "modifica": mod}


# ------------------------------------------------------------------------------------------------ stili e resa

def _dir_font() -> str:
    import matplotlib

    return os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")


FAMIGLIE = {  # regolare, grassetto
    "sans": ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf"), "serif": ("DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf"),
    "mono": ("DejaVuSansMono.ttf", "DejaVuSansMono-Bold.ttf"), "stix": ("STIXGeneral.ttf", "STIXGeneralBol.ttf"),
}
IMPAGINAZIONI = {
    "pagine/cella": ("griglia", "zebra", "tre-righe"),
    "pagine/unita": ("colonna-unita", "in-linea", "intestazione"),
    "pagine/campo": ("fattura", "modulo", "rapporto"),
}
FAMIGLIE_ADDESTRAMENTO = ("sans", "serif", "mono")
STILI_ADDESTRAMENTO = {c: tuple(f"{f}/{i}" for f in FAMIGLIE_ADDESTRAMENTO for i in imp) for c, imp in IMPAGINAZIONI.items()}
STILE_RISERVATO = "stix/puntini"


def parametri_stile(rng: random.Random, stile_id: str) -> dict:
    fam, imp = stile_id.split("/")
    corpo = rng.choice((16.0, 17.0, 18.0)) if fam != "stix" else rng.choice((18.0, 19.0))
    return {"id": stile_id, "famiglia": fam, "impaginazione": imp, "corpo_px": corpo,
            "corpo_titolo_px": corpo + rng.choice((4.0, 6.0)),
            "larghezza": rng.choice((512, 544, 576)) if fam != "stix" else 576,
            "carta": rng.choice(((255, 255, 255), (250, 249, 244), (246, 248, 250))),
            "spazio_sopra": rng.choice((0, 1, 2)), "spazio_sotto": rng.choice((0, 1, 2)),
            "allinea_numeri": rng.choice(("destra", "centro")), "seme_testo": rng.randrange(2 ** 31)}


class _Pagina:
    """Disegno su una pagina alta a sufficienza; registra ogni testo e ogni riga per i controlli."""

    def __init__(self, stile: dict, altezza: int = 1600):
        from PIL import Image, ImageDraw, ImageFont

        self.stile = stile
        self.W = stile["larghezza"]
        self.img = Image.new("RGB", (self.W, altezza), stile["carta"])
        self.d = ImageDraw.Draw(self.img)
        reg, bold = FAMIGLIE[stile["famiglia"]]
        self.path = {"reg": os.path.join(_dir_font(), reg), "bold": os.path.join(_dir_font(), bold)}
        self._f = {}
        self.ImageFont = ImageFont
        self.testi: list[dict] = []
        self.righe: list[list[float]] = []
        self.riquadri: list[list[float]] = []
        self.margine = 28
        self.geo_in = stile.get("geometria") or {}
        self.geo_out: dict = {}
        self.n_tabelle = 0

    def quantita(self, nome: str, valore: float) -> float:
        """Misura che una coppia deve condividere (larghezza di colonna, di blocco): il massimo fra la propria e quella
        della geometria comune, registrato per unisci_geometria."""
        v = max(valore, self.geo_in.get(nome, 0))
        self.geo_out[nome] = v
        return v

    def font(self, peso: str, px: float):
        key = (peso, px)
        if key not in self._f:
            from . import mm_comune as C

            self._f[key] = C.font_pil(self.path[peso], px)
        return self._f[key]

    def misura(self, testo: str, peso: str = "reg", px: float | None = None) -> tuple[float, float, float]:
        """(larghezza, ascendente, discendente) del testo rispetto alla linea di base."""
        f = self.font(peso, px or self.stile["corpo_px"])
        x0, y0, x1, y1 = self.d.textbbox((0, 0), testo, font=f, anchor="ls")
        return x1 - x0, -y0, y1

    def testo(self, x: float, y_base: float, testo: str, ruolo: str, peso: str = "reg", px: float | None = None,
              allinea: str = "sinistra", colore=(20, 20, 20), **extra) -> list[float]:
        px = px or self.stile["corpo_px"]
        f = self.font(peso, px)
        anchor = {"sinistra": "ls", "destra": "rs", "centro": "ms"}[allinea]
        self.d.text((x, y_base), testo, font=f, fill=colore, anchor=anchor)
        bb = list(self.d.textbbox((x, y_base), testo, font=f, anchor=anchor))
        self.testi.append({"ruolo": ruolo, "testo": testo, "bbox": bb, "corpo_px": px, "peso": peso,
                           "font": os.path.basename(self.path[peso]), **extra})
        return bb

    def riga(self, x0: float, y: float, x1: float, spessore: int = 1, colore=(90, 90, 90), tratteggio: int = 0):
        if tratteggio:
            x = x0
            while x < x1:
                self.d.line([(x, y), (min(x + 1, x1), y)], fill=colore, width=spessore)
                x += tratteggio
        else:
            self.d.line([(x0, y), (x1, y)], fill=colore, width=spessore)
        self.righe.append([x0, y - spessore / 2, x1, y + spessore / 2])

    def verticale(self, x: float, y0: float, y1: float, colore=(90, 90, 90)):
        self.d.line([(x, y0), (x, y1)], fill=colore, width=1)
        self.righe.append([x - 0.5, y0, x + 0.5, y1])

    def fascia(self, x0, y0, x1, y1, colore):
        self.d.rectangle([x0, y0, x1, y1], fill=colore)

    def chiudi(self, altezza_usata: float) -> tuple[bytes, dict]:
        import numpy as np

        from . import mm_comune as C

        H = C.su32(altezza_usata + self.margine)
        if H > 768:
            raise ValueError(f"pagina alta {H} px")
        arr = np.asarray(self.img)[:H].copy()
        return C.png(arr), {"larghezza": self.W, "altezza": H, "testi": self.testi, "righe": self.righe,
                            "riquadri": self.riquadri, "geometria": self.geo_out}


def _paragrafo(p: _Pagina, y: float, righe: int, rng: random.Random) -> float:
    frasi = ("Figures are rounded as shown.", "All entries refer to the period stated above.",
             "Amounts are listed without discounts.", "Codes follow the internal register.",
             "Readings were taken at the start of each day.", "Blank cells mean no data.")
    passo = p.stile["corpo_px"] * 1.45
    for k in range(righe):
        y += passo
        p.testo(p.margine, y, rng.choice(frasi), "nota", px=p.stile["corpo_px"] - 2, colore=(70, 70, 70))
    return y


def _tabella(p: _Pagina, y: float, intest: list[str], righe: list[list[str]], stile_righe: str,
             etichette_cella: list[list[dict]] | None = None, numeriche: bool = True) -> float:
    """Tabella con la prima colonna allineata a sinistra e le altre secondo lo stile; restituisce il fondo."""
    px = p.stile["corpo_px"]
    pad = 9
    larghezze = []
    p.n_tabelle += 1
    for j in range(len(intest)):
        peso_righe = "bold" if (j == 0 and stile_righe == "tre-righe") else "reg"
        w = max(p.misura(intest[j], "bold")[0], *(p.misura(r[j], peso_righe)[0] for r in righe))
        larghezze.append(p.quantita(f"t{p.n_tabelle}c{j}", w + 2 * pad + (6 if j == 0 else 0)))
    totale = sum(larghezze)
    x0 = p.margine if totale + 2 * p.margine <= p.W else (p.W - totale) / 2
    if totale > p.W - 2 * p.margine:
        raise ValueError("tabella troppo larga")
    altezza = px * 1.9
    xs = [x0]
    for w in larghezze:
        xs.append(xs[-1] + w)
    xs = [round(x) for x in xs]
    tutte = [intest] + righe
    if stile_righe in ("griglia", "tre-righe", "zebra"):
        p.riga(xs[0], round(y), xs[-1], spessore=2 if stile_righe == "tre-righe" else 1)
    for i, riga in enumerate(tutte):
        y0, y1 = y, y + altezza
        if stile_righe == "zebra" and i > 0 and i % 2 == 0:
            p.fascia(xs[0], round(y0) + 1, xs[-1], round(y1) - 1, (232, 236, 242))
        if stile_righe == "zebra" and i == 0:
            p.fascia(xs[0], round(y0) + 1, xs[-1], round(y1) - 1, (214, 222, 234))
        base = y0 + altezza / 2 + px * 0.36
        for j, cella in enumerate(riga):
            peso = "bold" if i == 0 or (j == 0 and stile_righe == "tre-righe") else "reg"
            if j == 0:
                x, allinea = xs[j] + pad, "sinistra"
            elif p.stile["allinea_numeri"] == "destra" and numeriche:
                x, allinea = xs[j + 1] - pad, "destra"
            else:
                x, allinea = (xs[j] + xs[j + 1]) / 2, "centro"
            extra = {"cella": [i, j], "rettangolo_cella": [xs[j], round(y0), xs[j + 1], round(y1)]}
            if etichette_cella and i > 0:
                extra.update(etichette_cella[i - 1][j])
            p.testo(x, base, cella, "intestazione" if i == 0 else ("etichetta_riga" if j == 0 else "cella"),
                    peso=peso, allinea=allinea, **extra)
        y = y1
        if stile_righe == "griglia" or (stile_righe == "tre-righe" and i == 0):
            p.riga(xs[0], round(y), xs[-1], spessore=1)
    if stile_righe in ("tre-righe", "zebra"):
        p.riga(xs[0], round(y), xs[-1], spessore=2 if stile_righe == "tre-righe" else 1)
    if stile_righe == "griglia":
        y_top = y - altezza * len(tutte)
        for x in xs:
            p.verticale(x, round(y_top), round(y))
    return y


def _puntini(p: _Pagina, y: float, coppie: list[tuple[str, str, dict]], larghezza: float) -> float:
    """Voci «nome ........ valore» senza righe di tabella (stile riservato)."""
    passo = p.stile["corpo_px"] * 1.9
    x0, x1 = p.margine + 10, p.margine + larghezza
    for nome, valore, extra in coppie:
        y += passo
        bn = p.testo(x0, y, nome, "nome", **extra.get("nome", {}))
        bv = p.testo(x1, y, valore, "valore", allinea="destra", **extra.get("valore", {}))
        x = bn[2] + 6
        while x < bv[0] - 6:
            p.d.ellipse([x, y - 2, x + 1.6, y - 0.4], fill=(120, 120, 120))
            x += 7
    return y + p.stile["corpo_px"] * 0.6


def _testata(p: _Pagina, y: float, titolo: str, rng: random.Random) -> float:
    y += p.stile["corpo_titolo_px"]
    p.testo(p.margine, y, titolo, "titolo", peso="bold", px=p.stile["corpo_titolo_px"])
    if p.stile["spazio_sopra"]:
        y = _paragrafo(p, y + 4, p.stile["spazio_sopra"], rng)
    return y + p.stile["corpo_px"] * 0.9


def _rendi_tabella(rec: dict, p: _Pagina, rng: random.Random) -> float:
    imp = p.stile["impaginazione"]
    y = _testata(p, 0, rec["titolo"], rng)
    intest = [rec["intestazione_righe"]] + rec["colonne"]
    righe = [[r["etichetta"]] + r["celle"] for r in rec["righe"]]
    if imp == "puntini":  # tabella senza righe, colonne separate dallo spazio
        y = _tabella(p, y, intest, righe, "nessuna")
    else:
        y = _tabella(p, y, intest, righe, imp)
    if p.stile["spazio_sotto"]:
        y = _paragrafo(p, y + 4, p.stile["spazio_sotto"], rng)
    return y


def _rendi_scheda(rec: dict, p: _Pagina, rng: random.Random) -> float:
    imp = p.stile["impaginazione"]
    y = _testata(p, 0, rec["titolo"], rng)
    voci = rec["voci"]
    if imp == "colonna-unita":
        intest = ["Item", "Value", "Unit"]
        righe = [[v["nome"], v["valore"], v["unita"]] for v in voci]
        etich = [[{"voce": v["nome"], "parte": "nome"}, {"voce": v["nome"], "parte": "valore"},
                  {"voce": v["nome"], "parte": "unita"}] for v in voci]
        y = _tabella(p, y, intest, righe, rng.choice(("griglia", "tre-righe", "zebra")), etich, numeriche=False)
    elif imp == "intestazione":  # unità nell'intestazione: tabelle orizzontali di quante voci stanno nella pagina
        if "blocchi" in p.geo_in:  # coppia: la stessa divisione in blocchi della prima variante
            conti = p.geo_in["blocchi"]
        else:
            conti, n = [], 0
            disponibile = p.W - 2 * p.margine - (p.misura("Value", "bold")[0] + 24)
            occupato = 0.0
            for v in voci:
                w = p.misura(f"{v['nome']} ({v['unita']})", "bold")[0] + 30
                if n and occupato + w > disponibile:
                    conti.append(n)
                    n, occupato = 0, 0.0
                n += 1
                occupato += w
            conti.append(n)
        p.geo_out["blocchi"] = conti
        blocchi, k = [], 0
        for n in conti:
            blocchi.append(voci[k:k + n])
            k += n
        for blocco in blocchi:
            intest = [""] + [f"{v['nome']} ({v['unita']})" for v in blocco]
            righe = [["Value"] + [v["valore"] for v in blocco]]
            etich = [[{}] + [{"voce": v["nome"], "parte": "valore"} for v in blocco]]
            y = _tabella(p, y, intest, righe, "griglia", etich, numeriche=False) + p.stile["corpo_px"]
    elif imp == "in-linea":
        passo = p.stile["corpo_px"] * 1.8
        colonne = 2 if p.W >= 544 and len(voci) > 5 else 1
        per_col = (len(voci) + colonne - 1) // colonne
        larg_col = (p.W - 2 * p.margine) / colonne
        y_start = y
        fondo = y
        for k, v in enumerate(voci):
            c, r = divmod(k, per_col)
            x = p.margine + c * larg_col
            yy = y_start + (r + 1) * passo
            bn = p.testo(x, yy, f"{v['nome']}:", "nome", peso="bold", voce=v["nome"], parte="nome")
            p.testo(bn[2] + 8, yy, f"{v['valore']} {v['unita']}", "valore_unita", voce=v["nome"], parte="valore_unita")
            fondo = max(fondo, yy)
        y = fondo + p.stile["corpo_px"] * 0.6
    else:  # puntini
        coppie = [(v["nome"], f"{v['valore']} {v['unita']}", {"nome": {"voce": v["nome"], "parte": "nome"},
                                                             "valore": {"voce": v["nome"], "parte": "valore_unita"}})
                  for v in voci]
        y = _puntini(p, y, coppie, min(420, p.W - 2 * p.margine - 20))
    if p.stile["spazio_sotto"]:
        y = _paragrafo(p, y + 4, p.stile["spazio_sotto"], rng)
    return y


def _rendi_documento(rec: dict, p: _Pagina, rng: random.Random) -> float:
    imp = p.stile["impaginazione"]
    px = p.stile["corpo_px"]
    campi = rec["campi"]
    y = px * 1.6
    p.testo(p.margine, y, rec["emittente"], "emittente", px=px - 1, colore=(60, 60, 60))
    if imp == "fattura":  # intestazione a destra, campi in un blocco in alto a destra e in basso
        bb = p.testo(p.W - p.margine, y + px * 1.8, rec["intestazione"], "titolo", peso="bold",
                     px=p.stile["corpo_titolo_px"], allinea="destra")
        y = bb[3] + px * 0.8
        meta = (len(campi) + 1) // 2
        larg_nomi = p.quantita("larg_nomi", max(p.misura(c["nome"] + ":", "bold")[0] for c in campi[:meta]))
        larg_val = p.quantita("larg_val", max(p.misura(c["valore"])[0] for c in campi[:meta]))
        x_val = p.W - p.margine - larg_val
        x_nome = x_val - 10 - larg_nomi
        for c in campi[:meta]:
            y += px * 1.7
            p.testo(x_nome, y, c["nome"] + ":", "nome_campo", peso="bold", campo=c["nome"], parte="nome")
            p.testo(x_val, y, c["valore"], "valore_campo", campo=c["nome"], parte="valore")
        y += px * 0.9
        p.riga(p.margine, round(y), p.W - p.margine)
        if p.stile["spazio_sopra"]:
            y = _paragrafo(p, y, p.stile["spazio_sopra"], rng)
        for c in campi[meta:]:
            y += px * 1.7
            bn = p.testo(p.margine, y, c["nome"] + ":", "nome_campo", peso="bold", campo=c["nome"], parte="nome")
            p.testo(bn[2] + 10, y, c["valore"], "valore_campo", campo=c["nome"], parte="valore")
    elif imp == "modulo":  # riquadri etichettati su due colonne
        bb = p.testo(p.margine, y + px * 2.0, rec["intestazione"], "titolo", peso="bold", px=p.stile["corpo_titolo_px"])
        y = bb[3] + px * 0.6
        if p.stile["spazio_sopra"]:
            y = _paragrafo(p, y, p.stile["spazio_sopra"], rng) + px * 0.4
        larg = (p.W - 2 * p.margine - 12) / 2
        alt = px * 3.3
        for k, c in enumerate(campi):
            col, r = k % 2, k // 2
            x0 = p.margine + col * (larg + 12)
            y0 = y + r * (alt + 10)
            p.d.rectangle([x0, y0, x0 + larg, y0 + alt], outline=(110, 110, 110), width=1)
            p.riquadri.append([x0, y0, x0 + larg, y0 + alt])
            box = [x0, y0, x0 + larg, y0 + alt]
            p.testo(x0 + 8, y0 + px * 1.15, c["nome"], "nome_campo", px=px - 2, colore=(80, 80, 80),
                    campo=c["nome"], parte="nome", rettangolo_cella=box)
            p.testo(x0 + 8, y0 + alt - px * 0.6, c["valore"], "valore_campo", peso="bold", campo=c["nome"],
                    parte="valore", rettangolo_cella=box)
        y = y + ((len(campi) + 1) // 2) * (alt + 10)
    elif imp == "rapporto":  # titolo centrato, campi «nome: valore» a due colonne, nota in fondo
        bb = p.testo(p.W / 2, y + px * 2.0, rec["intestazione"], "titolo", peso="bold", px=p.stile["corpo_titolo_px"],
                     allinea="centro")
        y = bb[3] + px * 0.5
        p.riga(p.margine, round(y), p.W - p.margine, spessore=2)
        if p.stile["spazio_sopra"]:
            y = _paragrafo(p, y, p.stile["spazio_sopra"], rng)
        larg = (p.W - 2 * p.margine) / 2
        serve = max(p.misura(c["nome"] + ":")[0] + 8 + p.misura(c["valore"], "bold")[0] for c in campi) + 16
        colonne = 2 if serve <= larg else 1  # una colonna se una voce non sta in metà pagina
        y0 = y
        for k, c in enumerate(campi):
            col, r = (k % 2, k // 2) if colonne == 2 else (0, k)
            yy = y0 + (r + 1) * px * 1.9
            bn = p.testo(p.margine + col * larg, yy, c["nome"] + ":", "nome_campo", campo=c["nome"], parte="nome",
                         colore=(70, 70, 70))
            p.testo(bn[2] + 8, yy, c["valore"], "valore_campo", peso="bold", campo=c["nome"], parte="valore")
        y = y0 + (((len(campi) + 1) // 2) if colonne == 2 else len(campi)) * px * 1.9
    else:  # puntini (stile riservato): scheda centrata con voci e puntini
        bb = p.testo(p.W / 2, y + px * 2.0, rec["intestazione"], "titolo", peso="bold", px=p.stile["corpo_titolo_px"],
                     allinea="centro")
        y = bb[3]
        coppie = [(c["nome"], c["valore"], {"nome": {"campo": c["nome"], "parte": "nome"},
                                            "valore": {"campo": c["nome"], "parte": "valore"}}) for c in campi]
        y = _puntini(p, y, coppie, p.W - 2 * p.margine - 20)
    y += px * 1.9
    p.testo(p.margine, y, rec["nota"], "nota", px=px - 2, colore=(80, 80, 80))
    if p.stile["spazio_sotto"]:
        y = _paragrafo(p, y, p.stile["spazio_sotto"], rng)
    return y


def rendi(rec: dict, stile: dict) -> tuple[bytes, dict]:
    rng = random.Random(stile["seme_testo"])
    p = _Pagina(stile)
    fondo = {"tabella": _rendi_tabella, "scheda": _rendi_scheda, "documento": _rendi_documento}[rec["tipo"]](rec, p, rng)
    png_bytes, layout = p.chiudi(fondo)
    from . import mm_comune as C

    for t in layout["testi"]:
        t.update(C.altezze_glifi(t["testo"], os.path.join(_dir_font(), t["font"]), t["corpo_px"]))
    return png_bytes, layout


def unisci_geometria(geometrie: list[dict]) -> dict:
    out = {}
    for g in geometrie:
        for k, v in g.items():
            out[k] = v if k == "blocchi" and k not in out else (out[k] if k == "blocchi" else max(v, out.get(k, 0)))
    return out


def testi_risposta(rec: dict, d: dict, compito: str, layout: dict) -> tuple[list[str], list[list[float]]]:
    """(stringhe che la pagina mostra come risposta, loro riquadri), ritrovate dalle etichette disegnate (riga e colonna,
    nome della voce o del campo) e non dagli indici del record: serve al controllo del gold e alla posizione della
    risposta."""
    det = d["dettaglio"]
    T = layout["testi"]
    if compito == "pagine/cella":
        righe = [t for t in T if t["ruolo"] == "etichetta_riga" and t["testo"] == det["riga"]]
        colonne = [t for t in T if t["ruolo"] == "intestazione" and t["testo"] == det["colonna"]]
        if len(righe) != 1 or len(colonne) != 1:
            return [], []
        cella = [righe[0]["cella"][0], colonne[0]["cella"][1]]
        trovati = [t for t in T if t["ruolo"] == "cella" and t["cella"] == cella]
        return [t["testo"] for t in trovati], [t["bbox"] for t in trovati]
    if compito == "pagine/unita":
        nomi = [t for t in T if t.get("parte") == "nome" and t["testo"].rstrip(":") == det["voce"]]
        voce = nomi[0]["voce"] if len(nomi) == 1 else det["voce"]
        parti = [t for t in T if t.get("voce") == voce]
        insieme = [t for t in parti if t.get("parte") == "valore_unita"]
        if insieme:
            return [t["testo"] for t in insieme], [t["bbox"] for t in insieme]
        val = [t for t in parti if t.get("parte") == "valore"]
        uni = [t for t in parti if t.get("parte") == "unita"]
        if not uni and len(val) == 1:  # unità nell'intestazione «Nome (unità)» della stessa colonna
            intest = [t for t in T if t["ruolo"] == "intestazione" and t["testo"].startswith(det["voce"] + " (")
                      and t.get("rettangolo_cella", [None])[0] == val[0]["rettangolo_cella"][0]]
            if len(intest) == 1:
                testo = intest[0]["testo"]
                return [f"{val[0]['testo']} {testo[len(det['voce']) + 2:-1]}"], [val[0]["bbox"], intest[0]["bbox"]]
            return [], []
        return ([f"{v['testo']} {u['testo']}" for v in val for u in uni],
                [t["bbox"] for t in val + uni])
    nomi = [t for t in T if t.get("campo") is not None and t.get("parte") == "nome" and t["testo"].rstrip(":") == det["campo"]]
    if len(nomi) != 1:
        return [], []
    trovati = [t for t in T if t.get("campo") == nomi[0]["campo"] and t.get("parte") == "valore"]
    return [t["testo"] for t in trovati], [t["bbox"] for t in trovati]


def controlli(variante: dict, layout: dict) -> list[dict]:
    from . import mm_comune as C

    rec, compito = variante["record"], variante["compito"]
    out = []
    ric = ricalcola(rec, variante, compito)
    out.append({"nome": "pagine/gold_ricalcolato", "ok": ric == variante["gold"], "dettaglio": {"ricalcolato": ric}})
    errori = coerenza(rec)
    out.append({"nome": "pagine/record_coerente", "ok": not errori, "dettaglio": errori[:5]})
    disegnate, _ = testi_risposta(rec, variante, compito, layout)
    out.append({"nome": "pagine/gold_disegnato_al_suo_posto", "ok": disegnate == [variante["gold"]],
                "dettaglio": {"disegnate": disegnate}})
    fuori = [t["testo"] for t in layout["testi"] if "rettangolo_cella" in t and not (
        t["bbox"][0] >= t["rettangolo_cella"][0] + 2 and t["bbox"][2] <= t["rettangolo_cella"][2] - 2
        and t["bbox"][1] >= t["rettangolo_cella"][1] + 1 and t["bbox"][3] <= t["rettangolo_cella"][3] - 1)]
    out.append({"nome": "pagine/testo_dentro_la_cella", "ok": not fuori, "dettaglio": fuori[:5]})
    su_righe = [t["testo"] for t in layout["testi"] for r in layout["righe"] if C.interseca(t["bbox"], r, 0.0)]
    out.append({"nome": "pagine/testo_lontano_dalle_righe", "ok": not su_righe, "dettaglio": su_righe[:5]})
    return out
