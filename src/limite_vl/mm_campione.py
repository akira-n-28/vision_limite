"""Campione multimodale di revisione (scheda §16): piano, assegnazione agli split prima della resa, resa, controlli e
righe del manifest. Lo usa scripts/campione_mm.py.

**Piano** (`PIANO`): per ogni famiglia 60 esempi, 40 di addestramento (30 singoli e 5 coppie) e 20 di sviluppo, di
cui 12 con gli stili dell'addestramento (8 singoli e 2 coppie) e 8 con uno stile che l'addestramento non ha (6
singoli e 1 coppia). L'unità è l'istanza (scena, formula, tabella o documento): le due varianti di una coppia sono
la stessa istanza e stanno sempre nello stesso split.

**Assegnazione prima della resa.** Ogni cella del piano (compito o tipo di coppia) ha tre flussi di candidati, uno
per condizione (addestramento, sviluppo con stili noti, sviluppo con lo stile nuovo), con generatori casuali
indipendenti seminati da (seme, famiglia, cella, condizione) e la stessa distribuzione: un'istanza nasce nel suo
split. Un candidato la cui chiave (tabella sorgente, scrittura canonica, record) esiste già in un flusso precedente
della famiglia si scarta, quindi gli split non condividono istanze. Ogni flusso ha RISERVA candidati per esempio
richiesto; l'elenco completo, con gli stili, si scrive e se ne registra lo sha256 prima di disegnare qualsiasi
immagine. Dopo la resa si prendono, nell'ordine del flusso, i primi candidati che superano tutti i controlli; gli
altri restano nel registro degli scarti col motivo. Nessun candidato cambia split.

Solo libreria standard qui; i moduli delle famiglie usano matplotlib, numpy e Pillow nella resa.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass

from . import mm_comune as C
from . import mm_correttore, mm_formule, mm_grafici, mm_pagine

FORMATO = "campione-mm/1"
RISERVA = 4
CONDIZIONI = ("addestramento", "sviluppo-stili-noti", "sviluppo-stile-nuovo")
SPLIT_DI = {"addestramento": "addestramento", "sviluppo-stili-noti": "sviluppo", "sviluppo-stile-nuovo": "sviluppo"}
SIGLA = {"addestramento": "a", "sviluppo-stili-noti": "s", "sviluppo-stile-nuovo": "n"}
MODULI = {"grafici": mm_grafici, "formule": mm_formule, "pagine": mm_pagine}
PREFISSI = {"grafici": "G", "formule": "F", "pagine": "T"}
DISTANZA_COPPIE = 8  # posizioni minime fra le due varianti di una coppia nell'ordine della galleria
MAX_TOKEN_RISPOSTA = 32  # max_nuovi_token della valutazione F1, EOS compreso
FINESTRA_LOCALE = 1024  # finestra locale di Violetto (scheda §4.4)
MAX_FRAZIONE_DIFFERENZA = 0.35  # la modifica di una coppia occupa al più questa frazione dell'immagine


@dataclass(frozen=True)
class Cella:
    famiglia: str
    genere: str  # singolo o coppia
    nome: str  # compito o tipo di coppia
    quote: tuple[int, int, int]  # addestramento, sviluppo con stili noti, sviluppo con lo stile nuovo
    strati: tuple[str, ...] = ("",)


PIANO = (
    Cella("grafici", "singolo", "grafici/valore", (10, 3, 2), ("barre", "linee")),
    Cella("grafici", "singolo", "grafici/serie", (10, 2, 2), ("barre", "linee")),
    Cella("grafici", "singolo", "grafici/confronto", (10, 3, 2), ("barre", "linee")),
    Cella("grafici", "coppia", "legenda-serie", (2, 0, 1)),
    Cella("grafici", "coppia", "legenda-valore", (1, 1, 0)),
    Cella("grafici", "coppia", "valore-cambiato", (1, 1, 0)),
    Cella("grafici", "coppia", "categorie-scambiate", (1, 0, 0)),
    Cella("formule", "singolo", "formule/trascrizione", (19, 5, 4), mm_formule.STRATI_TRASCRIZIONE),
    Cella("formule", "singolo", "formule/dettaglio", (11, 3, 2), mm_formule.STRATI_DETTAGLIO),
    Cella("formule", "coppia", "somma-prodotto", (1, 1, 0)),
    Cella("formule", "coppia", "segno", (1, 0, 0)),
    Cella("formule", "coppia", "frazione-invertita", (1, 0, 0)),
    Cella("formule", "coppia", "esponente", (1, 1, 0)),
    Cella("formule", "coppia", "pedice", (1, 0, 0)),
    Cella("formule", "coppia", "apice-pedice", (0, 0, 1)),
    Cella("pagine", "singolo", "pagine/cella", (10, 3, 2)),
    Cella("pagine", "singolo", "pagine/unita", (10, 2, 2)),
    Cella("pagine", "singolo", "pagine/campo", (10, 3, 2)),
    Cella("pagine", "coppia", "cella-valore", (1, 1, 0)),
    Cella("pagine", "coppia", "righe-scambiate", (1, 0, 0)),
    Cella("pagine", "coppia", "unita-cambiata", (1, 0, 1)),
    Cella("pagine", "coppia", "campo-valore", (1, 1, 0)),
    Cella("pagine", "coppia", "etichette-scambiate", (1, 0, 0)),
)


def esempi_previsti(famiglia: str | None = None) -> dict[str, int]:
    out = {c: 0 for c in CONDIZIONI}
    for cella in PIANO:
        if famiglia and cella.famiglia != famiglia:
            continue
        for c, q in zip(CONDIZIONI, cella.quote):
            out[c] += q * (2 if cella.genere == "coppia" else 1)
    return out


def tipo_risposta(famiglia: str, variante: dict) -> str:
    if famiglia == "formule":
        return "formula"
    return variante["tipo_risposta"]


def contesto(variante: dict) -> list[str]:
    """Nomi visibili che possono contenere cifre (categorie, serie, righe, colonne, voci, campi): il correttore li toglie
    prima di cercare i numeri."""
    rec = variante["record"]
    nomi: list[str] = []
    if "categorie" in rec:
        nomi += rec["categorie"] + [s["nome"] for s in rec["serie"]]
    if rec.get("tipo") == "tabella":
        nomi += rec["colonne"] + [r["etichetta"] for r in rec["righe"]]
    return nomi


def _stili(famiglia: str, cella: Cella) -> tuple[tuple[str, ...], str]:
    mod = MODULI[famiglia]
    if famiglia == "pagine":
        compito = cella.nome if cella.genere == "singolo" else mm_pagine.COPPIE[cella.nome]
        return mod.STILI_ADDESTRAMENTO[compito], mod.STILE_RISERVATO
    return mod.STILI_ADDESTRAMENTO, mod.STILE_RISERVATO


def _genera(mod, cella: Cella, rng: random.Random, strato: str) -> dict | None:
    if cella.genere == "coppia":
        return mod.candidato_coppia(rng, cella.nome)
    if cella.famiglia == "grafici":
        return mod.candidato(rng, cella.nome, strato)
    if cella.famiglia == "formule":
        return mod.candidato(rng, cella.nome, strato)
    return mod.candidato(rng, cella.nome)


def flussi(seme: int, max_tentativi: int = 20000, piano: tuple[Cella, ...] | None = None,
           riserva: dict[str, int] | None = None, prefisso: str = "", cifre: int = 3,
           chiavi_escluse: set[str] | None = None) -> tuple[list[dict], dict]:
    """(candidati di tutti i flussi nell'ordine, conteggi dei tentativi): l'assegnazione prima della resa.
    Senza argomenti facoltativi è l'assegnazione del campione (PIANO, RISERVA, nomi a tre cifre). Il mix F1
    (limite_vl.mm_mix) passa il suo piano, la riserva per famiglia, un prefisso dei nomi delle istanze e le chiavi già
    usate altrove (campione 32078), che si scartano come quelle già usate nella famiglia."""
    piano = PIANO if piano is None else piano
    out: list[dict] = []
    conti: dict = {}
    for famiglia in MODULI:
        chiavi: dict[str, str] = {}
        mod = MODULI[famiglia]
        r_fam = RISERVA if riserva is None else riserva[famiglia]
        for cella in (c for c in piano if c.famiglia == famiglia):
            stili_noti, stile_nuovo = _stili(famiglia, cella)
            for condizione, quota in zip(CONDIZIONI, cella.quote):
                if quota == 0:
                    continue
                rng = random.Random(f"{seme}|{famiglia}|{cella.nome}|{condizione}")
                off_strato = rng.randrange(len(cella.strati))
                off_stile = rng.randrange(len(stili_noti))
                presi, nulli, doppi, esclusi, k = 0, 0, 0, 0, 0
                while presi < r_fam * quota:
                    k += 1
                    if k > max_tentativi:
                        raise RuntimeError(f"{famiglia}/{cella.nome}/{condizione}: {presi} candidati in {k} tentativi")
                    strato = cella.strati[(off_strato + presi) % len(cella.strati)]
                    cand = _genera(mod, cella, rng, strato)
                    if cand is None:
                        nulli += 1
                        continue
                    if any(ch in chiavi for ch in cand["chiavi"]):
                        doppi += 1
                        continue
                    if chiavi_escluse and any(ch in chiavi_escluse for ch in cand["chiavi"]):
                        esclusi += 1
                        continue
                    istanza = f"{prefisso}{famiglia}-{cella.nome.split('/')[-1]}-{SIGLA[condizione]}{presi + 1:0{cifre}d}"
                    for ch in cand["chiavi"]:
                        chiavi[ch] = istanza
                    stile_id = (stile_nuovo if condizione == "sviluppo-stile-nuovo"
                                else stili_noti[(off_stile + presi) % len(stili_noti)])
                    stile = mod.parametri_stile(random.Random(f"{seme}|stile|{istanza}"), stile_id)
                    out.append({"istanza": istanza, "famiglia": famiglia, "genere": cella.genere, "cella": cella.nome,
                                "strato": strato, "condizione": condizione, "split": SPLIT_DI[condizione],
                                "ordine_flusso": presi, "stile": stile, "varianti": cand["varianti"],
                                "chiavi": cand["chiavi"], "modifica": cand.get("modifica")})
                    presi += 1
                conti[f"{famiglia}|{cella.nome}|{condizione}"] = {"candidati": presi, "tentativi": k,
                                                                  "generatore_nullo": nulli, "chiave_gia_usata": doppi}
                if chiavi_escluse is not None:
                    conti[f"{famiglia}|{cella.nome}|{condizione}"]["chiave_esclusa"] = esclusi
    return out, conti


def assegnazione_json(candidati: list[dict]) -> str:
    """Elenco congelato prima della resa: istanza, split, condizione, chiavi e stile di ogni candidato."""
    righe = [{"istanza": c["istanza"], "split": c["split"], "condizione": c["condizione"], "cella": c["cella"],
              "strato": c["strato"], "ordine_flusso": c["ordine_flusso"], "chiavi": c["chiavi"],
              "stile": c["stile"]["id"], "domande": [v["domanda"] for v in c["varianti"]],
              "gold": [v["gold"] for v in c["varianti"]]} for c in candidati]
    return json.dumps({"formato": FORMATO, "candidati": righe}, ensure_ascii=False, sort_keys=True, indent=1) + "\n"


def sha256_testo(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def controlli_comuni(layout: dict, png_bytes: bytes) -> list[dict]:
    from PIL import Image
    import io

    W, H = layout["larghezza"], layout["altezza"]
    with Image.open(io.BytesIO(png_bytes)) as im:
        dim = im.size
    testi = layout["testi"]
    cifre = [t["altezza_cifre_maiuscole"] for t in testi if t.get("altezza_cifre_maiuscole") is not None]
    xs = [t["altezza_x"] for t in testi if t.get("altezza_x") is not None]
    sov = C.sovrapposizioni([(f"{t['ruolo']}:{t['testo']}", t["bbox"]) for t in testi])
    fuori = [t["testo"] for t in testi if not C.dentro(t["bbox"], W, H)]
    token = (W // C.UNITA) * (H // C.UNITA)
    return [
        {"nome": "comune/lati_multipli_di_32", "ok": dim == (W, H) and W % C.UNITA == 0 and H % C.UNITA == 0,
         "dettaglio": {"dimensioni": list(dim)}},
        {"nome": "comune/token_visivi_entro_768", "ok": token <= 768, "dettaglio": {"token": token}},
        {"nome": "comune/testi_dentro_immagine", "ok": not fuori, "dettaglio": fuori[:5]},
        {"nome": "comune/testi_senza_sovrapposizioni", "ok": not sov, "dettaglio": sov[:5]},
        {"nome": "comune/cifre_e_maiuscole_almeno_10px", "ok": bool(cifre) and min(cifre) >= C.SOGLIA_CIFRE_PX,
         "dettaglio": {"minimo": min(cifre) if cifre else None}},
        {"nome": "comune/altezza_x_almeno_7px", "ok": not xs or min(xs) >= C.SOGLIA_X_PX,
         "dettaglio": {"minimo": min(xs) if xs else None}},
    ]


def controlli_coppia(cand: dict, rese: list[tuple[bytes, dict]]) -> tuple[list[dict], dict]:
    (pa, la), (pb, lb) = rese
    va, vb = cand["varianti"]
    tipo = tipo_risposta(cand["famiglia"], va)
    diff = C.differenza(pa, pb)
    gold_ab = mm_correttore.valuta(tipo, vb["gold"], va["gold"], va.get("opzioni"), contesto(va))["esito"]
    gold_ba = mm_correttore.valuta(tipo, va["gold"], vb["gold"], vb.get("opzioni"), contesto(vb))["esito"]
    out = [
        {"nome": "coppia/stessa_domanda", "ok": va["domanda"] == vb["domanda"]},
        {"nome": "coppia/stesse_dimensioni", "ok": diff["stesse_dimensioni"]},
        {"nome": "coppia/gold_diversi_per_la_regola", "ok": gold_ab != "corretto" and gold_ba != "corretto",
         "dettaglio": {"gold": [va["gold"], vb["gold"]], "esiti": [gold_ab, gold_ba]}},
        {"nome": "coppia/modifica_visibile", "ok": bool(diff.get("pixel_diversi_forti"))},
        {"nome": "coppia/modifica_localizzata", "ok": _localizzata(cand["famiglia"], diff, la, lb), "dettaglio": diff},
    ]
    return out, diff


def _localizzata(famiglia: str, diff: dict, la: dict, lb: dict) -> bool:
    """Grafici e pagine: i pixel cambiati occupano al più MAX_FRAZIONE_DIFFERENZA dell'immagine. Formule: cambiano
    solo i pixel della formula (una modifica di larghezza sposta il resto della riga), non lo sfondo né la cornice."""
    r = diff.get("riquadro")
    if r is None or not diff.get("stesse_dimensioni"):
        return False
    if famiglia != "formule":
        return 0 < diff["frazione_area"] <= MAX_FRAZIONE_DIFFERENZA
    ia, ib = la["inchiostro"], lb["inchiostro"]
    u = [min(ia[0], ib[0]) - 2, min(ia[1], ib[1]) - 2, max(ia[2], ib[2]) + 2, max(ia[3], ib[3]) + 2]
    return u[0] <= r[0] and u[1] <= r[1] and r[2] <= u[2] and r[3] <= u[3]


def controlli_famiglia(famiglia: str, variante: dict, layout: dict, png_bytes: bytes) -> list[dict]:
    if famiglia == "grafici":
        return mm_grafici.controlli(variante, layout, png_bytes)
    return MODULI[famiglia].controlli(variante, layout)


def rendi_e_controlla(cand: dict, conta_token=None, decontaminazione=None) -> dict:
    """Resa delle varianti di un candidato con tutti i controlli. {ok, motivi, rese, controlli, differenza}."""
    mod = MODULI[cand["famiglia"]]
    rese, controlli, motivi = [], [], []
    if decontaminazione is not None:
        for v in cand["varianti"]:
            for m in decontaminazione.prima(cand, v):
                motivi.append(f"decontaminazione: {m}")
    stile = cand["stile"]
    try:
        if cand["genere"] == "coppia":  # prima passata: geometria comune alle due varianti
            prime = [mod.rendi(v["record"], stile)[1]["geometria"] for v in cand["varianti"]]
            stile = {**stile, "geometria": mod.unisci_geometria(prime)}
        disegni = [mod.rendi(v["record"], stile) for v in cand["varianti"]]
    except Exception as e:  # noqa: BLE001 - lo scarto si registra col motivo
        return {"ok": False, "motivi": motivi + [f"resa: {type(e).__name__}: {e}"], "rese": [], "controlli": [],
                "dettagli": []}
    for v, (png_bytes, layout) in zip(cand["varianti"], disegni):
        cs = controlli_comuni(layout, png_bytes) + controlli_famiglia(cand["famiglia"], v, layout, png_bytes)
        auto = mm_correttore.valuta(tipo_risposta(cand["famiglia"], v), v["gold"], v["gold"], v.get("opzioni"),
                                    contesto(v))["esito"]
        cs.append({"nome": "comune/gold_accettato_dalla_regola", "ok": auto == "corretto", "dettaglio": {"esito": auto}})
        if conta_token is not None:
            n = conta_token(v["gold"]) + 1
            cs.append({"nome": "comune/risposta_entro_32_token", "ok": n <= MAX_TOKEN_RISPOSTA,
                       "dettaglio": {"token_con_eos": n}})
        if decontaminazione is not None:
            for m in decontaminazione.dopo(png_bytes):
                motivi.append(f"decontaminazione: {m}")
        controlli.append(cs)
        rese.append((png_bytes, layout))
    diff = None
    if cand["genere"] == "coppia":
        cc, diff = controlli_coppia(cand, rese)
        controlli.append(cc)
    dettagli = []
    for cs in controlli:
        motivi += [f"controllo: {c['nome']}" for c in cs if not c["ok"]]
        dettagli += [{"nome": c["nome"], "dettaglio": c.get("dettaglio")} for c in cs if not c["ok"]]
    return {"ok": not motivi, "motivi": motivi, "rese": rese, "controlli": controlli, "differenza": diff,
            "dettagli": dettagli, "stile_usato": stile}


def seleziona(candidati: list[dict], conta_token=None, decontaminazione=None, registro=None) -> tuple[list[dict], list[dict]]:
    """(scelti con le rese, scarti): per ogni flusso i primi candidati validi fino alla quota, nell'ordine del flusso.
    Le immagini identiche a una già scelta (in qualsiasi split) si scartano."""
    quote = {(c.famiglia, c.nome, cond): q for c in PIANO for cond, q in zip(CONDIZIONI, c.quote)}
    presi: dict[tuple, int] = {}
    scelti, scarti = [], []
    visti: dict[str, str] = {}
    for cand in candidati:
        k = (cand["famiglia"], cand["cella"], cand["condizione"])
        if presi.get(k, 0) >= quote[k]:
            continue
        esito = rendi_e_controlla(cand, conta_token, decontaminazione)
        if esito["ok"]:
            for png_bytes, _ in esito["rese"]:
                h = hashlib.sha256(png_bytes).hexdigest()
                if h in visti:
                    esito["ok"] = False
                    esito["motivi"].append(f"immagine identica a {visti[h]}")
        if not esito["ok"]:
            scarti.append({"istanza": cand["istanza"], "split": cand["split"], "condizione": cand["condizione"],
                           "cella": cand["cella"], "stile": cand["stile"]["id"], "motivi": esito["motivi"],
                           "dettagli": json.loads(json.dumps(esito.get("dettagli", []), default=str))[:6]})
            if registro:
                registro(f"scartato {cand['istanza']}: {'; '.join(esito['motivi'][:3])}")
            continue
        for png_bytes, _ in esito["rese"]:
            visti[hashlib.sha256(png_bytes).hexdigest()] = cand["istanza"]
        presi[k] = presi.get(k, 0) + 1
        scelti.append({**cand, "esito": esito})
    mancanti = {"|".join(k): q - presi.get(k, 0) for k, q in quote.items() if presi.get(k, 0) < q}
    if mancanti:
        raise RuntimeError(f"quote non raggiunte: {mancanti}")
    return scelti, scarti


def ordina_e_numera(scelti: list[dict], seme: int) -> list[dict]:
    """Esempi (uno per variante) con ID G01.., F01.., T01.. in ordine casuale per famiglia, con le due varianti di
    una coppia ad almeno DISTANZA_COPPIE posizioni."""
    from .cieco import shuffled_order

    esempi = []
    for famiglia in MODULI:
        righe = []
        for cand in (s for s in scelti if s["famiglia"] == famiglia):
            for j, (v, (png_bytes, layout), cs) in enumerate(zip(cand["varianti"], cand["esito"]["rese"],
                                                                 cand["esito"]["controlli"])):
                righe.append({"cand": cand, "variante": "ab"[j] if cand["genere"] == "coppia" else None, "v": v,
                              "png": png_bytes, "layout": layout, "controlli": cs})
        ordine = shuffled_order([r["cand"]["istanza"] for r in righe], random.Random(f"{seme}|ordine|{famiglia}"),
                                DISTANZA_COPPIE)
        for pos, i in enumerate(ordine, 1):
            righe[i]["id"] = f"{PREFISSI[famiglia]}{pos:02d}"
        esempi += sorted(righe, key=lambda r: r["id"])
    per_istanza: dict[str, list[dict]] = {}
    for r in esempi:
        per_istanza.setdefault(r["cand"]["istanza"], []).append(r)
    for r in esempi:
        altri = [x["id"] for x in per_istanza[r["cand"]["istanza"]] if x is not r]
        r["compagno"] = altri[0] if altri else None
    return esempi


def riga_manifest(r: dict) -> dict:
    cand, v, lay = r["cand"], r["v"], r["layout"]
    W, H = lay["larghezza"], lay["altezza"]
    testi = lay["testi"]
    cifre = [t["altezza_cifre_maiuscole"] for t in testi if t.get("altezza_cifre_maiuscole") is not None]
    xs = [t["altezza_x"] for t in testi if t.get("altezza_x") is not None]
    out = {"id": r["id"], "famiglia": cand["famiglia"], "split": cand["split"], "condizione": cand["condizione"],
           "stile": cand["stile"]["id"], "stile_nuovo": cand["condizione"] == "sviluppo-stile-nuovo",
           "compito": v["compito"], "cella": cand["cella"], "strato": cand["strato"], "istanza": cand["istanza"],
           "coppia": cand["genere"] == "coppia", "variante": r["variante"], "compagno": r["compagno"],
           "modifica": cand["modifica"], "domanda": v["domanda"], "gold": v["gold"],
           "tipo_risposta": tipo_risposta(cand["famiglia"], v), "opzioni": v.get("opzioni"), "contesto": contesto(v),
           "immagine": f"immagini/{r['id']}.png", "sha256": hashlib.sha256(r["png"]).hexdigest(),
           "dimensioni": [W, H], "griglia_patch": [H // 16, W // 16], "token_visivi": (H // 32) * (W // 32),
           "min_cifre_maiuscole_px": min(cifre) if cifre else None, "min_altezza_x_px": min(xs) if xs else None,
           "controlli": len(r["controlli"]), "controlli_non_superati": [c["nome"] for c in r["controlli"] if not c["ok"]],
           "record": v["record"], "parametri_stile": cand["stile"]}
    if cand["famiglia"] == "pagine":
        _, riquadri = mm_pagine.testi_risposta(v["record"], v, v["compito"], lay)
        if riquadri:
            r0 = riquadri[0]
            out["posizione_risposta"] = [round((r0[0] + r0[2]) / 2 / W, 3), round((r0[1] + r0[3]) / 2 / H, 3)]
        else:
            out["posizione_risposta"] = None
    return out
