"""Mix F1 multimodale per il confronto delle sei architetture (incarico di Davide del 2026-12-03, scheda §17): piano delle
tre famiglie nuove, sottocampione della geometria, selezione con la posizione della risposta bilanciata per quadrante.

**Esposizioni** (`ESPOSIZIONI`, una epoca): 57.676, di cui 34.606 di geometria, 8.651 di grafici, 8.651 di formule e
5.768 di tabelle o pagine singole. Le quote sono per esposizione.

**Geometria** (`sottocampione_geometria`): dal mix del confronto fra livelli (`data/f1/zero-1`, 57.676 esposizioni). Le
origini a coppie restano intere, con entrambe le varianti: coppie del pilota (3.600), coppie con le lettere scambiate
(1.200) ed elenco sulle coppie delle lettere (366). Il resto (mix ampio, 49.276, ed elenco sul mix ampio, 3.234) si
riduce con la stessa frazione fino a 34.606: quota per strato (origine e compito) col metodo dei resti più grandi,
dentro lo strato le scene con sha256(SEME_GEOMETRIA/scena) più basso. Così ogni compito geometrico resta, con la sua
quota relativa.

**Famiglie nuove** (`PIANO_MIX`): gli stessi generatori, compiti e tipi di coppia del campione 32078 (mm_campione.PIANO).
- **Addestramento:** i totali per cella (`TOTALI_ADDESTRAMENTO`) comprendono i 120 esempi di addestramento del campione
  32078, rivisti da Davide, che restano nel loro split; le istanze nuove sono la differenza.
  - Coppie: 16 esempi su 60 per famiglia, la proporzione del campione (1.153 coppie per grafici e formule, 769 per le
    pagine), divise in parti uguali fra i tipi.
  - Singoli: parti uguali fra i compiti di grafici e pagine; per le formule trascrizione e dettaglio come nel campione
    (19 a 11).
- **Sviluppo nuovo** (`SVILUPPO_NUOVO`): per famiglia 240 esempi con gli stili dell'addestramento e 120 con lo stile
  riservato allo sviluppo (stesso renderer, altro font e impaginazione), con la stessa quota di coppie; più i 60 esempi
  di sviluppo del campione 32078 (12 + 8 per famiglia).
- **Istanze nuove:** seme SEME_MIX, prefisso `mm1-`; le chiavi di tutti i candidati del campione 32078 sono escluse, così
  nessuna istanza nuova coincide con una del campione.

**Pagine** (`quote_quadranti`, `quadrante`): in ogni flusso la posizione della risposta (centro del primo riquadro del
gold, variante a per le coppie) è bilanciata fra i quattro quadranti dell'immagine. Per l'addestramento il bilanciamento
vale sul totale con gli esempi del campione 32078. Un candidato valido nel quadrante già completo non si prende subito,
senza cambiare split; se i candidati del flusso finiscono prima che i quadranti più rari siano completi, la quota si
completa coi validi rimandati nell'ordine del flusso e il numero resta registrato (`fuori_quota_quadrante`).

Solo libreria standard qui; la resa usa mm_campione.
"""
from __future__ import annotations

import hashlib
import random
from collections import Counter, defaultdict

from . import mm_campione as M
from . import mm_pagine

SEME_MIX = 20261204
SEME_GEOMETRIA = "f1-mm-1/geometria"
PREFISSO = "mm1-"
CIFRE = 5
RISERVA_MIX = {"grafici": 3, "formule": 2, "pagine": 8}  # candidati per esempio richiesto; le pagine anche per i quadranti
ESPOSIZIONI = 57676
QUOTE_FAMIGLIE = {"geometria": 34606, "grafici": 8651, "formule": 8651, "pagine": 5768}
QUOTA_COPPIE = (16, 60)  # esempi in coppia per esempi della famiglia, come nel campione 32078
ORIGINI_GEOMETRIA_INTERE = ("pilota1-31880", "lettere-1", "elenco-lettere-1")
ORIGINI_GEOMETRIA_RIDOTTE = ("f1-proiettore-1", "elenco-ampio-1")
ORIGINE_MM, ORIGINE_MM_COPPIE = "mm-1", "mm-coppie-1"
ORIGINE_CAMPIONE, ORIGINE_CAMPIONE_COPPIE = "campione-mm-32078", "campione-mm-32078-coppie"
QUADRANTI = ("alto-sinistra", "alto-destra", "basso-sinistra", "basso-destra")
CAPACITA_MM = {"grafici": "grafici di dati", "formule": "formule e OCR matematico", "pagine": "tabelle e pagine"}

# Totali di addestramento per cella, campione 32078 compreso.
TOTALI_ADDESTRAMENTO = {
    "grafici/valore": 2115, "grafici/serie": 2115, "grafici/confronto": 2115,
    "legenda-serie": 289, "legenda-valore": 288, "valore-cambiato": 288, "categorie-scambiate": 288,
    "formule/trascrizione": 4018, "formule/dettaglio": 2327,
    "somma-prodotto": 193, "segno": 192, "frazione-invertita": 192, "esponente": 192, "pedice": 192, "apice-pedice": 192,
    "pagine/cella": 1410, "pagine/unita": 1410, "pagine/campo": 1410,
    "cella-valore": 154, "righe-scambiate": 154, "unita-cambiata": 154, "campo-valore": 154, "etichette-scambiate": 153,
}
# Sviluppo nuovo per cella: (stili dell'addestramento, stile riservato allo sviluppo).
SVILUPPO_NUOVO = {
    "grafici/valore": (59, 30), "grafici/serie": (59, 29), "grafici/confronto": (58, 29),
    "legenda-serie": (8, 4), "legenda-valore": (8, 4), "valore-cambiato": (8, 4), "categorie-scambiate": (8, 4),
    "formule/trascrizione": (111, 56), "formule/dettaglio": (65, 32),
    "somma-prodotto": (6, 3), "segno": (6, 3), "frazione-invertita": (5, 3), "esponente": (5, 3), "pedice": (5, 2),
    "apice-pedice": (5, 2),
    "pagine/cella": (59, 30), "pagine/unita": (59, 29), "pagine/campo": (58, 29),
    "cella-valore": (7, 4), "righe-scambiate": (7, 3), "unita-cambiata": (6, 3), "campo-valore": (6, 3),
    "etichette-scambiate": (6, 3),
}


def _piano() -> tuple[M.Cella, ...]:
    out = []
    for c in M.PIANO:
        nuovi = TOTALI_ADDESTRAMENTO[c.nome] - c.quote[0]
        noti, nuovo = SVILUPPO_NUOVO[c.nome]
        out.append(M.Cella(c.famiglia, c.genere, c.nome, (nuovi, noti, nuovo), c.strati))
    return tuple(out)


PIANO_MIX = _piano()


def esempi_per_cella(cella: M.Cella, quota: int) -> int:
    return quota * (2 if cella.genere == "coppia" else 1)


def conti_piano() -> dict:
    """Esempi per famiglia e condizione: istanze nuove, campione 32078 e totali, con la quota di coppie."""
    out: dict = {}
    for c, c32 in zip(PIANO_MIX, M.PIANO):
        f = out.setdefault(c.famiglia, {k: Counter() for k in ("nuovi", "campione", "coppie_nuove", "coppie_campione")})
        for cond, q, q32 in zip(M.CONDIZIONI, c.quote, c32.quote):
            f["nuovi"][cond] += esempi_per_cella(c, q)
            f["campione"][cond] += esempi_per_cella(c32, q32)
            if c.genere == "coppia":
                f["coppie_nuove"][cond] += q
                f["coppie_campione"][cond] += q32
    return {fam: {k: dict(v) for k, v in d.items()} for fam, d in out.items()}


def verifica_piano() -> dict:
    """Controlli del piano registrato: totali di addestramento per famiglia, quota di coppie, nove compiti, celle uguali
    a quelle del campione, quote non negative."""
    conti = conti_piano()
    out = {}
    for fam in M.MODULI:
        tot = conti[fam]["nuovi"]["addestramento"] + conti[fam]["campione"]["addestramento"]
        coppie = conti[fam]["coppie_nuove"].get("addestramento", 0) + conti[fam]["coppie_campione"].get("addestramento", 0)
        atteso_coppie = coppie_attese(fam)
        out[fam] = {"addestramento": tot, "atteso": QUOTE_FAMIGLIE[fam], "coppie": coppie, "coppie_attese": atteso_coppie,
                    "ok": tot == QUOTE_FAMIGLIE[fam] and abs(coppie - atteso_coppie) <= 1}
    # otto compiti, gli stessi del campione 32078 (il suo rapporto diceva «nove» per errore: 3 + 2 + 3)
    out["otto_compiti_del_campione"] = sorted({c.nome for c in PIANO_MIX if c.genere == "singolo"}) == sorted(
        c.nome for c in M.PIANO if c.genere == "singolo") and len({c.nome for c in PIANO_MIX if c.genere == "singolo"}) == 8
    out["quote_non_negative"] = all(q >= 0 for c in PIANO_MIX for q in c.quote)
    out["geometria_piu_famiglie"] = sum(QUOTE_FAMIGLIE.values()) == ESPOSIZIONI
    out["ok"] = all(v["ok"] if isinstance(v, dict) else v for v in out.values())
    return out


def coppie_attese(famiglia: str) -> int:
    """Coppie di addestramento attese: QUOTA_COPPIE degli esempi della famiglia, diviso 2 e arrotondato."""
    return round(QUOTE_FAMIGLIE[famiglia] * QUOTA_COPPIE[0] / QUOTA_COPPIE[1] / 2)


# ---------------------------------------------------------------- geometria

def resti_piu_grandi(conti: dict[str, int], totale: int) -> dict[str, int]:
    """Quote intere proporzionali a conti con somma totale (metodo dei resti più grandi, a parità il nome)."""
    n = sum(conti.values())
    base = {k: v * totale // n for k, v in conti.items()}
    resto = totale - sum(base.values())
    ordine = sorted(conti, key=lambda k: (-((conti[k] * totale) % n), k))
    for k in ordine[:resto]:
        base[k] += 1
    return base


def sottocampione_geometria(righe: list[dict], quota: int = QUOTE_FAMIGLIE["geometria"]) -> tuple[list[dict], dict]:
    """(righe tenute nell'ordine del file, conteggi). Vedi il modulo."""
    origini = Counter(r["origine"] for r in righe)
    if set(origini) != set(ORIGINI_GEOMETRIA_INTERE) | set(ORIGINI_GEOMETRIA_RIDOTTE):
        raise ValueError(f"origini della geometria {dict(origini)}")
    intere = [r for r in righe if r["origine"] in ORIGINI_GEOMETRIA_INTERE]
    ridotte = [r for r in righe if r["origine"] in ORIGINI_GEOMETRIA_RIDOTTE]
    strati: dict[str, list[dict]] = defaultdict(list)
    for r in ridotte:
        strati[f"{r['origine']}|{r['compito']}"].append(r)
    quote = resti_piu_grandi({k: len(v) for k, v in strati.items()}, quota - len(intere))
    tenute = {r["scena"] for r in intere}
    for k, v in strati.items():
        v = sorted(v, key=lambda r: hashlib.sha256(f"{SEME_GEOMETRIA}/{r['scena']}".encode()).hexdigest())
        tenute |= {r["scena"] for r in v[:quote[k]]}
    out = [r for r in righe if r["scena"] in tenute]
    coppie = Counter(r["coppia"] for r in out if r["coppia"])
    info = {"esposizioni": len(out), "intere": dict(Counter(r["origine"] for r in intere)),
            "frazione_ridotte": round((quota - len(intere)) / len(ridotte), 6),
            "per_origine": dict(sorted(Counter(r["origine"] for r in out).items())),
            "per_compito": dict(sorted(Counter(r["compito"] for r in out).items())),
            "per_strato": {k: {"prima": len(strati[k]), "dopo": quote[k]} for k in sorted(strati)},
            "coppie_intere": all(n == 2 for n in coppie.values()),
            "compiti_prima": len({r["compito"] for r in righe}), "compiti_dopo": len({r["compito"] for r in out})}
    return out, info


# ---------------------------------------------------------------- pagine: quadranti

def quadrante(x: float, y: float) -> str:
    """Quadrante del punto (frazioni di larghezza e altezza, origine in alto a sinistra)."""
    return QUADRANTI[(2 if y >= 0.5 else 0) + (1 if x >= 0.5 else 0)]


def posizione_risposta(variante: dict, layout: dict) -> list[float] | None:
    """Centro del primo riquadro del gold in frazioni dell'immagine (come mm_campione.riga_manifest)."""
    _, riquadri = mm_pagine.testi_risposta(variante["record"], variante, variante["compito"], layout)
    if not riquadri:
        return None
    r0 = riquadri[0]
    return [round((r0[0] + r0[2]) / 2 / layout["larghezza"], 3), round((r0[1] + r0[3]) / 2 / layout["altezza"], 3)]


def quote_quadranti(totale: int, gia_presenti: Counter, chiave: str) -> dict[str, int]:
    """Quote nuove dei quattro quadranti per un flusso: `totale` è istanze nuove più quelle già presenti (campione
    32078). Ogni posto nuovo va al quadrante col totale più basso (già presenti più assegnati), a parità nell'ordine
    estratto da `chiave`: con pochi già presenti è la divisione in parti uguali del totale; se i già presenti superano
    la parte di un quadrante, gli altri si avvicinano il più possibile."""
    ordine = list(QUADRANTI)
    random.Random(f"{SEME_MIX}|quadranti|{chiave}").shuffle(ordine)
    nuovi = totale - sum(gia_presenti.get(q, 0) for q in QUADRANTI)
    if nuovi < 0:
        raise ValueError(f"{chiave}: già presenti {dict(gia_presenti)} oltre il totale {totale}")
    out = {q: 0 for q in QUADRANTI}
    for _ in range(nuovi):
        q = min(ordine, key=lambda x: (gia_presenti.get(x, 0) + out[x], ordine.index(x)))
        out[q] += 1
    return out


# ---------------------------------------------------------------- selezione

def seleziona_mix(candidati: list[dict], conta_token=None, decontaminazione=None, gia_presenti: dict | None = None,
                  controllo_extra=None, consegna=None, registro=None, piano: tuple | None = None) -> tuple[dict, list[dict]]:
    """Per ogni flusso (famiglia, cella, condizione), nell'ordine dei candidati congelati, i primi validi fino alla quota
    del piano; per le pagine anche fino alle quote dei quadranti. Ogni scelto passa a consegna(cand, esito, info), che
    ne scrive le immagini; restituisce (conteggi per flusso, scarti). Immagini identiche a una già scelta si scartano.
    controllo_extra(cand, esito) -> motivi aggiuntivi (vicinanza al supplemento, formule del supplemento).
    gia_presenti[(cella, condizione)] = Counter dei quadranti già occupati (campione 32078)."""
    gia_presenti = gia_presenti or {}
    quote = {(c.famiglia, c.nome, cond): q for c in (piano or PIANO_MIX) for cond, q in zip(M.CONDIZIONI, c.quote)}
    per_flusso: dict[tuple, list[dict]] = defaultdict(list)
    for cand in candidati:
        per_flusso[(cand["famiglia"], cand["cella"], cand["condizione"])].append(cand)
    visti: dict[str, str] = {}
    scarti: list[dict] = []
    conti: dict[str, dict] = {}
    for chiave, q in quote.items():
        if q == 0:
            continue
        fam, cella, cond = chiave
        lista = per_flusso.get(chiave, [])
        quad = None
        if fam == "pagine":
            totale = q + sum(gia_presenti.get((cella, cond), Counter()).values())
            quad = quote_quadranti(totale, gia_presenti.get((cella, cond), Counter()), f"{cella}|{cond}")
        presi, completi, esaminati = 0, 0, 0
        presi_quad = Counter()
        rimandati: list[tuple] = []  # validi in un quadrante già completo, per il riempimento di riserva
        for cand in lista:
            if presi >= q:
                break
            esaminati += 1
            esito = M.rendi_e_controlla(cand, conta_token, decontaminazione)
            if esito["ok"] and controllo_extra is not None:
                esito["motivi"] += controllo_extra(cand, esito)
                esito["ok"] = not esito["motivi"]
            hs = []
            if esito["ok"]:
                for png_bytes, _ in esito["rese"]:
                    h = hashlib.sha256(png_bytes).hexdigest()
                    hs.append(h)
                    if h in visti:
                        esito["ok"] = False
                        esito["motivi"].append(f"immagine identica a {visti[h]}")
            info = {}
            if esito["ok"] and fam == "pagine":
                pos = posizione_risposta(cand["varianti"][0], esito["rese"][0][1])
                if pos is None:
                    esito["ok"] = False
                    esito["motivi"].append("posizione della risposta non trovata")
                else:
                    info = {"posizione_risposta": pos, "quadrante": quadrante(*pos)}
                    if presi_quad[info["quadrante"]] >= quad[info["quadrante"]]:
                        completi += 1
                        if len(rimandati) < q:
                            rimandati.append((cand, esito, info, hs))
                        continue  # valido, ma il quadrante è già completo
            if not esito["ok"]:
                scarti.append({"istanza": cand["istanza"], "split": cand["split"], "condizione": cand["condizione"],
                               "cella": cand["cella"], "stile": cand["stile"]["id"], "motivi": esito["motivi"]})
                if registro:
                    registro(f"scartato {cand['istanza']}: {'; '.join(esito['motivi'][:3])}")
                continue
            for h in hs:
                visti[h] = cand["istanza"]
            presi += 1
            if info:
                presi_quad[info["quadrante"]] += 1
            if consegna is not None:
                consegna(cand, esito, info)
        # candidati finiti senza completare i quadranti più rari: si completa coi validi rimandati, nell'ordine del
        # flusso, e lo squilibrio resta registrato (fuori_quota)
        fuori_quota = 0
        for cand, esito, info, hs in rimandati:
            if presi >= q:
                break
            if any(h in visti for h in hs):
                continue
            for h in hs:
                visti[h] = cand["istanza"]
            presi += 1
            fuori_quota += 1
            presi_quad[info["quadrante"]] += 1
            if consegna is not None:
                consegna(cand, esito, {**info, "fuori_quota_quadrante": True})
        conti["|".join(chiave)] = {"quota": q, "presi": presi, "candidati": len(lista), "esaminati": esaminati,
                                   "validi_in_quadrante_completo": completi, "fuori_quota_quadrante": fuori_quota,
                                   **({"quote_quadranti": quad, "presi_per_quadrante": dict(presi_quad)} if quad else {})}
        if presi < q:
            raise RuntimeError(f"quota non raggiunta in {chiave}: {presi}/{q} su {len(lista)} candidati")
    return conti, scarti
