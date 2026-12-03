"""Mix del primo run F1 di Limite-VL (proiettore 2×2 + MLP e delimitatori dell'immagine; SigLIP2 e Violetto congelati),
dai sintetici v4 del manifest `synth-v4-candidato-3` (docs/SCHEDA_PILOTA_1.md §11).

**Scene.** Le scene di training sono i record ammessi dello split train del manifest, uno per gruppo (`un_record_per_gruppo`):
i record di un gruppo hanno lo stesso stato della scena e cambiano solo nel disegno, quindi una passata su un record per
gruppo è una passata su scene distinte. Nel gruppo si tiene il record con l'hash più basso (`hash_chiave`). Lo stesso vale
per lo split dev, che dà la valutazione di sviluppo.

**Una domanda per scena** (`seleziona`), scelta in modo riproducibile:
- i compiti candidati di una scena sono quelli ammessi dal manifest per quel record, con almeno una domanda, tolti i
  compiti esclusi (`ESCLUSI`, cioè function/exists di v4) e quelli senza capacità (`CAPACITA`);
- ogni compito appartiene a una capacità; le capacità hanno quote uguali, salvo le domande sì/no sulle etichette
  presenti, che hanno mezza quota (`PESI`), e dentro una capacità i compiti hanno quote uguali (`obiettivi`);
- le scene si visitano nell'ordine di `hash_chiave`; ognuna riceve il compito disponibile più in ritardo sulla sua quota
  (obiettivo × scene visitate − domande già assegnate), a parità il primo in ordine alfabetico;
- dentro il compito, la domanda si estrae dalla chiave (`indice_domanda`).
Così un tipo molto frequente nei record (pair_lr e pair_ud, una domanda per ogni coppia di punti) pesa come gli altri
compiti della sua capacità, e i compiti rari prendono quasi tutte le scene che li offrono.

**Prompt e risposta**: la domanda del generatore, aperta e senza opzioni elencate (salvo i due tipi di v4 che le
nominano nel testo), e la risposta breve del gold; lo stesso formato del pilota (`pilota1_dati.messaggi`, contratto
`f1-prefill-vuoto`).
"""
from __future__ import annotations

import hashlib
import random
from collections import Counter, defaultdict

SEME = "f1-proiettore-1"
ESCLUSI = frozenset({"function/exists"})  # scorciatoia testuale di v4 (S2 §2.14), già bloccata dal manifest
CAPACITA = {
    "misure e coordinate": ("coord/coords", "polygon/side_len", "polygon/angle_val"),
    "localizzazione": ("coord/quadrant", "coord/side_x", "coord/side_y", "polygon/highest", "polygon/lowest",
                       "polygon/leftmost", "polygon/rightmost", "polygon/right_vertex", "polygon/m_side"),
    "relazioni spaziali": ("coord/pair_lr", "coord/pair_ud", "coord/line_on"),
    "conteggio": ("coord/count", "polygon/count", "shapes/count", "shapes/count_type", "function/intersections"),
    "lettura dei grafici": ("function/opens", "function/slope", "function/intercept", "function/vertex_lr",
                            "function/vertex_ud"),
    "riconoscimento delle forme": ("polygon/shape_type", "shapes/label_type", "shapes/has_type"),
    "etichette presenti": ("coord/exists", "polygon/exists", "shapes/exists"),
}
PESI = {c: (0.5 if c == "etichette presenti" else 1.0) for c in CAPACITA}
CAPACITA_DI = {t: c for c, ts in CAPACITA.items() for t in ts}
# come si giudica la risposta (f1_correttore): per i compiti del pilota, i suoi parser
GIUDIZIO = {
    "coord/quadrant": "quadrante", "coord/coords": "coordinate",
    **{t: "conteggio" for t in CAPACITA["conteggio"]},
    **{t: "numero" for t in ("polygon/side_len", "polygon/angle_val")},
    **{t: "etichetta" for t in ("polygon/highest", "polygon/lowest", "polygon/leftmost", "polygon/rightmost",
                                "polygon/right_vertex", "polygon/m_side")},
}
for _t in CAPACITA_DI:
    GIUDIZIO.setdefault(_t, "opzione")
# Compiti aggiunti dopo la selezione del job 31948, fuori da CAPACITA e quindi dalle quote di `obiettivi` e `seleziona`:
# l'elenco delle etichette del confronto F1 da zero (limite_vl.elenco, docs/SCHEDA_PILOTA_1.md §14).
COMPITI_AGGIUNTI = {"coord/elenco": "etichette e ordine"}
# Mix multimodale (limite_vl.mm_mix, scheda §17): gli otto compiti delle tre famiglie nuove, giudicati con
# limite_vl.mm_correttore secondo il tipo di risposta della chiave (limite_vl.mm_punteggio), non qui.
COMPITI_MM = {"grafici/valore": "grafici di dati", "grafici/serie": "grafici di dati", "grafici/confronto": "grafici di dati",
              "formule/trascrizione": "formule e OCR matematico", "formule/dettaglio": "formule e OCR matematico",
              "pagine/cella": "tabelle e pagine", "pagine/unita": "tabelle e pagine", "pagine/campo": "tabelle e pagine"}
COMPITI_AGGIUNTI.update(COMPITI_MM)
CAPACITA_DI.update(COMPITI_AGGIUNTI)
GIUDIZIO["coord/elenco"] = "elenco"
GIUDIZIO.update({t: "mm" for t in COMPITI_MM})
COMPITI_PILOTA = {"quadrant": "coord/quadrant", "coords": "coord/coords", "intersections": "function/intersections"}


def hash_chiave(chiave: str, seme: str = SEME) -> str:
    return hashlib.sha256(f"{seme}/{chiave}".encode()).hexdigest()


def obiettivi() -> dict[str, float]:
    """Quota obiettivo di ogni compito: quota della capacità divisa in parti uguali fra i suoi compiti."""
    tot = sum(PESI.values())
    return {t: PESI[c] / tot / len(ts) for c, ts in CAPACITA.items() for t in ts}


def un_record_per_gruppo(records: list[dict], seme: str = SEME) -> tuple[list[dict], dict]:
    """Un record per gruppo (hash più basso), con i conteggi per famiglia prima e dopo."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        groups[r["gruppo"]].append(r)
    keep = [min(v, key=lambda r: hash_chiave(r["record"], seme)) for v in groups.values()]
    return keep, {"record": len(records), "gruppi": len(groups),
                  "record_per_famiglia": dict(sorted(Counter(r["famiglia"] for r in records).items())),
                  "scene_per_famiglia": dict(sorted(Counter(r["famiglia"] for r in keep).items())),
                  "gruppi_con_piu_record": sum(len(v) > 1 for v in groups.values())}


def compiti_candidati(record: dict) -> list[str]:
    return sorted(c["compito"] for c in record["compiti"]
                  if c["stato"] == "ammesso" and c["domande"] > 0 and c["compito"] not in ESCLUSI
                  and c["compito"] in CAPACITA_DI)


def indice_domanda(record: dict, compito: str, seme: str = SEME) -> int:
    """Posizione nel pool del record (campo qa del manifest) della domanda scelta per il compito, estratta dalla chiave."""
    tipo = compito.split("/", 1)[1]
    pos = [i for i, q in enumerate(record["qa"]) if q["tipo"] == tipo]
    if not pos:
        raise ValueError(f"{record['record']}: nessuna domanda {compito}")
    return random.Random(hash_chiave(record["record"] + "/domanda", seme)).choice(pos)


def seleziona(records: list[dict], seme: str = SEME) -> tuple[list[dict], dict]:
    """[{record, famiglia, compito, capacita, indice}] nell'ordine di visita, e i conteggi. Vedi il modulo."""
    target = obiettivi()
    order = sorted(records, key=lambda r: hash_chiave(r["record"], seme))
    counts: Counter = Counter()
    out, skipped = [], []
    for r in order:
        cands = compiti_candidati(r)
        if not cands:
            skipped.append(r["record"])
            continue
        i = len(out) + 1
        task = max(cands, key=lambda t: (target[t] * i - counts[t], [-ord(ch) for ch in t]))
        counts[task] += 1
        out.append({"record": r["record"], "famiglia": r["famiglia"], "compito": task, "capacita": CAPACITA_DI[task],
                    "indice": indice_domanda(r, task, seme)})
    n = len(out)
    by_cap = Counter(s["capacita"] for s in out)
    info = {"scene": n, "senza_compito": len(skipped), "senza_compito_esempi": skipped[:10],
            "per_compito": {t: counts[t] for t in sorted(counts)},
            "per_capacita": {c: by_cap[c] for c in CAPACITA},
            "quota_massima_compito": max(counts.values()) / n if n else 0.0,
            "quota_minima_compito": min(counts.values()) / n if n else 0.0,
            "compiti_mai_scelti": sorted(set(target) - set(counts))}
    return out, info


def campione_per_compito(scelte: list[dict], per_compito: int, seme: str, chiave=lambda s: s["record"]) -> list[dict]:
    """Fino a per_compito scelte per compito, quelle con l'hash più basso: un campione fisso e stratificato."""
    by_task: dict[str, list[dict]] = defaultdict(list)
    for s in scelte:
        by_task[s["compito"]].append(s)
    out = []
    for task in sorted(by_task):
        out += sorted(by_task[task], key=lambda s: hash_chiave(chiave(s), seme))[:per_compito]
    return out
