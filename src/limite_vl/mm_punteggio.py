"""Punteggio dei pacchetti multimodali del mix F1 (scheda §17): sviluppo sintetico (`mm-sviluppo`,
`mm-sviluppo-stile-nuovo`) e supplemento esterno del job 32090 (`supplemento-32090`, PlotQA e UniMER).

**Ingresso.** Le predizioni hanno il formato che il trainer scrive per ogni pacchetto
(pilota1_dati.scrivi_predizioni: id, testo e facoltativi eos e token_generati), e la chiave del pacchetto sta nella
cartella delle chiavi, separata dai dati. Lo stesso ingresso vale per le predizioni del modello e per i file di prova.

**Completezza.** Un punteggio si emette solo se gli ID delle predizioni coincidono con quelli della chiave, senza
duplicati, mancanti o inattesi, e se ogni riga ha i soli campi ammessi; altrimenti `punteggio` restituisce
`valido: false` con i difetti e nessuna metrica.

**Regole di confronto** (`giudica`), da mm_correttore.valuta col tipo di risposta della chiave:
- `nome`: una sola fra le `opzioni`; se la chiave non ha opzioni (supplemento, quesiti PlotQA «serie» e «massimo»),
  i nomi ammessi sono quelli del `contesto`, cioè le serie o le categorie del grafico. Un altro nome del grafico è
  errato, due nomi diversi rendono la risposta contraddittoria;
- `numero`: un solo numero, dopo aver tolto i nomi del contesto; con `tolleranza_relativa` (supplemento, «valore»:
  0,05) corretto se |r − g| ≤ 0,05·|g|, estremi inclusi, in aritmetica decimale esatta; con gold zero solo lo zero è
  corretto. Senza tolleranza (pacchetti sintetici) il confronto è esatto;
- `formula`: stessa scrittura (mm_formule.stessa_scrittura; x+x e 2x restano diverse);
- `valore_unita`, `testo`: come nel campione 32078.

**Metriche.** Accuratezza per gruppo con l'intervallo esatto di Clopper-Pearson al 95%: per i pacchetti sintetici per
famiglia e per famiglia/compito, più le coppie con entrambe le varianti corrette per famiglia; per il supplemento per
sorgente (PlotQA e UniMER separati) e per sorgente/compito. Nessuna media fra famiglie o sorgenti.

Solo libreria standard.
"""
from __future__ import annotations

from collections import Counter, defaultdict

from . import mm_correttore
from .pilota1_correttore import _interval
from .pilota1_dati import campi_predizione_validi

CAMPI_CHIAVE = ("id", "compito", "tipo_risposta", "risposta", "opzioni", "contesto", "tolleranza_relativa")
GRUPPI = {"mm-sviluppo": ("famiglia", "compito"), "mm-sviluppo-stile-nuovo": ("famiglia", "compito"),
          "supplemento-32090": ("sorgente", "compito")}


def opzioni_di(k: dict) -> list[str] | None:
    """Opzioni del confronto: quelle della chiave, oppure per un `nome` senza opzioni i nomi del contesto."""
    if k["tipo_risposta"] == "nome" and not k.get("opzioni"):
        if not k.get("contesto"):
            raise ValueError(f"{k['id']}: risposta di tipo nome senza opzioni né contesto")
        return list(k["contesto"])
    return k.get("opzioni")


def giudica(k: dict, testo: str | None) -> dict:
    return mm_correttore.valuta(k["tipo_risposta"], testo, k["risposta"], opzioni_di(k), k.get("contesto") or [],
                                k.get("tolleranza_relativa"))


def verifica_chiave(chiave: list[dict]) -> dict:
    """Chiave leggibile: campi presenti, ID unici, gold accettato dalla propria regola, nome fra le opzioni, coppie con
    entrambe le varianti. Errore (ValueError) altrimenti."""
    ids = [k["id"] for k in chiave]
    if len(set(ids)) != len(ids):
        raise ValueError("chiave: ID ripetuti")
    for k in chiave:
        miss = [c for c in CAMPI_CHIAVE if c not in k]
        if miss:
            raise ValueError(f"chiave {k.get('id')}: mancano {miss}")
        if k["tipo_risposta"] == "nome" and k["risposta"].casefold() not in {o.casefold() for o in opzioni_di(k)}:
            raise ValueError(f"chiave {k['id']}: gold {k['risposta']!r} fuori dalle opzioni")
        if k["tolleranza_relativa"] is not None and k["tipo_risposta"] != "numero":
            raise ValueError(f"chiave {k['id']}: tolleranza su un tipo {k['tipo_risposta']}")
        e = giudica(k, k["risposta"])["esito"]
        if e != "corretto":
            raise ValueError(f"chiave {k['id']}: il gold non è accettato dalla propria regola ({e})")
    coppie = defaultdict(set)
    for k in chiave:
        if k.get("variante") in ("a", "b"):
            coppie[k["coppia"]].add(k["variante"])
    rotte = [c for c, v in coppie.items() if v != {"a", "b"}]
    if rotte:
        raise ValueError(f"chiave: coppie senza entrambe le varianti {rotte[:5]}")
    return {"righe": len(chiave), "coppie": len(coppie)}


def completezza(preds: list[dict], attesi: set[str]) -> dict:
    """ID e campi delle predizioni contro gli ID attesi della chiave."""
    ids, campi = [], []
    for p in preds:
        i = p.get("id") if isinstance(p, dict) else None
        ids.append(i if isinstance(i, str) else None)
        if not campi_predizione_validi(p) or not isinstance(i, str) or not isinstance(p["testo"], str):
            campi.append(i)
    dup = sorted((i for i, n in Counter(ids).items() if n > 1), key=str)
    missing, extra = sorted(attesi - set(ids)), sorted(set(ids) - attesi, key=str)
    return {"righe": len(ids), "id_attesi": len(attesi), "duplicati": len(dup), "mancanti": len(missing),
            "inattesi": len(extra), "campi_non_ammessi": len(campi),
            "esempi": {"duplicati": dup[:5], "mancanti": missing[:5], "inattesi": extra[:5], "campi": campi[:5]},
            "completa": not dup and not missing and not extra and not campi and len(ids) == len(attesi)}


def _quota(n: int, k: int) -> dict:
    lo, hi = _interval(n, k) if n else (None, None)
    return {"n": n, "corretti": k, "quota": k / n if n else None, "ic95": [lo, hi]}


def punteggio(pacchetto: str, chiave: list[dict], preds: list[dict]) -> dict:
    """{valido, completezza, ...}: metriche solo se la completezza è verificata. Vedi il modulo."""
    if pacchetto not in GRUPPI:
        raise ValueError(f"pacchetto {pacchetto!r}, ammessi {sorted(GRUPPI)}")
    info = verifica_chiave(chiave)
    comp = completezza(preds, {k["id"] for k in chiave})
    if not comp["completa"]:
        return {"pacchetto": pacchetto, "valido": False, "completezza": comp, "chiave": info}
    testi = {p["id"]: p["testo"] for p in preds}
    per_id = []
    for k in chiave:
        r = giudica(k, testi[k["id"]])
        per_id.append({"id": k["id"], **{g: k.get(g) for g in GRUPPI[pacchetto]}, "coppia": k.get("coppia"),
                       "variante": k.get("variante"), "esito": r["esito"], "letta": r["letta"], "motivo": r["motivo"]})
    g1, g2 = GRUPPI[pacchetto]
    out = {"pacchetto": pacchetto, "valido": True, "completezza": comp, "chiave": info, f"per_{g1}": {},
           f"per_{g1}_e_{g2}": {}, "esiti": dict(Counter(x["esito"] for x in per_id))}
    for a in sorted({x[g1] for x in per_id}):
        rows = [x for x in per_id if x[g1] == a]
        out[f"per_{g1}"][a] = {**_quota(len(rows), sum(x["esito"] == "corretto" for x in rows)),
                               "esiti": dict(Counter(x["esito"] for x in rows))}
        for b in sorted({x[g2] for x in rows}):
            sub = [x for x in rows if x[g2] == b]
            out[f"per_{g1}_e_{g2}"][f"{a}|{b}"] = _quota(len(sub), sum(x["esito"] == "corretto" for x in sub))
        coppie = defaultdict(dict)
        for x in rows:
            if x["variante"] in ("a", "b"):
                coppie[x["coppia"]][x["variante"]] = x["esito"] == "corretto"
        if coppie:
            out[f"per_{g1}"][a]["coppie"] = _quota(len(coppie), sum(v["a"] and v["b"] for v in coppie.values()))
    out["per_id"] = per_id
    return out
