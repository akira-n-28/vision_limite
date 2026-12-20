"""Funzioni di valutazione condivise sui pacchetti del mix F1 (chiavi, predizioni e risultati dei run), importate dal
`punteggio` della serie 3 (scripts/f1_architetture_3.py, docs/SCHEDA_PILOTA_1.md §23), da scripts/f1_encoder_bf16.py
(§24) e da scripts/f1_efficienza.py (§25), che passano le cartelle delle chiavi:
- chiavi del confronto fra livelli più quelle multimodali (`carica_chiavi`); del pilota si legge la sola chiave dello
  sviluppo (`<chiave-pilota>/sviluppo/chiave.jsonl`), il riservato resta chiuso;
- completezza degli ID e punteggi dei pacchetti di un passo (`valuta_passo`), risposte corrette per pacchetto e ID
  (`corretti`), pacchetti del primario e del supplemento completi (`ha_primario`), punteggi e componenti del
  primario di limite_vl.f1_selezione (`stime_passo`);
- descrittive: coppie a domanda identica con la quota di cambi e l'immagine scambiata ricavata
  (`coppie_domanda_identica`), esempi del training con immagine e domanda viste secondo il TSV del job 32109 e gli
  altri (`ids_visti_32109`, `addestramento_visto`);
- ordine registrato dei dati, esempi consumati, esiti dei tentativi e costi di un run (`ordine_registrato`,
  `consumati`, `esiti_tutti`, `costi`).

I sottocomandi `verifica` e `punteggio` del confronto fra le sei architetture A–F (§22), con i controlli dei sei run,
la tabella, la regola di scelta e il caso a esito noto, sono ritirati: si leggono alla revisione 795316a, per esempio
con `git show 795316a:scripts/f1_architetture_punteggio.py`.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import f1_continuazione_punteggio as fcp  # noqa: E402
import f1_punteggio as fp  # noqa: E402
import f1_zero_punteggio as fz  # noqa: E402
from limite_vl import f1_correttore, f1_dati, mm_punteggio, provenance  # noqa: E402
from limite_vl import f1_selezione as S  # noqa: E402

leggi = fcp.leggi
CAMPIONE_LATENZA_SHA256 = "fede23cf0e41e74ba51b81bbba3fc5b2f87efc77f4f83ab30e88fd1c511256bc"
CLASSE_VISTA = "stessa immagine e stessa domanda"


# ---------------------------------------------------------------- chiavi e predizioni

def carica_chiavi(chiave: Path, chiave_pilota: Path) -> dict[str, list[dict]]:
    keys = fz.carica_chiavi(chiave, chiave_pilota)
    for p in f1_dati.PACCHETTI_MM:
        keys[p] = leggi(chiave / p / "chiave.jsonl")
    return keys


def valuta_passo(packs: dict[str, Path], keys: dict[str, list[dict]]) -> dict:
    """Completezza e punteggi dei pacchetti di un passo: geometria coi correttori del confronto fra livelli
    (f1_zero_punteggio), multimodali con mm_punteggio. Con le predizioni lette, per i componenti del primario."""
    s = fz.valuta_pacchetti({n: q for n, q in packs.items() if n not in f1_dati.PACCHETTI_MM}, keys)
    s["_preds"] = {}
    for n, q in sorted(packs.items()):
        if n not in f1_dati.PACCHETTI_MM:
            if n in s and n in ("lettere-sviluppo", "f1-addestramento-campione", "f1-sviluppo", "f1-sviluppo-campione",
                                "elenco-sviluppo"):  # solo i pacchetti completi
                s["_preds"][n] = leggi(q)
            continue
        preds = leggi(q)
        r = mm_punteggio.punteggio(n, keys[n], preds)
        s["file"][n] = {"file": str(q), "sha256": provenance.sha256_file(q)}
        s["completezza"][n] = r["completezza"]
        if r["valido"]:
            s[n] = r
            s["_preds"][n] = preds
        else:
            s["incompleti"].append(n)
    return s


def corretti(s: dict, keys: dict[str, list[dict]]) -> dict[str, dict[str, int]]:
    """Risposte corrette (0/1) per pacchetto e ID, per i componenti del primario e del supplemento."""
    out = {"pilota-sviluppo": {i: int(it["esito"] == "corretto") for i, it in s["_pilota"]["_per_id"].items()},
           "lettere-sviluppo": fcp.corrette_lettere(keys["lettere-sviluppo"], s["_preds"]["lettere-sviluppo"])}
    for p in f1_dati.PACCHETTI_MM:
        out[p] = {x["id"]: int(x["esito"] == "corretto") for x in s[p]["per_id"]}
    return out


def ha_primario(s: dict) -> bool:
    """Pacchetti del primario e del supplemento tutti completi nel passo (le immagini scambiate ricavate comprese)."""
    return ("_pilota" in s and "pilota-sviluppo-scambiate-ricavate" in s and "lettere-sviluppo" in s.get("_preds", {})
            and all(p in s for p in f1_dati.PACCHETTI_MM))


def stime_passo(s: dict, keys: dict, strutt: dict) -> tuple[dict, dict]:
    cont = S.conteggi(strutt, corretti(s, keys))
    return S.punteggi(S.totali(cont)), cont


# ---------------------------------------------------------------- descrittive

def coppie_domanda_identica(s: dict, keys: dict[str, list[dict]]) -> dict:
    """Controllo visivo sulle coppie con la stessa domanda (scheda §7.2): coppie corrette, accuratezza per variante, quota
    di cambi (risposta letta diversa fra le due varianti, entrambe leggibili) e immagine scambiata ricavata (la risposta
    dell'altra variante, che ha lo stesso ingresso testuale, giudicata col gold di questa; greedy a batch 1)."""
    out = {}
    if "_pilota" in s:
        pil = s["pilota-sviluppo"]["per_compito"]
        sw = (s.get("pilota-sviluppo-scambiate-ricavate") or {}).get("per_compito", {})
        out["pilota-sviluppo"] = {t: {"coppie": v["coppie_attese"], "coppie_corrette": v["coppie_corrette"],
                                      "accuratezza_variante": v["accuratezza_variante"], "quota_cambi": v["risposta_cambia"],
                                      "immagine_scambiata": sw.get(t)} for t, v in pil.items()}
    if "lettere-sviluppo" in s.get("_preds", {}):
        texts = {p["id"]: p["testo"] for p in s["_preds"]["lettere-sviluppo"]}
        out["lettere-sviluppo"] = _coppie_generiche(
            keys["lettere-sviluppo"], lambda k, t: f1_correttore.valuta(k["compito"], t, k["risposta"], k["opzioni"]),
            texts, lambda k: k["compito"])
    for p in S.STILI:
        if p in s:
            texts = {x["id"]: x for x in s["_preds"][p]}
            out[p] = _coppie_generiche([k for k in keys[p] if k.get("variante") in ("a", "b")],
                                       lambda k, t: mm_punteggio.giudica(k, t), {i: x["testo"] for i, x in texts.items()},
                                       lambda k: f"{k['famiglia']}|{k['compito']}")
    return out


def _coppie_generiche(chiave: list[dict], giudica, testi: dict[str, str], gruppo) -> dict:
    by: dict[str, dict[str, dict]] = defaultdict(dict)
    for k in chiave:
        by[k["coppia"]][k["variante"]] = k
    acc: dict[str, dict] = defaultdict(lambda: {"coppie": 0, "coppie_corrette": 0, "a": 0, "b": 0, "cambi": 0,
                                                 "leggibili": 0, "corrette": 0, "scambiate_corrette": 0,
                                                 "domanda_diversa": 0})
    for c, v in sorted(by.items()):
        if set(v) != {"a", "b"}:
            raise ValueError(f"coppia {c} con varianti {sorted(v)}")
        g = acc[gruppo(v["a"])]
        if v["a"].get("domanda") != v["b"].get("domanda"):  # l'immagine scambiata si ricava solo a domanda identica
            g["domanda_diversa"] += 1
            continue
        r = {x: giudica(v[x], testi[v[x]["id"]]) for x in "ab"}
        sw = {x: giudica(v[x], testi[v["b" if x == "a" else "a"]["id"]]) for x in "ab"}
        g["coppie"] += 1
        g["coppie_corrette"] += all(r[x]["esito"] == "corretto" for x in "ab")
        for x in "ab":
            g[x] += r[x]["esito"] == "corretto"
            g["corrette"] += r[x]["esito"] == "corretto"
            g["scambiate_corrette"] += sw[x]["esito"] == "corretto"
        la, lb = (r[x].get("letta", r[x].get("valore")) for x in "ab")
        if la is not None and lb is not None:
            g["leggibili"] += 1
            g["cambi"] += la != lb
    q = lambda a, b: a / b if b else None  # noqa: E731
    return {k: {**v, "accuratezza_variante": {x: q(v[x], v["coppie"]) for x in "ab"},
                "quota_cambi": q(v["cambi"], v["coppie"]),
                "corretta_meno_scambiata": q(v["corrette"] - v["scambiate_corrette"], 2 * v["coppie"])}
            for k, v in sorted(acc.items())}


def addestramento_visto(s: dict, keys: dict, ids_visti: set[str]) -> dict | None:
    preds = s.get("_preds", {}).get("f1-addestramento-campione")
    if preds is None:
        return None
    key = keys["f1-addestramento-campione"]
    vis = [k for k in key if k["id"] in ids_visti]
    altri = [k for k in key if k["id"] not in ids_visti]
    pv, pa = fp.punteggio_f1(vis, preds, sottoinsieme=False), fp.punteggio_f1(altri, preds, sottoinsieme=False)
    tot = lambda r: {"n": sum(v["n"] for v in r["per_compito"].values()),  # noqa: E731
                     "corrette": sum(v["corrette"] for v in r["per_compito"].values())}
    return {"visti_106": {**tot(pv), "media_compiti": pv["media_compiti"], "per_famiglia": pv["per_famiglia"]},
            "altri_80": {**tot(pa), "media_compiti": pa["media_compiti"]}}


def ids_visti_32109(tsv: Path) -> tuple[set[str], dict]:
    lines = tsv.read_text(encoding="utf-8").splitlines()
    head = lines[0].split("\t")
    righe = [dict(zip(head, x.split("\t"))) for x in lines[1:] if x]
    classi = Counter(r["classe"] for r in righe)
    return {r["id"] for r in righe if r["classe"] == CLASSE_VISTA}, {"righe": len(righe), "classi": dict(classi),
                                                                      "sha256": provenance.sha256_file(tsv)}


# ---------------------------------------------------------------- ordine, tentativi e costi dei run

def ordine_registrato(dati: Path) -> list[tuple[int, str]]:
    lines = (dati / "ordine.tsv").read_text(encoding="utf-8").splitlines()
    head = lines[0].split("\t")
    ip, isc = head.index("passo"), head.index("scena")
    return [(int(x.split("\t")[ip]), x.split("\t")[isc]) for x in lines[1:] if x]


def consumati(run: Path) -> list[tuple[int, str]]:
    path = run / "consumati.tsv"
    if not path.is_file():
        return []
    return [(int(a), b) for a, b in (x.split("\t") for x in path.read_text(encoding="utf-8").splitlines()[1:] if x)]


def esiti_tutti(run: Path) -> list[dict]:
    return [json.loads(f.read_text(encoding="utf-8")) for f in sorted(run.glob("esito-*.json"), key=fcp._job)]


def costi(run: Path) -> dict:
    es = esiti_tutti(run)
    c = fcp.costo(run)
    mem_val = [r.get("memoria_picco_byte", 0) for r in (leggi(run / "valutazioni.jsonl") if (run / "valutazioni.jsonl").is_file() else [])]
    sec_val = sum(r.get("secondi", 0) or 0 for r in (leggi(run / "valutazioni.jsonl") if (run / "valutazioni.jsonl").is_file() else []))
    return {**c, "ore_gpu": round(sum(e.get("durata_s", 0) for e in es) / 3600, 3), "tentativi": len(es),
            "ore_valutazioni": round(sec_val / 3600, 3),
            "memoria_picco_valutazioni_gib": round(max(mem_val) / 2**30, 2) if mem_val else None}
