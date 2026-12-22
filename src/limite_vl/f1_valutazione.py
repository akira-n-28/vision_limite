"""Valutazione comune delle predizioni di un passo sui pacchetti di valutazione del mix F1, indipendente
dall'architettura che le ha prodotte. Riceve i file di predizioni di un passo (`<pacchetto>-passo-<passo>.jsonl` nella
cartella `predizioni/` di un run, nel formato di pilota1_dati.scrivi_predizioni) e le chiavi pertinenti, e restituisce
completezza, punteggi e strutture per le analisi. Il run intero (registri, pacchetti previsti, chiavi verificate coi
manifest, costi) è in limite_vl.valutazione_run; C3 (run 32194) è il riferimento attuale e un'architettura nuova usa lo
stesso percorso.

- **Chiavi** (`carica_chiavi`, punteggi storici): una per pacchetto nella cartella delle chiavi, separata dai dati,
  senza confronto coi manifest. Del pilota (job 31880) si legge solo `<chiave-pilota>/sviluppo/chiave.jsonl`, che vale
  anche per le immagini neutre (stessi ID): il riservato non si apre. La valutazione di un run usa invece
  valutazione_run.chiavi_verificate.
- **Lettura** (`valuta_passo`, `leggi_predizioni`): ogni file di predizioni di un passo si legge una volta; sha256 dei
  byte originali, righe JSONL (decodificate come `leggi`), completezza, punteggi e predizioni conservate vengono dagli
  stessi byte.
- **Completezza**: un pacchetto si punteggia solo con gli ID esatti della sua chiave, senza duplicati, mancanti o
  inattesi e con i soli campi ammessi (mm_punteggio.completezza). Un pacchetto senza
  chiave si registra senza punteggio; uno incompleto va in `incompleti`, nell'ordine di valutazione.
- **Punteggi per pacchetto**: sviluppo del pilota coi correttori del pilota (immagine originale), immagini neutre,
  immagini scambiate generate, sviluppo F1 v4 per compito, capacità e famiglia, lettere a coppie, elenco delle
  etichette, multimodali e supplemento (PlotQA e UniMER) con mm_punteggio. Strutture interne per i chiamanti (chiavi
  con `_`, fuori da `pubblico`): `_pilota` e `_neutre` (esiti per ID del pilota), `_per_id` nei punteggi F1, delle
  lettere e delle scambiate, `_scene_f1` (esiti per scena dello sviluppo F1), `_preds` (predizioni dei pacchetti
  completi che servono alle analisi successive) e `_uscite` (ID, EOS e token generati di ogni file letto).
- **Immagini scambiate**: il pacchetto `pilota-sviluppo-scambiate`, generato con l'immagine dell'altra variante, ha la
  propria chiave (`punteggio_scambiate`); nel passo si ricava invece dalle predizioni dello sviluppo del pilota
  (`scambiate_da_coppie`: le due varianti di una coppia hanno la stessa domanda, quindi con la generazione greedy a
  batch 1 l'ingresso scambiato è quello dell'altra variante) ed è completo solo se ogni ID ha la predizione dell'altra
  variante. Se mancano le condizioni scientifiche, il chiamante lo indica con `non_ricavabili`. Se invece manca
  la chiave il controllo è incompleto, anche quando il primario è disponibile.
- **Primario** (`ha_primario`, `corretti`, `stime_passo`): esiti 0/1 per ID dei componenti e punteggi esatti
  (Fraction) di limite_vl.f1_selezione; PlotQA e UniMER restano risultati supplementari, fuori dal primario
  (`supplemento`: anche le uscite senza EOS e quelle al limite dei token).
- **Contributo dell'immagine** (`coppie_domanda_identica`): sulle coppie con la stessa domanda, coppie corrette,
  accuratezza per variante, quota di cambi della risposta e immagine scambiata ricavata (risposta dell'altra variante
  giudicata col gold di questa, solo a domanda identica e solo se la generazione lo consente), con la differenza fra
  immagine corretta e scambiata; per il pilota anche le immagini scambiate generate e le neutre, se valutate.

Le funzioni vengono dai punteggi storici (f1_continuazione_punteggio.py alla revisione 2eb9056,
f1_zero_punteggio.py alla revisione c2d7bcc, f1_architetture_punteggio.py alla revisione 51bd8a3
e il primo punteggio F1 alla revisione 63fb554). Solo libreria standard.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from . import elenco, f1_correttore, f1_dati, f1_mix, mm_punteggio
from . import f1_selezione as S
from . import pilota1_confronto as cf
from . import pilota1_correttore as pc

NOME = re.compile(r"^(?P<pacchetto>.+)-passo-(?P<passo>\d{6})\.jsonl$")
# predizioni conservate in `_preds` per le analisi (corretti, coppie a domanda identica, esempi del training), oltre a
# quelle dei multimodali validi
CONSERVATE = ("lettere-sviluppo", "f1-addestramento-campione", "f1-sviluppo", "f1-sviluppo-campione", "elenco-sviluppo")
RICAVATE = "pilota-sviluppo-scambiate-ricavate"
# componenti del primario e del supplemento: i pacchetti predefiniti di `corretti`
COMPONENTI = ("pilota-sviluppo", "lettere-sviluppo") + f1_dati.PACCHETTI_MM


# ---------------------------------------------------------------- lettura

def righe_jsonl(dati: bytes) -> list[dict]:
    return [json.loads(x) for x in dati.decode("utf-8").splitlines() if x.strip()]


def leggi(path: Path) -> list[dict]:
    return righe_jsonl(Path(path).read_bytes())


def leggi_predizioni(path: Path, decodifica: bool = True) -> tuple[dict, list[dict] | None]:
    """Una lettura del file: voce col percorso e lo sha256 dei byte originali e, con `decodifica`, le righe JSONL
    decodificate dagli stessi byte."""
    dati = Path(path).read_bytes()
    return {"file": str(path), "sha256": hashlib.sha256(dati).hexdigest()}, righe_jsonl(dati) if decodifica else None


def file_punteggio(path: Path) -> tuple[dict, list[dict]]:
    """Identità nel formato delle CLI da file, sia per le chiavi sia per le predizioni."""
    info, rows = leggi_predizioni(path)
    return {"percorso": info["file"], "sha256": info["sha256"]}, rows


def predizioni_per_passo(run: Path) -> dict[int, dict[str, Path]]:
    out: dict[int, dict[str, Path]] = defaultdict(dict)
    for f in sorted((run / "predizioni").glob("*-passo-*.jsonl")):
        m = NOME.match(f.name)
        if m:
            out[int(m["passo"])][m["pacchetto"]] = f
    return dict(out)


def carica_chiavi(chiave: Path, chiave_pilota: Path, pacchetti: tuple[str, ...] = f1_dati.PACCHETTI_F1
                  ) -> dict[str, list[dict]]:
    keys = {n: leggi(chiave / n / "chiave.jsonl") for n in pacchetti}
    keys["pilota-sviluppo"] = leggi(chiave_pilota / "sviluppo" / "chiave.jsonl")
    keys["pilota-sviluppo-neutre"] = keys["pilota-sviluppo"]
    return keys


def pubblico(x):
    if isinstance(x, dict):
        return {str(k): pubblico(v) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, list):
        return [pubblico(v) for v in x]
    return x


# ---------------------------------------------------------------- completezza

def ids(chiave: list[dict]) -> set[str]:
    return {k["id"] for k in chiave}


def completezza(preds: list[dict], attesi: set[str]) -> dict:
    """Stesso controllo dei multimodali, mantenendo lo schema storico quando i campi sono validi."""
    c = mm_punteggio.completezza(preds, attesi)
    if not c["campi_non_ammessi"]:
        del c["campi_non_ammessi"], c["esempi"]["campi"]
    return c


# ---------------------------------------------------------------- sviluppo F1 v4 e pilota

def per_id_unici(preds: list[dict], want: set[str]) -> tuple[dict[str, str], dict]:
    ids = [p["id"] for p in preds]
    info = {"righe": len(preds), "unici": len(set(ids)) == len(ids), "mancanti": len(want - set(ids)),
            "inattesi": len(set(ids) - want)}
    return {p["id"]: p["testo"] for p in preds if p["id"] in want}, info


def punteggio_f1(key: list[dict], preds: list[dict], sottoinsieme: bool = True) -> dict:
    """Con sottoinsieme=True e la chiave dello sviluppo, anche le scene senza la geometria di una scena di train
    (istanza_in_train diverso da vero: geometria nuova o famiglia senza istanza)."""
    texts, info = per_id_unici(preds, {k["id"] for k in key})
    by_task: dict[str, list[int]] = defaultdict(list)
    outcomes = defaultdict(int)
    per_id: dict[str, int] = {}
    for k in key:
        r = f1_correttore.valuta(k["compito"], texts.get(k["id"]), k["risposta"], k.get("opzioni"))
        per_id[k["id"]] = int(r["esito"] == "corretto")
        by_task[k["compito"]].append(per_id[k["id"]])
        outcomes[r["esito"]] += 1
    tasks = {t: {"n": len(v), "corrette": sum(v), "quota": sum(v) / len(v), "ic95": list(cf.wilson(sum(v), len(v)))}
             for t, v in sorted(by_task.items())}
    caps: dict[str, list[tuple[int, int]]] = defaultdict(list)
    fams: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for t, v in tasks.items():
        caps[f1_mix.CAPACITA_DI[t]].append((v["corrette"], v["n"]))
        fams[t.split("/")[0]].append((v["corrette"], v["n"]))
    agg = lambda rows: {"corrette": sum(k for k, _ in rows), "n": sum(n for _, n in rows),  # noqa: E731
                        "quota": sum(k for k, _ in rows) / sum(n for _, n in rows),
                        "media_compiti": cf.media_quote(rows)["quota"]}
    out = {**info, "esiti": dict(outcomes), "per_compito": tasks, "per_capacita": {c: agg(v) for c, v in caps.items()},
           "per_famiglia": {f: agg(v) for f, v in fams.items()},
           "media_compiti": cf.media_quote([(v["corrette"], v["n"]) for v in tasks.values()]), "_per_id": per_id}
    if sottoinsieme and any(k.get("istanza_in_train") for k in key):
        sub = [k for k in key if not k.get("istanza_in_train")]
        out["geometria_nuova"] = {**punteggio_f1(sub, preds, sottoinsieme=False), "escluse": len(key) - len(sub)}
    return out


def scene_f1(chiave: list[dict], per_id: dict[str, int]) -> dict[str, dict[str, int]]:
    """compito -> ID -> esito 0/1, dagli esiti per ID di punteggio_f1 (`_per_id`)."""
    out: dict[str, dict[str, int]] = defaultdict(dict)
    for k in chiave:
        out[k["compito"]][k["id"]] = per_id[k["id"]]
    return dict(out)


def punteggio_pilota(key_rows: list[dict], preds: list[dict]) -> dict:
    attesi = pc.attesi_da_chiave(key_rows, "sviluppo")
    m = pc.metriche_esecuzione(attesi, preds, "sviluppo")
    return {k: m[k] for k in ("id_attesi", "predizioni", "mancanti", "completa", "per_compito") if k in m} | {
        "_per_id": {it["id"]: it for it in m["per_id"]}}


def punteggio_scambiate(key_rows: list[dict], preds: list[dict], reale: dict | None) -> dict:
    texts, info = per_id_unici(preds, {k["id"] for k in key_rows})
    by_task = defaultdict(lambda: {"n": 0, "originale": 0, "immagine_mostrata": 0})
    corr_sw: dict[str, int] = {}
    mostrata: dict[str, int] = {}
    for k in key_rows:
        t = k["compito"]
        a = pc.valuta(t, texts.get(k["id"]), k["risposta"])
        b = pc.valuta(t, texts.get(k["id"]), k["risposta_immagine_mostrata"])
        by_task[t]["n"] += 1
        by_task[t]["originale"] += a["esito"] == "corretto"
        by_task[t]["immagine_mostrata"] += b["esito"] == "corretto"
        corr_sw[k["id"]] = int(a["esito"] == "corretto")
        mostrata[k["id"]] = int(b["esito"] == "corretto")
    out = {**info, "per_compito": {}, "_per_id": {i: (corr_sw[i], mostrata[i]) for i in corr_sw}}
    for t, v in sorted(by_task.items()):
        row = {**v, "quota_originale": v["originale"] / v["n"], "quota_immagine_mostrata": v["immagine_mostrata"] / v["n"]}
        if reale is not None:
            ids = [k["id"] for k in key_rows if k["compito"] == t]
            xa = [int(reale["_per_id"][i]["esito"] == "corretto") for i in ids]
            xb = [corr_sw[i] for i in ids]
            d = cf.differenza_appaiata(xa, xb)
            row["corretta_meno_scambiata"] = {k: d[k] for k in ("differenza", "ic95", "solo_a", "solo_b", "mcnemar_p")}
        out["per_compito"][t] = row
    return out


def scambiate_da_coppie(chiave_pilota: list[dict], preds: list[dict]) -> tuple[list[dict], dict]:
    """Predizioni del pacchetto scambiato ricavate da quelle del pacchetto del pilota: per ogni ID il testo dell'altra
    variante della stessa coppia. Errore se una coppia ha domande diverse o manca una variante."""
    by = {(k["coppia"], k["variante"]): k for k in chiave_pilota}
    texts = {p["id"]: p for p in preds}
    out, diverse, senza = [], [], []
    for k in chiave_pilota:
        o = by[(k["coppia"], "b" if k["variante"] == "a" else "a")]
        if o["domanda"] != k["domanda"]:
            diverse.append(k["coppia"])
            continue
        if o["id"] in texts:
            p = texts[o["id"]]
            out.append({"id": k["id"], **{f: p[f] for f in ("testo", "eos", "token_generati") if f in p}})
        else:
            senza.append(k["id"])
    if diverse:
        raise ValueError(f"coppie con domande diverse: {sorted(set(diverse))[:5]}")
    return out, {"id": len(chiave_pilota), "ricavate": len(out), "senza_altra_variante": len(senza),
                 "domande_uguali_nelle_coppie": len(chiave_pilota), "completa": not senza and len(out) == len(chiave_pilota)}


# ---------------------------------------------------------------- lettere ed elenco

def corrette_lettere(chiave: list[dict], preds: list[dict]) -> dict[str, int]:
    texts = {p["id"]: p["testo"] for p in preds}
    return {k["id"]: int(f1_correttore.valuta(k["compito"], texts.get(k["id"]), k["risposta"], k["opzioni"])["esito"]
                         == "corretto") for k in chiave}


def coppie_corrette(chiave: list[dict], corr: dict[str, int]) -> dict[str, dict[str, int]]:
    """compito -> coppia -> 1 se entrambe le varianti sono corrette."""
    by: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for k in chiave:
        by[k["compito"]][k["coppia"]].append(corr[k["id"]])
    return {t: {c: int(len(v) == 2 and all(v)) for c, v in sorted(d.items())} for t, d in sorted(by.items())}


def punteggio_lettere(chiave: list[dict], preds: list[dict]) -> dict:
    comp = completezza(preds, {k["id"] for k in chiave})
    corr = corrette_lettere(chiave, preds)
    pairs = coppie_corrette(chiave, corr)
    per = {}
    for t, d in pairs.items():
        imgs = [corr[k["id"]] for k in chiave if k["compito"] == t]
        per[t] = {"coppie": len(d), "coppie_corrette": sum(d.values()), "quota": sum(d.values()) / len(d),
                  "ic95": list(cf.wilson(sum(d.values()), len(d))), "accuratezza_immagini": sum(imgs) / len(imgs)}
    tot = sum(v["coppie_corrette"] for v in per.values())
    n = sum(v["coppie"] for v in per.values())
    return {"completa": comp["completa"], "completezza": comp, "per_compito": per,
            "totale": {"coppie": n, "coppie_corrette": tot, "quota": tot / n, "ic95": list(cf.wilson(tot, n))},
            "_coppie": pairs, "_per_id": corr}


def _gruppo(rows: list[tuple[dict, dict]]) -> dict:
    n = len(rows)
    seq = sum(r["esito"] == "corretto" for _, r in rows)
    ins = sum(r["insieme_esatto"] for _, r in rows)
    att = sum(r["lettere_attese"] for _, r in rows)
    trov = sum(r["lettere_trovate"] for _, r in rows)
    date = sum(r["lettere_date"] for _, r in rows)
    per_punti = defaultdict(lambda: [0, 0])
    for k, r in rows:
        per_punti[str(k["punti"])][0] += r["esito"] == "corretto"
        per_punti[str(k["punti"])][1] += 1
    return {"immagini": n, "sequenza_esatta": seq, "quota_sequenza": seq / n if n else None,
            "ic95_sequenza": list(cf.wilson(seq, n)) if n else None, "insieme_esatto": ins,
            "quota_insieme": ins / n if n else None, "lettere_attese": att, "lettere_trovate": trov,
            "richiamo_lettere": trov / att if att else None, "lettere_date": date,
            "precisione_lettere": trov / date if date else None,
            "lettere_in_piu": sum(r["lettere_in_piu"] for _, r in rows),
            "non_interpretabili": sum(r["esito"] == "non interpretabile" for _, r in rows),
            "sequenza_per_punti": {p: {"esatte": a, "di": b} for p, (a, b) in sorted(per_punti.items())}}


def punteggio_elenco(chiave: list[dict], preds: list[dict]) -> dict:
    texts = {p["id"]: p["testo"] for p in preds}
    rows = [(k, elenco.valuta(texts.get(k["id"]), k["risposta"])) for k in chiave]
    out = {"totale": _gruppo(rows)}
    for origin in sorted({k["origine"] for k in chiave}):
        out[origin] = _gruppo([(k, r) for k, r in rows if k["origine"] == origin])
    pairs: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for k, r in rows:
        if k["origine"] == "lettere-sviluppo":
            pairs[k["coppia"]].append((int(r["esito"] == "corretto"), int(r["insieme_esatto"])))
    seq_pairs = {c: int(len(v) == 2 and all(a for a, _ in v)) for c, v in sorted(pairs.items())}
    set_pairs = {c: int(len(v) == 2 and all(b for _, b in v)) for c, v in sorted(pairs.items())}
    out["coppie_lettere"] = {"coppie": len(pairs), "sequenze_esatte_entrambe": sum(seq_pairs.values()),
                             "insiemi_esatti_entrambi": sum(set_pairs.values())}
    out["_unita"] = {"sequenza": {"elenco": {k["id"]: int(r["esito"] == "corretto") for k, r in rows}},
                     "insieme": {"elenco": {k["id"]: int(r["insieme_esatto"]) for k, r in rows}},
                     "coppie": {"lettere-sviluppo": seq_pairs}}
    return out


# ---------------------------------------------------------------- un passo

def valuta_passo(packs: dict[str, Path], keys: dict[str, list[dict]], non_ricavabili: str | None = None) -> dict:
    """Completezza e punteggi dei pacchetti di un passo ({pacchetto: file}), contro le chiavi date; vedi il modulo.

    Ordine di valutazione: i pacchetti geometrici e quelli senza chiave in ordine di nome, poi l'elenco con chiave,
    poi i multimodali con chiave; le voci di `file` dei primi restano nell'ordine ricevuto. Le immagini scambiate
    ricavate seguono lo sviluppo del pilota completo e richiedono la chiave `pilota-sviluppo-scambiate`, salvo
    `non_ricavabili` (motivo per non ricavarle). Le scambiate generate si confrontano con lo sviluppo del pilota dello
    stesso passo, se completo."""
    mm = [n for n in packs if n in f1_dati.PACCHETTI_MM and n in keys]
    geo = [n for n in packs if n not in mm and not (n == "elenco-sviluppo" and n in keys)]
    s: dict = {"file": dict.fromkeys(geo), "completezza": {}, "incompleti": [], "_uscite": {}}
    conservate: dict[str, list[dict]] = {}
    for n in sorted(geo) + [n for n in ("elenco-sviluppo",) if n in packs and n not in geo]:
        s["file"][n], preds = leggi_predizioni(packs[n], decodifica=n in keys)
        if preds is None:
            s["completezza"][n] = {"senza_chiave": True}
            continue
        s["_uscite"][n] = uscite(preds)
        comp = completezza(preds, ids(keys[n]))
        s["completezza"][n] = comp
        if not comp["completa"]:
            s["incompleti"].append(n)
            continue
        if n == "pilota-sviluppo":
            s["_pilota"] = punteggio_pilota(keys[n], preds)
            s[n] = {k: v for k, v in s["_pilota"].items() if k != "_per_id"}
            if non_ricavabili:
                s["completezza"][RICAVATE] = {"non_ricavabili": non_ricavabili}
                continue
            if "pilota-sviluppo-scambiate" not in keys:
                s["completezza"][RICAVATE] = {"senza_chiave": True, "completa": False}
                s["incompleti"].append(RICAVATE)
                continue
            derived, info = scambiate_da_coppie(keys[n], preds)
            dc = completezza(derived, ids(keys["pilota-sviluppo-scambiate"]))
            s["completezza"][RICAVATE] = {**dc, "ricavate": info}
            if info["completa"] and dc["completa"]:
                s[RICAVATE] = {**punteggio_scambiate(keys["pilota-sviluppo-scambiate"], derived, s["_pilota"]),
                               "ricavate": info}
            else:
                s["incompleti"].append(RICAVATE)
        elif n == "pilota-sviluppo-scambiate":
            s[n] = punteggio_scambiate(keys[n], preds, s.get("_pilota"))
        elif n in ("f1-addestramento-campione", "f1-sviluppo-campione", "f1-sviluppo"):
            s[n] = punteggio_f1(keys[n], preds)
            if n == "f1-sviluppo":
                s["_scene_f1"] = scene_f1(keys[n], s[n]["_per_id"])
        elif n == "lettere-sviluppo":
            s[n] = punteggio_lettere(keys[n], preds)
        elif n == "pilota-sviluppo-neutre":
            s["_neutre"] = punteggio_pilota(keys["pilota-sviluppo"], preds)
            s[n] = {k: v for k, v in s["_neutre"].items() if k != "_per_id"}
        elif n == "elenco-sviluppo":
            s[n] = punteggio_elenco(keys[n], preds)
        if n in CONSERVATE and n in s:
            conservate[n] = preds
    s["_preds"] = {}
    for n in sorted(packs):
        if n in conservate:
            s["_preds"][n] = conservate[n]
        elif n in mm:
            s["file"][n], preds = leggi_predizioni(packs[n])
            s["_uscite"][n] = uscite(preds)
            r = mm_punteggio.punteggio(n, keys[n], preds)
            s["completezza"][n] = r["completezza"]
            if r["valido"]:
                s[n] = r
                s["_preds"][n] = preds
            else:
                s["incompleti"].append(n)
    return s


def uscite(preds: list[dict]) -> list[tuple]:
    """Metadati disponibili, nell'ordine del file. La completezza resta compito del correttore."""
    return [(p.get("id"), p.get("eos"), p.get("token_generati")) if isinstance(p, dict) else (None, None, None)
            for p in preds]


def diagnostica_uscite(rows: list[tuple], limite: int | None, con_id: bool = False) -> dict:
    """Conteggi documentati. Se la copertura è parziale, esplicita quali osservazioni mancano."""
    senza = [(i, t) for i, eos, t in rows if eos is False]
    ignoti = sum(type(eos) is not bool for _, eos, _ in rows)
    mancanti = sum(type(t) is not int for _, _, t in rows)
    out = {"senza_eos": len(senza)}
    if ignoti or mancanti:
        out.update(eos_non_disponibile=ignoti, token_non_disponibili=mancanti,
                   senza_eos_token_non_disponibili=sum(type(t) is not int for _, t in senza))
    al_limite = [i for i, t in senza if type(t) is int and t == limite]
    campo = "senza_eos_al_limite"
    if con_id:
        out["id_al_limite"] = sorted(al_limite) if limite is not None else None
        if limite is not None:
            campo += f"_di_{limite}_token"
    out[campo] = len(al_limite) if limite is not None else None
    return out


def corretti(s: dict, keys: dict[str, list[dict]],
             pacchetti: tuple[str, ...] = COMPONENTI) -> dict[str, dict[str, int]]:
    """Risposte corrette (0/1) per pacchetto e ID dei pacchetti dati, punteggiati nel passo (predefiniti: componenti del
    primario e del supplemento). Per le scambiate (generate o ricavate) l'esito è col gold della domanda originale; per
    l'elenco è la sequenza esatta."""
    out = {}
    for p in pacchetti:
        if p == "pilota-sviluppo":
            out[p] = {i: int(it["esito"] == "corretto") for i, it in s["_pilota"]["_per_id"].items()}
        elif p == "pilota-sviluppo-neutre":
            out[p] = {i: int(it["esito"] == "corretto") for i, it in s["_neutre"]["_per_id"].items()}
        elif p in ("pilota-sviluppo-scambiate", RICAVATE):
            out[p] = {i: a for i, (a, _) in s[p]["_per_id"].items()}
        elif p in f1_dati.PACCHETTI_MM:
            out[p] = {x["id"]: int(x["esito"] == "corretto") for x in s[p]["per_id"]}
        elif p == "elenco-sviluppo":
            out[p] = dict(s[p]["_unita"]["sequenza"]["elenco"])
        else:  # sviluppo F1 v4, campioni e lettere
            out[p] = dict(s[p]["_per_id"])
    return out


def ha_primario(s: dict) -> bool:
    """Disponibilità dei componenti originali e del supplemento, indipendente dal controllo delle scambiate."""
    return ("_pilota" in s and "lettere-sviluppo" in s.get("_preds", {})
            and all(p in s for p in f1_dati.PACCHETTI_MM))


def stime_passo(s: dict, keys: dict, strutt: dict) -> tuple[dict, dict]:
    cont = S.conteggi(strutt, corretti(s, keys))
    return S.punteggi(S.totali(cont)), cont


def supplemento(s: dict, keys: dict, limite: int | None) -> dict:
    """PlotQA e UniMER di un passo: corrette, n, attesi, uscite senza EOS e uscite senza EOS con `limite` token generati
    (max_nuovi_token della generazione: limite raggiunto), con gli ID al limite."""
    sorgente = {k["id"]: k["sorgente"] for k in keys["supplemento-32090"]}
    rows = s["_uscite"]["supplemento-32090"]
    esiti = {x["id"]: x["esito"] for x in s["supplemento-32090"]["per_id"]}
    out = {}
    for src, n in S.SORGENTI.items():
        sel = [r for r in rows if sorgente[r[0]] == src]
        out[src] = {"corrette": sum(esiti[i] == "corretto" for i, _, _ in sel), "n": len(sel), "attesi": n,
                    **diagnostica_uscite(sel, limite, con_id=True)}
    return out


# ---------------------------------------------------------------- contributo dell'immagine

def coppie_domanda_identica(s: dict, keys: dict[str, list[dict]], ricavate: dict[str, bool] | None = None) -> dict:
    """Controllo visivo sulle coppie con la stessa domanda (scheda §7.2): coppie corrette, accuratezza per variante, quota
    di cambi (risposta letta diversa fra le due varianti, entrambe leggibili) e immagine scambiata ricavata (la risposta
    dell'altra variante, che ha lo stesso ingresso testuale, giudicata col gold di questa; greedy a batch 1). Con
    ricavate si autorizzano i soli pacchetti con generazione verificata. Per il pilota anche le
    scambiate generate (`immagine_scambiata_generata`) e le immagini neutre, se valutate nel passo."""
    out = {}
    ricavate = ricavate or {}
    if "_pilota" in s:
        pil = s["pilota-sviluppo"]["per_compito"]
        sw = (s.get(RICAVATE) or {}).get("per_compito", {}) if ricavate.get("pilota-sviluppo") else {}
        gen = (s.get("pilota-sviluppo-scambiate") or {}).get("per_compito", {})
        neu = (s.get("pilota-sviluppo-neutre") or {}).get("per_compito", {})
        out["pilota-sviluppo"] = {t: {"coppie": v["coppie_attese"], "coppie_corrette": v["coppie_corrette"],
                                      "accuratezza_variante": v["accuratezza_variante"], "quota_cambi": v["risposta_cambia"],
                                      "immagine_scambiata": sw.get(t),
                                      **({"immagine_scambiata_generata": gen[t]} if t in gen else {}),
                                      **({"immagine_neutra": neu[t]} if t in neu else {})} for t, v in pil.items()}
    if "lettere-sviluppo" in s.get("_preds", {}):
        texts = {p["id"]: p["testo"] for p in s["_preds"]["lettere-sviluppo"]}
        out["lettere-sviluppo"] = _coppie_generiche(
            keys["lettere-sviluppo"], lambda k, t: f1_correttore.valuta(k["compito"], t, k["risposta"], k["opzioni"]),
            texts, lambda k: k["compito"], ricavate.get("lettere-sviluppo", False))
    for p in S.STILI:
        if p in s:
            texts = {x["id"]: x for x in s["_preds"][p]}
            out[p] = _coppie_generiche([k for k in keys[p] if k.get("variante") in ("a", "b")],
                                       lambda k, t: mm_punteggio.giudica(k, t), {i: x["testo"] for i, x in texts.items()},
                                       lambda k: f"{k['famiglia']}|{k['compito']}", ricavate.get(p, False))
    return out


def _coppie_generiche(chiave: list[dict], giudica, testi: dict[str, str], gruppo, ricavate: bool = True) -> dict:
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
        if not v["a"].get("domanda") or v["a"]["domanda"] != v["b"].get("domanda"):  # l'immagine scambiata si ricava solo a domanda identica
            g["domanda_diversa"] += 1
            continue
        r = {x: giudica(v[x], testi[v[x]["id"]]) for x in "ab"}
        sw = {x: giudica(v[x], testi[v["b" if x == "a" else "a"]["id"]]) for x in "ab"} if ricavate else {}
        g["coppie"] += 1
        g["coppie_corrette"] += all(r[x]["esito"] == "corretto" for x in "ab")
        for x in "ab":
            g[x] += r[x]["esito"] == "corretto"
            g["corrette"] += r[x]["esito"] == "corretto"
            g["scambiate_corrette"] += bool(sw) and sw[x]["esito"] == "corretto"
        la, lb = (r[x].get("letta", r[x].get("valore")) for x in "ab")
        if la is not None and lb is not None:
            g["leggibili"] += 1
            g["cambi"] += la != lb
    q = lambda a, b: a / b if b else None  # noqa: E731
    return {k: {**v, "accuratezza_variante": {x: q(v[x], v["coppie"]) for x in "ab"},
                "quota_cambi": q(v["cambi"], v["coppie"]),
                **({"corretta_meno_scambiata": q(v["corrette"] - v["scambiate_corrette"], 2 * v["coppie"])} if ricavate
                   else {"scambiate_corrette": None, "corretta_meno_scambiata": None})}
            for k, v in sorted(acc.items())}
