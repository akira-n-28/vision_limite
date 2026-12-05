#!/usr/bin/env python3
"""Sei architetture F1 sul mix multimodale (docs/SCHEDA_PILOTA_1.md §22): controlli CPU prima dei run e punteggio con la
regola di scelta registrata in limite_vl.f1_selezione (CRITERIO), in job CPU. Le chiavi si aprono solo qui; il riservato
del pilota resta chiuso.

Sottocomandi:
- `verifica --dati D --chiave K --chiave-pilota P --insiemi I --iniziale DIR --runs DIR --campione-latenza FILE
  --tsv-32109 FILE --out DIR`: prima dei run. Associazione fra variante, config registrata (sha256) e pesi iniziali
  (sha256, vl_config, rami, modalità della reiniezione con l'esenzione delle uscite nulle); mix, ordine e passi
  (57.676 esposizioni, 3.605 passi, ordine.tsv uguale ai lotti del trainer); ID degli ingressi uguali a quelli delle
  chiavi in ogni pacchetto valutato; struttura dei componenti del punteggio (coppie, istanze, sorgenti); 106 ID del
  training dal TSV del 32109; ingressi della latenza; cartelle dei run ancora assenti; caso a esito noto (predizioni
  costruite dalle chiavi vere con errori scelti, punteggi esatti attesi, scelta attesa in due scenari di latenza).
  Esce con 0 solo se tutti i controlli passano.
- `punteggio --runs DIR --dati D --chiave K --chiave-pilota P --latenza FILE --tsv-32109 FILE --out DIR`: dopo i sei
  run e la misura della latenza. Controlli di validità (config registrate, tentativo completato al passo 3.605, ID
  completi in ogni pacchetto prescritto, ordine effettivo uguale a ordine.tsv e uguale nei sei run, impronte dei
  moduli congelati invariate e uguali nei sei run, pesi iniziali verificati al passo 0, architettura nel checkpoint
  finale, stesso commit, latenza sugli stessi checkpoint finali e sulla stessa GPU), punteggi per famiglia, differenze
  appaiate col bootstrap a grappoli, sensibilità, letture ai passi 500 e 2.000, descrittive (sviluppo v4, elenco,
  coppie a domanda identica, 106 esempi del training, PlotQA e UniMER), costi e regola di scelta. Esce con 1 se il
  confronto non è valido.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import sys
import tempfile
from collections import Counter, defaultdict
from fractions import Fraction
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
TSV_32109_SHA256 = "8c1ee679d2768c33bfc1d638815c72e71be111235c542afe750ffc7caf272485"
CLASSI_32109 = {CLASSE_VISTA: 106, "immagine presente solo con altre domande": 2, "immagine assente": 78}
FORMATO_LATENZA = "f1-architetture-latenza/1"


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


# ---------------------------------------------------------------- validità dei run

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


def architettura_checkpoint(run: Path, passo: int) -> dict | None:
    p = run / "checkpoint" / f"passo-{passo:06d}" / "vl_config.json"
    if not p.is_file():
        return None
    vl = json.loads(p.read_text(encoding="utf-8"))
    rami = tuple((int(r["blocco_vit"]), r["inserimento"]) for r in (vl.get("vision_aux") or []))
    return {"blocco": vl.get("vision_feature_block"), "rami": rami, "reiniezione": vl.get("aux_reinjection", "diretta")}


def architettura_attesa(v: str) -> dict:
    b, rami, modo = S.ARCHITETTURA[v]
    return {"blocco": b, "rami": tuple(rami), "reiniezione": modo}


def controlli_run(paths: dict[str, Path], valutati: dict, dati: Path, latenza: dict) -> tuple[dict, dict]:
    controlli, info = {}, {"per_variante": {}}
    ordine = ordine_registrato(dati)
    passi_dati = json.loads((dati / "manifest.json").read_text(encoding="utf-8"))["ordine"]["passi"]
    impronte, sequenze, commit = {}, {}, {}
    cfgs = {}
    for v, run in paths.items():
        cfg_file = ROOT / S.CONFIG[v]
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8")) if (run / "config.json").is_file() else None
        cfgs[v] = cfg
        tent = fcp.esito_completato(run)
        tot = (tent["scelto"] or {}).get("passi_totali")
        attesi = fcp.pacchetti_attesi(run, tot) if cfg else {}
        manca = fcp.mancanze(attesi, valutati[v])
        es = esiti_tutti(run)
        add = [e.get("addestramento") or {} for e in es]
        primo = next((a for a in add if a.get("passo_iniziale") == 0), {})
        scelto = fcp.esito_scelto(run, tent).get("addestramento") or {}
        cons = consumati(run)
        con_imp = [a for a in add if a.get("congelati_identici") and a.get("impronta_congelati")]
        impronte[v] = [a["impronta_congelati"] for a in con_imp]
        sequenze[v] = (scelto.get("consumati") or {}).get("sha256_sequenza")
        mans = {t["job"]: json.loads((run / f"manifest-{t['job']}.json").read_text(encoding="utf-8"))
                for t in tent["tentativi_con_esito"] if (run / f"manifest-{t['job']}.json").is_file()}
        commit[v] = sorted({(m.get("codice") or {}).get("commit") for m in mans.values()} - {None})
        ck = architettura_checkpoint(run, S.PASSO_FINALE)
        cv = {
            "config_registrata": provenance.sha256_file(cfg_file) == S.CONFIG_SHA256[v]
                                 and cfg == json.loads(cfg_file.read_text(encoding="utf-8")),
            "pesi_iniziali_registrati": (cfg or {}).get("inizializzazione", {}).get("adapter_sha256") == S.INIZIALE_SHA256[v],
            "tentativo_completato": tent["valido"] and tot == S.PASSO_FINALE,
            "valutazioni_complete": bool(attesi) and not manca,
            "pesi_iniziali_verificati_al_passo_0": primo.get("inizializzazione_verificata") is True,
            "congelati_identici_in_ogni_tentativo": bool(con_imp) and all(all(a["congelati_identici"].values())
                                                                          for a in con_imp),
            "ordine_effettivo_uguale_a_ordine_tsv": cons == ordine and len(cons) == S.ESPOSIZIONI,
            "passo_finale_dei_dati": passi_dati == S.PASSO_FINALE,
            "architettura_nel_checkpoint_finale": ck == architettura_attesa(v),
        }
        for k, ok in cv.items():
            controlli[f"{k}_{v}"] = ok
        info["per_variante"][v] = {"tentativi": tent, "mancanze": manca, "commit": commit[v], "checkpoint_finale": ck,
                                   "sequenza": sequenze[v], "gpu": {str(j): m.get("gpu") for j, m in mans.items()},
                                   "nodo": {str(j): m.get("nodo") for j, m in mans.items()},
                                   "codice": {str(j): m.get("codice") for j, m in mans.items()}}
    imp_uniche = {json.dumps(x, sort_keys=True) for v in paths for i in impronte[v]
                  for x in (i["vision"]["prima"], i["vision"]["dopo"])} if all(impronte.values()) else set()
    imp_lm = {json.dumps(x, sort_keys=True) for v in paths for i in impronte[v]
              for x in (i["language_model"]["prima"], i["language_model"]["dopo"])} if all(impronte.values()) else set()
    diverse = sorted({k for a in paths for b in paths if cfgs[a] and cfgs[b] for k in set(cfgs[a]) | set(cfgs[b])
                      if cfgs[a].get(k) != cfgs[b].get(k)})
    controlli.update({
        "impronte_dei_congelati_uguali_nei_sei_run": len(imp_uniche) == 1 and len(imp_lm) == 1,
        "stessa_sequenza_nei_sei_run": all(sequenze.values()) and len(set(sequenze.values())) == 1,
        "config_diverse_solo_nell_architettura": set(diverse) <= set(S.CAMPI_ARCHITETTURA),
        "stesso_commit_nei_sei_run": all(len(x) == 1 for x in commit.values()) and len({x[0] for x in commit.values() if x}) == 1,
    })
    lat_ok = (latenza.get("formato") == FORMATO_LATENZA and latenza.get("esito") == "conforme"
              and sorted(latenza.get("varianti", {})) == sorted(paths))
    ck_ok = lat_ok and all(
        latenza["varianti"][v].get("checkpoint") == str(paths[v] / "checkpoint" / f"passo-{S.PASSO_FINALE:06d}")
        and latenza["varianti"][v].get("adapter_sha256") == provenance.sha256_file(
            paths[v] / "checkpoint" / f"passo-{S.PASSO_FINALE:06d}" / "vl_adapter.safetensors") for v in paths)
    controlli["latenza_conforme_sui_checkpoint_finali_stessa_gpu"] = bool(ck_ok and latenza.get("gpu"))
    info.update({"config_diverse": diverse, "impronte_congelati": {"vision": sorted(imp_uniche), "language_model": sorted(imp_lm)},
                 "passi_dati": passi_dati})
    return controlli, info


def costi(run: Path) -> dict:
    es = esiti_tutti(run)
    c = fcp.costo(run)
    mem_val = [r.get("memoria_picco_byte", 0) for r in (leggi(run / "valutazioni.jsonl") if (run / "valutazioni.jsonl").is_file() else [])]
    sec_val = sum(r.get("secondi", 0) or 0 for r in (leggi(run / "valutazioni.jsonl") if (run / "valutazioni.jsonl").is_file() else []))
    return {**c, "ore_gpu": round(sum(e.get("durata_s", 0) for e in es) / 3600, 3), "tentativi": len(es),
            "ore_valutazioni": round(sec_val / 3600, 3),
            "memoria_picco_valutazioni_gib": round(max(mem_val) / 2**30, 2) if mem_val else None}


# ---------------------------------------------------------------- punteggio

def cmd_punteggio(args) -> int:
    import numpy as np

    keys = carica_chiavi(args.chiave, args.chiave_pilota)
    strutt = S.struttura(keys)
    paths = {v: args.runs / v for v in S.VARIANTI}
    valutati = {v: {step: valuta_passo(packs, keys) for step, packs in sorted(fcp.predizioni_per_passo(q).items())}
                for v, q in paths.items()}
    latenza = json.loads(args.latenza.read_text(encoding="utf-8"))
    controlli, info = controlli_run(paths, valutati, args.dati, latenza)
    validi = all(controlli.values())
    ids_visti, tsv_info = ids_visti_32109(args.tsv_32109)
    res = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT), "criterio": S.CRITERIO,
           "runs": {v: str(q) for v, q in paths.items()}, "controlli": controlli, "validi": validi, **info,
           "latenza_file": {"file": str(args.latenza), "sha256": provenance.sha256_file(args.latenza),
                            "job_id": latenza.get("job_id"), "gpu": latenza.get("gpu")},
           "tsv_32109": tsv_info, "costi": {v: costi(q) for v, q in paths.items()}}
    passi = {}
    for v in S.VARIANTI:
        for step, s in valutati[v].items():
            row = {"completezza": s["completezza"], "incompleti": s["incompleti"]}
            if ha_primario(s):
                st, cont = stime_passo(s, keys, strutt)
                row["punteggi"] = {k: float(x) for k, x in st.items()}
                row["componenti"] = {n: {"corrette": c["totale_c"], "n": c["totale_n"], "grappoli": len(c["n"])}
                                     for n, c in cont.items()}
            for n in ("f1-sviluppo", "f1-sviluppo-campione"):
                if n in s:
                    row[n] = {"media_compiti": s[n]["media_compiti"], "per_famiglia": s[n]["per_famiglia"],
                              "per_compito": s[n]["per_compito"]}
            if "elenco-sviluppo" in s:
                row["elenco"] = fcp.pubblico(s["elenco-sviluppo"])
            for p in f1_dati.PACCHETTI_MM:
                if p in s:
                    row[p] = {k: s[p][k] for k in s[p] if k.startswith("per_") and k != "per_id"}
            row["coppie_domanda_identica"] = coppie_domanda_identica(s, keys)
            vis = addestramento_visto(s, keys, ids_visti)
            if vis:
                row["addestramento_visto"] = vis
            passi.setdefault(v, {})[str(step)] = row
    res["passi"] = passi
    fin = S.PASSO_FINALE
    if validi:
        stime, cont = {}, {}
        for v in S.VARIANTI:
            stime[v], cont[v] = stime_passo(valutati[v][fin], keys, strutt)
        rep = S.bootstrap(cont)
        res["confronti"] = S.differenze(stime, rep)
        res["graduatoria"] = {"primario": S.graduatoria(stime), "sensibilita_esposizioni":
                              S.graduatoria(stime, "sensibilita_esposizioni")}
        res["ic95_varianti"] = {v: {k: [float(x) for x in np.percentile(rep[v][k], [2.5, 97.5])]
                                    for k in S.PUNTEGGI} for v in S.VARIANTI}
        lettura = {}
        for step in S.PASSI_DESCRITTIVI:
            if all(step in valutati[v] and ha_primario(valutati[v][step]) for v in S.VARIANTI):
                st, ct = {}, {}
                for v in S.VARIANTI:
                    st[v], ct[v] = stime_passo(valutati[v][step], keys, strutt)
                lettura[str(step)] = {"punteggi": {v: {k: float(x) for k, x in st[v].items()} for v in S.VARIANTI},
                                      "confronti": S.differenze(st, S.bootstrap(ct))}
        res["letture_intermedie"] = lettura
        lat = {v: {"ttft": latenza["sintesi"][v]["ttft_s"]["mediana"], "ampiezza": latenza["sintesi"][v]["ttft_s"]["ampiezza"],
                   "prefill": latenza["sintesi"][v]["prefill_s"]["mediana"]} for v in S.VARIANTI}
        par = {v: int(latenza["varianti"][v]["parametri_visivi_attivi"]) for v in S.VARIANTI}
        res["decisione"] = S.scelta(stime, lat, par)
        res["per_id"] = per_id_finale(valutati, keys)
    else:
        res["decisione"] = {"esito": "nessuna decisione: run, valutazioni o latenza non conformi", "scelta": None,
                            "controlli_falliti": sorted(k for k, v in controlli.items() if not v)}
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    per_id = res.pop("per_id", None)
    if per_id:
        with open(args.out / "per_id.jsonl", "x", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in per_id)
    provenance.write_new_json(args.out / "punteggi.json", res)
    (args.out / "TABELLA.md").write_text(tabella(res, latenza), encoding="utf-8")
    print(tabella(res, latenza), flush=True)
    return 0 if validi else 1


def per_id_finale(valutati: dict, keys: dict) -> list[dict]:
    """Esito per ID e variante al passo finale nei pacchetti del primario, del supplemento e dello sviluppo v4."""
    fin = S.PASSO_FINALE
    rows = []
    cor = {v: corretti(valutati[v][fin], keys) for v in S.VARIANTI}
    for p in ("pilota-sviluppo", "lettere-sviluppo") + f1_dati.PACCHETTI_MM:
        for k in keys[p]:
            rows.append({"pacchetto": p, "id": k["id"], "compito": k["compito"], "coppia": k.get("coppia"),
                         "variante_coppia": k.get("variante"), "famiglia": k.get("famiglia") or k.get("sorgente"),
                         "stile": k.get("stile"), **{v: cor[v][p][k["id"]] for v in S.VARIANTI}})
    texts = {v: {p["id"]: p["testo"] for p in valutati[v][fin]["_preds"]["f1-sviluppo"]} for v in S.VARIANTI}
    for k in keys["f1-sviluppo"]:
        rows.append({"pacchetto": "f1-sviluppo", "id": k["id"], "compito": k["compito"],
                     **{v: int(f1_correttore.valuta(k["compito"], texts[v].get(k["id"]), k["risposta"],
                                                    k.get("opzioni"))["esito"] == "corretto") for v in S.VARIANTI}})
    return rows


def tabella(res: dict, latenza: dict) -> str:
    pct = lambda x: "–" if x is None else f"{100 * x:.1f}"  # noqa: E731
    pts = lambda x: f"{100 * x:+.1f}"  # noqa: E731
    fin = str(S.PASSO_FINALE)
    lines = ["# Sei architetture F1: punteggio e scelta", "",
             f"Validi: {res['validi']}; controlli falliti: {sorted(k for k, v in res['controlli'].items() if not v) or 'nessuno'}",
             "", "| Variante | Primario | Geometria | Grafici | Formule | Pagine | Sensibilità 60/15/15/10 | PlotQA | UniMER | "
                 "Parametri visivi attivi | s/passo | Ore GPU | Memoria (GiB) | Prefill (s) | TTFT (s) |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for v in S.VARIANTI:
        p = (res["passi"].get(v, {}).get(fin) or {}).get("punteggi") or {}
        c = res["costi"][v]
        lv = (latenza.get("varianti") or {}).get(v, {})
        sv = (latenza.get("sintesi") or {}).get(v, {})
        lines.append(f"| {v} | " + " | ".join(pct(p.get(k)) for k in S.PUNTEGGI) + f" | {lv.get('parametri_visivi_attivi', '–')} | "
                     f"{c.get('secondi_mediana', float('nan')):.3f} | {c.get('ore_gpu')} | {c.get('memoria_picco_gib')} | "
                     f"{(sv.get('prefill_s') or {}).get('mediana', float('nan')):.4f} | "
                     f"{(sv.get('ttft_s') or {}).get('mediana', float('nan')):.4f} |")
    if res.get("confronti"):
        lines += ["", "## Differenze appaiate al passo 3.605 (punti, IC95 bootstrap a grappoli)", "",
                  "| Confronto | " + " | ".join(S.PUNTEGGI) + " |", "| --- |" + " ---: |" * len(S.PUNTEGGI)]
        for k, row in res["confronti"].items():
            lines.append(f"| {k} | " + " | ".join(f"{pts(row[x]['differenza'])} [{pts(row[x]['ic95'][0])}; "
                                                  f"{pts(row[x]['ic95'][1])}]" for x in S.PUNTEGGI) + " |")
    d = res["decisione"]
    lines += ["", f"Decisione: {d.get('motivo') or d.get('esito')}"]
    if d.get("scelta"):
        lines += [f"- riferimento {d['riferimento']}; ammesse {', '.join(d['ammesse'])}; escluse "
                  + ("; ".join(f"{v} ({', '.join(m)})" for v, m in d["escluse"].items()) or "nessuna"),
                  f"- più veloce {d['piu_veloce']}; alla pari sulla latenza {', '.join(d['pari_latenza'])}; scelta {d['scelta']}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- verifica prima dei run

def caso_noto(keys: dict, strutt: dict, tmp: Path) -> dict:
    """Predizioni costruite dalle chiavi vere (gold, oppure «nessuna» negli errori scelti), passate dai correttori e dal
    punteggio come quelle dei run; punteggi esatti attesi e scelta attesa in due scenari di latenza."""
    def compiti(f: str, p: str) -> list[str]:
        return [t for t in S.COMPITI_MM[f] if S.nome(f, p, t) in strutt]

    def ids_compito(p: str, t: str) -> list[str]:
        return sorted(k["id"] for k in keys[p] if k["compito"] == t)

    pil = sorted({k["coppia"] for k in keys["pilota-sviluppo"] if k["compito"] == "quadrant"})
    lett = {k["coppia"] for k in keys["lettere-sviluppo"] if k["compito"] == "coord/pair_lr"}
    g_nuovo, p_noti, f_noti = (compiti("grafici", "mm-sviluppo-stile-nuovo"), compiti("pagine", "mm-sviluppo"),
                               compiti("formule", "mm-sviluppo"))
    formula = ids_compito("mm-sviluppo", f_noti[0])
    plotqa = sorted(k["id"] for k in keys["supplemento-32090"] if k["sorgente"] == "plotqa")
    errori = {  # variante -> pacchetto -> ID sbagliati
        "A": {},
        "B": {"mm-sviluppo-stile-nuovo": set(ids_compito("mm-sviluppo-stile-nuovo", g_nuovo[0]))},  # un compito a zero
        "C": {"lettere-sviluppo": {k["id"] for k in keys["lettere-sviluppo"] if k["coppia"] in lett and k["variante"] == "b"}},
        "D": {"mm-sviluppo": set(ids_compito("mm-sviluppo", p_noti[-1]))},  # un compito a zero
        "E": {"pilota-sviluppo": {k["id"] for k in keys["pilota-sviluppo"] if k["coppia"] == pil[0] and k["variante"] == "a"}},
        "F": {"mm-sviluppo": {formula[0]}, "supplemento-32090": {plotqa[0]}},
    }
    uno, q = Fraction(1), Fraction(1, 4)
    fam_attese = {"B": ("grafici", uno - Fraction(1, 2) / len(g_nuovo)), "C": ("geometria", Fraction(5, 6)),
                  "D": ("pagine", uno - Fraction(1, 2) / len(p_noti)),
                  "E": ("geometria", uno - Fraction(1, 6) / S.COPPIE_PILOTA),
                  "F": ("formule", uno - Fraction(1, 2) / len(f_noti) / len(formula))}
    attesi = {"A": uno, **{v: uno - q * (uno - x) for v, (_, x) in fam_attese.items()}}
    stime, cont = {}, {}
    for v, err in errori.items():
        d = tmp / v
        d.mkdir(parents=True)
        packs = {}
        for p in ("pilota-sviluppo", "lettere-sviluppo") + f1_dati.PACCHETTI_MM:
            rows = [{"id": k["id"], "testo": "nessuna" if k["id"] in err.get(p, set()) else k["risposta"], "eos": True,
                     "token_generati": 2} for k in keys[p]]
            q = d / f"{p}-passo-{S.PASSO_FINALE:06d}.jsonl"
            q.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            packs[p] = q
        s = valuta_passo(packs, keys)
        stime[v], cont[v] = stime_passo(s, keys, strutt)
    rep = S.bootstrap(cont, repliche=200)
    diff = S.differenze(stime, rep)
    lat_a = {"A": 0.152, "B": 0.152, "C": 0.153, "D": 0.160, "E": 0.161, "F": 0.150}
    amp = {v: 0.001 for v in S.VARIANTI}
    par = {"A": 100, "B": 130, "C": 130, "D": 110, "E": 150, "F": 150}
    sc1 = S.scelta(stime, {v: {"ttft": lat_a[v], "ampiezza": amp[v]} for v in S.VARIANTI}, par)
    lat_b = dict(lat_a, F=0.1515)
    sc2 = S.scelta(stime, {v: {"ttft": lat_b[v], "ampiezza": amp[v]} for v in S.VARIANTI}, par)
    controlli = {
        "primario_esatto_atteso": {v: stime[v]["primario"] == attesi[v] for v in S.VARIANTI},
        "plotqa_63_su_64_in_F": stime["F"]["plotqa"] == Fraction(63, 64) and stime["A"]["plotqa"] == 1,
        "famiglie_attese": all(stime[v][f] == x for v, (f, x) in fam_attese.items()) and stime["E"]["formule"] == 1,
        "riferimento_A_ammesse_A_E_F": sc1["riferimento"] == "A" and sc1["ammesse"] == ["A", "E", "F"],
        "scenario_1_F_piu_veloce_oltre_la_variabilita": sc1["scelta"] == "F" and sc1["pari_latenza"] == ["F"],
        "scenario_2_A_e_F_alla_pari_sceglie_A_meno_parametri": sc2["scelta"] == "A" and sc2["pari_latenza"] == ["A", "F"],
        "bootstrap_differenza_nulla_fra_varianti_uguali": diff["B-A"]["formule"]["ic95"] == [0.0, 0.0]
                                                          and diff["E-D"]["sensibilita_esposizioni"]["differenza"] > 0,
    }
    ok = all(all(x.values()) if isinstance(x, dict) else x for x in controlli.values())
    return {"controlli": controlli, "ok": ok, "stime": {v: {k: str(x) for k, x in stime[v].items()} for v in S.VARIANTI},
            "attesi_primario": {v: str(x) for v, x in attesi.items()}, "scelte": {"scenario_1": sc1["scelta"],
                                                                                 "scenario_2": sc2["scelta"]}}


def cmd_verifica(args) -> int:
    import pilota1_addestramento as trainer
    from limite_vl import pilota1_dati as dati

    res = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT), "criterio": S.CRITERIO}
    c: dict = {}
    cfgs = {}
    for v in S.VARIANTI:
        f = ROOT / S.CONFIG[v]
        cfg = trainer.carica_config(f)
        cfgs[v] = cfg
        c[f"config_sha256_{v}"] = provenance.sha256_file(f) == S.CONFIG_SHA256[v]
        arch = {"blocco": cfg["vision_feature_block"],
                "rami": tuple((r["blocco_vit"], r["inserimento"]) for r in cfg["rami_ausiliari"]),
                "reiniezione": cfg.get("reiniezione", "diretta")}
        c[f"architettura_{v}"] = arch == architettura_attesa(v)
        c[f"pesi_iniziali_nella_config_{v}"] = cfg["inizializzazione"]["adapter_sha256"] == S.INIZIALE_SHA256[v]
        ini = trainer.verifica_inizializzazione(cfg, args.iniziale / v)
        c[f"pesi_iniziali_su_disco_{v}"] = ini["adapter_sha256"] == S.INIZIALE_SHA256[v]
        res.setdefault("iniziale", {})[v] = {k: ini[k] for k in ("cartella", "adapter_sha256", "reiniezione", "impronta_tensori")}
        c[f"cartella_del_run_assente_{v}"] = not (args.runs / v).exists()
    diverse = sorted({k for a in cfgs for b in cfgs for k in set(cfgs[a]) | set(cfgs[b]) if cfgs[a].get(k) != cfgs[b].get(k)})
    c["config_diverse_solo_nell_architettura"] = set(diverse) <= set(S.CAMPI_ARCHITETTURA)
    a = cfgs["A"]
    c["ricetta_comune"] = (a["seme"] == 0 and a["epoche"] == 1 and a["esempi_per_passo"] == 16 and a["generazione_batch"] == 1
                           and a["max_nuovi_token"] == 32 and a["vision_precision"] == "fp32"
                           and a["projector_input_norm"] == "layernorm-affine" and a["risoluzione"] == "nativa"
                           and a["valuta_ai_passi"] == list(S.PASSI_DESCRITTIVI))
    res["config_diverse"] = diverse
    # dati, ordine, passi
    packs = sorted({p for p in a["valutazioni_intermedie"] + a["valutazioni_finali"] if p in f1_dati.PACCHETTI_F1})
    names = ["selezione.jsonl", "png/addestramento.tar"] + [x for p in packs for x in f1_dati.file_pacchetto(p)]
    res["dati_f1"] = f1_dati.verifica_file(args.dati, names)
    man = json.loads((args.dati / "manifest.json").read_text(encoding="utf-8"))
    c["ordine_tsv_sha256_del_manifest"] = provenance.sha256_file(args.dati / "ordine.tsv") == man["ordine"]["ordine_tsv_sha256"]
    scenes, counts = f1_dati.scene_selezione(args.dati / "selezione.jsonl")
    res["ordine"] = f1_dati.verifica_ordine(args.dati, scenes, a)
    lotti = dati.lotti(dati.ordine(scenes, a["seme"], a["epoche"]), a["esempi_per_passo"])
    attese = [(i, s) for i, b in enumerate(lotti) for s in b]
    c["esposizioni_57676_passi_3605"] = len(scenes) == S.ESPOSIZIONI and len(lotti) == S.PASSO_FINALE
    c["ordine_tsv_uguale_ai_lotti_del_trainer"] = ordine_registrato(args.dati) == attese
    c["passi_nel_manifest_dei_dati"] = res["ordine"].get("passi") == S.PASSO_FINALE
    res["insiemi"] = trainer.verifica_file_insiemi(args.insiemi, trainer.PILOTA_VALUTAZIONE)
    # ID attesi
    keys = carica_chiavi(args.chiave, args.chiave_pilota)
    ids = {}
    for p in sorted(set(a["valutazioni_intermedie"] + a["valutazioni_finali"])):
        ingressi = (args.insiemi / "valutazione/sviluppo/ingressi.jsonl" if p in f1_dati.PACCHETTI_PILOTA
                    else args.dati / f1_dati.file_pacchetto(p)[0])
        got = [r["id"] for r in dati.ingressi_valutazione(ingressi)]
        want = [k["id"] for k in keys[p]]
        ids[p] = {"ingressi": len(got), "chiave": len(want), "uguali": sorted(got) == sorted(want) and len(set(got)) == len(got)}
        c[f"id_uguali_alla_chiave_{p}"] = ids[p]["uguali"]
    c["scambiate_sugli_id_del_pilota"] = sorted(k["id"] for k in keys["pilota-sviluppo-scambiate"]) == sorted(
        k["id"] for k in keys["pilota-sviluppo"])
    res["id"] = ids
    strutt = S.struttura(keys)
    res["componenti"] = {n: {"tipo": x["tipo"], "grappoli": len(x["grappoli"]), "risposte": sum(len(g) for g in x["grappoli"])}
                         for n, x in strutt.items()}
    c["struttura_dei_componenti"] = True  # struttura() si ferma con un errore se coppie, istanze o sorgenti non tornano
    for f in S.COMPITI_MM:
        for p in S.STILI:  # il punteggio dello stile è la media dei compiti presenti: almeno uno per famiglia e stile
            c[f"compiti_presenti_{f}_{p}"] = any(n.startswith(f"{f}|{p}|") for n in strutt)
    c["risposte_dei_componenti_uguali_alle_chiavi"] = all(
        sum(sum(len(g) for g in x["grappoli"]) for x in strutt.values() if x["pacchetto"] == p) == len(keys[p])
        for p in ("pilota-sviluppo", "lettere-sviluppo") + f1_dati.PACCHETTI_MM)
    # 106 del training
    visti, tsv = ids_visti_32109(args.tsv_32109)
    res["tsv_32109"] = tsv
    c["tsv_32109_106_2_78_nel_campione_di_training"] = (tsv["sha256"] == TSV_32109_SHA256 and tsv["classi"] == CLASSI_32109
                                                        and tsv["righe"] == 186
                                                        and visti <= {k["id"] for k in keys["f1-addestramento-campione"]})
    # ingressi della latenza
    camp = json.loads(args.campione_latenza.read_text(encoding="utf-8"))
    c["campione_latenza_registrato"] = provenance.sha256_file(args.campione_latenza) == CAMPIONE_LATENZA_SHA256
    trovati = 0
    for p in sorted({e["pacchetto"] for e in camp["elenco"]}):
        rows = {r["id"]: r for r in dati.ingressi_valutazione(args.dati / f1_dati.file_pacchetto(p)[0])}
        sel = [e for e in camp["elenco"] if e["pacchetto"] == p]
        imgs = dati.immagini_tar(args.dati / f1_dati.file_pacchetto(p)[1], {rows[e["id"]]["immagine"] for e in sel})
        trovati += sum(dati.sha256_bytes(imgs[rows[e["id"]]["immagine"]]) == e["sha256"] for e in sel)
    c["ingressi_latenza_40_con_sha256"] = len(camp["elenco"]) == 40 and trovati == 40
    # caso a esito noto
    with tempfile.TemporaryDirectory() as td:
        res["caso_noto"] = caso_noto(keys, strutt, Path(td))
    c["caso_noto"] = res["caso_noto"]["ok"]
    res["controlli"] = c
    res["esito"] = "conforme" if all(c.values()) else "non conforme"
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    provenance.write_new_json(args.out / "verifica.json", res)
    for k, ok in c.items():
        print(("ok   " if ok else "FAIL ") + k, flush=True)
    print(f"ESITO: {res['esito']} ({sum(c.values())}/{len(c)}) -> {args.out / 'verifica.json'}", flush=True)
    return 0 if res["esito"] == "conforme" else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verifica")
    for name in ("dati", "chiave", "chiave-pilota", "insiemi", "iniziale", "runs", "campione-latenza", "tsv-32109", "out"):
        v.add_argument(f"--{name}", type=Path, required=True)
    p = sub.add_parser("punteggio")
    for name in ("runs", "dati", "chiave", "chiave-pilota", "latenza", "tsv-32109", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    args = ap.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("f1_architetture_punteggio.py va eseguito in un job SLURM")
    if "riservato" in str(args.chiave_pilota):
        sys.exit("solo sviluppo")
    return cmd_verifica(args) if args.cmd == "verifica" else cmd_punteggio(args)


if __name__ == "__main__":
    sys.exit(main())
