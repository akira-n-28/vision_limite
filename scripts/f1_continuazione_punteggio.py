#!/usr/bin/env python3
"""Punteggio della continuazione F1 (docs/SCHEDA_PILOTA_1.md §12), dopo l'inferenza, in un job CPU. Le chiavi si
aprono solo qui; il riservato non si apre.

**Immagini scambiate ricavate dalle coppie** (`scambiate_da_coppie`). Nel pacchetto pilota-sviluppo-scambiate un ID ha
la domanda della sua immagine e l'immagine dell'altra variante della coppia. Le due varianti di una coppia hanno la
stessa domanda, quindi quell'ingresso è identico a quello dell'altra variante nel pacchetto pilota-sviluppo: con la
generazione greedy a batch 1 dello stesso run la predizione si ricava su CPU da quella dell'altra variante, senza
generarla di nuovo. `verifica-scambiate` lo controlla sul run 31949, che ha generato entrambi i pacchetti.

**Criterio di scelta** (`CRITERIO`, registrato prima dei due run da 500 passi):
- primario: media sui tre compiti del pilota (quadrant, coords, intersections) della quota di coppie con entrambe le
  immagini corrette sullo sviluppo del pilota (150 coppie per compito) al passo 500; differenza NorMuon − AdamW con
  l'intervallo MOVER dalle differenze appaiate di Newcombe per compito;
- tenuta: media dei 31 compiti v4 sullo sviluppo F1 completo (2.608 scene) al passo 500; il limite inferiore
  dell'IC95 di NorMuon − AdamW (differenze appaiate per compito, MOVER) deve stare sopra −MARGINE_TENUTA;
- costo: mediana dei secondi per passo dopo i primi 5, NorMuon al più RAPPORTO_COSTO volte AdamW;
- regola: NorMuon se il primario è almeno MARGINE punti con IC95 sopra 0 e tenuta e costo passano; AdamW se il
  primario è al più −MARGINE con IC95 sotto 0, o se NorMuon non passa tenuta o costo; altrimenti nessun vincitore
  chiaro e si resta su AdamW, la configurazione di riferimento del primo run F1;
- descrittivi, senza peso nella regola: compiti uno per uno, coppie delle lettere (30 per compito), immagini
  scambiate, passo 250, confronti di ciascun ramo col passo 3080.
Un solo seme per ramo: gli intervalli riguardano questi due modelli rispetto al campione di elementi di sviluppo, non
la variabilità fra run con semi diversi.

**Tentativo completato e completezza degli ID** (correzione del 2026-12-02, prima del punteggio dei due run):
- di ogni run si usa l'esito del tentativo che lo ha completato (`esito_completato`): fra tutti gli esito-<job>.json,
  in ordine numerico di job, quello conforme con l'addestramento completo fino a passi_totali, coerente con
  tentativi.jsonl (evento di fine al passo finale) e passi.jsonl (passi 0..totale-1 una volta); gli altri tentativi si
  riportano. Prima si leggeva il primo file in ordine alfabetico, cioè l'eventuale tentativo interrotto;
- ogni pacchetto di predizioni, dei due run e della base del passo 3080, deve avere esattamente gli ID della sua
  chiave, senza duplicati, mancanti o inattesi (`completezza`); un pacchetto incompleto non si punteggia e, al passo
  500 dei due run, rende il confronto non valido. Prima una predizione mancante dei pacchetti F1 e delle lettere
  contava come errore senza fermare la decisione, e ID duplicati o inattesi delle lettere passavano;
- le immagini scambiate ricavate sono complete solo se ogni ID ha la predizione dell'altra variante;
- costo: mediana dei secondi per passo senza i primi 5 passi eseguiti in ciascun tentativo (per un run senza
  interruzioni, i primi 5 del run).

Sottocomandi:
- `verifica-scambiate --run R --chiave-pilota K --chiave-scambiate FILE --out FILE`;
- `verifica-completezza --run R --chiave CK --chiave-pilota K [--lettere FILE] --out FILE`: tentativo completato e
  completezza degli ID di tutte le predizioni di un run, senza punteggi;
- `punteggio --adamw RA --normuon RB --base-f1 R31949 --base-lettere FILE --chiave CK --chiave-pilota K --out DIR`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import f1_punteggio as fp  # noqa: E402  (punteggi F1 e del pilota del primo run)
from limite_vl import f1_correttore, provenance  # noqa: E402
from limite_vl import pilota1_confronto as cf  # noqa: E402
from limite_vl import pilota1_correttore as pc  # noqa: E402

NOME = re.compile(r"^(?P<pacchetto>.+)-passo-(?P<passo>\d{6})\.jsonl$")
MARGINE, MARGINE_TENUTA, RAPPORTO_COSTO = 0.05, 0.03, 1.10
PASSO_FINALE, PASSO_BASE, ESCLUSI_TEMPI = 500, 3080, 5
CRITERIO = {
    "primario": "media dei tre compiti del pilota della quota di coppie corrette sullo sviluppo al passo 500, "
                "NorMuon − AdamW, IC95 MOVER da Newcombe appaiato",
    "margine": MARGINE, "tenuta": "media dei 31 compiti v4 sullo sviluppo F1 completo al passo 500, limite inferiore "
                                  "dell'IC95 di NorMuon − AdamW sopra −margine_tenuta",
    "margine_tenuta": MARGINE_TENUTA, "costo": "mediana dei secondi per passo dopo i primi 5, NorMuon ≤ rapporto × AdamW",
    "rapporto_costo": RAPPORTO_COSTO,
    "regola": ["NorMuon: primario ≥ margine con IC95 > 0, tenuta e costo superati",
               "AdamW: primario ≤ −margine con IC95 < 0, oppure NorMuon non supera tenuta o costo",
               "altrimenti nessun vincitore chiaro: si resta su AdamW"],
}


def leggi(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def predizioni_per_passo(run: Path) -> dict[int, dict[str, Path]]:
    out: dict[int, dict[str, Path]] = defaultdict(dict)
    for f in sorted((run / "predizioni").glob("*-passo-*.jsonl")):
        m = NOME.match(f.name)
        if m:
            out[int(m["passo"])][m["pacchetto"]] = f
    return dict(out)


def completezza(preds: list[dict], attesi: set[str]) -> dict:
    """ID delle predizioni contro quelli attesi della chiave: completa se coincidono, senza duplicati."""
    ids = [p["id"] for p in preds]
    dup = sorted(i for i, n in Counter(ids).items() if n > 1)
    missing, extra = sorted(attesi - set(ids)), sorted(set(ids) - attesi)
    return {"righe": len(ids), "id_attesi": len(attesi), "duplicati": len(dup), "mancanti": len(missing),
            "inattesi": len(extra), "esempi": {"duplicati": dup[:5], "mancanti": missing[:5], "inattesi": extra[:5]},
            "completa": not dup and not missing and not extra and len(ids) == len(attesi)}


def _job(path: Path) -> int:
    m = re.fullmatch(r"esito-(\d+)\.json", path.name)
    return int(m.group(1)) if m else -1


def esito_completato(run: Path) -> dict:
    """Esito del tentativo che ha completato il run, coi controlli di coerenza; tutti i tentativi riportati."""
    tutti = []
    for f in sorted(run.glob("esito-*.json"), key=_job):
        e = json.loads(f.read_text(encoding="utf-8"))
        a = e.get("addestramento") or {}
        tutti.append({"file": f.name, "job": _job(f), "esito": e.get("esito"), "completo": a.get("completo"),
                      "ok": a.get("ok"), "passo_iniziale": a.get("passo_iniziale"), "passo_finale": a.get("passo_finale"),
                      "passi_totali": a.get("passi_totali"), "errore": e.get("errore")})
    buoni = [t for t in tutti if t["esito"] == "conforme" and t["completo"] is True and t["ok"] is True
             and t["passo_finale"] == t["passi_totali"]]
    scelto = buoni[-1] if buoni else None
    eventi = leggi(run / "tentativi.jsonl") if (run / "tentativi.jsonl").is_file() else []
    inizi = [e for e in eventi if e["evento"] == "inizio"]
    fini = [e for e in eventi if e["evento"] == "fine"]
    passi = leggi(run / "passi.jsonl") if (run / "passi.jsonl").is_file() else []
    tot = scelto["passi_totali"] if scelto else None
    controlli = {"esito_conforme_e_completo": scelto is not None,
                 "fine_al_passo_finale": bool(scelto) and any(e["passo_finale"] == tot for e in fini),
                 "passi_una_volta_in_ordine": bool(scelto) and [r["passo"] for r in passi] == list(range(tot))}
    return {"tentativi_con_esito": tutti, "tentativi_registrati": len(inizi), "tentativi_senza_fine": len(inizi) - len(fini),
            "scelto": scelto, "controlli": controlli, "valido": all(controlli.values())}


# ---------------------------------------------------------------- immagini scambiate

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


def cmd_verifica_scambiate(args) -> int:
    cfg = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    key = leggi(args.chiave_pilota / "sviluppo" / "chiave.jsonl")
    sw_key = leggi(args.chiave_scambiate)
    res = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT), "run": str(args.run),
           "generazione": {k: cfg.get(k) for k in ("generazione_batch", "max_nuovi_token", "contratto")}, "passi": {}}
    ok = cfg.get("generazione_batch") == 1
    for step, packs in sorted(predizioni_per_passo(args.run).items()):
        if not {"pilota-sviluppo", "pilota-sviluppo-scambiate"} <= set(packs):
            continue
        real = leggi(packs["pilota-sviluppo"])
        actual = {p["id"]: p["testo"] for p in leggi(packs["pilota-sviluppo-scambiate"])}
        derived, info = scambiate_da_coppie(key, real)
        same = sum(actual.get(p["id"]) == p["testo"] for p in derived)
        reale = fp.punteggio_pilota(key, real)
        s_act = fp.punteggio_scambiate(sw_key, leggi(packs["pilota-sviluppo-scambiate"]), reale)
        s_der = fp.punteggio_scambiate(sw_key, derived, reale)
        uguali = {t: s_act["per_compito"][t]["originale"] == s_der["per_compito"][t]["originale"]
                  and s_act["per_compito"][t]["immagine_mostrata"] == s_der["per_compito"][t]["immagine_mostrata"]
                  for t in s_act["per_compito"]}
        res["passi"][str(step)] = {**info, "testi_uguali": same, "di": len(actual), "punteggi_uguali": uguali,
                                   "corretta_meno_scambiata": {t: {"vera": s_act["per_compito"][t].get("corretta_meno_scambiata", {}).get("differenza"),
                                                                   "ricavata": s_der["per_compito"][t].get("corretta_meno_scambiata", {}).get("differenza")}
                                                               for t in s_act["per_compito"]}}
        ok = ok and same == len(actual) == len(derived) and all(uguali.values())
    res["esito"] = "conforme" if ok and res["passi"] else "non conforme"
    provenance.write_new_json(args.out, res)
    print(json.dumps({s: {k: v[k] for k in ("testi_uguali", "di")} for s, v in res["passi"].items()}), flush=True)
    print(f"ESITO: {res['esito']} -> {args.out}", flush=True)
    return 0 if ok else 1


# ---------------------------------------------------------------- lettere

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
            "_coppie": pairs}


# ---------------------------------------------------------------- confronti

def coppie_pilota(m: dict) -> dict[str, dict[str, int]]:
    ok: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for it in m["_per_id"].values():
        ok[it["compito"]][it["coppia"]] += it["esito"] == "corretto"
    return {t: {c: int(v == 2) for c, v in sorted(d.items())} for t, d in ok.items()}


def appaiato(xb: dict[str, dict[str, int]], xa: dict[str, dict[str, int]]) -> dict:
    """B − A per compito sulle stesse unità (coppie o scene) e media dei compiti (MOVER)."""
    per = {}
    for t in sorted(xa):
        units = sorted(xa[t])
        if sorted(xb.get(t, {})) != units:
            raise ValueError(f"{t}: unità diverse fra i due run")
        d = cf.differenza_appaiata([xb[t][u] for u in units], [xa[t][u] for u in units])
        per[t] = {k: d[k] for k in ("n", "quota_a", "quota_b", "differenza", "ic95", "solo_a", "solo_b", "mcnemar_p")}
    return {"per_compito": per, "media": cf.differenza_media(list(per.values())),
            "nota": "differenza = primo − secondo (quota_a = primo)"}


def scene_f1(chiave: list[dict], preds: list[dict]) -> dict[str, dict[str, int]]:
    texts = {p["id"]: p["testo"] for p in preds}
    out: dict[str, dict[str, int]] = defaultdict(dict)
    for k in chiave:
        r = f1_correttore.valuta(k["compito"], texts.get(k["id"]), k["risposta"], k.get("opzioni"))
        out[k["compito"]][k["id"]] = int(r["esito"] == "corretto")
    return dict(out)


def costo(run: Path) -> dict:
    """Passi di passi.jsonl senza i primi ESCLUSI_TEMPI eseguiti in ciascun tentativo (campo tentativo)."""
    per_tentativo: dict[int, list[dict]] = defaultdict(list)
    for r in leggi(run / "passi.jsonl"):
        per_tentativo[r["tentativo"]].append(r)
    steps = [r for rs in per_tentativo.values() for r in sorted(rs, key=lambda r: r["passo"])[ESCLUSI_TEMPI:]]
    mem = [r["memoria_picco_byte"] for rs in per_tentativo.values() for r in rs if "memoria_picco_byte" in r]
    return {"passi": len(steps), "tentativi": len(per_tentativo), "secondi_mediana": statistics.median(r["secondi"] for r in steps),
            "secondi_ottimizzatore_mediana": (statistics.median(r["secondi_ottimizzatore"] for r in steps)
                                              if all("secondi_ottimizzatore" in r for r in steps) else None),
            "memoria_picco_gib": round(max(mem) / 2**30, 2) if mem else None}


def decisione(primario: dict, tenuta: dict, costi: dict, validi: bool) -> dict:
    d, (lo, hi) = primario["differenza"], primario["ic95"]
    ten_ok = tenuta["ic95"][0] > -MARGINE_TENUTA
    rapporto = costi["normuon"]["secondi_mediana"] / costi["adamw"]["secondi_mediana"]
    cost_ok = rapporto <= RAPPORTO_COSTO
    if not validi:
        esito = "nessuna decisione: run o valutazioni non conformi"
    elif d >= MARGINE and lo > 0 and ten_ok and cost_ok:
        esito = "NorMuon"
    elif d <= -MARGINE and hi < 0:
        esito = "AdamW: migliore sul primario"
    elif not ten_ok or not cost_ok:
        esito = "AdamW: NorMuon non supera " + " e ".join(x for x, ok in (("la tenuta", ten_ok), ("il costo", cost_ok)) if not ok)
    else:
        esito = "nessun vincitore chiaro: si resta su AdamW"
    return {"esito": esito, "primario": {"differenza": d, "ic95": [lo, hi]}, "tenuta_superata": ten_ok,
            "tenuta_ic95": tenuta["ic95"], "rapporto_costo": rapporto, "costo_superato": cost_ok, "criterio": CRITERIO}


PACCHETTI_CHIAVE = ("f1-addestramento-campione", "f1-sviluppo-campione", "f1-sviluppo", "pilota-sviluppo-scambiate",
                    "lettere-sviluppo")


def carica_chiavi(chiave: Path, chiave_pilota: Path) -> dict[str, list[dict]]:
    """Chiavi per pacchetto: quelle copiate nella cartella delle chiavi della continuazione e, per lo sviluppo del
    pilota e le sue immagini neutre (stessi ID), quella dello sviluppo del job 31880."""
    keys = {n: leggi(chiave / n / "chiave.jsonl") for n in PACCHETTI_CHIAVE}
    keys["pilota-sviluppo"] = leggi(chiave_pilota / "sviluppo" / "chiave.jsonl")
    keys["pilota-sviluppo-neutre"] = keys["pilota-sviluppo"]
    return keys


def ids(chiave: list[dict]) -> set[str]:
    return {k["id"] for k in chiave}


def valuta_pacchetti(packs: dict[str, Path], keys: dict[str, list[dict]]) -> dict:
    """Completezza degli ID di ogni pacchetto contro la sua chiave; punteggi solo dei pacchetti completi. Le immagini
    scambiate si ricavano dallo sviluppo del pilota completo e devono essere complete a loro volta."""
    s: dict = {"file": {n: {"file": str(q), "sha256": provenance.sha256_file(q)} for n, q in packs.items()},
               "completezza": {}, "incompleti": []}
    for n, path in sorted(packs.items()):
        if n not in keys:
            s["completezza"][n] = {"senza_chiave": True}
            continue
        preds = leggi(path)
        comp = completezza(preds, ids(keys[n]))
        s["completezza"][n] = comp
        if not comp["completa"]:
            s["incompleti"].append(n)
            continue
        if n == "pilota-sviluppo":
            s["_pilota"] = fp.punteggio_pilota(keys[n], preds)
            s[n] = {k: v for k, v in s["_pilota"].items() if k != "_per_id"}
            derived, info = scambiate_da_coppie(keys[n], preds)
            dc = completezza(derived, ids(keys["pilota-sviluppo-scambiate"]))
            s["completezza"]["pilota-sviluppo-scambiate-ricavate"] = {**dc, "ricavate": info}
            if info["completa"] and dc["completa"]:
                s["pilota-sviluppo-scambiate-ricavate"] = {
                    **fp.punteggio_scambiate(keys["pilota-sviluppo-scambiate"], derived, s["_pilota"]), "ricavate": info}
            else:
                s["incompleti"].append("pilota-sviluppo-scambiate-ricavate")
        elif n in ("f1-addestramento-campione", "f1-sviluppo-campione", "f1-sviluppo"):
            s[n] = fp.punteggio_f1(keys[n], preds)
            if n == "f1-sviluppo":
                s["_scene_f1"] = scene_f1(keys[n], preds)
        elif n == "lettere-sviluppo":
            s[n] = punteggio_lettere(keys[n], preds)
        elif n == "pilota-sviluppo-neutre":
            s[n] = {k: v for k, v in fp.punteggio_pilota(keys["pilota-sviluppo"], preds).items() if k != "_per_id"}
    return s


def valuta_run(run: Path, keys: dict[str, list[dict]]) -> dict[int, dict]:
    return {step: valuta_pacchetti(packs, keys) for step, packs in sorted(predizioni_per_passo(run).items())}


def pacchetti_attesi(run: Path, passi_totali: int | None) -> dict[int, list[str]]:
    """Pacchetti che la config del run prescrive per passo: intermedi ai passi di valutazione, finali all'ultimo."""
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    out = {int(q): list(cfg.get("valutazioni_intermedie", [])) for q in cfg.get("valuta_ai_passi", [])}
    if passi_totali:
        out[int(passi_totali)] = list(cfg.get("valutazioni_finali", []))
    return out


def mancanze(attesi: dict[int, list[str]], valutati: dict[int, dict]) -> list[dict]:
    out = []
    for step, names in sorted(attesi.items()):
        comp = valutati.get(step, {}).get("completezza", {})
        for n in names:
            c = comp.get(n)
            if c is None:
                out.append({"passo": step, "pacchetto": n, "motivo": "file di predizioni assente"})
            elif not c.get("completa"):
                out.append({"passo": step, "pacchetto": n, "motivo": "ID incompleti", **{k: c.get(k) for k in (
                    "righe", "id_attesi", "duplicati", "mancanti", "inattesi")}})
        if "pilota-sviluppo" in names and not comp.get("pilota-sviluppo-scambiate-ricavate", {}).get("completa"):
            out.append({"passo": step, "pacchetto": "pilota-sviluppo-scambiate-ricavate", "motivo": "non complete"})
    return out


def pubblico(x):
    if isinstance(x, dict):
        return {str(k): pubblico(v) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, list):
        return [pubblico(v) for v in x]
    return x


def esito_scelto(run: Path, scelta: dict) -> dict:
    return json.loads((run / scelta["scelto"]["file"]).read_text(encoding="utf-8")) if scelta["scelto"] else {}


def cmd_punteggio(args) -> int:
    keys = carica_chiavi(args.chiave, args.chiave_pilota)
    paths = {"adamw": args.adamw, "normuon": args.normuon}
    runs = {r: valuta_run(q, keys) for r, q in paths.items()}
    tentativi = {r: esito_completato(q) for r, q in paths.items()}
    attesi = {r: pacchetti_attesi(q, (tentativi[r]["scelto"] or {}).get("passi_totali")) for r, q in paths.items()}
    manca = {r: mancanze(attesi[r], runs[r]) for r in paths}
    cfg = {r: json.loads((q / "config.json").read_text(encoding="utf-8")) for r, q in paths.items()}
    diverse = sorted(k for k in set(cfg["adamw"]) | set(cfg["normuon"]) if cfg["adamw"].get(k) != cfg["normuon"].get(k))
    esiti = {r: esito_scelto(q, tentativi[r]) for r, q in paths.items()}
    seq = {r: ((e.get("addestramento") or {}).get("consumati") or {}).get("sha256_sequenza") for r, e in esiti.items()}
    finale = {r: (tentativi[r]["scelto"] or {}).get("passi_totali") for r in paths}
    controlli = {"tentativo_completato_adamw": tentativi["adamw"]["valido"],
                 "tentativo_completato_normuon": tentativi["normuon"]["valido"],
                 "valutazioni_complete_adamw": not manca["adamw"], "valutazioni_complete_normuon": not manca["normuon"],
                 "config_uguali_salvo_ottimizzatore": diverse == ["ottimizzatore"],
                 "stessa_sequenza_di_scene": bool(seq["adamw"]) and seq["adamw"] == seq["normuon"],
                 "stesso_passo_finale": finale["adamw"] == finale["normuon"] == PASSO_FINALE}
    validi = all(controlli.values())
    bp = predizioni_per_passo(args.base_f1).get(PASSO_BASE, {})
    base = valuta_pacchetti({n: bp[n] for n in ("pilota-sviluppo", "f1-sviluppo") if n in bp}, keys)
    lett = leggi(args.base_lettere)
    base["completezza"]["lettere-sviluppo"] = completezza(lett, ids(keys["lettere-sviluppo"]))
    if base["completezza"]["lettere-sviluppo"]["completa"]:
        base["lettere-sviluppo"] = punteggio_lettere(keys["lettere-sviluppo"], lett)
    base_ok = "_pilota" in base and "_scene_f1" in base and "lettere-sviluppo" in base
    res = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT), "criterio": CRITERIO,
           "run": {r: str(q) for r, q in paths.items()}, "controlli": controlli, "validi": validi,
           "tentativi": tentativi, "pacchetti_attesi": {r: {str(k): v for k, v in a.items()} for r, a in attesi.items()},
           "mancanze": manca, "config_diverse": diverse, "sequenze": seq, "passi": pubblico(runs),
           "base_3080": {**pubblico(base), "completa": base_ok,
                         "file_lettere": {"file": str(args.base_lettere), "sha256": provenance.sha256_file(args.base_lettere)}}}
    if validi:
        A, B = runs["adamw"][PASSO_FINALE], runs["normuon"][PASSO_FINALE]
        primario = appaiato(coppie_pilota(B["_pilota"]), coppie_pilota(A["_pilota"]))
        tenuta = appaiato(B["_scene_f1"], A["_scene_f1"])
        costi = {r: costo(q) for r, q in paths.items()}
        conf = {"primario_normuon_meno_adamw": primario, "tenuta_normuon_meno_adamw": {"media": tenuta["media"]},
                "lettere_normuon_meno_adamw": appaiato(B["lettere-sviluppo"]["_coppie"], A["lettere-sviluppo"]["_coppie"]),
                "costo": costi}
        if base_ok:
            for r, f in (("adamw", A), ("normuon", B)):
                conf[f"{r}_meno_3080"] = {"pilota": appaiato(coppie_pilota(f["_pilota"]), coppie_pilota(base["_pilota"])),
                                          "tenuta": {"media": appaiato(f["_scene_f1"], base["_scene_f1"])["media"]},
                                          "lettere": appaiato(f["lettere-sviluppo"]["_coppie"], base["lettere-sviluppo"]["_coppie"])}
        res["confronti_passo_500"] = conf
        res["decisione"] = decisione(primario["media"], tenuta["media"], costi, validi)
    else:
        res["decisione"] = {"esito": "nessuna decisione: run o valutazioni non conformi",
                            "controlli_falliti": sorted(k for k, v in controlli.items() if not v)}
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    provenance.write_new_json(args.out / "punteggi.json", res)
    (args.out / "TABELLA.md").write_text(tabella(res), encoding="utf-8")
    print(tabella(res), flush=True)
    return 0 if validi else 1


def tabella(res: dict) -> str:
    pct = lambda x: "–" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    pts = lambda x: f"{100 * x:+.1f}"  # noqa: E731
    lines = ["# Continuazione F1: AdamW contro NorMuon", "", f"Controlli: {res['controlli']}", ""]
    lines += ["| Ramo | Passo | quadrant | coords | intersections | sviluppo v4, media 31 compiti | lettere (coppie) |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    rows = [(r, step, out) for r in ("normuon", "adamw") for step, out in sorted(res["passi"].get(r, {}).items(), key=lambda x: int(x[0]))]
    rows.append(("passo 3080", "3080", res["base_3080"]))
    for r, step, out in rows:
        pil = (out.get("pilota-sviluppo") or {}).get("per_compito", {})
        f1 = out.get("f1-sviluppo") or out.get("f1-sviluppo-campione") or {}
        le = (out.get("lettere-sviluppo") or {}).get("totale", {})
        cells = [pct(pil[t]["quota"]) if t in pil else "–" for t in ("quadrant", "coords", "intersections")]
        lines.append(f"| {r} | {step} | " + " | ".join(cells) + f" | {pct((f1.get('media_compiti') or {}).get('quota'))} | "
                     + (f"{le.get('coppie_corrette')}/{le.get('coppie')}" if le else "–") + " |")
    conf = res.get("confronti_passo_500")
    if conf:
        m, t = conf["primario_normuon_meno_adamw"]["media"], conf["tenuta_normuon_meno_adamw"]["media"]
        lines += ["", f"Primario NorMuon − AdamW: {pts(m['differenza'])} punti [{pts(m['ic95'][0])}; {pts(m['ic95'][1])}]",
                  f"Tenuta NorMuon − AdamW: {pts(t['differenza'])} punti [{pts(t['ic95'][0])}; {pts(t['ic95'][1])}]",
                  f"Costo, secondi per passo: NorMuon {conf['costo']['normuon']['secondi_mediana']}, AdamW "
                  f"{conf['costo']['adamw']['secondi_mediana']}"]
    lines += ["", f"Decisione: {res['decisione']['esito']}"]
    return "\n".join(lines) + "\n"


def cmd_verifica_completezza(args) -> int:
    keys = carica_chiavi(args.chiave, args.chiave_pilota)
    res = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT), "run": str(args.run),
           "tentativo": esito_completato(args.run), "passi": {}}
    for step, packs in sorted(predizioni_per_passo(args.run).items()):
        out = {}
        for n, path in sorted(packs.items()):
            preds = leggi(path)
            out[n] = completezza(preds, ids(keys[n])) if n in keys else {"senza_chiave": True}
            if n == "pilota-sviluppo":
                derived, info = scambiate_da_coppie(keys[n], preds)
                out["pilota-sviluppo-scambiate-ricavate"] = {**completezza(derived, ids(keys["pilota-sviluppo-scambiate"])),
                                                              "ricavate": info}
        res["passi"][str(step)] = out
    if args.lettere:
        res["lettere"] = {"file": str(args.lettere), **completezza(leggi(args.lettere), ids(keys["lettere-sviluppo"]))}
    tutte = [c for o in res["passi"].values() for c in o.values() if not c.get("senza_chiave")]
    tutte += [res["lettere"]] if args.lettere else []
    res["complete"] = sum(bool(c.get("completa")) for c in tutte)
    res["controllate"] = len(tutte)
    res["esito"] = "conforme" if res["tentativo"]["valido"] and res["complete"] == len(tutte) else "non conforme"
    provenance.write_new_json(args.out, res)
    print(json.dumps({"tentativo": res["tentativo"]["scelto"], "controlli": res["tentativo"]["controlli"],
                      "complete": f"{res['complete']}/{len(tutte)}"}, ensure_ascii=False), flush=True)
    print(f"ESITO: {res['esito']} -> {args.out}", flush=True)
    return 0 if res["esito"] == "conforme" else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verifica-scambiate")
    v.add_argument("--run", type=Path, required=True)
    v.add_argument("--chiave-pilota", type=Path, required=True)
    v.add_argument("--chiave-scambiate", type=Path, required=True)
    v.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("verifica-completezza")
    c.add_argument("--run", type=Path, required=True)
    c.add_argument("--chiave", type=Path, required=True, help="data/f1/continuazione-1-chiave")
    c.add_argument("--chiave-pilota", type=Path, required=True)
    c.add_argument("--lettere", type=Path, help="predizioni sulle lettere da controllare insieme (base del collaudo)")
    c.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("punteggio")
    p.add_argument("--adamw", type=Path, required=True)
    p.add_argument("--normuon", type=Path, required=True)
    p.add_argument("--base-f1", type=Path, required=True, help="run 31949 (predizioni del passo 3080)")
    p.add_argument("--base-lettere", type=Path, required=True, help="predizioni del passo 3080 sulle lettere (collaudo)")
    p.add_argument("--chiave", type=Path, required=True, help="data/f1/continuazione-1-chiave")
    p.add_argument("--chiave-pilota", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("f1_continuazione_punteggio.py va eseguito in un job SLURM")
    if "riservato" in str(args.chiave_pilota / "sviluppo"):
        sys.exit("solo sviluppo")
    return {"verifica-scambiate": cmd_verifica_scambiate, "verifica-completezza": cmd_verifica_completezza,
            "punteggio": cmd_punteggio}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
