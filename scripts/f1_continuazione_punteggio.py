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

Sottocomandi:
- `verifica-scambiate --run R --chiave-pilota K --chiave-scambiate FILE --out FILE`;
- `punteggio --adamw RA --normuon RB --base-f1 R31949 --base-lettere FILE --chiave CK --chiave-pilota K --out DIR`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
from collections import defaultdict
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


# ---------------------------------------------------------------- immagini scambiate

def scambiate_da_coppie(chiave_pilota: list[dict], preds: list[dict]) -> tuple[list[dict], dict]:
    """Predizioni del pacchetto scambiato ricavate da quelle del pacchetto del pilota: per ogni ID il testo dell'altra
    variante della stessa coppia. Errore se una coppia ha domande diverse o manca una variante."""
    by = {(k["coppia"], k["variante"]): k for k in chiave_pilota}
    texts = {p["id"]: p for p in preds}
    out, diverse = [], []
    for k in chiave_pilota:
        o = by[(k["coppia"], "b" if k["variante"] == "a" else "a")]
        if o["domanda"] != k["domanda"]:
            diverse.append(k["coppia"])
            continue
        if o["id"] in texts:
            p = texts[o["id"]]
            out.append({"id": k["id"], **{f: p[f] for f in ("testo", "eos", "token_generati") if f in p}})
    if diverse:
        raise ValueError(f"coppie con domande diverse: {sorted(set(diverse))[:5]}")
    return out, {"id": len(chiave_pilota), "ricavate": len(out), "domande_uguali_nelle_coppie": len(chiave_pilota)}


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
    ids = {p["id"] for p in preds}
    corr = corrette_lettere(chiave, preds)
    pairs = coppie_corrette(chiave, corr)
    per = {}
    for t, d in pairs.items():
        imgs = [corr[k["id"]] for k in chiave if k["compito"] == t]
        per[t] = {"coppie": len(d), "coppie_corrette": sum(d.values()), "quota": sum(d.values()) / len(d),
                  "ic95": list(cf.wilson(sum(d.values()), len(d))), "accuratezza_immagini": sum(imgs) / len(imgs)}
    tot = sum(v["coppie_corrette"] for v in per.values())
    n = sum(v["coppie"] for v in per.values())
    return {"completa": ids >= {k["id"] for k in chiave}, "per_compito": per,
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
    steps = [r for r in leggi(run / "passi.jsonl") if r["passo"] >= ESCLUSI_TEMPI]
    mem = [r["memoria_picco_byte"] for r in steps if "memoria_picco_byte" in r]
    return {"passi": len(steps), "secondi_mediana": statistics.median(r["secondi"] for r in steps),
            "secondi_ottimizzatore_mediana": statistics.median(r["secondi_ottimizzatore"] for r in steps),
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


def valuta_run(run: Path, key_pilota, keys: dict, chiave_lettere) -> dict:
    out = {}
    for step, packs in sorted(predizioni_per_passo(run).items()):
        s = {"file": {n: {"file": str(p), "sha256": provenance.sha256_file(p)} for n, p in packs.items()}}
        if "pilota-sviluppo" in packs:
            real = leggi(packs["pilota-sviluppo"])
            s["_pilota"] = fp.punteggio_pilota(key_pilota, real)
            s["pilota-sviluppo"] = {k: v for k, v in s["_pilota"].items() if k != "_per_id"}
            derived, info = scambiate_da_coppie(key_pilota, real)
            s["pilota-sviluppo-scambiate-ricavate"] = {**fp.punteggio_scambiate(keys["pilota-sviluppo-scambiate"], derived,
                                                                                 s["_pilota"]), "ricavate": info}
        for n in ("f1-addestramento-campione", "f1-sviluppo-campione", "f1-sviluppo"):
            if n in packs:
                preds = leggi(packs[n])
                s[n] = fp.punteggio_f1(keys[n], preds)
                if n == "f1-sviluppo":
                    s["_scene_f1"] = scene_f1(keys[n], preds)
        if "lettere-sviluppo" in packs:
            s["lettere-sviluppo"] = punteggio_lettere(chiave_lettere, leggi(packs["lettere-sviluppo"]))
        out[step] = s
    return out


def pubblico(x):
    if isinstance(x, dict):
        return {str(k): pubblico(v) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, list):
        return [pubblico(v) for v in x]
    return x


def cmd_punteggio(args) -> int:
    key_pilota = leggi(args.chiave_pilota / "sviluppo" / "chiave.jsonl")
    keys = {n: leggi(args.chiave / n / "chiave.jsonl") for n in (
        "f1-addestramento-campione", "f1-sviluppo-campione", "f1-sviluppo", "pilota-sviluppo-scambiate")}
    chiave_lettere = leggi(args.chiave / "lettere-sviluppo" / "chiave.jsonl")
    runs = {"adamw": valuta_run(args.adamw, key_pilota, keys, chiave_lettere),
            "normuon": valuta_run(args.normuon, key_pilota, keys, chiave_lettere)}
    base = {}
    bp = predizioni_per_passo(args.base_f1).get(PASSO_BASE, {})
    if "pilota-sviluppo" in bp:
        base["_pilota"] = fp.punteggio_pilota(key_pilota, leggi(bp["pilota-sviluppo"]))
        base["pilota-sviluppo"] = {k: v for k, v in base["_pilota"].items() if k != "_per_id"}
    if "f1-sviluppo" in bp:
        preds = leggi(bp["f1-sviluppo"])
        base["f1-sviluppo"] = fp.punteggio_f1(keys["f1-sviluppo"], preds)
        base["_scene_f1"] = scene_f1(keys["f1-sviluppo"], preds)
    base["lettere-sviluppo"] = punteggio_lettere(chiave_lettere, leggi(args.base_lettere))
    esiti = {r: json.loads(next(iter(sorted(p.glob("esito-*.json")))).read_text()) if list(p.glob("esito-*.json")) else {}
             for r, p in (("adamw", args.adamw), ("normuon", args.normuon))}
    fin = {r: runs[r].get(PASSO_FINALE, {}) for r in runs}
    validi = (all(e.get("esito") == "conforme" for e in esiti.values())
              and all(f.get("pilota-sviluppo", {}).get("completa") and "f1-sviluppo" in f
                      and f.get("lettere-sviluppo", {}).get("completa") for f in fin.values()))
    res = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT), "criterio": CRITERIO,
           "run": {"adamw": str(args.adamw), "normuon": str(args.normuon)}, "validi": validi, "passi": pubblico(runs),
           "base_3080": pubblico(base)}
    if validi:
        A, B = fin["adamw"], fin["normuon"]
        primario = appaiato(coppie_pilota(B["_pilota"]), coppie_pilota(A["_pilota"]))
        tenuta = appaiato(B["_scene_f1"], A["_scene_f1"])
        costi = {"adamw": costo(args.adamw), "normuon": costo(args.normuon)}
        res["confronti_passo_500"] = {
            "primario_normuon_meno_adamw": primario, "tenuta_normuon_meno_adamw": {"media": tenuta["media"]},
            "lettere_normuon_meno_adamw": appaiato(B["lettere-sviluppo"]["_coppie"], A["lettere-sviluppo"]["_coppie"]),
            "costo": costi,
            **{f"{r}_meno_3080": {"pilota": appaiato(coppie_pilota(fin[r]["_pilota"]), coppie_pilota(base["_pilota"])),
                                  "tenuta": {"media": appaiato(fin[r]["_scene_f1"], base["_scene_f1"])["media"]},
                                  "lettere": appaiato(fin[r]["lettere-sviluppo"]["_coppie"],
                                                      base["lettere-sviluppo"]["_coppie"])}
               for r in ("adamw", "normuon") if "_pilota" in base and "_scene_f1" in base}}
        res["decisione"] = decisione(primario["media"], tenuta["media"], costi, validi)
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    provenance.write_new_json(args.out / "punteggi.json", res)
    print(json.dumps(res.get("decisione", {"esito": "nessuna decisione: run o valutazioni non conformi"}), ensure_ascii=False),
          flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verifica-scambiate")
    v.add_argument("--run", type=Path, required=True)
    v.add_argument("--chiave-pilota", type=Path, required=True)
    v.add_argument("--chiave-scambiate", type=Path, required=True)
    v.add_argument("--out", type=Path, required=True)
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
    return cmd_verifica_scambiate(args) if args.cmd == "verifica-scambiate" else cmd_punteggio(args)


if __name__ == "__main__":
    sys.exit(main())
