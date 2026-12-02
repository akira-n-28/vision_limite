#!/usr/bin/env python3
"""Punteggio del confronto F1 da zero, AdamW contro NorMuon (docs/SCHEDA_PILOTA_1.md §14), dopo i due run, in un job
CPU. Le chiavi si aprono solo qui; il riservato non si apre.

**Criterio di scelta** (`CRITERIO`, registrato prima dei due run, sul modello della continuazione §12.5):
- primario: media sui tre compiti del pilota (quadrant, coords, intersections) della quota di coppie con entrambe le
  immagini corrette sullo sviluppo del pilota (150 coppie per compito) a fine F1; NorMuon − AdamW con l'intervallo
  MOVER dalle differenze appaiate di Newcombe per compito;
- tenuta: media dei 31 compiti v4 sullo sviluppo F1 completo (2.608 scene) a fine F1; il limite inferiore dell'IC95 di
  NorMuon − AdamW deve stare sopra −MARGINE_TENUTA;
- costo: rapporto NorMuon/AdamW delle mediane dei secondi per passo misurate a blocchi alternati sulla stessa GPU nel
  job di calibrazione (scripts/f1_zero_calibrazione.py), al più RAPPORTO_COSTO;
- regola: NorMuon se il primario è almeno MARGINE punti con IC95 sopra 0 e tenuta e costo passano; AdamW se il
  primario è al più −MARGINE con IC95 sotto 0, o se NorMuon non passa tenuta o costo; altrimenti nessun vincitore
  chiaro e si resta su AdamW;
- descrittivi, senza peso nella regola: lettura al passo PASSO_LETTURA (e 2.000), compiti uno per uno, coppie delle
  lettere, elenco delle etichette (sequenza esatta, insieme esatto, lettere trovate e in più; coppie delle lettere con
  entrambe le sequenze esatte), immagini scambiate, tempi dei run (GPU forse diverse), run 31949 al passo 3080 come
  contesto (solo mix ampio).
Un solo seme per ramo: gli intervalli riguardano questi due modelli rispetto al campione di elementi di sviluppo.

**Validità:** tentativo completato e coerente per ogni run, ID completi in tutti i pacchetti prescritti dalla config,
config uguali salvo l'ottimizzatore, stessa sequenza di scene, stesso passo finale uguale ai passi registrati nel
manifest dei dati, pesi iniziali verificati al passo 0 in entrambi i run con lo stesso sha256, calibrazione conforme
col learning rate di NorMuon uguale a quello della config.

`punteggio --adamw RA --normuon RB --dati Z --chiave ZK --chiave-pilota K --calibrazione FILE [--base-f1 R31949] --out DIR`
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import f1_continuazione_punteggio as fcp  # noqa: E402
from limite_vl import elenco, provenance  # noqa: E402
from limite_vl import pilota1_confronto as cf  # noqa: E402

MARGINE, MARGINE_TENUTA, RAPPORTO_COSTO = 0.05, 0.03, 1.10
PASSO_LETTURA, PASSO_BASE = 500, 3080
CRITERIO = {
    "primario": "media dei tre compiti del pilota della quota di coppie corrette sullo sviluppo a fine F1, "
                "NorMuon − AdamW, IC95 MOVER da Newcombe appaiato",
    "margine": MARGINE, "tenuta": "media dei 31 compiti v4 sullo sviluppo F1 completo a fine F1, limite inferiore "
                                  "dell'IC95 di NorMuon − AdamW sopra −margine_tenuta",
    "margine_tenuta": MARGINE_TENUTA,
    "costo": "rapporto NorMuon/AdamW delle mediane dei secondi per passo a blocchi alternati sulla stessa GPU "
             "(job di calibrazione) ≤ rapporto_costo",
    "rapporto_costo": RAPPORTO_COSTO,
    "regola": ["NorMuon: primario ≥ margine con IC95 > 0, tenuta e costo superati",
               "AdamW: primario ≤ −margine con IC95 < 0, oppure NorMuon non supera tenuta o costo",
               "altrimenti nessun vincitore chiaro: si resta su AdamW"],
    "lettura_intermedia": f"passo {PASSO_LETTURA}, descrittiva",
}
PACCHETTI_CHIAVE = fcp.PACCHETTI_CHIAVE + ("elenco-sviluppo",)
leggi = fcp.leggi


def carica_chiavi(chiave: Path, chiave_pilota: Path) -> dict[str, list[dict]]:
    keys = {n: leggi(chiave / n / "chiave.jsonl") for n in PACCHETTI_CHIAVE}
    keys["pilota-sviluppo"] = leggi(chiave_pilota / "sviluppo" / "chiave.jsonl")
    keys["pilota-sviluppo-neutre"] = keys["pilota-sviluppo"]
    return keys


# ---------------------------------------------------------------- elenco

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


def valuta_pacchetti(packs: dict[str, Path], keys: dict[str, list[dict]]) -> dict:
    s = fcp.valuta_pacchetti({n: p for n, p in packs.items() if n != "elenco-sviluppo"}, keys)
    if "elenco-sviluppo" in packs:
        path = packs["elenco-sviluppo"]
        s["file"]["elenco-sviluppo"] = {"file": str(path), "sha256": provenance.sha256_file(path)}
        preds = leggi(path)
        comp = fcp.completezza(preds, fcp.ids(keys["elenco-sviluppo"]))
        s["completezza"]["elenco-sviluppo"] = comp
        if comp["completa"]:
            s["elenco-sviluppo"] = punteggio_elenco(keys["elenco-sviluppo"], preds)
        else:
            s["incompleti"].append("elenco-sviluppo")
    return s


def valuta_run(run: Path, keys: dict[str, list[dict]]) -> dict[int, dict]:
    return {step: valuta_pacchetti(packs, keys) for step, packs in sorted(fcp.predizioni_per_passo(run).items())}


# ---------------------------------------------------------------- decisione

def decisione(primario: dict, tenuta: dict, rapporto_costo: float, validi: bool) -> dict:
    d, (lo, hi) = primario["differenza"], primario["ic95"]
    ten_ok = tenuta["ic95"][0] > -MARGINE_TENUTA
    cost_ok = rapporto_costo <= RAPPORTO_COSTO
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
            "tenuta_ic95": tenuta["ic95"], "rapporto_costo": rapporto_costo, "costo_superato": cost_ok, "criterio": CRITERIO}


def confronto(B: dict, A: dict) -> dict:
    """B − A sui pacchetti presenti in entrambi i passi."""
    out = {}
    if "_pilota" in A and "_pilota" in B:
        out["pilota"] = fcp.appaiato(fcp.coppie_pilota(B["_pilota"]), fcp.coppie_pilota(A["_pilota"]))
    if "_scene_f1" in A and "_scene_f1" in B:
        out["tenuta"] = {"media": fcp.appaiato(B["_scene_f1"], A["_scene_f1"])["media"]}
    if "lettere-sviluppo" in A and "lettere-sviluppo" in B:
        out["lettere"] = fcp.appaiato(B["lettere-sviluppo"]["_coppie"], A["lettere-sviluppo"]["_coppie"])
    if "elenco-sviluppo" in A and "elenco-sviluppo" in B:
        ua, ub = A["elenco-sviluppo"]["_unita"], B["elenco-sviluppo"]["_unita"]
        out["elenco"] = {k: fcp.appaiato(ub[k], ua[k]) for k in ("sequenza", "insieme", "coppie")}
    return out


def controlli_validita(paths: dict[str, Path], runs: dict, dati_dir: Path, calib: dict) -> tuple[dict, dict]:
    tentativi = {r: fcp.esito_completato(q) for r, q in paths.items()}
    attesi = {r: fcp.pacchetti_attesi(q, (tentativi[r]["scelto"] or {}).get("passi_totali")) for r, q in paths.items()}
    manca = {r: fcp.mancanze(attesi[r], runs[r]) for r in paths}
    cfg = {r: json.loads((q / "config.json").read_text(encoding="utf-8")) for r, q in paths.items()}
    diverse = sorted(k for k in set(cfg["adamw"]) | set(cfg["normuon"]) if cfg["adamw"].get(k) != cfg["normuon"].get(k))
    esiti = {r: fcp.esito_scelto(q, tentativi[r]) for r, q in paths.items()}
    add = {r: e.get("addestramento") or {} for r, e in esiti.items()}
    seq = {r: (a.get("consumati") or {}).get("sha256_sequenza") for r, a in add.items()}
    finale = {r: (tentativi[r]["scelto"] or {}).get("passi_totali") for r in paths}
    passi_dati = json.loads((dati_dir / "manifest.json").read_text(encoding="utf-8"))["ordine"]["passi"]
    first = {r: next((t for t in tentativi[r]["tentativi_con_esito"] if t["passo_iniziale"] == 0), None) for r in paths}
    init_ok = {}
    for r, q in paths.items():
        e0 = json.loads((q / first[r]["file"]).read_text(encoding="utf-8")) if first[r] else {}
        init_ok[r] = (e0.get("addestramento") or {}).get("inizializzazione_verificata") is True
    nm_lr = ((cfg["normuon"].get("ottimizzatore") or {}).get("normuon") or {}).get("lr")
    controlli = {"tentativo_completato_adamw": tentativi["adamw"]["valido"],
                 "tentativo_completato_normuon": tentativi["normuon"]["valido"],
                 "valutazioni_complete_adamw": not manca["adamw"], "valutazioni_complete_normuon": not manca["normuon"],
                 "config_uguali_salvo_ottimizzatore": diverse == ["ottimizzatore"],
                 "stessa_sequenza_di_scene": bool(seq["adamw"]) and seq["adamw"] == seq["normuon"],
                 "stesso_passo_finale_dei_dati": finale["adamw"] == finale["normuon"] == passi_dati,
                 "pesi_iniziali_verificati_al_passo_0": all(init_ok.values())
                                                        and cfg["adamw"]["inizializzazione"] == cfg["normuon"]["inizializzazione"],
                 "calibrazione_conforme_e_lr_uguale": calib.get("esito") == "conforme"
                                                      and (calib.get("proposta") or {}).get("normuon_lr") == nm_lr}
    info = {"tentativi": tentativi, "pacchetti_attesi": {r: {str(k): v for k, v in a.items()} for r, a in attesi.items()},
            "mancanze": manca, "config_diverse": diverse, "sequenze": seq, "passi_finali": finale, "passi_dati": passi_dati,
            "inizializzazione_verificata": init_ok}
    return controlli, info


def cmd_punteggio(args) -> int:
    keys = carica_chiavi(args.chiave, args.chiave_pilota)
    paths = {"adamw": args.adamw, "normuon": args.normuon}
    runs = {r: valuta_run(q, keys) for r, q in paths.items()}
    calib = json.loads(args.calibrazione.read_text(encoding="utf-8"))
    controlli, info = controlli_validita(paths, runs, args.dati, calib)
    validi = all(controlli.values())
    res = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT), "criterio": CRITERIO,
           "run": {r: str(q) for r, q in paths.items()}, "controlli": controlli, "validi": validi, **info,
           "calibrazione": {"file": str(args.calibrazione), "sha256": provenance.sha256_file(args.calibrazione),
                            "proposta": calib.get("proposta"), "costo": calib.get("costo"), "regola": calib.get("regola")},
           "passi": fcp.pubblico(runs), "tempi_dei_run": {r: fcp.costo(q) for r, q in paths.items()}}
    finale = info["passi_dati"]
    if validi:
        A, B = runs["adamw"][finale], runs["normuon"][finale]
        conf = confronto(B, A)
        res["confronti_fine_normuon_meno_adamw"] = fcp.pubblico(conf)
        lettura = {}
        for step in sorted(set(runs["adamw"]) & set(runs["normuon"])):
            if step != finale:
                lettura[str(step)] = fcp.pubblico(confronto(runs["normuon"][step], runs["adamw"][step]))
        res["letture_intermedie_normuon_meno_adamw"] = lettura
        res["decisione"] = decisione(conf["pilota"]["media"], conf["tenuta"]["media"],
                                     calib["costo"]["rapporto_normuon_su_adamw"], validi)
    else:
        res["decisione"] = {"esito": "nessuna decisione: run o valutazioni non conformi",
                            "controlli_falliti": sorted(k for k, v in controlli.items() if not v)}
    if args.base_f1:
        bp = fcp.predizioni_per_passo(args.base_f1).get(PASSO_BASE, {})
        base = valuta_pacchetti({n: bp[n] for n in ("pilota-sviluppo", "f1-sviluppo") if n in bp}, keys)
        res["contesto_31949_passo_3080"] = fcp.pubblico(base)
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    provenance.write_new_json(args.out / "punteggi.json", res)
    (args.out / "TABELLA.md").write_text(tabella(res), encoding="utf-8")
    print(tabella(res), flush=True)
    return 0 if validi else 1


def tabella(res: dict) -> str:
    pct = lambda x: "–" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    pts = lambda x: f"{100 * x:+.1f}"  # noqa: E731
    lines = ["# Confronto F1 da zero: AdamW contro NorMuon", "", f"Controlli: {res['controlli']}", "",
             "| Ramo | Passo | quadrant | coords | intersections | sviluppo v4 | lettere (coppie) | elenco, sequenza | elenco, lettere trovate |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    rows = [(r, step, out) for r in ("normuon", "adamw") for step, out in sorted(res["passi"].get(r, {}).items(), key=lambda x: int(x[0]))]
    if "contesto_31949_passo_3080" in res:
        rows.append(("31949 (solo mix ampio)", "3080", res["contesto_31949_passo_3080"]))
    for r, step, out in rows:
        pil = (out.get("pilota-sviluppo") or {}).get("per_compito", {})
        f1 = out.get("f1-sviluppo") or out.get("f1-sviluppo-campione") or {}
        le = (out.get("lettere-sviluppo") or {}).get("totale", {})
        el = (out.get("elenco-sviluppo") or {}).get("totale", {})
        cells = [pct(pil[t]["quota"]) if t in pil else "–" for t in ("quadrant", "coords", "intersections")]
        lines.append(f"| {r} | {step} | " + " | ".join(cells) + f" | {pct((f1.get('media_compiti') or {}).get('quota'))} | "
                     + (f"{le.get('coppie_corrette')}/{le.get('coppie')}" if le else "–") + " | "
                     + (f"{el['sequenza_esatta']}/{el['immagini']}" if el else "–") + " | "
                     + (pct(el.get("richiamo_lettere")) if el else "–") + " |")
    conf = res.get("confronti_fine_normuon_meno_adamw")
    if conf:
        m, t = conf["pilota"]["media"], conf["tenuta"]["media"]
        lines += ["", f"Primario NorMuon − AdamW: {pts(m['differenza'])} punti [{pts(m['ic95'][0])}; {pts(m['ic95'][1])}]",
                  f"Tenuta NorMuon − AdamW: {pts(t['differenza'])} punti [{pts(t['ic95'][0])}; {pts(t['ic95'][1])}]",
                  f"Costo (calibrazione, stessa GPU): rapporto {res['calibrazione']['costo']['rapporto_normuon_su_adamw']:.3f}"]
    lines += ["", f"Decisione: {res['decisione']['esito']}"]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("punteggio")
    p.add_argument("--adamw", type=Path, required=True)
    p.add_argument("--normuon", type=Path, required=True)
    p.add_argument("--dati", type=Path, required=True, help="data/f1/zero-1 (passi registrati)")
    p.add_argument("--chiave", type=Path, required=True, help="data/f1/zero-1-chiave")
    p.add_argument("--chiave-pilota", type=Path, required=True)
    p.add_argument("--calibrazione", type=Path, required=True, help="calibrazione.json del job di calibrazione")
    p.add_argument("--base-f1", type=Path, help="run 31949, contesto al passo 3080")
    p.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("f1_zero_punteggio.py va eseguito in un job SLURM")
    if "riservato" in str(args.chiave_pilota / "sviluppo"):
        sys.exit("solo sviluppo")
    return cmd_punteggio(args)


if __name__ == "__main__":
    sys.exit(main())
