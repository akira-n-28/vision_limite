#!/usr/bin/env python3
"""Punteggio del primo run F1 (docs/SCHEDA_PILOTA_1.md §11), dopo l'inferenza, in un job CPU. Le chiavi si aprono solo
qui. Legge le predizioni del run (predizioni/<pacchetto>-passo-<passo>.jsonl):
- **f1-addestramento-campione, f1-sviluppo-campione, f1-sviluppo:** accuratezza per compito (Wilson), per capacità e per
  famiglia, e la media semplice dei compiti (limite_vl.f1_correttore);
- **pilota-sviluppo:** le metriche del pilota (pilota1_correttore.metriche_esecuzione): immagini e coppie controfattuali
  con entrambe le immagini corrette, per compito;
- **pilota-sviluppo-scambiate:** stessi ID e domande con l'immagine dell'altra variante della coppia. Si riportano tre
  cose:
  - accuratezza rispetto alla risposta della domanda originale;
  - quota di risposte uguali alla risposta dell'immagine mostrata;
  - differenza appaiata immagine corretta − immagine scambiata sugli stessi ID (Newcombe), per compito.
- **pilota-sviluppo-neutre:** accuratezza per immagine con l'immagine bianca (T2).
- **Confronto con il run 31912** sui tre compiti originali, con le predizioni del suo checkpoint finale sullo stesso
  pacchetto: coppie corrette per compito (differenza appaiata di Newcombe) e media dei compiti (MOVER).

`--run RUN --chiave F1K --chiave-pilota K --riferimento PRED_31912 --out DIR`. Scrive punteggi.json e TABELLA.md.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from limite_vl import f1_correttore, f1_mix, provenance  # noqa: E402
from limite_vl import pilota1_confronto as cf  # noqa: E402
from limite_vl import pilota1_correttore as pc  # noqa: E402

NOME = re.compile(r"^(?P<pacchetto>.+)-passo-(?P<passo>\d{6})\.jsonl$")
F1 = ("f1-addestramento-campione", "f1-sviluppo-campione", "f1-sviluppo")


def leggi(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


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
    for k in key:
        r = f1_correttore.valuta(k["compito"], texts.get(k["id"]), k["risposta"], k.get("opzioni"))
        by_task[k["compito"]].append(int(r["esito"] == "corretto"))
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
           "media_compiti": cf.media_quote([(v["corrette"], v["n"]) for v in tasks.values()])}
    if sottoinsieme and any(k.get("istanza_in_train") for k in key):
        sub = [k for k in key if not k.get("istanza_in_train")]
        out["geometria_nuova"] = {**punteggio_f1(sub, preds, sottoinsieme=False), "escluse": len(key) - len(sub)}
    return out


def punteggio_pilota(key_rows: list[dict], preds: list[dict]) -> dict:
    attesi = pc.attesi_da_chiave(key_rows, "sviluppo")
    m = pc.metriche_esecuzione(attesi, preds, "sviluppo")
    return {k: m[k] for k in ("id_attesi", "predizioni", "mancanti", "completa", "per_compito") if k in m} | {
        "_per_id": {it["id"]: it for it in m["per_id"]}}


def punteggio_scambiate(key_rows: list[dict], preds: list[dict], reale: dict | None) -> dict:
    texts, info = per_id_unici(preds, {k["id"] for k in key_rows})
    by_task = defaultdict(lambda: {"n": 0, "originale": 0, "immagine_mostrata": 0})
    corr_sw: dict[str, int] = {}
    for k in key_rows:
        t = k["compito"]
        a = pc.valuta(t, texts.get(k["id"]), k["risposta"])
        b = pc.valuta(t, texts.get(k["id"]), k["risposta_immagine_mostrata"])
        by_task[t]["n"] += 1
        by_task[t]["originale"] += a["esito"] == "corretto"
        by_task[t]["immagine_mostrata"] += b["esito"] == "corretto"
        corr_sw[k["id"]] = int(a["esito"] == "corretto")
    out = {**info, "per_compito": {}}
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


def confronto_31912(f1: dict, rif: dict) -> dict:
    """Coppie corrette per compito: F1 − 31912 sugli stessi ID (pilota1_correttore.metriche_esecuzione)."""
    per_task = {}
    for t in pc.TASKS:
        pairs = sorted({it["coppia"] for it in f1["_per_id"].values() if it["compito"] == t})

        def both(m):
            ok = defaultdict(int)
            for it in m["_per_id"].values():
                if it["compito"] == t:
                    ok[it["coppia"]] += it["esito"] == "corretto"
            return [int(ok[c] == 2) for c in pairs]
        d = cf.differenza_appaiata(both(f1), both(rif))
        per_task[t] = {k: d[k] for k in ("n", "quota_a", "quota_b", "differenza", "ic95", "mcnemar_p")}
    return {"per_compito": per_task, "media": cf.differenza_media(list(per_task.values())),
            "nota": "A = run F1, B = run 31912 (passo 675)"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--chiave", type=Path, required=True, help="chiavi dei pacchetti F1")
    ap.add_argument("--chiave-pilota", type=Path, required=True)
    ap.add_argument("--riferimento", type=Path, required=True, help="predizioni del run 31912 sullo sviluppo del pilota")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("f1_punteggio.py va eseguito in un job SLURM")
    if "riservato" in str(args.chiave_pilota / "sviluppo"):
        sys.exit("solo sviluppo")
    files = sorted((args.run / "predizioni").glob("*-passo-*.jsonl"))
    by_step: dict[int, dict[str, Path]] = defaultdict(dict)
    for f in files:
        m = NOME.match(f.name)
        if m:
            by_step[int(m["passo"])][m["pacchetto"]] = f
    keys = {n: leggi(args.chiave / n / "chiave.jsonl") for n in F1 + ("pilota-sviluppo-scambiate",)
            if (args.chiave / n / "chiave.jsonl").is_file()}
    pilot_key = leggi(args.chiave_pilota / "sviluppo" / "chiave.jsonl")
    rif = punteggio_pilota(pilot_key, leggi(args.riferimento))
    res = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT), "run": str(args.run),
           "riferimento_31912": {"file": str(args.riferimento), "sha256": provenance.sha256_file(args.riferimento),
                                 "per_compito": rif["per_compito"]},
           "passi": {}}
    for step in sorted(by_step):
        packs = by_step[step]
        out = {}
        reale = None
        if "pilota-sviluppo" in packs:
            reale = punteggio_pilota(pilot_key, leggi(packs["pilota-sviluppo"]))
            out["pilota-sviluppo"] = {k: v for k, v in reale.items() if k != "_per_id"}
            out["confronto_31912"] = confronto_31912(reale, rif)
        if "pilota-sviluppo-neutre" in packs:
            neu = punteggio_pilota(pilot_key, leggi(packs["pilota-sviluppo-neutre"]))
            out["pilota-sviluppo-neutre"] = {k: v for k, v in neu.items() if k != "_per_id"}
        if "pilota-sviluppo-scambiate" in packs:
            out["pilota-sviluppo-scambiate"] = punteggio_scambiate(keys["pilota-sviluppo-scambiate"],
                                                                   leggi(packs["pilota-sviluppo-scambiate"]), reale)
        for n in F1:
            if n in packs:
                out[n] = punteggio_f1(keys[n], leggi(packs[n]))
        out["file"] = {n: {"file": str(p), "sha256": provenance.sha256_file(p)} for n, p in packs.items()}
        res["passi"][str(step)] = out
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    provenance.write_new_json(args.out / "punteggi.json", res)
    (args.out / "TABELLA.md").write_text(tabella(res), encoding="utf-8")
    print(tabella(res), flush=True)
    return 0


def tabella(res: dict) -> str:
    pct = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    lines = ["# Primo run F1: accuratezza ai checkpoint", ""]
    caps = list(f1_mix.CAPACITA)
    lines += ["## Sviluppo F1 (campione o completo) per capacità", "",
              "| Passo | Pacchetto | " + " | ".join(caps) + " | Media dei compiti |",
              "| ---: | --- | " + " | ".join("---:" for _ in caps) + " | ---: |"]
    for step, out in res["passi"].items():
        for n in ("f1-addestramento-campione", "f1-sviluppo-campione", "f1-sviluppo"):
            for label, r in ((n, out.get(n)), (f"{n}, geometria nuova", (out.get(n) or {}).get("geometria_nuova"))):
                if r:
                    pc_ = r["per_capacita"]
                    lines.append(f"| {step} | {label} | " + " | ".join(pct(pc_[c]["quota"]) if c in pc_ else "–" for c in caps)
                                 + f" | {pct(r['media_compiti']['quota'])} |")
    lines += ["", "## Sviluppo del pilota: coppie con entrambe le immagini corrette (immagini corrette), confronto col 31912",
              "", "| Passo | quadrant | coords | intersections | F1 − 31912, media delle coppie [IC95] | corretta − scambiata (quadrant / coords / intersections) |",
              "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for step, out in res["passi"].items():
        if "pilota-sviluppo" not in out:
            continue
        p = out["pilota-sviluppo"]["per_compito"]
        cells = [f"{pct(p[t]['quota'])} ({pct(p[t]['accuratezza_immagini'])})" for t in pc.TASKS]
        m = out["confronto_31912"]["media"]
        sw = out.get("pilota-sviluppo-scambiate", {}).get("per_compito", {})
        swc = " / ".join(f"{100 * sw[t]['corretta_meno_scambiata']['differenza']:+.1f}" if t in sw and "corretta_meno_scambiata" in sw[t]
                         else "–" for t in pc.TASKS)
        lines.append(f"| {step} | " + " | ".join(cells) + f" | {100 * m['differenza']:+.1f} [{100 * m['ic95'][0]:+.1f}; "
                     f"{100 * m['ic95'][1]:+.1f}] | {swc} |")
    r = res["riferimento_31912"]["per_compito"]
    lines += ["", "Run 31912 (riferimento): " + ", ".join(f"{t} {pct(r[t]['quota'])} ({pct(r[t]['accuratezza_immagini'])})"
                                                          for t in pc.TASKS)]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
