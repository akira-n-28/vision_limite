#!/usr/bin/env python3
"""Tabella comparativa del pilota 1 sullo sviluppo, secondo il protocollo registrato il 2026-12-01 (docs/SCHEDA_PILOTA_1.md
§8): legge i punteggi di scripts/pilota1_punteggio.py e i registri dei run, senza rileggere predizioni o chiave.

Ingressi:
- `--punteggio NOME=FILE`, ripetuto: `<encoder>/reale` e `<encoder>/neutre` per ciascun encoder, `t0/maggioranza`,
  `t0/per_domanda`, `t1`;
- `--run ENCODER=CARTELLA`: la cartella del run (passi.jsonl, tentativi.jsonl, esito-*.json) per tempi e memoria;
- `--sacct FILE` facoltativo: righe `JobID|State|Elapsed` dei job dei run, per le ore GPU.

Uscite (in --out, cartella nuova): `confronto.json` con tutti i numeri e `TABELLA.md`:
1. per encoder e compito: coppie corrette su 150, quota con l'immagine reale e con l'immagine bianca (T2), differenza
   in punti con intervallo appaiato (Newcombe) e McNemar; accanto T0 e T1, per coppia e per immagine;
2. media dei tre compiti per encoder (metrica complessiva) con intervallo MOVER;
3. confronti appaiati fra encoder sulle stesse coppie: differenza per compito e sulla media, dall'encoder più costoso
   (ore GPU dei passi di training misurate) al meno costoso, e decisione col margine di 5 punti;
4. effetto dell'immagine per compito: reale contro T2, T1 e T0;
5. coppie segnalate di intersections (sottogruppo del punteggio), uscite vuote, troncate e non interpretabili;
6. costi: tempo dei passi di training, tempo dei tentativi, tempo di valutazione, memoria di picco, ore GPU.
Solo libreria standard; in un job CPU.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from limite_vl import pilota1_confronto as cf  # noqa: E402
from limite_vl import pilota1_correttore as corr  # noqa: E402
from limite_vl import provenance  # noqa: E402

TASKS = corr.TASKS
NOMI = {"quadrant": "quadranti", "coords": "coordinate", "intersections": "intersezioni"}
MARGINE = 0.05


def vettori(score: dict) -> dict[str, dict[str, int]]:
    """compito -> coppia -> 1 se entrambe le varianti sono corrette."""
    by_pair: dict[tuple[str, str], list[str]] = {}
    for it in score["per_id"]:
        by_pair.setdefault((it["compito"], it["coppia"]), []).append(it["esito"])
    out: dict[str, dict[str, int]] = {t: {} for t in TASKS}
    for (task, pair), esiti in by_pair.items():
        out[task][pair] = int(len(esiti) == 2 and all(e == "corretto" for e in esiti))
    return out


def allinea(a: dict[str, int], b: dict[str, int]) -> tuple[list[int], list[int]]:
    if set(a) != set(b):
        raise ValueError("coppie diverse fra due esecuzioni")
    keys = sorted(a)
    return [a[k] for k in keys], [b[k] for k in keys]


def confronto_appaiato(va: dict, vb: dict) -> dict:
    per_task = {t: cf.differenza_appaiata(*allinea(va[t], vb[t])) for t in TASKS}
    return {"per_compito": per_task, "media": cf.differenza_media(list(per_task.values()))}


def costi_run(run: Path, sacct: dict[str, str]) -> dict:
    steps = [json.loads(x) for x in (run / "passi.jsonl").read_text().splitlines() if x.strip()]
    attempts = [json.loads(x) for x in (run / "tentativi.jsonl").read_text().splitlines() if x.strip()]
    esiti = [json.loads(p.read_text()) for p in sorted(run.glob("esito-*.json"))]
    preds = [p for e in esiti for p in e.get("predizioni", []) if not p.get("gia_presenti")]
    jobs = sorted({str(e["job_id"]) for e in esiti})
    secs = [r["secondi"] for r in steps]
    out = {"passi": len(steps), "secondi_passi": round(sum(secs), 1),
           "secondi_passo_mediana": round(sorted(secs)[len(secs) // 2], 3) if secs else None,
           "memoria_picco_training_gib": round(max(r.get("memoria_picco_byte", 0) for r in steps) / 2**30, 2),
           "memoria_riservata_training_gib": round(max(r.get("memoria_riservata_picco_byte", 0) for r in steps) / 2**30, 2),
           "tentativi": sum(1 for a in attempts if a["evento"] == "inizio"),
           "secondi_addestramento_tentativi": round(sum(e.get("addestramento", {}).get("secondi", 0) for e in esiti), 1),
           "valutazione": [{"file": Path(p["file"]).name, "secondi": p.get("secondi"), "senza_eos": p.get("senza_eos"),
                            "memoria_picco_gib": round(p.get("memoria_picco_byte", 0) / 2**30, 2)} for p in preds],
           "secondi_valutazione": round(sum(p.get("secondi", 0) for p in preds), 1),
           "durata_script_s": round(sum(e.get("durata_s", 0) for e in esiti), 1), "job": jobs}
    elapsed = [sacct[j] for j in jobs if j in sacct]
    if elapsed and len(elapsed) == len(jobs):
        total = sum(_hms(x) for x in elapsed)
        out["sacct_elapsed_s"] = total
        out["ore_gpu"] = round(total / 3600, 3)
    return out


def _hms(text: str) -> int:
    days, _, rest = text.partition("-") if "-" in text else ("0", "", text)
    h, m, s = (int(x) for x in rest.split(":"))
    return int(days) * 86400 + h * 3600 + m * 60 + s


def leggi_sacct(path: Path | None) -> dict[str, str]:
    if not path:
        return {}
    out = {}
    for line in path.read_text().splitlines():
        parts = line.split("|")
        if len(parts) >= 3 and parts[0].isdigit():
            out[parts[0]] = parts[2]
    return out


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def pp(r: dict) -> str:
    lo, hi = r["ic95"]
    return f"{100 * r['differenza']:+.1f} [{100 * lo:+.1f}; {100 * hi:+.1f}]"


def tabella(scores: dict[str, dict], runs: dict[str, Path], sacct: dict[str, str], margine: float = MARGINE) -> dict:
    encoders = sorted({k.split("/")[0] for k in scores if k.endswith("/reale")})
    vec = {k: vettori(v) for k, v in scores.items()}
    out: dict = {"protocollo": {"metrica": "quota delle 150 coppie per compito con entrambe le risposte corrette",
                                "complessiva": "media semplice dei tre compiti", "margine": margine,
                                "intervalli": "Newcombe (metodo 10) per compito, MOVER per la media"},
                 "encoder": {}, "controlli": {}, "confronti": {}, "costi": {}}
    for name in ("t0/maggioranza", "t0/per_domanda", "t1"):
        if name in scores:
            pc = scores[name]["per_compito"]
            out["controlli"][name] = {t: {"coppie_corrette": pc[t]["coppie_corrette"], "quota_coppie": pc[t]["quota"],
                                          "accuratezza_immagini": pc[t]["accuratezza_immagini"]} for t in TASKS}
    for e in encoders:
        real, neut = scores[f"{e}/reale"], scores.get(f"{e}/neutre")
        rows = {}
        for t in TASKS:
            r = real["per_compito"][t]
            row = {"coppie_corrette": r["coppie_corrette"], "coppie": r["coppie_attese"], "quota": r["quota"],
                   "ic95": r["ic95"], "accuratezza_immagini": r["accuratezza_immagini"], "esiti": r["esiti"]}
            if neut:
                n = neut["per_compito"][t]
                row.update(quota_neutre=n["quota"], coppie_corrette_neutre=n["coppie_corrette"],
                           accuratezza_immagini_neutre=n["accuratezza_immagini"],
                           reale_meno_neutre=cf.differenza_appaiata(*allinea(vec[f"{e}/reale"][t], vec[f"{e}/neutre"][t])))
            for c in ("t1", "t0/maggioranza", "t0/per_domanda"):
                if c in vec:
                    row[f"reale_meno_{c.replace('/', '_')}"] = cf.differenza_appaiata(*allinea(vec[f"{e}/reale"][t], vec[c][t]))
            rows[t] = row
        mean = cf.media_quote([(real["per_compito"][t]["coppie_corrette"], real["per_compito"][t]["coppie_attese"])
                               for t in TASKS])
        out["encoder"][e] = {"per_compito": rows, "media": mean,
                             "segnalate": real.get("sottogruppi", {}).get("segnalate"),
                             "segnalate_neutre": (neut or {}).get("sottogruppi", {}).get("segnalate"),
                             "qualita_uscite": real.get("qualita_uscite"),
                             "qualita_uscite_neutre": (neut or {}).get("qualita_uscite")}
        if e in runs:
            out["costi"][e] = costi_run(runs[e], sacct)
    cost = {e: out["costi"].get(e, {}).get("secondi_passi") for e in encoders}
    for i, a in enumerate(encoders):
        for b in encoders[i + 1:]:
            hi, lo = (a, b) if (cost[a] or 0) >= (cost[b] or 0) else (b, a)
            res = confronto_appaiato(vec[f"{hi}/reale"], vec[f"{lo}/reale"])
            res["piu_costoso"], res["meno_costoso"] = hi, lo
            res["decisione"] = cf.decisione(res["media"], margine)
            out["confronti"][f"{hi} − {lo}"] = res
    return out


def markdown(res: dict) -> str:
    lines = ["# Pilota 1 — tabella comparativa sullo sviluppo", "",
             f"Metrica primaria: {res['protocollo']['metrica']}; complessiva: {res['protocollo']['complessiva']}. "
             f"Margine pratico {100 * res['protocollo']['margine']:.0f} punti. Intervalli al 95%: "
             f"{res['protocollo']['intervalli']}.", "",
             "## 1. Per encoder e compito (150 coppie)", "",
             "| Encoder | Compito | Coppie corrette | Reale % | Bianca (T2) % | Reale − T2, punti [IC95] | Immagini reali % |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for e, d in res["encoder"].items():
        for t in TASKS:
            r = d["per_compito"][t]
            diff = pp(r["reale_meno_neutre"]) if "reale_meno_neutre" in r else "—"
            lines.append(f"| {e} | {NOMI[t]} | {r['coppie_corrette']}/{r['coppie']} | {pct(r['quota'])} | "
                         f"{pct(r['quota_neutre']) if 'quota_neutre' in r else '—'} | {diff} | {pct(r['accuratezza_immagini'])} |")
    lines += ["", "**Controlli senza informazione visiva** (stesse 150 coppie per compito):", "",
              "| Controllo | Compito | Coppie corrette | Coppie % | Immagini % |", "| --- | --- | ---: | ---: | ---: |"]
    for c, d in res["controlli"].items():
        for t in TASKS:
            lines.append(f"| {c} | {NOMI[t]} | {d[t]['coppie_corrette']}/150 | {pct(d[t]['quota_coppie'])} | "
                         f"{pct(d[t]['accuratezza_immagini'])} |")
    lines += ["", "## 2. Media dei tre compiti (metrica complessiva)", "", "| Encoder | Media % [IC95] |", "| --- | ---: |"]
    for e, d in res["encoder"].items():
        m = d["media"]
        lines.append(f"| {e} | {pct(m['quota'])} [{pct(m['ic95'][0])}; {pct(m['ic95'][1])}] |")
    lines += ["", "## 3. Confronti appaiati fra encoder (più costoso − meno costoso)", "",
              "| Confronto | Quadranti | Coordinate | Intersezioni | Media [IC95] | Decisione (margine 5 punti) |",
              "| --- | ---: | ---: | ---: | ---: | --- |"]
    for k, r in res["confronti"].items():
        lines.append(f"| {k} | {pp(r['per_compito']['quadrant'])} | {pp(r['per_compito']['coords'])} | "
                     f"{pp(r['per_compito']['intersections'])} | {pp(r['media'])} | {r['decisione']} |")
    lines += ["", "## 4. Coppie segnalate di intersezioni e qualità delle uscite", "",
              "| Encoder | Segnalate, reale | Segnalate, bianca | Vuote (reale/bianca) | Troncate (reale/bianca) | Non interpretabili (reale/bianca) |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    def frac(g):
        return f"{g['coppie_corrette']}/{g['coppie']}" if g else "—"

    def tot(q, k):
        return str(sum(v[k] for v in q.values())) if q else "—"

    for e, d in res["encoder"].items():
        s = (d.get("segnalate") or {}).get("intersections")
        sn = (d.get("segnalate_neutre") or {}).get("intersections")
        q, qn = d.get("qualita_uscite"), d.get("qualita_uscite_neutre")
        lines.append(f"| {e} | {frac(s)} | {frac(sn)} | {tot(q, 'vuote')}/{tot(qn, 'vuote')} | "
                     f"{tot(q, 'troncate')}/{tot(qn, 'troncate')} | "
                     f"{tot(q, 'non_interpretabili')}/{tot(qn, 'non_interpretabili')} |")
    lines += ["", "## 5. Costi", "",
              "| Encoder | Passi | Training, s (passi) | Mediana s/passo | Valutazione, s | Picco allocato training, GiB | Picco riservato, GiB | Ore GPU (sacct) |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for e, c in res["costi"].items():
        lines.append(f"| {e} | {c['passi']} | {c['secondi_passi']} | {c['secondi_passo_mediana']} | {c['secondi_valutazione']} | "
                     f"{c['memoria_picco_training_gib']} | {c['memoria_riservata_training_gib']} | {c.get('ore_gpu', '—')} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--punteggio", action="append", required=True, help="NOME=FILE")
    ap.add_argument("--run", action="append", default=[], help="ENCODER=CARTELLA")
    ap.add_argument("--sacct", type=Path)
    ap.add_argument("--margine", type=float, default=MARGINE)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    scores = {k: json.loads(Path(v).read_text()) for k, v in (x.split("=", 1) for x in args.punteggio)}
    if any(s.get("insieme") != "sviluppo" for s in scores.values()):
        sys.exit("solo punteggi dello sviluppo: il riservato resta chiuso")
    runs = {k: Path(v) for k, v in (x.split("=", 1) for x in args.run)}
    res = tabella(scores, runs, leggi_sacct(args.sacct), args.margine)
    res["job_id"] = os.environ.get("SLURM_JOB_ID")
    res["codice"] = provenance.code_identity(ROOT)
    res["punteggi"] = {k: {"file": v, "sha256": provenance.sha256_file(v)} for k, v in (x.split("=", 1) for x in args.punteggio)}
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    provenance.write_new_json(args.out / "confronto.json", res)
    (args.out / "TABELLA.md").write_text(markdown(res), encoding="utf-8")
    print(markdown(res), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
