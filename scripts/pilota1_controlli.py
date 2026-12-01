#!/usr/bin/env python3
"""Controlli senza informazione visiva del pilota 1 sullo sviluppo e verifica del comando `predici` (docs/SCHEDA_PILOTA_1.md
§§7.3, 10). Le predizioni hanno l'ID opaco degli ingressi; il punteggio si calcola dopo con scripts/pilota1_punteggio.py.

Sottocomandi:
- `t0 --insiemi D --out DIR` (CPU, libreria standard). Prior delle risposte ricavati dalle sole scene di addestramento
  (`pilota1_dati.scene_addestramento`, filtro prima di ogni altro campo):
  - `maggioranza`: per compito la risposta più frequente nell'addestramento;
  - `per_domanda`: per domanda esatta (cioè per lettera del punto in quadrant e coords) la risposta più frequente
    nell'addestramento, con la maggioranza del compito se la domanda non vi compare;
  - `uniforme`: atteso analitico, 1/K per immagine e 1/K² per coppia, con K risposte distinte dell'addestramento.
  Il compito di un ingresso si riconosce dalla domanda, che è ciò che vede il modello. Scrive predizioni-t0-maggioranza.jsonl,
  predizioni-t0-per_domanda.jsonl e prior.json. Un predittore che dipende solo dalla domanda dà la stessa risposta alle
  due varianti di una coppia: la sua accuratezza di coppia è 0 per costruzione.
- `t1 --insiemi D --out DIR` (GPU). Sola domanda a Violetto congelato in bf16, senza immagine e senza encoder: lo stesso
  prompt dei run col prefill del contratto `f1-prefill-vuoto`, greedy, batch 1, al più 32 token. Una sola inferenza per
  domanda distinta, assegnata poi a tutti gli ID con quella domanda. Scrive predizioni-t1.jsonl e t1.json.
- `scegli-id --chiave K --coppie-per-compito 2 --out FILE` (CPU): le prime coppie per nome di ciascun compito, per la
  verifica di `predici` (l'elenco degli ID dice quali immagini dare al modello; il modello non vede la chiave).
- `verifica-predizioni --chiave K --predizioni P --id FILE --out J` (CPU): gli ID previsti sono tutti arrivati una
  volta, il correttore li valuta (esito, motivo, testo), nessun ID estraneo.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from limite_vl import pilota1_correttore as corr  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402
from limite_vl import provenance  # noqa: E402

INGRESSI = "valutazione/sviluppo/ingressi.jsonl"
DOMANDE = {"quadrant": re.compile(r"^In which quadrant is point \w+\?$"),
           "coords": re.compile(r"^What are the coordinates of point \w+\?$"),
           "intersections": re.compile(r"^How many times do the graphs of \w+ and \w+ intersect in the figure\?$")}


def compito_da_domanda(domanda: str) -> str:
    found = [t for t, rx in DOMANDE.items() if rx.match(domanda)]
    if len(found) != 1:
        raise ValueError(f"domanda non riconosciuta: {domanda!r}")
    return found[0]


def piu_frequente(counter: Counter) -> str:
    """Risposta più frequente; a parità, la prima in ordine alfabetico (deterministico)."""
    top = max(counter.values())
    return sorted(k for k, v in counter.items() if v == top)[0]


def prior(scenes: list[dict]) -> dict:
    by_task: dict[str, Counter] = {t: Counter() for t in dati.TASKS}
    by_q: dict[str, Counter] = {}
    for s in scenes:
        by_task[s["compito"]][s["risposta"]] += 1
        by_q.setdefault(s["domanda"], Counter())[s["risposta"]] += 1
    out = {"scene": len(scenes), "per_compito": {}, "per_domanda": {}}
    for t, c in by_task.items():
        k = len(c)
        out["per_compito"][t] = {"maggioranza": piu_frequente(c), "frequenza_maggioranza": c[piu_frequente(c)] / sum(c.values()),
                                 "risposte_distinte": k, "uniforme_immagine": 1 / k, "uniforme_coppia": 1 / k ** 2,
                                 "distribuzione": dict(c.most_common())}
    for q, c in by_q.items():
        out["per_domanda"][q] = {"risposta": piu_frequente(c), "scene": sum(c.values())}
    return out


def predizioni_t0(righe: list[dict], pr: dict) -> dict[str, list[dict]]:
    out = {"maggioranza": [], "per_domanda": []}
    for r in righe:
        task = compito_da_domanda(r["domanda"])
        major = pr["per_compito"][task]["maggioranza"]
        out["maggioranza"].append({"id": r["id"], "testo": major})
        out["per_domanda"].append({"id": r["id"], "testo": pr["per_domanda"].get(r["domanda"], {}).get("risposta", major)})
    return out


def cmd_t0(args) -> int:
    scenes, counts = dati.scene_addestramento(args.insiemi / "coppie.jsonl")
    righe = dati.ingressi_valutazione(args.insiemi / INGRESSI)
    pr = prior(scenes)
    preds = predizioni_t0(righe, pr)
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    for name, rows in preds.items():
        dati.scrivi_predizioni(args.out / f"predizioni-t0-{name}.jsonl", rows)
    seen = Counter(r["domanda"] in pr["per_domanda"] for r in righe)
    provenance.write_new_json(args.out / "prior.json", {
        "job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT), "dati": counts,
        "ingressi": {"righe": len(righe), "domande_viste_nell_addestramento": seen[True], "domande_nuove": seen[False]},
        "prior": pr, "file": {"coppie.jsonl": provenance.sha256_file(args.insiemi / "coppie.jsonl"),
                              INGRESSI: provenance.sha256_file(args.insiemi / INGRESSI)}})
    print(f"T0: {len(righe)} ingressi, domande viste nell'addestramento {seen[True]}, nuove {seen[False]}; "
          f"maggioranze {{{', '.join(f'{t}: {v['maggioranza']}' for t, v in pr['per_compito'].items())}}}", flush=True)
    return 0


def genera_testo(model, processor, domanda: str, contratto: str, max_new: int, device) -> dict:
    """Sola domanda, batch 1, greedy: token fino a EOS escluso, testo, arresto."""
    import torch

    from limite_vl.processing import EOS_ID

    ex = processor.encode([{"role": "user", "content": [{"type": "text", "text": domanda}]}], [],
                          add_generation_prompt=True, prefill=dati.CONTRATTI[contratto])
    ids = torch.tensor([ex.input_ids.tolist()], device=device)
    with torch.no_grad():
        out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new, do_sample=False,
                             use_cache=True, pad_token_id=EOS_ID)
    row = out[0, ids.shape[1]:].tolist()
    eos = EOS_ID in row
    toks = row[: row.index(EOS_ID)] if eos else row
    return {"testo": processor.tokenizer.decode(toks, skip_special_tokens=False), "eos": eos, "token_generati": len(toks),
            "token_prompt": int(ids.shape[1])}


def cmd_t1(args) -> int:
    import torch

    import pilota1_minibatch as mb
    from limite_vl import limite_code
    from limite_vl.processing import LimiteVLProcessor

    if not torch.cuda.is_available():
        sys.exit("CUDA non disponibile")
    device = torch.device("cuda", 0)
    righe = dati.ingressi_valutazione(args.insiemi / INGRESSI)
    domande = sorted({r["domanda"] for r in righe})
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    t0 = time.time()
    processor = LimiteVLProcessor.from_pretrained(str(mb.VIOLETTO))
    modeling = limite_code.load()
    model = modeling.LimiteForCausalLM.from_pretrained(str(mb.VIOLETTO), local_files_only=True, dtype=torch.bfloat16,
                                                       attn_implementation="sdpa").to(device).eval()
    load_s = time.time() - t0
    per_q = {}
    t1 = time.time()
    for q in domande:
        per_q[q] = genera_testo(model, processor, q, args.contratto, args.max_nuovi_token, device)
    gen_s = time.time() - t1
    preds = [{"id": r["id"], **{k: per_q[r["domanda"]][k] for k in ("testo", "eos", "token_generati")}} for r in righe]
    dati.scrivi_predizioni(args.out / "predizioni-t1.jsonl", preds)
    provenance.write_new_json(args.out / "t1.json", {
        "job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT),
        "modello": {"violetto": str(mb.VIOLETTO), "dtype": "bfloat16", "attenzione": "sdpa", "encoder": None},
        "contratto": args.contratto, "max_nuovi_token": args.max_nuovi_token, "batch": 1, "greedy": True,
        "ingressi": len(righe), "domande_distinte": len(domande), "caricamento_s": round(load_s, 1),
        "generazione_s": round(gen_s, 2), "per_domanda": per_q,
        "per_compito": {t: sum(1 for q in domande if compito_da_domanda(q) == t) for t in dati.TASKS}})
    print(f"T1: {len(domande)} domande distinte per {len(righe)} ingressi, {gen_s:.1f} s -> {args.out}", flush=True)
    return 0


def cmd_scegli(args) -> int:
    key = dati.leggi_jsonl(args.chiave)
    chosen = []
    for task in dati.TASKS:
        pairs = sorted({k["coppia"] for k in key if k["compito"] == task})[: args.coppie_per_compito]
        chosen += sorted((k["coppia"], k["variante"], k["id"]) for k in key if k["coppia"] in pairs)
    provenance.refuse_existing(args.out)
    args.out.write_text("".join(f"{i}\n" for _, _, i in chosen))
    print(f"{len(chosen)} ID ({args.coppie_per_compito} coppie per compito) -> {args.out}", flush=True)
    return 0


def cmd_verifica(args) -> int:
    key = {k["id"]: k for k in dati.leggi_jsonl(args.chiave)}
    want = [x for x in args.id.read_text().split() if x]
    preds = dati.leggi_jsonl(args.predizioni)
    ids = [p["id"] for p in preds]
    rows = []
    for p in preds:
        k = key.get(p["id"])
        r = corr.valuta(k["compito"], p["testo"], k["risposta"]) if k else None
        rows.append({"id": p["id"], "compito": k and k["compito"], "variante": k and k["variante"], "coppia": k and k["coppia"],
                     "testo": p["testo"], "eos": p.get("eos"), "token_generati": p.get("token_generati"),
                     "esito": r and r["esito"], "motivo": r and r["motivo"], "estratta": r and r["estratta"]})
    checks = {"tutti_gli_id_arrivati_una_volta": sorted(ids) == sorted(want) and len(set(ids)) == len(ids),
              "nessun_id_estraneo": set(ids) <= set(key), "correttore_su_ogni_predizione": all(r["esito"] for r in rows)}
    result = {"job_id": os.environ.get("SLURM_JOB_ID"), "predizioni": str(args.predizioni), "id_attesi": len(want),
              "controlli": checks, "esito": "conforme" if all(checks.values()) else "non conforme",
              "esiti": dict(Counter(r["esito"] for r in rows)), "per_id": rows}
    provenance.write_new_json(args.out, result)
    for r in rows:
        print(f"{r['id']} {r['compito']}/{r['variante']}: {r['esito']} ({r['motivo']}) {r['testo']!r}", flush=True)
    print(f"ESITO: {result['esito']} {checks} -> {args.out}", flush=True)
    return 0 if result["esito"] == "conforme" else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("t0")
    a.add_argument("--insiemi", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("t1")
    b.add_argument("--insiemi", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--contratto", default="f1-prefill-vuoto", choices=sorted(dati.CONTRATTI))
    b.add_argument("--max-nuovi-token", type=int, default=32)
    c = sub.add_parser("scegli-id")
    c.add_argument("--chiave", type=Path, required=True)
    c.add_argument("--coppie-per-compito", type=int, default=2)
    c.add_argument("--out", type=Path, required=True)
    d = sub.add_parser("verifica-predizioni")
    d.add_argument("--chiave", type=Path, required=True)
    d.add_argument("--predizioni", type=Path, required=True)
    d.add_argument("--id", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("pilota1_controlli.py va eseguito in un job SLURM")
    if "riservato" in str(getattr(args, "chiave", "")) or "riservato" in str(getattr(args, "insiemi", "")):
        sys.exit("solo sviluppo: il riservato resta chiuso")
    return {"t0": cmd_t0, "t1": cmd_t1, "scegli-id": cmd_scegli, "verifica-predizioni": cmd_verifica}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
