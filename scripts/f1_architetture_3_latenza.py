#!/usr/bin/env python3
"""Latenza fino al primo token di C e F con la norm dei rami dopo il 2×2 (docs/SCHEDA_PILOTA_1.md §23), col metodo del
§22.5 registrato in limite_vl.f1_selezione_3.LATENZA. Solo in un job GPU; il launcher ritirato si legge alla revisione
3a7b6b1: `git show 3a7b6b1:slurm/f1_architetture_3_latenza.sbatch`.

Uso:
  python scripts/f1_architetture_3_latenza.py --checkpoint C3=DIR --checkpoint F3=DIR --checkpoint C2=DIR
      --checkpoint F2=DIR --campione FILE --dati data/f1/mm-1 --out DIR [--prova]
  Con --prova si eseguono 1 riscaldamento, 1 giro e 2 ripetizioni (formato f1-architetture-3-latenza/prova).

- **Modelli:** i due checkpoint finali nuovi (C3, F3, passo 3.605 della serie f1-architetture-3) e i due
  finali storici (C2 del 32166, F2 del 32169, sha256 registrati), come riferimento descrittivo nella stessa rotazione;
  ciascuno con la config registrata della sua variante (sha256 controllato), caricati insieme nello stesso job e sulla
  stessa GPU, come nel 32170. I campi `decide`, `regola` e `parita` descrivono il confronto storico del §23.
- **Ingressi e misura:** quelli del §22.5 (f1_architetture_latenza): i 40 esempi del campione registrato, batch 1;
  t0 → processore e copia sulla GPU → t1 → forward con la cache e logit dell'ultima posizione (sincronizzato) → t2 →
  argmax e .item() → t3; prefill = t2 − t1, TTFT = t3 − t0. Dopo t3, fuori dal tempo, la distanza fra i primi due logit
  della stessa misura.
- **Ordine:** 3 riscaldamenti per ingresso e variante, poi 5 giri; nel giro k le varianti nell'ordine C3, F3, C2, F2
  ruotato di k posizioni; dentro la variante gli ingressi nell'ordine del campione, 5 ripetizioni di fila.
- **Controlli:** il token di ogni misura cronometrata (l'argmax calcolato dentro il tempo misurato) è uguale a quello di
  generate() con un token nuovo sullo stesso ingresso, salvo quasi-pareggi bf16 (distanza fra i primi due logit della
  misura ≤ 0,125, e il token di generate() è il migliore diverso da quello cronometrato); lo stesso per il controllo
  separato del §22.5; l'argmax cronometrato è uno dei massimi dei logit, con i pareggi esatti riportati (rettifica dopo
  il job 32196, scheda §23.8); parametri visivi attivi contati sui moduli di SigLIP2
  eseguiti più l'adapter; blocchi eseguiti 0..principale; checkpoint coi rami, la somma e l'ordine della norm della
  variante; checkpoint storici con gli sha256 registrati.
-> OUT/latenza.json (formato f1-architetture-3-latenza/1) e OUT/misure.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from limite_vl import f1_selezione as S  # noqa: E402
from limite_vl import f1_selezione_3 as S3  # noqa: E402
from limite_vl import provenance  # noqa: E402

import f1_architetture_latenza as L22  # noqa: E402

FORMATO = "f1-architetture-3-latenza/1"
FORMATO_PROVA = "f1-architetture-3-latenza/prova"
PROVA = L22.PROVA
ROTAZIONE = S3.VARIANTI  # C3, F3, C2, F2


def ordine_giro(k: int, varianti=ROTAZIONE) -> list[str]:
    k %= len(varianti)
    return list(varianti[k:]) + list(varianti[:k])


def architettura_vl(vl: dict) -> tuple:
    rami = tuple((int(r["blocco_vit"]), r["inserimento"]) for r in (vl.get("vision_aux") or []))
    return (vl.get("vision_feature_block"), rami, vl.get("aux_reinjection", "diretta"),
            vl.get("aux_norm_order", "pre-shuffle"))


def misura_una(model, processor, x: dict, contratto: str, device, sync) -> dict:
    """Come f1_architetture_latenza.misura_una (stessi istanti e stesse operazioni dentro il tempo); dopo t3 la distanza
    fra i primi due logit della misura e il secondo candidato, per il controllo del token cronometrato."""
    import torch

    from limite_vl import pilota1_dati as D
    from limite_vl.generation import left_pad

    sync()
    t0 = time.perf_counter()
    ex = D.esempio(processor, x["png"], x["domanda"], None, contratto)
    batch = {k: t.to(device) for k, t in left_pad([ex]).items()}
    sync()
    t1 = time.perf_counter()
    with torch.no_grad():
        o = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                  pixel_values=batch.get("pixel_values"), pixel_attention_mask=batch.get("pixel_attention_mask"),
                  spatial_shapes=batch.get("spatial_shapes"), use_cache=True)
        lg = model.logits(o.hidden_states[:, -1:])
    sync()
    t2 = time.perf_counter()
    tok = int(lg[0, -1].argmax().item())
    t3 = time.perf_counter()
    v = lg[0, -1].float()
    top = torch.topk(v, 2)
    massimo = float(top.values[0])
    pari = torch.nonzero(v == massimo).flatten().tolist()
    # con logit bf16 uguali (pareggio esatto) topk può elencare per primo un altro dei massimi: il secondo candidato è
    # il migliore diverso dal token cronometrato
    altri = v.clone()
    altri[tok] = float("-inf")
    secondo = int(altri.argmax())
    return {"token": tok, "preparazione_s": t1 - t0, "prefill_s": t2 - t1, "ttft_s": t3 - t0,
            "lunghezza": int(batch["input_ids"].shape[1]), "secondo": secondo,
            "distanza_primi_due": float(top.values[0] - top.values[1]),
            "argmax_fra_i_massimi": float(v[tok]) == massimo, "token_ai_pari_merito": pari[:8],
            "pareggio_esatto": len(pari) > 1}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", action="append", required=True, help="X=cartella del checkpoint (C3, F3, C2, F2)")
    ap.add_argument("--campione", type=Path, required=True)
    ap.add_argument("--dati", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prova", action="store_true", help=f"prova breve dello script {PROVA}, formato {FORMATO_PROVA}")
    args = ap.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("f1_architetture_3_latenza.py va eseguito in un job SLURM")
    import torch

    import pilota1_addestramento as trainer
    from limite_vl import pilota1_dati as D
    from limite_vl.generation import left_pad
    from limite_vl.modeling import ADAPTER_WEIGHTS

    if not torch.cuda.is_available():
        sys.exit("serve una GPU")
    t_start = time.time()
    device = torch.device("cuda")
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    ck = dict(x.split("=", 1) for x in args.checkpoint)
    if sorted(ck) != sorted(S3.VARIANTI):
        sys.exit(f"checkpoint per {sorted(ck)}, attesi {list(S3.VARIANTI)}")
    met = {**S3.LATENZA, **(PROVA if args.prova else {})}
    res: dict = {"formato": FORMATO_PROVA if args.prova else FORMATO, "job_id": os.environ.get("SLURM_JOB_ID"),
                 "nodo": platform.node(), "codice": provenance.code_identity(ROOT), "gpu": trainer.gpu(), "metodo": met,
                 "versioni": {"torch": torch.__version__, "cuda": torch.version.cuda},
                 "tf32": {"matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32},
                 "gpu_dei_run_storici": S3.GPU_32162_32171}
    controlli: dict[str, bool] = {"config_e_pesi_iniziali_registrati": S3.registrate()}
    ingressi, info_ing = L22.ingressi_campione(args.campione, args.dati)
    res["ingressi"] = {**info_ing, "elenco": [{k: x[k] for k in ("chiave", "strato", "famiglia", "griglia")} for x in ingressi]}
    controlli["campione_registrato_40_ingressi"] = info_ing["sha256"] == L22.CAMPIONE_SHA256 and len(ingressi) == 40

    def sync():
        torch.cuda.synchronize(device)

    modelli, contratti = {}, set()
    res["varianti"] = {}
    for v in S3.VARIANTI:
        cfg_file = ROOT / S3.CONFIG[v]
        cfg = trainer.carica_config(cfg_file)
        d = Path(ck[v])
        model, processor, info = trainer.modello_reale(cfg, device, adapter=d)
        model.eval()
        modelli[v] = (model, processor)
        contratti.add(cfg["contratto"])
        x0 = ingressi[0]
        batch0 = {k: t.to(device) for k, t in left_pad([D.esempio(processor, x0["png"], x0["domanda"], None,
                                                                    cfg["contratto"])]).items()}
        par = L22.parametri_visivi_attivi(model, batch0, S3.ARCHITETTURA[v][0])
        vl = json.loads((d / "vl_config.json").read_text(encoding="utf-8"))
        sha = provenance.sha256_file(d / ADAPTER_WEIGHTS)
        res["varianti"][v] = {"checkpoint": str(d), "adapter_sha256": sha, "config": str(cfg_file),
                              "config_sha256": provenance.sha256_file(cfg_file), "architettura": architettura_vl(vl),
                              "parametri_visivi_attivi": par["totale"], "parametri": par,
                              "parametri_totali_modello": sum(p.numel() for p in model.parameters()),
                              "info_modello": info, "decide": v in S3.NUOVE}
        controlli[f"{v}_config_registrata"] = res["varianti"][v]["config_sha256"] == S3.CONFIG_SHA256[v]
        controlli[f"{v}_checkpoint_della_variante"] = architettura_vl(vl) == S3.ARCHITETTURA[v] \
            and d.name == f"passo-{S3.PASSO_FINALE:06d}"
        if v in S3.STORICHE:
            controlli[f"{v}_checkpoint_storico_registrato"] = sha == S3.CHECKPOINT_STORICO_SHA256[v]
        controlli[f"{v}_blocchi_eseguiti_0_principale_senza_testa"] = (par["blocchi_eseguiti"] == par["blocchi_attesi"]
                                                                       and not par["testa_eseguita"])
        print(f"{v}: caricato {d}, parametri visivi attivi {par['totale']:,}", flush=True)
    if len(contratti) != 1:
        raise ValueError(f"contratti diversi: {contratti}")
    contratto = contratti.pop()
    res["memoria_dopo_il_caricamento_byte"] = torch.cuda.memory_allocated(device)

    # controllo separato del §22.5: forward e generate() con un token nuovo
    gen = {}
    for v, (model, processor) in modelli.items():
        gen[v] = [{"chiave": x["chiave"], **L22.controllo_generate(model, processor, x, contratto, device)} for x in ingressi]
    res["primo_token"] = {v: {"uguali": sum(g["uguale"] for g in rs), "ingressi": len(rs),
                              "disaccordi": [g for g in rs if not g["uguale"]]} for v, rs in gen.items()}
    controlli["primo_token_uguale_a_generate_salvo_quasi_pareggi"] = all(
        g["uguale"] or g["distanza_primi_due"] <= S3.QUASI_PAREGGIO for rs in gen.values() for g in rs)
    tok_gen = {(v, g["chiave"]): g["generate"] for v, rs in gen.items() for g in rs}

    torch.cuda.reset_peak_memory_stats(device)
    for v in ROTAZIONE:
        model, processor = modelli[v]
        for x in ingressi:
            for _ in range(met["riscaldamento"]):
                misura_una(model, processor, x, contratto, device, sync)
    righe = []
    with open(args.out / "misure.jsonl", "x", encoding="utf-8") as fh:
        for g in range(met["giri"]):
            for v in ordine_giro(g):
                model, processor = modelli[v]
                for x in ingressi:
                    for r in range(met["ripetizioni"]):
                        m = misura_una(model, processor, x, contratto, device, sync)
                        m["token_generate"] = tok_gen[(v, x["chiave"])]
                        m["uguale_a_generate"] = m["token"] == m["token_generate"]
                        row = {"variante": v, "giro": g, "id": x["chiave"], "famiglia": x["famiglia"], "ripetizione": r, **m}
                        righe.append(row)
                        fh.write(json.dumps(row) + "\n")
            print(f"giro {g + 1}/{met['giri']} concluso", flush=True)
    res["memoria_picco_misure_byte"] = torch.cuda.max_memory_allocated(device)
    diversi = [r for r in righe if not r["uguale_a_generate"]]
    res["token_cronometrati"] = {
        v: {"misure": sum(r["variante"] == v for r in righe), "uguali_a_generate": sum(r["variante"] == v and
                                                                                      r["uguale_a_generate"] for r in righe),
            "diversi": [{k: r[k] for k in ("giro", "id", "ripetizione", "token", "token_generate", "secondo",
                                           "distanza_primi_due")} for r in diversi if r["variante"] == v]}
        for v in S3.VARIANTI}
    controlli["token_cronometrato_uguale_a_generate_salvo_quasi_pareggi"] = all(
        r["distanza_primi_due"] <= S3.QUASI_PAREGGIO and r["secondo"] == r["token_generate"] for r in diversi)
    # rettifica dopo il job 32196 (scheda §23.8): il controllo «argmax uguale al primo del topk» falliva per un pareggio
    # esatto dei logit bf16, dove topk elenca per primo un altro dei massimi; si controlla che l'argmax cronometrato sia
    # uno dei massimi e si riportano i pareggi esatti
    controlli["argmax_cronometrato_fra_i_massimi_dei_logit"] = all(r["argmax_fra_i_massimi"] for r in righe)
    res["pareggi_esatti"] = {v: sorted({r["id"] for r in righe if r["variante"] == v and r["pareggio_esatto"]})
                             for v in S3.VARIANTI}
    fam = {x["chiave"]: x["famiglia"] for x in ingressi}
    res["sintesi"] = S.riassumi_latenza(righe, fam)
    for v in S3.VARIANTI:
        prep = [r["preparazione_s"] for r in righe if r["variante"] == v]
        res["sintesi"][v]["preparazione_mediana_s"] = sorted(prep)[len(prep) // 2]
    controlli["misure_complete"] = len(righe) == len(S3.VARIANTI) * met["giri"] * len(ingressi) * met["ripetizioni"]
    res["stessa_gpu_dei_run_storici"] = (res["gpu"] or {}).get("uuid") == S3.GPU_32162_32171
    res["controlli"] = controlli
    res["esito"] = "conforme" if all(controlli.values()) else "non conforme"
    res["durata_s"] = round(time.time() - t_start, 1)
    provenance.write_new_json(args.out / "latenza.json", res)
    for k, ok in controlli.items():
        print(("ok   " if ok else "FAIL ") + k, flush=True)
    for v in S3.VARIANTI:
        s = res["sintesi"][v]
        print(f"{v}: TTFT {s['ttft_s']['mediana'] * 1000:.2f} ms (ampiezza {s['ttft_s']['ampiezza'] * 1000:.2f}), prefill "
              f"{s['prefill_s']['mediana'] * 1000:.2f} ms, parametri visivi attivi "
              f"{res['varianti'][v]['parametri_visivi_attivi']:,}", flush=True)
    print(f"ESITO: {res['esito']} -> {args.out / 'latenza.json'}", flush=True)
    return 0 if res["esito"] == "conforme" else 1


if __name__ == "__main__":
    sys.exit(main())
