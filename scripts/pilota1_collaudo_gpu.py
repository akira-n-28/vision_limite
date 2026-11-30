#!/usr/bin/env python3
"""Collaudo GPU breve del trainer comune del pilota 1 sui tre encoder (docs/SCHEDA_PILOTA_1.md §§8, 10), prima dei tre
addestramenti comparativi. Non è un addestramento: pochi passi per verificare il percorso tecnico e stimare i costi.

**Configurazione** (`CONFIG_COLLAUDO`, registrata nel rapporto con la configurazione effettiva del modello): gli stessi
esempi di addestramento nello stesso ordine, con lo stesso seme e lo stesso batch per i tre encoder; contratto
`f1-prefill-vuoto`, risoluzione nativa, encoder congelato in FP32, Violetto congelato in BF16, proiettore nuovo con la
LayerNorm per patch senza parametri prima del 2x2. Lr, epoche e schedule sono valori di collaudo, non decisioni: la
schedule è quella di un run completo, di cui il collaudo esegue i primi passi.

**Per encoder**, in sequenza (SigLIP2 so400m, Kanana-2 medium, Kanana-2 tiny):
1. primo tentativo: modello caricato, `passi` passi previsti, interruzione simulata dopo il passo `interruzione`, già
   scritto nei registri e prima del checkpoint successivo (l'ultimo checkpoint è al passo `interruzione`);
2. ripresa: modello caricato di nuovo, adapter, AdamW fused e schedule dal checkpoint, fino al passo `passi`;
3. controlli: loss e norme del gradiente finite e non nulle per tensore in ogni passo; proiettore e righe di
   <|vision_start|> e <|vision_end|> aggiornati rispetto all'inizializzazione; impronta sha256 di encoder e Violetto uguale
   prima del primo tentativo, dopo l'interruzione, alla ripresa e alla fine; passi 0..passi-1 una volta, nell'ordine, con
   gli esempi dei lotti; il passo rifatto in passi-scartati.jsonl, con la differenza di loss fra le due esecuzioni;
4. costi: memoria di picco e tempo per passo coi passi mantenuti, esclusi per il riscaldamento i primi passi eseguiti
   in ciascun tentativo (il passo 0 e il passo `interruzione`), con lo stesso criterio per i tre encoder; tempo del
   tentativo interrotto distinto dal costo dei passi del run;
5. generazione greedy singola e in batch (padding a sinistra) col checkpoint finale, su un gruppo fisso di immagini di
   sviluppo con dimensioni e prompt diversi (`gruppo_generazione`, solo ID opachi, nessuna chiave): token, arresto su EOS
   e, per una divergenza, il margine fra i due logit migliori nel punto in cui le uscite si separano.

`--finto` usa decoder ed encoder finti su CPU (tests/test_pilota1_collaudo.py), per provare il percorso del collaudo nel
job CPU prima della GPU, con ESEMPI_FINTO esempi per passo. Scrive --out/collaudo.json e le cartelle dei run per encoder; esce con 1 se un controllo
fallisce. Solo in un job SLURM (slurm/pilota1_collaudo_gpu.sbatch, oppure il job CPU con --finto).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import statistics
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pilota1_addestramento as trainer  # noqa: E402
from limite_vl import pilota1_dati as dati, provenance  # noqa: E402
from limite_vl.generation import left_pad  # noqa: E402
from limite_vl.processing import EOS_ID, IGNORE, Example  # noqa: E402

ENCODER = ("siglip2", "kanana-medium", "kanana-tiny")
CONFIG_COLLAUDO = {
    "formato": trainer.FORMATO_CONFIG, "encoder": "siglip2", "seme": 0, "epoche": 3, "esempi_per_passo": 16,
    "lr": 1e-3, "warmup_passi": 20, "schedule": "coseno", "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.0,
    "grad_clip": 1.0, "contratto": "f1-prefill-vuoto", "risoluzione": "nativa", "vision_precision": "fp32",
    "projector_input_norm": "layernorm", "checkpoint_ogni_passi": 2, "max_nuovi_token": 32, "generazione_batch": 8,
    "valuta_sviluppo_alla_fine": False}
PASSI, INTERRUZIONE, GRUPPO = 8, 4, 8
ESEMPI_FINTO = 4  # --finto su CPU: il decoder finto ha il vocabolario intero e a 16 esempi i logit supererebbero la RAM


# ---------------------------------------------------------------- funzioni pure (provate su CPU)

def gruppo_generazione(righe: list[dict], lunghezze: dict[str, int], n: int = GRUPPO) -> list[str]:
    """ID di un gruppo fisso con dimensioni e prompt diversi: per ogni domanda il prompt più corto e il più lungo, poi i
    prompt più vicini ai quantili della lunghezza su tutto lo sviluppo, senza ripetere ID. Dipende solo da immagini e
    domande, quindi è lo stesso per i tre encoder."""
    chosen: list[str] = []
    for q in sorted({r["domanda"] for r in righe}):
        mine = sorted((lunghezze[r["id"]], r["id"]) for r in righe if r["domanda"] == q)
        for item in (mine[0], mine[-1]):
            if item[1] not in chosen:
                chosen.append(item[1])
    ordered = sorted((lunghezze[r["id"]], r["id"]) for r in righe)
    k = 1
    while len(chosen) < n and k < 100:
        target = ordered[int(len(ordered) * k / 4) % len(ordered)]
        rest = [x for x in ordered if x[1] not in chosen]
        if not rest:
            break
        chosen.append(min(rest, key=lambda x: (abs(x[0] - target[0]), x[1]))[1])
        k += 1
    return chosen[:n]


def statistiche_passi(steps: list[dict], esclusi: set[int]) -> dict:
    """Tempo e memoria sui passi mantenuti senza quelli esclusi per il riscaldamento."""
    used = [r for r in steps if r["passo"] not in esclusi]
    sec = [r["secondi"] for r in used]
    out = {"passi_usati": [r["passo"] for r in used], "passi_esclusi": sorted(esclusi),
           "secondi_esclusi": {r["passo"]: r["secondi"] for r in steps if r["passo"] in esclusi}}
    if sec:
        if all("secondi_dati" in r for r in used):
            out["secondi_dati_mediana"] = round(statistics.median(r["secondi_dati"] for r in used), 3)
        out.update(secondi_mediana=round(statistics.median(sec), 3), secondi_min=min(sec), secondi_max=max(sec),
                   esempi_al_secondo=round(sum(r["esempi"] for r in used) / sum(sec), 2),
                   token_al_secondo=round(sum(r["token_totali"] for r in used) / sum(sec), 1))
    for k in ("memoria_picco_byte", "memoria_riservata_picco_byte"):
        vals = [r[k] for r in used if k in r]
        if vals:
            out[k.replace("_byte", "_gib_max")] = round(max(vals) / 2**30, 2)
    return out


def confronta_generazioni(ids: list[str], single: list[dict], batch: list[dict]) -> list[dict]:
    """Per ID: token, arresto su EOS, uguaglianza e prima posizione diversa fra generazione singola e in batch."""
    out = []
    for i, s, b in zip(ids, single, batch):
        k = next((j for j, (x, y) in enumerate(zip(s["token"], b["token"])) if x != y),
                 None if len(s["token"]) == len(b["token"]) else min(len(s["token"]), len(b["token"])))
        out.append({"id": i, "token_singola": len(s["token"]), "token_batch": len(b["token"]), "eos_singola": s["eos"],
                    "eos_batch": b["eos"], "uguali": s["token"] == b["token"] and s["eos"] == b["eos"],
                    "prima_divergenza": k, "testo_singola": s.get("testo"), "testo_batch": b.get("testo")})
    return out


def controlli_run(run: Path, batches: list[list[str]], passi: int, interruzione: int) -> dict:
    """Continuità di passi, esempi e scene consumate dopo la ripresa; passo rifatto; norme e loss finite."""
    steps = dati.leggi_jsonl(run / "passi.jsonl")
    dropped = dati.leggi_jsonl(run / "passi-scartati.jsonl") if (run / "passi-scartati.jsonl").is_file() else []
    cons = [x.split("\t") for x in (run / "consumati.tsv").read_text().splitlines()[1:]]
    finite = all(np.isfinite(r["loss"]) and np.isfinite(r["norma_gradiente"]) and r["norma_gradiente"] > 0
                 and all(v is not None and np.isfinite(v) and v > 0 for v in r["norme_gradiente_tensori"].values())
                 for r in steps + dropped)
    redo = [r for r in steps if r["passo"] == interruzione]
    delta = abs(redo[0]["loss"] - dropped[0]["loss"]) if redo and len(dropped) == 1 else None
    return {
        "passi_in_ordine_una_volta": [r["passo"] for r in steps] == list(range(passi)),
        "esempi_uguali_ai_lotti": [r["esempi"] for r in steps] == [len(b) for b in batches[:passi]],
        "consumati_uguali_ai_lotti": [b for _, b in cons] == [x for b in batches[:passi] for x in b]
        and [int(a) for a, _ in cons] == [i for i, b in enumerate(batches[:passi]) for _ in b],
        "passo_rifatto_scartato": [(r["passo"], r["tentativo"], r["scartato_dal_tentativo"]) for r in dropped]
        == [(interruzione, 0, 1)],
        "tentativi_dei_passi": [r["tentativo"] for r in steps] == [0] * interruzione + [1] * (passi - interruzione),
        "loss_e_gradienti_finiti_non_nulli": finite,
        "loss_passo_rifatto": {"scartato": dropped[0]["loss"] if dropped else None,
                               "mantenuto": redo[0]["loss"] if redo else None, "differenza_assoluta": delta},
        "checkpoint_finale": trainer.ultimo_checkpoint(run).name if trainer.ultimo_checkpoint(run) else None}


def aggiornamento(init: dict, final: dict) -> dict:
    out = {}
    for k, v in init.items():
        w = final[k].detach().cpu().float()
        diff = (w - v.float()).abs()
        out[k] = {"max_variazione": float(diff.max()), "quota_cambiata": float((diff > 0).float().mean())}
    if "vision_token_embeds" in init:
        rows = (final["vision_token_embeds"].detach().cpu().float() - init["vision_token_embeds"].float()).abs().amax(1)
        out["righe_visive_cambiate"] = [bool(x > 0) for x in rows]
    return out


# ---------------------------------------------------------------- generazione

@torch.no_grad()
def genera_ids(model, tokenizer, examples: list, max_new: int, device) -> list[dict]:
    """Generazione greedy di un batch (padding a sinistra, generation.left_pad): token fino a EOS escluso."""
    batch = {k: v.to(device) for k, v in left_pad(examples).items()}
    out = model.generate(batch["input_ids"], attention_mask=batch["attention_mask"], pixel_values=batch.get("pixel_values"),
                         pixel_attention_mask=batch.get("pixel_attention_mask"), spatial_shapes=batch.get("spatial_shapes"),
                         max_new_tokens=max_new, use_cache=True, pad_token_id=EOS_ID, do_sample=False)
    res = []
    for row in out[:, batch["input_ids"].shape[1]:].tolist():
        eos = EOS_ID in row
        toks = row[: row.index(EOS_ID)] if eos else row
        res.append({"token": toks, "eos": eos, "testo": tokenizer.decode(toks, skip_special_tokens=False)})
    return res


@torch.no_grad()
def margine(model, example, prefix: list[int], device) -> dict:
    """Logit della posizione dopo prompt + prefisso comune, un esempio alla volta: i due token migliori e il margine."""
    ids = np.concatenate([example.input_ids, np.asarray(prefix, dtype=example.input_ids.dtype)])
    ext = Example(ids, np.full_like(ids, IGNORE), example.patches, example.grids)
    b = {k: v.to(device) for k, v in left_pad([ext]).items()}
    out = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], pixel_values=b.get("pixel_values"),
                pixel_attention_mask=b.get("pixel_attention_mask"), spatial_shapes=b.get("spatial_shapes"), use_cache=False)
    logits = model.logits(out.hidden_states[:, -1]).float()[0]
    top = logits.topk(2)
    return {"top1": int(top.indices[0]), "top2": int(top.indices[1]), "margine": float(top.values[0] - top.values[1])}


@torch.no_grad()
def logit_forzati(model, exts: list, starts: list[int], device) -> list[torch.Tensor]:
    """Logit (fp32, su CPU) delle posizioni start-1 .. fine-1 di ogni sequenza, cioè le previsioni dei token di
    continuazione, in un solo forward con padding a sinistra, attention mask e posizioni da cumsum(mask) - 1 come in
    generate()."""
    b = {k: v.to(device) for k, v in left_pad(exts).items()}
    mask = b["attention_mask"]
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    out = model(input_ids=b["input_ids"], attention_mask=mask, position_ids=pos, pixel_values=b.get("pixel_values"),
                pixel_attention_mask=b.get("pixel_attention_mask"), spatial_shapes=b.get("spatial_shapes"), use_cache=False)
    width = b["input_ids"].shape[1]
    res = []
    for i, (e, st) in enumerate(zip(exts, starts)):
        pad = width - len(e)
        h = out.hidden_states[i, pad + st - 1: pad + len(e)]
        res.append(model.logits(h).float().cpu())
    return res


def diagnosi_logit(model, examples: list, single: list[dict], ids: list[str], device, copie: int = 4) -> dict:
    """Teacher forcing sulla continuazione della generazione singola: logit di ogni esempio da solo contro il batch con
    padding a sinistra (stesso forward della generazione) e, come controllo senza padding, contro `copie` copie dello
    stesso esempio in un batch. Per ID: scarto massimo dei logit, posizioni con un argmax diverso e loro margine nella
    singola. Scarti dell'ordine della numerica bf16 e argmax diversi solo dove il margine è più piccolo dello scarto
    indicano una differenza numerica, non un errore del padding."""
    exts, starts = [], []
    for e, s_ in zip(examples, single):
        ids_ = np.concatenate([e.input_ids, np.asarray(s_["token"], dtype=e.input_ids.dtype)])
        exts.append(Example(ids_, np.full_like(ids_, IGNORE), e.patches, e.grids))
        starts.append(len(e))
    alone = [logit_forzati(model, [x], [st], device)[0] for x, st in zip(exts, starts)]
    padded = logit_forzati(model, exts, starts, device)
    rows = []
    for i, a, b in zip(ids, alone, padded):
        diff = (a - b).abs()
        top = a.topk(2, dim=-1)
        margin = top.values[:, 0] - top.values[:, 1]
        flips = (a.argmax(-1) != b.argmax(-1)).nonzero().flatten().tolist()
        rows.append({"id": i, "posizioni": int(a.shape[0]), "scarto_max": float(diff.max()),
                     "scarto_medio": float(diff.mean()), "argmax_diversi": flips,
                     "margini_agli_argmax_diversi": [round(float(margin[k]), 4) for k in flips],
                     "margine_minimo": round(float(margin.min()), 4)})
    worst = max(range(len(rows)), key=lambda k: rows[k]["scarto_max"])
    dup = logit_forzati(model, [exts[worst]] * copie, [starts[worst]] * copie, device)
    control = {"id": ids[worst], "copie": copie, "scarto_max_fra_copia_e_singola": max(float((d - alone[worst]).abs().max())
                                                                                       for d in dup)}
    return {"per_id": rows, "controllo_senza_padding": control,
            "scarto_max_con_padding": max(r["scarto_max"] for r in rows),
            "argmax_diversi_con_margine_maggiore_dello_scarto": [
                (r["id"], k) for r in rows for k, m in zip(r["argmax_diversi"], r["margini_agli_argmax_diversi"])
                if m > r["scarto_max"]]}


def confronto_generazione(model, processor, righe: list[dict], immagini: dict, ids: list[str], cfg: dict, device) -> dict:
    by_id = {r["id"]: r for r in righe}
    examples = [dati.esempio(processor, immagini[by_id[i]["immagine"]], by_id[i]["domanda"], None, cfg["contratto"])
                for i in ids]
    model.eval()
    sync = (lambda: torch.cuda.synchronize(device)) if torch.device(device).type == "cuda" else (lambda: None)
    sync()
    t0 = time.perf_counter()
    single = [genera_ids(model, processor.tokenizer, [e], cfg["max_nuovi_token"], device)[0] for e in examples]
    sync()
    t_single = time.perf_counter() - t0
    t0 = time.perf_counter()
    batch = genera_ids(model, processor.tokenizer, examples, cfg["max_nuovi_token"], device)
    sync()
    t_batch = time.perf_counter() - t0
    rows = confronta_generazioni(ids, single, batch)
    for r, e, s in zip(rows, examples, single):
        r["token_prompt"] = len(e)
        r["griglia"] = list(e.grids[0])
        if not r["uguali"] and r["prima_divergenza"] is not None:
            r["diagnosi"] = margine(model, e, s["token"][: r["prima_divergenza"]], device)
    return {"id": ids, "max_nuovi_token": cfg["max_nuovi_token"], "secondi_singola": round(t_single, 2),
            "secondi_batch": round(t_batch, 2), "per_id": rows, "divergenze": sum(not r["uguali"] for r in rows),
            "diagnosi_logit": diagnosi_logit(model, examples, single, ids, device)}


# ---------------------------------------------------------------- per encoder

def libera(device) -> None:
    gc.collect()
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()


def collauda_encoder(name: str, carica, scenes, pngs, righe, immagini, gen_ids, out: Path, device, job: str,
                     passi: int = PASSI, interruzione: int = INTERRUZIONE, config: dict | None = None, log=print) -> dict:
    """Primo tentativo interrotto, ripresa, controlli, costi e confronto della generazione per un encoder. `carica(cfg)`
    restituisce (modello, processore, informazioni)."""
    cfg = trainer.valida_config({**(config or CONFIG_COLLAUDO), "encoder": name})
    if interruzione % cfg["checkpoint_ogni_passi"] or not 0 < interruzione < passi:
        raise ValueError(f"l'interruzione dopo il passo {interruzione} deve seguire un checkpoint, prima di {passi} passi")
    run = out / name
    run.mkdir(parents=True)
    provenance.write_new_json(run / "config.json", cfg)
    batches = dati.lotti(dati.ordine(scenes, cfg["seme"], cfg["epoche"]), cfg["esempi_per_passo"])
    res: dict = {"encoder": name, "config": cfg, "passi_previsti_dal_run_completo": len(batches)}
    checks: dict[str, bool] = {}
    model = None
    try:
        t0 = time.time()
        model, processor, res["modello"] = carica(cfg)
        res["caricamento_s"] = round(time.time() - t0, 1)
        init = {k: v.detach().cpu().clone() for k, v in model.adapter_state_dict().items()}
        frozen = {"vision": model.vision, "language_model": model.language_model}
        imp0 = {k: trainer.impronta_sintetica(trainer.impronta(m)) for k, m in frozen.items()}
        full0 = {k: trainer.impronta(m, completa=True) for k, m in frozen.items()}  # diagnosi: anche i non persistenti

        def stop(step):
            if step == interruzione:
                raise trainer.InterruzioneSimulata(f"dopo il passo {step}")

        try:
            trainer.addestra(model, processor, scenes, pngs, cfg, run, device, log=log, max_passi=passi, dopo_passo=stop,
                             tentativo_id=f"{job}-primo")
            checks["interruzione_simulata_avvenuta"] = False
        except trainer.InterruzioneSimulata:
            checks["interruzione_simulata_avvenuta"] = True
        checks["ultimo_checkpoint_all_interruzione"] = trainer.ultimo_checkpoint(run).name == f"passo-{interruzione:06d}"
        imp1 = {k: trainer.impronta_sintetica(trainer.impronta(m)) for k, m in frozen.items()}
        del model, frozen
        model = None
        libera(device)
        t0 = time.time()
        model, processor, info2 = carica(cfg)
        res["caricamento_ripresa_s"] = round(time.time() - t0, 1)
        second = trainer.addestra(model, processor, scenes, pngs, cfg, run, device, log=log, riprendi=True,
                                  max_passi=passi - interruzione, tentativo_id=f"{job}-ripresa")
        res["ripresa"] = {k: second[k] for k in ("tentativo", "passo_iniziale", "passo_finale", "allineamento",
                                                 "congelati_identici", "impronta_congelati", "consumati", "passi_registrati",
                                                 "secondi", "secondi_passi")}
        full_end = {k: trainer.impronta(m, completa=True) for k, m in
                    {"vision": model.vision, "language_model": model.language_model}.items()}
        nonpers = {f"{k}.{n}" for k, m in {"vision": model.vision, "language_model": model.language_model}.items()
                   for n, _ in trainer.tensori_di_stato(m, completa=True)} - {
            f"{k}.{n}" for k, m in {"vision": model.vision, "language_model": model.language_model}.items()
            for n, _ in trainer.tensori_di_stato(m)}
        changed_full = sorted(f"{k}.{n}" for k in full0 for n in set(full0[k]) | set(full_end[k])
                              if full0[k].get(n) != full_end[k].get(n))
        res["diagnosi_impronta_completa"] = {
            "nota": "anche i buffer non persistenti, dopo il caricamento e alla fine della ripresa, entrambi in eval",
            "tensori_cambiati": changed_full[:30], "numero_cambiati": len(changed_full),
            "solo_buffer_non_persistenti": set(changed_full) <= nonpers, "buffer_non_persistenti": len(nonpers),
            "congelati_cambiati_nella_ripresa": second["congelati_cambiati"]}
        res["controlli_run"] = controlli_run(run, batches, passi, interruzione)
        res["aggiornamento"] = aggiornamento(init, model.adapter_state_dict())
        imp = {k: {imp0[k], imp1[k], second["impronta_congelati"][k]["prima"], second["impronta_congelati"][k]["dopo"]}
               for k in imp0}
        res["impronta_congelati"] = {"prima_del_primo_tentativo": imp0, "dopo_l_interruzione": imp1,
                                     "ripresa": second["impronta_congelati"]}
        cr = res["controlli_run"]
        checks.update({
            "ripresa_dal_passo_dell_interruzione": second["passo_iniziale"] == interruzione and second["passo_finale"] == passi,
            "passi_in_ordine_una_volta": cr["passi_in_ordine_una_volta"], "esempi_uguali_ai_lotti": cr["esempi_uguali_ai_lotti"],
            "consumati_uguali_ai_lotti": cr["consumati_uguali_ai_lotti"], "passo_rifatto_scartato": cr["passo_rifatto_scartato"],
            "tentativi_dei_passi": cr["tentativi_dei_passi"],
            "loss_e_gradienti_finiti_non_nulli": cr["loss_e_gradienti_finiti_non_nulli"],
            "proiettore_aggiornato": all(v["max_variazione"] > 0 for k, v in res["aggiornamento"].items()
                                         if k.startswith("projector.")),
            "righe_visive_aggiornate": res["aggiornamento"].get("righe_visive_cambiate") == [True, True],
            "congelati_identici": all(len(v) == 1 for v in imp.values()) and all(second["congelati_identici"].values()),
            "checkpoint_finale": cr["checkpoint_finale"] == f"passo-{passi:06d}"})
        steps = dati.leggi_jsonl(run / "passi.jsonl")
        res["costi"] = statistiche_passi(steps, {0, interruzione})
        res["costi"]["passi_del_run_completo_stimati_s"] = (round(res["costi"]["secondi_mediana"] * len(batches), 1)
                                                            if "secondi_mediana" in res["costi"] else None)
        res["tempi"] = trainer.riepilogo_tempi(run)
        res["passi"] = [{k: r[k] for k in ("passo", "tentativo", "loss", "lr", "norma_gradiente", "secondi", "secondi_dati",
                                           "esempi", "token_totali") if k in r} | {"memoria_picco_gib": round(r.get(
                                               "memoria_picco_byte", 0) / 2**30, 2)} for r in steps]
        res["generazione"] = confronto_generazione(model, processor, righe, immagini, gen_ids, cfg, device)
        checks["generazione_singola_uguale_al_batch"] = res["generazione"]["divergenze"] == 0
    except Exception as exc:
        res["errore"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        del model
        libera(device)
    res["controlli"] = checks
    res["esito"] = "conforme" if checks and "errore" not in res and all(checks.values()) else "non conforme"
    log(f"ESITO {name}: {res['esito']} ({sum(checks.values())}/{len(checks)} controlli)"
        + (f"; errore {res['errore']}" if "errore" in res else ""))
    return res


# ---------------------------------------------------------------- caricamento

def caricatore_reale(device):
    def carica(cfg):
        model, processor, info = trainer.modello_reale(cfg, device)
        if torch.device(device).type == "cuda":
            info["memoria_dopo_caricamento_gib"] = round(torch.cuda.memory_allocated(device) / 2**30, 2)
        return model, processor, info
    return carica


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--insiemi", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="cartella nuova")
    ap.add_argument("--encoder", action="append", choices=ENCODER, help="di default i tre, in sequenza")
    ap.add_argument("--finto", action="store_true", help="modelli finti su CPU, per provare il percorso del collaudo")
    args = ap.parse_args()
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        sys.exit("pilota1_collaudo_gpu.py va eseguito in un job SLURM")
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    t0 = time.time()
    config = {**CONFIG_COLLAUDO, "esempi_per_passo": ESEMPI_FINTO} if args.finto else dict(CONFIG_COLLAUDO)
    report: dict = {"job_id": job, "nodo": platform.node(), "codice": provenance.code_identity(ROOT), "finto": args.finto,
                    "config_comune": config, "passi": PASSI, "interruzione_dopo_il_passo": INTERRUZIONE,
                    "criterio_costi": f"passi mantenuti senza i primi eseguiti in ciascun tentativo (0 e {INTERRUZIONE})"}
    ok = True
    try:
        import transformers

        report["versioni"] = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                              "transformers": transformers.__version__}
        report["insiemi"] = trainer.verifica_file_insiemi(args.insiemi, trainer.FILE_INSIEMI + (
            "valutazione/sviluppo/ingressi.jsonl", "valutazione/sviluppo/immagini.tar"))
        scenes, report["dati"] = dati.scene_addestramento(args.insiemi / "coppie.jsonl")
        pngs = dati.carica_png(args.insiemi / "png/addestramento.tar", scenes)
        righe = dati.ingressi_valutazione(args.insiemi / "valutazione/sviluppo/ingressi.jsonl")
        immagini = dati.immagini_tar(args.insiemi / "valutazione/sviluppo/immagini.tar", {r["immagine"] for r in righe})
        if args.finto:
            sys.path.insert(0, str(ROOT / "tests"))
            import test_pilota1_collaudo as tc  # noqa: E402

            device = torch.device("cpu")
            import pilota1_minibatch as mb
            from limite_vl.processing import LimiteVLProcessor

            carica = tc.caricatore_finto(lambda order: LimiteVLProcessor.from_pretrained(str(mb.VIOLETTO), patch_order=order))
            proc = LimiteVLProcessor.from_pretrained(str(mb.VIOLETTO), patch_order="rows")
        else:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA non disponibile")
            device = torch.device("cuda", 0)
            props = torch.cuda.get_device_properties(device)
            report["gpu"] = {"nome": props.name, "memoria_gib": round(props.total_memory / 2**30, 1)}
            import pilota1_minibatch as mb
            from limite_vl.processing import LimiteVLProcessor

            carica = caricatore_reale(device)
            proc = LimiteVLProcessor.from_pretrained(str(mb.VIOLETTO), patch_order="rows")
        lengths = {r["id"]: len(dati.esempio(proc, immagini[r["immagine"]], r["domanda"], None, "f1-prefill-vuoto"))
                   for r in righe}
        gen_ids = gruppo_generazione(righe, lengths)
        report["gruppo_generazione"] = [{"id": i, "token_prompt": lengths[i]} for i in gen_ids]
        report["encoder"] = {}
        for name in args.encoder or list(ENCODER):
            if not args.finto:
                report.setdefault("pesi", {})[name] = trainer.pesi({**CONFIG_COLLAUDO, "encoder": name})
                if not all(w["ok"] for w in report["pesi"][name]):
                    report["encoder"][name] = {"esito": "non conforme", "errore": "pesi non verificati"}
                    continue
            report["encoder"][name] = collauda_encoder(name, carica, scenes, pngs, righe, immagini, gen_ids, args.out,
                                                       device, job, config=config, log=lambda s: print(s, flush=True))
    except Exception as exc:
        report["errore"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        ok = False
    report["esiti"] = {k: v["esito"] for k, v in report.get("encoder", {}).items()}
    report["esito"] = "conforme" if ok and report["esiti"] and all(e == "conforme" for e in report["esiti"].values()) \
        else "non conforme"
    report["durata_s"] = round(time.time() - t0, 1)
    provenance.write_new_json(args.out / "collaudo.json", report)
    print(f"ESITO: {report['esito']} {report['esiti']} ({report['durata_s']} s) -> {args.out}", flush=True)
    return 0 if report["esito"] == "conforme" else 1


if __name__ == "__main__":
    sys.exit(main())
