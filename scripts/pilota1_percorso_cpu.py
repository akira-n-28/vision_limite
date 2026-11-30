#!/usr/bin/env python3
"""Verifica su CPU del percorso dei dati del trainer comune del pilota 1 (scripts/pilota1_addestramento.py), sui dati veri
del job 31880 e col tokenizer di Violetto, senza pesi né GPU. Il riservato non si apre: si leggono solo coppie.jsonl
(filtrato all'addestramento), png/addestramento.tar, valutazione/sviluppo/ e la chiave dello sviluppo.

1. **File.** sha256 di coppie.jsonl, png/addestramento.tar e dei file di valutazione/sviluppo/ uguali al manifest degli
   insiemi; chiave dello sviluppo uguale a file_chiave.
2. **Addestramento.** Filtro di `insieme == "addestramento"` prima di ogni altro campo: 600 coppie per compito, 3600
   scene col prefisso giusto, PNG con gli sha256 registrati.
3. **Esempi nei due ordini delle patch** (SigLIP2 "rows", Kanana-2 "blocks"), per tutte le 3600 scene, col processore
   reale alla risoluzione nativa: griglia = dimensioni/16, token immagine = patch/4, stessi input_ids e label nei due
   ordini, label = risposta del gold + <|endoftext|>, prefill <think></think> senza label, domanda nel prompt, stesso
   prompt per le due varianti di una coppia (nessuna informazione sulla risposta fuori dall'immagine).
4. **Lotti.** Ordine per epoca e lotti per la config di prova, scene consumate verificate, collate dei primi lotti.
5. **Training con modello finto** sulle scene vere (decoder ed encoder finti, proiettore con la LayerNorm comune): alcuni
   passi per ordine, interruzione e ripresa dal checkpoint, scene consumate, congelamento.
6. **Valutazione sullo sviluppo.** Ingressi con soli id, immagine e domanda; prompt di generazione senza label e senza
   l'ID, uguale al prompt di addestramento con la stessa domanda e la stessa griglia; immagini neutre della stessa
   dimensione con gli stessi ID e domande. Solo dopo, la chiave: sha256 delle immagini, predizioni di prova unite per ID
   (gold → 150/150 per compito; generatore finto; una coppia intera mancante → incompleta; ID duplicato o inatteso
   rifiutato).

Scrive --out/percorso.json (cartella nuova) ed esce con 1 se un controllo fallisce. Solo in un job CPU
(slurm/pilota1_percorso_cpu.sbatch).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import pilota1_addestramento as trainer  # noqa: E402
import pilota1_encoder_cpu as cpu_job  # noqa: E402
import pilota1_minibatch as mb  # noqa: E402
import pilota1_punteggio as punteggio  # noqa: E402
import test_pilota1_minibatch as tmb  # noqa: E402  (decoder finto)
from limite_vl import modeling, pilota1_correttore as corr, pilota1_dati as dati, provenance  # noqa: E402
from limite_vl.processing import (EOS_ID, IGNORE, IMAGE_PAD_ID, LimiteVLProcessor, exact_patches,  # noqa: E402
                                  image_tokens)

SVILUPPO = ("valutazione/sviluppo/ingressi.jsonl", "valutazione/sviluppo/immagini.tar",
            "valutazione/sviluppo/ingressi_neutri.jsonl", "valutazione/sviluppo/neutre.tar")
CONFIG_PROVA = {"formato": trainer.FORMATO_CONFIG, "encoder": "kanana-tiny", "seme": 0, "epoche": 2,
                "esempi_per_passo": 4, "lr": 1e-3, "warmup_passi": 1, "schedule": "coseno", "betas": [0.9, 0.95],
                "eps": 1e-8, "weight_decay": 0.0, "grad_clip": 1.0, "contratto": "f1-prefill-vuoto",
                "risoluzione": "nativa", "vision_precision": "fp32", "projector_input_norm": "layernorm",
                "checkpoint_ogni_passi": 2, "max_nuovi_token": 8, "generazione_batch": 8, "valuta_sviluppo_alla_fine": True}
PREFILL_IDS = [151665, 151666]
tmb.VOCAB = 152064  # il decoder finto copre tutto il vocabolario del tokenizer di Violetto, token aggiunti compresi


class Esiti:
    def __init__(self):
        self.items: list[dict] = []

    def __call__(self, name: str, ok, detail="") -> bool:
        self.items.append({"controllo": name, "ok": bool(ok), "dettaglio": detail if isinstance(detail, (dict, list, int, float))
                           else str(detail)})
        print(f"{'ok  ' if ok else 'NO  '}{name}" + (f" ({detail})" if detail not in ("", None) else ""), flush=True)
        return bool(ok)


def prompt_part(ex) -> list[int]:
    """Token del prompt: fino al primo token con label."""
    labelled = np.nonzero(ex.labels != IGNORE)[0]
    end = int(labelled[0]) if len(labelled) else len(ex.input_ids)
    return ex.input_ids[:end].tolist()


def esempi_addestramento(processor_rows, processor_blocks, scenes, pngs, check) -> dict:
    tok = processor_rows.tokenizer
    bad: dict[str, list] = {k: [] for k in ("griglia", "token", "ordini", "label", "prefill", "domanda")}
    prompts, lengths, image_tokens_by_task = {}, [], Counter()
    by_pair: dict[str, dict] = {}
    t0 = time.time()
    for s in scenes:
        data = pngs[s["scena"]]
        ex_r = dati.esempio(processor_rows, data, s["domanda"], s["risposta"], CONFIG_PROVA["contratto"])
        ex_b = dati.esempio(processor_blocks, data, s["domanda"], s["risposta"], CONFIG_PROVA["contratto"])
        w, h = s["dimensioni"]
        grid = (h // 16, w // 16)
        if tuple(ex_r.grids[0]) != grid or tuple(ex_b.grids[0]) != grid or ex_r.patches[0].shape[0] != exact_patches(h, w):
            bad["griglia"].append(s["scena"])
        n_img = int((ex_r.input_ids == IMAGE_PAD_ID).sum())
        if n_img != image_tokens(grid) or n_img != exact_patches(h, w) // 4:
            bad["token"].append(s["scena"])
        if not (np.array_equal(ex_r.input_ids, ex_b.input_ids) and np.array_equal(ex_r.labels, ex_b.labels)
                and ex_r.patches[0].shape == ex_b.patches[0].shape
                and int(ex_r.patches[0].astype(np.int64).sum()) == int(ex_b.patches[0].astype(np.int64).sum())):
            bad["ordini"].append(s["scena"])
        labelled = ex_r.input_ids[ex_r.labels != IGNORE].tolist()
        if tok.decode(labelled, skip_special_tokens=False) != s["risposta"] + "<|endoftext|>" or labelled[-1] != EOS_ID:
            bad["label"].append(s["scena"])
        prompt = prompt_part(ex_r)
        if prompt[-2:] != PREFILL_IDS:
            bad["prefill"].append(s["scena"])
        if s["domanda"] not in tok.decode(prompt, skip_special_tokens=False):
            bad["domanda"].append(s["scena"])
        by_pair.setdefault(s["coppia"], {})[s["variante"]] = prompt
        prompts[(s["domanda"], grid)] = prompt
        lengths.append(len(ex_r))
        image_tokens_by_task[s["compito"]] += n_img
    same_prompt = [p for p, v in by_pair.items() if v["a"] != v["b"]]
    for k, v in bad.items():
        check(f"addestramento, {len(scenes)} scene nei due ordini: {k}", not v, v[:5])
    check("addestramento: le due varianti di ogni coppia hanno lo stesso prompt (risposta solo nell'immagine)",
          not same_prompt, same_prompt[:5])
    return {"prompt_per_domanda_e_griglia": prompts, "secondi": round(time.time() - t0, 1),
            "lunghezza": {"min": min(lengths), "media": round(sum(lengths) / len(lengths), 1), "max": max(lengths)},
            "token_immagine_per_compito_medi": {t: round(n / (2 * 600), 1) for t, n in image_tokens_by_task.items()}}


def lotti_prova(scenes, pngs, processor, check) -> dict:
    batches = dati.lotti(dati.ordine(scenes, CONFIG_PROVA["seme"], 3), 16)
    flat = [x for b in batches for x in b]
    v = dati.verifica_consumati(flat, scenes, 3)
    check("lotti di prova (3 epoche, 16 esempi): ogni scena una volta per epoca, solo addestramento", v["ok"],
          {k: v[k] for k in ("consumate", "distinte", "prefissi")})
    by_name = {s["scena"]: s for s in scenes}
    shapes = []
    for b in batches[:3]:
        exs = [dati.esempio(processor, pngs[n], by_name[n]["domanda"], by_name[n]["risposta"], "f1-prefill-vuoto") for n in b]
        batch = trainer.collate(exs)
        ok = (batch["input_ids"].shape[0] == len(b) and batch["pixel_values"].shape[0] == len(b)
              and int((batch["input_ids"] == IMAGE_PAD_ID).sum()) == sum(image_tokens(tuple(g)) for g in batch["spatial_shapes"].tolist()))
        shapes.append({"righe": list(batch["input_ids"].shape), "patch": list(batch["pixel_values"].shape), "ok": ok})
    check("collate dei primi 3 lotti: una riga e un'immagine per esempio, token immagine = griglie",
          all(s["ok"] for s in shapes), shapes)
    return {"passi_per_3_epoche_da_16": len(batches), "collate": shapes, "sha256_sequenza": v["sha256_sequenza"]}


def training_finto(scenes, pngs, proc_rows, proc_blocks, work: Path, check) -> dict:
    out = {}
    for model_type, order, proc in (("siglip2_vision_model", "rows", proc_rows), ("kanana2_vision_encoder", "blocks", proc_blocks)):
        torch.manual_seed(0)
        config = modeling.VLConfig(decoder_path="-", vision_path="-", projector_hidden=32, projector_input_norm="layernorm",
                                   vision_precision="fp32")
        model = modeling.LimiteVLForConditionalGeneration(config, tmb.StubLM(), cpu_job.IdVision(model_type, "pixel"))
        run = work / f"run-{order}"
        run.mkdir()
        first = trainer.addestra(model, proc, scenes, pngs, CONFIG_PROVA, run, "cpu", log=lambda s: None, max_passi=3)
        model2 = modeling.LimiteVLForConditionalGeneration(config, tmb.StubLM(), cpu_job.IdVision(model_type, "pixel"))
        second = trainer.addestra(model2, proc, scenes, pngs, CONFIG_PROVA, run, "cpu", log=lambda s: None, riprendi=True,
                                  max_passi=3)
        steps = dati.leggi_jsonl(run / "passi.jsonl")
        ok = (first["ok"] and second["ok"] and second["passo_iniziale"] == 3 and second["passo_finale"] == 6
              and len(steps) == 6 and all(np.isfinite(s["loss"]) for s in steps))
        check(f"training finto {order}: 3 passi, ripresa dal checkpoint e altri 3, scene consumate e congelamento", ok,
              {"loss": [round(s["loss"], 3) for s in steps], "consumati": second["consumati"],
               "congelati_identici": second["congelati_identici"]})
        out[order] = {"passi": steps, "ripresa": {k: second[k] for k in ("passo_iniziale", "passo_finale", "consumati",
                                                                        "congelati_identici")}}
    return out


def valutazione(insiemi: Path, chiave: Path, proc_rows, proc_blocks, train_prompts: dict, work: Path, check) -> dict:
    out: dict = {}
    rows = dati.ingressi_valutazione(insiemi / SVILUPPO[0])
    images = dati.immagini_tar(insiemi / SVILUPPO[1], {r["immagine"] for r in rows})
    neutral_rows = dati.ingressi_valutazione(insiemi / SVILUPPO[2])
    neutral = dati.immagini_tar(insiemi / SVILUPPO[3], {r["immagine"] for r in neutral_rows})
    check("sviluppo: 900 ingressi con soli id, immagine e domanda", len(rows) == 900, len(rows))
    tok = proc_rows.tokenizer
    bad = {k: [] for k in ("label", "prefill", "id_nel_prompt", "domanda", "griglia_ordini", "diverso_da_addestramento")}
    compared = 0
    for r in rows:
        ex = dati.esempio(proc_rows, images[r["immagine"]], r["domanda"], None, "f1-prefill-vuoto")
        exb = dati.esempio(proc_blocks, images[r["immagine"]], r["domanda"], None, "f1-prefill-vuoto")
        text = tok.decode(ex.input_ids.tolist(), skip_special_tokens=False)
        if (ex.labels != IGNORE).any():
            bad["label"].append(r["id"])
        if ex.input_ids[-2:].tolist() != PREFILL_IDS:
            bad["prefill"].append(r["id"])
        if r["id"] in text:
            bad["id_nel_prompt"].append(r["id"])
        if r["domanda"] not in text:
            bad["domanda"].append(r["id"])
        if not np.array_equal(ex.input_ids, exb.input_ids) or tuple(ex.grids[0]) != tuple(exb.grids[0]):
            bad["griglia_ordini"].append(r["id"])
        ref = train_prompts.get((r["domanda"], tuple(ex.grids[0])))
        if ref is not None:
            compared += 1
            if ex.input_ids.tolist() != ref:
                bad["diverso_da_addestramento"].append(r["id"])
    for k, v in bad.items():
        check(f"sviluppo, prompt di generazione: {k}", not v, v[:5])
    check("sviluppo: prompt uguali a quelli di addestramento con stessa domanda e griglia", compared > 0 and
          not bad["diverso_da_addestramento"], f"{compared} confrontati su {len(rows)}")
    sizes_ok = [r["id"] for r, n in zip(rows, neutral_rows)
                if r["id"] != n["id"] or r["domanda"] != n["domanda"]
                or dati.immagine(images[r["immagine"]]).size != dati.immagine(neutral[n["immagine"]]).size]
    white = all(dati.immagine(b).convert("RGB").getextrema() == ((255, 255),) * 3 for b in neutral.values())
    check("T2: stessi ID e domande, immagine bianca della stessa dimensione", not sizes_ok and white, sizes_ok[:5])
    out["ingressi"] = {"righe": len(rows), "prompt_confrontati_con_addestramento": compared,
                       "dimensioni_neutre": len(neutral)}

    # predizioni di prova, prima di aprire la chiave
    torch.manual_seed(0)
    config = modeling.VLConfig(decoder_path="-", vision_path="-", projector_hidden=32, projector_input_norm="layernorm",
                               vision_precision="fp32")
    model = modeling.LimiteVLForConditionalGeneration(config, tmb.StubLM(), cpu_job.IdVision("kanana2_vision_encoder", "pixel"))

    def fixed(model, tokenizer, examples, max_new_tokens, batch_size, device):
        return [{"text": "first", "eos": True, "new_tokens": 1} for _ in examples]

    preds = trainer.predici(model, proc_blocks, rows, images, CONFIG_PROVA, "cpu", generate=fixed)
    fixed_path = work / "predizioni-fisse.jsonl"
    dati.scrivi_predizioni(fixed_path, preds)
    check("predizioni del generatore finto: una per ID, soli id, testo, eos e token",
          [p["id"] for p in preds] == [r["id"] for r in rows] and all(set(p) == {"id", "testo", "eos", "token_generati"}
                                                                     for p in preds))

    # solo ora la chiave dello sviluppo
    key = dati.leggi_jsonl(chiave)
    by_id = {k["id"]: k for k in key}
    tar_sha = {r["id"]: dati.sha256_bytes(images[r["immagine"]]) for r in rows}
    check("chiave dello sviluppo: stessi ID degli ingressi, sha256 delle immagini uguali",
          set(by_id) == set(tar_sha) and all(by_id[i]["sha256"] == tar_sha[i] for i in tar_sha))
    gold_path = work / "predizioni-gold.jsonl"
    dati.scrivi_predizioni(gold_path, [{"id": k["id"], "testo": k["risposta"]} for k in key])
    g = punteggio.punteggio(chiave, gold_path, "sviluppo")
    check("punteggio con le risposte gold: 150/150 coppie per compito, esecuzione completa",
          g["completa"] and all(m["coppie_corrette"] == 150 and m["coppie_attese"] == 150 for m in g["per_compito"].values()),
          {t: m["coppie_corrette"] for t, m in g["per_compito"].items()})
    f = punteggio.punteggio(chiave, fixed_path, "sviluppo")
    fq = f["per_compito"]["quadrant"]
    check("punteggio del generatore finto («first» per tutti): coppie corrette 0, completa, non interpretabili separati",
          f["completa"] and all(m["coppie_corrette"] == 0 for m in f["per_compito"].values())
          and fq["esiti"]["corretto"] == sum(1 for k in key if k["compito"] == "quadrant" and k["risposta"] == "first")
          and f["per_compito"]["coords"]["esiti"]["non interpretabile"] == 300,
          {t: m["esiti"] for t, m in f["per_compito"].items()})
    one_pair = next(k["coppia"] for k in key if k["compito"] == "intersections")
    missing_path = work / "predizioni-meno-una-coppia.jsonl"
    dati.scrivi_predizioni(missing_path, [{"id": k["id"], "testo": k["risposta"]} for k in key if k["coppia"] != one_pair])
    m = punteggio.punteggio(chiave, missing_path, "sviluppo")
    check("punteggio con una coppia intera mancante: incompleta, 149/150 sulle intersezioni",
          not m["completa"] and m["mancanti"] == 2 and m["per_compito"]["intersections"]["coppie_corrette"] == 149
          and m["per_compito"]["intersections"]["coppie_attese"] == 150)
    attesi = corr.attesi_da_chiave(key, "sviluppo")
    gold_rows = dati.leggi_jsonl(gold_path)
    rejected = {}
    for name, preds_bad in (("ID duplicato", gold_rows + gold_rows[:1]),
                            ("ID inatteso", gold_rows + [{"id": "ZZZZZ", "testo": "1"}])):
        try:
            corr.metriche_esecuzione(attesi, preds_bad, "sviluppo")
            rejected[name] = False
        except ValueError:
            rejected[name] = True
    check("ID duplicato o inatteso rifiutato sulle predizioni di prova", all(rejected.values()), rejected)
    out["punteggi_di_prova"] = {"gold": {t: v["coppie_corrette"] for t, v in g["per_compito"].items()},
                                "generatore_fisso": {t: v["esiti"] for t, v in f["per_compito"].items()},
                                "una_coppia_mancante": {"esecuzione": m["esecuzione"], "mancanti": m["mancanti"]}}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--insiemi", type=Path, required=True)
    ap.add_argument("--chiave-sviluppo", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("pilota1_percorso_cpu.py va eseguito in un job SLURM")
    if "riservato" in str(args.chiave_sviluppo):
        sys.exit("qui si usa solo la chiave dello sviluppo")
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    t0 = time.time()
    check = Esiti()
    report: dict = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT),
                    "config_di_prova": CONFIG_PROVA}
    try:
        ident = trainer.verifica_file_insiemi(args.insiemi, trainer.FILE_INSIEMI + SVILUPPO)
        manifest = json.loads((args.insiemi / "manifest.json").read_text())
        key_sha = {f["file"]: f["sha256"] for f in manifest["file_chiave"]}
        check("file degli insiemi e chiave dello sviluppo uguali al manifest del job 31880",
              key_sha.get("sviluppo/chiave.jsonl") == provenance.sha256_file(args.chiave_sviluppo), ident["file"])
        report["insiemi"] = ident
        scenes, counts = dati.scene_addestramento(args.insiemi / "coppie.jsonl")
        check("filtro dell'addestramento: 600 coppie per compito, 3600 scene, altre righe solo contate",
              counts["scene"] == 3600 and counts["righe_di_altri_insiemi"] == {"riservato": 900, "sviluppo": 450}, counts)
        report["dati"] = counts
        pngs = dati.carica_png(args.insiemi / "png/addestramento.tar", scenes)
        check("PNG di addestramento con gli sha256 registrati", len(pngs) == 3600)
        dims = Counter(tuple(s["dimensioni"]) for s in scenes)
        check("lati multipli di 32 (risoluzione nativa, patch esatte)", all(w % 32 == 0 and h % 32 == 0 for w, h in dims),
              {f"{w}x{h}": n for (w, h), n in sorted(dims.items())})
        proc_rows = LimiteVLProcessor.from_pretrained(str(mb.VIOLETTO), patch_order="rows")
        proc_blocks = LimiteVLProcessor.from_pretrained(str(mb.VIOLETTO), patch_order="blocks")
        ex = esempi_addestramento(proc_rows, proc_blocks, scenes, pngs, check)
        train_prompts = ex.pop("prompt_per_domanda_e_griglia")
        report["esempi"] = ex
        report["lotti"] = lotti_prova(scenes, pngs, proc_blocks, check)
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
            work = Path(tmp)
            report["training_finto"] = training_finto(scenes, pngs, proc_rows, proc_blocks, work, check)
            report["valutazione_sviluppo"] = valutazione(args.insiemi, args.chiave_sviluppo, proc_rows, proc_blocks,
                                                         train_prompts, work, check)
    except Exception as exc:
        import traceback

        traceback.print_exc()
        check("nessun errore", False, f"{type(exc).__name__}: {exc}")
    report["controlli"] = check.items
    report["esito"] = "conforme" if check.items and all(c["ok"] for c in check.items) else "non conforme"
    report["durata_s"] = round(time.time() - t0, 1)
    provenance.write_new_json(args.out / "percorso.json", report)
    n_ok = sum(c["ok"] for c in check.items)
    print(f"ESITO: {report['esito']} ({n_ok}/{len(check.items)} controlli, {report['durata_s']} s) -> {args.out}", flush=True)
    return 0 if report["esito"] == "conforme" else 1


if __name__ == "__main__":
    sys.exit(main())
