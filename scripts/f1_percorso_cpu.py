#!/usr/bin/env python3
"""Verifica su CPU del percorso reale del primo run F1 (docs/SCHEDA_PILOTA_1.md §11), sui dati preparati da
scripts/f1_mix.py e con la config del run. Nessuna GPU; il riservato non si apre.

1. **File.** Manifest della preparazione conforme e sha256 di selezione, PNG e pacchetti.
2. **Selezione contro il manifest synth-v4-candidato-3.** Ogni scena:
   - è un record dello split train, ammesso, con un gruppo diverso da tutte le altre;
   - ha il compito scelto fra quelli ammessi del record;
   - ha la domanda alla posizione registrata col tipo del compito.
   I conteggi per compito devono essere uguali al manifest della preparazione.
3. **Percorso dei dati del trainer.** `f1_dati.scene_selezione` e `pilota1_dati.carica_png` su tutte le scene, con gli
   sha256. Su un campione stratificato, esempi col processore reale alla risoluzione nativa:
   - griglia e token immagine;
   - label uguale alla risposta più <|endoftext|>;
   - prefill <think></think> senza label;
   - domanda nel prompt.
   Ordine e lotti della config: ogni scena una volta, numero di passi.
4. **Pacchetti di valutazione.** Ingressi con soli id, immagine e domanda; ID e sha256 delle immagini uguali alle chiavi
   (per le scambiate, l'immagine dell'altra variante); pacchetti del pilota verificati col manifest del job 31880.
5. **Training finto con il trainer vero** sulla selezione vera, con decoder ed encoder finti:
   - checkpoint e valutazione al passo di valutazione, con predizioni di prova su tutti gli ID dei pacchetti;
   - interruzione con un file di predizioni incompleto, poi ripresa: si rifà solo quello;
   - scene consumate uguali ai lotti e tutte della selezione;
   - parametri addestrabili e congelamento.
6. **Un passo col modello reale** (con --passo-reale): SigLIP2 e Violetto veri su CPU, due scene. I parametri
   addestrabili devono essere i soli proiettore e vettori dei delimitatori, con gradiente finito e non nullo e valori
   cambiati dopo il passo; encoder e decoder devono restare identici bit per bit.

Scrive --out/percorso.json (cartella nuova) ed esce con 1 se un controllo fallisce. Solo in un job CPU.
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
import test_pilota1_minibatch as tmb  # noqa: E402  (decoder finto)
from limite_vl import f1_dati, f1_mix, modeling, provenance  # noqa: E402
from limite_vl import manifest as mf  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402
from limite_vl.processing import EOS_ID, IGNORE, IMAGE_PAD_ID, LimiteVLProcessor, exact_patches, image_tokens  # noqa: E402

PREFILL_IDS = [151665, 151666]
tmb.VOCAB = 152064


class Esiti:
    def __init__(self):
        self.items: list[dict] = []

    def __call__(self, name: str, ok, detail="") -> bool:
        self.items.append({"controllo": name, "ok": bool(ok), "dettaglio": detail if isinstance(detail, (dict, list, int, float))
                           else str(detail)})
        print(f"{'ok  ' if ok else 'NO  '}{name}" + (f" ({detail})" if detail not in ("", None) else ""), flush=True)
        return bool(ok)


def leggi(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def selezione_contro_manifest(scenes: list[dict], man, prep: dict, check) -> dict:
    recs = {k: r for recs in man.by_shard.values() for k, r in recs.items()}
    bad = {k: [] for k in ("record", "split_stato", "compito", "domanda")}
    for s in scenes:
        r = recs.get(s["scena"])
        if r is None or r["record_id"] != s["record_id"] or r["gruppo"] != s["gruppo"]:
            bad["record"].append(s["scena"])
            continue
        if (r["split"], r["stato"]) != ("train", "ammesso"):
            bad["split_stato"].append(s["scena"])
        if s["compito"] not in f1_mix.compiti_candidati(r):
            bad["compito"].append(s["scena"])
        if r["qa"][s["indice"]]["tipo"] != s["compito"].split("/", 1)[1]:
            bad["domanda"].append(s["scena"])
    for k, v in bad.items():
        check(f"selezione contro il manifest: {k}", not v, v[:5])
    groups = Counter(s["gruppo"] for s in scenes)
    check("un solo record per gruppo", max(groups.values()) == 1, {"gruppi": len(groups)})
    expected = {t: v["domande"] for t, v in prep["conteggi"]["train"]["per_compito"].items()}
    got = dict(Counter(s["compito"] for s in scenes))
    check("conteggi per compito uguali al manifest della preparazione", expected == got)
    train_keys = set((man.folder / "keys" / "train.txt").read_text().split())
    check("scene tutte fra le chiavi ammesse di train (keys/train.txt)", {s["scena"] for s in scenes} <= train_keys,
          {"chiavi_train": len(train_keys)})
    return {"scene": len(scenes), "gruppi": len(groups)}


def esempi(processor, scenes, pngs, cfg, check) -> dict:
    tok = processor.tokenizer
    sample = f1_mix.campione_per_compito([{"record": s["scena"], "compito": s["compito"]} for s in scenes], 5,
                                         f1_mix.SEME + "/percorso")
    by = {s["scena"]: s for s in scenes}
    bad = {k: [] for k in ("griglia", "token", "label", "prefill", "domanda")}
    lengths = []
    for item in sample:
        s = by[item["record"]]
        ex = dati.esempio(processor, pngs[s["scena"]], s["domanda"], s["risposta"], cfg["contratto"])
        w, h = s["dimensioni"]
        grid = (h // 16, w // 16)
        if tuple(ex.grids[0]) != grid or ex.patches[0].shape[0] != exact_patches(h, w):
            bad["griglia"].append(s["scena"])
        if int((ex.input_ids == IMAGE_PAD_ID).sum()) != image_tokens(grid):
            bad["token"].append(s["scena"])
        labelled = ex.input_ids[ex.labels != IGNORE].tolist()
        if tok.decode(labelled, skip_special_tokens=False) != s["risposta"] + "<|endoftext|>" or labelled[-1] != EOS_ID:
            bad["label"].append(s["scena"])
        first = int(np.nonzero(ex.labels != IGNORE)[0][0])
        prompt = ex.input_ids[:first].tolist()
        if prompt[-2:] != PREFILL_IDS:
            bad["prefill"].append(s["scena"])
        if s["domanda"] not in tok.decode(prompt, skip_special_tokens=False):
            bad["domanda"].append(s["scena"])
        lengths.append(len(ex))
    for k, v in bad.items():
        check(f"esempi col processore reale, {len(sample)} scene ({len({i['compito'] for i in sample})} compiti): {k}", not v, v[:5])
    return {"esempi": len(sample), "lunghezza": {"min": min(lengths), "media": round(sum(lengths) / len(lengths), 1),
                                                 "max": max(lengths)}}


def pacchetti(f1: Path, chiave: Path, insiemi: Path, cfg: dict, check) -> dict:
    out = {}
    names = sorted(set(cfg["valutazioni_intermedie"] + cfg["valutazioni_finali"]))
    for n in names:
        rows, images, ident = trainer.pacchetto_valutazione(n, f1, insiemi)
        fields_ok = all(tuple(sorted(r)) == ("domanda", "id", "immagine") for r in rows)
        info = {"righe": len(rows)}
        if n in f1_dati.PACCHETTI_F1:
            key = leggi(chiave / n / "chiave.jsonl")
            kid = {k["id"]: k for k in key}
            shas = "sha256_mostrata" if n == "pilota-sviluppo-scambiate" else "sha256"
            ok = ([r["id"] for r in rows] == [k["id"] for k in key]
                  and all(dati.sha256_bytes(images[r["immagine"]]) == kid[r["id"]][shas] for r in rows)
                  and all(kid[r["id"]]["domanda"] == r["domanda"] for r in rows))
            if n == "pilota-sviluppo-scambiate":
                ok = ok and all(kid[r["id"]]["sha256_mostrata"] != kid[r["id"]]["sha256"] for r in rows)
            check(f"pacchetto {n}: {len(rows)} righe, ID, domande e immagini uguali alla chiave", ok and fields_ok)
            info["per_compito"] = dict(Counter(k["compito"] for k in key))
        else:
            check(f"pacchetto {n} del pilota: {len(rows)} righe, campi visibili", fields_ok and len(rows) == 900, ident["file"])
        out[n] = info
    return out


def training_finto(scenes, pngs, proc, cfg_run: dict, f1: Path, insiemi: Path, work: Path, check) -> dict:
    cfg = {**cfg_run, "esempi_per_passo": 4, "checkpoint_ogni_passi": 4, "valuta_ai_passi": [2], "max_nuovi_token": 4}
    calls = []

    def fake_predici(model, processor, rows, images, cfg_, device):
        calls.append(len(rows))
        return ([{"id": r["id"], "testo": "1", "eos": True, "token_generati": 1} for r in rows],
                {"righe": len(rows), "secondi": 0.0})

    def model_():
        torch.manual_seed(0)
        config = modeling.VLConfig(decoder_path="-", vision_path="-", projector_hidden=32, projector_input_norm="layernorm",
                                   vision_precision="fp32")
        return modeling.LimiteVLForConditionalGeneration(config, tmb.StubLM(), cpu_job.IdVision("siglip2_vision_model", "pixel"))

    run = work / "run-finto"
    run.mkdir()
    total = len(dati.lotti(dati.ordine(scenes, cfg["seme"], cfg["epoche"]), cfg["esempi_per_passo"]))
    esito1: dict = {}
    m1 = model_()
    v1 = trainer.valutatore(m1, proc, cfg, run, f1, insiemi, total, "cpu", esito1, log=lambda s: None, predici_fn=fake_predici)
    first = trainer.addestra(m1, proc, scenes, pngs, cfg, run, "cpu", log=lambda s: None, max_passi=2, valuta=v1)
    files = sorted((run / "predizioni").glob("*-passo-000002.jsonl"))
    want = {n: len(trainer.pacchetto_valutazione(n, f1, insiemi)[0]) for n in cfg["valutazioni_intermedie"]}
    got = {f.name.rsplit("-passo-", 1)[0]: len(leggi(f)) for f in files}
    check("training finto: checkpoint e valutazione al passo 2, predizioni su tutti gli ID dei pacchetti intermedi",
          first["ok"] and got == want and (run / "checkpoint" / "passo-000002").is_dir(), {"righe": got})
    broken = files[0]
    lines = broken.read_text().splitlines()
    broken.write_text("\n".join(lines[: len(lines) // 2]) + "\n")  # interruzione durante la valutazione
    calls.clear()
    esito2: dict = {}
    m2 = model_()
    v2 = trainer.valutatore(m2, proc, cfg, run, f1, insiemi, total, "cpu", esito2, log=lambda s: None, predici_fn=fake_predici)
    second = trainer.addestra(m2, proc, scenes, pngs, cfg, run, "cpu", log=lambda s: None, riprendi=True, max_passi=2, valuta=v2)
    redo = [r for r in esito2.get("valutazioni", []) if not r.get("gia_presenti")]
    check("ripresa: rifatte solo le predizioni del file incompleto, poi altri 2 passi",
          second["ok"] and second["passo_iniziale"] == 2 and second["passo_finale"] == 4 and len(redo) == 1
          and redo[0]["pacchetto"] == broken.name.rsplit("-passo-", 1)[0] and len(leggi(broken)) == len(lines),
          {"rifatti": [r["pacchetto"] for r in redo]})
    consumed = [s for _, s in trainer.leggi_consumati(run / "consumati.tsv", 4)]
    batches = dati.lotti(dati.ordine(scenes, cfg["seme"], cfg["epoche"]), cfg["esempi_per_passo"])
    check("scene consumate uguali ai primi 4 lotti e tutte della selezione",
          consumed == [s for b in batches[:4] for s in b] and set(consumed) <= {s["scena"] for s in scenes})
    check("parametri addestrabili (proiettore e delimitatori) e congelamento del modello finto",
          second["congelati_identici"] == {"vision": True, "language_model": True}, second["congelati_identici"])
    return {"primo": {k: first[k] for k in ("passo_iniziale", "passo_finale", "ok")},
            "ripresa": {k: second[k] for k in ("passo_iniziale", "passo_finale", "ok", "consumati")}}


def passo_reale(scenes, pngs, cfg_run: dict, work: Path, check) -> dict:
    cfg = {**cfg_run, "esempi_per_passo": 2, "valuta_ai_passi": []}
    small = sorted(scenes, key=lambda s: (s["dimensioni"][0] * s["dimensioni"][1], s["scena"]))[:2]
    t0 = time.time()
    model, processor, info = trainer.modello_reale(cfg, torch.device("cpu"))
    before = {n: p.detach().clone() for n, p in model.named_parameters() if n.startswith("projector.") or n == "vision_token_embeds"}
    run = work / "run-reale"
    run.mkdir()
    out = trainer.addestra(model, processor, small, {s["scena"]: pngs[s["scena"]] for s in small}, cfg, run, "cpu",
                           log=lambda s: None, max_passi=1)
    step = dati.leggi_jsonl(run / "passi.jsonl")[0]
    changed = {n: bool((p.detach() != before[n]).any()) for n, p in model.named_parameters() if n in before}
    norms = step["norme_gradiente_tensori"]
    check("passo reale su CPU: addestrabili solo proiettore e vettori dei delimitatori, gradienti finiti e non nulli",
          set(norms) == set(before) and all(v is not None and np.isfinite(v) and v > 0 for v in norms.values()), norms)
    check("passo reale: proiettore e delimitatori cambiati dopo il passo", all(changed.values()), changed)
    check("passo reale: encoder e decoder identici bit per bit prima e dopo", out["congelati_identici"] ==
          {"vision": True, "language_model": True} and out["ok"], out["congelati_identici"])
    return {"scene": [s["scena"] for s in small], "loss": step["loss"], "parametri_addestrabili": out["parametri_addestrabili"],
            "token_immagine": step["token_immagine"], "secondi": round(time.time() - t0, 1), "modello": info}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dati", type=Path, required=True)
    ap.add_argument("--chiave", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--insiemi", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--passo-reale", action="store_true")
    args = ap.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("f1_percorso_cpu.py va eseguito in un job SLURM")
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    t0 = time.time()
    check = Esiti()
    report: dict = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT)}
    try:
        cfg = trainer.carica_config(args.config)
        report["config"] = {"file": str(args.config), "sha256": provenance.sha256_file(args.config), "valori": cfg}
        check("config del run nel formato F1", cfg["formato"] == trainer.FORMATO_F1)
        prep = json.loads((args.dati / "manifest.json").read_text())
        packs = sorted({p for p in cfg["valutazioni_intermedie"] + cfg["valutazioni_finali"] if p in f1_dati.PACCHETTI_F1})
        names = ["selezione.jsonl", "png/addestramento.tar"] + [f for p in packs for f in f1_dati.file_pacchetto(p)]
        report["dati_f1"] = f1_dati.verifica_file(args.dati, names)
        check("preparazione conforme e file uguali al suo manifest", True, {"job": prep.get("job_id")})
        scenes, counts = f1_dati.scene_selezione(args.dati / "selezione.jsonl")
        report["selezione"] = counts
        man = mf.load(args.manifest)
        check("manifest della preparazione uguale a quello letto ora",
              prep["ingressi"]["manifest_sha256"] == man.manifest_sha256)
        report["contro_manifest"] = selezione_contro_manifest(scenes, man, prep, check)
        pngs = dati.carica_png(args.dati / "png/addestramento.tar", scenes)
        check("PNG di training con gli sha256 della selezione, tutti", len(pngs) == len(scenes), {"png": len(pngs)})
        proc = LimiteVLProcessor.from_pretrained(str(mb.VIOLETTO), patch_order="rows")
        report["esempi"] = esempi(proc, scenes, pngs, cfg, check)
        flow = dati.ordine(scenes, cfg["seme"], cfg["epoche"])
        batches = dati.lotti(flow, cfg["esempi_per_passo"])
        check("ordine e lotti: ogni scena una volta per epoca", Counter(flow) == Counter({s["scena"]: cfg["epoche"] for s in scenes}),
              {"passi": len(batches), "ultimo_lotto": len(batches[-1])})
        steps_ok = all(s < len(batches) for s in cfg["valuta_ai_passi"])
        check("passi di valutazione dentro il run", steps_ok, {"valuta_ai_passi": cfg["valuta_ai_passi"], "passi": len(batches)})
        report["lotti"] = {"passi": len(batches), "ultimo_lotto": len(batches[-1])}
        report["pacchetti"] = pacchetti(args.dati, args.chiave, args.insiemi, cfg, check)
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
            report["training_finto"] = training_finto(scenes, pngs, proc, cfg, args.dati, args.insiemi, Path(tmp), check)
            if args.passo_reale:
                report["passo_reale"] = passo_reale(scenes, pngs, cfg, Path(tmp), check)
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
