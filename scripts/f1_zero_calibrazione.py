#!/usr/bin/env python3
"""Calibrazione del learning rate di NorMuon e misura del costo per il confronto F1 da zero (docs/SCHEDA_PILOTA_1.md
§14.3; regola registrata nella scheda §13.2 prima della calibrazione). Un job H100, solo lotti di training, nessuna
valutazione; il riservato non si tocca. Non è un addestramento: i primi passi dei run veri.

Tutti i segmenti partono dalla stessa copia dei pesi casuali (--parti-da, sha256 della config AdamW), con ottimizzatore
e schedule nuovi, in cartelle nuove, sui primi lotti del flusso registrato dalla preparazione (gli stessi dei due run) e
con la stessa schedule (riscaldamento di 100 passi e coseno sui passi del run):
1. A: AdamW su tutti i tensori per PASSI passi;
2. B0: NorMuon (NORMUON_BASE) sulle due matrici del proiettore a ETA0 e AdamW sul resto, per PASSI passi;
3. fattore = media geometrica su fc1 e fc2 del rapporto fra le mediane di ||ΔW||/||W|| di A e di B0 nei passi
   FINESTRA (subito dopo il riscaldamento); eta1 = ETA0 × fattore, due cifre significative;
4. se il fattore è fuori da BANDA, B1 a eta1 per PASSI passi: se il nuovo rapporto sta in BANDA_CONFERMA si tiene eta1,
   altrimenti eta = eta1 × rapporto (due cifre), segnalato come seconda correzione senza altra conferma;
5. costo sulla stessa GPU: BLOCCHI blocchi alternati di PASSI_BLOCCO passi per ramo (A, B, A, B, …, B al learning rate
   proposto), ognuno dai pesi iniziali; secondi per passo senza i primi ESCLUSI_TEMPI di ogni blocco, mediana per ramo,
   rapporto B/A. Il rapporto entra nel criterio del confronto (scripts/f1_zero_punteggio.py).
Controlli: pesi iniziali uguali al file in ogni segmento, stessa sequenza di scene a parità di passi, encoder e Violetto
identici in tutti i segmenti, ogni segmento conforme.

`--finto`: modelli finti su CPU (tests/test_pilota1_collaudo.py) sui dati veri, con passi ridotti, per provare il
percorso in un job CPU. Scrive --out/calibrazione.json; esce con 1 se un controllo fallisce. Solo in un job SLURM.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import pilota1_addestramento as trainer  # noqa: E402
from limite_vl import f1_dati, provenance  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402

PASSI, FINESTRA, ETA0 = 150, (100, 150), 0.014
BANDA, BANDA_CONFERMA = (0.5, 2.0), (0.8, 1.25)
BLOCCHI, PASSI_BLOCCO, ESCLUSI_TEMPI = 3, 25, 5
MATRICI = ("projector.fc1.weight", "projector.fc2.weight")
NORMUON_BASE = {"tensori": list(MATRICI), "momentum": 0.95, "beta2": 0.9, "weight_decay": 0.0, "reduce": "auto",
                "shape_lr_mult": False}


def due_cifre(x: float) -> float:
    return float(f"{x:.2g}")


def geo(xs) -> float:
    xs = list(xs)
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def cfg_segmento(cfg: dict) -> dict:
    """Config dei segmenti: nessuna valutazione e nessun checkpoint intermedio (solo quello finale del segmento)."""
    return {**cfg, "checkpoint_ogni_passi": 10**9, "valuta_ai_passi": [], "valutazioni_intermedie": [],
            "valutazioni_finali": []}


def cfg_normuon(cfg: dict, lr: float) -> dict:
    return {**cfg, "ottimizzatore": {"tipo": "normuon", "normuon": {**NORMUON_BASE, "lr": lr}}}


def mediane_finestra(steps: list[dict], finestra=None) -> dict[str, float]:
    lo, hi = finestra or FINESTRA
    return {n: statistics.median(r["aggiornamento_relativo_tensori"][n] for r in steps if lo <= r["passo"] < hi)
            for n in MATRICI}


def rapporto(steps_a: list[dict], steps_b: list[dict], finestra=None) -> dict:
    ma, mb = mediane_finestra(steps_a, finestra), mediane_finestra(steps_b, finestra)
    per = {n: {"mediana_A": ma[n], "mediana_B": mb[n], "A_su_B": ma[n] / mb[n]} for n in MATRICI}
    return {"per_matrice": per, "media_geometrica_A_su_B": geo(v["A_su_B"] for v in per.values())}


def regola(eta0: float, r0: float, r1: float | None) -> dict:
    """Learning rate dalla regola: eta1 = eta0 × r0 (due cifre); conferma solo se r0 è fuori da BANDA."""
    eta1 = due_cifre(eta0 * r0)
    out = {"eta0": eta0, "fattore": r0, "eta1": eta1, "serve_conferma": not (BANDA[0] <= r0 <= BANDA[1])}
    if not out["serve_conferma"]:
        return {**out, "eta": eta1, "come": "eta1, fattore in banda"}
    if r1 is None:
        return {**out, "eta": None, "come": "manca la conferma"}
    if BANDA_CONFERMA[0] <= r1 <= BANDA_CONFERMA[1]:
        return {**out, "rapporto_conferma": r1, "eta": eta1, "come": "eta1, confermato"}
    return {**out, "rapporto_conferma": r1, "eta": due_cifre(eta1 * r1), "come": "seconda correzione, senza altra conferma"}


def tempi(steps: list[dict]) -> list[float]:
    """Secondi dei passi di un segmento senza i primi ESCLUSI_TEMPI."""
    return [r["secondi"] for r in sorted(steps, key=lambda r: r["passo"])[ESCLUSI_TEMPI:]]


def costo_blocchi(blocchi: dict[str, list[list[dict]]]) -> dict:
    per = {}
    for ramo, segs in blocchi.items():
        xs = [t for s in segs for t in tempi(s)]
        opt = [r["secondi_ottimizzatore"] for s in segs for r in sorted(s, key=lambda r: r["passo"])[ESCLUSI_TEMPI:]]
        mem = [r["memoria_picco_byte"] for s in segs for r in s if "memoria_picco_byte" in r]
        per[ramo] = {"passi": len(xs), "secondi_mediana": statistics.median(xs),
                     "secondi_mediana_per_blocco": [statistics.median(tempi(s)) for s in segs],
                     "secondi_ottimizzatore_mediana": statistics.median(opt),
                     "memoria_picco_gib": round(max(mem) / 2**30, 2) if mem else None}
    return {"per_ramo": per, "rapporto_normuon_su_adamw": per["normuon"]["secondi_mediana"] / per["adamw"]["secondi_mediana"]}


def segmento(nome: str, cfg: dict, model, processor, scenes, pngs, init: Path, out: Path, device, passi: int, log) -> dict:
    model.load_adapter(str(init))
    run = out / nome
    run.mkdir(parents=True)
    res = trainer.addestra(model, processor, scenes, pngs, cfg, run, device, log=log, max_passi=passi, tentativo_id=nome)
    steps = dati.leggi_jsonl(run / "passi.jsonl")
    return {"nome": nome, "ottimizzatore": cfg.get("ottimizzatore"), "passi": len(steps), "ok": res["ok"],
            "impronta_addestrabili_iniziale": res["impronta_addestrabili_iniziale"],
            "impronta_congelati": res["impronta_congelati"], "congelati_identici": res["congelati_identici"],
            "sequenza": res["consumati"]["sha256_sequenza"], "gruppi": res["gruppi"],
            "loss": [round(r["loss"], 5) for r in steps],
            "aggiornamento_relativo": {n: [r["aggiornamento_relativo_tensori"][n] for r in steps] for n in MATRICI},
            "norma_pesi": {n: [r["norma_pesi_prima_tensori"][n] for r in steps] for n in MATRICI},
            "lr": {n: [r["lr_tensori"][n] for r in steps] for n in MATRICI},
            "secondi_mediana": statistics.median(tempi(steps)) if len(steps) > ESCLUSI_TEMPI else None,
            "_steps": steps}


def main() -> int:
    global PASSI, FINESTRA, BLOCCHI, PASSI_BLOCCO, ESCLUSI_TEMPI
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True, help="config del ramo AdamW (limite-vl-f1/2)")
    ap.add_argument("--dati", type=Path, required=True, help="data/f1/zero-1")
    ap.add_argument("--parti-da", type=Path, required=True, help="pesi iniziali (outputs/f1-zero-1/iniziale)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--finto", action="store_true", help="modelli finti su CPU, sui dati veri")
    args = ap.parse_args()
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        sys.exit("f1_zero_calibrazione.py va eseguito in un job SLURM")
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    if args.finto:
        PASSI, FINESTRA, BLOCCHI, PASSI_BLOCCO, ESCLUSI_TEMPI = 8, (4, 8), 2, 4, 1
    t0 = time.time()
    log = lambda s: print(s, flush=True)  # noqa: E731
    report: dict = {"job_id": job, "nodo": platform.node(), "codice": provenance.code_identity(ROOT), "finto": args.finto,
                    "parametri": {"passi": PASSI, "finestra": list(FINESTRA), "eta0": ETA0, "banda": list(BANDA),
                                  "banda_conferma": list(BANDA_CONFERMA), "blocchi": BLOCCHI, "passi_blocco": PASSI_BLOCCO,
                                  "esclusi_tempi": ESCLUSI_TEMPI, "normuon_base": NORMUON_BASE}}
    ok = True
    try:
        cfg_file = trainer.carica_config(args.config)
        if cfg_file["formato"] != trainer.FORMATO_F1_2 or cfg_file["ottimizzatore"]["tipo"] != "adamw":
            raise ValueError("--config deve essere la config limite-vl-f1/2 del ramo AdamW")
        report["config_file"] = {"percorso": str(args.config), "sha256": provenance.sha256_file(args.config)}
        report["dati"] = f1_dati.verifica_file(args.dati, ["selezione.jsonl", "png/addestramento.tar"])
        scenes, report["selezione"] = f1_dati.scene_selezione(args.dati / "selezione.jsonl")
        report["ordine"] = f1_dati.verifica_ordine(args.dati, scenes, cfg_file)
        pngs = dati.carica_png(args.dati / "png/addestramento.tar", scenes)
        import pilota1_minibatch as mb
        from limite_vl.processing import LimiteVLProcessor

        if args.finto:
            import test_pilota1_collaudo as tc

            device = torch.device("cpu")
            model = tc.modello_finto({**cfg_file, "encoder": "siglip2"})
            processor = LimiteVLProcessor.from_pretrained(str(mb.VIOLETTO), patch_order=model.patch_order)
            init = args.out / "inizio-finto"
            model.save_adapter(str(init))
            sha = provenance.sha256_file(init / "vl_adapter.safetensors")
            cfg_a = cfg_segmento({**cfg_file, "inizializzazione": {"adapter_sha256": sha, "origine": "modello finto"}})
            report["inizializzazione"] = trainer.verifica_inizializzazione(cfg_a, init, projector_hidden=32)
        else:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA non disponibile")
            device = torch.device("cuda", 0)
            props = torch.cuda.get_device_properties(device)
            report["gpu"] = {"nome": props.name, "memoria_gib": round(props.total_memory / 2**30, 1),
                             "bus": getattr(props, "pci_bus_id", None)}
            import transformers

            report["versioni"] = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                                  "transformers": transformers.__version__}
            report["pesi"] = trainer.pesi(cfg_file)
            if not all(w["ok"] for w in report["pesi"]):
                raise RuntimeError(f"pesi non verificati: {report['pesi']}")
            init = args.parti_da
            cfg_a = cfg_segmento(cfg_file)
            report["inizializzazione"] = trainer.verifica_inizializzazione(cfg_a, init)
            model, processor, report["modello"] = trainer.modello_reale(cfg_a, device, adapter=init)
        total = len(dati.lotti(dati.ordine(scenes, cfg_a["seme"], cfg_a["epoche"]), cfg_a["esempi_per_passo"]))
        report["passi_del_run"] = total
        segs: dict[str, dict] = {}
        segs["A"] = segmento("adamw", cfg_a, model, processor, scenes, pngs, init, args.out, device, PASSI, log)
        segs["B0"] = segmento(f"normuon-{ETA0}", cfg_normuon(cfg_a, ETA0), model, processor, scenes, pngs, init, args.out,
                              device, PASSI, log)
        r0 = rapporto(segs["A"]["_steps"], segs["B0"]["_steps"])
        report["rapporto_B0"] = r0
        rule = regola(ETA0, r0["media_geometrica_A_su_B"], None)
        if rule["serve_conferma"]:
            segs["B1"] = segmento(f"normuon-{rule['eta1']}", cfg_normuon(cfg_a, rule["eta1"]), model, processor, scenes,
                                  pngs, init, args.out, device, PASSI, log)
            r1 = rapporto(segs["A"]["_steps"], segs["B1"]["_steps"])
            report["rapporto_B1"] = r1
            rule = regola(ETA0, r0["media_geometrica_A_su_B"], r1["media_geometrica_A_su_B"])
        report["regola"] = rule
        eta = rule["eta"]
        blocchi: dict[str, list[list[dict]]] = {"adamw": [], "normuon": []}
        for k in range(BLOCCHI):
            for ramo, cfg in (("adamw", cfg_a), ("normuon", cfg_normuon(cfg_a, eta))):
                s = segmento(f"costo-{ramo}-{k}", cfg, model, processor, scenes, pngs, init, args.out, device, PASSI_BLOCCO, log)
                segs[f"costo-{ramo}-{k}"] = s
                blocchi[ramo].append(s["_steps"])
        report["costo"] = costo_blocchi(blocchi)
        report["costo"]["segmenti_lunghi_secondi_mediana"] = {k: segs[k]["secondi_mediana"] for k in segs if not k.startswith("costo")}
        imp = [s["impronta_congelati"] for s in segs.values()]
        first = imp[0]
        lens = {}
        for s in segs.values():
            lens.setdefault(s["passi"], set()).add(s["sequenza"])
        report["controlli"] = {
            "segmenti_conformi": all(s["ok"] for s in segs.values()),
            "pesi_iniziali_uguali_al_file": all(s["impronta_addestrabili_iniziale"] == report["inizializzazione"]["impronta_tensori"]
                                                for s in segs.values()),
            "congelati_identici_in_tutti_i_segmenti": all(i[k]["prima"] == i[k]["dopo"] == first[k]["prima"] for i in imp for k in i),
            "stessa_sequenza_a_parita_di_passi": all(len(v) == 1 for v in lens.values()),
            "learning_rate_proposto": eta is not None and eta > 0}
        report["segmenti"] = {k: {kk: vv for kk, vv in s.items() if not kk.startswith("_")} for k, s in segs.items()}
        report["proposta"] = {"normuon_lr": eta, "rapporto_costo": report["costo"]["rapporto_normuon_su_adamw"]}
        ok = all(report["controlli"].values())
    except Exception as exc:
        report["errore"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        ok = False
    report["esito"] = "conforme" if ok else "non conforme"
    report["durata_s"] = round(time.time() - t0, 1)
    provenance.write_new_json(args.out / "calibrazione.json", json.loads(json.dumps(report, default=str)))
    print(json.dumps({k: report.get(k) for k in ("regola", "proposta", "controlli")}, ensure_ascii=False, default=str), flush=True)
    print(f"ESITO: {report['esito']} ({report['durata_s']} s) -> {args.out}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
