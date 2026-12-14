#!/usr/bin/env python3
"""Reiniezione riscalata nelle varianti C e F (docs/SCHEDA_PILOTA_1.md §21; incarico di Davide del 2026-12-04): a
parità di pesi iniziali e minibatch, la somma h + rms(h).detach() · r nei punti di reiniezione (VLConfig.aux_reinjection
"rms") migliora la probabilità che Violetto assegna alle risposte di riferimento al passo 12, rispetto alla somma
diretta h + r del collaudo 32113?

Le condizioni della serie f1-architetture-2 restano quelle del 32113: pesi iniziali del 32112, principale 24 con gli
ausiliari 8 e 16 dopo i blocchi 0 e 1 del decoder (C), principale 26 con 8, 16 e 24 dopo i blocchi 0, 1 e 2 (F), stessi
12 minibatch (192 esempi nello stesso ordine), schedule sui 3.605 passi, NorMuon sulle matrici e AdamW su bias,
delimitatori, γ e β, LayerNorm affini per patch prima del 2×2, SigLIP2 e proiettori in FP32, Violetto in BF16, encoder e
decoder congelati, MUDD e xSA nativi. Cambia soltanto la somma nei punti di reiniezione; i riferimenti a somma diretta
sono i checkpoint e le misure del 32113 e della diagnosi 32131.

Sottocomandi:
- `configura --configs config/runs --out config/runs` (Mac): config/runs/f1-architetture-2-rms-{C,F}.json, formato
  limite-vl-f1/5, uguali alla serie 2 salvo `formato` e `reiniezione: "rms"` (stessi pesi iniziali e stesso sha256).
- `collaudo --configs config/runs --iniziali outputs/f1-architetture-2/iniziale --diretto COLLAUDO32113 --dati
  data/f1/mm-1 --insiemi data/pilota-1/insiemi-1 --out OUT` (GPU). Encoder e decoder si caricano una volta; per
  variante:
  1. config RMS uguale alla serie 2 salvo formato e reiniezione; config della serie 2 con lo sha256 registrato dal
     32113; pesi iniziali con lo sha256 delle config, del record del 32112 e del 32113, modalità diversa ammessa
     perché le uscite dei rami reiniettati sono a zero; mix, ordine registrato e primi 12 lotti uguali a consumati.tsv
     del 32113;
  2. passo zero: logit (in valutazione e in addestramento), embedding, x0, uscite dei blocchi e tap del MUDD uguali bit
     per bit a quelli della variante a somma diretta coi pesi iniziali, sul lotto diagnostico del 32113 (griglia
     rettangolare, padding, una riga con due immagini);
  3. formula sul modello vero con residui non nulli (seconde matrici N(0, σ²)): lo stato scritto dopo il blocco
     assegnato è bf16(h + rms(h) · r) nelle posizioni immagine, con i residui armati dal modello, e resta uguale fuori;
     perturbazione di un ramo alla volta (x0 uguale, prima differenza dopo il blocco assegnato); solo testo uguale a
     Violetto; generazione con la cache contro forward completo con residui non nulli, una reiniezione nel prefill;
  4. 12 passi del trainer (addestra con max_passi): impronta iniziale uguale al file, ordine effettivo (consumati.tsv)
     uguale al 32113, una reiniezione per passo e blocco, gradienti e aggiornamenti attesi dei rami
     (f1_architetture.analisi_passi), loss e gradiente del principale al passo 0 uguali al 32113 (forward identico),
     encoder e decoder invariati e con le impronte registrate dal 32113;
  5. checkpoint del passo 12 con aux_reinjection "rms" in vl_config.json, ricaricato con gli stessi logit; il modello
     a somma diretta lo rifiuta e il modello RMS rifiuta il checkpoint del 32113;
  6. costo: secondi per passo, memoria di picco, latenze di prefill sugli stessi ingressi del 32113.
  -> OUT/collaudo.json, OUT/trainer/<X>/ (registri e checkpoint). Esce con 1 se un controllo fallisce.
- `confronto --diretta DIAG32131 --rms DIAG --collaudo OUT --campione FILE --out DIR` (CPU, dopo la diagnosi di
  scripts/f1_architetture_diagnosi.py sulla serie f1-architetture-2-rms): la regola registrata nella scheda §21 prima
  dei job. Per C e F separatamente, per esempio d = NLL_diretta − NLL_RMS con tutti i rami accesi (NLL media sui token
  della risposta, EOS incluso; NLL_diretta = condizioni.ripetizione.loss_rif del 32131), abbinati per variante,
  pacchetto e ID; media, mediana, conteggi per segno e intervallo bootstrap appaiato al 95% della media, ricampionando
  gli esempi entro gli strati del campione (SEME_BOOTSTRAP, RICAMPIONAMENTI). Decisione: intervallo tutto sopra zero e
  controlli tecnici superati -> RMS; tutto sotto zero -> somma diretta; zero dentro -> inconcludente.
  -> DIR/confronto.json, DIR/d_per_esempio.tsv.

Solo in job SLURM (slurm/f1_reiniezione_rms_*.sbatch); le funzioni, con modelli piccoli, si provano su CPU in
tests/test_f1_reiniezione_rms.py (il collaudo intero su CPU, con diagnosi e confronto, è alla revisione 5410c38).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from limite_vl import provenance  # noqa: E402

import f1_architetture as FA  # noqa: E402

SERIE_RMS = "f1-architetture-2-rms"
SERIE_DIRETTA = FA.NOME_LN  # f1-architetture-2
VARIANTI_RMS = ("C", "F")
MODO = "rms"
JOB_PESI_INIZIALI, JOB_DIRETTO, JOB_DIAGNOSI_DIRETTA = 32112, 32113, 32131
PASSI_COLLAUDO = 12
SIGMA_FORMULA = FA.SIGMA_PERTURBAZIONE  # seconde matrici N(0, σ²) per la prova della formula sul modello vero
# Passo 0 contro il 32113 (stessi lotti, forward identico): la loss è uguale bit per bit fra i job 32110 e 32113 in tutte
# e sei le varianti, le norme del gradiente del principale no (backward bf16 non deterministico su GPU: |Δ| relativa
# fino a 6,4e-4, variante E). Tolleranze relative: loss 1e-6, gradiente del principale 5e-3 (circa 8 volte il massimo).
TOLLERANZA_PASSO_ZERO_LOSS = 1e-6
TOLLERANZA_PASSO_ZERO_GRADIENTE = 5e-3
# regola registrata (scheda §21): bootstrap appaiato stratificato della media di d
SEME_BOOTSTRAP = 20261205
RICAMPIONAMENTI = 100_000
LIVELLO = 0.95
TOLLERANZA_RIPRODUZIONE = 1e-3  # |Δ NLL| massima fra la NLL diretta riottenuta e quella del 32131 (stesso codice)


def nome_config(x: str, serie: str = SERIE_RMS) -> str:
    return f"{serie}-{x}.json"


def config_rms(cfg_diretta: dict) -> dict:
    """Config limite-vl-f1/5 con la reiniezione riscalata dalla config della serie 2 (limite-vl-f1/4): stesse chiavi e
    stessi valori, compresi i pesi iniziali, più `reiniezione: "rms"`."""
    import pilota1_addestramento as trainer

    if cfg_diretta["formato"] != trainer.FORMATO_F1_4:
        raise ValueError(f"config della serie 2 attesa in {trainer.FORMATO_F1_4}, trovata {cfg_diretta['formato']}")
    return trainer.valida_config({**cfg_diretta, "formato": trainer.FORMATO_F1_5, "reiniezione": MODO})


def cmd_configura(args) -> int:
    import f1_livello as FL
    import pilota1_addestramento as trainer

    paths = {x: args.out / nome_config(x) for x in VARIANTI_RMS}
    provenance.refuse_existing(*paths.values())
    for x, path in paths.items():
        prec = trainer.carica_config(args.configs / FA.nome_config(x, SERIE_DIRETTA))
        cfg = config_rms(prec)
        diverse = FL.chiavi_diverse({"diretta": prec, "rms": cfg})
        if diverse != ["formato", "reiniezione"]:
            raise ValueError(f"{x}: la config RMS differisce dalla serie 2 in {diverse}")
        path.write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{path}: sha256 {provenance.sha256_file(path)}")
    return 0


# ---------------------------------------------------------------- prove sul modello vero (provate su CPU)

def verifica_formula(model, batch: dict) -> dict:
    """Un forward senza gradiente in eval() con i residui armati dal modello (catturati dopo l'hook degli embedding) e
    l'uscita di ogni blocco di reiniezione prima e dopo l'hook del modello. Per blocco: stato scritto nelle posizioni
    immagine uguale bit per bit a bf16(h + rms(h) · r) (modalità rms) o bf16(h + r) (diretta), calcolati qui in modo
    indipendente; posizioni fuori dalle immagini invariate; misure di RMS e di elementi cambiati, anche per la somma
    diretta degli stessi residui (ipotetica)."""
    import torch

    from limite_vl.processing import IMAGE_PAD_ID

    cat: dict = {"armati": None, "prima": {}, "dopo": {}}
    hooks = [model.language_model.get_input_embeddings().register_forward_hook(
        lambda m, a, o: cat.__setitem__("armati", {k: ((w[0].clone(), w[1].clone()), r.detach().clone())
                                                   for k, (w, r) in model._armed.items()}))]
    layers = model.language_model.model.layers
    rein = sorted(d for _, d in model.aux if d != "ingresso")
    for d in rein:
        hooks.append(layers[d].register_forward_hook(
            lambda m, a, o, d=d: cat["prima"].__setitem__(d, o[0].detach().clone()), prepend=True))
        hooks.append(layers[d].register_forward_hook(lambda m, a, o, d=d: cat["dopo"].__setitem__(d, o[0].detach().clone())))
    try:
        if any(m.training for m in model.modules()):
            model.eval()
        with torch.no_grad():
            model(**{k: v for k, v in batch.items() if k != "labels"})
    finally:
        for h in hooks:
            h.remove()
    img = batch["input_ids"] == IMAGE_PAD_ID
    where = img.nonzero(as_tuple=True)
    modo = model.config.aux_reinjection
    out = {"modalita": modo, "blocchi": {}}
    ok = cat["armati"] is not None and sorted(cat["armati"]) == rein
    for d in rein:
        (rows, cols), r = cat["armati"][d]
        prima, dopo = cat["prima"][d], cat["dopo"][d]
        h = prima[rows, cols]
        h32, r32 = h.float(), r.float()
        scala = h32.pow(2).mean(dim=-1, keepdim=True).sqrt()
        agg = scala * r32 if modo == "rms" else r32
        attesa = (h32 + agg).to(h.dtype)
        diretta = (h32 + r32).to(h.dtype)
        scritto = dopo[rows, cols]
        fuori = ~img
        cambiati = scritto != h
        rms = lambda t: float(t.float().pow(2).mean().sqrt()) if t.numel() else 0.0  # noqa: E731
        blocco = {"posizioni": int(rows.numel()), "posizioni_come_la_maschera": bool(torch.equal(rows, where[0])
                                                                                    and torch.equal(cols, where[1])),
                  "stato_scritto_uguale_alla_formula": bool(torch.equal(scritto, attesa)),
                  "fuori_dalle_immagini_invariato": bool(torch.equal(dopo[fuori], prima[fuori])),
                  "rms_stato": rms(h32), "rms_ramo": rms(r32), "rms_aggiornamento": rms(agg),
                  "scala_mediana": float(scala.median()), "scala_min": float(scala.min()), "scala_max": float(scala.max()),
                  "frazione_elementi_cambiati": int(cambiati.sum()) / cambiati.numel(),
                  "rms_scritta": rms(scritto.float() - h32),
                  "frazione_elementi_cambiati_somma_diretta": int((diretta != h).sum()) / cambiati.numel(),
                  "diverso_dalla_somma_diretta": not bool(torch.equal(scritto, diretta))}
        blocco["quota_scritta"] = blocco["rms_scritta"] / blocco["rms_aggiornamento"] if blocco["rms_aggiornamento"] else None
        ok = ok and blocco["posizioni_come_la_maschera"] and blocco["stato_scritto_uguale_alla_formula"] \
            and blocco["fuori_dalle_immagini_invariato"]
        out["blocchi"][str(d)] = blocco
    out["ok"] = bool(ok)
    return out


def leggi_consumati(path: Path) -> list[tuple[int, str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] != "passo\tscena":
        raise ValueError(f"{path}: intestazione {lines[:1]}")
    return [(int(a), b) for a, b in (ln.split("\t") for ln in lines[1:])]


def confronto_passi(rms: list[dict], diretti: list[dict], rami: list[int]) -> dict:
    """Per passo, dai registri dei due trainer: loss, norma globale prima del clipping e fattore di clipping, gradiente
    e aggiornamento delle matrici del principale e dei rami."""
    nomi = ["projector.fc1.weight", "projector.fc2.weight"] + [
        f"aux_projectors.{b}.{t}" for b in rami for t in ("fc1.weight", "fc2.weight", "fc2.bias")]
    serie = {}
    for nome_serie, passi in (("rms", rms), ("diretta", diretti)):
        serie[nome_serie] = {
            "loss": [r["loss"] for r in passi],
            "norma_gradiente_globale": [r["norma_gradiente"] for r in passi],
            "fattore_clipping": [min(1.0, 1.0 / r["norma_gradiente"]) if r["norma_gradiente"] else 1.0 for r in passi],
            "gradiente": {n: [r["norme_gradiente_tensori"].get(n) for r in passi] for n in nomi},
            "aggiornamento": {n: [r["norma_aggiornamento_tensori"].get(n) for r in passi] for n in nomi}}
    return serie


def cmd_collaudo(args, device=None) -> int:
    """device: CUDA 0 nel job; un altro dispositivo solo nel collaudo finto dei test CPU (alla revisione 5410c38)."""
    import torch
    from safetensors.torch import load_file

    import f1_livello as FL
    import pilota1_addestramento as trainer
    from limite_vl import f1_dati
    from limite_vl import pilota1_dati as dati
    from limite_vl.modeling import ADAPTER_CONFIG, ADAPTER_WEIGHTS, AUX_INPUT

    t0 = time.time()
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    device = torch.device("cuda", 0) if device is None else torch.device(device)
    cuda = device.type == "cuda"
    varianti = tuple(getattr(args, "varianti", None) or VARIANTI_RMS)

    def svuota() -> None:
        if cuda:
            torch.cuda.empty_cache()

    res: dict = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT), "gpu": trainer.gpu(),
                 "versioni": {"torch": torch.__version__, "cuda": torch.version.cuda}, "dispositivo": str(device),
                 "serie": SERIE_RMS, "serie_diretta": SERIE_DIRETTA, "modalita": MODO, "varianti": list(varianti),
                 "formula": "h_out = bf16(h32 + sqrt(mean(h32.detach()², canali)) · r32), solo posizioni immagine",
                 "tolleranze": {"passo_zero_stesso_job": 0.0, "passo_zero_32113_loss_relativa": TOLLERANZA_PASSO_ZERO_LOSS,
                                "passo_zero_32113_gradiente_relativa": TOLLERANZA_PASSO_ZERO_GRADIENTE,
                                "cache": FA.TOLLERANZA_CACHE},
                 "perturbazione": {"sigma_formula": SIGMA_FORMULA, "sigma_cache": FA.SIGMA_CACHE,
                                   "seme": FA.SEME_PERTURBAZIONE}}
    controlli: dict[str, bool] = {}
    per_variante: dict[str, dict] = {x: {} for x in varianti}
    falliti: dict[str, list[str]] = {x: [] for x in varianti}

    def segna(x: str | None, nome: str, ok: bool) -> None:
        controlli[f"{x}_{nome}" if x else nome] = bool(ok)
        if x and not ok:
            falliti[x].append(nome)

    try:
        files = {x: args.configs / nome_config(x) for x in varianti}
        files_d = {x: args.configs / FA.nome_config(x, SERIE_DIRETTA) for x in varianti}
        cfgs = {x: trainer.carica_config(f) for x, f in files.items()}
        cfgs_d = {x: trainer.carica_config(f) for x, f in files_d.items()}
        res["config"] = {x: {"file": str(files[x]), "sha256": provenance.sha256_file(files[x]),
                             "diretta": str(files_d[x]), "diretta_sha256": provenance.sha256_file(files_d[x])}
                         for x in varianti}
        rep_d = json.loads((args.diretto / "collaudo.json").read_text(encoding="utf-8"))
        res["diretto"] = {"collaudo": str(args.diretto), "job": rep_d.get("job_id"), "esito": rep_d.get("esito"),
                          "collaudo_sha256": provenance.sha256_file(args.diretto / "collaudo.json")}
        segna(None, "collaudo_diretto_conforme_della_serie_2", rep_d.get("esito") == "conforme"
              and rep_d.get("serie") == SERIE_DIRETTA)
        for x in varianti:
            segna(x, "config_rms_uguale_alla_serie_2_salvo_formato_e_reiniezione",
                  FL.chiavi_diverse({"d": cfgs_d[x], "r": cfgs[x]}) == ["formato", "reiniezione"]
                  and cfgs[x]["formato"] == trainer.FORMATO_F1_5 and cfgs[x]["reiniezione"] == MODO
                  and cfgs[x]["rami_ausiliari"] == FA.rami_json(x) and cfgs[x]["vision_feature_block"] == FA.VARIANTI[x][0])
            segna(x, "config_diretta_uguale_a_quella_del_32113",
                  rep_d["config"][x]["sha256"] == res["config"][x]["diretta_sha256"])

        # pesi iniziali (job 32112): sha256 delle config, del record e del 32113; modalità diversa con uscite nulle
        record_path = args.iniziali.parent / f"{args.iniziali.name}.json"
        record = json.loads(record_path.read_text(encoding="utf-8"))
        ini = {x: trainer.verifica_inizializzazione(cfgs[x], args.iniziali / x) for x in varianti}
        res["inizializzazione"] = {"record": str(record_path), "record_sha256": provenance.sha256_file(record_path),
                                   "record_job": record.get("job_id"), "record_esito": record.get("esito"),
                                   "varianti": {x: {k: v[k] for k in ("cartella", "adapter_sha256", "impronta_tensori",
                                                                      "reiniezione")} for x, v in ini.items()}}
        for x in varianti:
            segna(x, "pesi_iniziali_del_32112_e_del_32113", record.get("esito") == "conforme"
                  and record["varianti"][x]["adapter_sha256"] == ini[x]["adapter_sha256"]
                  == rep_d["inizializzazione"]["varianti"][x]["adapter_sha256"]
                  and ini[x]["impronta_tensori"] == rep_d["inizializzazione"]["varianti"][x]["impronta_tensori"])
            segna(x, "pesi_iniziali_con_uscite_dei_rami_reiniettati_nulle",
                  ini[x]["reiniezione"] == {"pesi_iniziali": "diretta", "config": MODO,
                                            "uscite_dei_rami_reiniettati_nulle": True})
        file_ini = {x: load_file(str(args.iniziali / x / ADAPTER_WEIGHTS)) for x in varianti}

        # mix, ordine e lotti del collaudo, contro consumati.tsv del 32113
        cfg0 = cfgs[varianti[0]]
        nomi_dati = ["selezione.jsonl", "png/addestramento.tar", "ordine.tsv"]
        dati_f1 = f1_dati.verifica_file(args.dati, nomi_dati)
        scenes, counts = f1_dati.scene_selezione(args.dati / "selezione.jsonl")
        ordine = {x: f1_dati.verifica_ordine(args.dati, scenes, c) for x, c in cfgs.items()}
        batches = dati.lotti(dati.ordine(scenes, cfg0["seme"], cfg0["epoche"]), cfg0["esempi_per_passo"])
        res["mix"] = {"cartella": str(args.dati), "manifest_sha256": dati_f1["manifest_sha256"], "conteggi": counts,
                      "ordine": ordine[varianti[0]], "esposizioni": sum(len(b) for b in batches), "passi": len(batches),
                      "esempi_dei_passi_del_collaudo": sum(len(b) for b in batches[:PASSI_COLLAUDO])}
        segna(None, "mix_57676_esposizioni_in_3605_passi", (res["mix"]["esposizioni"], len(batches)) == (FA.ESPOSIZIONI, FA.PASSI))
        attesi = [(i, n) for i, b in enumerate(batches[:PASSI_COLLAUDO]) for n in b]
        cons_d = {x: leggi_consumati(args.diretto / "trainer" / x / "consumati.tsv") for x in varianti}
        for x in varianti:
            segna(x, "lotti_del_collaudo_uguali_ai_consumati_del_32113", cons_d[x] == attesi
                  and ordine[x] == ordine[varianti[0]])
        by_name = {s["scena"]: s for s in scenes}
        primi = [by_name[n] for b in batches[:PASSI_COLLAUDO] for n in b]
        pngs = dati.carica_png(args.dati / "png/addestramento.tar", primi)

        # encoder e decoder una volta (variante C a somma diretta coi suoi pesi iniziali)
        model0, processor, info0 = trainer.modello_reale(cfgs_d[varianti[0]], device, adapter=args.iniziali / varianti[0])
        res["modello"] = info0
        lm, vision = model0.language_model, model0.vision
        model0.remove_hooks()
        del model0
        svuota()
        percorsi = (info0.get("violetto", "-"), info0.get("snapshot_encoder", "-"))
        # ingressi diagnostici del 32113 (stessa scelta sugli stessi primi 192 esempi)
        sel = FA.scegli_diagnostici(primi, pngs)
        rett, (s1, s2) = sel["rettangolare"], sel["due"]
        ex_rett = dati.esempio(processor, pngs[rett["scena"]], rett["domanda"], rett["risposta"], cfg0["contratto"])
        ex_due = FA.esempio_due_immagini(processor, pngs[s1["scena"]], pngs[s2["scena"]], FA.DOMANDA_DUE_IMMAGINI,
                                         FA.RISPOSTA_DUE_IMMAGINI, cfg0["contratto"])
        diag = FA.lotto_su(trainer.collate([ex_rett, ex_due]), device)
        prompt_due = FA.esempio_due_immagini(processor, pngs[s1["scena"]], pngs[s2["scena"]], FA.DOMANDA_DUE_IMMAGINI,
                                             None, cfg0["contratto"])
        rows_l, images_l, _ = trainer.pacchetto_valutazione(FA.PACCHETTO_LUNGO, args.dati, args.insiemi)
        lunga = max(rows_l, key=lambda r: (lambda g: g[0] * g[1])(FA.patch_png(images_l[r["immagine"]])))
        prompt_lungo = dati.esempio(processor, images_l[lunga["immagine"]], lunga["domanda"], None, cfg0["contratto"])
        latenza_in = {f: dati.esempio(processor, pngs[s["scena"]], s["domanda"], None, cfg0["contratto"])
                      for f, s in sel["famiglie"].items()}
        latenza_in["plotqa_lungo"] = prompt_lungo
        testo = FA.lotto_su({"input_ids": torch.as_tensor(FA.esempio_testo(processor, FA.DOMANDA_TESTO, cfg0["contratto"])
                                                          .input_ids, dtype=torch.long)[None]}, device)
        diag_32113 = rep_d.get("ingressi_diagnostici", {})
        res["ingressi_diagnostici"] = {"scene": [rett["scena"], s1["scena"], s2["scena"]],
                                       "griglie": diag["spatial_shapes"].tolist(), "token": list(diag["input_ids"].shape),
                                       "plotqa_lungo": lunga["id"]}
        segna(None, "ingressi_diagnostici_uguali_al_32113",
              diag_32113.get("lotto", {}).get("scene") == res["ingressi_diagnostici"]["scene"]
              and diag_32113.get("lotto", {}).get("griglie") == res["ingressi_diagnostici"]["griglie"]
              and diag_32113.get("plotqa_lungo", {}).get("id") == lunga["id"])
        logit_testo_violetto = FA.logit_su_lm(lm, testo)
        impronta_iniziale = {k: trainer.impronta_sintetica(trainer.impronta(m)) for k, m in
                             (("vision", vision), ("language_model", lm))}
        segna(None, "impronte_dei_congelati_uguali_al_32113_all_inizio",
              impronta_iniziale == rep_d.get("impronta_congelati", {}).get("inizio"))

        checkpoint: dict[str, Path] = {}
        for x in varianti:
            pv = per_variante[x]
            print(f"=== variante {x} ({MODO}): principale {FA.VARIANTI[x][0]}, rami {FA.rami_json(x)}", flush=True)
            # riferimento a somma diretta coi pesi iniziali, poi il modello RMS sugli stessi pesi
            m_d = FA.costruisci(cfgs_d[x], lm, vision, device, adapter=args.iniziali / x, controlla_blocco=True,
                                percorsi=percorsi)
            tr_d = FA.cattura(m_d, diag, "eval")
            train_d = FA.logit_su(m_d, diag, "train")
            m_d.remove_hooks()
            del m_d
            svuota()
            model = FA.costruisci(cfgs[x], lm, vision, device, adapter=args.iniziali / x, controlla_blocco=False,
                                  percorsi=percorsi)
            rami = [b for b, _ in model.aux]
            rein = sorted(d for _, d in model.aux if d != AUX_INPUT)
            segna(x, "modello_con_reiniezione_rms", model.config.aux_reinjection == MODO and rein == sorted(
                d for _, d in FA.VARIANTI[x][1]))
            segna(x, "adapter_uguale_ai_pesi_iniziali", FL.adapter_uguali(FL.adapter_cpu(model), file_ini[x]))
            model.set_trainable("f1")
            trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
            pv["parametri_addestrabili"] = sum(p.numel() for _, p in trainable)
            segna(x, "addestrabili_solo_adapter", {n for n, _ in trainable} == model.adapter_parameter_names())
            segna(x, "backbone_congelati", not any(p.requires_grad for p in lm.parameters())
                  and not any(p.requires_grad for p in vision.parameters()))
            opt, _, groups = trainer.costruisci_ottimizzatore(cfgs[x], trainable, FA.PASSI, device)
            eff = trainer.gruppi_effettivi(opt, trainable, groups)
            matrici = sorted(trainer.matrici_adapter(FA.rami_json(x)))
            segna(x, "ogni_tensore_in_un_solo_gruppo_e_normuon_sulle_matrici", eff["una_volta"] and sorted(
                n for n, o in groups.items() if o == "normuon") == matrici
                  and all(o == "adamw" for n, o in groups.items() if n not in matrici))
            segna(x, "gamma_e_beta_in_adamw_senza_weight_decay", eff["norm_apprese_in_adamw_senza_weight_decay"]
                  and sorted(eff["norm_apprese"]) == sorted(FA.nomi_norm(x)))
            del opt
            # passo zero contro la somma diretta
            tr = FA.cattura(model, diag, "eval")
            conf = FA.confronta_tracce(tr_d, tr)
            train_r = FA.logit_su(model, diag, "train")
            pv["passo_zero"] = {"eval": FA.sintesi_traccia(conf),
                                "train_logit": FA.differenze(train_d, train_r, tr["img_mask"])}
            segna(x, "passo_zero_logit_uguali_alla_somma_diretta",
                  conf["logit"]["uguali"] and pv["passo_zero"]["train_logit"]["uguali"] and conf["embedding"]["uguali"]
                  and conf["x0"]["uguali"] and conf["prima_uscita_diversa"] is None
                  and all(d["uguali"] for site in conf["mudd"].values() for d in site.values()))
            del conf, tr_d, train_d
            # formula con residui non nulli, sul lotto diagnostico e sul PlotQA lungo
            formula = {}
            for nome, b in (("lotto_diagnostico", diag),
                            ("plotqa_lungo", FA.lotto_su(trainer.collate([prompt_lungo]), device))):
                with FA.perturbato(model, rami, sigma=SIGMA_FORMULA):
                    formula[nome] = verifica_formula(model, b)
            pv["formula"] = formula
            segna(x, "formula_rms_sul_modello_vero", all(v["ok"] for v in formula.values()))
            # perturbazione di un ramo alla volta
            pert = {}
            for b, dest in model.aux:
                with FA.perturbato(model, [b]):
                    tp = FA.cattura(model, diag, "eval")
                c = FA.confronta_tracce(tr, tp)
                del tp
                esito = FA.esito_perturbazione(model, b, dest, c)
                pert[str(b)] = {"inserimento": dest, "controlli": esito, "differenze": FA.sintesi_traccia(c)}
                segna(x, f"perturbazione_ramo_{b}_dopo_blocco_{dest}", esito["ok"])
            pv["perturbazioni"] = pert
            del tr
            # solo testo, cache contro forward completo con residui non nulli
            segna(x, "solo_testo_uguale_a_violetto", FL.uguali(FA.logit_su(model, testo, "eval"), logit_testo_violetto))
            cache = {}
            for nome, ex in (("due_immagini", prompt_due), ("plotqa_lungo", prompt_lungo)):
                with FA.perturbato(model, rami, sigma=FA.SIGMA_CACHE):
                    p = FA.parita_cache(model, ex, device)
                n_img = p["token_immagine_prompt"]
                p["reiniezioni_una_volta_nel_prefill"] = all(
                    sorted(r[0] for r in p[k]) == rein and all(r[1] == n_img for r in p[k])
                    for k in ("reiniezioni_generazione", "reiniezioni_forward"))
                p.pop("logit_cache")
                p.pop("sequenza")
                cache[nome] = p
                segna(x, f"cache_contro_forward_{nome}", p["entro_tolleranza"] and p["token_uguali_salvo_quasi_pareggi"]
                      and p["reiniezioni_una_volta_nel_prefill"])
            pv["cache"] = cache
            segna(x, "adapter_invariato_prima_dei_passi", FL.adapter_uguali(FL.adapter_cpu(model), file_ini[x]))
            pv["latenza"] = FA.latenze(model, latenza_in, device, decodifica="plotqa_lungo")
            svuota()
            # 12 passi del trainer
            run_dir = args.out / "trainer" / x
            run_dir.mkdir(parents=True)
            model.reinjection_log.clear()
            out = trainer.addestra(model, processor, scenes, pngs, cfgs[x], run_dir, device, max_passi=PASSI_COLLAUDO,
                                   log=lambda s: print(s, flush=True))
            passi = dati.leggi_jsonl(run_dir / "passi.jsonl")
            passi_d = dati.leggi_jsonl(args.diretto / "trainer" / x / "passi.jsonl")
            pv["trainer"] = {"ok": out["ok"], "congelati_identici": out["congelati_identici"],
                             "impronta_iniziale_uguale_al_file": out["impronta_addestrabili_iniziale"] == ini[x]["impronta_tensori"],
                             "passi": len(passi), "gruppi_effettivi": out["gruppi_effettivi"],
                             "reiniezioni_per_blocco": {str(d): sum(1 for r in model.reinjection_log if r[0] == d) for d in rein}}
            segna(x, "trainer_passi_conformi", out["ok"] and all(out["congelati_identici"].values())
                  and pv["trainer"]["impronta_iniziale_uguale_al_file"] and len(passi) == PASSI_COLLAUDO)
            segna(x, "una_reiniezione_per_passo_e_blocco",
                  all(v == PASSI_COLLAUDO for v in pv["trainer"]["reiniezioni_per_blocco"].values()))
            segna(x, "ordine_effettivo_uguale_al_32113", leggi_consumati(run_dir / "consumati.tsv") == cons_d[x]
                  and (run_dir / "consumati.tsv").read_bytes() == (args.diretto / "trainer" / x / "consumati.tsv").read_bytes())
            pv["gradienti"] = FA.analisi_passi(passi, cfgs[x], rami)
            segna(x, "gradienti_e_aggiornamenti_attesi", pv["gradienti"]["ok"])
            pv["confronto_passi"] = confronto_passi(passi, passi_d, rami)
            rel = lambda a, b: abs(a - b) / abs(b) if b else abs(a)  # noqa: E731
            principale = ("projector.fc1.weight", "projector.fc2.weight")
            pv["passo_zero_contro_32113"] = {
                "loss": [passi[0]["loss"], passi_d[0]["loss"]],
                "gradiente_principale": {n: [passi[0]["norme_gradiente_tensori"][n], passi_d[0]["norme_gradiente_tensori"][n]]
                                         for n in principale},
                "lr_uguali_in_tutti_i_passi": all(r["lr_tensori"] == q["lr_tensori"] for r, q in zip(passi, passi_d))}
            segna(x, "loss_e_gradiente_del_principale_al_passo_0_uguali_al_32113",
                  rel(passi[0]["loss"], passi_d[0]["loss"]) <= TOLLERANZA_PASSO_ZERO_LOSS
                  and all(rel(*v) <= TOLLERANZA_PASSO_ZERO_GRADIENTE for v in pv["passo_zero_contro_32113"]["gradiente_principale"].values())
                  and pv["passo_zero_contro_32113"]["lr_uguali_in_tutti_i_passi"] and len(passi_d) == PASSI_COLLAUDO)
            pv["tempi"] = FA.tempi_passi(passi)
            pv["tempi_32113"] = rep_d["per_variante"][x].get("tempi")
            segna(x, "nessun_gradiente_nei_backbone", all(p.grad is None for p in lm.parameters())
                  and all(p.grad is None for p in vision.parameters()))
            # checkpoint del passo 12
            ck = trainer.ultimo_checkpoint(run_dir)
            checkpoint[x] = ck
            vl_ck = json.loads((ck / ADAPTER_CONFIG).read_text(encoding="utf-8"))
            prima = FA.logit_su(model, diag, "eval")
            addestrato = FL.adapter_cpu(model)
            model.remove_hooks()
            del model
            svuota()
            nuovo = FA.costruisci(cfgs[x], lm, vision, device, adapter=ck, controlla_blocco=True, percorsi=percorsi)
            dopo = FA.logit_su(nuovo, diag, "eval")
            pv["checkpoint"] = {"cartella": str(ck), "passo": ck.name, "vl_config_reiniezione": vl_ck.get("aux_reinjection"),
                                "vl_config_rami": vl_ck.get("vision_aux"), "vl_config_blocco": vl_ck.get("vision_feature_block"),
                                "vl_adapter_sha256": provenance.sha256_file(ck / ADAPTER_WEIGHTS),
                                "diff_logit": FL.diff_max(prima, dopo)}
            segna(x, "checkpoint_del_passo_12_con_la_modalita_rms_ricaricato_con_gli_stessi_logit",
                  ck.name == f"passo-{PASSI_COLLAUDO:06d}" and vl_ck.get("aux_reinjection") == MODO
                  and FL.uguali(prima, dopo) and FL.adapter_uguali(FL.adapter_cpu(nuovo), addestrato)
                  and (vl_ck.get("vision_aux") or []) == FA.rami_json(x) and vl_ck.get("vision_feature_block") == FA.VARIANTI[x][0])
            ck_d = trainer.ultimo_checkpoint(args.diretto / "trainer" / x)
            pv["rifiuti"] = {"rms_rifiuta_il_checkpoint_del_32113": FL.raises(lambda: nuovo.load_adapter(str(ck_d)), ValueError)}
            nuovo.remove_hooks()
            del nuovo
            m_d = FA.costruisci(cfgs_d[x], lm, vision, device, percorsi=percorsi)
            pv["rifiuti"]["diretta_rifiuta_il_checkpoint_rms"] = FL.raises(lambda: m_d.load_adapter(str(ck)), ValueError)
            m_d.remove_hooks()
            del m_d
            segna(x, "rifiuto_incrociato_dei_checkpoint_fra_le_due_modalita", all(pv["rifiuti"].values()))
            svuota()
            pv["pronta"] = not falliti[x]
            print(f"variante {x}: {'conforme' if pv['pronta'] else 'non conforme: ' + ', '.join(falliti[x])}", flush=True)
        impronta_finale = {k: trainer.impronta_sintetica(trainer.impronta(m)) for k, m in
                           (("vision", vision), ("language_model", lm))}
        res["impronta_congelati"] = {"inizio": impronta_iniziale, "fine": impronta_finale,
                                     "32113": rep_d.get("impronta_congelati")}
        segna(None, "encoder_e_decoder_identici_a_fine_collaudo", impronta_iniziale == impronta_finale)
        res["tabella"] = {x: {"parametri_addestrabili": per_variante[x]["parametri_addestrabili"],
                              "memoria_picco_gib": per_variante[x]["tempi"]["memoria_picco_gib"],
                              "memoria_picco_gib_32113": (per_variante[x]["tempi_32113"] or {}).get("memoria_picco_gib"),
                              "s_passo_mediana": per_variante[x]["tempi"]["mediana_s"],
                              "s_passo_mediana_32113": (per_variante[x]["tempi_32113"] or {}).get("mediana_s"),
                              "prefill_s": {k: v["mediana_s"] for k, v in per_variante[x]["latenza"].items() if k != "decodifica"},
                              "prefill_s_32113": {k: v["mediana_s"] for k, v in rep_d["per_variante"][x].get("latenza", {}).items()
                                                  if k != "decodifica"},
                              "checkpoint": str(checkpoint[x])} for x in varianti}
    except Exception as exc:  # noqa: BLE001 - l'errore va nel record
        res["errore"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    for x in varianti:
        if "pronta" not in per_variante[x]:
            falliti[x].append("collaudo interrotto prima della fine della variante")
        comuni = [k for k, v in controlli.items() if not v and not any(k.startswith(f"{y}_") for y in varianti)]
        if comuni:
            falliti[x].append("controlli comuni falliti: " + ", ".join(comuni))
        per_variante[x]["conforme"] = not falliti[x]
    res["per_variante"] = per_variante
    res["controlli"] = controlli
    res["falliti"] = {x: v for x, v in falliti.items() if v}
    res["durata_s"] = round(time.time() - t0, 1)
    res["esito"] = "conforme" if controlli and all(controlli.values()) and "errore" not in res else "non conforme"
    provenance.write_new_json(args.out / "collaudo.json", res)
    print(json.dumps({"controlli_falliti": [k for k, v in controlli.items() if not v], "errore": res.get("errore"),
                      "tabella": res.get("tabella")}, ensure_ascii=False, indent=1, default=str))
    print(f"ESITO: {res['esito']} ({res['durata_s']} s) -> {args.out / 'collaudo.json'}", flush=True)
    return 0 if res["esito"] == "conforme" else 1


# ---------------------------------------------------------------- regola registrata (scheda §21)

def bootstrap_stratificato(d: list[float], strati: list[str], seme: int = SEME_BOOTSTRAP,
                           ricampionamenti: int = RICAMPIONAMENTI, livello: float = LIVELLO) -> dict:
    """Intervallo percentile della media di d: in ogni ricampionamento, per ogni strato, tanti esempi quanti ne ha,
    estratti con reimmissione fra i suoi; la media è su tutti gli esempi (peso uguale). numpy.random.default_rng(seme),
    un generatore nuovo per ogni chiamata."""
    import numpy as np

    v = np.asarray(d, dtype=np.float64)
    gruppi = {}
    for i, s in enumerate(strati):
        gruppi.setdefault(s, []).append(i)
    rng = np.random.default_rng(seme)
    somme = np.zeros(ricampionamenti, dtype=np.float64)
    for s in sorted(gruppi):
        idx = np.asarray(gruppi[s])
        scelte = rng.integers(0, len(idx), size=(ricampionamenti, len(idx)))
        somme += v[idx][scelte].sum(axis=1)
    medie = somme / len(v)
    a = (1 - livello) / 2
    lo, hi = np.quantile(medie, [a, 1 - a])
    return {"basso": float(lo), "alto": float(hi), "livello": livello, "ricampionamenti": ricampionamenti, "seme": seme,
            "strati": {s: len(g) for s, g in sorted(gruppi.items())}, "metodo": "percentile, stratificato per strato"}


def decisione(intervallo: dict, controlli_ok: bool) -> str:
    """La regola registrata: tutto sopra zero e controlli superati -> rms; tutto sotto zero -> diretta; zero dentro ->
    inconcludente. Un intervallo tutto sopra zero con controlli falliti non è valutabile."""
    if intervallo["basso"] > 0:
        return "rms" if controlli_ok else "non valutabile: controlli tecnici falliti"
    if intervallo["alto"] < 0:
        return "diretta"
    return "inconcludente"


def segno(x: float) -> str:
    return "positivo" if x > 0 else "negativo" if x < 0 else "zero"


def confronta_variante(diretti: list[dict], rms: list[dict], campione: list[dict]) -> dict:
    """Abbinamento per pacchetto e ID (stessa variante), stesso strato e stessi token; d = NLL_diretta − NLL_RMS con
    tutti i rami accesi (condizioni.ripetizione.loss_rif di ciascuna diagnosi)."""
    chiave = lambda r: (r["pacchetto"], r["id"])  # noqa: E731
    attese = [(e["pacchetto"], e["id"]) for e in campione]
    di, ri = {chiave(r): r for r in diretti}, {chiave(r): r for r in rms}
    abbinamento = {"esempi_campione": len(attese), "diretti": len(diretti), "rms": len(rms),
                   "stessi_id_del_campione": sorted(di) == sorted(ri) == sorted(attese)
                   and len(di) == len(diretti) and len(ri) == len(rms),
                   "stessi_strati_e_token": all(k in di and k in ri and di[k]["strato"] == ri[k]["strato"]
                                                and di[k]["token"] == ri[k]["token"]
                                                and di[k]["token_risposta"] == ri[k]["token_risposta"]
                                                and di[k]["token_immagine"] == ri[k]["token_immagine"] for k in attese)}
    abbinamento["ok"] = abbinamento["stessi_id_del_campione"] and abbinamento["stessi_strati_e_token"]
    righe = []
    if abbinamento["ok"]:
        for e in campione:
            k = (e["pacchetto"], e["id"])
            nd = di[k]["condizioni"]["ripetizione"]["loss_rif"]
            nr = ri[k]["condizioni"]["ripetizione"]["loss_rif"]
            righe.append({"pacchetto": k[0], "id": k[1], "strato": e["strato"], "nll_diretta": nd, "nll_rms": nr,
                          "d": nd - nr, "token_risposta": ri[k]["token_risposta"],
                          "nll_diretta_riprodotta": ri[k].get("riproduzione_diretta", {}).get("loss")})
    return {"abbinamento": abbinamento, "righe": righe}


def controlli_della_variante(x: str, controlli: dict, collaudo: dict) -> bool:
    """Controlli tecnici per la decisione della variante: collaudo RMS della variante conforme (anche nei controlli
    comuni), controlli del confronto della variante e comuni (diagnosi conformi, stesso campione)."""
    propri = [v for k, v in controlli.items() if k.startswith(f"{x}_")]
    comuni = [v for k, v in controlli.items() if not any(k.startswith(f"{y}_") for y in VARIANTI_RMS)]
    return (bool(collaudo.get("per_variante", {}).get(x, {}).get("conforme")) and bool(propri) and all(propri)
            and all(comuni))


def riassumi_d(righe: list[dict]) -> dict:
    import numpy as np

    d = [r["d"] for r in righe]
    n = len(d)
    q25, q75 = (float(v) for v in np.percentile(np.asarray(d, dtype=np.float64), [25, 75]))
    tot = sum(abs(x) for x in d)
    dom = max(righe, key=lambda r: abs(r["d"]))
    return {"esempi": n, "media": statistics.fmean(d), "mediana": statistics.median(d), "q25": q25, "q75": q75,
            "min": min(d), "max": max(d), "positivi": sum(x > 0 for x in d), "negativi": sum(x < 0 for x in d),
            "zero": sum(x == 0 for x in d),
            "nll_diretta_media": statistics.fmean(r["nll_diretta"] for r in righe),
            "nll_rms_media": statistics.fmean(r["nll_rms"] for r in righe),
            "esempio_dominante": {"id": dom["id"], "strato": dom["strato"], "d": dom["d"],
                                  "quota_della_somma_dei_moduli": abs(dom["d"]) / tot if tot else None},
            "media_senza_dominante": (sum(d) - dom["d"]) / (n - 1) if n > 1 else None}


def per_strato(righe: list[dict]) -> dict:
    out = {}
    for r in righe:
        out.setdefault(r["strato"], []).append(r["d"])
    return {s: {"esempi": len(v), "media": statistics.fmean(v), "positivi": sum(x > 0 for x in v),
                "negativi": sum(x < 0 for x in v)} for s, v in sorted(out.items())}


def cmd_confronto(args) -> int:
    from limite_vl import pilota1_dati as D

    t0 = time.time()
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    res: dict = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT),
                 "regola": {"d": "NLL_diretta − NLL_RMS per esempio, tutti i rami accesi, NLL media sui token della "
                                 "risposta con EOS; > 0 favorisce il riscalamento",
                            "nll_diretta": f"condizioni.ripetizione.loss_rif della diagnosi {JOB_DIAGNOSI_DIRETTA}",
                            "nll_rms": "condizioni.ripetizione.loss_rif della diagnosi sui checkpoint RMS",
                            "peso": "uguale per i 40 esempi", "seme_bootstrap": SEME_BOOTSTRAP,
                            "ricampionamenti": RICAMPIONAMENTI, "livello": LIVELLO,
                            "decisione": "intervallo tutto > 0 e controlli tecnici superati: rms; tutto < 0: diretta; "
                                         "zero dentro: inconcludente",
                            "portata": "checkpoint del passo 12, un seme di training; l'intervallo descrive la "
                                       "variabilità fra esempi"}}
    controlli: dict[str, bool] = {}
    try:
        campione = json.loads(args.campione.read_text(encoding="utf-8"))
        diag_d = json.loads((args.diretta / "diagnosi.json").read_text(encoding="utf-8"))
        diag_r = json.loads((args.rms / "diagnosi.json").read_text(encoding="utf-8"))
        coll = json.loads((args.collaudo / "collaudo.json").read_text(encoding="utf-8"))
        rec_d = D.leggi_jsonl(args.diretta / "esempi.jsonl")
        rec_r = D.leggi_jsonl(args.rms / "esempi.jsonl")
        sha_camp = provenance.sha256_file(args.campione)
        res["ingressi"] = {
            "campione": {"file": str(args.campione), "sha256": sha_camp, "job": campione.get("job_id")},
            "diagnosi_diretta": {"cartella": str(args.diretta), "job": diag_d.get("job_id"), "esito": diag_d.get("esito"),
                                 "esempi_sha256": provenance.sha256_file(args.diretta / "esempi.jsonl")},
            "diagnosi_rms": {"cartella": str(args.rms), "job": diag_r.get("job_id"), "esito": diag_r.get("esito"),
                             "esempi_sha256": provenance.sha256_file(args.rms / "esempi.jsonl")},
            "collaudo_rms": {"cartella": str(args.collaudo), "job": coll.get("job_id"), "esito": coll.get("esito")}}
        controlli["stesso_campione_nelle_due_diagnosi"] = (diag_d["campione"]["sha256"] == diag_r["campione"]["sha256"] == sha_camp)
        controlli["diagnosi_diretta_conforme"] = diag_d.get("esito") == "conforme"
        controlli["diagnosi_rms_conforme_e_della_serie_rms"] = diag_r.get("esito") == "conforme" and diag_r.get("serie") == SERIE_RMS
        res["varianti"] = {}
        righe_tsv = []
        for x in VARIANTI_RMS:
            dx = [r for r in rec_d if r["variante"] == x]
            rx = [r for r in rec_r if r["variante"] == x]
            c = confronta_variante(dx, rx, campione["elenco"])
            v: dict = {"abbinamento": c["abbinamento"]}
            controlli[f"{x}_abbinamento_per_variante_pacchetto_e_id"] = c["abbinamento"]["ok"]
            ck_r = diag_r.get("checkpoint", {}).get(x, {})
            ck_c = (coll.get("per_variante", {}).get(x, {}).get("checkpoint") or {})
            controlli[f"{x}_diagnosi_sul_checkpoint_del_collaudo"] = (
                bool(ck_r) and ck_r.get("vl_adapter_sha256") == ck_c.get("vl_adapter_sha256")
                and ck_r.get("vl_config_reiniezione") == MODO)
            if c["righe"]:
                righe = c["righe"]
                ripr = [r["nll_diretta_riprodotta"] for r in righe]
                scarti = [abs(a - r["nll_diretta"]) for a, r in zip(ripr, righe) if a is not None]
                v["riproduzione_diretta"] = {"esempi": len(scarti), "scarto_max": max(scarti) if scarti else None,
                                             "identici": sum(s == 0 for s in scarti), "tolleranza": TOLLERANZA_RIPRODUZIONE}
                controlli[f"{x}_nll_diretta_riprodotta_entro_la_tolleranza"] = (
                    len(scarti) == len(righe) and max(scarti) <= TOLLERANZA_RIPRODUZIONE)
                v["d"] = riassumi_d(righe)
                v["per_strato"] = per_strato(righe)
                v["intervallo"] = bootstrap_stratificato([r["d"] for r in righe], [r["strato"] for r in righe])
                v["intervallo_include_zero"] = v["intervallo"]["basso"] <= 0 <= v["intervallo"]["alto"]
                # robustezza, fuori dalla regola: d con la NLL diretta riottenuta nello stesso job
                if all(a is not None for a in ripr):
                    d2 = [a - r["nll_rms"] for a, r in zip(ripr, righe)]
                    v["robustezza_stesso_job"] = {"media": statistics.fmean(d2), "positivi": sum(t > 0 for t in d2),
                                                  "negativi": sum(t < 0 for t in d2)}
                righe_tsv += [{"variante": x, **r} for r in righe]
            res["varianti"][x] = v
        controlli_tecnici = {x: controlli_della_variante(x, controlli, coll) for x in VARIANTI_RMS}
        for x in VARIANTI_RMS:
            v = res["varianti"][x]
            v["controlli_tecnici_superati"] = controlli_tecnici[x]
            if "intervallo" in v:
                v["decisione"] = decisione(v["intervallo"], controlli_tecnici[x])
                v["riga"] = (f"{x}: d medio {v['d']['media']:+.4f} (mediana {v['d']['mediana']:+.4f}; {v['d']['positivi']} "
                             f"positivi, {v['d']['negativi']} negativi), IC95 [{v['intervallo']['basso']:+.4f}; "
                             f"{v['intervallo']['alto']:+.4f}] -> {v['decisione']}")
                print(v["riga"], flush=True)
        with open(args.out / "d_per_esempio.tsv", "w", encoding="utf-8") as fh:
            campi = ("variante", "strato", "pacchetto", "id", "token_risposta", "nll_diretta", "nll_rms", "d",
                     "nll_diretta_riprodotta")
            fh.write("\t".join(campi) + "\n")
            for r in righe_tsv:
                fh.write("\t".join("" if r.get(c) is None else repr(r[c]) if isinstance(r[c], float) else str(r[c])
                                   for c in campi) + "\n")
    except Exception as exc:  # noqa: BLE001 - l'errore va nel record
        res["errore"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    res["controlli"] = controlli
    res["durata_s"] = round(time.time() - t0, 1)
    res["esito"] = "conforme" if controlli and all(controlli.values()) and "errore" not in res else "non conforme"
    provenance.write_new_json(args.out / "confronto.json", res)
    print(f"ESITO: {res['esito']} ({res['durata_s']} s) -> {args.out / 'confronto.json'}", flush=True)
    if res["esito"] != "conforme":
        print("controlli falliti:", [k for k, v in controlli.items() if not v], flush=True)
    return 0 if res["esito"] == "conforme" else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("configura", help="config RMS di C e F dalla serie 2 (Mac)")
    q.add_argument("--configs", type=Path, required=True, help="config/runs (serie f1-architetture-2)")
    q.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("collaudo", help="collaudo GPU di 12 passi di C e F con la reiniezione riscalata")
    c.add_argument("--configs", type=Path, required=True)
    c.add_argument("--iniziali", type=Path, required=True, help="outputs/f1-architetture-2/iniziale (job 32112)")
    c.add_argument("--diretto", type=Path, required=True, help="outputs/f1-architetture-2/collaudo-32113")
    c.add_argument("--dati", type=Path, required=True, help="data/f1/mm-1")
    c.add_argument("--insiemi", type=Path, required=True, help="data/pilota-1/insiemi-1")
    c.add_argument("--out", type=Path, required=True)
    f = sub.add_parser("confronto", help="regola registrata: d = NLL_diretta − NLL_RMS (CPU)")
    f.add_argument("--diretta", type=Path, required=True, help="diagnosi 32131")
    f.add_argument("--rms", type=Path, required=True, help="diagnosi sui checkpoint RMS")
    f.add_argument("--collaudo", type=Path, required=True, help="collaudo RMS")
    f.add_argument("--campione", type=Path, required=True, help="config/diagnosi/f1-architetture-2-rami-campione.json")
    f.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    return {"configura": cmd_configura, "collaudo": cmd_collaudo, "confronto": cmd_confronto}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
