#!/usr/bin/env python3
"""Loss sulle sole posizioni supervisionate per il training di C3 (docs/SCHEDA_PILOTA_1.md §§25.2 e 25.5). Stato,
passi, tolleranze e letture sono registrati in limite_vl.f1_efficienza (F) prima dei confronti; config, run e
architettura di C3 vengono da limite_vl.riferimento_c3 (R). Lo stato del passo 3.500 resta in sola lettura; ogni
sottocomando scrive in una cartella nuova.

Sottocomandi (launcher slurm/f1_efficienza_*.sbatch):
- verifica (CPU, porta della catena): config di training registrata di C3 (run 32194, encoder FP32), stato del passo
  3.500 (cartella, architettura e sha256 dei file) e minibatch reali dei passi 3.500-3.507 ricostruiti dall'ordine
  registrato, uguali a consumati.tsv e passi.jsonl del run; letture della loss su scenari noti. Scrive verifica.json:
  loss e diagnosi-loss ne leggono esito, loss.checkpoint.sha256 e loss.minibatch (anche dalla verifica storica 32241).
- loss (GPU): chunked_ce contro supervised_chunked_ce sui minibatch reali dal passo 3.500; tempi e memoria del passo.
- diagnosi-loss (GPU, scheda §25.5): causa della non conformità del 32245; gradiente degli stati nei due percorsi con la
  testa del modello e con la testa in float32, gradienti degli addestrabili con la testa in float32.
  Con --fp64 esegue solo la diagnosi sul minibatch 3.501 con riferimento indipendente e aggiornamenti in memoria.

Sono ritirati il confronto dei batch di inferenza 1, 2, 4 e 8 (§25.3, job 32247 e 32248: sottocomandi batch e sintesi,
ultima revisione d082c5e) e il confronto dei proiettori PF32 e PBF16 in inferenza (§25.1, job 32242, 32243, 32244 e
32246): i sottocomandi collaudo, inferenza, memoria, latenza e punteggio, i controlli della verifica sul checkpoint del
passo 3.605, sulle uscite archiviate dal 32238, sul punteggio 32240 e sul campione della latenza, e i launcher
slurm/f1_efficienza_{collaudo,inferenza,costi,punteggio_cpu}.sbatch si leggono alla revisione 876af14, per esempio con
`git show 876af14:scripts/f1_efficienza.py`. Le misure riutilizzabili di latenza sono in
scripts/f1_architetture_latenza.py.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from limite_vl import f1_efficienza as F  # noqa: E402
from limite_vl import provenance  # noqa: E402
from limite_vl import riferimento_c3 as R  # noqa: E402

FORMATO = {k: f"{F.SERIE}-{k}/1" for k in ("verifica", "loss", "diagnosi-loss")}
GIB = 2 ** 30
FILE_STATO = ("vl_adapter.safetensors", "stato.pt", "vl_config.json")


def nel_job(nome: str) -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit(f"f1_efficienza.py {nome} va eseguito in un job SLURM")


def stampa_esito(c: dict, esito: str, path: Path) -> int:
    for k, ok in c.items():
        print(("ok   " if ok else "FAIL ") + k, flush=True)
    print(f"ESITO: {esito} -> {path}", flush=True)
    return 0 if esito == "conforme" else 1


def esito(c: dict) -> str:
    return "conforme" if c and all(c.values()) else "non conforme"


def identita(res: dict) -> None:
    import torch

    import pilota1_addestramento as trainer

    res.update({"nodo": platform.node(), "codice": provenance.code_identity(ROOT), "gpu": trainer.gpu(),
                "versioni": {"torch": torch.__version__, "cuda": torch.version.cuda},
                "tf32_globale": {"matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32},
                "gpu_dei_run_32162_32224": F.GPU_RUN})
    res["stessa_gpu_dei_run"] = (res["gpu"] or {}).get("uuid") == F.GPU_RUN
    res["riduzioni_cublas"] = {
        "bf16_ridotta": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "fp16_ridotta": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction}


def ruota(seq, k: int) -> list:
    seq = list(seq)
    k %= len(seq)
    return seq[k:] + seq[:k]


# ---------------------------------------------------------------- verifica (CPU)

def config_storica() -> tuple[dict, dict]:
    """Config di training registrata di C3 (run 32194, encoder FP32; R.CONFIG) letta e validata dal trainer, con la sua
    identità: "registrata" vale se sha256 e vision_precision sono quelli del run (non la config di valutazione con
    l'encoder BF16, R.config_valutazione)."""
    import pilota1_addestramento as trainer

    path = ROOT / R.CONFIG
    cfg = trainer.carica_config(path)
    sha = provenance.sha256_file(path)
    return cfg, {"file": R.CONFIG, "sha256": sha,
                 "registrata": sha == R.CONFIG_SHA256 and cfg["vision_precision"] == "fp32"}


def minibatch_run(dati_dir: Path, run: Path, cfg: dict) -> dict:
    """Minibatch dei passi F.PASSI_LOSS ricostruiti dall'ordine registrato (come il trainer) e confronto con
    consumati.tsv e passi.jsonl del run (sola lettura)."""
    import pilota1_addestramento as trainer
    from limite_vl import f1_dati
    from limite_vl import pilota1_dati as D

    scenes, _ = f1_dati.scene_selezione(dati_dir / "selezione.jsonl")
    batches = D.lotti(D.ordine(scenes, cfg["seme"], cfg["epoche"]), cfg["esempi_per_passo"])
    cons: dict[int, list[str]] = {}
    for passo, scena in trainer.leggi_consumati(run / "consumati.tsv", F.PASSI_TOTALI_RUN):
        if passo in F.PASSI_LOSS:
            cons.setdefault(passo, []).append(scena)
    passi = {r["passo"]: r for r in D.leggi_jsonl(run / "passi.jsonl") if r["passo"] in F.PASSI_LOSS}
    return {"scene": scenes, "lotti": batches, "consumati": cons, "passi": passi,
            "ok": (len(batches) == F.PASSI_TOTALI_RUN and all(batches[s] == cons.get(s) for s in F.PASSI_LOSS)
                   and all(passi.get(s, {}).get("esempi") == len(batches[s]) for s in F.PASSI_LOSS))}


def scenari_letture() -> dict:
    t = lambda a, va, b, vb: {"tutte": {"mediana_s": a, "ampiezza_s": va}, "supervisionate": {"mediana_s": b, "ampiezza_s": vb}}  # noqa: E731
    out = {}
    lo = F.lettura_loss({"x": True}, t(1.40, 0.01, 1.30, 0.01), {"tutte": 10, "supervisionate": 8})
    out["loss_equivalente_e_piu_veloce"] = {"scelta": lo["raccomandazione"].split(":")[0], "attesa": "supervisionate per i training successivi"}
    lo = F.lettura_loss({"x": False}, t(1.40, 0.01, 1.30, 0.01), {"tutte": 10, "supervisionate": 8})
    out["loss_non_equivalente"] = {"scelta": lo["raccomandazione"].split(":")[0], "attesa": "tutte"}
    lo = F.lettura_loss({"x": True}, t(1.40, 0.02, 1.39, 0.02), {"tutte": 10, "supervisionate": 10})
    out["loss_nessun_risparmio"] = {"scelta": lo["raccomandazione"].split(":")[0], "attesa": "indifferente"}
    for v in out.values():
        v["ok"] = v["scelta"] == v["attesa"]
    return out


def cmd_verifica(args) -> int:
    nel_job("verifica")
    t0 = time.time()
    provenance.refuse_existing(args.out)  # prima di ogni lettura; la cartella si crea solo per verifica.json
    c: dict[str, bool] = {}
    res: dict = {"formato": FORMATO["verifica"], "job_id": os.environ.get("SLURM_JOB_ID"), "nodo": platform.node(),
                 "codice": provenance.code_identity(ROOT), "criterio": F.CRITERIO}
    base, res["config"] = config_storica()
    c["config_di_training_di_C3_registrata"] = res["config"]["registrata"]
    # stato del passo 3.500 e minibatch reali: loss e diagnosi-loss confrontano i loro con questi
    ck = args.checkpoint_loss
    vl = json.loads((ck / "vl_config.json").read_text(encoding="utf-8"))
    res["loss"] = {"checkpoint": {"cartella": str(ck), "sha256": {f: provenance.sha256_file(ck / f) for f in FILE_STATO},
                                  "architettura": R.architettura(vl)}}
    c["stato_del_passo_3500_di_C3"] = (ck.as_posix().endswith(F.CHECKPOINT_LOSS)
                                       and R.architettura(vl) == R.ARCHITETTURA)
    mb = minibatch_run(args.dati, args.run, base)
    res["loss"]["minibatch"] = {s: mb["lotti"][s] for s in F.PASSI_LOSS}
    res["loss"]["passi_registrati"] = {s: {k: mb["passi"][s][k] for k in ("loss", "norma_gradiente", "secondi",
                                                                          "token_con_label", "token_totali")
                                           if k in mb["passi"][s]} for s in F.PASSI_LOSS if s in mb["passi"]}
    c["minibatch_3500_3507_uguali_a_consumati_e_passi"] = mb["ok"]
    res["scenari_letture"] = scenari_letture()
    c["letture_su_scenari_noti"] = all(x["ok"] for x in res["scenari_letture"].values())
    res["controlli"] = c
    res["esito"] = esito(c)
    res["durata_s"] = round(time.time() - t0, 1)
    args.out.mkdir(parents=True)
    provenance.write_new_json(args.out / "verifica.json", res)
    return stampa_esito(c, res["esito"], args.out / "verifica.json")


# ---------------------------------------------------------------- loss sulle posizioni supervisionate (GPU)

def inizio_gpu(args, nome: str) -> tuple[dict, dict, object]:
    import torch

    nel_job(nome)
    if not torch.cuda.is_available():
        sys.exit("serve una GPU")
    res: dict = {"formato": FORMATO[nome], "job_id": os.environ.get("SLURM_JOB_ID"), "criterio": F.CRITERIO}
    identita(res)
    return res, {}, torch.device("cuda")


def distanze_relative(serie: dict[str, list], norma, *, dettaglio=False) -> dict:
    """serie[percorso] = elenco di valori (tensori o float) delle ripetizioni; distanze relative al riferimento (norma):
    massimo entro lo stesso percorso e massimo fra i due percorsi."""
    import itertools

    def dist(a, b):
        if isinstance(a, float):
            return abs(a - b)
        return float((a.double() - b.double()).norm())

    entro = {p: max((dist(a, b) for a, b in itertools.combinations(serie[p], 2)), default=0.) for p in serie}
    fra = [dist(a, b) for a in serie["tutte"] for b in serie["supervisionate"]]
    n = norma if norma > 0 else 1.0
    d = {"entro": max(entro.values()) / n, "fra": max(fra) / n, "norma": norma, "uguali_bit_per_bit": max(fra) == 0.0}
    if dettaglio:
        d["entro_per_percorso"] = {p: v / n for p, v in entro.items()}
    return d


def stato_loss(base, trainable, ck, device, c):
    """Stato del trainer comune al collaudo e alla diagnosi. Copie indipendenti anche per i momenti in place."""
    import torch

    import pilota1_addestramento as trainer

    params = [p for _, p in trainable]
    opt, sched, groups = trainer.costruisci_ottimizzatore(base, trainable, F.PASSI_TOTALI_RUN, device)
    stato = torch.load(ck / "stato.pt", map_location=device, weights_only=True)
    opt.load_state_dict(stato["ottimizzatore"])
    sched.load_state_dict(stato["schedule"])
    c["stato_al_passo_3500"] = int(stato["passo"]) == F.PASSO_STATO_LOSS
    del stato
    theta0 = [p.detach().clone() for p in params]
    opt0 = copy.deepcopy(opt.state_dict())
    sched0 = copy.deepcopy(sched.state_dict())

    def ripristina(verifica=False):
        with torch.no_grad():
            for p, t in zip(params, theta0):
                p.copy_(t)
        opt.load_state_dict(copy.deepcopy(opt0))
        sched.load_state_dict(copy.deepcopy(sched0))
        opt.zero_grad(set_to_none=True)
        if verifica:
            torch.testing.assert_close([p.detach() for p in params], theta0, atol=0, rtol=0)
            for nome, parte in opt.state_dict()["composto"].items():
                originale = opt0["composto"][nome]
                torch.testing.assert_close(parte["state"], originale["state"], atol=0, rtol=0)
                if parte["param_groups"] != originale["param_groups"]:
                    raise RuntimeError(f"gruppi di {nome} alterati")
            if sched.state_dict() != sched0 or any(p.grad is not None for p in params):
                raise RuntimeError("schedule o gradienti non ripristinati")

    return opt, sched, groups, theta0, ripristina


def lotti_loss(base, processor, mb, by_name, pngs, passi, device, res):
    import torch

    import pilota1_addestramento as trainer
    from limite_vl import pilota1_dati as D

    res["coda"] = trainer.coda_del_collator(base)
    lotti = {}
    for s in passi:
        nomi = mb["lotti"][s]
        ex = [D.esempio(processor, pngs[n], by_name[n]["domanda"], by_name[n]["risposta"], base["contratto"])
              for n in nomi]
        b = trainer.collate(ex, coda=res["coda"])
        if passi == (F.PASSO_FP64,):
            res["esempi"] = [{"scena": n, "membro": by_name[n]["membro"], "sha256_png": D.sha256_bytes(pngs[n]),
                              "lunghezza": len(e), "label": [[j, int(y)] for j, y in enumerate(e.labels) if y != -100]}
                             for n, e in zip(nomi, ex)]
        lotti[s] = {k: v.to(device) for k, v in b.items() if torch.is_tensor(v)}
    return lotti


def cmd_loss(args) -> int:
    import torch

    import pilota1_addestramento as trainer
    from limite_vl import pilota1_dati as D
    from limite_vl import train_utils

    t0 = time.time()
    res, c, device = inizio_gpu(args, "loss")
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    tol = F.TOLLERANZE_LOSS
    base, info = config_storica()
    c["config_di_training_di_C3_registrata"] = info["registrata"]
    ver = json.loads((args.verifica / "verifica.json").read_text(encoding="utf-8"))
    ck = args.checkpoint_loss
    sha = {f: provenance.sha256_file(ck / f) for f in FILE_STATO}
    res["stato"] = {"cartella": str(ck), "sha256": sha}
    c["stato_del_passo_3500_uguale_alla_verifica"] = (ver.get("esito") == "conforme"
                                                     and sha == ver["loss"]["checkpoint"]["sha256"])
    mb = minibatch_run(args.dati, args.run, base)
    c["minibatch_3500_3507_uguali_a_consumati_e_passi"] = mb["ok"] and all(
        mb["lotti"][s] == ver["loss"]["minibatch"][str(s)] for s in F.PASSI_LOSS)
    if not all(c.values()):
        res.update(controlli=c, esito="non conforme")
        provenance.write_new_json(args.out / "loss.json", res)
        return stampa_esito(c, res["esito"], args.out / "loss.json")
    by_name = {s["scena"]: s for s in mb["scene"]}
    servono = [by_name[n] for s in F.PASSI_LOSS for n in mb["lotti"][s]]
    pngs = D.carica_png(args.dati / "png/addestramento.tar", servono)
    model, processor, minfo = trainer.modello_reale(base, device, adapter=ck)
    res["modello"] = minfo
    res["attention_dropout"] = float(getattr(model.language_model.config, "attention_dropout", 0.0))
    model.set_trainable("f1")
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    c["addestrabili_come_il_trainer"] = {n for n, _ in trainable} == model.adapter_parameter_names()
    params = [p for _, p in trainable]
    nomi = [n for n, _ in trainable]
    opt, _, _, theta0, ripristina = stato_loss(base, trainable, ck, device, c)
    lr0 = trainer.lr_per_tensore(opt, trainable)
    model.train()
    model.vision.eval()
    lotti = lotti_loss(base, processor, mb, by_name, pngs, F.PASSI_LOSS, device, res)
    del pngs
    res["posizioni"] = {s: {"testa_tutte": int(b["labels"][:, 1:].numel()),
                            "testa_supervisionate": int((b["labels"][:, 1:] != -100).sum()),
                            "token_totali": int(b["input_ids"].numel()),
                            "lunghezza": int(b["input_ids"].shape[1])} for s, b in lotti.items()}
    FN = {"tutte": train_utils.chunked_ce, "supervisionate": train_utils.supervised_chunked_ce}

    def loss_di(percorso: str, b: dict):
        torch.manual_seed(F.SEME_PASSO)
        out = model(**{k: v for k, v in b.items() if k != "labels"})
        return FN[percorso](model.language_model, out.hidden_states, b["labels"])

    def gradienti(percorso: str, b: dict):
        opt.zero_grad(set_to_none=True)
        loss = loss_di(percorso, b)
        loss.backward()
        g = [None if p.grad is None else p.grad.detach().clone() for p in params]
        opt.zero_grad(set_to_none=True)
        return float(loss.detach()), g

    # forward del trainer (labels nel forward) contro la scomposizione usata qui
    with torch.no_grad():
        torch.manual_seed(F.SEME_PASSO)
        l_fw = float(model(**lotti[F.PASSO_AGGIORNAMENTO]).loss)
        l_sc = float(loss_di("tutte", lotti[F.PASSO_AGGIORNAMENTO]))
    res["forward_del_trainer"] = {"loss_forward": l_fw, "loss_scomposta": l_sc}
    # equivalenza: loss e gradienti con ripetizioni alternate
    eq, aggiornamento = {}, None
    for s in F.PASSI_EQUIVALENZA:
        b = lotti[s]
        rip = {p: [] for p in F.PERCORSI_LOSS}
        for r in range(F.RIPETIZIONI_EQUIVALENZA):
            for p in ruota(F.PERCORSI_LOSS, r):
                rip[p].append(gradienti(p, b))
        loss = {p: [x[0] for x in rip[p]] for p in F.PERCORSI_LOSS}
        dl = distanze_relative(loss, abs(loss["tutte"][0]))
        none_ok = len({tuple(g is None for g in x[1]) for p in F.PERCORSI_LOSS for x in rip[p]}) == 1
        tens = {}
        for j, n in enumerate(nomi):
            serie = {p: [x[1][j] for x in rip[p]] for p in F.PERCORSI_LOSS}
            if any(v is None for vs in serie.values() for v in vs):
                tens[n] = {"assente": True}
                continue
            d = distanze_relative(serie, float(serie["tutte"][0].double().norm()))
            a, bb = serie["tutte"][0].double().flatten(), serie["supervisionate"][0].double().flatten()
            d["coseno"] = float(torch.dot(a, bb) / (a.norm() * bb.norm())) if a.norm() > 0 and bb.norm() > 0 else None
            d["ok"] = (entro_tol(d, tol["gradiente_relativo_minimo"]) if d["norma"] > 0 else d["fra"] == 0.0)
            tens[n] = d
        norma_tot = {p: [float(torch.sqrt(sum(g.double().norm() ** 2 for g in x[1] if g is not None))) for x in rip[p]]
                     for p in F.PERCORSI_LOSS}
        eq[s] = {"loss": loss, "distanza_loss": dl, "loss_ok": entro_tol(dl, tol["loss_relativa_minima"]),
                 "stessa_struttura_dei_gradienti": none_ok, "tensori": tens, "norma_gradiente": norma_tot,
                 "gradienti_ok": none_ok and all(v.get("ok", False) for v in tens.values())}
        if s == F.PASSO_AGGIORNAMENTO:
            # un aggiornamento dell'adapter per ogni insieme di gradienti, dallo stesso stato
            agg = {p: [] for p in F.PERCORSI_LOSS}
            for p in F.PERCORSI_LOSS:
                for _, g in rip[p]:
                    ripristina()
                    for q, gg in zip(params, g):
                        q.grad = None if gg is None else gg.clone()
                    norma = float(torch.nn.utils.clip_grad_norm_(params, base["grad_clip"]))
                    opt.step()
                    agg[p].append((norma, [(q.detach() - t).clone() for q, t in zip(params, theta0)]))
            ripristina()
            tens_u = {}
            for j, n in enumerate(nomi):
                serie = {p: [x[1][j] for x in agg[p]] for p in F.PERCORSI_LOSS}
                d = distanze_relative(serie, float(serie["tutte"][0].double().norm()))
                d["ok"] = (entro_tol(d, tol["aggiornamento_relativo_minimo"]) if d["norma"] > 0 else d["fra"] == 0.0)
                tens_u[n] = d
            aggiornamento = {"norme_prima_del_clip": {p: [x[0] for x in agg[p]] for p in F.PERCORSI_LOSS},
                             "tensori": tens_u, "ok": all(v["ok"] for v in tens_u.values()),
                             "lr_invariati": trainer.lr_per_tensore(opt, trainable) == lr0}
            del agg
        del rip
        torch.cuda.empty_cache()
        print(f"passo {s}: loss {loss['tutte'][0]:.6f} contro {loss['supervisionate'][0]:.6f}, gradienti "
              f"{'ok' if eq[s]['gradienti_ok'] else 'FUORI TOLLERANZA'}", flush=True)
    res["equivalenza"] = {str(s): v for s, v in eq.items()}
    res["aggiornamento"] = aggiornamento
    # riproduzione del passo 3.500 del run (loss e norma del gradiente prima del clip)
    rec = mb["passi"][F.PASSO_AGGIORNAMENTO]
    l0 = eq[F.PASSO_AGGIORNAMENTO]["loss"]["tutte"][0]
    n0 = eq[F.PASSO_AGGIORNAMENTO]["norma_gradiente"]["tutte"][0]
    res["riproduzione_passo_3500"] = {"loss_run": rec["loss"], "loss": l0, "norma_run": rec["norma_gradiente"], "norma": n0}
    # lotto senza supervisione
    vuoto = dict(lotti[F.PASSO_AGGIORNAMENTO])
    vuoto["labels"] = torch.full_like(vuoto["labels"], -100)
    zero = {}
    for p in F.PERCORSI_LOSS:
        l, g = gradienti(p, vuoto)
        zero[p] = {"loss": l, "gradienti_presenti": all(x is not None for x in g),
                   "gradienti_nulli": all(x is not None and int(torch.count_nonzero(x)) == 0 for x in g)}
    res["senza_supervisione"] = zero
    del vuoto
    ceq = {"forward_del_trainer_uguale_alla_scomposizione": abs(l_fw - l_sc) <= max(
               tol["fattore_rumore"] * max(eq[s]["distanza_loss"]["entro"] for s in eq) * abs(l_fw),
               tol["loss_relativa_minima"] * abs(l_fw)),
           "loss_entro_tolleranza": all(v["loss_ok"] for v in eq.values()),
           "gradienti_entro_tolleranza": all(v["gradienti_ok"] for v in eq.values()),
           "aggiornamento_entro_tolleranza": bool(aggiornamento and aggiornamento["ok"] and aggiornamento["lr_invariati"]),
           "senza_supervisione_loss_zero_gradienti_nulli": all(
               z["loss"] == 0.0 and z["gradienti_presenti"] and z["gradienti_nulli"] for z in zero.values())}
    c.update(ceq)
    c["riproduzione_del_passo_3500_del_run"] = (
        abs(l0 - rec["loss"]) <= tol["riproduzione_loss_relativa"] * abs(rec["loss"])
        and abs(n0 - rec["norma_gradiente"]) <= tol["riproduzione_norma_gradiente_relativa"] * abs(rec["norma_gradiente"]))
    # tempi e memoria del passo completo
    tm = F.TEMPI_LOSS

    def passo(p: str, b: dict) -> None:
        opt.zero_grad(set_to_none=True)
        loss_di(p, b).backward()
        torch.nn.utils.clip_grad_norm_(params, base["grad_clip"])
        opt.step()

    for p in F.PERCORSI_LOSS:
        for s in F.PASSI_LOSS[: tm["riscaldamento"]]:
            ripristina()
            passo(p, lotti[s])
    torch.cuda.synchronize(device)
    righe = []
    with open(args.out / "passi.jsonl", "x", encoding="utf-8") as fh:
        for g in range(tm["giri"]):
            for i, s in enumerate(F.PASSI_LOSS):
                for p in ruota(F.PERCORSI_LOSS, g + i):
                    ripristina()
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    inizio = torch.cuda.memory_allocated(device)
                    ta = time.perf_counter()
                    passo(p, lotti[s])
                    torch.cuda.synchronize(device)
                    tb = time.perf_counter()
                    row = {"giro": g, "passo": s, "percorso": p, "secondi": tb - ta, "allocata_inizio": inizio,
                           "picco_allocata": torch.cuda.max_memory_allocated(device),
                           "picco_riservata": torch.cuda.max_memory_reserved(device)}
                    righe.append(row)
                    fh.write(json.dumps(row) + "\n")
            print(f"giro {g + 1}/{tm['giri']} dei tempi concluso", flush=True)
    ripristina()
    tempi, memoria = {}, {}
    for p in F.PERCORSI_LOSS:
        rs = [r for r in righe if r["percorso"] == p]
        per_giro = [statistics.fmean(r["secondi"] for r in rs if r["giro"] == g) for g in range(tm["giri"])]
        tempi[p] = {"per_giro_s": per_giro, "mediana_s": statistics.median(per_giro),
                    "ampiezza_s": max(per_giro) - min(per_giro),
                    "per_passo_mediana_s": {s: statistics.median(r["secondi"] for r in rs if r["passo"] == s)
                                            for s in F.PASSI_LOSS}}
        memoria[p] = {"picco_allocata_massimo": max(r["picco_allocata"] for r in rs),
                      "incremento_massimo_sul_residente": max(r["picco_allocata"] - r["allocata_inizio"] for r in rs),
                      "residente_inizio_massimo": max(r["allocata_inizio"] for r in rs),
                      "picco_allocata_medio": statistics.fmean(r["picco_allocata"] for r in rs),
                      "picco_riservata_massimo": max(r["picco_riservata"] for r in rs),
                      "per_passo_picco_allocata": {s: max(r["picco_allocata"] for r in rs if r["passo"] == s)
                                                   for s in F.PASSI_LOSS}}
    res["tempi"], res["memoria"] = tempi, memoria
    c["tempi_completi"] = len(righe) == tm["giri"] * len(F.PASSI_LOSS) * 2
    # scomposizione descrittiva del passo (sincronizzazioni fra le fasi)
    scomp = []
    for s in F.PASSI_LOSS:
        for p in F.PERCORSI_LOSS:
            ripristina()
            torch.cuda.synchronize(device)
            t_a = time.perf_counter()
            torch.manual_seed(F.SEME_PASSO)
            out = model(**{k: v for k, v in lotti[s].items() if k != "labels"})
            torch.cuda.synchronize(device)
            t_b = time.perf_counter()
            loss = FN[p](model.language_model, out.hidden_states, lotti[s]["labels"])
            torch.cuda.synchronize(device)
            t_c = time.perf_counter()
            loss.backward()
            torch.cuda.synchronize(device)
            t_d = time.perf_counter()
            torch.nn.utils.clip_grad_norm_(params, base["grad_clip"])
            opt.step()
            torch.cuda.synchronize(device)
            t_e = time.perf_counter()
            scomp.append({"passo": s, "percorso": p, "forward_s": t_b - t_a, "loss_s": t_c - t_b, "backward_s": t_d - t_c,
                          "ottimizzatore_s": t_e - t_d})
            del out, loss
    ripristina()
    res["scomposizione"] = {p: {q: statistics.median(r[q] for r in scomp if r["percorso"] == p)
                                for q in ("forward_s", "loss_s", "backward_s", "ottimizzatore_s")} for p in F.PERCORSI_LOSS}
    res["lettura"] = F.lettura_loss(ceq, tempi, {p: memoria[p]["picco_allocata_massimo"] for p in F.PERCORSI_LOSS})
    c["stato_invariato_alla_fine"] = {f: provenance.sha256_file(ck / f) for f in FILE_STATO} == sha
    res["controlli"] = c
    res["esito"] = esito(c)
    res["durata_s"] = round(time.time() - t0, 1)
    provenance.write_new_json(args.out / "loss.json", res)
    lt = res["lettura"]
    print(f"passo: tutte {tempi['tutte']['mediana_s'] * 1000:.1f} ms, supervisionate "
          f"{tempi['supervisionate']['mediana_s'] * 1000:.1f} ms (risparmio {lt['risparmio_s'] * 1000:.1f} ms, "
          f"{lt['risparmio_percentuale']:.1f}%); picco {memoria['tutte']['picco_allocata_massimo'] / GIB:.2f} contro "
          f"{memoria['supervisionate']['picco_allocata_massimo'] / GIB:.2f} GiB", flush=True)
    return stampa_esito(c, res["esito"], args.out / "loss.json")


def entro_tol(d: dict, minimo: float) -> bool:
    return F.entro_tolleranza(d["fra"], d["entro"], minimo)


# ---------------------------------------------------------------- diagnosi del collaudo 32245 (GPU, scheda §25.5)

class TestaFormula:
    """_softcapped_logits di Violetto ricalcolato con la stessa formula, a · sigmoid((logit + b) / c), e la testa in un
    dtype scelto: "bfloat16" replica il modo "oracle_exact" (F.linear in bf16, logit convertiti in float32 dopo
    l'arrotondamento), "float32" converte stati e matrice in float32 (TF32 spento nel job)."""

    def __init__(self, lm, dtype: str):
        import torch

        if dtype not in ("bfloat16", "float32"):
            raise ValueError(dtype)
        self.dtype = getattr(torch, dtype)
        self.w = lm.lm_head.weight.detach().to(self.dtype)
        self.a, self.b, self.c = lm.softcap_a, lm.softcap_b, lm.softcap_c

    def _softcapped_logits(self, h):
        import torch
        import torch.nn.functional as tF

        logits = tF.linear(h.to(self.dtype), self.w).float()
        return self.a * torch.sigmoid((logits + self.b) / self.c)


def ulp_bf16(a, b):
    """Distanza in passi di bfloat16 (ulp) elemento per elemento fra due tensori bf16 della stessa forma: bit come interi
    con segno, resi monotoni (i negativi come −32768 − i), poi differenza assoluta; +0 e −0 distano 0."""
    import torch

    def ordinati(t):
        i = t.contiguous().view(torch.int16).int()
        return torch.where(i >= 0, i, -32768 - i)

    return (ordinati(a) - ordinati(b)).abs()


def righe_supervisionate(labels):
    """Posizioni degli stati che entrano nella loss: hidden[:, t] con labels[:, t + 1] != -100; l'ultima mai."""
    import torch

    r = torch.zeros(labels.shape, dtype=torch.bool, device=labels.device)
    r[:, :-1] = labels[:, 1:] != -100
    return r


def confronto_stati(g: dict, righe) -> dict:
    """g[percorso] = elenco dei gradienti degli stati (ripetizioni); righe = posizioni supervisionate (B, L). Zeri nelle
    posizioni non supervisionate, ripetibilità bit per bit in ciascun percorso, e sulle posizioni supervisionate la
    distanza fra i primi gradienti dei due percorsi: relativa (norma L2), elementi diversi e, in bf16, ulp."""
    import torch

    fuori = ~righe
    nulle = all(int(torch.count_nonzero(x[fuori])) == 0 for p in F.PERCORSI_LOSS for x in g[p])
    ripetibili = {p: all(torch.equal(g[p][0], x) for x in g[p][1:]) for p in F.PERCORSI_LOSS}
    a, b = g["tutte"][0][righe], g["supervisionate"][0][righe]
    n = float(a.double().norm())
    out = {"posizioni_supervisionate": int(righe.sum()), "elementi": a.numel(), "dtype": str(a.dtype),
           "righe_non_supervisionate_nulle": nulle, "ripetibile_bit_per_bit": ripetibili,
           "distanza_relativa": float((a.double() - b.double()).norm()) / n if n > 0 else float((a != b).any()),
           "elementi_diversi": int((a != b).sum()), "norma": n}
    if a.dtype == torch.bfloat16:
        u = ulp_bf16(a, b)
        out["ulp_massimo"] = int(u.max()) if u.numel() else 0
        out["ulp_istogramma"] = {str(k): int((u == k).sum()) for k in range(1, 4)} | {"≥4": int((u >= 4).sum())}
    else:
        out["elementi_diversi_dopo_bf16"] = int((a.to(torch.bfloat16) != b.to(torch.bfloat16)).sum())
    return out


# ---------------------------------------------------------------- diagnosi FP64 sul solo minibatch 3.501

def riferimento_fp64(lm, h, labels):
    """Etichetta alla colonna j > 0 prevista dallo stato j-1. Autograd solo dal confine del decoder in poi."""
    import torch

    i, j = (labels != -100).nonzero(as_tuple=True)
    i, j = i[j > 0], j[j > 0]
    y = labels[i, j]
    x = h.detach().double().requires_grad_(True)
    if not y.numel():
        return 0., torch.zeros_like(x)
    w = lm.lm_head.weight.detach().double()
    z = x[i, j - 1] @ w.T
    z = lm.softcap_a * torch.sigmoid((z + lm.softcap_b) / lm.softcap_c)
    ce = torch.logsumexp(z, dim=1) - z.gather(1, y[:, None]).squeeze(1)
    loss = ce.sum() / y.numel()
    (g,) = torch.autograd.grad(loss, x)
    if any(t.dtype != torch.float64 for t in (w, z, ce, loss, g)):
        raise RuntimeError("precisione del riferimento diversa da FP64")
    return float(loss.detach()), g


def scarto(x, rif):
    """Vettori non nulli nel confronto degli stati. Anche per i delta, con coseno indefinito se una norma è zero."""
    import torch

    a, b = x.flatten().double(), rif.flatten().double()
    na, nb = float(a.norm()), float(b.norm())
    diff = a - b
    return {"norma": na, "norma_riferimento": nb, "relativa": float(diff.norm()) / nb if nb else None,
            "massimo_assoluto": float(diff.abs().max()), "coseno": float(torch.dot(a, b)) / (na * nb) if na * nb else None}


def confronto_adapter(misure, minimo):
    """Per tensore e sul concatenato. La controprova non entra nella soglia del §25.2."""
    import torch

    def confronta(serie):
        a, b = (serie[p][0] for p in F.PERCORSI_LOSS)
        d = distanze_relative({p: serie[p] for p in F.PERCORSI_LOSS}, float(a.double().norm()), dettaglio=True)
        d["norme"] = {p: [float(x.double().norm()) for x in xs] for p, xs in serie.items()}
        d["coseno"] = scarto(b, a)["coseno"]
        d["soglia"] = max(minimo, F.TOLLERANZE_LOSS["fattore_rumore"] * d["entro"]) if d["norma"] else 0.
        d["ok"] = entro_tol(d, minimo) if d["norma"] else d["fra"] == 0.
        ctrl = serie["controllo"]
        n = d["norme"]["controllo"][0]
        d["controprova"] = {}
        for p in F.PERCORSI_LOSS:
            confronto = distanze_relative({"tutte": ctrl, "supervisionate": serie[p]}, n, dettaglio=True)
            d["controprova"][p] = confronto["fra"]
            d["controprova"]["entro"] = confronto["entro_per_percorso"]["tutte"]
        return d

    tens = {nome: confronta({p: [r[nome] for r in prove] for p, prove in misure.items()})
            for nome in misure["tutte"][0]}
    totale = confronta({p: [torch.cat([r[n].flatten() for n in tens]) for r in prove] for p, prove in misure.items()})
    return {"tensori": tens, "globale": totale, "fuori_tolleranza": [n for n, d in tens.items() if not d["ok"]],
            "massima_distanza": max(tens, key=lambda n: tens[n]["fra"])}


def confronti_fp64(model, b, trainable, base, ck, device, res, c):
    """Sei backward reali con cattura del gradiente degli stati e tre con gradiente comune iniettato."""
    import torch

    import pilota1_addestramento as trainer
    from limite_vl import train_utils

    opt, sched, gruppi, theta0, ripristina = stato_loss(base, trainable, ck, device, c)
    params = [p for _, p in trainable]
    lr = trainer.lr_per_tensore(opt, trainable)
    res["ottimizzatore"] = {"gruppi": gruppi, "lr": lr, "grad_clip": base["grad_clip"],
                            "schedule": sched.state_dict(), "effettivi": trainer.gruppi_effettivi(opt, trainable, gruppi)}
    fn = {"tutte": train_utils.chunked_ce, "supervisionate": train_utils.supervised_chunked_ce}
    lm, labels = model.language_model, b["labels"]
    righe = righe_supervisionate(labels)
    ingressi = {k: v for k, v in b.items() if k != "labels"}
    percorsi = (*F.PERCORSI_LOSS, "controllo")
    gradienti, delta = ({p: [] for p in percorsi} for _ in range(2))
    perdite, stati = ({p: [] for p in fn} for _ in range(2))
    prove = res["prove"] = []
    h0 = None
    for r in range(F.RIPETIZIONI_EQUIVALENZA):
        for p in [*ruota(F.PERCORSI_LOSS, r), "controllo"]:
            ripristina(verifica=True)
            torch.manual_seed(F.SEME_PASSO)
            h = model(**ingressi).hidden_states
            if h0 is None:
                h0 = h.detach().clone()
                c["stati_bf16"] = h.dtype == torch.bfloat16
                c["replica_testa"] = torch.equal(TestaFormula(lm, "bfloat16")._softcapped_logits(h0[righe]),
                                                lm._softcapped_logits(h0[righe]))
                l64, g64 = riferimento_fp64(lm, h0, labels)
                comune = g64.to(h.dtype)
                c["riferimento_finito_e_zeri_fuori"] = (math.isfinite(l64) and bool(g64.isfinite().all())
                                                       and not int(g64[~righe].count_nonzero()))
            if not torch.equal(h.detach(), h0):
                raise RuntimeError(f"stati diversi a parità di seme e checkpoint, {p} ripetizione {r}")
            if p == "controllo":
                h.backward(comune.clone())
            else:
                h.retain_grad()
                loss = fn[p](lm, h, labels)
                loss.backward()
                perdite[p].append(float(loss.detach()))
                stati[p].append(h.grad.detach())
                del loss
            del h
            assenti = [n for n, q in trainable if q.grad is None]
            non_finiti = [n for n, q in trainable if q.grad is not None and not q.grad.isfinite().all()]
            if assenti or non_finiti:
                raise RuntimeError(f"{p} ripetizione {r}, gradienti assenti {assenti}, non finiti {non_finiti}")
            gradienti[p].append({n: q.grad.detach().clone() for n, q in trainable})
            norma = torch.nn.utils.clip_grad_norm_(params, base["grad_clip"], error_if_nonfinite=True)
            if trainer.lr_per_tensore(opt, trainable) != lr:
                raise RuntimeError("learning rate cambiati prima del passo")
            opt.step()
            sched.step()
            variazioni = {n: q.detach() - t for (n, q), t in zip(trainable, theta0)}
            if not all(v.isfinite().all() for v in variazioni.values()):
                raise RuntimeError(f"{p} ripetizione {r}, aggiornamento non finito")
            delta[p].append(variazioni)
            prove.append({"percorso": p, "ripetizione": r + 1, "norma_pre_clip": float(norma)})
            print(prove[-1], flush=True)
    ripristina(verifica=True)
    c["ripristini_e_stati_identici"] = len(prove) == 3 * F.RIPETIZIONI_EQUIVALENZA
    c["gradienti_presenti_finiti_e_delta_finiti"] = True  # altrimenti interruzione con i nomi
    tol = F.TOLLERANZE_LOSS
    dl = distanze_relative(perdite, abs(perdite["tutte"][0]), dettaglio=True)
    dl["massimo_assoluto"] = max(abs(a - b) for a in perdite["tutte"] for b in perdite["supervisionate"])
    res["loss"] = {"fp64": l64, "misure": perdite, "distanze": dl, "ok": entro_tol(dl, tol["loss_relativa_minima"]),
                   "errori": {p: [{"assoluto": abs(l - l64), "relativo": abs(l - l64) / abs(l64)} for l in ls]
                              for p, ls in perdite.items()}}
    res["stati"] = confronto_stati(stati, righe)
    res["stati"]["solo_arrotondamento"] = scarto(comune, g64)
    res["stati"]["fra_percorsi"] = scarto(stati["supervisionate"][0], stati["tutte"][0])
    res["stati"]["errori"] = {p: [{"fp64": scarto(g, g64), "arrotondato": scarto(g, comune),
                                  "massimo_fuori": float(g[~righe].abs().max())} for g in gs] for p, gs in stati.items()}
    c["misure_finite"] = all(math.isfinite(l) for ls in perdite.values() for l in ls) and all(
        bool(g.isfinite().all()) for gs in stati.values() for g in gs)
    res["gradienti"] = confronto_adapter(gradienti, tol["gradiente_relativo_minimo"])
    res["aggiornamenti"] = confronto_adapter(delta, tol["aggiornamento_relativo_minimo"])


def controlli_fp64(res, c, base, model, trainable, b, rif, ver):
    import torch
    import transformers

    import pilota1_addestramento as trainer
    from limite_vl import train_utils

    s = str(F.PASSO_FP64)
    res["versioni"].update(python=sys.version, transformers=transformers.__version__, cudnn=torch.backends.cudnn.version())
    res["numerica"] = {"deterministica": torch.are_deterministic_algorithms_enabled(), "seme": base["seme"],
                       "prodotti": model.projector_matmul, "train": model.training, "encoder_eval": not model.vision.training,
                       "attention_dropout": float(getattr(model.language_model.config, "attention_dropout", 0.))}
    c["condizioni_32245"] = (model.training and not model.vision.training and model.projector_matmul == trainer.PRODOTTI_STORICI
                             and all(q.dtype == torch.float32 for _, q in trainable)
                             and res["numerica"]["attention_dropout"] == rif["attention_dropout"]
                             and all(res[k] == rif[k] for k in ("tf32_globale", "riduzioni_cublas"))
                             and res["modello"]["precisione"] == rif["modello"]["precisione"])
    ex = res["esempi"]
    lab = b["labels"]
    attese = [(i, j - 1, y) for i, e in enumerate(ex) for j, y in e["label"] if j > 0]
    pos = righe_supervisionate(lab).nonzero().tolist()
    res["posizioni"] = {"testa_tutte": lab[:, 1:].numel(), "testa_supervisionate": train_utils.token_supervisionati(lab),
                        "token_totali": lab.numel(), "lunghezza": lab.size(1)}
    c["id_e_png"] = len(ex) == 16 and [e["scena"] for e in ex] == ver["loss"]["minibatch"][s]
    c["coda_storica"] = res["coda"] == trainer.CODA_STORICA and all(
        b["position_ids"][i, e["lunghezza"]:].tolist() == list(range(lab.size(1) - e["lunghezza"])) for i, e in enumerate(ex))
    c["shift_label_e_denominatore"] = (
        res["posizioni"] == rif["posizioni"][s] and lab.shape == (16, 429)
        and len(attese) == ver["loss"]["passi_registrati"][s]["token_con_label"] == 59
        and attese == [(i, j, int(lab[i, j + 1])) for i, j in pos]
        and attese == [(i, j, int(b["input_ids"][i, j + 1])) for i, j in pos])


def cmd_diagnosi_loss(args) -> int:
    import torch

    import pilota1_addestramento as trainer
    from limite_vl import pilota1_dati as D
    from limite_vl import train_utils

    t0 = time.time()
    res, c, device = inizio_gpu(args, "diagnosi-loss")
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    res["protocollo_diagnosi"] = {"job_loss": F.JOB_LOSS, "loss_32245_sha256": F.LOSS_32245_SHA256,
                                  "diagnosi": F.DIAGNOSI_LOSS, "lettura": F.LETTURA_DIAGNOSI_LOSS}
    passi = (F.PASSO_FP64,) if args.fp64 else F.PASSI_EQUIVALENZA
    if args.fp64:
        res["formato"] = "f1-efficienza-diagnosi-fp64/1"
        res["criterio"] = F.DIAGNOSI_FP64
        res["protocollo_diagnosi"] = "FP64, esito tecnico separato dalle tolleranze scientifiche"
        res["verifica"] = provenance.file_entry(args.verifica / "verifica.json")
        c["verifica_33250"] = res["verifica"]["sha256"] == F.VERIFICA_33250_SHA256
        res["selezione"] = provenance.file_entry(args.dati / "selezione.jsonl")
        c["selezione_32194"] = res["selezione"]["sha256"] == F.SELEZIONE_32194_SHA256
    tol = F.TOLLERANZE_LOSS
    base, info = config_storica()
    res["config"] = info
    c["config_di_training_di_C3_registrata"] = info["registrata"]
    c["loss_32245_registrata"] = provenance.sha256_file(args.loss / "loss.json") == F.LOSS_32245_SHA256
    rif = json.loads((args.loss / "loss.json").read_text(encoding="utf-8"))
    ver = json.loads((args.verifica / "verifica.json").read_text(encoding="utf-8"))
    ck = args.checkpoint_loss
    sha = {f: provenance.sha256_file(ck / f) for f in FILE_STATO}
    res["stato"] = {"cartella": str(ck), "sha256": sha}
    c["stato_del_passo_3500_uguale_alla_verifica"] = (ver.get("esito") == "conforme"
                                                     and sha == ver["loss"]["checkpoint"]["sha256"])
    mb = minibatch_run(args.dati, args.run, base)
    c["minibatch_uguali_a_consumati_e_passi"] = mb["ok"] and all(
        mb["lotti"][s] == ver["loss"]["minibatch"][str(s)] for s in passi)
    if not all(c.values()):
        res.update(controlli=c, esito="non conforme")
        provenance.write_new_json(args.out / "diagnosi.json", res)
        return stampa_esito(c, res["esito"], args.out / "diagnosi.json")
    by_name = {s["scena"]: s for s in mb["scene"]}
    servono = [by_name[n] for s in passi for n in mb["lotti"][s]]
    pngs = D.carica_png(args.dati / "png/addestramento.tar", servono)
    model, processor, minfo = trainer.modello_reale(base, device, adapter=ck)
    res["modello"] = minfo
    lm = model.language_model
    res["testa"] = {"modo": getattr(lm, "head_precision_mode", None), "dtype_matrice": str(lm.lm_head.weight.dtype),
                    "softcap": [lm.softcap_a, lm.softcap_b, lm.softcap_c], "righe_vocabolario": lm.lm_head.weight.shape[0]}
    c["testa_oracle_exact_bf16"] = (res["testa"]["modo"] == "oracle_exact"
                                    and lm.lm_head.weight.dtype == torch.bfloat16)
    c["tf32_spento_nelle_matmul_float32"] = not torch.backends.cuda.matmul.allow_tf32
    model.set_trainable("f1")
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    c["addestrabili_come_il_trainer"] = {n for n, _ in trainable} == model.adapter_parameter_names()
    params = [p for _, p in trainable]
    nomi = [n for n, _ in trainable]
    model.train()
    model.vision.eval()
    lotti = lotti_loss(base, processor, mb, by_name, pngs, passi, device, res)
    del pngs
    if args.fp64:
        b = lotti[F.PASSO_FP64]
        controlli_fp64(res, c, base, model, trainable, b, rif, ver)
        if all(c.values()):
            confronti_fp64(model, b, trainable, base, ck, device, res, c)
            valore = rif["equivalenza"][str(F.PASSO_FP64)]["loss"]["tutte"][0]
            res["confronto_32245"] = {"loss_stato_fisso": valore,
                                      "scarto": res["loss"]["misure"]["tutte"][0] - valore}
            res["tolleranze_rispettate"] = {"loss": res["loss"]["ok"],
                                            **{k: not res[k]["fuori_tolleranza"] for k in ("gradienti", "aggiornamenti")}}
            print("Tolleranze scientifiche", res["tolleranze_rispettate"], flush=True)
        c["stato_invariato_alla_fine"] = {f: provenance.sha256_file(ck / f) for f in FILE_STATO} == sha
        res.update(controlli=c, esito=esito(c), durata_s=round(time.time() - t0, 1))
        provenance.write_new_json(args.out / "diagnosi.json", res)
        return stampa_esito(c, res["esito"], args.out / "diagnosi.json")
    FN = {"tutte": train_utils.chunked_ce, "supervisionate": train_utils.supervised_chunked_ce}
    testa32 = TestaFormula(lm, "float32")
    rip = F.DIAGNOSI_LOSS["ripetizioni"]

    def stati(b: dict):
        torch.manual_seed(F.SEME_PASSO)
        with torch.no_grad():
            return model(**{k: v for k, v in b.items() if k != "labels"}).hidden_states.detach()

    def grad_stati(p: str, testa, h, labels):
        x = h.clone().requires_grad_(True)
        loss = FN[p](testa, x, labels)
        (g,) = torch.autograd.grad(loss, x)
        return float(loss.detach()), g.detach()

    # (a, b) gradiente degli stati con la testa del modello (bf16) e con la testa in float32
    res["stati"], replica = {}, []
    for s in F.PASSI_EQUIVALENZA:
        b = lotti[s]
        h = stati(b)
        righe = righe_supervisionate(b["labels"])
        hs = h[righe]
        replica.append(torch.equal(TestaFormula(lm, "bfloat16")._softcapped_logits(hs), lm._softcapped_logits(hs)))
        voce = {}
        for nome, testa, hh in (("testa_bf16", lm, h), ("testa_float32", testa32, h.float())):
            g, perdite = {p: [] for p in F.PERCORSI_LOSS}, {p: [] for p in F.PERCORSI_LOSS}
            for r in range(rip):
                for p in ruota(F.PERCORSI_LOSS, r):
                    l, x = grad_stati(p, testa, hh, b["labels"])
                    perdite[p].append(l)
                    g[p].append(x)
            voce[nome] = confronto_stati(g, righe) | {"loss": perdite}
            del g
        res["stati"][str(s)] = voce
        del h, hs
        torch.cuda.empty_cache()
        print(f"passo {s}: stati, testa bf16 {voce['testa_bf16']['elementi_diversi']} elementi diversi "
              f"(ulp massimo {voce['testa_bf16']['ulp_massimo']}), testa float32 distanza "
              f"{voce['testa_float32']['distanza_relativa']:.2e}", flush=True)
    c["replica_bf16_della_testa_uguale_bit_per_bit"] = all(replica)

    # (c) gradienti di tutti i tensori addestrabili con la testa in float32, come nel 32245
    def gradienti(p: str, b: dict):
        for q in params:
            q.grad = None
        torch.manual_seed(F.SEME_PASSO)
        out = model(**{k: v for k, v in b.items() if k != "labels"})
        loss = FN[p](testa32, out.hidden_states, b["labels"])
        loss.backward()
        g = [None if q.grad is None else q.grad.detach().clone() for q in params]
        for q in params:
            q.grad = None
        return float(loss.detach()), g

    eq = {}
    for s in F.PASSI_EQUIVALENZA:
        r_ = {p: [] for p in F.PERCORSI_LOSS}
        for r in range(rip):
            for p in ruota(F.PERCORSI_LOSS, r):
                r_[p].append(gradienti(p, lotti[s]))
        loss = {p: [x[0] for x in r_[p]] for p in F.PERCORSI_LOSS}
        dl = distanze_relative(loss, abs(loss["tutte"][0]))
        none_ok = len({tuple(g is None for g in x[1]) for p in F.PERCORSI_LOSS for x in r_[p]}) == 1
        tens = {}
        for j, n in enumerate(nomi):
            serie = {p: [x[1][j] for x in r_[p]] for p in F.PERCORSI_LOSS}
            if any(v is None for vs in serie.values() for v in vs):
                tens[n] = {"assente": True}
                continue
            d = distanze_relative(serie, float(serie["tutte"][0].double().norm()))
            d["rapporto"] = d["fra"] / d["entro"] if d["entro"] > 0 else None
            d["ok"] = (entro_tol(d, tol["gradiente_relativo_minimo"]) if d["norma"] > 0 else d["fra"] == 0.0)
            d["32245"] = {k: rif["equivalenza"][str(s)]["tensori"][n][k] for k in ("entro", "fra")}
            tens[n] = d
        eq[str(s)] = {"loss": loss, "distanza_loss": dl, "loss_ok": entro_tol(dl, tol["loss_relativa_minima"]),
                      "stessa_struttura_dei_gradienti": none_ok, "tensori": tens,
                      "gradienti_ok": none_ok and all(v.get("ok", False) for v in tens.values())}
        del r_
        torch.cuda.empty_cache()
        rapp = [v["rapporto"] for v in tens.values() if v.get("rapporto") is not None]
        print(f"passo {s}: testa float32, gradienti {'ok' if eq[str(s)]['gradienti_ok'] else 'FUORI TOLLERANZA'}, "
              f"rapporto fra/entro massimo {max(rapp):.2f}", flush=True)
    res["gradienti_testa_float32"] = eq
    c["misure_complete"] = (set(res["stati"]) == set(eq) == {str(s) for s in F.PASSI_EQUIVALENZA})
    c["stato_invariato_alla_fine"] = {f: provenance.sha256_file(ck / f) for f in FILE_STATO} == sha
    res["lettura"] = F.lettura_diagnosi_loss(
        righe_nulle=all(v[t]["righe_non_supervisionate_nulle"] for v in res["stati"].values()
                        for t in ("testa_bf16", "testa_float32")),
        distanza_stati_float32=max(v["testa_float32"]["distanza_relativa"] for v in res["stati"].values()),
        loss_float32_ok=all(v["loss_ok"] for v in eq.values()),
        gradienti_float32_ok=all(v["gradienti_ok"] for v in eq.values()))
    res["controlli"] = c
    res["esito"] = esito(c)
    res["durata_s"] = round(time.time() - t0, 1)
    provenance.write_new_json(args.out / "diagnosi.json", res)
    print(f"ipotesi {'confermata' if res['lettura']['ipotesi_confermata'] else 'NON confermata'}: "
          f"{res['lettura']['criteri']}", flush=True)
    return stampa_esito(c, res["esito"], args.out / "diagnosi.json")


# ---------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    spec = {"verifica": ("--dati", "--checkpoint-loss", "--run", "--out"),
            "loss": ("--verifica", "--checkpoint-loss", "--dati", "--run", "--out"),
            "diagnosi-loss": ("--verifica", "--loss", "--checkpoint-loss", "--dati", "--run", "--out")}
    for nome, opzioni in spec.items():
        p = sub.add_parser(nome)
        for o in opzioni:
            p.add_argument(o, type=Path, required=True)
        if nome == "diagnosi-loss":
            p.add_argument("--fp64", action="store_true", help="solo minibatch 3.501, verifica 33250, aggiornamenti in memoria")
    args = ap.parse_args(argv)
    return {"verifica": cmd_verifica, "loss": cmd_loss, "diagnosi-loss": cmd_diagnosi_loss}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
