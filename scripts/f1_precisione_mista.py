#!/usr/bin/env python3
"""Precisione mista e batch per i training di C3 (docs/SCHEDA_PILOTA_1.md §26). Condizioni, gruppi, misure e letture sono
registrati in limite_vl.f1_precisione_mista (M) prima del job; gli strumenti del §25 (scripts/f1_efficienza.py) e del
trainer reale si riusano. Lo stato del passo 3.500 resta in sola lettura; ogni sottocomando scrive in una cartella nuova.

Sottocomandi (launcher slurm/f1_precisione_mista_*.sbatch):
- verifica (CPU, porta del collaudo): config, stato del passo 3.500 (sha256 della verifica 32241), minibatch del run
  ricostruiti come nel trainer e uguali a consumati.tsv e passi.jsonl, minibatch 3.500-3.507 uguali a quelli della
  verifica 32241, gruppi lunghi ricalcolati da passi.jsonl e uguali ai registrati (gruppi.json, scritto qui prima del
  job GPU), letture su scenari noti.
- collaudo (GPU, un'unica allocazione): 1. RIF contro MISTA a batch 16 sui minibatch 3.500-3.507 (dtype del percorso,
  prodotti contro float64, confronto numerico, tempi); 2. B16, B32F e B32A con la precisione mista sui gruppi di 32
  esempi (tempi, padding, memoria, esaurimenti di memoria, B32F contro B32A); letture registrate e TABELLA.md.
- integrazione-prepara (CPU, §26.5): ricetta del collaudo d'integrazione uguale a quella del 32194 salvo i campi di
  M.DIFFERENZE_AMMESSE, preparazione ordinaria del trainer (corpus, piano, pesi iniziali, pesi), stato del passo 3.500
  e registri del 32194 verificati; poi, con l'esclusiva della destinazione, registrazione ordinaria (ricetta, config,
  piano) e copia dello stato del passo 3.500 come ultimo checkpoint, con consumati.tsv (le coppie del piano, uguali al
  32194 byte per byte) e passi.jsonl (le righe del 32194) fino al passo 3.500 e la provenienza in
  origine-passo-003500.json. Ricontrolla la copia con le funzioni di ripresa del trainer. Il run 32194 resta in sola
  lettura; il rapporto va in --out, una cartella nuova.
- integrazione-confronto (CPU, §26.5): destinazione del collaudo dopo slurm/train.sbatch contro il collaudo 32264
  (M.confronto_integrazione sul passo 3.500), precisione effettiva nei manifest, sonda dei prodotti nei passi e nelle
  valutazioni, dtype di adapter e stati degli ottimizzatori nei checkpoint, aggiornamento del passo 3.500 riletto dai
  checkpoint 3.500 e 3.501, tentativi e riprese; passi successivi accanto al 32194, senza criterio. Con --continuo (la
  destinazione del run continuo dallo stesso stato) anche la ripresa durante la valutazione del passo 3.501 e il
  confronto con quel run (ripresa_nella_valutazione).
- integrazione-prepara e integrazione-confronto col batch effettivo 32 (§26.6), scelti dalla ricetta che dichiara
  addestramento.esempi_per_microbatch (config/runs/c3-mm1-mista-b32a-collaudo.json): piano a 32 = coppie consecutive di
  minibatch del 32194, stato del passo 3.500 come checkpoint del passo 1.750 (stato_b32a: ottimizzatori invariati, col
  learning rate del passo 3.500; schedule al passo 1.750 di 1.803), consumati.tsv con gli stessi esempi nello stesso
  ordine e righe di passi.jsonl ricostruite; poi il passo 1.750 contro il B32A del 32264 sul gruppo S1
  (M.confronto_b32a: loss, norma prima del clip, norme per gruppo, microbatch) e i controlli di controlli_b32a
  (learning rate, microbatch di ogni passo coi pesi t_i / T, scelta registrata, consumati, stato finale).
"""
from __future__ import annotations

import argparse
import copy
import gc
import itertools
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
import f1_efficienza as FES  # noqa: E402
import f1_encoder_bf16 as EB  # noqa: E402
from limite_vl import f1_precisione_mista as M  # noqa: E402
from limite_vl import provenance  # noqa: E402

FORMATO = {k: f"{M.SERIE}-{k}/1" for k in ("verifica", "gruppi", "collaudo", "integrazione-prepara",
                                            "integrazione-confronto")}
FILE_STATO = ("vl_adapter.safetensors", "stato.pt", "vl_config.json")
GIB = M.GIB
DISPOSITIVO = "cuda"  # "cpu" solo nel collaudo finto dei test (tests/test_f1_precisione_mista.py)
PARZIALE: dict = {}  # risultati e controlli del collaudo in corso, scritti da main se un'eccezione lo interrompe


class Dispositivo:
    """Sincronizzazione e memoria del dispositivo del collaudo. Su CPU (solo collaudo finto dei test) non si sincronizza
    e la memoria vale 0: tempi e memoria lì non hanno significato."""

    def __init__(self, device):
        import torch

        self.torch, self.device, self.cuda = torch, device, device.type == "cuda"

    def sync(self) -> None:
        if self.cuda:
            self.torch.cuda.synchronize(self.device)

    def reset(self) -> None:
        if self.cuda:
            self.torch.cuda.reset_peak_memory_stats(self.device)

    def allocata(self) -> int:
        return int(self.torch.cuda.memory_allocated(self.device)) if self.cuda else 0

    def picco(self) -> int:
        return int(self.torch.cuda.max_memory_allocated(self.device)) if self.cuda else 0

    def picco_riservata(self) -> int:
        return int(self.torch.cuda.max_memory_reserved(self.device)) if self.cuda else 0

    def svuota(self) -> None:
        if self.cuda:
            self.torch.cuda.empty_cache()

    def totale(self) -> int:
        return int(self.torch.cuda.get_device_properties(self.device).total_memory) if self.cuda else 0


def nel_job(nome: str) -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit(f"f1_precisione_mista.py {nome} va eseguito in un job SLURM")


def esito(c: dict) -> str:
    return "conforme" if c and all(c.values()) else "non conforme"


def passi_necessari() -> list[int]:
    return sorted(set(M.PASSI) | {s for g in M.GRUPPI_STANDARD + M.GRUPPI_LUNGHI for s in g})


def nome_gruppo(i: int) -> str:
    n = len(M.GRUPPI_STANDARD)
    return f"S{i + 1}" if i < n else f"L{i - n + 1}"


def gruppi_registrati() -> list[dict]:
    return [{"nome": nome_gruppo(i), "tipo": "standard" if i < len(M.GRUPPI_STANDARD) else "lunghi", "passi": list(g)}
            for i, g in enumerate(M.GRUPPI_STANDARD + M.GRUPPI_LUNGHI)]


def minibatch_run(dati_dir: Path, run: Path, cfg: dict, passi: list[int]) -> dict:
    """Lotti dei passi richiesti ricostruiti dall'ordine registrato (come il trainer) e confronto con consumati.tsv e
    passi.jsonl del run (sola lettura)."""
    import pilota1_addestramento as trainer
    from limite_vl import f1_dati
    from limite_vl import pilota1_dati as D

    scenes, _ = f1_dati.scene_selezione(dati_dir / "selezione.jsonl")
    batches = D.lotti(D.ordine(scenes, cfg["seme"], cfg["epoche"]), cfg["esempi_per_passo"])
    cons: dict[int, list[str]] = {}
    for passo, scena in trainer.leggi_consumati(run / "consumati.tsv", M.PASSI_TOTALI_RUN):
        if passo in passi:
            cons.setdefault(passo, []).append(scena)
    righe = D.leggi_jsonl(run / "passi.jsonl")
    rec = {int(r["passo"]): r for r in righe if int(r["passo"]) in passi}
    ok = (len(batches) == M.PASSI_TOTALI_RUN and all(batches[s] == cons.get(s) for s in passi)
          and all(rec.get(s, {}).get("esempi") == len(batches[s]) == M.ESEMPI_MICRO for s in passi))
    return {"scene": scenes, "lotti": {s: batches[s] for s in passi}, "passi": rec, "righe_passi": righe, "ok": ok}


# ---------------------------------------------------------------- verifica (CPU)

def scenari_letture() -> dict:
    tot = 100 * GIB

    def es(eps, amp=0.2, compl=8, picco=40 * GIB):
        return {"esempi_s": eps, "ampiezza_esempi_s": amp, "gruppi_completati": compl, "gruppi": 8,
                "picco_allocato": picco}

    b16 = es(20.0)
    casi = {"b32a_piu_veloce": ({"B16": b16, "B32F": es(23.0, picco=80 * GIB), "B32A": es(23.5)}, "B32A"),
            "b32f_esaurisce_memoria": ({"B16": b16, "B32F": es(30.0, compl=6), "B32A": es(23.0)}, "B32A"),
            "guadagno_sotto_il_10": ({"B16": b16, "B32F": es(21.5), "B32A": es(21.0)}, "B16"),
            "guadagno_nel_rumore": ({"B16": b16, "B32F": es(22.4, amp=3.0), "B32A": es(21.0)}, "B16"),
            "b32f_oltre_il_margine": ({"B16": b16, "B32F": es(25.0, picco=95 * GIB), "B32A": es(22.5)}, "B32A"),
            "limite_esatto_10": ({"B16": b16, "B32F": es(21.0), "B32A": es(22.0)}, "B32A"),
            "b32f_piu_veloce": ({"B16": b16, "B32F": es(26.0, picco=85 * GIB), "B32A": es(23.0)}, "B32F")}
    out = {n: {"scelta": M.lettura_batch(e, tot)["scelta"], "attesa": a} for n, (e, a) in casi.items()}
    t = lambda a, va, b, vb: {"RIF": {"mediana_s": a, "ampiezza_s": va}, "MISTA": {"mediana_s": b, "ampiezza_s": vb}}  # noqa: E731
    lp = M.lettura_precisione(t(0.90, 0.02, 0.60, 0.02), {"RIF": 40 * GIB, "MISTA": 39 * GIB})
    out["precisione_distinguibile"] = {"scelta": lp["distinguibile"], "attesa": True}
    lp = M.lettura_precisione(t(0.90, 0.03, 0.89, 0.02), {"RIF": 40 * GIB, "MISTA": 40 * GIB})
    out["precisione_nel_rumore"] = {"scelta": lp["distinguibile"], "attesa": False}
    out["microbatch"] = {"scelta": M.dividi_microbatch([5, 3, 3, 9] * 8),
                         "attesa": (sorted([1, 2, 5, 6, 9, 10, 13, 14, 17, 18, 21, 22, 25, 26, 29, 30]),
                                    sorted([0, 3, 4, 7, 8, 11, 12, 15, 16, 19, 20, 23, 24, 27, 28, 31]))}
    out["padding"] = {"scelta": M.posizioni_padding([[3, 5], [4, 4, 1]]), "attesa": 2 + 3}
    for v in out.values():
        v["ok"] = v["scelta"] == v["attesa"]
    return out


def cmd_verifica(args) -> int:
    nel_job("verifica")
    t0 = time.time()
    c: dict[str, bool] = {}
    res: dict = {"formato": FORMATO["verifica"], "job_id": os.environ.get("SLURM_JOB_ID"), "nodo": platform.node(),
                 "codice": provenance.code_identity(ROOT), "criterio": M.CRITERIO}
    base, info = EB.config_base()
    res["config"] = info
    c["config_di_C3_registrata"] = info["sha256"] == M.CONFIG_SHA256 and base["vision_precision"] == "fp32"
    ck = args.checkpoint
    vl = json.loads((ck / "vl_config.json").read_text(encoding="utf-8"))
    res["stato"] = {"cartella": str(ck), "sha256": {f: provenance.sha256_file(ck / f) for f in FILE_STATO},
                    "architettura": EB.architettura_vl(vl)}
    c["stato_del_passo_3500_registrato"] = (ck.as_posix().endswith(M.CHECKPOINT_STATO)
                                            and res["stato"]["sha256"] == M.STATO_SHA256
                                            and EB.architettura_vl(vl) == M.ARCHITETTURA)
    res["verifica_32241"] = {"file": str(args.verifica_32241), "sha256": provenance.sha256_file(args.verifica_32241)}
    v41 = json.loads(args.verifica_32241.read_text(encoding="utf-8"))
    c["verifica_32241_registrata_e_conforme"] = (res["verifica_32241"]["sha256"] == M.VERIFICA_32241_SHA256
                                                 and v41.get("esito") == "conforme"
                                                 and v41["loss"]["checkpoint"]["sha256"] == M.STATO_SHA256)
    res["run"] = {f: provenance.sha256_file(args.run / f) for f in ("passi.jsonl", "consumati.tsv")}
    c["passi_e_consumati_del_run_registrati"] = (res["run"]["passi.jsonl"] == M.PASSI_RUN_SHA256
                                                 and res["run"]["consumati.tsv"] == M.CONSUMATI_RUN_SHA256)
    passi = passi_necessari()
    mb = minibatch_run(args.dati, args.run, base, passi)
    c["minibatch_uguali_a_consumati_e_passi"] = mb["ok"]
    c["minibatch_3500_3507_uguali_alla_verifica_32241"] = all(
        mb["lotti"][s] == v41["loss"]["minibatch"][str(s)] for s in M.PASSI)
    lunghi = M.gruppi_lunghi(mb["righe_passi"])
    res["gruppi_lunghi_ricalcolati"] = [list(g) for g in lunghi]
    c["gruppi_lunghi_uguali_ai_registrati"] = lunghi == M.GRUPPI_LUNGHI
    coppie = {tuple(x["passi"]): x for x in M.coppie_run(mb["righe_passi"])}
    gruppi = gruppi_registrati()
    for g in gruppi:
        g["lunghezze_riempite_run"] = [int(mb["passi"][s]["token_totali"]) // M.ESEMPI_MICRO for s in g["passi"]]
        g["massima_run"] = coppie[tuple(g["passi"])]["massima"]
        g["scene"] = [n for s in g["passi"] for n in mb["lotti"][s]]
    c["gruppi_di_32_scene_distinte"] = all(len(g["scene"]) == len(set(g["scene"])) == M.ESEMPI_GRUPPO for g in gruppi)
    c["gruppi_standard_coppie_pari"] = all(g["passi"][0] % 2 == 0 and g["passi"][1] == g["passi"][0] + 1 for g in gruppi)
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    fg = args.out / "gruppi.json"
    provenance.write_new_json(fg, {"formato": FORMATO["gruppi"], "gruppi": gruppi,
                                   "lotti": {str(s): mb["lotti"][s] for s in passi}})
    res["gruppi"] = {"file": str(fg), "sha256": provenance.sha256_file(fg),
                     "riassunto": [{k: g[k] for k in ("nome", "tipo", "passi", "lunghezze_riempite_run")} for g in gruppi]}
    res["passi_registrati"] = {s: {k: mb["passi"][s][k] for k in ("loss", "norma_gradiente", "secondi", "secondi_dati",
                                                                  "token_con_label", "token_totali", "token_immagine",
                                                                  "memoria_picco_byte") if k in mb["passi"][s]}
                               for s in passi}
    res["scenari_letture"] = scenari_letture()
    c["letture_su_scenari_noti"] = all(x["ok"] for x in res["scenari_letture"].values())
    c["solo_addestramento_riservato_chiuso"] = True
    res["controlli"] = c
    res["esito"] = esito(c)
    res["durata_s"] = round(time.time() - t0, 1)
    provenance.write_new_json(args.out / "verifica.json", res)
    return EB.stampa_esito(c, res["esito"], args.out / "verifica.json")


# ---------------------------------------------------------------- misure comuni (GPU)

def vett_norma(u) -> float:
    return math.sqrt(sum(float(x.double().pow(2).sum()) for x in u))


def vett_dist(u, v) -> float:
    return math.sqrt(sum(float((x.double() - y.double()).pow(2).sum()) for x, y in zip(u, v)))


def vett_coseno(u, v) -> float | None:
    nu, nv = vett_norma(u), vett_norma(v)
    if nu == 0 or nv == 0:
        return None
    return sum(float((x.double() * y.double()).sum()) for x, y in zip(u, v)) / (nu * nv)


def confronto(a: list, b: list, nomi: tuple[str, str]) -> dict:
    """a, b: ripetizioni di due condizioni; ogni ripetizione è un float o un elenco di tensori. Distanze relative alla
    norma (al valore assoluto) della prima ripetizione di a: mediana e massimo fra le condizioni, massimo entro
    ciascuna; coseno fra le prime ripetizioni."""
    if isinstance(a[0], float):
        dist, norma = (lambda x, y: abs(x - y)), (lambda x: abs(x))
    else:
        dist, norma = vett_dist, vett_norma
    n = norma(a[0]) or 1.0
    fra = [dist(x, y) for x in a for y in b]
    out = {f"norma_{nomi[0]}": norma(a[0]), f"norma_{nomi[1]}": norma(b[0]),
           "fra_mediana": statistics.median(fra) / n, "fra_max": max(fra) / n,
           f"entro_{nomi[0]}_max": max(dist(x, y) for x, y in itertools.combinations(a, 2)) / n if len(a) > 1 else 0.0,
           f"entro_{nomi[1]}_max": max(dist(x, y) for x, y in itertools.combinations(b, 2)) / n if len(b) > 1 else 0.0}
    if not isinstance(a[0], float):
        out["coseno"] = vett_coseno(a[0], b[0])
    out["rapporto_fra_entro"] = (out["fra_mediana"] / max(out[f"entro_{nomi[0]}_max"], out[f"entro_{nomi[1]}_max"])
                                 if max(out[f"entro_{nomi[0]}_max"], out[f"entro_{nomi[1]}_max"]) > 0 else None)
    return out


def per_gruppo(nomi: list[str], tensori: list) -> dict[str, list]:
    out: dict[str, list] = {}
    for n, t in zip(nomi, tensori):
        g = M.gruppo_tensore(n)
        out.setdefault(g, []).append(t)
        if g in M.PROIETTORI:
            out.setdefault("proiettori", []).append(t)
    return out


def confronto_rip(rip: dict[str, list[dict]], nomi_cond: tuple[str, str], nomi: list[str]) -> dict:
    """Ripetizioni {condizione: [{"loss", "norma", "g", "delta", ...}]} -> loss, norma, gradienti e aggiornamenti per
    proiettore."""
    a, b = (rip[c] for c in nomi_cond)
    out = {"loss": {c: [r["loss"] for r in rip[c]] for c in nomi_cond},
           "norma_prima_del_clip": {c: [r["norma"] for r in rip[c]] for c in nomi_cond},
           "confronto_loss": confronto([r["loss"] for r in a], [r["loss"] for r in b], nomi_cond),
           "confronto_norma": confronto([r["norma"] for r in a], [r["norma"] for r in b], nomi_cond),
           "gradienti": {}, "aggiornamento": {}}
    for chiave, dest in (("g", "gradienti"), ("delta", "aggiornamento")):
        ga = [per_gruppo(nomi, r[chiave]) for r in a]
        gb = [per_gruppo(nomi, r[chiave]) for r in b]
        for g in ga[0]:
            out[dest][g] = confronto([x[g] for x in ga], [x[g] for x in gb], nomi_cond)
    return out


def gruppo_lotti(model, processor, pngs, by_name, nomi_scene: list[str], cfg: dict, device, quale: str) -> dict:
    """Esempi dei PNG, poi i lotti di una configurazione sulla GPU: B16 (due minibatch originali), B32F (32 nell'ordine
    originale), B32A (16 corti e 16 lunghi, padding separato). Restituisce lotti, lunghezze e microbatch."""
    import torch

    import pilota1_addestramento as trainer
    from limite_vl import pilota1_dati as D

    ex = [D.esempio(processor, pngs[n], by_name[n]["domanda"], by_name[n]["risposta"], cfg["contratto"])
          for n in nomi_scene]
    lung = [len(e) for e in ex]
    if quale == "B16":
        parti = [list(range(M.ESEMPI_MICRO)), list(range(M.ESEMPI_MICRO, M.ESEMPI_GRUPPO))]
    elif quale == "B32F":
        parti = [list(range(M.ESEMPI_GRUPPO))]
    else:
        parti = list(M.dividi_microbatch(lung))
    lotti = [{k: v.to(device) for k, v in trainer.collate([ex[i] for i in p]).items() if torch.is_tensor(v)}
             for p in parti]
    return {"lotti": lotti, "lunghezze": lung, "parti": parti}


def descrivi_lotti(g: dict) -> dict:
    lotti = g["lotti"]
    sup = [int((b["labels"][:, 1:] != -100).sum()) for b in lotti]
    return {"righe": [int(b["input_ids"].shape[0]) for b in lotti], "lunghezza": [int(b["input_ids"].shape[1]) for b in lotti],
            "token_processati": sum(int(b["input_ids"].numel()) for b in lotti),
            "padding": M.posizioni_padding([[g["lunghezze"][i] for i in p] for p in g["parti"]]),
            "padding_dai_tensori": sum(int(b["input_ids"].numel()) for b in lotti) - sum(g["lunghezze"]),
            "supervisionati": sup}


# ---------------------------------------------------------------- collaudo (GPU)

def cmd_collaudo(args) -> int:  # noqa: C901 (un'unica allocazione, tutte le misure in ordine)
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten

    import pilota1_addestramento as trainer
    from limite_vl import modeling
    from limite_vl import pilota1_dati as D
    from limite_vl import train_utils

    nel_job("collaudo")
    if DISPOSITIVO == "cuda" and not torch.cuda.is_available():
        sys.exit("serve una GPU")
    t0 = time.time()
    device = torch.device(DISPOSITIVO)
    cu = Dispositivo(device)
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    res: dict = {"formato": FORMATO["collaudo"], "job_id": os.environ.get("SLURM_JOB_ID"), "criterio": M.CRITERIO}
    FES.identita(res)
    res["memoria_totale_gpu"] = cu.totale()
    c: dict[str, bool] = {}
    PARZIALE.update(res=res, controlli=c, out=args.out, t0=t0)

    def scrivi_e_esci() -> int:
        res["controlli"], res["esito"], res["durata_s"] = c, esito(c), round(time.time() - t0, 1)
        provenance.write_new_json(args.out / "collaudo.json", res)
        return EB.stampa_esito(c, res["esito"], args.out / "collaudo.json")

    ver = json.loads((args.verifica / "verifica.json").read_text(encoding="utf-8"))
    gj = json.loads((args.verifica / "gruppi.json").read_text(encoding="utf-8"))
    c["verifica_conforme"] = ver.get("esito") == "conforme"
    base, info = EB.config_base()
    c["config_di_C3_registrata"] = info["sha256"] == M.CONFIG_SHA256 and base["vision_precision"] == "fp32"
    ck = args.checkpoint
    sha = {f: provenance.sha256_file(ck / f) for f in FILE_STATO}
    res["stato"] = {"cartella": str(ck), "sha256": sha}
    c["stato_del_passo_3500_registrato"] = sha == M.STATO_SHA256 == ver["stato"]["sha256"]
    passi = passi_necessari()
    mb = minibatch_run(args.dati, args.run, base, passi)
    c["minibatch_uguali_alla_verifica"] = mb["ok"] and all(mb["lotti"][s] == gj["lotti"][str(s)] for s in passi)
    gruppi = gruppi_registrati()
    c["gruppi_uguali_alla_verifica"] = ([{k: g[k] for k in ("nome", "tipo", "passi")} for g in gj["gruppi"]]
                                        == gruppi and provenance.sha256_file(args.verifica / "gruppi.json")
                                        == ver["gruppi"]["sha256"])
    if not all(c.values()):
        return scrivi_e_esci()
    by_name = {s["scena"]: s for s in mb["scene"]}
    servono = [by_name[n] for s in passi for n in mb["lotti"][s]]
    pngs = D.carica_png(args.dati / "png/addestramento.tar", servono)
    model, processor, minfo = trainer.modello_reale(base, device, adapter=ck)
    res["modello"] = minfo
    model.set_trainable("f1")
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    nomi = [n for n, _ in trainable]
    params = [p for _, p in trainable]
    c["addestrabili_come_il_trainer"] = set(nomi) == model.adapter_parameter_names()
    opt, sched, groups = trainer.costruisci_ottimizzatore(base, trainable, M.PASSI_TOTALI_RUN, device)
    stato = torch.load(ck / "stato.pt", map_location=device, weights_only=True)
    opt.load_state_dict(stato["ottimizzatore"])
    sched.load_state_dict(stato["schedule"])
    c["stato_al_passo_3500"] = int(stato["passo"]) == M.PASSO_STATO
    del stato
    model.train()
    model.vision.eval()
    # torre BF16 di SigLIP2 = la FP32 arrotondata (come from_pretrained con vision_precision bf16)
    torri = {M.RIF: model.vision,
             M.MISTA: modeling.load_vision_tower(minfo["snapshot_encoder"], torch.bfloat16).to(device)}
    for t in torri.values():
        t.requires_grad_(False)
        t.eval()
    sr, sm = dict(torri[M.RIF].state_dict()), dict(torri[M.MISTA].state_dict())
    c["encoder_bf16_uguale_al_fp32_arrotondato"] = sorted(sr) == sorted(sm) and all(
        torch.equal(sm[k], sr[k].to(sm[k].dtype)) and (not sr[k].is_floating_point() or sm[k].dtype == torch.bfloat16)
        for k in sr)
    del sr, sm
    byte_torre = {k: sum(x.numel() * x.element_size() for x in itertools.chain(t.parameters(), t.buffers()))
                  for k, t in torri.items()}
    res["byte_torri_encoder"] = byte_torre
    theta0 = [p.detach().clone() for p in params]
    opt0 = copy.deepcopy(opt.state_dict())
    sched0 = copy.deepcopy(sched.state_dict())
    lr0 = trainer.lr_per_tensore(opt, trainable)

    def ripristina() -> None:
        with torch.no_grad():
            for p, t in zip(params, theta0):
                p.copy_(t)
        opt.load_state_dict(copy.deepcopy(opt0))
        sched.load_state_dict(copy.deepcopy(sched0))
        opt.zero_grad(set_to_none=True)

    def usa(cond: str) -> None:
        if model.vision is not torri[cond]:
            model.vision = torri[cond]
        model.config.vision_precision = M.VISION_PRECISION[cond]
        model.set_projector_matmul(M.PRODOTTI_PROIETTORI[cond])

    def aggiornamento(micro: list[dict], pesi: list, cattura: bool = False, fasi: list | None = None):
        opt.zero_grad(set_to_none=True)
        perdite = []
        for b, w in zip(micro, pesi):
            torch.manual_seed(M.SEME_PASSO)
            out = model(**{k: v for k, v in b.items() if k != "labels"})
            loss = train_utils.chunked_ce(model.language_model, out.hidden_states, b["labels"])
            if fasi is not None:
                cu.sync()
                fasi.append(("forward", time.perf_counter()))
            (loss if w is None else loss * w).backward()
            if fasi is not None:
                cu.sync()
                fasi.append(("backward", time.perf_counter()))
            perdite.append(loss.detach())
            del out, loss
        g = [p.grad.detach().clone() for p in params] if cattura else None
        norma = torch.nn.utils.clip_grad_norm_(params, base["grad_clip"])
        opt.step()
        sched.step()
        if fasi is not None:
            cu.sync()
            fasi.append(("aggiornamento", time.perf_counter()))
        return perdite, norma, g

    def ripetizione(micro, pesi) -> dict:
        perdite, norma, g = aggiornamento(micro, pesi, cattura=True)
        delta = [(p.detach() - t) for p, t in zip(params, theta0)]
        ls = [float(x) for x in perdite]
        loss = ls[0] if pesi == [None] else math.fsum(l * w for l, w in zip(ls, pesi))
        return {"loss": loss, "loss_microbatch": ls, "norma": float(norma), "g": g, "delta": delta,
                "finiti": bool(all(bool(torch.isfinite(x).all()) for x in g)) and all(math.isfinite(x) for x in ls)}

    # lotti da 16 di tutti i passi necessari, lunghezze uguali al run
    esempi = {s: [D.esempio(processor, pngs[n], by_name[n]["domanda"], by_name[n]["risposta"], base["contratto"])
                  for n in mb["lotti"][s]] for s in passi}
    b16 = {s: {k: v.to(device) for k, v in trainer.collate(esempi[s]).items() if torch.is_tensor(v)} for s in passi}
    res["lotti_16"] = {s: {"token_totali": int(b["input_ids"].numel()), "token_con_label": int((b["labels"] != -100).sum()),
                           "token_immagine": int((b["input_ids"] == modeling.IMAGE_PAD_ID).sum())} for s, b in b16.items()}
    c["lotti_uguali_al_run"] = all(res["lotti_16"][s][k] == mb["passi"][s][k] for s in passi
                                   for k in ("token_totali", "token_con_label", "token_immagine"))
    if not all(c.values()):
        return scrivi_e_esci()

    # ======================================================== 1. precisione a batch 16
    # ---- 1a. esame dei dtype su un passo completo per condizione
    class Regioni(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.pila = ["fuori"]
            self.ops: list[dict] = []
            self.pausa = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            if self.pausa == 0:
                ins = [t for t in tree_flatten((args, kwargs))[0] if isinstance(t, torch.Tensor)]
                outs = [t for t in tree_flatten(out)[0] if isinstance(t, torch.Tensor)]
                self.ops.append({"regione": self.pila[-1], "op": func.overloadpacket.__name__,
                                 "ingressi": [str(t.dtype) for t in ins], "forme": [list(t.shape) for t in ins],
                                 "uscite": [str(t.dtype) for t in outs]})
            return out

    def esame(cond: str, b: dict) -> dict:
        usa(cond)
        ripristina()
        reg = Regioni()
        cat: dict = {"tf32": [], "enc": [], "aux_enc": {}, "pin": {}, "fc": {}, "rein": [], "chiamate": {}}
        mods = model.projector_modules()

        def entra(nome):
            reg.pila.append(nome)

        def esci(*_a):
            reg.pila.pop()

        def in_pausa(fn):
            def h(*a):
                reg.pausa += 1
                try:
                    return fn(*a)
                finally:
                    reg.pausa -= 1
            return h

        hooks = []
        v = model.vision

        @in_pausa
        def enc_pre(m, a):
            cat["tf32"].append((bool(torch.backends.cuda.matmul.allow_tf32), bool(torch.backends.cudnn.allow_tf32)))

        @in_pausa
        def enc_post(m, a, o):
            cat["enc"].append(o.last_hidden_state.detach().clone())

        hooks += [v.register_forward_pre_hook(lambda m, a: (enc_pre(m, a), entra("encoder"))[0]),
                  v.register_forward_hook(lambda m, a, o: (esci(), enc_post(m, a, o))[0])]
        for blk, _ in model.aux:
            hooks.append(v.encoder.layers[blk].register_forward_hook(in_pausa(
                lambda m, a, o, blk=blk: cat["aux_enc"].setdefault(str(blk), []).append(
                    (o[0] if isinstance(o, tuple) else o).detach().clone()))))
        for k, p in mods.items():
            cat["chiamate"][k] = 0

            def pre(m, a, k=k):
                n = cat["chiamate"][k]
                cat["chiamate"][k] += 1
                in_pausa(lambda: cat["pin"].setdefault(k, []).append((str(a[0].dtype), a[0].detach().clone())))()
                entra(f"proiettore:{k}:{n}")

            hooks += [p.register_forward_pre_hook(pre), p.register_forward_hook(lambda m, a, o: esci())]
            for fn in ("fc1", "fc2"):
                @in_pausa
                def fc_post(m, a, o, k=k, fn=fn):
                    x = a[0]
                    voce = {"x": x.detach().clone(), "y": o.detach().clone(), "dtype_x": str(x.dtype),
                            "dtype_y": str(o.dtype), "gx": None, "gy": None}
                    cat["fc"].setdefault((k, fn), []).append(voce)
                    if x.requires_grad:
                        x.register_hook(in_pausa(lambda g, voce=voce: voce.__setitem__("gx", g.detach().clone())))
                    o.register_hook(in_pausa(lambda g, voce=voce: voce.__setitem__("gy", g.detach().clone())))
                hooks.append(getattr(p, fn).register_forward_hook(fc_post))
        lm = model.language_model.model
        hooks += [lm.register_forward_pre_hook(lambda m, a: entra("decoder")),
                  lm.register_forward_hook(lambda m, a, o: esci())]
        originale = modeling.reinjection_sum

        def somma(hidden, residual, mode="diretta"):
            entra(f"reiniezione:{len(cat['rein'])}")
            try:
                out = originale(hidden, residual, mode)
            finally:
                esci()
            cat["rein"].append({"hidden": str(hidden.dtype), "residuo": str(residual.dtype), "uscita": str(out.dtype),
                                "modo": mode})
            return out

        modeling.reinjection_sum = somma
        try:
            with reg:
                opt.zero_grad(set_to_none=True)
                torch.manual_seed(M.SEME_PASSO)
                out = model(**{k: x for k, x in b.items() if k != "labels"})
                entra("loss")
                loss = train_utils.chunked_ce(model.language_model, out.hidden_states, b["labels"])
                esci()
                entra("backward")
                loss.backward()
                esci()
                reg.pausa += 1
                grads = {n: p.grad.detach().clone() for n, p in trainable}
                reg.pausa -= 1
                entra("ottimizzatore")
                torch.nn.utils.clip_grad_norm_(params, base["grad_clip"])
                opt.step()
                sched.step()
                esci()
        finally:
            modeling.reinjection_sum = originale
            for h in hooks:
                h.remove()
        r: dict = {"loss": float(loss.detach()), "pila_finale": list(reg.pila), "operazioni": len(reg.ops)}
        del out, loss
        # pesi, gradienti e stati
        enc = EB.elementi_per_dtype(model.vision.parameters())
        dec = EB.elementi_per_dtype(model.language_model.parameters())
        stati: dict[str, list[str]] = {}
        for on, o in opt.ottimizzatori.items():
            for st in o.state.values():
                for kk, vv in st.items():
                    if torch.is_tensor(vv) and vv.is_floating_point():
                        stati.setdefault(f"{on}.{kk}", [])
                        if str(vv.dtype) not in stati[f"{on}.{kk}"]:
                            stati[f"{on}.{kk}"].append(str(vv.dtype))
        r["pesi"] = {"encoder": enc, "decoder": dec,
                     "quota_decoder_bf16": dec.get("torch.bfloat16", 0) / sum(dec.values()),
                     "adapter": sorted({str(p.dtype) for p in params}),
                     "gradienti": sorted({str(g.dtype) for g in grads.values()}),
                     "gradienti_finiti": all(bool(torch.isfinite(g).all()) for g in grads.values()),
                     "stati_ottimizzatori": stati,
                     "attenzione": {"encoder": model.vision.config._attn_implementation,
                                    "decoder": model.language_model.config._attn_implementation}}
        r["pesi"]["ok"] = bool(set(enc) == {M.DTYPE_ENCODER[cond]}
                               and r["pesi"]["quota_decoder_bf16"] >= M.TOLLERANZE["decoder_bf16_minimo"]
                               and r["pesi"]["adapter"] == [M.F32] and r["pesi"]["gradienti"] == [M.F32]
                               and r["pesi"]["gradienti_finiti"] and stati
                               and all(d == [M.F32] for d in stati.values())
                               and r["pesi"]["attenzione"] == {"encoder": "sdpa", "decoder": "sdpa"})
        # encoder: moltiplicazioni nella precisione della condizione, TF32 spento, confine float32 esatto
        ops_enc = [o for o in reg.ops if o["regione"] == "encoder"]
        mat_enc = [o for o in ops_enc if o["op"] in M.MATMUL_ATEN]
        r["encoder"] = {"moltiplicazioni": M.conteggio_firme(mat_enc), "tf32": cat["tf32"],
                        "dtype_uscita": sorted({str(t.dtype) for t in cat["enc"]})}
        conf = []
        for k in mods:
            sorg = cat["enc"] if k == "principale" else cat["aux_enc"].get(k, [])
            ins = cat["pin"].get(k, [])
            conf.append(len(sorg) == len(ins) > 0 and all(d == M.F32 and torch.equal(x, e.float())
                                                         for (d, x), e in zip(ins, sorg)))
        r["encoder"]["confine_float32_esatto"] = all(conf)
        r["encoder"]["ok"] = bool(mat_enc and all(set(M.floating(o["ingressi"])) == {M.DTYPE_ENCODER[cond]} for o in mat_enc)
                                  and cat["tf32"] and all(t == (False, False) for t in cat["tf32"])
                                  and r["encoder"]["dtype_uscita"] == [M.DTYPE_ENCODER[cond]] and all(conf))
        # proiettori: una voce per chiamata
        r["proiettori"] = {}
        ok_p = True
        for k, p in mods.items():
            chiamate = []
            for n in range(cat["chiamate"][k]):
                ops = [o for o in reg.ops if o["regione"] == f"proiettore:{k}:{n}"]
                tok = [v["x"].shape[0] for v in (cat["fc"][(k, "fc1")][n], cat["fc"][(k, "fc2")][n])]
                esame_ops = M.operatori_proiettore(
                    ops, cond, [[tok[0], p.fc1.in_features], [tok[1], p.fc2.in_features]],
                    [list(p.fc1.weight.shape), list(p.fc2.weight.shape)])
                dt = {fn: (cat["fc"][(k, fn)][n]["dtype_x"], cat["fc"][(k, fn)][n]["dtype_y"]) for fn in ("fc1", "fc2")}
                esame_ops["dtype_fc"] = dt
                esame_ops["ok"] = bool(esame_ops["ok"] and all(d == (M.F32, M.F32) for d in dt.values()))
                esame_ops["registro"] = ops
                chiamate.append(esame_ops)
                ok_p = ok_p and esame_ops["ok"]
            r["proiettori"][k] = chiamate
            ok_p = ok_p and bool(chiamate)
        r["proiettori_ok"] = ok_p
        # reiniezione: due somme per forward (blocchi 0 e 1), RMS e somma in float32, un arrotondamento
        r["reiniezione"] = []
        for n, info_r in enumerate(cat["rein"]):
            e_r = M.operatori_reiniezione([o for o in reg.ops if o["regione"] == f"reiniezione:{n}"])
            e_r.update(info_r)
            e_r["ok"] = bool(e_r["ok"] and info_r["residuo"] == M.F32 and info_r["modo"] == "rms"
                             and info_r["hidden"] == info_r["uscita"] == M.B16)
            r["reiniezione"].append(e_r)
        r["reiniezione_ok"] = (len(r["reiniezione"]) == len([d for _, d in model.aux if d != modeling.AUX_INPUT])
                               and all(x["ok"] for x in r["reiniezione"]))
        # firme per regione (decoder, loss, ottimizzatore e backward si confrontano fra le condizioni)
        r["firme"] = {reg_n: M.conteggio_firme([o for o in reg.ops if o["regione"] == reg_n])
                      for reg_n in ("decoder", "loss", "ottimizzatore", "backward", "fuori")}
        r["moltiplicazioni_backward"] = M.moltiplicazioni_backward([o for o in reg.ops if o["regione"] == "backward"])
        r["chiamate_proiettori"] = dict(cat["chiamate"])
        # prodotti dei proiettori contro float64 sugli stessi fattori (bf16 in MISTA)
        t0n = dict(zip(nomi, theta0))

        def f64(t):
            return (t.to(torch.bfloat16) if cond == M.MISTA else t).double()

        def rel(x, ref):
            nr = float(ref.norm())
            return float((x.double() - ref).norm()) / nr if nr > 0 else float((x.double() - ref).norm())

        prodotti = {}
        for k in mods:
            pre_n = M.PREFISSI[k]
            for fn in ("fc1", "fc2"):
                w = f64(t0n[f"{pre_n}{fn}.weight"])
                bb = t0n[f"{pre_n}{fn}.bias"].double()
                gw_ref = torch.zeros_like(w)
                ey, egx = [], []
                presenti = True
                for voce in cat["fc"][(k, fn)]:
                    xx = f64(voce["x"])
                    ey.append(rel(voce["y"], xx @ w.t() + bb))
                    if voce["gy"] is None or voce["gx"] is None:
                        presenti = False
                        continue
                    gg = f64(voce["gy"])
                    egx.append(rel(voce["gx"], gg @ w))
                    gw_ref += gg.t() @ xx
                egw = rel(grads[f"{pre_n}{fn}.weight"], gw_ref)
                prodotti[f"{k}.{fn}"] = {"uscita": max(ey), "gradiente_ingresso": max(egx) if egx else None,
                                         "gradiente_matrice": egw, "chiamate": len(cat["fc"][(k, fn)]),
                                         "gradienti_catturati": presenti}
                del w, gw_ref
        tol = M.TOLLERANZE["prodotti_float64"]
        r["prodotti_float64"] = prodotti
        r["prodotti_ok"] = all(v["gradienti_catturati"] and v["uscita"] <= tol and v["gradiente_ingresso"] is not None
                               and v["gradiente_ingresso"] <= tol and v["gradiente_matrice"] <= tol
                               for v in prodotti.values())
        r["ok"] = bool(r["pesi"]["ok"] and r["encoder"]["ok"] and r["proiettori_ok"] and r["reiniezione_ok"]
                       and r["prodotti_ok"] and r["pila_finale"] == ["fuori"])
        del cat, grads, reg
        ripristina()
        cu.svuota()
        return r

    esami = {}
    for cond in M.CONDIZIONI:
        try:
            esami[cond] = esame(cond, b16[M.PASSI[0]])
        except Exception as e:  # registrato; le misure successive continuano nella stessa allocazione
            esami[cond] = {"ok": False, "errore": repr(e)[:1000]}
            usa(M.RIF)
            ripristina()
            cu.svuota()
        r = esami[cond]
        c[f"percorso_e_dtype_{cond}"] = r["ok"]
        print(f"esame {cond}: {'ok' if r['ok'] else 'NON CONFORME'} "
              f"({r.get('operazioni', 0)} operazioni{', ' + r['errore'] if 'errore' in r else ''})", flush=True)
    if all("firme" in r for r in esami.values()):
        c["decoder_loss_ottimizzatore_uguali_fra_condizioni"] = all(
            esami[M.RIF]["firme"][x] == esami[M.MISTA]["firme"][x] for x in ("decoder", "loss", "ottimizzatore"))
        bd = M.backward_differenziale(esami[M.RIF]["moltiplicazioni_backward"],
                                      esami[M.MISTA]["moltiplicazioni_backward"],
                                      esami[M.MISTA]["chiamate_proiettori"]["principale"])
        c["backward_solo_prodotti_dei_proiettori_diversi"] = bd["ok"] and (
            esami[M.RIF]["chiamate_proiettori"] == esami[M.MISTA]["chiamate_proiettori"])
        operatori = {cond: {"firme": r.pop("firme"), "proiettori": {k: [x.pop("registro") for x in v]
                                                                    for k, v in r["proiettori"].items()}}
                     for cond, r in esami.items()}
        res["backward_differenziale"] = bd
        provenance.write_new_json(args.out / "operatori.json", operatori)
        del operatori
    else:
        c["decoder_loss_ottimizzatore_uguali_fra_condizioni"] = False
        c["backward_solo_prodotti_dei_proiettori_diversi"] = False
    res["esami"] = esami

    # ---- 1b. confronto numerico per minibatch, dallo stesso stato
    numeri, finiti = {}, True
    for s in M.PASSI:
        rip = {cond: [] for cond in M.CONDIZIONI}
        for r_i in range(M.RIPETIZIONI):
            for cond in FES.ruota(M.CONDIZIONI, r_i):
                usa(cond)
                ripristina()
                rip[cond].append(ripetizione([b16[s]], [None]))
        finiti = finiti and all(x["finiti"] for v in rip.values() for x in v)
        numeri[s] = confronto_rip(rip, M.CONDIZIONI, nomi)
        numeri[s]["finiti"] = {cond: [x["finiti"] for x in rip[cond]] for cond in M.CONDIZIONI}
        del rip
        cu.svuota()
        q = numeri[s]
        print(f"passo {s}: loss RIF {q['loss']['RIF'][0]:.6f} MISTA {q['loss']['MISTA'][0]:.6f}; aggiornamento dei "
              f"proiettori {q['aggiornamento']['proiettori']['fra_mediana']:.4f} (rumore "
              f"{max(q['aggiornamento']['proiettori']['entro_RIF_max'], q['aggiornamento']['proiettori']['entro_MISTA_max']):.4f})",
              flush=True)
    usa(M.RIF)
    ripristina()
    c["lr_invariati_dopo_il_ripristino"] = trainer.lr_per_tensore(opt, trainable) == lr0
    res["numeri_precisione"] = {str(s): v for s, v in numeri.items()}
    rec = mb["passi"][M.PASSO_RIPRODUZIONE]
    l0, n0 = numeri[M.PASSO_RIPRODUZIONE]["loss"][M.RIF][0], numeri[M.PASSO_RIPRODUZIONE]["norma_prima_del_clip"][M.RIF][0]
    res["riproduzione_passo_3500"] = {"loss_run": rec["loss"], "loss": l0, "norma_run": rec["norma_gradiente"], "norma": n0}
    c["riproduzione_del_passo_3500_del_run"] = (
        abs(l0 - rec["loss"]) <= M.TOLLERANZE["riproduzione_loss_relativa"] * abs(rec["loss"])
        and abs(n0 - rec["norma_gradiente"]) <= M.TOLLERANZE["riproduzione_norma_gradiente_relativa"] * abs(rec["norma_gradiente"]))
    c["loss_e_gradienti_finiti_precisione"] = finiti
    agg = {}
    for g in ("principale", "8", "16", "delimitatori", "proiettori"):
        xs = [numeri[s]["aggiornamento"][g] for s in M.PASSI]
        agg[g] = {"fra_mediana_media": statistics.fmean(x["fra_mediana"] for x in xs),
                  "fra_mediana_massima": max(x["fra_mediana"] for x in xs),
                  "rumore_massimo": max(max(x["entro_RIF_max"], x["entro_MISTA_max"]) for x in xs),
                  "coseno_minimo": min(x["coseno"] for x in xs if x["coseno"] is not None)}
    dl = [numeri[s]["confronto_loss"]["fra_mediana"] for s in M.PASSI]
    lm_r = statistics.fmean(statistics.fmean(numeri[s]["loss"][M.RIF]) for s in M.PASSI)
    lm_m = statistics.fmean(statistics.fmean(numeri[s]["loss"][M.MISTA]) for s in M.PASSI)
    res["sintesi_numerica_precisione"] = {"aggiornamento": agg, "loss_differenza_relativa_media": statistics.fmean(dl),
                                          "loss_differenza_relativa_massima": max(dl), "loss_media": {"RIF": lm_r, "MISTA": lm_m}}

    # ---- 1c. tempi di passi completi, condizioni alternate
    for cond in M.CONDIZIONI:
        usa(cond)
        for s in M.PASSI[: M.TEMPI["riscaldamento"]]:
            ripristina()
            aggiornamento([b16[s]], [None])
    cu.sync()
    righe = []
    with open(args.out / "passi-precisione.jsonl", "x", encoding="utf-8") as fh:
        for g in range(M.TEMPI["giri"]):
            for i, s in enumerate(M.PASSI):
                for cond in FES.ruota(M.CONDIZIONI, g + i):
                    usa(cond)
                    ripristina()
                    cu.sync()
                    cu.reset()
                    inizio = cu.allocata()
                    ta = time.perf_counter()
                    aggiornamento([b16[s]], [None])
                    cu.sync()
                    tb = time.perf_counter()
                    altra = M.MISTA if cond == M.RIF else M.RIF
                    row = {"giro": g, "passo": s, "condizione": cond, "secondi": tb - ta, "allocata_inizio": inizio,
                           "picco_allocata": cu.picco(),
                           "picco_riservata": cu.picco_riservata(),
                           "picco_allocata_netta": cu.picco() - byte_torre[altra],
                           "allocata_inizio_netta": inizio - byte_torre[altra]}
                    righe.append(row)
                    fh.write(json.dumps(row) + "\n")
            print(f"precisione: giro {g + 1}/{M.TEMPI['giri']} dei tempi concluso", flush=True)
    usa(M.RIF)
    ripristina()
    tempi_p, mem_p = {}, {}
    for cond in M.CONDIZIONI:
        rs = [r for r in righe if r["condizione"] == cond]
        per_giro = [statistics.fmean(r["secondi"] for r in rs if r["giro"] == g) for g in range(M.TEMPI["giri"])]
        sg = M.sintesi_giri(per_giro)
        tempi_p[cond] = {"per_giro_s": per_giro, "mediana_s": sg["mediana"], "ampiezza_s": sg["ampiezza"],
                         "esempi_s_per_giro": [M.ESEMPI_MICRO / t for t in per_giro],
                         "per_passo_mediana_s": {s: statistics.median(r["secondi"] for r in rs if r["passo"] == s)
                                                 for s in M.PASSI}}
        mem_p[cond] = {"picco_allocata_massimo": max(r["picco_allocata"] for r in rs),
                       "picco_allocata_netta_massimo": max(r["picco_allocata_netta"] for r in rs),
                       "allocata_inizio_netta": max(r["allocata_inizio_netta"] for r in rs),
                       "picco_riservata_massimo": max(r["picco_riservata"] for r in rs),
                       "per_passo_picco_netto": {s: max(r["picco_allocata_netta"] for r in rs if r["passo"] == s)
                                                 for s in M.PASSI}}
    res["tempi_precisione"], res["memoria_precisione"] = tempi_p, mem_p
    c["tempi_completi_precisione"] = len(righe) == M.TEMPI["giri"] * len(M.PASSI) * len(M.CONDIZIONI)
    res["lettura_precisione"] = M.lettura_precisione(
        tempi_p, {cond: mem_p[cond]["picco_allocata_netta_massimo"] for cond in M.CONDIZIONI})
    lp = res["lettura_precisione"]
    print(f"precisione: RIF {tempi_p['RIF']['mediana_s'] * 1000:.1f} ms, MISTA {tempi_p['MISTA']['mediana_s'] * 1000:.1f} ms "
          f"per passo (×{lp['accelerazione']:.2f}, distinguibile {lp['distinguibile']})", flush=True)

    # ======================================================== 2. batch con la precisione mista
    usa(M.MISTA)
    del torri[M.RIF]
    gc.collect()
    cu.svuota()
    res["memoria_dopo_la_torre_fp32"] = cu.allocata()
    dati_g = {}
    for g in gruppi:
        nomi_scene = [n for s in g["passi"] for n in mb["lotti"][s]]
        dati_g[g["nome"]] = {"scene": nomi_scene}
        for cfg_b in M.CONFIG_BATCH:
            dati_g[g["nome"]][cfg_b] = gruppo_lotti(model, processor, pngs, by_name, nomi_scene, base, device, cfg_b)
        a = dati_g[g["nome"]]["B32A"]
        sup = [int((b["labels"][:, 1:] != -100).sum()) for b in a["lotti"]]
        a["pesi"] = M.pesi_microbatch(sup)
        lc = [a["lunghezze"][i] for i in a["parti"][0]]
        ll = [a["lunghezze"][i] for i in a["parti"][1]]
        f = dati_g[g["nome"]]["B32F"]
        a["controllo"] = bool(sorted(a["parti"][0] + a["parti"][1]) == list(range(M.ESEMPI_GRUPPO))
                              and len(a["parti"][0]) == len(a["parti"][1]) == M.ESEMPI_MICRO
                              and max(lc) <= min(ll) and abs(math.fsum(a["pesi"]) - 1.0) <= 1e-12
                              and sum(sup) == int((f["lotti"][0]["labels"][:, 1:] != -100).sum()))
    res["lotti_gruppi"] = {n: {cfg_b: descrivi_lotti(d[cfg_b]) for cfg_b in M.CONFIG_BATCH} | {
        "pesi_B32A": d["B32A"]["pesi"], "lunghezze": d["B32A"]["lunghezze"],
        "microbatch_B32A": d["B32A"]["parti"]} for n, d in dati_g.items()}
    c["microbatch_divisi_e_pesati_correttamente"] = all(d["B32A"]["controllo"] for d in dati_g.values())
    c["padding_contato_uguale_ai_tensori"] = all(v[cfg_b]["padding"] == v[cfg_b]["padding_dai_tensori"]
                                                 for v in res["lotti_gruppi"].values() for cfg_b in M.CONFIG_BATCH)
    c["lotti_B16_uguali_ai_minibatch_del_run"] = all(
        [int(b["input_ids"].numel()) for b in dati_g[g["nome"]]["B16"]["lotti"]]
        == [int(mb["passi"][s]["token_totali"]) for s in g["passi"]] for g in gruppi)

    def esegui(cfg_b: str, d: dict, cattura: bool = False, fasi: list | None = None):
        x = d[cfg_b]
        if cfg_b == "B16":
            out = [aggiornamento([b], [None], cattura=cattura, fasi=fasi) for b in x["lotti"]]
            return out
        pesi = [None] if cfg_b == "B32F" else x["pesi"]
        return [aggiornamento(x["lotti"], pesi, cattura=cattura, fasi=fasi)]

    esaurita: dict[str, dict[str, str]] = {g["nome"]: {} for g in gruppi}

    def prova(cfg_b: str, nome: str, fn):
        """Esegue fn; un esaurimento di memoria si registra (gruppo, configurazione, messaggio) e la configurazione
        si salta per quel gruppo."""
        msg = None
        picco = None
        try:
            fn()
        except torch.OutOfMemoryError as e:
            msg = str(e).splitlines()[0][:300]
            picco = cu.picco()
        if msg is not None:
            opt.zero_grad(set_to_none=True)
            model._clear_staged()
            gc.collect()
            cu.svuota()
            esaurita[nome][cfg_b] = msg
            res.setdefault("esaurimenti_memoria", []).append({"gruppo": nome, "configurazione": cfg_b, "messaggio": msg,
                                                              "picco_allocato_prima": picco})
            print(f"memoria esaurita: {cfg_b} sul gruppo {nome}: {msg}", flush=True)
            return False
        return True

    # ---- 2a. riscaldamento e prova della memoria
    risc = []
    for g in gruppi:
        for cfg_b in ("B32F", "B32A", "B16"):
            ripristina()
            cu.sync()
            cu.reset()
            ok = prova(cfg_b, g["nome"], lambda: esegui(cfg_b, dati_g[g["nome"]]))
            cu.sync()
            risc.append({"gruppo": g["nome"], "configurazione": cfg_b, "completata": ok,
                         "picco_allocata": cu.picco()})
    res["riscaldamento_batch"] = risc
    c["B32A_e_B16_completi_su_tutti_i_gruppi"] = all(x["completata"] for x in risc if x["configurazione"] != "B32F")

    # ---- 2b. B32F contro B32A dallo stesso stato
    numeri_b, finiti_b = {}, True
    for g in gruppi:
        d = dati_g[g["nome"]]
        rip = {cfg_b: [] for cfg_b in ("B32F", "B32A")}
        attive = [x for x in ("B32F", "B32A") if x not in esaurita[g["nome"]]]
        for r_i in range(M.RIPETIZIONI_BATCH):
            for cfg_b in FES.ruota(("B32F", "B32A"), r_i):
                if cfg_b not in attive:
                    continue
                ripristina()
                pesi = [None] if cfg_b == "B32F" else d["B32A"]["pesi"]
                ok = prova(cfg_b, g["nome"], lambda: rip[cfg_b].append(ripetizione(d[cfg_b]["lotti"], pesi)))
                if not ok:
                    attive = [x for x in attive if x != cfg_b]
                    rip[cfg_b] = []
        finiti_b = finiti_b and all(x["finiti"] for v in rip.values() for x in v)
        if rip["B32F"] and rip["B32A"]:
            numeri_b[g["nome"]] = confronto_rip(rip, ("B32F", "B32A"), nomi)
        else:
            numeri_b[g["nome"]] = {"loss": {k: [x["loss"] for x in v] for k, v in rip.items()},
                                   "solo": [k for k, v in rip.items() if v]}
        numeri_b[g["nome"]]["finiti"] = {k: [x["finiti"] for x in v] for k, v in rip.items()}
        del rip
        cu.svuota()
    ripristina()
    res["numeri_batch"] = numeri_b
    c["loss_e_gradienti_finiti_batch"] = finiti_b

    # ---- 2c. tempi a giri alternati
    righe_b = []
    with open(args.out / "passi-batch.jsonl", "x", encoding="utf-8") as fh:
        for gi in range(M.TEMPI_BATCH["giri"]):
            for i, g in enumerate(gruppi):
                for cfg_b in FES.ruota(M.CONFIG_BATCH, gi + i):
                    if cfg_b in esaurita[g["nome"]]:
                        continue
                    ripristina()
                    cu.sync()
                    cu.reset()
                    inizio = cu.allocata()
                    ta = time.perf_counter()
                    ok = prova(cfg_b, g["nome"], lambda: esegui(cfg_b, dati_g[g["nome"]]))
                    cu.sync()
                    tb = time.perf_counter()
                    row = {"giro": gi, "gruppo": g["nome"], "tipo": g["tipo"], "configurazione": cfg_b, "completata": ok,
                           "secondi": tb - ta, "allocata_inizio": inizio,
                           "picco_allocata": cu.picco(),
                           "picco_riservata": cu.picco_riservata()}
                    righe_b.append(row)
                    fh.write(json.dumps(row) + "\n")
            print(f"batch: giro {gi + 1}/{M.TEMPI_BATCH['giri']} dei tempi concluso", flush=True)
    ripristina()

    # ---- 2d. scomposizione descrittiva delle fasi e preparazione dei dati
    fasi_b = {}
    for g in gruppi:
        for cfg_b in M.CONFIG_BATCH:
            if cfg_b in esaurita[g["nome"]]:
                continue
            ripristina()
            cu.sync()
            fasi: list = [("inizio", time.perf_counter())]
            if prova(cfg_b, g["nome"], lambda: esegui(cfg_b, dati_g[g["nome"]], fasi=fasi)):
                somme: dict[str, float] = {}
                for (_, ta), (nome_f, tb) in zip(fasi, fasi[1:]):
                    somme[nome_f] = somme.get(nome_f, 0.0) + (tb - ta)
                fasi_b.setdefault(cfg_b, []).append(somme)
    ripristina()
    res["fasi_batch"] = {k: {f: statistics.median(x[f] for x in v) for f in v[0]} for k, v in fasi_b.items()}
    prep = {}
    for g in gruppi:
        for cfg_b in M.CONFIG_BATCH:
            ts = []
            for _ in range(3):
                cu.sync()
                ta = time.perf_counter()
                x = gruppo_lotti(model, processor, pngs, by_name, dati_g[g["nome"]]["scene"], base, device, cfg_b)
                cu.sync()
                ts.append(time.perf_counter() - ta)
                del x
            prep.setdefault(cfg_b, []).append(statistics.median(ts))
    res["preparazione_dati_s_per_32"] = {k: {"mediana_sui_gruppi": statistics.median(v), "per_gruppo": v}
                                         for k, v in prep.items()}

    # ---- sintesi dei tempi
    tempi_b, esiti_b = {}, {}
    for cfg_b in M.CONFIG_BATCH:
        completi = [g["nome"] for g in gruppi
                    if sum(r["completata"] for r in righe_b if r["gruppo"] == g["nome"] and r["configurazione"] == cfg_b)
                    == M.TEMPI_BATCH["giri"]]
        voce: dict = {"gruppi_completati": len(completi), "gruppi": len(gruppi), "gruppi_esauriti": sorted(
            n for n in esaurita if cfg_b in esaurita[n])}
        per_tipo = {}
        for tipo, sel in (("tutti", completi), ("standard", [n for n in completi if n.startswith("S")]),
                          ("lunghi", [n for n in completi if n.startswith("L")])):
            if not sel:
                continue
            rs = [r for r in righe_b if r["configurazione"] == cfg_b and r["gruppo"] in sel and r["completata"]]
            eps = [M.ESEMPI_GRUPPO * len(sel) / math.fsum(r["secondi"] for r in rs if r["giro"] == gi)
                   for gi in range(M.TEMPI_BATCH["giri"])]
            div = 2 if cfg_b == "B16" else 1
            tpp = [statistics.fmean(r["secondi"] / div for r in rs if r["giro"] == gi) for gi in range(M.TEMPI_BATCH["giri"])]
            se, st = M.sintesi_giri(eps), M.sintesi_giri(tpp)
            per_tipo[tipo] = {"gruppi": sel, "esempi_s": se["mediana"], "ampiezza_esempi_s": se["ampiezza"],
                              "esempi_s_per_giro": eps, "tempo_per_aggiornamento_s": st["mediana"],
                              "ampiezza_tempo_s": st["ampiezza"],
                              "picco_allocata": max(r["picco_allocata"] for r in rs),
                              "picco_riservata": max(r["picco_riservata"] for r in rs),
                              "padding": sum(res["lotti_gruppi"][n][cfg_b]["padding"] for n in sel),
                              "token_processati": sum(res["lotti_gruppi"][n][cfg_b]["token_processati"] for n in sel)}
        voce["per_tipo"] = per_tipo
        tutti = per_tipo.get("tutti")
        picchi = [r["picco_allocata"] for r in righe_b if r["configurazione"] == cfg_b and r["completata"]] + [
            x["picco_allocata"] for x in risc if x["configurazione"] == cfg_b and x["completata"]]
        voce["picco_allocata_massimo"] = max(picchi) if picchi else None
        tempi_b[cfg_b] = voce
        esiti_b[cfg_b] = {"esempi_s": tutti["esempi_s"] if tutti else None,
                          "ampiezza_esempi_s": tutti["ampiezza_esempi_s"] if tutti else None,
                          "gruppi_completati": len(completi), "gruppi": len(gruppi),
                          "picco_allocato": voce["picco_allocata_massimo"] or 0}
    res["tempi_batch"] = tempi_b
    c["tempi_completi_batch"] = (tempi_b["B16"]["gruppi_completati"] == len(gruppi)
                                 and tempi_b["B32A"]["gruppi_completati"] == len(gruppi)
                                 and all(n in esaurita and "B32F" in esaurita[n] for n in
                                         {g["nome"] for g in gruppi} - set(tempi_b["B32F"]["per_tipo"].get("tutti", {})
                                                                           .get("gruppi", []))))
    res["lettura_batch"] = M.lettura_batch(esiti_b, res["memoria_totale_gpu"])
    res["guadagni"] = guadagni(res)
    c["stato_invariato_alla_fine"] = {f: provenance.sha256_file(ck / f) for f in FILE_STATO} == sha
    (args.out / "TABELLA.md").write_text(tabella(res), encoding="utf-8")
    print(res["lettura_batch"]["motivo"], flush=True)
    return scrivi_e_esci()


def guadagni(res: dict) -> dict:
    """Guadagni misurati, separati: precisione a batch 16 (RIF → MISTA, parte 1) e batching a precisione mista (B16 →
    B32F, B32A sugli stessi gruppi, parte 2). Combinato, descrittivo: esempi al secondo di ogni configurazione della
    parte 2 sui gruppi standard (gli stessi minibatch 3.500-3.507) rispetto a RIF della parte 1; misure di due parti
    dello stesso job, non alternate fra loro."""
    tp = res["tempi_precisione"]
    tb = res["tempi_batch"]
    out = {"precisione_b16": {"esempi_s": {c: 16 / tp[c]["mediana_s"] for c in M.CONDIZIONI},
                              "accelerazione": tp[M.RIF]["mediana_s"] / tp[M.MISTA]["mediana_s"]}}
    b16 = tb["B16"]["per_tipo"].get("tutti")
    out["batching_mista"] = {}
    for cfg in ("B32F", "B32A"):
        x = tb[cfg]["per_tipo"].get("tutti")
        out["batching_mista"][cfg] = (None if not (x and b16) else {
            "accelerazione": x["esempi_s"] / b16["esempi_s"], "stessi_gruppi": x["gruppi"] == b16["gruppi"]})
    st = {cfg: tb[cfg]["per_tipo"].get("standard") for cfg in M.CONFIG_BATCH}
    out["standard_mista_b16_contro_parte_1"] = (None if not st["B16"] else {
        "esempi_s_parte_2": st["B16"]["esempi_s"], "esempi_s_parte_1": 16 / tp[M.MISTA]["mediana_s"]})
    rif = 16 / tp[M.RIF]["mediana_s"]
    out["combinato_standard_su_rif_b16"] = {cfg: (None if not st[cfg] else {
        "esempi_s": st[cfg]["esempi_s"], "esempi_s_rif_b16": rif, "accelerazione": st[cfg]["esempi_s"] / rif})
        for cfg in M.CONFIG_BATCH}
    return out


def tabella(res: dict) -> str:
    gib = lambda b: f"{b / GIB:.2f}" if b is not None else "—"  # noqa: E731
    tp, mp = res["tempi_precisione"], res["memoria_precisione"]
    lines = ["# Precisione mista e batch, collaudo C3 (scheda §26)", "",
             f"Job {res['job_id']}, GPU {(res.get('gpu') or {}).get('nome')} `{(res.get('gpu') or {}).get('uuid')}`. "
             "I tempi non comprendono il caricamento dei dati (lotti già sulla GPU); preparazione dei dati a parte.", "",
             "## 1. Precisione a batch 16 (minibatch 3.500-3.507, 5 giri alternati)", "",
             "| Condizione | Esempi/s | Tempo per passo (mediana) | Variabilità fra giri | Padding (8 minibatch) | Picco allocato netto | Picco allocato grezzo |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    pad16 = sum(r["B16"]["padding"] for n, r in res["lotti_gruppi"].items() if n.startswith("S"))
    for cnd in M.CONDIZIONI:
        lines.append(f"| {cnd} | {16 / tp[cnd]['mediana_s']:.2f} | {tp[cnd]['mediana_s'] * 1000:.1f} ms | "
                     f"{tp[cnd]['ampiezza_s'] * 1000:.1f} ms | {pad16} | {gib(mp[cnd]['picco_allocata_netta_massimo'])} GiB | "
                     f"{gib(mp[cnd]['picco_allocata_massimo'])} GiB |")
    lp = res["lettura_precisione"]
    lines += ["", f"Guadagno della precisione mista: {lp['guadagno_s'] * 1000:.1f} ms per passo ({lp['guadagno_percentuale']:.1f}%, "
              f"×{lp['accelerazione']:.2f}), distinguibile: {lp['distinguibile']}.", "",
              "## 2. Batch con la precisione mista (8 gruppi da 32: 4 standard, 4 lunghi; 5 giri alternati)", "",
              "| Configurazione | Gruppi | Esempi/s | Variabilità (esempi/s) | Tempo per passo o aggiornamento | Variabilità | Padding | Token processati | Picco allocato | Dati (s per 32, a parte) |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    prep = res["preparazione_dati_s_per_32"]
    for cfg in M.CONFIG_BATCH:
        for tipo in ("tutti", "standard", "lunghi"):
            x = res["tempi_batch"][cfg]["per_tipo"].get(tipo)
            if not x:
                lines.append(f"| {cfg} | {tipo} | — | — | — | — | — | — | — | — |")
                continue
            lines.append(f"| {cfg} | {tipo} ({len(x['gruppi'])}) | {x['esempi_s']:.2f} | {x['ampiezza_esempi_s']:.2f} | "
                         f"{x['tempo_per_aggiornamento_s'] * 1000:.1f} ms | {x['ampiezza_tempo_s'] * 1000:.1f} ms | "
                         f"{x['padding']} | {x['token_processati']} | {gib(x['picco_allocata'])} GiB | "
                         f"{prep[cfg]['mediana_sui_gruppi']:.3f} |")
    for e in res.get("esaurimenti_memoria", []):
        lines.append(f"\nMemoria esaurita: {e['configurazione']} sul gruppo {e['gruppo']} ({e['messaggio']}).")
    lb = res["lettura_batch"]
    lines += ["", f"Lettura registrata: **{lb['motivo']}**.", ""]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- integrazione nel trainer operativo (CPU, §26.5)

def stati_uguali(a, b) -> bool:
    """Due stati annidati (stato.pt) uguali: tensori con torch.equal e stesso dtype, il resto con ==."""
    import torch

    if torch.is_tensor(a) or torch.is_tensor(b):
        return torch.is_tensor(a) and torch.is_tensor(b) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(stati_uguali(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(stati_uguali(x, y) for x, y in zip(a, b))
    return a == b


def stato_b32a(stato: dict, cfg: dict, tensori_normuon: list[str]) -> tuple[dict, dict]:
    """stato.pt del passo 3.500 del 32194 -> stato del passo 1.750 del piano a 32 (§26.6): ottimizzatori invariati
    (momenti, contatori, learning rate dei gruppi: il passo 1.750 usa il learning rate del passo 3.500 del 32194, come il
    B32A del 32264), schedule portata al passo 1.750 di 1.803 (last_epoch 1.750, _step_count 1.751, _last_lr i learning
    rate dei gruppi, base_lrs invariati), così il primo sched.step() dà il learning rate del passo 1.751 del piano a 32.
    Restituisce lo stato e i learning rate attesi."""
    import pilota1_addestramento as trainer

    p32, p16 = M.PASSO_B32A, M.PASSO_STATO
    nuovo = {**stato, "passo": p32, "schedule": copy.deepcopy(stato["schedule"])}
    l32, l16 = trainer.lr_lambda(cfg, M.PASSI_TOTALI_B32A), trainer.lr_lambda(cfg, M.PASSI_TOTALI_RUN)
    info = {"schedule_32194": {}, "lr": {}}
    for k, s in nuovo["schedule"]["composto"].items():
        gruppi = [g["lr"] for g in stato["ottimizzatore"]["composto"][k]["param_groups"]]
        info["schedule_32194"][k] = {x: s[x] for x in ("last_epoch", "_step_count", "_last_lr", "base_lrs")}
        s["last_epoch"], s["_step_count"], s["_last_lr"] = p32, p32 + 1, list(gruppi)
        info["lr"][k] = {"gruppi_dello_stato": gruppi, "base_lrs": list(s["base_lrs"]),
                         "schedule_a_16_al_passo_3500": [b * l16(p16) for b in s["base_lrs"]],
                         "schedule_a_32_al_passo_1750": [b * l32(p32) for b in s["base_lrs"]],
                         "schedule_a_32_al_passo_1751": [b * l32(p32 + 1) for b in s["base_lrs"]],
                         "schedule_a_16_al_passo_3502": [b * l16(p16 + 2) for b in s["base_lrs"]]}
    info["tensori_normuon"] = list(tensori_normuon)
    return nuovo, info


def cmd_integrazione_prepara(args) -> int:  # noqa: C901 (controlli in ordine, due collaudi)
    """Destinazione del collaudo d'integrazione dallo stato del passo 3.500 del 32194 (vedi il docstring del modulo).
    Con una ricetta a batch effettivo 32 in microbatch da 16 (§26.6) la destinazione segue il piano a 32: il lotto k è
    l'unione dei minibatch 2k e 2k + 1 del 32194, lo stato del passo 3.500 diventa il checkpoint del passo 1.750
    (stato_b32a), consumati.tsv ha le coppie del piano a 32 fino al passo 1.750 (gli stessi esempi del 32194, nello
    stesso ordine) e passi.jsonl una riga ricostruita per lotto (esempi, secondi e ora dei due passi del 32194)."""
    nel_job("integrazione-prepara")
    import shutil

    import pilota1_addestramento as trainer
    import torch
    from limite_vl import piano as piani
    from limite_vl import ricetta as ricette

    t0 = time.time()
    job = os.environ["SLURM_JOB_ID"]
    c: dict[str, bool] = {}
    res: dict = {"formato": FORMATO["integrazione-prepara"], "job_id": job, "nodo": platform.node(),
                 "codice": provenance.code_identity(ROOT)}
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    ric, cfg, sha = trainer.carica_ricetta(args.ricetta)
    b32a = trainer.esempi_per_microbatch(cfg) is not None
    res["collaudo"] = "B32A" if b32a else "precisione"
    res["criterio"] = M.CRITERIO_B32A if b32a else M.CRITERIO_INTEGRAZIONE
    ammesse, necessarie = ((M.DIFFERENZE_AMMESSE_B32A, M.DIFFERENZE_NECESSARIE_B32A) if b32a
                           else (M.DIFFERENZE_AMMESSE, M.DIFFERENZE_NECESSARIE))
    diff = ricette.differenze(ric, ricette.carica(ROOT / M.RICETTA_RIFERIMENTO))
    res["ricetta"] = {"file": str(args.ricetta), "sha256": sha, "differenze_dal_32194": diff}
    c["ricetta_del_32194_salvo_precisione_" + ("batch_" if b32a else "") + "valutazioni_e_destinazione"] = (
        all(M.ammessa(d, ammesse) for d in diff) and set(necessarie) <= set(diff))
    c["precisione_mista_coda_storica_diagnostica_a_ogni_passo"] = (
        trainer.prodotti_proiettori(cfg) == "bf16" and cfg["vision_precision"] == "bf16"
        and trainer.coda_del_collator(cfg) == "storica" and trainer.diagnostica_tensori(cfg) == 1)
    if b32a:
        c["batch_effettivo_32_in_microbatch_da_16"] = (cfg["esempi_per_passo"] == M.ESEMPI_GRUPPO
                                                       and trainer.esempi_per_microbatch(cfg) == M.ESEMPI_MICRO)
    prep = trainer.prepara_ricetta(args.ricetta, log=lambda m: print(m, flush=True), caricata=(ric, cfg, sha))
    pn, dest = prep["piano"], prep["percorsi"]["destinazione"]
    res["preparazione"] = {k: prep["rapporto"][k] for k in ("piano", "inizializzazione", "pesi_ricetta", "destinazione",
                                                            "coda_collator", "diagnostica_tensori_ogni_passi")
                           + (("microbatch",) if b32a else ())}
    c["destinazione_nuova"] = prep["rapporto"]["destinazione"]["stato"] == "nuova"
    # il piano del 32194 (16 esempi per passo) e, per B32A, quello a 32 della ricetta: coppie consecutive di minibatch
    pn16 = (piani.costruisci(prep["scene"], cfg["seme"], cfg["epoche"], M.ESEMPI_MICRO, ric["piano"]["esempi_per_riga"])
            if b32a else pn)
    c["piano_del_run_32194"] = (len(pn16.lotti) == M.PASSI_TOTALI_RUN
                                and all(len(b) == M.ESEMPI_MICRO for b in pn16.lotti[:-1]))
    if b32a:
        c["piano_a_32_coi_minibatch_del_32194_a_coppie"] = (
            len(pn.lotti) == M.PASSI_TOTALI_B32A == (len(pn16.lotti) + 1) // 2
            and all(len(b) == M.ESEMPI_GRUPPO for b in pn.lotti[:-1]) and len(pn.lotti[-1]) == M.ULTIMO_LOTTO_B32A
            and all(pn.lotti[k] == tuple(x for b in pn16.lotti[2 * k:2 * k + 2] for x in b) for k in range(len(pn.lotti)))
            and pn.flusso() == pn16.flusso())
    c["pesi_iniziali_C3_con_la_differenza_di_precisione_registrata"] = (
        prep["rapporto"]["inizializzazione"]["precisione_encoder"]
        == {"pesi_iniziali": "fp32", "config": "bf16", "prodotti_proiettori": "bf16", "differenza_ammessa": True})
    ck, p16 = args.checkpoint, M.PASSO_STATO
    passo = M.PASSO_B32A if b32a else p16
    if b32a:
        c["passo_1750_del_piano_a_32_coi_minibatch_3500_e_3501"] = (
            2 * passo == p16 and pn.lotti[passo] == pn16.lotti[p16] + pn16.lotti[p16 + 1])
    res["stato"] = {"cartella": str(ck), "sha256": {f: provenance.sha256_file(ck / f) for f in FILE_STATO}}
    c["stato_del_passo_3500_registrato"] = (ck.as_posix().endswith(M.CHECKPOINT_STATO)
                                            and res["stato"]["sha256"] == M.STATO_SHA256)
    res["run"] = {f: provenance.sha256_file(args.run / f) for f in ("passi.jsonl", "consumati.tsv")}
    c["passi_e_consumati_del_run_registrati"] = (res["run"]["passi.jsonl"] == M.PASSI_RUN_SHA256
                                                 and res["run"]["consumati.tsv"] == M.CONSUMATI_RUN_SHA256)
    res["registro_32194"] = piani.verifica_registro(args.run / "consumati.tsv", pn16, p16)  # ValueError se diverso
    consumati16 = piani.INTESTAZIONE + "".join(f"{a}\t{b}\n" for a, b in pn16.coppie()[:res["registro_32194"]["tenute"]])
    c["consumati_del_32194_uguali_al_piano_fino_al_passo_3500"] = (
        res["registro_32194"]["tenute"] == p16 * M.ESEMPI_MICRO
        and (args.run / "consumati.tsv").read_bytes().startswith(consumati16.encode("utf-8")))
    if b32a:
        coppie = pn.coppie()[:passo * M.ESEMPI_GRUPPO]
        consumati = piani.INTESTAZIONE + "".join(f"{a}\t{b}\n" for a, b in coppie)
        c["consumati_a_32_con_gli_esempi_del_32194_nello_stesso_ordine"] = (
            [b for _, b in coppie] == [b for _, b in pn16.coppie()[:p16 * M.ESEMPI_MICRO]])
    else:
        consumati = consumati16
    tutte = (args.run / "passi.jsonl").read_bytes().splitlines(keepends=True)
    rec = [json.loads(r) for r in tutte[:p16 + 1]]
    c["passi_del_32194_fino_al_passo_3500"] = ([r["passo"] for r in rec] == list(range(p16 + 1))
                                               and all(r["esempi"] == len(pn16.lotti[r["passo"]]) for r in rec))
    if b32a:  # una riga per lotto da 32: esempi, secondi (somma) e ora dei passi 2k e 2k + 1 del 32194; niente misure
        righe = [(json.dumps({"passo": k, "tentativo": None, "ora": rec[2 * k + 1]["ora"], "esempi": len(pn.lotti[k]),
                              "secondi": round(rec[2 * k]["secondi"] + rec[2 * k + 1]["secondi"], 3),
                              "passi_32194": [2 * k, 2 * k + 1], "job_32194": M.JOB_RUN}) + "\n").encode("utf-8")
                 for k in range(passo)]
    else:
        righe = tutte[:p16]
    stato = torch.load(ck / "stato.pt", map_location="cpu", weights_only=True)
    c["stato_pt_al_passo_3500"] = int(stato["passo"]) == p16
    if b32a:
        muon = list(cfg["ottimizzatore"]["normuon"]["tensori"])
        nuovo, info_lr = stato_b32a(stato, cfg, muon)
        lr3500 = rec[p16]["lr_tensori"]
        attesi = {"normuon": {lr3500[n] for n in muon}, "adamw": {v for n, v in lr3500.items() if n not in muon}}
        c["lr_dei_gruppi_dello_stato_uguale_al_passo_3500_del_32194"] = all(
            set(info_lr["lr"][k]["gruppi_dello_stato"]) == attesi[k] for k in attesi) and set(attesi) == set(info_lr["lr"])
        res["learning_rate"] = {**info_lr, "passo_3500_del_32194": lr3500}
    if all(c.values()):
        with ricette.esclusiva(dest, job, ruolo="integrazione-prepara"):
            res["registrazione"] = ricette.registra_destinazione(dest, ric, cfg, pn)
            cd = dest / trainer.CHECKPOINT_DIR / f"passo-{passo:06d}"
            cd.mkdir(parents=True)
            for f in FILE_STATO:
                if b32a and f == "stato.pt":
                    torch.save(nuovo, cd / f)
                else:
                    shutil.copyfile(ck / f, cd / f)
            (dest / trainer.CHECKPOINT_DIR / trainer.ULTIMO).write_text(cd.name + "\n")
            (dest / "consumati.tsv").write_text(consumati, encoding="utf-8")
            (dest / "passi.jsonl").write_bytes(b"".join(righe))
            copia = {f: provenance.sha256_file(cd / f) for f in FILE_STATO}
            origine = {"formato": FORMATO["integrazione-prepara"], "job_id": job, "ricetta": str(args.ricetta),
                       "ricetta_sha256": sha, "run": str(args.run), "job_run": M.JOB_RUN, "passo": passo,
                       "checkpoint": {"origine": str(ck), "copia": str(cd), "sha256": res["stato"]["sha256"]},
                       "consumati": {"righe": len(consumati.splitlines()) - 1, "uguali_al_32194": not b32a,
                                     "sha256": provenance.sha256_file(dest / "consumati.tsv")},
                       "passi": {"righe": len(righe), "dal_32194": not b32a,
                                 "sha256": provenance.sha256_file(dest / "passi.jsonl")},
                       "nota": "storia dei passi 0-3.499 del run 32194 (encoder FP32, prodotti fp32); dal passo 3.500 "
                               "il trainer con la ricetta di questa destinazione"}
            if b32a:
                origine["checkpoint"]["sha256_copia"] = copia
                origine["checkpoint"]["stato_pt"] = (
                    "stato.pt del passo 3.500 con passo 1.750 e la schedule al passo 1.750 del piano a 32 (last_epoch, "
                    "_step_count, _last_lr); ottimizzatori invariati, compresi i learning rate dei gruppi")
                origine["consumati"]["esempi_del_32194_nello_stesso_ordine"] = True
                origine["passi"]["ricostruite"] = ("una riga per lotto da 32 dai passi 2k e 2k + 1 del 32194: esempi, "
                                                   "secondi (somma) e ora del secondo; loss e misure non ricostruite")
                origine["learning_rate"] = info_lr
                origine["nota"] = ("storia dei passi 0-3.499 del run 32194 (encoder FP32, prodotti fp32, 16 esempi per "
                                   "passo), cioè dei lotti 0-1.749 del piano a 32; dal passo 1.750 il trainer con la "
                                   "ricetta di questa destinazione (batch effettivo 32 in microbatch da 16). Ottimizzatori "
                                   "dopo 3.500 aggiornamenti da 16 esempi; il passo 1.750 usa il learning rate del passo "
                                   "3.500 del 32194, dal passo 1.751 la schedule del piano a 32.")
            provenance.write_new_json(dest / f"origine-passo-{passo:06d}.json", origine)
        res["destinazione"] = {"cartella": str(dest), "origine": origine}
        if b32a:
            st = torch.load(cd / "stato.pt", map_location="cpu", weights_only=True)
            c["copia_di_adapter_e_vl_config_uguale"] = all(copia[f] == M.STATO_SHA256[f] for f in FILE_STATO
                                                           if f != "stato.pt")
            c["stato_del_passo_1750_con_ottimizzatori_invariati_e_schedule_a_32"] = (
                int(st["passo"]) == passo and stati_uguali(st["ottimizzatore"], stato["ottimizzatore"])
                and set(st) == set(stato) and all(
                    s["last_epoch"] == passo and s["_step_count"] == passo + 1
                    and s["_last_lr"] == info_lr["lr"][k]["gruppi_dello_stato"]
                    and s["base_lrs"] == info_lr["schedule_32194"][k]["base_lrs"]
                    and stati_uguali({x: v for x, v in s.items() if x not in ("last_epoch", "_step_count", "_last_lr")},
                                     {x: v for x, v in stato["schedule"]["composto"][k].items()
                                      if x not in ("last_epoch", "_step_count", "_last_lr")})
                    for k, s in st["schedule"]["composto"].items()))
            c["ultimo_checkpoint_1750"] = trainer.ultimo_checkpoint(dest) == cd
        else:
            c["copia_dello_stato_uguale"] = copia == M.STATO_SHA256
            c["ultimo_checkpoint_3500"] = trainer.ultimo_checkpoint(dest) == cd
        c["destinazione_si_riprende"] = ricette.stato_destinazione(dest, ric, cfg, pn)["stato"] == "ripresa"
        reg = piani.verifica_registro(dest / "consumati.tsv", pn, passo)
        c["registro_della_destinazione_uguale_al_piano"] = reg == {"tenute": len(consumati.splitlines()) - 1,
                                                                   "scartate": 0, "troncata": False}
        if b32a:
            rr = [json.loads(r) for r in righe]
            c["passi_della_destinazione_ricostruiti_dal_32194"] = (
                (dest / "passi.jsonl").read_bytes() == b"".join(righe) and [r["passo"] for r in rr] == list(range(passo))
                and all(r["esempi"] == len(pn.lotti[r["passo"]]) for r in rr))
        else:
            c["passi_della_destinazione_uguali_al_32194"] = (dest / "passi.jsonl").read_bytes() == b"".join(righe)
    res["controlli"] = c
    res["esito"] = esito(c)
    res["durata_s"] = round(time.time() - t0, 1)
    provenance.write_new_json(args.out / "integrazione-prepara.json", res)
    return EB.stampa_esito(c, res["esito"], args.out / "integrazione-prepara.json")


def dtype_stato(st) -> list[str]:
    """dtype dei tensori in virgola mobile di uno stato annidato (stato.pt)."""
    import torch

    if torch.is_tensor(st):
        return [str(st.dtype)] if st.is_floating_point() else []
    if isinstance(st, dict):
        return [d for v in st.values() for d in dtype_stato(v)]
    if isinstance(st, (list, tuple)):
        return [d for v in st for d in dtype_stato(v)]
    return []


def ripresa_nella_valutazione(dest: Path, continuo: Path, tent: list[dict], val: list[dict], nuove: list[dict],
                              cfg: dict, passo: int) -> tuple[dict, dict[str, bool]]:
    """Destinazione interrotta durante la valutazione del passo passo+1 e ripresa, contro il run continuo dallo stesso
    stato (--continuo). La ripresa: due tentativi, dal passo `passo` (interrotto, senza fine) e dal passo passo+1;
    valutazioni.jsonl, scritto solo in coda, ha al passo passo+1 i pacchetti eseguiti prima dell'interruzione, gli stessi
    già presenti alla ripresa e poi i restanti eseguiti; primo passo dopo la ripresa coi prodotti bf16. Contro il run
    continuo: coppie (passo, ID) e valutazioni uguali, loss del passo `passo` entro la tolleranza del confronto col
    32264; scarti dei passi successivi, dei pesi finali dell'adapter e delle predizioni registrati senza criterio
    (sulla GPU il backward non è deterministico)."""
    import torch
    from limite_vl import pilota1_dati as D
    from safetensors.torch import load_file

    c: dict[str, bool] = {}
    res: dict = {"continuo": str(continuo)}
    inizi = [e for e in tent if e["evento"] == "inizio"]
    finiti = {e["tentativo"] for e in tent if e["evento"] == "fine"}
    res["tentativi"] = [{"tentativo": e["tentativo"], "passo_iniziale": e["passo_iniziale"],
                         "finito": e["tentativo"] in finiti, "allineamento": e.get("allineamento")} for e in inizi]
    c["ripresa_dal_passo_3501_dopo_un_tentativo_interrotto"] = (
        [e["passo_iniziale"] for e in inizi] == [passo, passo + 1] and inizi[0]["tentativo"] not in finiti
        and inizi[1]["tentativo"] in finiti)
    nomi = list(cfg["valutazioni_intermedie"])
    v1 = [(v["pacchetto"], bool(v.get("gia_presenti"))) for v in val if v["passo"] == passo + 1]
    k = next((i for i, (_, g) in enumerate(v1) if g), 0)
    res["valutazione_del_passo_3501"] = {"righe": v1, "pacchetti_prima_dell_interruzione": [n for n, _ in v1[:k]]}
    c["valutazione_del_passo_3501_interrotta_e_completata_alla_ripresa"] = (
        0 < k < len(nomi) and v1[:k] == [(n, False) for n in nomi[:k]]
        and v1[k:] == [(n, True) for n in nomi[:k]] + [(n, False) for n in nomi[k:]])
    r1 = next((r for r in nuove if r["passo"] == passo + 1), {})
    c["primo_passo_dopo_la_ripresa_coi_prodotti_bf16"] = (
        len(inizi) > 1 and r1.get("tentativo") == inizi[1]["tentativo"]
        and isinstance(r1.get("prodotti_proiettori"), dict) and set(r1["prodotti_proiettori"]) == {"bf16"})
    # contro il run continuo
    c["consumati_uguali_al_run_continuo"] = (dest / "consumati.tsv").read_bytes() == (continuo / "consumati.tsv").read_bytes()
    vc = D.leggi_jsonl(continuo / "valutazioni.jsonl")
    c["valutazioni_uguali_al_run_continuo"] = ({(v["passo"], v["pacchetto"]) for v in val}
                                               == {(v["passo"], v["pacchetto"]) for v in vc})
    pc = {r["passo"]: r for r in D.leggi_jsonl(continuo / "passi.jsonl") if r["passo"] >= passo}
    comuni = [r for r in nuove if r["passo"] in pc]
    rel = {r["passo"]: abs(r["loss"] - pc[r["passo"]]["loss"]) / abs(pc[r["passo"]]["loss"]) for r in comuni}
    norma = {r["passo"]: abs(r["norma_gradiente"] - pc[r["passo"]]["norma_gradiente"]) / pc[r["passo"]]["norma_gradiente"]
             for r in comuni}
    c["passi_uguali_al_run_continuo"] = [r["passo"] for r in comuni] == sorted(pc) == [r["passo"] for r in nuove]
    c["loss_del_passo_3500_entro_1e-3_dal_run_continuo"] = (
        passo in rel and rel[passo] <= M.TOLLERANZE_INTEGRAZIONE["loss_relativa"])
    res["passi_contro_il_run_continuo"] = {
        "loss_scarto_relativo_passo_3500": rel.get(passo), "norma_scarto_relativo_passo_3500": norma.get(passo),
        "loss_scarto_relativo_mediana": statistics.median(rel.values()) if rel else None,
        "loss_scarto_relativo_max": max(rel.values()) if rel else None,
        "norma_scarto_relativo_mediana": statistics.median(norma.values()) if norma else None,
        "norma_scarto_relativo_max": max(norma.values()) if norma else None,
        "passi_con_loss_identica": sum(x == 0 for x in rel.values()), "passi": len(rel)}
    fin = f"passo-{M.PASSI_TOTALI_RUN:06d}"
    a = load_file(str(dest / "checkpoint" / fin / "vl_adapter.safetensors"))
    b = load_file(str(continuo / "checkpoint" / fin / "vl_adapter.safetensors"))
    c["adapter_finale_con_gli_stessi_tensori_del_run_continuo"] = (
        set(a) == set(b) and all(a[n].shape == b[n].shape and a[n].dtype == b[n].dtype for n in a))
    if c["adapter_finale_con_gli_stessi_tensori_del_run_continuo"]:
        dg = M.norme_gruppi({n: float((a[n].double() - b[n].double()).norm()) for n in a})
        wg = M.norme_gruppi({n: float(b[n].double().norm()) for n in b})
        res["adapter_finale_contro_il_run_continuo"] = {
            g: {"norma_differenza": dg[g], "norma_pesi": wg[g], "relativa": dg[g] / wg[g] if wg[g] else None} for g in dg}
        res["adapter_finale_identico"] = all(torch.equal(a[n], b[n]) for n in a)
    pred = {}
    for f in sorted((dest / "predizioni").glob("*.jsonl")):
        x, y = D.leggi_jsonl(f), D.leggi_jsonl(continuo / "predizioni" / f.name)
        pred[f.name] = {"righe": len(x), "uguali": sum(p == q for p, q in zip(x, y)) if len(x) == len(y) else None}
    res["predizioni_contro_il_run_continuo"] = pred
    return res, c


PESI_E_LOSS_B32A = ("token_supervisionati_dei_microbatch", "peso_t_i_su_T", "loss_del_passo_coi_pesi_attesi")


def verifica_righe_b32a(righe: list[dict], totale: int) -> tuple[dict[str, int], list[dict]]:
    """Righe di passi.jsonl di una destinazione B32A (§26.6), una per aggiornamento, di un piano di `totale` passi.
    Struttura di ogni passo: due microbatch da M.ESEMPI_MICRO nei lotti pieni e uno da M.ULTIMO_LOTTO_B32A nell'ultimo
    (passo totale - 1), le posizioni del lotto una volta ciascuna, i token supervisionati del passo come somma di quelli
    dei microbatch e uguali ai token con label, i prodotti bf16 in ogni microbatch. Pesi e loss (PESI_E_LOSS_B32A): T è
    la somma dei token supervisionati t_i registrati nei microbatch del passo; il peso di ciascuno deve essere t_i / T,
    calcolato con train_utils.pesi_accumulo (la funzione del trainer: con T = 0 tutti i pesi sono 0), e la loss del passo
    la somma delle loss dei microbatch coi pesi attesi. Il confronto è esatto: il trainer scrive i float di pesi_accumulo
    e la loss math.fsum(loss_i * w_i), e il JSON li conserva. Così sono rifiutati anche pesi che sommano a 1 e
    riproducono la loss del passo ma non seguono i token (0,5 e 0,5 con t_1 != t_2). Restituisce i passi per numero di
    microbatch e le discordanze: passo, microbatch (None se riguarda il passo), controllo, valori registrato e atteso."""
    from limite_vl import train_utils

    conteggio: dict[str, int] = {}
    disc: list[dict] = []

    def no(passo: int, controllo: str, registrato, atteso, microbatch: int | None = None, **altro) -> None:
        disc.append({"passo": passo, "microbatch": microbatch, "controllo": controllo, "registrato": registrato,
                     "atteso": atteso, **altro})

    for r in righe:
        p, mb = r["passo"], r.get("microbatch") or []
        attese = [M.ESEMPI_MICRO, M.ESEMPI_MICRO] if p < totale - 1 else [M.ULTIMO_LOTTO_B32A]
        conteggio[str(len(mb))] = conteggio.get(str(len(mb)), 0) + 1
        if [x["esempi"] for x in mb] != attese or r["esempi"] != sum(attese):
            no(p, "esempi_dei_microbatch", [x["esempi"] for x in mb], attese, esempi_del_passo=r["esempi"])
        pos = sorted(i for x in mb for i in x["posizioni"])
        if pos != list(range(r["esempi"])):
            no(p, "posizioni_del_lotto_una_volta", pos, list(range(r["esempi"])))
        if r.get("prodotti_proiettori") != {"bf16": len(M.STRATI_PROIETTORI) * len(mb)}:
            no(p, "prodotti_bf16_in_ogni_microbatch", r.get("prodotti_proiettori"),
               {"bf16": len(M.STRATI_PROIETTORI) * len(mb)})
        tok = [x.get("token_supervisionati") for x in mb]
        try:
            attesi = train_utils.pesi_accumulo(tok)
        except ValueError:
            no(p, "token_supervisionati_dei_microbatch", tok, "interi >= 0, almeno un microbatch")
            continue
        tot = sum(tok)
        if r.get("token_supervisionati") != tot:
            no(p, "token_supervisionati_del_passo", r.get("token_supervisionati"), tot)
        if r.get("token_con_label") != r.get("token_supervisionati"):
            no(p, "token_con_label_uguali_ai_supervisionati", r.get("token_con_label"), r.get("token_supervisionati"))
        for i, (x, w) in enumerate(zip(mb, attesi)):
            if x.get("peso") != w:
                no(p, "peso_t_i_su_T", x.get("peso"), w, microbatch=i, t_i=tok[i], T=tot)
        loss = math.fsum(x["loss"] * w for x, w in zip(mb, attesi))
        if r["loss"] != loss:
            no(p, "loss_del_passo_coi_pesi_attesi", r["loss"], loss, pesi_attesi=attesi)
    return conteggio, disc


def testo_discordanza(d: dict) -> str:
    dove = f"passo {d['passo']}" + ("" if d["microbatch"] is None else f", microbatch {d['microbatch']}")
    altro = "".join(f", {k} {v!r}" for k, v in d.items()
                    if k not in ("passo", "microbatch", "controllo", "registrato", "atteso"))
    return f"{dove}: {d['controllo']}: registrato {d['registrato']!r}, atteso {d['atteso']!r}{altro}"


DISCORDANZE_MOSTRATE = 20


def controlli_microbatch_b32a(nuove: list[dict], totale: int, passo: int) -> tuple[dict, dict[str, bool]]:
    """Microbatch delle righe `nuove` (passi da `passo` a totale - 1) di una destinazione B32A, per controlli_b32a. I
    controlli di ogni passo sono quelli di verifica_righe_b32a, anche per il peso dell'ultimo microbatch: t_i / T, cioè
    1 con token supervisionati e 0 senza (pesi_accumulo con T = 0, loss 0). Qui si aggiungono i passi per numero di
    microbatch (due nei lotti pieni, uno nell'ultimo) e le posizioni dell'ultimo lotto nell'ordine del piano.
    Discordanze nel log e nel JSON, al più DISCORDANZE_MOSTRATE."""
    conteggio, disc = verifica_righe_b32a(nuove, totale)
    for d in disc[:DISCORDANZE_MOSTRATE]:
        print(f"discordanza nei microbatch: {testo_discordanza(d)}", flush=True)
    ultima = nuove[-1].get("microbatch") or [{}]
    res = {"passi_per_numero_di_microbatch": conteggio, "ultimo_lotto": ultima,
           "discordanze": disc[:DISCORDANZE_MOSTRATE], "discordanze_totali": len(disc)}
    c: dict[str, bool] = {}
    c["microbatch_di_ogni_passo_due_da_16_e_uno_nell_ultimo_lotto"] = (
        not [d for d in disc if d["controllo"] not in PESI_E_LOSS_B32A] and conteggio == {"2": totale - passo - 1, "1": 1}
        and ultima[0].get("posizioni") == list(range(M.ULTIMO_LOTTO_B32A)))
    c["pesi_t_i_su_T_e_loss_coi_pesi_attesi_in_ogni_passo"] = not [d for d in disc if d["controllo"] in PESI_E_LOSS_B32A]
    return res, c


def controlli_b32a(dest: Path, run: Path, cfg: dict, nuove: list[dict], righe_run: list[dict], manifest: dict,
                   esiti: dict) -> tuple[dict, dict[str, bool]]:
    """Destinazione B32A (§26.6) dopo il training: learning rate (passo 1.750 con quello del passo 3.500 del 32194, poi la
    schedule del piano a 32), microbatch di ogni passo (controlli_microbatch_b32a: due da 16 nei lotti da 32, uno
    nell'ultimo lotto; pesi t_i / T, anche nell'ultimo lotto, e loss del passo coi pesi attesi, con le discordanze nel
    JSON e nel log), scelta registrata in config, manifest ed esiti, consumati.tsv con gli esempi del 32194 nello stesso
    ordine, stato finale con un aggiornamento per passo; passi accanto alla media pesata dei due minibatch del 32194,
    senza criterio."""
    import pilota1_addestramento as trainer
    import torch

    c: dict[str, bool] = {}
    res: dict = {}
    passo, totale, p16 = M.PASSO_B32A, M.PASSI_TOTALI_B32A, M.PASSO_STATO
    muon = set(cfg["ottimizzatore"]["normuon"]["tensori"])
    lam = trainer.lr_lambda(cfg, totale)
    base = {n: cfg["ottimizzatore"]["normuon"]["lr"] if n in muon else cfg["lr"] for n in nuove[0]["lr_tensori"]}
    rr = {r["passo"]: r for r in righe_run}

    def per_ott(lr: dict) -> dict:
        return {k: sorted({v for n, v in lr.items() if (n in muon) == (k == "normuon")}) for k in ("adamw", "normuon")}

    l16 = trainer.lr_lambda(cfg, M.PASSI_TOTALI_RUN)
    res["learning_rate"] = {  # etichette del protocollo: passo 1.750 del piano a 32, passo 3.500 del 32194
        "passo_1750": per_ott(nuove[0]["lr_tensori"]), "passo_3500_del_32194": per_ott(rr[p16]["lr_tensori"]),
        "passo_1751": per_ott(nuove[1]["lr_tensori"]) if len(nuove) > 1 else None,
        "schedule_a_32_al_passo_1750": per_ott({n: base[n] * lam(passo) for n in base}),
        "schedule_a_16_al_passo_3502": per_ott({n: base[n] * l16(p16 + 2) for n in base})}
    c["lr_del_passo_1750_uguale_al_passo_3500_del_32194"] = nuove[0]["lr_tensori"] == rr[p16]["lr_tensori"]
    c["lr_dei_passi_successivi_dalla_schedule_a_32"] = len(nuove) > 1 and all(
        math.isclose(r["lr_tensori"][n], base[n] * lam(r["passo"]), rel_tol=1e-12) for r in nuove[1:] for n in base)
    # microbatch di ogni passo: struttura, pesi t_i / T e loss coi pesi attesi (controlli_microbatch_b32a)
    res["microbatch"], cm = controlli_microbatch_b32a(nuove, totale, passo)
    res["microbatch"]["esiti"] = {k: e.get("addestramento", {}).get("microbatch") for k, e in esiti.items()}
    c.update(cm)
    scelta = {"esempi_per_passo": M.ESEMPI_GRUPPO, "esempi_per_microbatch": M.ESEMPI_MICRO}
    c["scelta_registrata_in_config_manifest_ed_esiti"] = (
        cfg["esempi_per_passo"] == M.ESEMPI_GRUPPO and cfg["esempi_per_microbatch"] == M.ESEMPI_MICRO
        and bool(manifest) and all({k: m["microbatch"][k] for k in scelta} == scelta for m in manifest.values())
        and bool(esiti) and all({k: e["addestramento"]["microbatch"][k] for k in scelta} == scelta
                                for e in esiti.values() if "addestramento" in e))
    # consumati: le coppie del piano a 32, con gli esempi del 32194 nello stesso ordine
    ids = [x.split("\t")[1] for x in (dest / "consumati.tsv").read_text(encoding="utf-8").splitlines()[1:]]
    ids_run = [x.split("\t")[1] for x in (run / "consumati.tsv").read_text(encoding="utf-8").splitlines()[1:]]
    c["consumati_con_gli_esempi_del_32194_nello_stesso_ordine"] = ids == ids_run and len(ids) == len(set(ids))
    # stato finale: un aggiornamento per passo
    st = torch.load(dest / trainer.CHECKPOINT_DIR / f"passo-{totale:06d}" / "stato.pt", map_location="cpu",
                    weights_only=True)
    passi_ott = sorted({int(v["step"]) for o in st["ottimizzatore"]["composto"].values() for v in o["state"].values()})
    res["stato_finale"] = {"passo": int(st["passo"]), "aggiornamenti_degli_ottimizzatori": passi_ott,
                           "last_epoch": {k: s["last_epoch"] for k, s in st["schedule"]["composto"].items()}}
    c["stato_finale_con_un_aggiornamento_per_passo"] = (
        int(st["passo"]) == totale and passi_ott == [p16 + totale - passo]
        and all(s["last_epoch"] == totale for s in st["schedule"]["composto"].values()))
    # accanto al 32194: loss del lotto contro la media dei due minibatch pesata sui loro token con label
    rel = []
    for r in nuove:
        a = [rr[x] for x in (2 * r["passo"], 2 * r["passo"] + 1) if x in rr]
        lw = math.fsum(x["loss"] * x["token_con_label"] for x in a) / sum(x["token_con_label"] for x in a)
        rel.append(abs(r["loss"] - lw) / abs(lw))
    res["passi_successivi_contro_32194"] = {
        "nota": "loss del lotto da 32 contro la media dei minibatch 2k e 2k + 1 del 32194 pesata sui token con label "
                "(stati diversi dopo il primo passo: senza criterio)",
        "loss_scarto_relativo_primo_passo": rel[0], "loss_scarto_relativo_mediana": statistics.median(rel),
        "loss_scarto_relativo_max": max(rel), "norma_trainer_mediana": statistics.median(r["norma_gradiente"] for r in nuove),
        "loss_trainer_media": statistics.fmean(r["loss"] for r in nuove),
        "secondi_passo_mediana": statistics.median(r["secondi"] for r in nuove[1:]) if len(nuove) > 1 else None,
        "memoria_picco_byte_max": max(r.get("memoria_picco_byte", 0) for r in nuove)}
    return res, c


def cmd_integrazione_confronto(args) -> int:  # noqa: C901 (controlli in ordine, due collaudi)
    """Destinazione del collaudo d'integrazione contro il collaudo 32264 (vedi il docstring del modulo). Se la config
    della destinazione dichiara esempi_per_microbatch (§26.6) il confronto è col B32A del gruppo S1 al passo 1.750 del
    piano a 32 (M.confronto_b32a, controlli_b32a)."""
    nel_job("integrazione-confronto")
    import pilota1_addestramento as trainer
    import torch
    from limite_vl import pilota1_dati as D
    from safetensors.torch import load_file

    t0 = time.time()
    c: dict[str, bool] = {}
    res: dict = {"formato": FORMATO["integrazione-confronto"], "job_id": os.environ["SLURM_JOB_ID"],
                 "nodo": platform.node(), "codice": provenance.code_identity(ROOT)}
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    dest = args.dest
    cfg = json.loads((dest / "config.json").read_text(encoding="utf-8"))
    b32a = trainer.esempi_per_microbatch(cfg) is not None
    if b32a and args.continuo is not None:
        raise ValueError("--continuo vale solo per il collaudo della precisione (§26.5), non per il batch 32")
    passo, totale = (M.PASSO_B32A, M.PASSI_TOTALI_B32A) if b32a else (M.PASSO_INTEGRAZIONE, M.PASSI_TOTALI_RUN)
    etichetta = "1750" if b32a else "3500"  # nomi fissi del protocollo nelle chiavi, come nel §26.5
    cond = "B32A" if b32a else "MISTA"
    res["collaudo"] = "B32A" if b32a else "precisione"
    res["criterio"] = M.CRITERIO_B32A if b32a else M.CRITERIO_INTEGRAZIONE
    col = json.loads(args.collaudo.read_text(encoding="utf-8"))
    c["collaudo_32264_registrato_e_conforme"] = (provenance.sha256_file(args.collaudo) == M.COLLAUDO_32264_SHA256
                                                 and col["esito"] == "conforme")
    righe = D.leggi_jsonl(dest / "passi.jsonl")
    nuove = [r for r in righe if r["passo"] >= passo]
    righe_run = D.leggi_jsonl(args.run / "passi.jsonl")
    run = {r["passo"]: r for r in righe_run if r["passo"] >= passo}
    c[f"passi_dal_{etichetta}_alla_fine_una_volta"] = [r["passo"] for r in nuove] == list(range(passo, totale))
    r0 = nuove[0]
    chiave = f"passo_{etichetta}"
    res[chiave] = (M.confronto_b32a(r0, col["numeri_batch"][M.GRUPPO_B32A], col["lotti_gruppi"][M.GRUPPO_B32A]) if b32a
                   else M.confronto_integrazione(r0, col["numeri_precisione"][str(passo)]))
    c.update({f"{chiave}_{k}": v for k, v in res[chiave]["controlli"].items()})
    # precisione effettiva: manifest di ogni job, sonda dei prodotti in ogni passo e in ogni valutazione
    manifest = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted(dest.glob("manifest-*.json"))}
    esiti = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted(dest.glob("esito-*.json"))}
    attesa = {"encoder_pesi": ["torch.bfloat16"], "encoder_calcolo": "bf16", "prodotti_proiettori": "bf16",
              "prodotti_strati": dict.fromkeys(M.STRATI_PROIETTORI, "bf16"), "adapter": ["torch.float32"]}
    res["precisione_nei_manifest"] = {k: m["precisione"] for k, m in manifest.items()}
    c["manifest_torre_bf16_prodotti_bf16_adapter_float32"] = bool(manifest) and all(
        m["precisione"]["addestramento"] == m["precisione"]["attesa"] == attesa
        and m["precisione"]["valutazione"] == {"encoder_pesi": ["torch.bfloat16"], "prodotti_proiettori": "fp32",
                                               "generazione_batch": 1} for m in manifest.values())
    sonda = [r.get("prodotti_proiettori") for r in nuove]
    res["sonda_passi"] = {"distinte": sorted({json.dumps(v, sort_keys=True) for v in sonda}),
                          "primo_di_ogni_tentativo": {r["tentativo"]: r["prodotti_proiettori"]
                                                      for r in reversed(nuove)}}
    c["ogni_passo_coi_prodotti_bf16_in_tutti_gli_strati"] = all(
        isinstance(v, dict) and set(v) == {"bf16"} and v["bf16"] >= len(M.STRATI_PROIETTORI) for v in sonda)
    val = D.leggi_jsonl(dest / "valutazioni.jsonl") if (dest / "valutazioni.jsonl").is_file() else []
    fatte = [v for v in val if not v.get("gia_presenti")]
    res["valutazioni"] = [{k: v.get(k) for k in ("passo", "pacchetto", "righe", "secondi", "gia_presenti",
                                                 "prodotti_proiettori", "encoder_pesi", "generazione_batch", "ora")}
                          for v in val]
    c["valutazioni_coi_prodotti_fp32_torre_bf16_batch_1"] = bool(fatte) and all(
        set(v["prodotti_proiettori"]) == {"fp32"} and v["encoder_pesi"] == ["torch.bfloat16"]
        and v["generazione_batch"] == 1 for v in fatte)
    attese = {(s, n) for s in cfg["valuta_ai_passi"] for n in cfg["valutazioni_intermedie"]}
    attese |= {(totale, n) for n in cfg["valutazioni_finali"]}
    c["valutazioni_complete"] = {(v["passo"], v["pacchetto"]) for v in val} == attese and all(
        len(D.leggi_jsonl(dest / "predizioni" / f"{n}-passo-{s:06d}.jsonl")) > 0 for s, n in attese)
    # checkpoint: dtype di adapter e stati, aggiornamento del primo passo riletto dai pesi
    cartelle = sorted(x for x in (dest / trainer.CHECKPOINT_DIR).iterdir() if x.is_dir())
    pesi, dtype = {}, {}
    for cd in cartelle:
        w = load_file(str(cd / "vl_adapter.safetensors"))
        st = torch.load(cd / "stato.pt", map_location="cpu", weights_only=True)
        pesi[cd.name] = w
        dtype[cd.name] = {"adapter": sorted({str(v.dtype) for v in w.values()}),
                          "ottimizzatore": sorted(set(dtype_stato(st["ottimizzatore"]))), "passo": int(st["passo"]),
                          "vision_precision": json.loads((cd / "vl_config.json").read_text())["vision_precision"]}
    res["checkpoint"] = dtype
    c["adapter_e_stati_float32_in_ogni_checkpoint"] = bool(dtype) and all(
        d["adapter"] == d["ottimizzatore"] == ["torch.float32"] for d in dtype.values())
    a, b = (f"passo-{passo:06d}", f"passo-{passo + 1:06d}")
    if a in pesi and b in pesi:
        delta = {n: float((pesi[b][n].double() - pesi[a][n].double()).norm()) for n in pesi[a]}
        dg, pg = M.norme_gruppi(delta), M.norme_gruppi(r0["norma_aggiornamento_tensori"])
        res["aggiornamento_dai_checkpoint"] = {g: {"checkpoint": dg[g], "passi_jsonl": pg[g],
                                                   "scarto_relativo": (abs(dg[g] - pg[g]) / pg[g] if pg[g]
                                                                       else 0.0 if dg[g] == 0 else math.inf)}
                                               for g in dg}
        c["aggiornamento_dai_checkpoint_uguale_a_passi_jsonl"] = all(
            x["scarto_relativo"] <= M.TOLLERANZE_INTEGRAZIONE["aggiornamento_checkpoint_relativa"]
            for x in res["aggiornamento_dai_checkpoint"].values())
    else:
        c["aggiornamento_dai_checkpoint_uguale_a_passi_jsonl"] = False
    # tentativi, riprese ed esiti
    tent = D.leggi_jsonl(dest / "tentativi.jsonl")
    res["tentativi"] = [{k: e.get(k) for k in ("tentativo", "evento", "passo_iniziale", "passo_finale", "ora")}
                        for e in tent]
    res["esiti"] = {k: {"esito": e.get("esito"), "errore": e.get("errore"),
                        "prodotti_proiettori": e.get("addestramento", {}).get("prodotti_proiettori"),
                        "passo_iniziale": e.get("addestramento", {}).get("passo_iniziale"),
                        "valutazioni": [(v["passo"], v["pacchetto"], bool(v.get("gia_presenti")))
                                        for v in e.get("valutazioni", [])]} for k, e in esiti.items()}
    ultimo = esiti[max(esiti, key=lambda k: (dest / k).stat().st_mtime_ns)] if esiti else {}  # l'ultimo job
    c["ultimo_esito_conforme_e_completo"] = (ultimo.get("esito") == "conforme"
                                             and ultimo["addestramento"]["completo"]
                                             and ultimo["addestramento"]["consumati"]["ok"])
    inizi = [e["passo_iniziale"] for e in tent if e["evento"] == "inizio"]
    res["ripresa"] = {"passi_iniziali": inizi,
                      "valutazione_completata_alla_ripresa": any(
                          s == passo + 1 and not g for e in res["esiti"].values() if e["passo_iniziale"] == passo + 1
                          for s, _, g in e["valutazioni"])}
    c[f"primo_tentativo_dal_passo_{etichetta}"] = bool(inizi) and inizi[0] == passo
    if args.continuo is not None:
        rc, cc = ripresa_nella_valutazione(dest, args.continuo, tent, val, nuove, cfg, passo)
        res["ripresa_nella_valutazione"] = rc
        c.update(cc)
    if b32a:
        rb, cb = controlli_b32a(dest, args.run, cfg, nuove, righe_run, manifest, esiti)
        res.update(rb)
        c.update(cb)
    else:  # passi successivi accanto al 32194 (RIF sequenziale), senza criterio
        rel = [abs(r["loss"] - run[r["passo"]]["loss"]) / abs(run[r["passo"]]["loss"]) for r in nuove]
        res["passi_successivi_contro_32194"] = {
            "loss_scarto_relativo_mediana": statistics.median(rel), "loss_scarto_relativo_max": max(rel),
            "norma_trainer_mediana": statistics.median(r["norma_gradiente"] for r in nuove),
            "norma_32194_mediana": statistics.median(run[r["passo"]]["norma_gradiente"] for r in nuove),
            "loss_trainer_media": statistics.fmean(r["loss"] for r in nuove),
            "loss_32194_media": statistics.fmean(run[r["passo"]]["loss"] for r in nuove),
            "secondi_passo_mediana": statistics.median(r["secondi"] for r in nuove[1:]),
            "memoria_picco_byte_max": max(r.get("memoria_picco_byte", 0) for r in nuove)}
    res["controlli"] = c
    res["esito"] = esito(c)
    res["durata_s"] = round(time.time() - t0, 1)
    provenance.write_new_json(args.out / "integrazione.json", res)
    p3 = res[chiave]
    print(f"passo {passo}: loss {p3['loss']['trainer']:.10g} ({cond} 32264 {p3['loss'][f'{cond}_32264'][0]:.10g}, scarto "
          f"{p3['loss'][f'scarto_relativo_{cond}']:.3g}); norma {p3['norma_prima_del_clip']['trainer']:.6g} (scarto "
          f"{p3['norma_prima_del_clip']['scarto_relativo']:.3g})", flush=True)
    if b32a:
        print(f"  microbatch: pesi {[x['peso'] for x in p3['microbatch']['trainer']]}, token supervisionati "
              f"{[x['token_supervisionati'] for x in p3['microbatch']['trainer']]}", flush=True)
    for g, x in p3["aggiornamento"].items():
        print(f"  aggiornamento {g}: {x['trainer']:.6g} contro {x[f'{cond}_32264']:.6g}, scarto "
              f"{x['scarto_relativo']:.4f} (soglia {x['soglia']:.4f})", flush=True)
    return EB.stampa_esito(c, res["esito"], args.out / "integrazione.json")


# ---------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    spec = {"verifica": ("--checkpoint", "--verifica-32241", "--dati", "--run", "--out"),
            "collaudo": ("--verifica", "--checkpoint", "--dati", "--run", "--out"),
            "integrazione-prepara": ("--ricetta", "--checkpoint", "--run", "--out"),
            "integrazione-confronto": ("--dest", "--collaudo", "--run", "--out")}
    for nome, opzioni in spec.items():
        p = sub.add_parser(nome)
        for o in opzioni:
            p.add_argument(o, type=Path, required=True)
        if nome == "integrazione-confronto":  # destinazione interrotta e ripresa: il run continuo dallo stesso stato
            p.add_argument("--continuo", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.cmd == "verifica":
        return cmd_verifica(args)
    if args.cmd == "integrazione-prepara":
        return cmd_integrazione_prepara(args)
    if args.cmd == "integrazione-confronto":
        return cmd_integrazione_confronto(args)
    try:
        return cmd_collaudo(args)
    except BaseException:  # risultati parziali e traceback su disco, poi l'errore com'è
        import traceback

        if PARZIALE.get("out") is not None and Path(PARZIALE["out"]).is_dir():
            dest = Path(PARZIALE["out"]) / "collaudo-interrotto.json"
            if not dest.exists():
                dest.write_text(json.dumps({**PARZIALE["res"], "controlli": PARZIALE["controlli"], "esito": "interrotto",
                                            "traceback": traceback.format_exc(),
                                            "durata_s": round(time.time() - PARZIALE["t0"], 1)},
                                           indent=1, default=str) + "\n", encoding="utf-8")
                print(f"collaudo interrotto: risultati parziali -> {dest}", flush=True)
        raise


if __name__ == "__main__":
    sys.exit(main())
