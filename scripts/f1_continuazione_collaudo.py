#!/usr/bin/env python3
"""Collaudo breve dei due rami della continuazione F1 (docs/SCHEDA_PILOTA_1.md §12), un solo job H100. Non è un
addestramento: i primi PASSI passi dei run da 500, per verificare il percorso tecnico, misurare gli aggiornamenti e i
costi e proporre il learning rate di NorMuon. Usa solo dati di training; il riservato non si tocca.

**Rami.** A: config limite-vl-f1/2 con AdamW su tutti e cinque i tensori addestrabili (--config). B: la stessa config
con NorMuon (NORMUON_BASE) su projector.fc1.weight e projector.fc2.weight e AdamW sul resto, con il learning rate dato
da REGOLA_ETA sui passi di A. Entrambi dagli stessi pesi del passo 3080 (--parti-da, sha256 della config), con
ottimizzatore e schedule nuovi, in cartelle nuove, sugli stessi lotti nello stesso ordine (flusso registrato dalla
preparazione); stessa schedule dei run da 500 passi (riscaldamento e coseno), di cui si eseguono i primi PASSI.
Senza valutazioni nei run del collaudo; checkpoint ogni CHECKPOINT passi.

**Per ramo:**
1. run continuo di PASSI passi, con le istantanee dei pesi addestrabili dopo i passi RIPRESA - 1 e RIPRESA;
2. due riprese dal checkpoint del passo RIPRESA del run continuo, copiato in due cartelle: pesi riportati a quelli
   iniziali, poi trainer con --riprendi per un passo. Controlli esatti: pesi caricati uguali al file del checkpoint,
   stato degli ottimizzatori al primo passo uguale a quello salvato, learning rate del passo RIPRESA uguale a quello del
   run continuo, stessa scena. Tolleranze (fissate prima del collaudo): loss del passo entro TOLL_LOSS (relativa),
   primo aggiornamento di ogni tensore entro TOLL_RIPRESA da quello del run continuo (||ΔW_ripresa - ΔW_continuo||_F /
   ||ΔW_continuo||_F); la distanza fra le due riprese misura il non determinismo dei kernel;
3. per passo e tensore: learning rate effettivo, ||ΔW||_F / ||W||_F, loss; tempo per passo senza i primi ESCLUSI_TEMPI
   passi, tempo di clipping e ottimizzatore, picco di memoria;
4. encoder e Violetto: impronta sha256 uguale in tutti i run.
Nel ramo B, a ogni passo del run continuo, NorMuon si confronta col riferimento indipendente dell'Algoritmo 1
(tests/normuon_riferimento.py) sulle matrici vere coi gradienti veri: stadio per stadio a ingressi uguali e in
traiettoria libera. Con CUDA, su tre passi salvati, Polar Express con le riduzioni bf16 a precisione ridotta permesse e
vietate (torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction), e i tempi di Polar Express.

**Learning rate di NorMuon.** REGOLA_ETA (dichiarata prima del collaudo): per fc1 e fc2, mediana di ||ΔW||/||W|| di A
nei passi FINESTRA (picco della schedule, stati di Adam già stimati) per ||W_0||_F / sqrt(min(m, n)) (||U||_F di Polar
Express vale circa sqrt(min(m, n))); media geometrica sulle due matrici, due cifre significative. La proposta per i run
(`proposta`) corregge quel valore col rapporto misurato fra i rami nella stessa finestra.

**Base.** Predizioni greedy del passo 3080 sulle coppie di sviluppo delle lettere (ID opachi, per il confronto coi
checkpoint finali) e, come controllo, sulle prime CONTROLLO_31949 immagini dello sviluppo del pilota, che devono
ripetere quelle del run 31949 allo stesso passo.

`--finto`: modelli finti su CPU (tests/test_pilota1_collaudo.py), sui dati veri, per provare il percorso nel job CPU.
Scrive --out/collaudo.json; esce con 1 se un controllo fallisce. Solo in un job SLURM.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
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
import normuon_riferimento as rif  # noqa: E402  (riferimento indipendente, solo codice di test)
import pilota1_addestramento as trainer  # noqa: E402
from limite_vl import f1_dati, provenance  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402
from limite_vl.optim import normuon as modulo_normuon  # noqa: E402

PASSI, RIPRESA, CHECKPOINT, ESCLUSI_TEMPI, FINESTRA = 40, 20, 20, 5, (25, 40)
TOLL_RIPRESA, TOLL_LOSS = 5e-2, 1e-3
CONTROLLO_31949 = 60
MATRICI = ("projector.fc1.weight", "projector.fc2.weight")
NORMUON_BASE = {"tensori": list(MATRICI), "momentum": 0.95, "beta2": 0.9, "weight_decay": 0.0, "reduce": "auto",
                "shape_lr_mult": False}
PASSI_SALVATI = (0, 20, 39)


def due_cifre(x: float) -> float:
    return float(f"{x:.2g}")


def cfg_collaudo(cfg: dict) -> dict:
    return {**cfg, "checkpoint_ogni_passi": CHECKPOINT, "valuta_ai_passi": [], "valutazioni_intermedie": [],
            "valutazioni_finali": []}


def cfg_normuon(cfg: dict, lr: float) -> dict:
    return {**cfg, "ottimizzatore": {"tipo": "normuon", "normuon": {**NORMUON_BASE, "lr": lr}}}


def mediana(xs):
    return statistics.median(xs) if xs else None


# ---------------------------------------------------------------- osservazione degli ottimizzatori

class Osservatore:
    """Avvolge trainer.costruisci_ottimizzatore: tiene l'ultimo ottimizzatore costruito, registra lo stato caricato al
    primo passo (per il controllo della ripresa) e, se `monitor` è attivo, confronta NorMuon col riferimento a ogni
    passo."""

    def __init__(self):
        self.orig = trainer.costruisci_ottimizzatore
        self.stato_al_primo_passo = None
        self.monitor: MonitorNorMuon | None = None

    def __enter__(self):
        def wrapped(cfg, trainable, total, device):
            opt, sched, groups = self.orig(cfg, trainable, total, device)
            self.stato_al_primo_passo = None
            parts = opt.ottimizzatori if isinstance(opt, trainer.OttimizzatoreComposto) else {"adamw": opt}
            first = next(iter(parts.values()))

            def pre(o, args, kwargs):  # resta registrato: registra solo il primo passo
                if self.stato_al_primo_passo is None:
                    self.stato_al_primo_passo = _clona(opt.state_dict())
            first.register_step_pre_hook(pre)
            if self.monitor is not None and "normuon" in parts:
                self.monitor.aggancia(parts["normuon"], trainable)
            return opt, sched, groups
        trainer.costruisci_ottimizzatore = wrapped
        return self

    def __exit__(self, *exc):
        trainer.costruisci_ottimizzatore = self.orig


def _clona(x):
    if isinstance(x, torch.Tensor):
        return x.detach().to("cpu").clone()
    if isinstance(x, dict):
        return {k: _clona(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_clona(v) for v in x)
    return x


def _uguali(a, b) -> bool:
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.shape == b.shape and torch.equal(
            a.to("cpu"), b.to("cpu"))
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(_uguali(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(_uguali(x, y) for x, y in zip(a, b))
    return a == b


class MonitorNorMuon:
    """A ogni passo di NorMuon nel run continuo del ramo B: confronto a ingressi uguali con il riferimento (stadi
    dell'Algoritmo 1) e traiettoria libera in float64 dagli stessi pesi iniziali e dagli stessi gradienti."""

    def __init__(self):
        self.righe: list[dict] = []
        self.salvati: dict[tuple[int, str], torch.Tensor] = {}
        self.passo = -1
        self.traiettorie: dict[str, rif.Traiettoria] = {}

    def aggancia(self, opt, trainable):
        names = {id(p): n for n, p in trainable}
        self.params = [(names[id(p)], p) for p in opt.param_groups[0]["params"]]
        self.opt = opt
        opt.register_step_pre_hook(self._pre)
        opt.register_step_post_hook(self._post)

    def _pre(self, opt, args, kwargs):
        self.passo += 1
        self.prima = {}
        for n, p in self.params:
            st = opt.state[p]
            self.prima[n] = {"G": p.grad.detach().float().clone(), "W": p.detach().clone(),
                             "B": st["B"].clone() if st else torch.zeros_like(p, dtype=torch.float32)}
            if n not in self.traiettorie:
                g = opt.param_groups[0]
                self.traiettorie[n] = rif.Traiettoria(p.detach(), g["momentum"], g["beta2"], g["lr"], g["weight_decay"],
                                                      g["reduce"])
        self.cattura = rif.Cattura(modulo_normuon)
        self._ctx = self.cattura.attiva()
        self._ctx.__enter__()

    def _post(self, opt, args, kwargs):
        self._ctx.__exit__(None, None, None)
        g = opt.param_groups[0]
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            for i, (n, p) in enumerate(self.params):
                c, pr = self.cattura.chiamate[i], self.prima[n]
                r = rif.confronto_passo(c, pr["G"], pr["B"], opt.state[p]["B"], pr["W"], p.detach(), g["momentum"], g["lr"],
                                        g["weight_decay"], g["reduce"])
                e = rif.esito_passo(r)
                # Sui gradienti veri il confronto con float64 descrive l'algoritmo in bf16, non l'implementazione: con un
                # rango effettivo basso l'arrotondamento crea valori singolari sopra la soglia di Polar Express, che
                # la mappa porta verso 1 (nel collaudo finto: implementazione = emulazione bf16, entrambe lontane da
                # float64). Restano controlli gli stadi in fp32, l'asse e il controllo per operazione.
                e_coll = {k: v for k, v in e.items() if k != "ortogonalizzazione_contro_fp64"}
                tr = self.traiettorie[n]
                tr.eta = g["lr"]
                lib = tr.passo(pr["G"])
                upd = p.detach().double() - pr["W"].double()
                traj = {"momento_B": rif.errore_relativo(opt.state[p]["B"], lib["B"]),
                        "ortogonalizzazione_U": rif.errore_relativo(c["U"], lib["U"]),
                        "secondo_momento_nu": rif.errore_relativo(c["nu_dopo"], lib["nu"]),
                        "direzione_delta": rif.errore_relativo(c["delta"], lib["delta"]),
                        "norma_aggiornamento": abs(float(upd.norm()) - float(lib["aggiornamento"].norm()))
                        / float(lib["aggiornamento"].norm())}
                ops = r.pop("ortogonalizzazione_per_operazione")
                self.righe.append({"passo": self.passo, "tensore": n, "forma": list(p.shape), "lr": g["lr"], **r,
                                   "prodotti": {k: v for k, v in ops["operazioni"].items() if v["tipo"] == "prodotto"},
                                   "elementi_diversi_operazioni_elementari": sum(
                                       v["elementi_diversi"] for v in ops["operazioni"].values() if v["tipo"] == "elemento"),
                                   "esiti": e_coll, "contro_fp64_entro_5e-2": e["ortogonalizzazione_contro_fp64"],
                                   "traiettoria": traj})
                if self.passo in PASSI_SALVATI:
                    self.salvati[(self.passo, n)] = c["G_tilde"].clone()
                    self.righe[-1]["spettri"] = spettri(c["G_tilde"], c["U"])
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32

    def sintesi(self) -> dict:
        esiti = [r["esiti"] for r in self.righe]
        per_t = {}
        for n in MATRICI:
            rr = [r for r in self.righe if r["tensore"] == n]
            if not rr:
                continue
            per_t[n] = {"passi": len(rr), "forma": rr[0]["forma"], "asse": rr[0]["asse_implementazione"],
                        "lunghezza_nu": rr[0]["lunghezza_nu"],
                        "massimi": {k: max(r[k] for r in rr) for k in (
                            "momento_B", "nesterov_G_tilde", "prodotti_errore_max", "secondo_momento_nu",
                            "direzione_delta", "norma_delta_contro_norma_U")},
                        "descrittivi": {k: max(r[k] for r in rr) for k in (
                            "ortogonalizzazione_contro_fp64", "emulazione_contro_fp64",
                            "ortogonalizzazione_contro_bf16_emulata", "dispersione_fra_emulazioni_fp32_fp64",
                            "per_iterazione_max_contro_accumulo_fp32")},
                        "coseno_U_fp64_min": min(r["coseno_U_fp64"] for r in rr),
                        "passi_con_contro_fp64_entro_5e-2": sum(r["contro_fp64_entro_5e-2"] for r in rr),
                        "spettri": {r["passo"]: r["spettri"] for r in rr if "spettri" in r},
                        "traiettoria_massimi": {k: max(r["traiettoria"][k] for r in rr) for k in rr[0]["traiettoria"]},
                        "stadi_entro_tolleranza": all(all(r["esiti"].values()) for r in rr)}
        primo = next(({"passo": t, "stadio": st} for t, e in enumerate(esiti) for st in rif.ORDINE_STADI
                      if st in e and not e[st]), None)
        return {"tolleranze": rif.TOLLERANZE, "per_tensore": per_t, "primo_scarto": primo,
                "stadi_controllati": [st for st in rif.ORDINE_STADI if esiti and st in esiti[0]],
                "ok": bool(esiti) and all(all(e.values()) for e in esiti)}


def spettri(G_tilde: torch.Tensor, U: torch.Tensor) -> dict:
    """Valori singolari (float64) di G~ normalizzato al massimo, di U dell'implementazione e di Polar Express in float64:
    quanti valori di G~ stanno sotto le soglie, rango effettivo (exp dell'entropia di s^2/sum s^2) e quantili di U."""
    g = torch.linalg.svdvals(G_tilde.double())
    g = g / g.max()
    u = torch.linalg.svdvals(U.double())
    r = torch.linalg.svdvals(rif.polar_express_64(G_tilde))
    p = g * g / (g * g).sum()
    q = lambda t: {f"q{int(100 * x)}": float(torch.quantile(t, x)) for x in (0.0, 0.1, 0.5, 0.9, 1.0)}  # noqa: E731
    return {"valori": int(g.numel()), "G_sotto_1e-4": int((g < 1e-4).sum()), "G_sotto_1e-3": int((g < 1e-3).sum()),
            "G_sotto_1e-2": int((g < 1e-2).sum()), "rango_effettivo_G": float(torch.exp(-(p * torch.log(p.clamp_min(1e-300))).sum())),
            "U_implementazione": q(u), "U_fp64": q(r),
            "U_implementazione_sopra_0,5": int((u > 0.5).sum()), "U_fp64_sopra_0,5": int((r > 0.5).sum())}


# ---------------------------------------------------------------- un ramo

def statistiche(run: Path, shapes: dict[str, list[int]]) -> dict:
    steps = dati.leggi_jsonl(run / "passi.jsonl")
    lo, hi = FINESTRA
    tempi = [r for r in steps if r["passo"] >= ESCLUSI_TEMPI]
    out = {"passi": len(steps), "loss": [round(r["loss"], 5) for r in steps],
           "per_tensore": {n: {"forma": shapes[n], "lr": [r["lr_tensori"][n] for r in steps],
                               "aggiornamento_relativo": [r["aggiornamento_relativo_tensori"][n] for r in steps],
                               "norma_pesi_iniziale": steps[0]["norma_pesi_prima_tensori"][n],
                               "aggiornamento_relativo_mediana_finestra": mediana(
                                   [r["aggiornamento_relativo_tensori"][n] for r in steps if lo <= r["passo"] < hi])}
                           for n in shapes},
           "tempi": {"passi_considerati": len(tempi), "esclusi": f"primi {ESCLUSI_TEMPI} passi",
                     "secondi_mediana": mediana([r["secondi"] for r in tempi]),
                     "secondi_media": statistics.fmean([r["secondi"] for r in tempi]) if tempi else None,
                     "secondi_ottimizzatore_mediana": mediana([r["secondi_ottimizzatore"] for r in tempi]),
                     "secondi_dati_mediana": mediana([r["secondi_dati"] for r in tempi])}}
    mem = [r["memoria_picco_byte"] for r in steps if "memoria_picco_byte" in r]
    if mem:
        out["memoria"] = {"picco_gib": round(max(mem) / 2**30, 2),
                          "riservata_picco_gib": round(max(r["memoria_riservata_picco_byte"] for r in steps) / 2**30, 2)}
    return out


def copia_per_ripresa(src: Path, dst: Path, passo: int) -> None:
    keep = f"passo-{passo:06d}"

    def ignore(d, names):
        return [x for x in names if Path(d).name == trainer.CHECKPOINT_DIR and x.startswith("passo-") and x != keep]
    shutil.copytree(src, dst, ignore=ignore)
    (dst / trainer.CHECKPOINT_DIR / trainer.ULTIMO).write_text(keep + "\n")
    for f in dst.glob("esito-*.json"):
        f.unlink()


def ramo(nome: str, cfg: dict, model, processor, scenes, pngs, init: Path, out: Path, device, oss: Osservatore,
         log, monitor: bool) -> dict:
    model.load_adapter(str(init))
    snaps: dict[str, dict[int, dict]] = {"continuo": {}}

    def snap(key):
        def f(step):
            if step in (RIPRESA - 1, RIPRESA):
                snaps.setdefault(key, {})[step] = {k: v.detach().to("cpu").clone() for k, v in model.adapter_state_dict().items()}
        return f
    cont = out / nome / "continuo"
    cont.mkdir(parents=True)
    oss.monitor = MonitorNorMuon() if monitor else None
    t0 = time.time()
    res_cont = trainer.addestra(model, processor, scenes, pngs, cfg, cont, device, log=log, max_passi=PASSI,
                                dopo_passo=snap("continuo"), tentativo_id=f"{nome}-continuo")
    mon = oss.monitor
    oss.monitor = None
    shapes = {n: list(p.shape) for n, p in model.named_parameters() if p.requires_grad}
    stats = statistiche(cont, shapes)
    ck = cont / trainer.CHECKPOINT_DIR / f"passo-{RIPRESA:06d}"
    from safetensors.torch import load_file

    w_ck = load_file(str(ck / "vl_adapter.safetensors"))
    saved_state = torch.load(ck / "stato.pt", map_location="cpu", weights_only=True)
    riprese = {}
    for rname in ("ripresa-1", "ripresa-2"):
        dst = out / nome / rname
        copia_per_ripresa(cont, dst, RIPRESA)
        model.load_adapter(str(init))  # la ripresa deve caricare i pesi dal checkpoint
        res = trainer.addestra(model, processor, scenes, pngs, cfg, dst, device, log=log, riprendi=True, max_passi=1,
                               dopo_passo=snap(rname), tentativo_id=f"{nome}-{rname}")
        steps = {r["passo"]: r for r in dati.leggi_jsonl(dst / "passi.jsonl")}
        cont_steps = {r["passo"]: r for r in dati.leggi_jsonl(cont / "passi.jsonl")}
        attempts = [e for e in dati.leggi_jsonl(dst / "tentativi.jsonl") if e["evento"] == "inizio"]
        riprese[rname] = {
            "esito": res, "passo_iniziale": res["passo_iniziale"],
            "pesi_caricati_uguali_al_checkpoint": attempts[-1]["impronta_addestrabili_iniziale"]
            == trainer.impronta_file_adapter(ck / "vl_adapter.safetensors"),
            "stato_ottimizzatore_caricato_uguale_al_salvato": _uguali(oss.stato_al_primo_passo, saved_state["ottimizzatore"]),
            "lr_uguale": steps[RIPRESA]["lr_tensori"] == cont_steps[RIPRESA]["lr_tensori"],
            "scene_uguali": (dst / "consumati.tsv").read_text().splitlines()[-16:] == [
                x for x in (cont / "consumati.tsv").read_text().splitlines()[1:] if x.split("\t")[0] == str(RIPRESA)],
            "loss": {"continuo": cont_steps[RIPRESA]["loss"], "ripresa": steps[RIPRESA]["loss"],
                     "scarto_relativo": abs(steps[RIPRESA]["loss"] - cont_steps[RIPRESA]["loss"]) / abs(cont_steps[RIPRESA]["loss"])}}
    w0 = snaps["continuo"][RIPRESA - 1]
    same_w0 = all(torch.equal(w0[k], w_ck[k]) for k in w0)

    def delta(key):
        return {k: snaps[key][RIPRESA][k].double() - w0[k].double() for k in w0}
    d_cont, d1, d2 = delta("continuo"), delta("ripresa-1"), delta("ripresa-2")
    confronto = {k: {"ripresa_1_contro_continuo": rif.errore_relativo(d1[k], d_cont[k]),
                     "ripresa_2_contro_continuo": rif.errore_relativo(d2[k], d_cont[k]),
                     "fondo_ripresa_1_contro_2": rif.errore_relativo(d1[k], d2[k])} for k in w0}
    checks = {"checkpoint_uguale_all_istantanea": same_w0,
              **{f"{r}: {c}": v[c] for r, v in riprese.items() for c in (
                  "pesi_caricati_uguali_al_checkpoint", "stato_ottimizzatore_caricato_uguale_al_salvato", "lr_uguale",
                  "scene_uguali")},
              **{f"{r}: loss entro {TOLL_LOSS}": v["loss"]["scarto_relativo"] <= TOLL_LOSS for r, v in riprese.items()},
              **{f"{k}: primo aggiornamento entro {TOLL_RIPRESA}": max(v["ripresa_1_contro_continuo"],
                                                                         v["ripresa_2_contro_continuo"]) <= TOLL_RIPRESA
                 for k, v in confronto.items()},
              "continuo: run conforme": res_cont["ok"] and res_cont["consumati"]["ok"],
              "riprese: conformi": all(v["esito"]["ok"] for v in riprese.values())}
    out_r = {"config": cfg, "secondi": round(time.time() - t0, 1), "continuo": res_cont, "statistiche": stats,
             "riprese": {k: {kk: vv for kk, vv in v.items() if kk != "esito"} for k, v in riprese.items()},
             "primo_aggiornamento_dopo_la_ripresa": confronto, "controlli": checks, "ok": all(checks.values()),
             "impronte_congelati": [res_cont["impronta_congelati"]] + [v["esito"]["impronta_congelati"] for v in riprese.values()]}
    if mon is not None:
        out_r["normuon_contro_riferimento"] = mon.sintesi()
        out_r["normuon_contro_riferimento_passi"] = mon.righe
        out_r["_salvati"] = mon.salvati
        out_r["ok"] = out_r["ok"] and out_r["normuon_contro_riferimento"]["ok"]
    return out_r


def regola_eta(stats_a: dict) -> dict:
    per = {}
    for n in MATRICI:
        t = stats_a["per_tensore"][n]
        m, k = t["forma"]
        per[n] = {"mediana_rapporto_A": t["aggiornamento_relativo_mediana_finestra"], "norma_pesi_iniziale": t["norma_pesi_iniziale"],
                  "sqrt_min_mn": math.sqrt(min(m, k)),
                  "eta": t["aggiornamento_relativo_mediana_finestra"] * t["norma_pesi_iniziale"] / math.sqrt(min(m, k))}
    geo = math.exp(sum(math.log(v["eta"]) for v in per.values()) / len(per))
    return {"regola": "mediana su FINESTRA di ||ΔW||/||W|| di A per ||W_0||_F / sqrt(min(m, n)); media geometrica; due cifre",
            "finestra": list(FINESTRA), "per_matrice": per, "media_geometrica": geo, "eta_B": due_cifre(geo)}


def proposta(stats_a: dict, stats_b: dict, eta_b: float) -> dict:
    per = {}
    for n in MATRICI:
        ra = stats_a["per_tensore"][n]["aggiornamento_relativo_mediana_finestra"]
        rb = stats_b["per_tensore"][n]["aggiornamento_relativo_mediana_finestra"]
        per[n] = {"mediana_A": ra, "mediana_B": rb, "rapporto_A_su_B": ra / rb, "eta_che_eguaglia_A": eta_b * ra / rb}
    geo = math.exp(sum(math.log(v["eta_che_eguaglia_A"]) for v in per.values()) / len(per))
    return {"regola": "eta_B per la media geometrica dei rapporti A/B delle mediane nella finestra; due cifre",
            "per_matrice": per, "media_geometrica": geo, "eta_proposto": due_cifre(geo)}


# ---------------------------------------------------------------- GPU: riduzioni bf16 e tempi

def riduzioni_bf16(salvati: dict, device) -> dict:
    flag = torch.backends.cuda.matmul
    orig = flag.allow_bf16_reduced_precision_reduction
    out = {"valore_nel_job": orig, "prove": []}
    try:
        for (passo, n), gt in sorted(salvati.items()):
            esatto = rif.polar_express_64(gt)
            for val in (True, False):
                flag.allow_bf16_reduced_precision_reduction = val
                per_op = rif.confronto_per_operazione(modulo_normuon, gt)
                U = modulo_normuon.polar_express(gt)
                out["prove"].append({"passo": passo, "tensore": n, "riduzioni_ridotte_permesse": val,
                                     "contro_fp64": rif.errore_relativo(U, esatto),
                                     "prodotti_errore_max": max(v["errore_max"] for v in per_op["operazioni"].values()
                                                                if v["tipo"] == "prodotto"),
                                     "controllo_per_operazione_ok": per_op["ok"]})
            flag.allow_bf16_reduced_precision_reduction = True
            u_t = modulo_normuon.polar_express(gt)
            flag.allow_bf16_reduced_precision_reduction = False
            u_f = modulo_normuon.polar_express(gt)
            out["prove"][-1]["permesse_contro_vietate"] = rif.errore_relativo(u_t, u_f)
    finally:
        flag.allow_bf16_reduced_precision_reduction = orig
    return out


def tempi_polar_express(device, ripetizioni: int = 20) -> dict:
    out = {}
    flag = torch.backends.cuda.matmul
    orig = flag.allow_bf16_reduced_precision_reduction
    try:
        for n, shape in (("fc1", (2560, 4608)), ("fc2", (1280, 2560))):
            g = torch.randn(shape, device=device)
            for val in (True, False):
                flag.allow_bf16_reduced_precision_reduction = val
                for _ in range(3):
                    modulo_normuon.polar_express(g)
                torch.cuda.synchronize(device)
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(ripetizioni):
                    modulo_normuon.polar_express(g)
                b.record()
                torch.cuda.synchronize(device)
                out[f"{n} {list(shape)}, riduzioni ridotte {'permesse' if val else 'vietate'}"] = round(a.elapsed_time(b) / ripetizioni, 3)
    finally:
        flag.allow_bf16_reduced_precision_reduction = orig
    return {"millisecondi_per_chiamata": out, "ripetizioni": ripetizioni}


# ---------------------------------------------------------------- main

def main() -> int:
    global PASSI, RIPRESA, CHECKPOINT, ESCLUSI_TEMPI, FINESTRA
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True, help="config del ramo AdamW (limite-vl-f1/2)")
    ap.add_argument("--dati", type=Path, required=True, help="data/f1/continuazione-1")
    ap.add_argument("--insiemi", type=Path, required=True)
    ap.add_argument("--parti-da", type=Path, required=True, help="checkpoint del passo 3080 del run 31949")
    ap.add_argument("--predizioni-31949", type=Path, help="predizioni del 31949 sullo sviluppo del pilota al passo 3080")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--finto", action="store_true", help="modelli finti su CPU, sui dati veri")
    args = ap.parse_args()
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        sys.exit("f1_continuazione_collaudo.py va eseguito in un job SLURM")
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    if args.finto:
        PASSI, RIPRESA, CHECKPOINT, ESCLUSI_TEMPI, FINESTRA = 8, 4, 4, 1, (5, 8)
    t0 = time.time()
    report: dict = {"job_id": job, "nodo": platform.node(), "codice": provenance.code_identity(ROOT), "finto": args.finto,
                    "parametri": {"passi": PASSI, "ripresa_dal_passo": RIPRESA, "checkpoint": CHECKPOINT,
                                  "esclusi_tempi": ESCLUSI_TEMPI, "finestra": list(FINESTRA), "toll_ripresa": TOLL_RIPRESA,
                                  "toll_loss": TOLL_LOSS, "normuon_base": NORMUON_BASE}}
    ok = True
    try:
        cfg_a_file = trainer.carica_config(args.config)
        if cfg_a_file["formato"] != trainer.FORMATO_F1_2 or cfg_a_file["ottimizzatore"]["tipo"] != "adamw":
            raise ValueError("--config deve essere la config limite-vl-f1/2 del ramo AdamW")
        report["config_file"] = {"percorso": str(args.config), "sha256": provenance.sha256_file(args.config)}
        names = ["selezione.jsonl", "png/addestramento.tar", *f1_dati.file_pacchetto("lettere-sviluppo")]
        report["dati"] = f1_dati.verifica_file(args.dati, names)
        scenes, report["selezione"] = f1_dati.scene_selezione(args.dati / "selezione.jsonl")
        report["ordine"] = f1_dati.verifica_ordine(args.dati, scenes, cfg_a_file)
        pngs = dati.carica_png(args.dati / "png/addestramento.tar", scenes)
        let_rows = dati.ingressi_valutazione(args.dati / "valutazione/lettere-sviluppo/ingressi.jsonl")
        let_imgs = dati.immagini_tar(args.dati / "valutazione/lettere-sviluppo/immagini.tar", {r["immagine"] for r in let_rows})
        import pilota1_minibatch as mb
        from limite_vl.processing import LimiteVLProcessor

        if args.finto:
            import test_pilota1_collaudo as tc

            device = torch.device("cpu")
            model = tc.modello_finto({**cfg_a_file, "encoder": "siglip2"})
            processor = LimiteVLProcessor.from_pretrained(str(mb.VIOLETTO), patch_order=model.patch_order)
            init = args.out / "inizio-finto"
            model.save_adapter(str(init))
            sha = provenance.sha256_file(init / "vl_adapter.safetensors")
            cfg_a = cfg_collaudo({**cfg_a_file, "inizializzazione": {"adapter_sha256": sha, "origine": "modello finto"}})
            report["inizializzazione"] = trainer.verifica_inizializzazione(cfg_a, init, projector_hidden=32)
        else:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA non disponibile")
            device = torch.device("cuda", 0)
            props = torch.cuda.get_device_properties(device)
            report["gpu"] = {"nome": props.name, "memoria_gib": round(props.total_memory / 2**30, 1)}
            import transformers

            report["versioni"] = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                                  "transformers": transformers.__version__}
            report["pesi"] = trainer.pesi(cfg_a_file)
            if not all(w["ok"] for w in report["pesi"]):
                raise RuntimeError(f"pesi non verificati: {report['pesi']}")
            init = args.parti_da
            cfg_a = cfg_collaudo(cfg_a_file)
            report["inizializzazione"] = trainer.verifica_inizializzazione(cfg_a, init)
            model, processor, report["modello"] = trainer.modello_reale(cfg_a, device, adapter=init)
        report["matmul"] = {k: getattr(torch.backends.cuda.matmul, k, None) for k in (
            "allow_tf32", "allow_bf16_reduced_precision_reduction", "allow_fp16_reduced_precision_reduction")}
        report["matmul"]["float32_matmul_precision"] = torch.get_float32_matmul_precision()
        # base: passo 3080 sulle coppie delle lettere e controllo sul 31949
        (args.out / "predizioni").mkdir()
        preds, info = (trainer.predici_misurato if not args.finto else lambda *a: (trainer.predici(*a), {}))(
            model, processor, let_rows, let_imgs, cfg_a, device)
        dati.scrivi_predizioni(args.out / "predizioni" / "lettere-sviluppo-passo-003080.jsonl", preds)
        report["base_lettere"] = {"file": "predizioni/lettere-sviluppo-passo-003080.jsonl", "righe": len(preds), **info}
        if args.predizioni_31949 and not args.finto:
            rows, images, ident = trainer.pacchetto(args.insiemi, "sviluppo", False)
            rows = rows[:CONTROLLO_31949]
            mine, _ = trainer.predici_misurato(model, processor, rows, images, cfg_a, device)
            ref = {p["id"]: p["testo"] for p in dati.leggi_jsonl(args.predizioni_31949)}
            same = sum(ref.get(p["id"]) == p["testo"] for p in mine)
            report["controllo_31949"] = {"immagini": len(mine), "testi_uguali": same, "ok": same == len(mine),
                                         "file": str(args.predizioni_31949)}
        with Osservatore() as oss:
            a = ramo("adamw", cfg_a, model, processor, scenes, pngs, init, args.out, device, oss,
                     log=lambda s: print(s, flush=True), monitor=False)
            report["regola_eta"] = regola_eta(a["statistiche"])
            cfg_b = cfg_normuon(cfg_a, report["regola_eta"]["eta_B"])
            b = ramo("normuon", cfg_b, model, processor, scenes, pngs, init, args.out, device, oss,
                     log=lambda s: print(s, flush=True), monitor=True)
        salvati = b.pop("_salvati", {})
        report["rami"] = {"adamw": a, "normuon": b}
        report["proposta"] = proposta(a["statistiche"], b["statistiche"], report["regola_eta"]["eta_B"])
        imp = [x for r in (a, b) for i in r["impronte_congelati"] for x in [i]]
        report["congelati_identici_in_tutti_i_run"] = all(
            i[k]["prima"] == i[k]["dopo"] == imp[0][k]["prima"] for i in imp for k in i)
        report["stessi_lotti"] = (a["continuo"]["consumati"]["sha256_sequenza"] == b["continuo"]["consumati"]["sha256_sequenza"]
                                  and a["continuo"]["sha256_flusso_completo"] == b["continuo"]["sha256_flusso_completo"])
        report["stessi_pesi_iniziali"] = (a["continuo"]["impronta_addestrabili_iniziale"]
                                          == b["continuo"]["impronta_addestrabili_iniziale"]
                                          == report["inizializzazione"]["impronta_tensori"])
        ta, tb = a["statistiche"]["tempi"], b["statistiche"]["tempi"]
        report["costo"] = {"secondi_per_passo_mediana": {"adamw": ta["secondi_mediana"], "normuon": tb["secondi_mediana"]},
                           "secondi_ottimizzatore_mediana": {"adamw": ta["secondi_ottimizzatore_mediana"],
                                                            "normuon": tb["secondi_ottimizzatore_mediana"]},
                           "memoria": {"adamw": a["statistiche"].get("memoria"), "normuon": b["statistiche"].get("memoria")}}
        if device.type == "cuda":
            report["riduzioni_bf16"] = riduzioni_bf16(salvati, device)
            report["tempi_polar_express"] = tempi_polar_express(device)
        ok = (a["ok"] and b["ok"] and report["congelati_identici_in_tutti_i_run"] and report["stessi_lotti"]
              and report["stessi_pesi_iniziali"] and report.get("controllo_31949", {}).get("ok", True))
    except Exception as exc:
        report["errore"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        ok = False
    report["esito"] = "conforme" if ok else "non conforme"
    report["durata_s"] = round(time.time() - t0, 1)
    provenance.write_new_json(args.out / "collaudo.json", json.loads(json.dumps(report, default=str)))
    print(f"ESITO: {report['esito']} ({report['durata_s']} s) -> {args.out}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
