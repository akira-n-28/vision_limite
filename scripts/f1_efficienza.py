#!/usr/bin/env python3
"""Efficienza di C3 a parità di architettura, pesi e dati (docs/SCHEDA_PILOTA_1.md §25). Condizioni, campioni,
tolleranze e letture sono registrati in limite_vl.f1_efficienza (F) prima dei confronti; gli strumenti del §24
(scripts/f1_encoder_bf16.py, EB) si riusano. I checkpoint restano in sola lettura; ogni sottocomando scrive in una
cartella o in un file nuovi.

Sottocomandi (launcher slurm/f1_efficienza_*.sbatch):
- verifica (CPU, porta della catena): checkpoint e config; uscite BF16 archiviate dal 32238 e punteggio 32240
  riprodotto da quelle; campione della latenza; campione del batching costruito con F.campione_batch (scritto qui, prima
  dei job GPU); stato del passo 3.500 (sha256 registrati qui) e minibatch reali dei passi 3.500-3.507 uguali a
  consumati.tsv del run; letture su scenari noti.
- collaudo (GPU): proiettori PF32 e PBF16 caricati insieme; dtype dei pesi, pesi uguali (matrici PBF16 = PF32
  arrotondate), registro degli operatori aten dentro i proiettori, fc1 e fc2 contro float64 sugli stessi fattori, GELU,
  norm, confine, reiniezione e residui; riproduzione PF32 delle 56 righe contro l'archivio; prova PBF16; scarto.
- inferenza (GPU): sette pacchetti di sviluppo in PF32 e PBF16 a batch 1; PF32 contro le 5.166 uscite archiviate.
- memoria (GPU): una condizione residente per processo.
- latenza (GPU): TTFT e prefill (metodo del 32223), TPOT, soli proiettori, encoder e proiettori.
- loss (GPU): chunked_ce contro supervised_chunked_ce sui minibatch reali dal passo 3.500; tempi e memoria del passo.
- diagnosi-loss (GPU, scheda §25.5): causa della non conformità del 32245; gradiente degli stati nei due percorsi con la
  testa del modello e con la testa in float32, gradienti degli addestrabili con la testa in float32.
- punteggio (CPU): punteggi PF32 e PBF16, IC95, lettura del punto 1 (scelta della configurazione d'inferenza).
- batch (GPU): throughput, memoria e uscite a batch 1, 2, 4, 8 sul campione, con la configurazione scelta.
- sintesi (CPU): concordanza ed effetto sul punteggio del batching; tabella dei tre interventi.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import statistics
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import f1_encoder_bf16 as EB  # noqa: E402
from limite_vl import f1_efficienza as F  # noqa: E402
from limite_vl import f1_encoder_bf16 as E  # noqa: E402
from limite_vl import f1_selezione as S  # noqa: E402
from limite_vl import f1_selezione_3 as S3  # noqa: E402
from limite_vl import provenance  # noqa: E402

FORMATO = {k: f"{F.SERIE}-{k}/1" for k in ("verifica", "collaudo", "inferenza", "memoria", "latenza", "loss",
                                           "diagnosi-loss", "punteggio", "batch", "sintesi")}
GIB = F.GIB
FILE_STATO = ("vl_adapter.safetensors", "stato.pt", "vl_config.json")
CHIAVI_LOTTO = EB.CHIAVI_LOTTO


def nel_job(nome: str) -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit(f"f1_efficienza.py {nome} va eseguito in un job SLURM")


def stampa_esito(c: dict, esito: str, path: Path) -> int:
    return EB.stampa_esito(c, esito, path)


def esito(c: dict) -> str:
    return "conforme" if c and all(c.values()) else "non conforme"


def identita(res: dict) -> None:
    import torch

    EB.identita_gpu(res)
    res["riduzioni_cublas"] = {
        "bf16_ridotta": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "fp16_ridotta": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction}


def ruota(seq, k: int) -> list:
    seq = list(seq)
    k %= len(seq)
    return seq[k:] + seq[:k]


# ---------------------------------------------------------------- 1. condizioni dei proiettori

def config_p() -> tuple[dict, dict, dict]:
    """(config registrata di C3, identità del file, config della condizione: vision_precision "bf16")."""
    import pilota1_addestramento as trainer

    base, info = EB.config_base()
    return base, info, trainer.valida_config(E.config_condizione(base, F.CONDIZIONE_ENCODER))


def controlli_config_p(base: dict, info: dict, cfg: dict) -> dict[str, bool]:
    return {"config_di_C3_registrata": info["sha256"] == F.CONFIG_SHA256,
            "config_condizione_registrata": E.sha256_config(cfg) == F.CONFIG_P_SHA256,
            "config_diversa_solo_per_vision_precision_bf16": E.differenze_config(cfg, base) == ["vision_precision"]
            and cfg["vision_precision"] == "bf16",
            "greedy_batch_1_32_token": cfg["generazione_batch"] == 1 and cfg["max_nuovi_token"] == F.MAX_NUOVI_TOKEN}


def prepara(model, condizione: str, device) -> dict:
    """Proiettori della condizione: per PBF16 set_projector_precision("bf16") una volta, fuori dalle misure."""
    import torch

    t0 = time.perf_counter()
    model.set_projector_precision(F.PRECISIONE_PROIETTORI[condizione])
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return {"precisione": model.projector_precision, "secondi": time.perf_counter() - t0}


def carica_p(cfg: dict, ck: Path, device, condizioni=F.CONDIZIONI_P) -> dict:
    import pilota1_addestramento as trainer

    out = {}
    for c in condizioni:
        model, processor, info = trainer.modello_reale(cfg, device, adapter=ck)
        model.eval()
        prep = prepara(model, c, device)
        out[c] = {"model": model, "processor": processor, "cfg": cfg, "info": info, "preparazione": prep}
        print(f"{c}: caricato {ck}, proiettori {prep['precisione']} ({prep['secondi']:.3f} s di preparazione)", flush=True)
    return out


def dtype_pesi_p(model, condizione: str) -> dict:
    """Encoder bf16, decoder bf16 (≥ 99% degli elementi, come nel §24), attenzione sdpa; proiettori: PF32 tutto float32,
    PBF16 matrici fc1 e fc2 bf16 e ogni altro tensore (bias, γ, β, block_norm) float32."""
    import torch

    enc = EB.elementi_per_dtype(model.vision.parameters())
    dec = EB.elementi_per_dtype(model.language_model.parameters())
    pr = {k: {n: str(t.dtype) for n, t in p.named_parameters()} for k, p in model.projector_modules().items()}
    att = {"encoder": model.vision.config._attn_implementation,
           "decoder": model.language_model.config._attn_implementation}
    attesi = {}
    for k, nomi in pr.items():
        for n in nomi:
            bf16 = F.PRECISIONE_PROIETTORI[condizione] == "bf16" and n in ("fc1.weight", "fc2.weight")
            attesi.setdefault(k, {})[n] = str(torch.bfloat16 if bf16 else torch.float32)
    out = {"encoder": enc, "decoder": dec, "proiettori": pr, "attenzione": att,
           "elementi_proiettori": EB.elementi_per_dtype(p for m in model.projector_modules().values()
                                                        for p in m.parameters()),
           "projector_precision": model.projector_precision, "vision_precision": model.config.vision_precision}
    out["ok"] = (list(enc) == ["torch.bfloat16"] and dec.get("torch.bfloat16", 0) >= 0.99 * sum(dec.values())
                 and att == {"encoder": E.ATTENZIONE, "decoder": E.ATTENZIONE} and pr == attesi
                 and sorted(pr) == sorted(F.PROIETTORI) and model.config.vision_precision == "bf16"
                 and model.projector_precision == F.PRECISIONE_PROIETTORI[condizione])
    return out


def pesi_uguali_p(m_ref, m_var) -> dict:
    """Stesso encoder e stesso decoder bit per bit; adapter: matrici PBF16 = matrici PF32 arrotondate a bf16, ogni altro
    tensore uguale bit per bit."""
    import torch

    a, b = m_ref.adapter_state_dict(), m_var.adapter_state_dict()
    matrici = {k for k in a if k.endswith(("fc1.weight", "fc2.weight"))}
    adapter = sorted(a) == sorted(b) and all(
        torch.equal(a[k].to(torch.bfloat16), b[k]) if k in matrici else torch.equal(a[k], b[k]) for k in a)
    dec = all(torch.equal(x, y) for x, y in zip(m_ref.language_model.parameters(), m_var.language_model.parameters()))
    enc = all(torch.equal(x, y) for x, y in zip(m_ref.vision.parameters(), m_var.vision.parameters()))
    return {"adapter": adapter, "matrici_arrotondate": len(matrici), "decoder_uguale": dec, "encoder_uguale": enc,
            "ok": adapter and dec and enc and len(matrici) == 6}


def registro_operatori():
    """TorchDispatchMode che registra gli operatori aten eseguiti: nome, dtype e forme dei tensori d'ingresso, dtype
    delle uscite."""
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten

    class Registro(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.ops: list[dict] = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            ins = [t for t in tree_flatten((args, kwargs))[0] if isinstance(t, torch.Tensor)]
            outs = [t for t in tree_flatten(out)[0] if isinstance(t, torch.Tensor)]
            self.ops.append({"op": func.overloadpacket.__name__, "overload": str(func),
                             "ingressi": [str(t.dtype) for t in ins], "forme": [list(t.shape) for t in ins],
                             "uscite": [str(t.dtype) for t in outs]})
            return out

    return Registro()


def esame_proiettore(p, feat, shapes, condizione: str) -> dict:
    """Un passaggio del proiettore reale (modulo del modello, ingresso catturato dal forward reale) con il registro degli
    operatori e con gli hook su fc1 e fc2: operatori attesi (F.operatori_attesi); uscite di fc1 e fc2 contro il calcolo in
    float64 sugli stessi fattori (ingresso arrotondato a bf16 e matrice bf16 in PBF16, float32 in PF32) più il bias; GELU
    in float32 uguale bit per bit a torch.nn.functional.gelu dell'uscita di fc1; uscita uguale a quella del passaggio senza registro."""
    import torch
    import torch.nn.functional as tF

    preso = {}
    hooks = [m.register_forward_hook(lambda mod, a, o, n=n: preso.__setitem__(n, (a[0].detach().clone(), o.detach().clone())))
             for n, m in (("fc1", p.fc1), ("fc2", p.fc2))]
    try:
        with torch.no_grad():
            ref = p(feat, shapes)
            reg = registro_operatori()
            with reg:
                out = p(feat, shapes)
    finally:
        for h in hooks:
            h.remove()
    bf16 = F.PRECISIONE_PROIETTORI[condizione] == "bf16"
    r = {"uscita_uguale_senza_registro": bool(torch.equal(out, ref)), "dtype_uscita": str(out.dtype), "matrici": {}}
    for n, m in (("fc1", p.fc1), ("fc2", p.fc2)):
        x, y = preso[n]
        xx = (x.to(torch.bfloat16) if bf16 else x).double()
        atteso = xx @ m.weight.detach().double().t() + m.bias.detach().double()
        d = (y.double() - atteso).norm() / atteso.norm()
        r["matrici"][n] = {"dtype_ingresso_modulo": str(x.dtype), "dtype_uscita": str(y.dtype),
                           "dtype_matrice": str(m.weight.dtype), "dtype_bias": str(m.bias.dtype),
                           "scarto_float64": float(d)}
    x1, y1 = preso["fc1"]
    x2, _ = preso["fc2"]
    r["gelu_float32_esatta"] = bool(x2.dtype == torch.float32 and torch.equal(x2, tF.gelu(y1)))
    token = int(x1.numel() // x1.shape[-1])
    r["operatori"] = F.operatori_attesi(reg.ops, condizione, [[token, p.fc1.in_features], [token, p.fc2.in_features]])
    r["registro"] = reg.ops
    r["ok"] = bool(r["uscita_uguale_senza_registro"] and r["dtype_uscita"] == "torch.float32" and r["gelu_float32_esatta"]
                   and r["operatori"]["ok"] and all(v["scarto_float64"] <= F.TOLLERANZA_MATMUL
                                                    and v["dtype_ingresso_modulo"] == v["dtype_uscita"] == "torch.float32"
                                                    for v in r["matrici"].values()))
    return r


def controlli_percorso_p(model, cat: dict, condizione: str) -> dict:
    """Percorso catturato da EB.percorso: encoder bf16, confine float32 esatto, norm per patch del principale e block_norm
    dei rami in float32, ingresso di fc1 float32 entro TOLLERANZA_NORM dal calcolo indipendente in float64, uscite float32,
    TF32 spento; poi esame_proiettore su ciascun proiettore con lo stesso ingresso."""
    import f1_architetture_3 as FA3
    from limite_vl.modeling import PROJECTOR_NORM_EPS

    f32 = "torch.float32"
    out = {"proiettori": {}, "tf32_durante_encoder": cat["tf32"], "post_layernorm": cat["pln"]}
    ok = (bool(cat["tf32"]) and all(t == (False, False) for t in cat["tf32"])
          and cat["pln"].get("pesi") == cat["pln"].get("uscita") == "torch.bfloat16")
    for k, p in model.projector_modules().items():
        feat, shapes = cat["pin"][k]
        enc = cat["enc"][k]
        modo, gamma, beta = FA3.modo_atteso(p)
        atteso = FA3.ingresso_atteso(feat, shapes, modo, gamma, beta, PROJECTOR_NORM_EPS)
        r = {"dtype_uscita_encoder": str(enc.dtype), "dtype_ingresso": str(feat.dtype),
             "confine_esatto": bool(feat.dtype == enc.float().dtype and (feat == enc.float()).all()),
             "dtype_fc1": str(cat["fc1"][k].dtype), "dtype_uscita": str(cat["pout"][k].dtype), "modo_norm": modo,
             "norm_per_patch": cat["norm"].get(k), "block_norm": cat["bn"].get(k),
             "scarto_fc1_float64": FA3.scarto(cat["fc1"][k], atteso)}
        norm_ok = (r["norm_per_patch"] == {"uscita_layer_norm": f32, "uscita_affine": f32} if k == "principale"
                   else r["block_norm"] == {"ingresso": f32, "uscita": f32, "pesi": f32})
        r["esame"] = esame_proiettore(p, feat, shapes, condizione)
        r["ok"] = bool(r["dtype_uscita_encoder"] == "torch.bfloat16" and r["dtype_ingresso"] == f32 and r["confine_esatto"]
                       and r["dtype_fc1"] == f32 and r["dtype_uscita"] == f32 and norm_ok
                       and r["scarto_fc1_float64"] <= F.TOLLERANZA_NORM and r["esame"]["ok"])
        ok = ok and r["ok"]
        out["proiettori"][k] = r
    out["ok"] = bool(ok and sorted(out["proiettori"]) == sorted(F.PROIETTORI))
    return out


def scarto_p(c_ref: dict, c_var: dict) -> dict:
    """Descrittivo PBF16 contro PF32 sullo stesso ingresso: L2 relativo delle uscite dei proiettori e dei logit
    dell'ultima posizione, primo token."""
    import torch

    def l2(a, b):
        a, b = a.double().flatten(), b.double().flatten()
        na = float(a.norm())
        return float((a - b).norm()) / na if na > 0 else 0.0

    t_r, t_v = torch.topk(c_ref["logit"], 2), torch.topk(c_var["logit"], 2)
    return {"proiettori": {k: l2(c_ref["pout"][k], c_var["pout"][k]) for k in c_ref["pout"]},
            "logit": l2(c_ref["logit"], c_var["logit"]),
            "primo_token": {"PF32": int(t_r.indices[0]), "PBF16": int(t_v.indices[0]),
                            "uguale": int(t_r.indices[0]) == int(t_v.indices[0]),
                            "distanza_primi_due_PF32": float(t_r.values[0] - t_r.values[1])}}


def archivio_p(cartella: Path) -> dict:
    from limite_vl import pilota1_dati as D

    out = {"cartella": str(cartella), "file": {}, "ok": True}
    for p in F.PACCHETTI:
        f = cartella / f"{p}-passo-{F.PASSO:06d}.jsonl"
        sha = provenance.sha256_file(f)
        righe = len(D.leggi_jsonl(f))
        ok = sha == F.ARCHIVIO_P_SHA256[p] and righe == F.RIGHE_PACCHETTO[p]
        out["file"][p] = {"sha256": sha, "righe": righe, "ok": ok}
        out["ok"] = out["ok"] and ok
    return out


def coppie_coordinate_p(corr: dict[str, dict[str, int]], grappoli: list[list[str]]) -> dict:
    sol = {c: [all(corr[c][i] for i in g) for g in grappoli] for c in F.CONDIZIONI_P}
    a, b = sol[F.RIF_P], sol[F.PROVA_P]
    return {"coppie": len(grappoli), "solo_PF32": sum(x and not y for x, y in zip(a, b)),
            "solo_PBF16": sum(y and not x for x, y in zip(a, b)), "entrambe": sum(x and y for x, y in zip(a, b)),
            "nessuna": sum(not x and not y for x, y in zip(a, b)), "PF32": sum(a), "PBF16": sum(b),
            "coppie_solo_PF32": [g for g, x, y in zip(grappoli, a, b) if x and not y],
            "coppie_solo_PBF16": [g for g, x, y in zip(grappoli, a, b) if y and not x]}


# ---------------------------------------------------------------- verifica (CPU)

def patch_e_lunghezze(pac: dict, archivio: Path) -> dict[str, list[dict]]:
    """Per pacchetto, nell'ordine degli ingressi: ID, patch native dell'immagine (processing.exact_patches) e uscita
    archiviata a batch 1 (token generati, EOS)."""
    from limite_vl import pilota1_dati as D
    from limite_vl.processing import exact_patches

    out = {}
    for p, (rows, images, _) in pac.items():
        arch = {q["id"]: q for q in EB.leggi_archivio(archivio, p)}
        out[p] = []
        for r in rows:
            img = D.immagine(images[r["immagine"]])
            out[p].append({"id": r["id"], "patch": int(exact_patches(img.height, img.width)),
                           "token_generati": int(arch[r["id"]]["token_generati"]), "eos": bool(arch[r["id"]]["eos"])})
    return out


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
    base = {k: Fraction(v).limit_denominator(10 ** 9) for k, v in F.PUNTEGGI_32240_BF16.items()}

    def con(**d):
        x = dict(base)
        for k, v in d.items():
            x[k] = base[k] + Fraction(v)
        return {"PF32": base, "PBF16": x}

    lat = lambda a, b, va=0.0001, vb=0.0001: {"PF32": {"ttft": a, "ampiezza": va}, "PBF16": {"ttft": b, "ampiezza": vb}}  # noqa: E731
    casi = {"uguale_e_piu_veloce": (con(), lat(0.0439, 0.0430), "PBF16"),
            "guadagno_nel_rumore": (con(), lat(0.0439, 0.04385, 0.0001, 0.0002), "PF32"),
            "limiti_esatti": (con(primario=Fraction(-3, 100), grafici=Fraction(-5, 100)), lat(0.0439, 0.0430), "PBF16"),
            "primario_oltre": (con(primario=Fraction(-301, 10000)), lat(0.0439, 0.0430), "PF32"),
            "famiglia_oltre": (con(pagine=Fraction(-501, 10000)), lat(0.0439, 0.0430), "PF32")}
    out = {n: {"scelta": F.lettura_proiettori(st, la)["scelta"], "attesa": s} for n, (st, la, s) in casi.items()}
    t = lambda a, va, b, vb: {"tutte": {"mediana_s": a, "ampiezza_s": va}, "supervisionate": {"mediana_s": b, "ampiezza_s": vb}}  # noqa: E731
    lo = F.lettura_loss({"x": True}, t(1.40, 0.01, 1.30, 0.01), {"tutte": 10, "supervisionate": 8})
    out["loss_equivalente_e_piu_veloce"] = {"scelta": lo["raccomandazione"].split(":")[0], "attesa": "supervisionate per i training successivi"}
    lo = F.lettura_loss({"x": False}, t(1.40, 0.01, 1.30, 0.01), {"tutte": 10, "supervisionate": 8})
    out["loss_non_equivalente"] = {"scelta": lo["raccomandazione"].split(":")[0], "attesa": "tutte"}
    lo = F.lettura_loss({"x": True}, t(1.40, 0.02, 1.39, 0.02), {"tutte": 10, "supervisionate": 10})
    out["loss_nessun_risparmio"] = {"scelta": lo["raccomandazione"].split(":")[0], "attesa": "indifferente"}
    lb = F.lettura_batch({2: {"uguali": 448, "esempi": 448}, 4: {"uguali": 448, "esempi": 448}, 8: {"uguali": 447, "esempi": 448}},
                         {1: 10.0, 2: 18.0, 4: 30.0, 8: 45.0})
    out["batch_8_non_equivalente"] = {"scelta": lb["batch_maggiore_equivalente"], "attesa": 4}
    for v in out.values():
        v["ok"] = v["scelta"] == v["attesa"]
    return out


def cmd_verifica(args) -> int:
    nel_job("verifica")
    import f1_architetture_punteggio as P
    from limite_vl import f1_dati
    from limite_vl import pilota1_dati as D

    t0 = time.time()
    c: dict[str, bool] = {}
    res: dict = {"formato": FORMATO["verifica"], "job_id": os.environ.get("SLURM_JOB_ID"), "nodo": platform.node(),
                 "codice": provenance.code_identity(ROOT), "criterio": F.CRITERIO}
    res["checkpoint"] = EB.controlla_checkpoint(args.checkpoint)
    c["checkpoint_registrato"] = res["checkpoint"]["ok"]
    base, info, cfg = config_p()
    res["config"] = {**info, "condizione": {"vision_precision": cfg["vision_precision"], "sha256": E.sha256_config(cfg)}}
    c.update(controlli_config_p(base, info, cfg))
    res["archivio"] = archivio_p(args.archivio)
    c["uscite_bf16_archiviate_dal_32238_registrate"] = res["archivio"]["ok"]
    keys = P.carica_chiavi(args.chiave, args.chiave_pilota)
    righe = {}
    for p in F.PACCHETTI:
        ingressi = (args.insiemi / "valutazione/sviluppo/ingressi.jsonl" if p in f1_dati.PACCHETTI_PILOTA
                    else args.dati / f1_dati.file_pacchetto(p)[0])
        righe[p] = D.ingressi_valutazione(ingressi)
        got = [r["id"] for r in righe[p]]
        arch = [r["id"] for r in EB.leggi_archivio(args.archivio, p)]
        c[f"id_uguali_a_chiave_e_archivio_{p}"] = (sorted(got) == sorted(k["id"] for k in keys[p]) == sorted(arch)
                                                    and len(set(got)) == len(got) == F.RIGHE_PACCHETTO[p])
    res["campione_riproduzione"] = E.campione_riproduzione(righe)
    c["campione_riproduzione_56_righe"] = sum(len(v) for v in res["campione_riproduzione"].values()) == 56
    c["punteggio_32240_registrato"] = provenance.sha256_file(args.punteggio_32240) == F.PUNTEGGIO_32240_SHA256
    rif = json.loads(args.punteggio_32240.read_text(encoding="utf-8"))
    c["costanti_uguali_al_file_32240"] = rif["punteggi"]["BF16"] == F.PUNTEGGI_32240_BF16
    strutt = S.struttura(keys)
    s = P.valuta_passo(EB.pacchetti_predizioni(args.archivio), keys)
    st, _ = P.stime_passo(s, keys, strutt) if P.ha_primario(s) else ({}, {})
    res["riproduzione_32240"] = {k: float(x) for k, x in st.items()}
    c["punteggio_32240_riprodotto_dalle_uscite_archiviate"] = res["riproduzione_32240"] == F.PUNTEGGI_32240_BF16
    _, info_lat = EB.ingressi_latenza(args.campione_latenza, args.dati)
    res["campione_latenza"] = info_lat
    c["campione_latenza_registrato_40_ingressi"] = info_lat["sha256"] == E.CAMPIONE_LATENZA_SHA256 and info_lat["esempi"] == 40
    # campione del batching (punto 3), scritto qui prima dei job GPU
    pac = EB.pacchetti_sviluppo(args.dati, args.insiemi)
    meta = patch_e_lunghezze(pac, args.archivio)
    camp = F.campione_batch(meta)
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    fcamp = args.out / "campione-batch.json"
    provenance.write_new_json(fcamp, {"formato": f"{F.SERIE}-campione-batch/1", "seme": F.SEME_CAMPIONE,
                                      "quote": F.QUOTE_CAMPIONE, "archivio_lunghezze": F.ARCHIVIO_P, "elenco": camp})
    per_cella: dict[str, int] = {}
    for x in camp:
        k = f"{x['pacchetto']}|{x['terzile_patch']}|{x['lunghezza']}"
        per_cella[k] = per_cella.get(k, 0) + 1
    res["campione_batch"] = {"file": str(fcamp), "sha256": provenance.sha256_file(fcamp), "esempi": len(camp),
                             "per_pacchetto": {p: sum(x["pacchetto"] == p for x in camp) for p in F.PACCHETTI},
                             "per_lunghezza": {q: sum(x["lunghezza"] == q for x in camp) for q in ("breve", "media", "lunga")},
                             "patch": {"minimo": min(x["patch"] for x in camp), "massimo": max(x["patch"] for x in camp)},
                             "per_cella": per_cella,
                             "ripetibile": F.campione_batch(meta) == camp}
    c["campione_batch_448_esempi_ripetibile"] = (len(camp) == F.ESEMPI_CAMPIONE and res["campione_batch"]["ripetibile"]
                                                and len({(x["pacchetto"], x["id"]) for x in camp}) == len(camp))
    # stato del passo 3.500 e minibatch reali (punto 2)
    ck = args.checkpoint_loss
    vl = json.loads((ck / "vl_config.json").read_text(encoding="utf-8"))
    res["loss"] = {"checkpoint": {"cartella": str(ck), "sha256": {f: provenance.sha256_file(ck / f) for f in FILE_STATO},
                                  "architettura": EB.architettura_vl(vl)}}
    c["stato_del_passo_3500_di_C3"] = (ck.as_posix().endswith(F.CHECKPOINT_LOSS)
                                       and EB.architettura_vl(vl) == F.ARCHITETTURA)
    mb = minibatch_run(args.dati, args.run, base)
    res["loss"]["minibatch"] = {s: mb["lotti"][s] for s in F.PASSI_LOSS}
    res["loss"]["passi_registrati"] = {s: {k: mb["passi"][s][k] for k in ("loss", "norma_gradiente", "secondi",
                                                                          "token_con_label", "token_totali")
                                           if k in mb["passi"][s]} for s in F.PASSI_LOSS if s in mb["passi"]}
    c["minibatch_3500_3507_uguali_a_consumati_e_passi"] = mb["ok"]
    res["scenari_letture"] = scenari_letture()
    c["letture_su_scenari_noti"] = all(x["ok"] for x in res["scenari_letture"].values())
    c["riservato_chiuso"] = not any("riservato" in p for p in F.PACCHETTI)
    res["controlli"] = c
    res["esito"] = esito(c)
    res["durata_s"] = round(time.time() - t0, 1)
    provenance.write_new_json(args.out / "verifica.json", res)
    return stampa_esito(c, res["esito"], args.out / "verifica.json")


# ---------------------------------------------------------------- collaudo (GPU)

def inizio_gpu(args, nome: str) -> tuple[dict, dict, object]:
    import torch

    nel_job(nome)
    if not torch.cuda.is_available():
        sys.exit("serve una GPU")
    res: dict = {"formato": FORMATO[nome], "job_id": os.environ.get("SLURM_JOB_ID"), "criterio": F.CRITERIO}
    identita(res)
    return res, {}, torch.device("cuda")


def cmd_collaudo(args) -> int:
    import torch

    import f1_architetture_3 as FA3
    import f1_reiniezione_rms as RR
    import pilota1_addestramento as trainer

    t0 = time.time()
    res, c, device = inizio_gpu(args, "collaudo")
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    res["checkpoint"] = EB.controlla_checkpoint(args.checkpoint)
    res["archivio"] = archivio_p(args.archivio)
    c["checkpoint_registrato"] = res["checkpoint"]["ok"]
    c["uscite_archiviate_registrate"] = res["archivio"]["ok"]
    if not all(c.values()):
        res.update(controlli=c, esito="non conforme")
        provenance.write_new_json(args.out / "collaudo.json", res)
        return stampa_esito(c, res["esito"], args.out / "collaudo.json")
    base, info, cfg = config_p()
    c.update(controlli_config_p(base, info, cfg))
    mod = carica_p(cfg, args.checkpoint, device)
    res["condizioni"] = {}
    for k, m in mod.items():
        d = dtype_pesi_p(m["model"], k)
        s = FA3.struttura_norm(m["model"])
        res["condizioni"][k] = {"info_modello": m["info"], "preparazione": m["preparazione"], "dtype_pesi": d,
                                "struttura_norm": s}
        c[f"{k}_dtype_dei_pesi_e_attenzione"] = d["ok"]
        c[f"{k}_norm_e_architettura_di_C3"] = (FA3.struttura_attesa(s, F.ARCHITETTURA[3])
                                               and m["model"].config.vision_feature_block == F.ARCHITETTURA[0]
                                               and tuple(m["model"].aux) == F.ARCHITETTURA[1]
                                               and m["model"].config.aux_reinjection == F.ARCHITETTURA[2])
    res["pesi"] = pesi_uguali_p(mod["PF32"]["model"], mod["PBF16"]["model"])
    c["pesi_uguali_matrici_pbf16_arrotondate"] = res["pesi"]["ok"]
    c["salvataggio_e_training_rifiutati_in_pbf16"] = (
        rifiuta(lambda: mod["PBF16"]["model"].save_adapter(str(args.out / "non-deve-esistere")))
        and rifiuta(lambda: mod["PBF16"]["model"].set_trainable("f1"))
        and not (args.out / "non-deve-esistere").exists())
    ingressi, info_lat = EB.ingressi_latenza(args.campione, args.dati)
    c["campione_latenza_registrato"] = info_lat["sha256"] == E.CAMPIONE_LATENZA_SHA256 and len(ingressi) == 40
    contratto = base["contratto"]
    righe, stessi, cont_ok = [], True, {k: True for k in F.CONDIZIONI_P}
    for x in ingressi:
        cat, lotti = {}, {}
        riga = {"chiave": x["chiave"], "famiglia": x["famiglia"], "condizioni": {}}
        for k in F.CONDIZIONI_P:
            m = mod[k]["model"]
            lotti[k] = EB.lotto(mod[k]["processor"], x["png"], x["domanda"], contratto, device)
            cat[k] = EB.percorso(m, lotti[k])
            cp = controlli_percorso_p(m, cat[k], k)
            rr = RR.verifica_formula(m, {kk: lotti[k][kk] for kk in CHIAVI_LOTTO})
            resid = FA3.dtype_residui(m, {kk: lotti[k][kk] for kk in CHIAVI_LOTTO})
            ok = (cp["ok"] and rr["ok"] and rr["modalita"] == "rms"
                  and resid == {d: "torch.float32" for _, d in m.aux}
                  and bool(torch.isfinite(cat[k]["logit"]).all()))
            cont_ok[k] = cont_ok[k] and ok
            if righe:  # il registro completo degli operatori solo per il primo ingresso
                for v in cp["proiettori"].values():
                    v["esame"].pop("registro", None)
            riga["condizioni"][k] = {"percorso": cp, "reiniezione": {"ok": rr["ok"], "modalita": rr["modalita"]},
                                     "residui": resid, "ok": ok}
        stessi = stessi and all(torch.equal(lotti["PF32"][kk], lotti["PBF16"][kk]) for kk in CHIAVI_LOTTO)
        riga["scarto"] = scarto_p(cat["PF32"], cat["PBF16"])
        righe.append(riga)
        del cat, lotti
    for k in F.CONDIZIONI_P:
        c[f"{k}_percorso_dtype_operatori_matrici_reiniezione_sui_40_ingressi"] = cont_ok[k]
    c["stessi_ingressi_nelle_due_condizioni"] = stessi
    with open(args.out / "percorso.jsonl", "x", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in righe)
    res["percorso_primo_ingresso"] = righe[0]
    res["scarti_matrici_float64"] = {
        k: {p: {n: max(r["condizioni"][k]["percorso"]["proiettori"][p]["esame"]["matrici"][n]["scarto_float64"] for r in righe)
                for n in F.MATRICI} for p in F.PROIETTORI} for k in F.CONDIZIONI_P}
    res["scarto_pbf16_pf32"] = {
        "proiettori_l2_mediano": {p: statistics.median(r["scarto"]["proiettori"][p] for r in righe) for p in F.PROIETTORI},
        "logit_l2_mediano": statistics.median(r["scarto"]["logit"] for r in righe),
        "logit_l2_massimo": max(r["scarto"]["logit"] for r in righe),
        "primo_token_uguale": sum(r["scarto"]["primo_token"]["uguale"] for r in righe), "ingressi": len(righe)}
    pac = EB.pacchetti_sviluppo(args.dati, args.insiemi)
    m0 = mod["PF32"]
    rip = FA3.ricarica_predizioni(m0["model"], m0["processor"], m0["cfg"], {p: (r, im) for p, (r, im, _) in pac.items()},
                                  args.archivio, F.PASSO, device)
    res["riproduzione_pf32"] = rip
    c["riproduzione_pf32_delle_56_righe_archiviate"] = rip["ok"] and rip["righe"] == 56
    m1 = mod["PBF16"]
    prova, accordo = [], 0
    for p, (r, im, _) in pac.items():
        preds = trainer.predici(m1["model"], m1["processor"], r[: F.RIGHE_CAMPIONE], im, m1["cfg"], device)
        arch = {q["id"]: q for q in EB.leggi_archivio(args.archivio, p)}
        for q in preds:
            accordo += E.stesse_uscite(q, arch[q["id"]])
            prova.append({"pacchetto": p, **q})
    res["prova_pbf16"] = {"righe": len(prova), "uguali_all_archivio": accordo, "predizioni": prova}
    c["prova_pbf16_56_righe_complete"] = len(prova) == 56
    c["checkpoint_invariato_alla_fine"] = EB.controlla_checkpoint(args.checkpoint)["adapter_sha256"] == F.ADAPTER_SHA256
    res["memoria_picco_byte"] = torch.cuda.max_memory_allocated(device)
    res["controlli"] = c
    res["esito"] = esito(c)
    res["durata_s"] = round(time.time() - t0, 1)
    provenance.write_new_json(args.out / "collaudo.json", res)
    print(f"scarto PBF16/PF32: logit L2 mediano {res['scarto_pbf16_pf32']['logit_l2_mediano']:.2e}, primo token uguale "
          f"{res['scarto_pbf16_pf32']['primo_token_uguale']}/40; prova PBF16 {accordo}/56 uguali all'archivio", flush=True)
    return stampa_esito(c, res["esito"], args.out / "collaudo.json")


def rifiuta(fn) -> bool:
    try:
        fn()
    except RuntimeError:
        return True
    return False


# ---------------------------------------------------------------- inferenza (GPU)

def cmd_inferenza(args) -> int:
    import torch

    import f1_architetture_3 as FA3
    import pilota1_addestramento as trainer
    from limite_vl import pilota1_dati as D

    t0 = time.time()
    res, c, device = inizio_gpu(args, "inferenza")
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    res["checkpoint"] = EB.controlla_checkpoint(args.checkpoint)
    res["archivio"] = archivio_p(args.archivio)
    c["checkpoint_registrato"] = res["checkpoint"]["ok"]
    c["uscite_archiviate_registrate"] = res["archivio"]["ok"]
    if not all(c.values()):
        res.update(controlli=c, esito="non conforme")
        provenance.write_new_json(args.out / "inferenza.json", res)
        return stampa_esito(c, res["esito"], args.out / "inferenza.json")
    base, info, cfg = config_p()
    c.update(controlli_config_p(base, info, cfg))
    mod = carica_p(cfg, args.checkpoint, device)
    res["condizioni"] = {k: {"info_modello": m["info"], "preparazione": m["preparazione"],
                             "dtype_pesi": dtype_pesi_p(m["model"], k)} for k, m in mod.items()}
    for k in F.CONDIZIONI_P:
        c[f"{k}_dtype_dei_pesi"] = res["condizioni"][k]["dtype_pesi"]["ok"]
        (args.out / k / "predizioni").mkdir(parents=True)
    pac = EB.pacchetti_sviluppo(args.dati, args.insiemi)
    res["pacchetti"], preds = {}, {k: {} for k in F.CONDIZIONI_P}
    with open(args.out / "valutazioni.jsonl", "x", encoding="utf-8") as reg:
        for i, (p, (rows, images, ident)) in enumerate(pac.items()):
            ordine = ruota(F.CONDIZIONI_P, i)
            res["pacchetti"][p] = {"righe": len(rows), "ordine": ordine, "identita": ident, "condizioni": {}}
            for k in ordine:
                m = mod[k]
                out, misura = trainer.predici_misurato(m["model"], m["processor"], rows, images, m["cfg"], device)
                f = args.out / k / "predizioni" / f"{p}-passo-{F.PASSO:06d}.jsonl"
                D.scrivi_predizioni(f, out)
                preds[k][p] = out
                rec = {"condizione": k, "pacchetto": p, "file": str(f), "sha256": provenance.sha256_file(f), **misura}
                reg.write(json.dumps(rec) + "\n")
                reg.flush()
                res["pacchetti"][p]["condizioni"][k] = rec
                c[f"{k}_completo_{p}"] = [q["id"] for q in out] == [r["id"] for r in rows]
                print(f"{p} {k}: {len(out)} righe in {misura['secondi']} s, senza EOS {misura['senza_eos']}", flush=True)
    m0 = mod["PF32"]
    rip = {"pacchetti": {}, "disaccordi": []}
    for p, (rows, images, _) in pac.items():
        arch = EB.leggi_archivio(args.archivio, p)
        cf = E.confronta_predizioni(preds["PF32"][p], arch)
        rip["pacchetti"][p] = {k: v for k, v in cf.items() if k != "diversi"} | {"diversi": len(cf["diversi"])}
        per_id, reg_id = {r["id"]: r for r in rows}, {q["id"]: q for q in arch}
        for i in cf["diversi"]:
            r = per_id[i]
            d = FA3.distanza_al_disaccordo(m0["model"], m0["processor"], r, images[r["immagine"]], m0["cfg"], reg_id[i], device)
            nuova = next(q for q in preds["PF32"][p] if q["id"] == i)
            rip["disaccordi"].append({"pacchetto": p, "id": i, "rigenerata": nuova, "registrata": reg_id[i],
                                      "passo_diverso": d["passo_diverso"], "distanza_primi_due": d.get("distanza_primi_due"),
                                      "candidati": d.get("candidati", [])[:5], "quasi_pareggio": d["quasi_pareggio"]})
    rip["righe"] = sum(len(preds["PF32"][p]) for p in F.PACCHETTI)
    rip["uguali"] = sum(v["uguali"] for v in rip["pacchetti"].values())
    rip["identiche"] = all(v["identiche"] for v in rip["pacchetti"].values())
    rip["disaccordi_tutti_quasi_pareggi"] = all(d["quasi_pareggio"] for d in rip["disaccordi"])
    res["pf32_contro_archivio"] = rip
    c["pf32_uguale_all_archivio_salvo_quasi_pareggi"] = (rip["righe"] == sum(F.RIGHE_PACCHETTO.values())
                                                        and all(v["comuni"] == v["righe"] == v["righe_archiviate"]
                                                                for v in rip["pacchetti"].values())
                                                        and rip["disaccordi_tutti_quasi_pareggi"])
    res["pbf16_contro_pf32"] = {p: {k: v for k, v in E.confronta_predizioni(preds["PBF16"][p], preds["PF32"][p]).items()
                                    if k not in ("diversi", "mancanti", "in_piu")} for p in F.PACCHETTI}
    c["checkpoint_invariato_alla_fine"] = EB.controlla_checkpoint(args.checkpoint)["adapter_sha256"] == F.ADAPTER_SHA256
    res["controlli"] = c
    res["esito"] = esito(c)
    res["durata_s"] = round(time.time() - t0, 1)
    provenance.write_new_json(args.out / "inferenza.json", res)
    print(f"PF32 contro l'archivio: {rip['uguali']}/{rip['righe']} uguali, disaccordi {len(rip['disaccordi'])}", flush=True)
    return stampa_esito(c, res["esito"], args.out / "inferenza.json")


# ---------------------------------------------------------------- memoria (GPU, una condizione per processo)

def cmd_memoria(args) -> int:
    import torch

    from limite_vl.processing import EOS_ID

    t0 = time.time()
    res, c, device = inizio_gpu(args, "memoria")
    provenance.refuse_existing(args.out)
    k = args.condizione
    res.update(condizione=k, metodo=F.MEMORIA_P, pid=os.getpid(), passo_slurm=os.environ.get("SLURM_STEP_ID"))
    res["checkpoint"] = EB.controlla_checkpoint(args.checkpoint)
    c["checkpoint_registrato"] = res["checkpoint"]["ok"]
    base, info, cfg = config_p()
    c.update(controlli_config_p(base, info, cfg))
    ingressi, info_lat = EB.ingressi_latenza(args.campione, args.dati)
    c["campione_latenza_registrato"] = info_lat["sha256"] == E.CAMPIONE_LATENZA_SHA256 and len(ingressi) == 40
    torch.cuda.init()
    prima = {"allocata": torch.cuda.memory_allocated(device), "riservata": torch.cuda.memory_reserved(device)}
    c["nessuna_configurazione_residente_prima"] = prima["allocata"] == 0
    torch.cuda.reset_peak_memory_stats(device)
    import pilota1_addestramento as trainer

    model, processor, minfo = trainer.modello_reale(cfg, device, adapter=args.checkpoint)
    model.eval()
    torch.cuda.synchronize(device)
    caricato = {"allocata": torch.cuda.memory_allocated(device), "riservata": torch.cuda.memory_reserved(device)}
    res["preparazione"] = prepara(model, k, device)
    torch.cuda.synchronize(device)
    libera, totale = torch.cuda.mem_get_info(device)
    dopo = {"allocata": torch.cuda.memory_allocated(device), "riservata": torch.cuda.memory_reserved(device),
            "picco_allocata_caricamento": torch.cuda.max_memory_allocated(device),
            "occupata_dispositivo": totale - libera, "totale_dispositivo": totale}
    res["dtype_pesi"] = dtype_pesi_p(model, k)
    c["dtype_dei_pesi"] = res["dtype_pesi"]["ok"]
    res["parametri_byte"] = {
        "encoder": sum(p.numel() * p.element_size() for p in model.vision.parameters()),
        "decoder": sum(p.numel() * p.element_size() for p in model.language_model.parameters()),
        "adapter": sum(v.numel() * v.element_size() for v in model.adapter_state_dict().values())}
    righe = []
    for x in ingressi:
        b = EB.lotto(processor, x["png"], x["domanda"], base["contratto"], device)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        EB.avanti(model, b)
        torch.cuda.synchronize(device)
        pre = {"picco_allocata": torch.cuda.max_memory_allocated(device),
               "picco_riservata": torch.cuda.max_memory_reserved(device)}
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            g = model.generate(b["input_ids"], attention_mask=b["attention_mask"], pixel_values=b.get("pixel_values"),
                               pixel_attention_mask=b.get("pixel_attention_mask"), spatial_shapes=b.get("spatial_shapes"),
                               max_new_tokens=F.MAX_NUOVI_TOKEN, do_sample=False, use_cache=True, pad_token_id=EOS_ID)
        torch.cuda.synchronize(device)
        gen = {"picco_allocata": torch.cuda.max_memory_allocated(device),
               "picco_riservata": torch.cuda.max_memory_reserved(device),
               "token_nuovi": int(g.shape[1] - b["input_ids"].shape[1])}
        righe.append({"chiave": x["chiave"], "famiglia": x["famiglia"], "lunghezza": int(b["input_ids"].shape[1]),
                      "patch": int(b["pixel_attention_mask"].sum()), "prefill": pre, "generazione": gen})
        del b, g
    picco = max(max(r["prefill"]["picco_allocata"], r["generazione"]["picco_allocata"]) for r in righe)
    picco_ris = max(max(r["prefill"]["picco_riservata"], r["generazione"]["picco_riservata"]) for r in righe)
    res["memoria_byte"] = {"prima_del_caricamento": prima, "dopo_il_caricamento_prima_della_preparazione": caricato,
                           "dopo_il_caricamento": dopo, "picco_inferenza_allocata": picco,
                           "picco_inferenza_riservata": picco_ris,
                           "picco_prefill_allocata": max(r["prefill"]["picco_allocata"] for r in righe),
                           "picco_generazione_allocata": max(r["generazione"]["picco_allocata"] for r in righe),
                           "incremento_picco_su_caricamento": picco - dopo["allocata"],
                           "per_famiglia_picco_allocata": {f: max(max(r["prefill"]["picco_allocata"],
                                                                      r["generazione"]["picco_allocata"])
                                                                  for r in righe if r["famiglia"] == f)
                                                           for f in sorted({r["famiglia"] for r in righe})}}
    res["memoria_gib"] = {"dopo_il_caricamento_allocata": dopo["allocata"] / GIB,
                          "dopo_il_caricamento_riservata": dopo["riservata"] / GIB,
                          "dopo_il_caricamento_occupata_dispositivo": dopo["occupata_dispositivo"] / GIB,
                          "picco_inferenza_allocata": picco / GIB, "picco_inferenza_riservata": picco_ris / GIB}
    res["ingressi"] = righe
    c["misure_complete_40"] = len(righe) == 40
    res["controlli"] = c
    res["esito"] = esito(c)
    res["durata_s"] = round(time.time() - t0, 1)
    provenance.write_new_json(args.out, res)
    g = res["memoria_gib"]
    print(f"{k}: dopo il caricamento {g['dopo_il_caricamento_allocata']:.3f} GiB, picco {g['picco_inferenza_allocata']:.3f} GiB",
          flush=True)
    return stampa_esito(c, res["esito"], args.out)


# ---------------------------------------------------------------- latenza (GPU)

def tempo_generate(model, batch: dict, nuovi: int, sync) -> float:
    import torch

    from limite_vl.processing import EOS_ID

    sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        model.generate(batch["input_ids"], attention_mask=batch["attention_mask"], pixel_values=batch.get("pixel_values"),
                       pixel_attention_mask=batch.get("pixel_attention_mask"), spatial_shapes=batch.get("spatial_shapes"),
                       max_new_tokens=nuovi, min_new_tokens=nuovi, do_sample=False, use_cache=True,
                       pad_token_id=EOS_ID, eos_token_id=EOS_ID)
    sync()
    return time.perf_counter() - t0


def feature_proiettori(model, batch: dict) -> dict:
    """Ingressi (feature float32 e griglie) dei tre proiettori catturati da un forward reale."""
    preso = {}
    hooks = [p.register_forward_pre_hook(lambda m, a, k=k: preso.__setitem__(k, (a[0].detach().clone(), a[1].detach().clone())))
             for k, p in model.projector_modules().items()]
    try:
        EB.avanti(model, batch)
    finally:
        for h in hooks:
            h.remove()
    return preso


def tempi_proiettori(model, ingresso: dict, riscaldamento: int, iterazioni: int) -> list[float]:
    """Un passaggio = principale + rami (come in _encode_groups); eventi CUDA per iterazione, millisecondi."""
    import torch

    mods = model.projector_modules()

    def passaggio():
        for k, p in mods.items():
            p(*ingresso[k])

    with torch.no_grad():
        for _ in range(riscaldamento):
            passaggio()
        torch.cuda.synchronize()
        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iterazioni)]
        for a, b in ev:
            a.record()
            passaggio()
            b.record()
        torch.cuda.synchronize()
    return [a.elapsed_time(b) for a, b in ev]


def sintesi_giri(righe: list[dict], chiave: str, famiglia_di: dict[str, str]) -> dict:
    """Come S.riassumi_latenza per una misura qualsiasi: per condizione, per giro media sugli ingressi della mediana delle
    ripetizioni; mediana dei giri e ampiezza (massimo − minimo dei giri); per famiglia mediana dei giri della media sugli
    ingressi della famiglia."""
    out = {}
    for k in sorted({r["condizione"] for r in righe}):
        rs = [r for r in righe if r["condizione"] == k]
        giri = sorted({r["giro"] for r in rs})
        ids = sorted({r["id"] for r in rs})
        med = {(g, i): statistics.median(r[chiave] for r in rs if r["giro"] == g and r["id"] == i)
               for g in giri for i in ids}
        per_giro = [statistics.fmean(med[(g, i)] for i in ids) for g in giri]
        fam = {f: statistics.median(statistics.fmean(med[(g, i)] for i in ids if famiglia_di[i] == f) for g in giri)
               for f in sorted({famiglia_di[i] for i in ids})}
        out[k] = {"giri": len(giri), "ingressi": len(ids), "per_giro": per_giro, "mediana": statistics.median(per_giro),
                  "ampiezza": max(per_giro) - min(per_giro), "per_famiglia": fam}
    return out


def cmd_latenza(args) -> int:
    import torch

    import f1_architetture_3_latenza as L3
    import f1_architetture_latenza as L22

    t_start = time.time()
    res, c, device = inizio_gpu(args, "latenza")
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    met = F.LATENZA_P
    res["metodo"] = met
    res["checkpoint"] = EB.controlla_checkpoint(args.checkpoint)
    c["checkpoint_registrato"] = res["checkpoint"]["ok"]
    base, info, cfg = config_p()
    c.update(controlli_config_p(base, info, cfg))
    ingressi, info_ing = EB.ingressi_latenza(args.campione, args.dati)
    res["ingressi"] = {**info_ing, "elenco": [{k: x[k] for k in ("chiave", "strato", "famiglia", "griglia")} for x in ingressi]}
    c["campione_registrato_40_ingressi"] = info_ing["sha256"] == E.CAMPIONE_LATENZA_SHA256 and len(ingressi) == 40
    mod = carica_p(cfg, args.checkpoint, device)
    contratto = base["contratto"]
    res["condizioni"] = {}
    for k, m in mod.items():
        x0 = ingressi[0]
        par = L22.parametri_visivi_attivi(m["model"], EB.lotto(m["processor"], x0["png"], x0["domanda"], contratto, device),
                                          F.ARCHITETTURA[0])
        res["condizioni"][k] = {"preparazione": m["preparazione"], "dtype_pesi": dtype_pesi_p(m["model"], k),
                                "parametri_visivi_attivi": par["totale"]}
        c[f"{k}_dtype_dei_pesi"] = res["condizioni"][k]["dtype_pesi"]["ok"]
    res["memoria_dopo_il_caricamento_byte_due_condizioni"] = torch.cuda.memory_allocated(device)

    def sync():
        torch.cuda.synchronize(device)

    fam = {x["chiave"]: x["famiglia"] for x in ingressi}
    gen = {k: [{"chiave": x["chiave"], **L22.controllo_generate(m["model"], m["processor"], x, contratto, device)}
               for x in ingressi] for k, m in mod.items()}
    res["primo_token"] = {k: {"uguali": sum(g["uguale"] for g in rs), "ingressi": len(rs),
                              "disaccordi": [g for g in rs if not g["uguale"]]} for k, rs in gen.items()}
    c["primo_token_uguale_a_generate_salvo_quasi_pareggi"] = all(
        g["uguale"] or g["distanza_primi_due"] <= F.QUASI_PAREGGIO for rs in gen.values() for g in rs)
    tok_gen = {(k, g["chiave"]): g["generate"] for k, rs in gen.items() for g in rs}
    for k in F.CONDIZIONI_P:
        for x in ingressi:
            for _ in range(met["riscaldamento"]):
                L3.misura_una(mod[k]["model"], mod[k]["processor"], x, contratto, device, sync)
    righe = []
    with open(args.out / "misure.jsonl", "x", encoding="utf-8") as fh:
        for g in range(met["giri"]):
            for k in ruota(F.CONDIZIONI_P, g):
                m = mod[k]
                for x in ingressi:
                    for r in range(met["ripetizioni"]):
                        mi = L3.misura_una(m["model"], m["processor"], x, contratto, device, sync)
                        mi["token_generate"] = tok_gen[(k, x["chiave"])]
                        mi["uguale_a_generate"] = mi["token"] == mi["token_generate"]
                        row = {"variante": k, "condizione": k, "giro": g, "id": x["chiave"], "famiglia": x["famiglia"],
                               "ripetizione": r, **mi}
                        righe.append(row)
                        fh.write(json.dumps(row) + "\n")
            print(f"giro {g + 1}/{met['giri']} della TTFT concluso", flush=True)
    diversi = [r for r in righe if not r["uguale_a_generate"]]
    res["token_cronometrati"] = {k: {"misure": sum(r["condizione"] == k for r in righe),
                                     "uguali_a_generate": sum(r["condizione"] == k and r["uguale_a_generate"] for r in righe),
                                     "diversi": [{q: r[q] for q in ("giro", "id", "ripetizione", "token", "token_generate",
                                                                    "secondo", "distanza_primi_due")}
                                                 for r in diversi if r["condizione"] == k]} for k in F.CONDIZIONI_P}
    c["token_cronometrato_uguale_a_generate_salvo_quasi_pareggi"] = all(
        r["distanza_primi_due"] <= F.QUASI_PAREGGIO and r["secondo"] == r["token_generate"] for r in diversi)
    c["argmax_cronometrato_fra_i_massimi_dei_logit"] = all(r["argmax_fra_i_massimi"] for r in righe)
    res["pareggi_esatti"] = {k: sorted({r["id"] for r in righe if r["condizione"] == k and r["pareggio_esatto"]})
                             for k in F.CONDIZIONI_P}
    res["sintesi"] = S.riassumi_latenza(righe, fam)
    c["misure_ttft_complete"] = len(righe) == 2 * met["giri"] * len(ingressi) * met["ripetizioni"]
    # TPOT: generate() con 1 e con 32 token nuovi (EOS soppresso), sincronizzati
    tp = met["tpot"]
    lotti = {k: {x["chiave"]: EB.lotto(mod[k]["processor"], x["png"], x["domanda"], contratto, device) for x in ingressi}
             for k in F.CONDIZIONI_P}
    for k in F.CONDIZIONI_P:  # riscaldamento
        tempo_generate(mod[k]["model"], lotti[k][ingressi[0]["chiave"]], F.MAX_NUOVI_TOKEN, sync)
    tpot = []
    with open(args.out / "tpot.jsonl", "x", encoding="utf-8") as fh:
        for g in range(tp["giri"]):
            for k in ruota(F.CONDIZIONI_P, g):
                for x in ingressi:
                    for r in range(tp["ripetizioni"]):
                        t1 = tempo_generate(mod[k]["model"], lotti[k][x["chiave"]], 1, sync)
                        t32 = tempo_generate(mod[k]["model"], lotti[k][x["chiave"]], F.MAX_NUOVI_TOKEN, sync)
                        row = {"condizione": k, "giro": g, "id": x["chiave"], "famiglia": x["famiglia"], "ripetizione": r,
                               "t1_s": t1, "t32_s": t32, "tpot_s": (t32 - t1) / (F.MAX_NUOVI_TOKEN - 1)}
                        tpot.append(row)
                        fh.write(json.dumps(row) + "\n")
    res["tpot"] = sintesi_giri(tpot, "tpot_s", fam)
    c["misure_tpot_complete"] = len(tpot) == 2 * tp["giri"] * len(ingressi) * tp["ripetizioni"]
    # soli proiettori: stesse feature per le due condizioni
    pr = met["proiettori"]
    feat = {x["chiave"]: feature_proiettori(mod["PF32"]["model"], lotti["PF32"][x["chiave"]]) for x in ingressi}
    proj = []
    with open(args.out / "proiettori.jsonl", "x", encoding="utf-8") as fh:
        for g in range(pr["giri"]):
            for i, x in enumerate(ingressi):
                for k in ruota(F.CONDIZIONI_P, g + i):
                    t = tempi_proiettori(mod[k]["model"], feat[x["chiave"]], pr["riscaldamento"], pr["iterazioni"])
                    row = {"condizione": k, "giro": g, "id": x["chiave"], "famiglia": x["famiglia"], "tempi_ms": t,
                           "mediana_s": statistics.median(t) / 1000}
                    proj.append(row)
                    fh.write(json.dumps(row) + "\n")
    res["proiettori"] = sintesi_giri([{**r, "proiettori_s": r["mediana_s"]} for r in proj], "proiettori_s", fam)
    c["misure_proiettori_complete"] = len(proj) == 2 * pr["giri"] * len(ingressi)
    del feat
    # descrittivo: encoder e proiettori
    enc = []
    for i, x in enumerate(ingressi):
        for k in ruota(F.CONDIZIONI_P, i):
            tempi = [EB.tempo_encoder(mod[k]["model"], lotti[k][x["chiave"]], sync) for _ in range(5)]
            enc.append({"condizione": k, "id": x["chiave"], "famiglia": x["famiglia"], "tempi_s": tempi,
                        "mediana_s": statistics.median(tempi)})
    with open(args.out / "encoder.jsonl", "x", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in enc)
    res["encoder_e_proiettori"] = {k: statistics.fmean(r["mediana_s"] for r in enc if r["condizione"] == k)
                                   for k in F.CONDIZIONI_P}
    c["checkpoint_invariato_alla_fine"] = EB.controlla_checkpoint(args.checkpoint)["adapter_sha256"] == F.ADAPTER_SHA256
    res["controlli"] = c
    res["esito"] = esito(c)
    res["durata_s"] = round(time.time() - t_start, 1)
    provenance.write_new_json(args.out / "latenza.json", res)
    for k in F.CONDIZIONI_P:
        s = res["sintesi"][k]
        print(f"{k}: TTFT {s['ttft_s']['mediana'] * 1000:.3f} ms (ampiezza {s['ttft_s']['ampiezza'] * 1000:.3f}), TPOT "
              f"{res['tpot'][k]['mediana'] * 1000:.3f} ms, proiettori {res['proiettori'][k]['mediana'] * 1000:.3f} ms",
              flush=True)
    return stampa_esito(c, res["esito"], args.out / "latenza.json")


# ---------------------------------------------------------------- loss sulle posizioni supervisionate (GPU)

def distanze_relative(serie: dict[str, list], norma) -> dict:
    """serie[percorso] = elenco di valori (tensori o float) delle ripetizioni; distanze relative al riferimento (norma):
    massimo entro lo stesso percorso e massimo fra i due percorsi."""
    import itertools

    def dist(a, b):
        if isinstance(a, float):
            return abs(a - b)
        return float((a.double() - b.double()).norm())

    entro = [dist(a, b) for p in F.PERCORSI_LOSS for a, b in itertools.combinations(serie[p], 2)]
    fra = [dist(a, b) for a in serie["tutte"] for b in serie["supervisionate"]]
    n = norma if norma > 0 else 1.0
    return {"entro": max(entro) / n, "fra": max(fra) / n, "norma": norma, "uguali_bit_per_bit": max(fra) == 0.0}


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
    base, info = EB.config_base()
    c["config_di_training_di_C3_registrata"] = (info["sha256"] == F.CONFIG_SHA256 and base["vision_precision"] == "fp32")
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
    opt, sched, groups = trainer.costruisci_ottimizzatore(base, trainable, F.PASSI_TOTALI_RUN, device)
    stato = torch.load(ck / "stato.pt", map_location=device, weights_only=True)
    opt.load_state_dict(stato["ottimizzatore"])
    sched.load_state_dict(stato["schedule"])
    c["stato_al_passo_3500"] = int(stato["passo"]) == F.PASSO_STATO_LOSS
    del stato
    model.train()
    model.vision.eval()
    theta0 = [p.detach().clone() for p in params]
    opt0 = copy.deepcopy(opt.state_dict())
    lr0 = trainer.lr_per_tensore(opt, trainable)

    def ripristina():
        with torch.no_grad():
            for p, t in zip(params, theta0):
                p.copy_(t)
        opt.load_state_dict(copy.deepcopy(opt0))
        opt.zero_grad(set_to_none=True)

    lotti = {}
    for s in F.PASSI_LOSS:
        ex = [D.esempio(processor, pngs[n], by_name[n]["domanda"], by_name[n]["risposta"], base["contratto"])
              for n in mb["lotti"][s]]
        lotti[s] = {k: v.to(device) for k, v in trainer.collate(ex).items() if torch.is_tensor(v)}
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
    tol = F.TOLLERANZE_LOSS
    base, info = EB.config_base()
    c["config_di_training_di_C3_registrata"] = (info["sha256"] == F.CONFIG_SHA256 and base["vision_precision"] == "fp32")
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
        mb["lotti"][s] == ver["loss"]["minibatch"][str(s)] for s in F.PASSI_EQUIVALENZA)
    if not all(c.values()):
        res.update(controlli=c, esito="non conforme")
        provenance.write_new_json(args.out / "diagnosi.json", res)
        return stampa_esito(c, res["esito"], args.out / "diagnosi.json")
    by_name = {s["scena"]: s for s in mb["scene"]}
    servono = [by_name[n] for s in F.PASSI_EQUIVALENZA for n in mb["lotti"][s]]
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
    lotti = {}
    for s in F.PASSI_EQUIVALENZA:
        ex = [D.esempio(processor, pngs[n], by_name[n]["domanda"], by_name[n]["risposta"], base["contratto"])
              for n in mb["lotti"][s]]
        lotti[s] = {k: v.to(device) for k, v in trainer.collate(ex).items() if torch.is_tensor(v)}
    del pngs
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


# ---------------------------------------------------------------- punteggio del punto 1 (CPU)

def cmd_punteggio(args) -> int:
    import numpy as np

    import f1_architetture_punteggio as P
    import f1_continuazione_punteggio as fcp

    t0 = time.time()
    keys = P.carica_chiavi(args.chiave, args.chiave_pilota)
    strutt = S.struttura(keys)
    inf = json.loads((args.inferenza / "inferenza.json").read_text(encoding="utf-8"))
    lat = json.loads((args.costi / "latenza" / "latenza.json").read_text(encoding="utf-8"))
    mem = {k: json.loads((args.costi / f"memoria-{k}.json").read_text(encoding="utf-8")) for k in F.CONDIZIONI_P}
    col = json.loads((args.collaudo / "collaudo.json").read_text(encoding="utf-8"))
    dirs = {k: args.inferenza / k / "predizioni" for k in F.CONDIZIONI_P}
    res: dict = {"formato": FORMATO["punteggio"], "job_id": os.environ.get("SLURM_JOB_ID"),
                 "codice": provenance.code_identity(ROOT), "criterio": F.CRITERIO["proiettori"],
                 "file": {"inferenza": inf.get("job_id"), "latenza": lat.get("job_id"), "collaudo": col.get("job_id"),
                          "memoria": {k: [m.get("job_id"), m.get("pid")] for k, m in mem.items()}}}
    c = {"collaudo_conforme": col.get("esito") == "conforme", "inferenza_conforme": inf.get("esito") == "conforme",
         "latenza_conforme": lat.get("esito") == "conforme",
         "adapter_registrato": all(x["checkpoint"]["adapter_sha256"] == F.ADAPTER_SHA256
                                   for x in (inf, lat, col, *mem.values()))}
    for k in F.CONDIZIONI_P:
        c[f"memoria_{k}_conforme"] = mem[k].get("esito") == "conforme" and mem[k].get("condizione") == k
        for p in F.PACCHETTI:
            rec = inf["pacchetti"][p]["condizioni"][k]
            f = dirs[k] / f"{p}-passo-{F.PASSO:06d}.jsonl"
            c[f"predizioni_{k}_{p}_registrate"] = f.exists() and provenance.sha256_file(f) == rec["sha256"]
    uu = {(lat.get("gpu") or {}).get("uuid")} | {(m.get("gpu") or {}).get("uuid") for m in mem.values()}
    c["latenza_e_memoria_sulla_stessa_gpu"] = len(uu) == 1 and None not in uu
    c["memoria_un_processo_per_condizione"] = (mem["PF32"].get("job_id") == mem["PBF16"].get("job_id")
                                               and (mem["PF32"].get("passo_slurm"), mem["PF32"].get("pid"))
                                               != (mem["PBF16"].get("passo_slurm"), mem["PBF16"].get("pid")))
    val = {k: P.valuta_passo(EB.pacchetti_predizioni(dirs[k]), keys) for k in F.CONDIZIONI_P}
    for k, s in val.items():
        c[f"primario_completo_{k}"] = P.ha_primario(s)
        c[f"descrittivi_completi_{k}"] = "f1-sviluppo" in s and "elenco-sviluppo" in s and not s["incompleti"]
    if not all(c.values()):
        res.update(controlli=c, validi=False, lettura={"esito": "nessuna lettura: controlli non conformi",
                                                       "falliti": sorted(k for k, v in c.items() if not v)})
        return scrivi(args.out, res, None, tabella_p)
    stime, cont = {}, {}
    for k, s in val.items():
        stime[k], cont[k] = P.stime_passo(s, keys, strutt)
    rip = inf["pf32_contro_archivio"]
    res["riferimento"] = {"identico_all_archivio_32238": rip["identiche"], "uguali": rip["uguali"], "righe": rip["righe"],
                          "disaccordi": len(rip["disaccordi"]),
                          "punteggi_uguali_al_32240_bf16": {k: float(x) for k, x in stime["PF32"].items()}
                          == F.PUNTEGGI_32240_BF16}
    rep, comp = S3.bootstrap_componenti(cont)
    confronto = ((F.PROVA_P, F.RIF_P),)
    chiave = f"{F.PROVA_P}-{F.RIF_P}"
    res["punteggi"] = {k: {q: float(x) for q, x in stime[k].items()} for k in F.CONDIZIONI_P}
    res["ic95_condizioni"] = {k: {q: [float(y) for y in np.percentile(rep[k][q], [2.5, 97.5])] for q in S.PUNTEGGI}
                              for k in F.CONDIZIONI_P}
    res["differenze"] = S.differenze(stime, rep, confronti=confronto)
    res["componenti"] = {n: {k: [cont[k][n]["totale_c"], cont[k][n]["totale_n"]] for k in F.CONDIZIONI_P} for n in strutt}
    res["differenze_componenti"] = S3.differenze_componenti(cont, comp, confronto)
    st_stile = {k: S3.per_stile(S3.tassi_esatti(cont[k])) for k in F.CONDIZIONI_P}
    rep_stile = {k: S3.per_stile(comp[k]) for k in F.CONDIZIONI_P}
    res["per_stile"] = {k: {q: float(x) for q, x in st_stile[k].items()} for k in F.CONDIZIONI_P}
    res["differenze_per_stile"] = S3.differenze_stile(st_stile, rep_stile, confronto)
    cor = {k: EB.esiti_per_id(val[k], keys) for k in F.CONDIZIONI_P}
    res["coordinate"] = coppie_coordinate_p({k: cor[k]["pilota-sviluppo"] for k in F.CONDIZIONI_P},
                                            strutt[S3.COORDINATE]["grappoli"])
    res["supplemento"] = {k: EB.supplemento(val[k], keys) for k in F.CONDIZIONI_P}
    cambi = {}
    for p in sorted(cor["PF32"]):
        comp_id = {kk["id"]: kk.get("compito") for kk in keys[p]}
        per: dict = {}
        for i, a in cor["PF32"][p].items():
            b = cor["PBF16"][p][i]
            r = per.setdefault(comp_id.get(i) or "-", {"solo_PF32": 0, "solo_PBF16": 0, "entrambe": 0, "nessuna": 0, "n": 0})
            r["n"] += 1
            r["solo_PF32" if a and not b else "solo_PBF16" if b and not a else "entrambe" if a else "nessuna"] += 1
        cambi[p] = per
    res["cambi_di_esito"] = cambi
    res["descrittivi"] = {k: {"f1-sviluppo": {q: val[k]["f1-sviluppo"][q] for q in ("media_compiti", "per_famiglia")},
                              "elenco": fcp.pubblico(val[k]["elenco-sviluppo"])} for k in F.CONDIZIONI_P}
    res["uscite_pbf16_uguali_a_pf32"] = inf["pbf16_contro_pf32"]
    sint = lat["sintesi"]
    res["latenza"] = {k: {"ttft_s": sint[k]["ttft_s"]["mediana"], "ttft_ampiezza_s": sint[k]["ttft_s"]["ampiezza"],
                          "ttft_per_giro_s": sint[k]["ttft_s"]["per_giro"], "prefill_s": sint[k]["prefill_s"]["mediana"],
                          "prefill_ampiezza_s": sint[k]["prefill_s"]["ampiezza"],
                          "ttft_per_famiglia_s": sint[k]["ttft_s"]["per_famiglia"],
                          "tpot_s": lat["tpot"][k]["mediana"], "tpot_ampiezza_s": lat["tpot"][k]["ampiezza"],
                          "proiettori_s": lat["proiettori"][k]["mediana"],
                          "proiettori_ampiezza_s": lat["proiettori"][k]["ampiezza"],
                          "proiettori_per_famiglia_s": lat["proiettori"][k]["per_famiglia"],
                          "encoder_e_proiettori_s": lat["encoder_e_proiettori"][k]} for k in F.CONDIZIONI_P}
    d_ms = lambda q: (res["latenza"]["PF32"][q] - res["latenza"]["PBF16"][q]) * 1000  # noqa: E731
    res["latenza"]["PF32_meno_PBF16_ms"] = {q: d_ms(q) for q in ("ttft_s", "prefill_s", "tpot_s", "proiettori_s",
                                                                  "encoder_e_proiettori_s")}
    res["latenza"]["PF32_meno_PBF16_ms"]["ttft_per_famiglia"] = {
        f: (sint["PF32"]["ttft_s"]["per_famiglia"][f] - sint["PBF16"]["ttft_s"]["per_famiglia"][f]) * 1000
        for f in sint["PF32"]["ttft_s"]["per_famiglia"]}
    res["latenza"]["quota_del_risparmio_dei_proiettori_nella_ttft"] = (
        d_ms("ttft_s") / d_ms("proiettori_s") if d_ms("proiettori_s") else None)
    res["latenza"]["pareggi_esatti"] = lat["pareggi_esatti"]
    res["memoria"] = {k: {**mem[k]["memoria_gib"], "parametri_byte": mem[k]["parametri_byte"]} for k in F.CONDIZIONI_P}
    res["memoria"]["PF32_meno_PBF16_gib"] = {q: mem["PF32"]["memoria_gib"][q] - mem["PBF16"]["memoria_gib"][q]
                                             for q in mem["PF32"]["memoria_gib"]}
    res["tempo_generazione_s"] = {k: {p: inf["pacchetti"][p]["condizioni"][k]["secondi"] for p in F.PACCHETTI}
                                  for k in F.CONDIZIONI_P}
    lt = {k: {"ttft": sint[k]["ttft_s"]["mediana"], "ampiezza": sint[k]["ttft_s"]["ampiezza"]} for k in F.CONDIZIONI_P}
    res["lettura"] = F.lettura_proiettori(stime, lt)
    res["differenze_con_ic95_lontano_da_zero"] = sorted(
        [q for q, v in res["differenze"][chiave].items() if v["ic95"][0] > 0 or v["ic95"][1] < 0]
        + [n for n, v in res["differenze_componenti"][chiave].items() if v["ic95"][0] > 0 or v["ic95"][1] < 0])
    res["controlli"], res["validi"] = c, all(c.values())
    per_id = []
    for p in ("pilota-sviluppo", "lettere-sviluppo", "mm-sviluppo", "mm-sviluppo-stile-nuovo", "supplemento-32090",
              "f1-sviluppo"):
        for kk in keys[p]:
            per_id.append({"pacchetto": p, "id": kk["id"], "compito": kk.get("compito"),
                           **{k: cor[k][p][kk["id"]] for k in F.CONDIZIONI_P}})
    res["durata_s"] = round(time.time() - t0, 1)
    return scrivi(args.out, res, per_id, tabella_p)


def scrivi(out: Path, res: dict, per_id: list[dict] | None, tabella) -> int:
    provenance.refuse_existing(out)
    out.mkdir(parents=True)
    if per_id:
        with open(out / "per_id.jsonl", "x", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in per_id)
    provenance.write_new_json(out / "punteggi.json", res)
    t = tabella(res)
    (out / "TABELLA.md").write_text(t, encoding="utf-8")
    print(t, flush=True)
    return 0 if res.get("validi") else 1


def tabella_p(res: dict) -> str:
    if not res.get("validi"):
        return "Punteggio non valido: " + ", ".join(res.get("lettura", {}).get("falliti", [])) + "\n"
    pt = lambda x: f"{100 * x:.2f}"  # noqa: E731
    d = res["differenze"][f"{F.PROVA_P}-{F.RIF_P}"]
    r = ["| Misura | PF32 | PBF16 | PBF16 − PF32 [IC95] |", "| --- | --- | --- | --- |"]
    for q in ("primario",) + S.FAMIGLIE + ("sensibilita_esposizioni",):
        r.append(f"| {q} | {pt(res['punteggi']['PF32'][q])} | {pt(res['punteggi']['PBF16'][q])} | "
                 f"{100 * d[q]['differenza']:+.2f} [{100 * d[q]['ic95'][0]:+.2f}; {100 * d[q]['ic95'][1]:+.2f}] |")
    for n, v in res["differenze_componenti"][f"{F.PROVA_P}-{F.RIF_P}"].items():
        a, b = v[F.RIF_P], v[F.PROVA_P]
        r.append(f"| {n} | {a[0]}/{a[1]} | {b[0]}/{b[1]} | {100 * v['differenza']:+.2f} "
                 f"[{100 * v['ic95'][0]:+.2f}; {100 * v['ic95'][1]:+.2f}] |")
    co = res["coordinate"]
    r.append(f"\nCoordinate: PF32 {co['PF32']}/150, PBF16 {co['PBF16']}/150; solo PF32 {co['solo_PF32']}, solo PBF16 "
             f"{co['solo_PBF16']}.")
    la, me = res["latenza"], res["memoria"]
    r.append("\n| Costo | PF32 | PBF16 | PF32 − PBF16 |\n| --- | --- | --- | --- |")
    for q, nome in (("ttft_s", "TTFT (ms)"), ("prefill_s", "prefill (ms)"), ("tpot_s", "TPOT (ms)"),
                    ("proiettori_s", "soli proiettori (ms)"), ("encoder_e_proiettori_s", "encoder e proiettori (ms)")):
        r.append(f"| {nome} | {la['PF32'][q] * 1000:.3f} | {la['PBF16'][q] * 1000:.3f} | "
                 f"{la['PF32_meno_PBF16_ms'][q]:+.3f} |")
    for q in ("dopo_il_caricamento_allocata", "picco_inferenza_allocata", "picco_inferenza_riservata"):
        r.append(f"| {q} (GiB) | {me['PF32'][q]:.3f} | {me['PBF16'][q]:.3f} | {me['PF32_meno_PBF16_gib'][q]:+.3f} |")
    r.append(f"\nVariabilità della TTFT: PF32 {la['PF32']['ttft_ampiezza_s'] * 1000:.3f} ms, PBF16 "
             f"{la['PBF16']['ttft_ampiezza_s'] * 1000:.3f} ms.\nLettura registrata: {res['lettura']['motivo']}.")
    return "\n".join(r) + "\n"


# ---------------------------------------------------------------- batching (GPU)

def cmd_batch(args) -> int:
    import torch

    import f1_architetture_3 as FA3
    from limite_vl import pilota1_dati as D
    from limite_vl.generation import generate_all

    t0 = time.time()
    res, c, device = inizio_gpu(args, "batch")
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    ver = json.loads((args.verifica / "verifica.json").read_text(encoding="utf-8"))
    pun = json.loads((args.punteggio / "punteggi.json").read_text(encoding="utf-8"))
    fcamp = args.verifica / "campione-batch.json"
    c["verifica_conforme_e_campione_registrato"] = (ver.get("esito") == "conforme"
                                                   and provenance.sha256_file(fcamp) == ver["campione_batch"]["sha256"])
    scelta = (pun.get("lettura") or {}).get("scelta")
    c["configurazione_scelta_dal_punto_1"] = bool(pun.get("validi")) and scelta in F.CONDIZIONI_P
    res["checkpoint"] = EB.controlla_checkpoint(args.checkpoint)
    c["checkpoint_registrato"] = res["checkpoint"]["ok"]
    if not all(c.values()):
        res.update(controlli=c, esito="non conforme")
        provenance.write_new_json(args.out / "batch.json", res)
        return stampa_esito(c, res["esito"], args.out / "batch.json")
    res["configurazione"] = {"condizione": scelta, "proiettori": F.PRECISIONE_PROIETTORI[scelta], "encoder": "bf16",
                             "punteggio_job": pun.get("job_id")}
    base, info, cfg = config_p()
    c.update(controlli_config_p(base, info, cfg))
    m = carica_p(cfg, args.checkpoint, device, condizioni=(scelta,))[scelta]
    model, processor = m["model"], m["processor"]
    res["dtype_pesi"] = dtype_pesi_p(model, scelta)
    c["dtype_dei_pesi"] = res["dtype_pesi"]["ok"]
    camp = json.loads(fcamp.read_text(encoding="utf-8"))["elenco"]
    pac = EB.pacchetti_sviluppo(args.dati, args.insiemi)
    righe, esempi = [], []
    for x in camp:
        rows, images, _ = pac[x["pacchetto"]]
        r = next(rr for rr in rows if rr["id"] == x["id"])
        righe.append({**x, "riga": r, "png": images[r["immagine"]]})
        esempi.append(D.esempio(processor, images[r["immagine"]], r["domanda"], None, cfg["contratto"]))
    res["campione"] = {"esempi": len(esempi), "sha256": ver["campione_batch"]["sha256"],
                       "lunghezze_prompt": {"minimo": min(len(e) for e in esempi), "massimo": max(len(e) for e in esempi)}}
    tok = processor.tokenizer

    def genera(b: int, ex: list) -> list[dict]:
        out = generate_all(model, tok, ex, F.MAX_NUOVI_TOKEN, batch_size=b, device=device)
        return [{"testo": o["text"], "eos": bool(o["eos"]), "token_generati": int(o["new_tokens"])} for o in out]

    for b in F.BATCH:  # riscaldamento
        genera(b, esempi[: F.RISCALDAMENTO_BATCH])
    torch.cuda.synchronize(device)
    misure, uscite = [], {}
    for g in range(F.PASSAGGI_BATCH):
        for b in ruota(F.BATCH, g):
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            ta = time.perf_counter()
            out = genera(b, esempi)
            torch.cuda.synchronize(device)
            tb = time.perf_counter()
            misure.append({"passaggio": g, "batch": b, "secondi": tb - ta, "esempi_al_secondo": len(esempi) / (tb - ta),
                           "picco_allocata": torch.cuda.max_memory_allocated(device),
                           "picco_riservata": torch.cuda.max_memory_reserved(device),
                           "token_generati": sum(o["token_generati"] for o in out)})
            uscite.setdefault(b, []).append(out)
            print(f"passaggio {g}, batch {b}: {misure[-1]['esempi_al_secondo']:.2f} esempi/s, picco "
                  f"{misure[-1]['picco_allocata'] / GIB:.3f} GiB", flush=True)
    with open(args.out / "misure.jsonl", "x", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in misure)
    (args.out / "predizioni").mkdir()
    for b in F.BATCH:  # uscite del primo passaggio, una riga per (pacchetto, ID) nell'ordine del campione
        with open(args.out / "predizioni" / f"batch-{b}.jsonl", "x", encoding="utf-8") as fh:
            fh.writelines(json.dumps({"pacchetto": x["pacchetto"], "id": x["id"], **o}, ensure_ascii=False) + "\n"
                          for x, o in zip(righe, uscite[b][0]))
    res["throughput"] = {b: {"esempi_al_secondo_mediana": statistics.median(r["esempi_al_secondo"] for r in misure
                                                                            if r["batch"] == b),
                             "esempi_al_secondo_per_passaggio": [r["esempi_al_secondo"] for r in misure if r["batch"] == b],
                             "picco_allocata_gib": max(r["picco_allocata"] for r in misure if r["batch"] == b) / GIB,
                             "picco_riservata_gib": max(r["picco_riservata"] for r in misure if r["batch"] == b) / GIB}
                         for b in F.BATCH}
    res["ripetibilita_fra_passaggi"] = {b: all(all(E.stesse_uscite(x, y) for x, y in zip(uscite[b][0], o))
                                               for o in uscite[b][1:]) for b in F.BATCH}
    rif = uscite[1][0]
    conc, divergenze = {}, []
    for b in F.BATCH:
        if b == 1:
            continue
        per_pac: dict = {}
        for x, a, o in zip(righe, rif, uscite[b][0]):
            q = per_pac.setdefault(x["pacchetto"], {"uguali": 0, "esempi": 0, "testo": 0, "eos": 0, "lunghezza": 0})
            q["esempi"] += 1
            q["uguali"] += E.stesse_uscite(a, o)
            q["testo"] += a["testo"] == o["testo"]
            q["eos"] += a["eos"] == o["eos"]
            q["lunghezza"] += a["token_generati"] == o["token_generati"]
            if not E.stesse_uscite(a, o):
                d = FA3.distanza_al_disaccordo(model, processor, x["riga"], x["png"], cfg,
                                               {"testo": o["testo"], "eos": o["eos"], "token_generati": o["token_generati"]},
                                               device)
                divergenze.append({"batch": b, "pacchetto": x["pacchetto"], "id": x["id"], "batch_1": a, "batch_b": o,
                                   "primo_token_diverso": d["passo_diverso"],
                                   "distanza_primi_due_a_batch_1": d.get("distanza_primi_due"),
                                   "candidati": d.get("candidati", [])[:5],
                                   "quasi_pareggio": d["quasi_pareggio"]})
        tot = {q: sum(v[q] for v in per_pac.values()) for q in ("uguali", "esempi", "testo", "eos", "lunghezza")}
        conc[b] = {**tot, "per_pacchetto": per_pac}
    res["concordanza_con_batch_1"] = conc
    res["divergenze"] = divergenze
    res["lettura"] = F.lettura_batch(conc, {b: res["throughput"][b]["esempi_al_secondo_mediana"] for b in F.BATCH})
    c["misure_complete"] = len(misure) == F.PASSAGGI_BATCH * len(F.BATCH)
    c["checkpoint_invariato_alla_fine"] = EB.controlla_checkpoint(args.checkpoint)["adapter_sha256"] == F.ADAPTER_SHA256
    res["controlli"] = c
    res["esito"] = esito(c)
    res["durata_s"] = round(time.time() - t0, 1)
    provenance.write_new_json(args.out / "batch.json", res)
    print(res["lettura"]["raccomandazione"], flush=True)
    return stampa_esito(c, res["esito"], args.out / "batch.json")


# ---------------------------------------------------------------- sintesi (CPU)

def cmd_sintesi(args) -> int:
    import f1_architetture_punteggio as P
    from limite_vl import pilota1_dati as D

    t0 = time.time()
    keys = P.carica_chiavi(args.chiave, args.chiave_pilota)
    strutt = S.struttura(keys)
    pun = json.loads((args.punteggio / "punteggi.json").read_text(encoding="utf-8"))
    bat = json.loads((args.batch / "batch.json").read_text(encoding="utf-8"))
    fl = args.loss / "loss.json"  # il job della loss è in afterany: può mancare
    los = json.loads(fl.read_text(encoding="utf-8")) if fl.exists() else {"esito": "assente", "file": str(fl)}
    inf = json.loads((args.inferenza / "inferenza.json").read_text(encoding="utf-8"))
    res: dict = {"formato": FORMATO["sintesi"], "job_id": os.environ.get("SLURM_JOB_ID"),
                 "codice": provenance.code_identity(ROOT),
                 "file": {"punteggio": pun.get("job_id"), "batch": bat.get("job_id"), "loss": los.get("job_id"),
                          "inferenza": inf.get("job_id")}}
    c = {"punteggio_valido": bool(pun.get("validi")), "batch_conforme": bat.get("esito") == "conforme",
         "inferenza_conforme": inf.get("esito") == "conforme"}
    scelta = bat.get("configurazione", {}).get("condizione")
    c["batch_con_la_configurazione_scelta"] = scelta == pun.get("lettura", {}).get("scelta")
    dir_rif = args.inferenza / str(scelta) / "predizioni"
    for p in F.PACCHETTI:
        f = dir_rif / f"{p}-passo-{F.PASSO:06d}.jsonl"
        c[f"riferimento_{p}_registrato"] = f.exists() and provenance.sha256_file(f) == \
            inf["pacchetti"][p]["condizioni"][scelta]["sha256"]
    if not all(c.values()):
        res.update(controlli=c, validi=False)
        return scrivi_sintesi(args.out, res)
    rif = {p: D.leggi_jsonl(dir_rif / f"{p}-passo-{F.PASSO:06d}.jsonl") for p in F.PACCHETTI}
    per_b = {b: D.leggi_jsonl(args.batch / "predizioni" / f"batch-{b}.jsonl") for b in F.BATCH}
    # batch 1 del job di batching contro il riferimento a batch 1 del job d'inferenza (stessa configurazione)
    idx = {(p, q["id"]): q for p in F.PACCHETTI for q in rif[p]}
    res["batch_1_contro_inferenza"] = {"uguali": sum(E.stesse_uscite(q, idx[(q["pacchetto"], q["id"])]) for q in per_b[1]),
                                       "esempi": len(per_b[1])}
    # effetto sul punteggio: uscite del campione sostituite in quelle complete del riferimento
    stime, cor = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for b in F.BATCH:
            sost = {(q["pacchetto"], q["id"]): q for q in per_b[b]}
            cart = Path(tmp) / f"batch-{b}"
            cart.mkdir()
            for p in F.PACCHETTI:
                righe = [{k: v for k, v in sost.get((p, q["id"]), q).items() if k != "pacchetto"} for q in rif[p]]
                D.scrivi_predizioni(cart / f"{p}-passo-{F.PASSO:06d}.jsonl", righe)
            s = P.valuta_passo(EB.pacchetti_predizioni(cart), keys)
            c[f"primario_completo_batch_{b}"] = P.ha_primario(s)
            if P.ha_primario(s):
                stime[b], _ = P.stime_passo(s, keys, strutt)
                cor[b] = EB.esiti_per_id(s, keys)
    res["punteggi_con_il_campione_sostituito"] = {b: {q: float(x) for q, x in st.items()} for b, st in stime.items()}
    res["differenze_dal_batch_1_punti"] = {b: {q: 100 * float(stime[b][q] - stime[1][q]) for q in stime[1]}
                                           for b in stime if b != 1}
    camp_ids = {(q["pacchetto"], q["id"]) for q in per_b[1]}
    res["esiti_cambiati_sul_campione"] = {
        b: sum(cor[b][p][i] != cor[1][p][i] for p in cor[1] for i in cor[1][p] if (p, i) in camp_ids)
        for b in cor if b != 1}
    res["batch"] = {"configurazione": bat["configurazione"], "throughput": bat["throughput"],
                    "concordanza": {b: {k: v for k, v in x.items() if k != "per_pacchetto"}
                                    for b, x in bat["concordanza_con_batch_1"].items()},
                    "divergenze": len(bat["divergenze"]),
                    "divergenze_quasi_pareggi": sum(bool(d["quasi_pareggio"]) for d in bat["divergenze"]),
                    "ripetibilita_fra_passaggi": bat["ripetibilita_fra_passaggi"], "lettura": bat["lettura"]}
    res["proiettori"] = {"lettura": pun["lettura"], "latenza": pun["latenza"]["PF32_meno_PBF16_ms"],
                         "memoria": pun["memoria"]["PF32_meno_PBF16_gib"], "differenze": pun["differenze"],
                         "coordinate": {k: pun["coordinate"][k] for k in ("PF32", "PBF16", "solo_PF32", "solo_PBF16")}}
    res["loss"] = {"esito": los.get("esito"), "lettura": los.get("lettura"),
                   "tempi_ms": {p: los["tempi"][p]["mediana_s"] * 1000 for p in F.PERCORSI_LOSS} if "tempi" in los else None,
                   "picco_gib": {p: los["memoria"][p]["picco_allocata_massimo"] / GIB for p in F.PERCORSI_LOSS}
                   if "memoria" in los else None}
    res["controlli"], res["validi"] = c, all(c.values())
    res["durata_s"] = round(time.time() - t0, 1)
    return scrivi_sintesi(args.out, res)


def scrivi_sintesi(out: Path, res: dict) -> int:
    provenance.refuse_existing(out)
    out.mkdir(parents=True)
    provenance.write_new_json(out / "sintesi.json", res)
    if not res.get("validi"):
        print("sintesi non valida: " + ", ".join(k for k, v in res["controlli"].items() if not v), flush=True)
        return 1
    b = res["batch"]
    r = ["| Batch | Esempi/s (mediana) | Picco allocato (GiB) | Uguali a batch 1 | Δ primario (punti) |",
         "| --- | --- | --- | --- | --- |"]
    for k in F.BATCH:
        t = b["throughput"][str(k)] if str(k) in b["throughput"] else b["throughput"][k]
        cc = b["concordanza"].get(str(k)) or b["concordanza"].get(k)
        dd = res["differenze_dal_batch_1_punti"].get(k) or res["differenze_dal_batch_1_punti"].get(str(k))
        r.append(f"| {k} | {t['esempi_al_secondo_mediana']:.2f} | {t['picco_allocata_gib']:.3f} | "
                 f"{'—' if k == 1 else str(cc['uguali']) + '/' + str(cc['esempi'])} | "
                 f"{'—' if k == 1 else format(dd['primario'], '+.2f')} |")
    r.append(f"\nBatching: {b['lettura']['raccomandazione']}.")
    r.append(f"Proiettori: {res['proiettori']['lettura']['motivo']}.")
    if res["loss"]["lettura"]:
        r.append(f"Loss: {res['loss']['lettura']['raccomandazione']}.")
    t = "\n".join(r) + "\n"
    (out / "SINTESI.md").write_text(t, encoding="utf-8")
    print(t, flush=True)
    return 0


# ---------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    spec = {"verifica": ("--checkpoint", "--archivio", "--dati", "--insiemi", "--campione-latenza", "--chiave",
                         "--chiave-pilota", "--punteggio-32240", "--checkpoint-loss", "--run", "--out"),
            "collaudo": ("--checkpoint", "--archivio", "--dati", "--insiemi", "--campione", "--out"),
            "inferenza": ("--checkpoint", "--archivio", "--dati", "--insiemi", "--out"),
            "memoria": ("--checkpoint", "--dati", "--campione", "--out"),
            "latenza": ("--checkpoint", "--dati", "--campione", "--out"),
            "loss": ("--verifica", "--checkpoint-loss", "--dati", "--run", "--out"),
            "diagnosi-loss": ("--verifica", "--loss", "--checkpoint-loss", "--dati", "--run", "--out"),
            "punteggio": ("--collaudo", "--inferenza", "--costi", "--chiave", "--chiave-pilota", "--out"),
            "batch": ("--verifica", "--punteggio", "--checkpoint", "--dati", "--insiemi", "--out"),
            "sintesi": ("--punteggio", "--batch", "--loss", "--inferenza", "--chiave", "--chiave-pilota", "--out")}
    for nome, opzioni in spec.items():
        p = sub.add_parser(nome)
        for o in opzioni:
            p.add_argument(o, type=Path, required=True)
        if nome == "memoria":
            p.add_argument("--condizione", choices=F.CONDIZIONI_P, required=True)
    args = ap.parse_args(argv)
    return {"verifica": cmd_verifica, "collaudo": cmd_collaudo, "inferenza": cmd_inferenza, "memoria": cmd_memoria,
            "latenza": cmd_latenza, "loss": cmd_loss, "diagnosi-loss": cmd_diagnosi_loss, "punteggio": cmd_punteggio,
            "batch": cmd_batch,
            "sintesi": cmd_sintesi}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
