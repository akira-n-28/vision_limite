#!/usr/bin/env python3
"""Encoder SigLIP2 in BF16 sul checkpoint C3, sola inferenza (docs/SCHEDA_PILOTA_1.md §24). Condizioni, controlli,
misure e lettura sono registrati in limite_vl.f1_encoder_bf16 (E) prima di esaminare le uscite BF16. Il checkpoint
resta in sola lettura; ogni sottocomando scrive in una cartella o in un file nuovi.

Sottocomandi (launcher slurm/f1_encoder_bf16_*.sbatch):
- verifica (CPU, porta della catena): checkpoint e config registrati, config BF16 diversa solo per vision_precision,
  predizioni archiviate del 32194 registrate, ID degli ingressi uguali alle chiavi e all'archivio, punteggio 32224 di C3
  riprodotto esattamente dalle predizioni archiviate, campione della latenza, lettura su scenari noti.
- collaudo (GPU, porta dei job GPU successivi): le due condizioni caricate insieme; dtype effettivi dell'encoder, dei
  proiettori (principale e rami), delle norm, di fc1, dei residui e del decoder; confine esatto fra encoder e proiettori;
  ingresso di fc1 contro il calcolo indipendente in float64; somma della reiniezione in FP32; pesi uguali fra le
  condizioni; TF32 spento durante l'encoder; attenzione sdpa; riproduzione FP32 delle 56 righe registrate; prova BF16;
  descrittive dello scarto FP32/BF16 sui 40 ingressi della latenza e kernel dell'attenzione dell'encoder.
- inferenza (GPU): i sette pacchetti di sviluppo in FP32 e in BF16 (ordine alternato per pacchetto); confronto delle
  FP32 con le predizioni archiviate, ID per ID, con la distanza dei logit al primo token diverso.
- memoria (GPU): una sola condizione residente, in un processo nuovo; memoria dopo il caricamento e picchi sui 40
  ingressi della latenza (forward con la cache, poi generate() di al più 32 token).
- latenza (GPU): TTFT e prefill col metodo del 32223, le due condizioni alternate; tempo di encoder e proiettori.
- punteggio (CPU): punteggi delle due condizioni, BF16 − FP32 con IC95 appaiati, conteggi per compito, coordinate solo
  FP32 o solo BF16, PlotQA e UniMER con le uscite senza EOS al limite, costi e lettura registrata.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from limite_vl import f1_encoder_bf16 as E  # noqa: E402
from limite_vl import f1_selezione as S  # noqa: E402
from limite_vl import f1_selezione_3 as S3  # noqa: E402
from limite_vl import provenance  # noqa: E402

FORMATO = {k: f"{E.SERIE}-{k}/1" for k in ("verifica", "collaudo", "inferenza", "memoria", "latenza", "punteggio")}
ADAPTER = "vl_adapter.safetensors"
GIB = 2 ** 30
CHIAVI_LOTTO = ("input_ids", "attention_mask", "pixel_values", "pixel_attention_mask", "spatial_shapes")


def nel_job(nome: str) -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit(f"f1_encoder_bf16.py {nome} va eseguito in un job SLURM")


def architettura_vl(vl: dict) -> tuple:
    rami = tuple((int(r["blocco_vit"]), r["inserimento"]) for r in (vl.get("vision_aux") or []))
    return (vl.get("vision_feature_block"), rami, vl.get("aux_reinjection", "diretta"),
            vl.get("aux_norm_order", "pre-shuffle"))


def controlla_checkpoint(ck: Path) -> dict:
    """sha256 dell'adapter e architettura del checkpoint contro quelli registrati (nessuna scrittura)."""
    vl = json.loads((ck / "vl_config.json").read_text(encoding="utf-8"))
    sha = provenance.sha256_file(ck / ADAPTER)
    arch = architettura_vl(vl)
    return {"cartella": str(ck), "adapter_sha256": sha, "architettura": arch,
            "ok": sha == E.ADAPTER_SHA256 and arch == E.ARCHITETTURA and ck.name == f"passo-{E.PASSO:06d}"}


def config_base() -> tuple[dict, dict]:
    import pilota1_addestramento as trainer

    path = ROOT / E.CONFIG
    return trainer.carica_config(path), {"file": E.CONFIG, "sha256": provenance.sha256_file(path)}


def config_condizioni(base: dict) -> dict[str, dict]:
    import pilota1_addestramento as trainer

    return {c: trainer.valida_config(E.config_condizione(base, c)) for c in E.CONDIZIONI}


def controlli_config(base: dict, info: dict, cfgs: dict[str, dict]) -> dict[str, bool]:
    return {"config_registrata": info["sha256"] == E.CONFIG_SHA256,
            "config_fp32_uguale_alla_registrata": cfgs["FP32"] == base and base["vision_precision"] == "fp32",
            "config_bf16_diversa_solo_per_vision_precision": E.differenze_config(cfgs["BF16"], base) == ["vision_precision"]
            and cfgs["BF16"]["vision_precision"] == "bf16",
            "generazione_greedy_batch_1_32_token": all(c["generazione_batch"] == 1 and c["max_nuovi_token"] == E.MAX_NUOVI_TOKEN
                                                       for c in cfgs.values())}


def carica_condizioni(cfgs: dict[str, dict], ck: Path, device, condizioni=E.CONDIZIONI) -> dict:
    import pilota1_addestramento as trainer

    out = {}
    for c in condizioni:
        model, processor, info = trainer.modello_reale(cfgs[c], device, adapter=ck)
        model.eval()
        out[c] = {"model": model, "processor": processor, "cfg": cfgs[c], "info": info}
        print(f"{c}: caricato {ck} (encoder {info['precisione']['encoder_pesi']})", flush=True)
    return out


def lotto(processor, png: bytes, domanda: str, contratto: str, device) -> dict:
    from limite_vl import pilota1_dati as D
    from limite_vl.generation import left_pad

    return {k: t.to(device) for k, t in left_pad([D.esempio(processor, png, domanda, None, contratto)]).items()}


def avanti(model, batch: dict):
    """Forward con la cache e logit dell'ultima posizione (come la TTFT), senza gradiente."""
    import torch

    with torch.no_grad():
        o = model(**{k: batch.get(k) for k in CHIAVI_LOTTO}, use_cache=True)
        return model.logits(o.hidden_states[:, -1:])[0, -1].float()


def proiettori(model) -> dict:
    return {"principale": model.projector, **{str(b): model.aux_projectors[str(b)] for b, _ in model.aux}}


# ---------------------------------------------------------------- percorso e dtype effettivi

def percorso(model, batch: dict) -> dict:
    """Un forward senza gradiente in eval() con hook: flag TF32 all'ingresso dell'encoder; uscite dell'encoder (dopo la
    post_layernorm per il principale, blocchi dei rami), dtype della post_layernorm; per proiettore ingresso (feature e
    griglie), ingresso di fc1, dtype della norm per patch (uscita di F.layer_norm e di γβ) o di block_norm, uscita;
    logit dell'ultima posizione."""
    import torch

    v = model.vision
    cat: dict = {"tf32": [], "enc": {}, "pln": {}, "pin": {}, "pout": {}, "fc1": {}, "norm": {}, "bn": {}}

    def uscita(o):
        return (o[0] if isinstance(o, tuple) else o).detach().clone()

    hooks = [v.register_forward_pre_hook(lambda m, a, k: cat["tf32"].append(
                 (bool(torch.backends.cuda.matmul.allow_tf32), bool(torch.backends.cudnn.allow_tf32))), with_kwargs=True),
             v.register_forward_hook(lambda m, a, o: cat["enc"].__setitem__("principale", o.last_hidden_state.detach().clone())),
             v.post_layernorm.register_forward_hook(lambda m, a, o: cat["pln"].update(
                 ingresso=str(a[0].dtype), uscita=str(o.dtype), pesi=str(m.weight.dtype)))]
    for b, _ in model.aux:
        hooks.append(v.encoder.layers[b].register_forward_hook(lambda m, a, o, b=b: cat["enc"].__setitem__(str(b), uscita(o))))
    for k, p in proiettori(model).items():
        hooks.append(p.register_forward_pre_hook(lambda m, a, k=k: cat["pin"].__setitem__(
            k, (a[0].detach().clone(), a[1].detach().clone()))))
        hooks.append(p.register_forward_hook(lambda m, a, o, k=k: cat["pout"].__setitem__(k, o.detach().clone())))
        hooks.append(p.fc1.register_forward_pre_hook(lambda m, a, k=k: cat["fc1"].__setitem__(k, a[0].detach().clone())))
        if p.norm is not None:
            hooks.append(p.norm.register_forward_hook(lambda m, a, o, k=k: cat["norm"].__setitem__(
                k, {"uscita_layer_norm": str(a[0].dtype), "uscita_affine": str(o.dtype)})))
        if p.block_norm is not None:
            hooks.append(p.block_norm.register_forward_hook(lambda m, a, o, k=k: cat["bn"].__setitem__(
                k, {"ingresso": str(a[0].dtype), "uscita": str(o.dtype), "pesi": str(m.weight.dtype)})))
    try:
        if any(m.training for m in model.modules()):
            model.eval()
        cat["logit"] = avanti(model, batch)
    finally:
        for h in hooks:
            h.remove()
    return cat


def controlli_percorso(model, cat: dict, condizione: str, tolleranza: float = E.TOLLERANZA_NORM) -> dict:
    """dtype e calcoli attesi nel percorso catturato: encoder nella precisione della condizione; feature in float32 al
    confine, uguali bit per bit alle uscite dell'encoder convertite; norm per patch del principale con uscita float32
    (anche di F.layer_norm), block_norm dei rami in float32; ingresso di fc1 in float32 e uguale al calcolo
    indipendente in float64 (FA3.ingresso_atteso) entro la tolleranza; uscite dei proiettori in float32; TF32 spento
    durante l'encoder. Per contrasto, lo scarto del percorso precedente (norm sulle feature nel dtype dell'encoder)."""
    import torch

    import f1_architetture_3 as FA3
    from limite_vl.modeling import PROJECTOR_NORM_EPS

    atteso_enc = E.DTYPE_ENCODER[condizione]
    f32 = "torch.float32"
    out: dict = {"proiettori": {}, "tf32_durante_encoder": cat["tf32"], "post_layernorm": cat["pln"]}
    ok = (bool(cat["tf32"]) and all(t == (False, False) for t in cat["tf32"])
          and cat["pln"].get("pesi") == atteso_enc and cat["pln"].get("uscita") == atteso_enc)
    for k, p in proiettori(model).items():
        feat, shapes = cat["pin"][k]
        enc = cat["enc"][k]
        modo, gamma, beta = FA3.modo_atteso(p)
        atteso = FA3.ingresso_atteso(feat, shapes, modo, gamma, beta, PROJECTOR_NORM_EPS)
        with torch.no_grad():
            vecchio = p.fc1_input(feat.to(enc.dtype), shapes)
        r = {"dtype_uscita_encoder": str(enc.dtype), "dtype_ingresso": str(feat.dtype),
             "confine_esatto": bool(torch.equal(feat, enc.float())), "dtype_fc1": str(cat["fc1"][k].dtype),
             "dtype_uscita": str(cat["pout"][k].dtype), "modo_norm": modo,
             "norm_per_patch": cat["norm"].get(k), "block_norm": cat["bn"].get(k),
             "parametri_float32": all(q.dtype == torch.float32 for q in p.parameters()),
             "scarto_fc1_float64": FA3.scarto(cat["fc1"][k], atteso),
             "percorso_precedente": {"scarto_fc1_float64": FA3.scarto(vecchio, atteso),
                                     "uguale_bit_per_bit": bool(torch.equal(vecchio, cat["fc1"][k]))}}
        norm_ok = (r["norm_per_patch"] == {"uscita_layer_norm": f32, "uscita_affine": f32} if k == "principale"
                   else r["block_norm"] == {"ingresso": f32, "uscita": f32, "pesi": f32})
        r["ok"] = bool(r["dtype_uscita_encoder"] == atteso_enc and r["dtype_ingresso"] == f32 and r["confine_esatto"]
                       and r["dtype_fc1"] == f32 and r["dtype_uscita"] == f32 and norm_ok and r["parametri_float32"]
                       and r["scarto_fc1_float64"] <= tolleranza)
        ok = ok and r["ok"]
        out["proiettori"][k] = r
    out["ok"] = bool(ok and sorted(out["proiettori"]) == sorted(["principale"] + [str(b) for b, _ in model.aux]))
    return out


def elementi_per_dtype(params) -> dict[str, int]:
    out: dict[str, int] = {}
    for p in params:
        out[str(p.dtype)] = out.get(str(p.dtype), 0) + p.numel()
    return dict(sorted(out.items()))


def dtype_modello(model, condizione: str) -> dict:
    """Elementi dei pesi per dtype: encoder tutto nella precisione della condizione, proiettori e rami float32, decoder
    in bf16 (almeno il 99% degli elementi: eventuali tensori che il codice di Violetto tiene in float32 si riportano e
    sono gli stessi nelle due condizioni, pesi_uguali); attenzione dell'encoder e del decoder."""
    import torch

    enc = elementi_per_dtype(model.vision.parameters())
    dec = elementi_per_dtype(model.language_model.parameters())
    pr = elementi_per_dtype(p for k in proiettori(model).values() for p in k.parameters())
    att = {"encoder": model.vision.config._attn_implementation,
           "decoder": model.language_model.config._attn_implementation}
    out = {"encoder": enc, "decoder": dec, "proiettori": pr, "attenzione": att,
           "delimitatori": None if model.vision_token_embeds is None else str(model.vision_token_embeds.dtype),
           "vision_precision": model.config.vision_precision}
    out["ok"] = (list(enc) == [E.DTYPE_ENCODER[condizione]] and list(pr) == [str(torch.float32)]
                 and dec.get(str(torch.bfloat16), 0) >= 0.99 * sum(dec.values())
                 and att == {"encoder": E.ATTENZIONE, "decoder": E.ATTENZIONE}
                 and model.config.vision_precision == E.PRECISIONE[condizione])
    return out


def pesi_uguali(m32, m16) -> dict:
    """Stesso adapter (bit per bit), stesso decoder, encoder BF16 uguale all'encoder FP32 arrotondato a bf16."""
    import torch

    a32, a16 = m32.adapter_state_dict(), m16.adapter_state_dict()
    adapter = sorted(a32) == sorted(a16) and all(torch.equal(a32[k], a16[k]) for k in a32)
    p32, p16 = dict(m32.language_model.named_parameters()), dict(m16.language_model.named_parameters())
    decoder = sorted(p32) == sorted(p16) and all(torch.equal(p32[k], p16[k]) for k in p32)
    v32, v16 = dict(m32.vision.named_parameters()), dict(m16.vision.named_parameters())
    encoder = sorted(v32) == sorted(v16) and all(torch.equal(v32[k].to(torch.bfloat16), v16[k]) for k in v32)
    return {"adapter_uguale": adapter, "decoder_uguale": decoder, "encoder_bf16_uguale_a_fp32_arrotondato": encoder,
            "tensori_adapter": len(a32), "ok": adapter and decoder and encoder}


def deriva(c32: dict, c16: dict) -> dict:
    """Scarto descrittivo BF16 contro FP32 sullo stesso ingresso: L2 relativo, coseno e massimo assoluto delle uscite
    dell'encoder (sole patch valide), dei proiettori e dei logit dell'ultima posizione; primo token."""
    import torch

    def misura(a, b) -> dict:
        a, b = a.double().flatten(), b.double().flatten()
        na, nb, nd = float(a.norm()), float(b.norm()), float((a - b).norm())
        return {"l2_relativo": nd / na if na > 0 else (0.0 if nd == 0 else float("inf")),
                "coseno": float(torch.dot(a, b)) / (na * nb) if na > 0 and nb > 0 else None,
                "max_assoluto": float((a - b).abs().max())}

    out = {"encoder": {}, "proiettori": {}}
    for k in c32["enc"]:
        _, shapes = c32["pin"][k]
        n = int(shapes[0, 0] * shapes[0, 1])
        out["encoder"][k] = misura(c32["enc"][k][0, :n], c16["enc"][k][0, :n])
    for k in c32["pout"]:
        out["proiettori"][k] = misura(c32["pout"][k], c16["pout"][k])
    out["logit"] = misura(c32["logit"], c16["logit"])
    t32, t16 = torch.topk(c32["logit"], 2), torch.topk(c16["logit"], 2)
    out["primo_token"] = {"FP32": int(t32.indices[0]), "BF16": int(t16.indices[0]),
                          "uguale": int(t32.indices[0]) == int(t16.indices[0]),
                          "distanza_primi_due_FP32": float(t32.values[0] - t32.values[1]),
                          "distanza_primi_due_BF16": float(t16.values[0] - t16.values[1])}
    return out


def sintesi_deriva(righe: list[dict]) -> dict:
    """Mediana e massimo sugli ingressi di ogni misura di deriva, accordo sul primo token, anche per famiglia."""
    def tre(xs) -> dict:
        xs = [x for x in xs if x is not None]  # coseno non definito con un'uscita nulla
        return {"mediana": statistics.median(xs), "massimo": max(xs), "minimo": min(xs)} if xs else None

    def agg(rs: list[dict]) -> dict:
        out = {}
        for gruppo in ("encoder", "proiettori"):
            out[gruppo] = {k: {m: tre(r["deriva"][gruppo][k][m] for r in rs) for m in ("l2_relativo", "coseno", "max_assoluto")}
                           for k in rs[0]["deriva"][gruppo]}
        out["logit"] = {m: tre(r["deriva"]["logit"][m] for r in rs) for m in ("l2_relativo", "coseno", "max_assoluto")}
        out["primo_token_uguale"] = sum(r["deriva"]["primo_token"]["uguale"] for r in rs)
        out["ingressi"] = len(rs)
        return out

    res = {"tutti": agg(righe)}
    for f in sorted({r["famiglia"] for r in righe}):
        res[f] = agg([r for r in righe if r["famiglia"] == f])
    return res


def kernel_attenzione(model, batch: dict) -> dict:
    """Descrittivo: nomi dei kernel e degli operatori di attenzione eseguiti da encode_visual (torch.profiler)."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    chiavi = ("scaled_dot_product", "flash", "efficient_attention", "fmha", "cudnn_attention", "mem_eff")
    try:
        with torch.no_grad(), profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            model.encode_visual(batch["pixel_values"], batch["pixel_attention_mask"], batch["spatial_shapes"])
            torch.cuda.synchronize()
        nomi = sorted({e.key for e in prof.key_averages() if any(s in e.key.lower() for s in chiavi)})
        return {"nomi": nomi[:40]}
    except Exception as e:  # descrittivo: non ferma il collaudo
        return {"errore": repr(e)[:300]}


# ---------------------------------------------------------------- dati

def pacchetti_sviluppo(dati_f1: Path, insiemi: Path) -> dict:
    """(righe, immagini, identità) dei sette pacchetti di sviluppo, nell'ordine di E.PACCHETTI."""
    import pilota1_addestramento as trainer

    out = {}
    for p in E.PACCHETTI:
        if "riservato" in p:
            raise ValueError(f"pacchetto {p!r}: il riservato resta chiuso")
        out[p] = trainer.pacchetto_valutazione(p, dati_f1, insiemi)
    return out


def ingressi_latenza(campione: Path, dati_f1: Path) -> tuple[list[dict], dict]:
    import f1_architetture_latenza as L22

    ingressi, info = L22.ingressi_campione(campione, dati_f1)
    return ingressi, info


def archivio(predizioni_dir: Path) -> dict:
    """Predizioni archiviate del 32194 al passo 3.605: sha256 e righe contro quelli registrati."""
    from limite_vl import pilota1_dati as D

    out = {"cartella": str(predizioni_dir), "file": {}, "ok": True}
    for p in E.PACCHETTI:
        f = predizioni_dir / f"{p}-passo-{E.PASSO:06d}.jsonl"
        sha = provenance.sha256_file(f)
        righe = D.leggi_jsonl(f)
        ok = sha == E.PREDIZIONI_ARCHIVIATE_SHA256[p] and len(righe) == E.RIGHE_PACCHETTO[p]
        out["file"][p] = {"file": str(f), "sha256": sha, "righe": len(righe), "ok": ok}
        out["ok"] = out["ok"] and ok
    return out


def leggi_archivio(predizioni_dir: Path, p: str) -> list[dict]:
    from limite_vl import pilota1_dati as D

    return D.leggi_jsonl(predizioni_dir / f"{p}-passo-{E.PASSO:06d}.jsonl")


def pacchetti_predizioni(cartella: Path) -> dict[str, Path]:
    return {p: cartella / f"{p}-passo-{E.PASSO:06d}.jsonl" for p in E.PACCHETTI}


# ---------------------------------------------------------------- verifica (CPU)

def scenari_lettura() -> dict:
    """Lettura registrata su scenari noti, coi punteggi esatti del 32224 come FP32."""
    base = {k: Fraction(v).limit_denominator(10 ** 9) for k, v in E.PUNTEGGI_32224.items()}

    def con(**d) -> dict:
        x = dict(base)
        for k, v in d.items():
            x[k] = base[k] + Fraction(v)
        return {"FP32": base, "BF16": x}

    lat = lambda a, b, va=0.0005, vb=0.0005: {"FP32": {"ttft": a, "ampiezza": va}, "BF16": {"ttft": b, "ampiezza": vb}}  # noqa: E731
    casi = {
        "uguale_e_piu_veloce": (con(), lat(0.0714, 0.0650), "BF16", True),
        "uguale_ma_non_oltre_la_variabilita": (con(), lat(0.0714, 0.0710, 0.0005, 0.0005), "FP32", True),
        "primario_meno_3_esatti_e_famiglia_meno_5_esatti": (con(primario=Fraction(-3, 100), pagine=Fraction(-5, 100)),
                                                            lat(0.0714, 0.0650), "BF16", True),
        "primario_oltre_meno_3": (con(primario=Fraction(-301, 10000)), lat(0.0714, 0.0650), "FP32", False),
        "geometria_oltre_meno_5": (con(geometria=Fraction(-501, 10000)), lat(0.0714, 0.0650), "FP32", False),
    }
    out = {}
    for nome, (st, la, scelta, ammessa) in casi.items():
        r = E.lettura(st, la)
        out[nome] = {"scelta": r["scelta"], "attesa": scelta, "bf16_ammessa": r["bf16_ammessa"],
                     "ok": r["scelta"] == scelta and r["bf16_ammessa"] == ammessa}
    return out


def riproduci_32224(pred_dir: Path, keys: dict, strutt: dict) -> dict:
    """Punteggi, componenti e uscite UniMER senza EOS al limite di C3 dalle predizioni archiviate, contro il 32224."""
    import f1_architetture_punteggio as P

    s = P.valuta_passo(pacchetti_predizioni(pred_dir), keys)
    if not P.ha_primario(s):
        return {"ok": False, "motivo": "primario incompleto", "incompleti": s["incompleti"]}
    st, cont = P.stime_passo(s, keys, strutt)
    punt = {k: float(x) for k, x in st.items()}
    comp = {n: (c["totale_c"], c["totale_n"]) for n, c in cont.items()}
    sup = supplemento(s, keys)
    out = {"punteggi": punt, "componenti": {n: list(v) for n, v in comp.items()},
           "punteggi_uguali": punt == E.PUNTEGGI_32224, "componenti_uguali": comp == E.COMPONENTI_32224,
           "unimer_al_limite": sup["unimer"]["senza_eos_al_limite_di_32_token"]}
    out["ok"] = out["punteggi_uguali"] and out["componenti_uguali"] and out["unimer_al_limite"] == E.UNIMER_AL_LIMITE_32224
    return out


def cmd_verifica(args) -> int:
    nel_job("verifica")
    import f1_architetture_punteggio as P
    from limite_vl import f1_dati
    from limite_vl import pilota1_dati as D

    t0 = time.time()
    c: dict[str, bool] = {}
    res: dict = {"formato": FORMATO["verifica"], "job_id": os.environ.get("SLURM_JOB_ID"), "nodo": platform.node(),
                 "codice": provenance.code_identity(ROOT), "criterio": E.CRITERIO}
    res["checkpoint"] = controlla_checkpoint(args.checkpoint)
    c["checkpoint_registrato"] = res["checkpoint"]["ok"]
    base, info = config_base()
    cfgs = config_condizioni(base)
    res["config"] = {**info, "condizioni": {k: {"vision_precision": v["vision_precision"], "sha256": E.sha256_config(v)}
                                            for k, v in cfgs.items()}}
    c.update(controlli_config(base, info, cfgs))
    c["costanti_coerenti"] = (E.CONFIG_SHA256 == S3.CONFIG_SHA256["C3"] and E.RIGHE_CAMPIONE == 8
                              and E.QUASI_PAREGGIO == S3.QUASI_PAREGGIO and E.CAMPIONE_LATENZA_SHA256 == P.CAMPIONE_LATENZA_SHA256)
    res["archivio"] = archivio(args.archivio)
    c["predizioni_archiviate_registrate"] = res["archivio"]["ok"]
    keys = P.carica_chiavi(args.chiave, args.chiave_pilota)
    strutt = S.struttura(keys)
    righe = {}
    for p in E.PACCHETTI:
        ingressi = (args.insiemi / "valutazione/sviluppo/ingressi.jsonl" if p in f1_dati.PACCHETTI_PILOTA
                    else args.dati / f1_dati.file_pacchetto(p)[0])
        righe[p] = D.ingressi_valutazione(ingressi)
        got = [r["id"] for r in righe[p]]
        arch = [r["id"] for r in leggi_archivio(args.archivio, p)]
        c[f"id_uguali_a_chiave_e_archivio_{p}"] = (sorted(got) == sorted(k["id"] for k in keys[p]) == sorted(arch)
                                                    and len(set(got)) == len(got) == E.RIGHE_PACCHETTO[p])
    res["campione_riproduzione"] = E.campione_riproduzione(righe)
    c["campione_riproduzione_56_righe"] = sum(len(v) for v in res["campione_riproduzione"].values()) == 56
    c["riservato_chiuso"] = not any("riservato" in p for p in E.PACCHETTI)
    c["punteggio_32224_registrato"] = provenance.sha256_file(args.punteggio_32224) == E.PUNTEGGIO_32224_SHA256
    rif = json.loads(args.punteggio_32224.read_text(encoding="utf-8"))["passi"][E.VARIANTE][str(E.PASSO)]
    c["costanti_uguali_al_file_32224"] = (rif["punteggi"] == E.PUNTEGGI_32224 and {
        n: (v["corrette"], v["n"]) for n, v in rif["componenti"].items()} == E.COMPONENTI_32224)
    res["riproduzione_32224"] = riproduci_32224(args.archivio, keys, strutt)
    c["punteggio_32224_riprodotto_dalle_predizioni_archiviate"] = res["riproduzione_32224"]["ok"]
    _, info_lat = ingressi_latenza(args.campione_latenza, args.dati)
    res["campione_latenza"] = info_lat
    c["campione_latenza_registrato_40_ingressi"] = info_lat["sha256"] == E.CAMPIONE_LATENZA_SHA256 and info_lat["esempi"] == 40
    res["scenari_lettura"] = scenari_lettura()
    c["lettura_su_scenari_noti"] = all(x["ok"] for x in res["scenari_lettura"].values())
    res["controlli"] = c
    res["esito"] = "conforme" if all(c.values()) else "non conforme"
    res["durata_s"] = round(time.time() - t0, 1)
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    provenance.write_new_json(args.out / "verifica.json", res)
    return stampa_esito(c, res["esito"], args.out / "verifica.json")


def stampa_esito(c: dict, esito: str, path: Path) -> int:
    for k, ok in c.items():
        print(("ok   " if ok else "FAIL ") + k, flush=True)
    print(f"ESITO: {esito} -> {path}", flush=True)
    return 0 if esito == "conforme" else 1


# ---------------------------------------------------------------- collaudo (GPU)

def identita_gpu(res: dict) -> None:
    import torch

    import pilota1_addestramento as trainer

    res.update({"nodo": platform.node(), "codice": provenance.code_identity(ROOT), "gpu": trainer.gpu(),
                "versioni": {"torch": torch.__version__, "cuda": torch.version.cuda},
                "tf32_globale": {"matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32},
                "gpu_dei_run_32162_32224": E.GPU_RUN})
    res["stessa_gpu_dei_run"] = (res["gpu"] or {}).get("uuid") == E.GPU_RUN


def cmd_collaudo(args) -> int:
    nel_job("collaudo")
    import torch

    import f1_architetture_3 as FA3
    import f1_reiniezione_rms as RR

    if not torch.cuda.is_available():
        sys.exit("serve una GPU")
    t0 = time.time()
    device = torch.device("cuda")
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    res: dict = {"formato": FORMATO["collaudo"], "job_id": os.environ.get("SLURM_JOB_ID"), "criterio": E.CRITERIO}
    identita_gpu(res)
    c: dict[str, bool] = {}
    res["checkpoint"] = controlla_checkpoint(args.checkpoint)
    c["checkpoint_registrato"] = res["checkpoint"]["ok"]
    if not c["checkpoint_registrato"]:  # nessuna misura su un checkpoint diverso
        res.update(controlli=c, esito="non conforme")
        provenance.write_new_json(args.out / "collaudo.json", res)
        return stampa_esito(c, res["esito"], args.out / "collaudo.json")
    base, info = config_base()
    cfgs = config_condizioni(base)
    c.update(controlli_config(base, info, cfgs))
    c["righe_campione_come_la_ricarica"] = E.RIGHE_CAMPIONE == FA3.RIGHE_RICARICA
    mod = carica_condizioni(cfgs, args.checkpoint, device)
    res["condizioni"] = {}
    for k, m in mod.items():
        d = dtype_modello(m["model"], k)
        s = FA3.struttura_norm(m["model"])
        res["condizioni"][k] = {"config_sha256": E.sha256_config(m["cfg"]), "info_modello": m["info"], "dtype_pesi": d,
                                "struttura_norm": s}
        c[f"{k}_dtype_dei_pesi_e_attenzione"] = d["ok"]
        c[f"{k}_norm_di_C3"] = FA3.struttura_attesa(s, E.ARCHITETTURA[3])
        c[f"{k}_architettura_C3"] = (m["model"].config.vision_feature_block == E.ARCHITETTURA[0]
                                     and tuple(m["model"].aux) == E.ARCHITETTURA[1]
                                     and m["model"].config.aux_reinjection == E.ARCHITETTURA[2])
    res["pesi"] = pesi_uguali(mod["FP32"]["model"], mod["BF16"]["model"])
    c["pesi_uguali_fra_le_condizioni"] = res["pesi"]["ok"]
    contratto = base["contratto"]
    ingressi, info_lat = ingressi_latenza(args.campione, args.dati)
    res["ingressi_latenza"] = {k: v for k, v in info_lat.items()}
    c["campione_latenza_registrato"] = info_lat["sha256"] == E.CAMPIONE_LATENZA_SHA256 and len(ingressi) == 40
    # percorso, dtype, confine, norm contro float64, residui e somma della reiniezione sui 40 ingressi
    righe, stessi, finiti, cont_ok = [], True, True, {k: True for k in E.CONDIZIONI}
    for x in ingressi:
        cat, lotti = {}, {}
        riga = {"chiave": x["chiave"], "famiglia": x["famiglia"], "condizioni": {}}
        for k in E.CONDIZIONI:
            m = mod[k]
            lotti[k] = lotto(m["processor"], x["png"], x["domanda"], contratto, device)
            cat[k] = percorso(m["model"], lotti[k])
            cp = controlli_percorso(m["model"], cat[k], k)
            rr = RR.verifica_formula(m["model"], {kk: lotti[k][kk] for kk in CHIAVI_LOTTO})
            resid = FA3.dtype_residui(m["model"], {kk: lotti[k][kk] for kk in CHIAVI_LOTTO})
            ok = (cp["ok"] and rr["ok"] and rr["modalita"] == "rms"
                  and resid == {d: "torch.float32" for _, d in m["model"].aux})
            cont_ok[k] = cont_ok[k] and ok
            riga["condizioni"][k] = {"percorso": cp, "reiniezione": {"ok": rr["ok"], "modalita": rr["modalita"],
                                                                     "blocchi": rr["blocchi"]}, "residui": resid, "ok": ok}
        stessi = stessi and all(torch.equal(lotti["FP32"][kk], lotti["BF16"][kk]) for kk in CHIAVI_LOTTO)
        finiti = finiti and all(bool(torch.isfinite(cat[k]["logit"]).all()) for k in E.CONDIZIONI)
        riga["deriva"] = deriva(cat["FP32"], cat["BF16"])
        righe.append(riga)
        del cat, lotti
    for k in E.CONDIZIONI:
        c[f"{k}_dtype_confine_norm_fc1_reiniezione_sui_40_ingressi"] = cont_ok[k]
    c["stessi_ingressi_nelle_due_condizioni"] = stessi
    with open(args.out / "percorso.jsonl", "x", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in righe)
    res["percorso_primo_ingresso"] = righe[0]
    res["scarti_fc1"] = {k: {p: {"massimo": max(r["condizioni"][k]["percorso"]["proiettori"][p]["scarto_fc1_float64"]
                                               for r in righe),
                                 "massimo_percorso_precedente": max(
                                     r["condizioni"][k]["percorso"]["proiettori"][p]["percorso_precedente"]["scarto_fc1_float64"]
                                     for r in righe),
                                 "precedente_uguale_bit_per_bit": sum(
                                     r["condizioni"][k]["percorso"]["proiettori"][p]["percorso_precedente"]["uguale_bit_per_bit"]
                                     for r in righe)}
                             for p in righe[0]["condizioni"][k]["percorso"]["proiettori"]} for k in E.CONDIZIONI}
    res["deriva"] = sintesi_deriva(righe)
    x0 = ingressi[0]
    res["kernel_attenzione_encoder"] = {k: kernel_attenzione(mod[k]["model"], lotto(mod[k]["processor"], x0["png"],
                                                                                    x0["domanda"], contratto, device))
                                        for k in E.CONDIZIONI}
    # riproduzione FP32 delle 56 righe registrate e prova BF16 sulle stesse righe
    pac = pacchetti_sviluppo(args.dati, args.insiemi)
    m32 = mod["FP32"]
    rip = FA3.ricarica_predizioni(m32["model"], m32["processor"], m32["cfg"], {p: (r, im) for p, (r, im, _) in pac.items()},
                                  args.archivio, E.PASSO, device)
    rip["campione"] = E.campione_riproduzione({p: r for p, (r, _, _) in pac.items()})
    res["riproduzione_fp32"] = rip
    c["riproduzione_fp32_delle_56_righe_registrate"] = rip["ok"] and rip["righe"] == 56
    import pilota1_addestramento as trainer

    m16 = mod["BF16"]
    prova, accordo = [], 0
    for p, (r, im, _) in pac.items():
        scelte = r[: E.RIGHE_CAMPIONE]
        preds = trainer.predici(m16["model"], m16["processor"], scelte, im, m16["cfg"], device)
        arch = {q["id"]: q for q in leggi_archivio(args.archivio, p)}
        for q in preds:
            accordo += E.stesse_uscite(q, arch[q["id"]])
            prova.append({"pacchetto": p, **q})
    res["prova_bf16"] = {"righe": len(prova), "uguali_all_archivio_fp32": accordo, "predizioni": prova}
    c["prova_bf16_56_righe_complete"] = len(prova) == 56 and all(isinstance(q["testo"], str) for q in prova)
    c["logit_finiti_sui_40_ingressi"] = finiti
    fine = controlla_checkpoint(args.checkpoint)
    c["checkpoint_invariato_alla_fine"] = fine["adapter_sha256"] == E.ADAPTER_SHA256
    res["memoria_picco_byte"] = torch.cuda.max_memory_allocated(device)
    res["controlli"] = c
    res["esito"] = "conforme" if all(c.values()) else "non conforme"
    res["durata_s"] = round(time.time() - t0, 1)
    provenance.write_new_json(args.out / "collaudo.json", res)
    d = res["deriva"]["tutti"]
    print(f"deriva encoder principale: L2 relativo mediano {d['encoder']['principale']['l2_relativo']['mediana']:.4f}, "
          f"logit {d['logit']['l2_relativo']['mediana']:.4f}, primo token uguale {d['primo_token_uguale']}/40", flush=True)
    return stampa_esito(c, res["esito"], args.out / "collaudo.json")


# ---------------------------------------------------------------- inferenza (GPU)

def cmd_inferenza(args) -> int:
    nel_job("inferenza")
    import torch

    import f1_architetture_3 as FA3
    import pilota1_addestramento as trainer
    from limite_vl import pilota1_dati as D

    if not torch.cuda.is_available():
        sys.exit("serve una GPU")
    t0 = time.time()
    device = torch.device("cuda")
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    res: dict = {"formato": FORMATO["inferenza"], "job_id": os.environ.get("SLURM_JOB_ID"), "criterio": E.CRITERIO}
    identita_gpu(res)
    c: dict[str, bool] = {}
    res["checkpoint"] = controlla_checkpoint(args.checkpoint)
    res["archivio"] = archivio(args.archivio)
    c["checkpoint_registrato"] = res["checkpoint"]["ok"]
    c["predizioni_archiviate_registrate"] = res["archivio"]["ok"]
    if not all(c.values()):
        res.update(controlli=c, esito="non conforme")
        provenance.write_new_json(args.out / "inferenza.json", res)
        return stampa_esito(c, res["esito"], args.out / "inferenza.json")
    base, info = config_base()
    cfgs = config_condizioni(base)
    c.update(controlli_config(base, info, cfgs))
    mod = carica_condizioni(cfgs, args.checkpoint, device)
    res["condizioni"] = {k: {"config_sha256": E.sha256_config(m["cfg"]), "info_modello": m["info"],
                             "dtype_pesi": dtype_modello(m["model"], k)} for k, m in mod.items()}
    for k in E.CONDIZIONI:
        c[f"{k}_dtype_dei_pesi_e_attenzione"] = res["condizioni"][k]["dtype_pesi"]["ok"]
        (args.out / k / "predizioni").mkdir(parents=True)
    pac = pacchetti_sviluppo(args.dati, args.insiemi)
    res["pacchetti"], preds = {}, {k: {} for k in E.CONDIZIONI}
    with open(args.out / "valutazioni.jsonl", "x", encoding="utf-8") as reg:
        for i, (p, (rows, images, ident)) in enumerate(pac.items()):
            ordine = E.ordine_giro(i)
            res["pacchetti"][p] = {"righe": len(rows), "ordine": ordine, "identita": ident, "condizioni": {}}
            for k in ordine:
                m = mod[k]
                out, misura = trainer.predici_misurato(m["model"], m["processor"], rows, images, m["cfg"], device)
                f = args.out / k / "predizioni" / f"{p}-passo-{E.PASSO:06d}.jsonl"
                D.scrivi_predizioni(f, out)
                preds[k][p] = out
                rec = {"condizione": k, "pacchetto": p, "passo": E.PASSO, "file": str(f), "sha256": provenance.sha256_file(f),
                       **misura}
                reg.write(json.dumps(rec) + "\n")
                reg.flush()
                res["pacchetti"][p]["condizioni"][k] = rec
                c[f"{k}_completo_{p}"] = [q["id"] for q in out] == [r["id"] for r in rows]
                print(f"{p} {k}: {len(out)} righe in {misura['secondi']} s, senza EOS {misura['senza_eos']}", flush=True)
    # FP32 rigenerate contro l'archivio, ID per ID; BF16 contro FP32 (descrittivo)
    m32 = mod["FP32"]
    rip = {"pacchetti": {}, "disaccordi": []}
    for p, (rows, images, _) in pac.items():
        arch = leggi_archivio(args.archivio, p)
        cf = E.confronta_predizioni(preds["FP32"][p], arch)
        rip["pacchetti"][p] = {k: v for k, v in cf.items() if k != "diversi"} | {"diversi": len(cf["diversi"])}
        per_id = {r["id"]: r for r in rows}
        reg_id = {q["id"]: q for q in arch}
        for i in cf["diversi"]:
            r = per_id[i]
            d = FA3.distanza_al_disaccordo(m32["model"], m32["processor"], r, images[r["immagine"]], m32["cfg"], reg_id[i],
                                           device)
            nuova = next(q for q in preds["FP32"][p] if q["id"] == i)
            rip["disaccordi"].append({"pacchetto": p, "id": i, "rigenerata": nuova, "registrata": reg_id[i],
                                      "passo_diverso": d["passo_diverso"], "distanza_primi_due": d.get("distanza_primi_due"),
                                      "candidati": d.get("candidati", [])[:5], "quasi_pareggio": d["quasi_pareggio"]})
    rip["righe"] = sum(len(preds["FP32"][p]) for p in E.PACCHETTI)
    rip["uguali"] = sum(v["uguali"] for v in rip["pacchetti"].values())
    rip["identiche"] = all(v["identiche"] for v in rip["pacchetti"].values())
    rip["disaccordi_tutti_quasi_pareggi"] = all(d["quasi_pareggio"] for d in rip["disaccordi"])
    res["fp32_contro_archivio"] = rip
    res["bf16_contro_fp32"] = {p: {k: v for k, v in E.confronta_predizioni(preds["BF16"][p], preds["FP32"][p]).items()
                                   if k not in ("diversi", "mancanti", "in_piu")} for p in E.PACCHETTI}
    fine = controlla_checkpoint(args.checkpoint)
    c["checkpoint_invariato_alla_fine"] = fine["adapter_sha256"] == E.ADAPTER_SHA256
    res["controlli"] = c
    res["esito"] = "conforme" if all(c.values()) else "non conforme"
    res["durata_s"] = round(time.time() - t0, 1)
    provenance.write_new_json(args.out / "inferenza.json", res)
    print(f"FP32 contro l'archivio: {rip['uguali']}/{rip['righe']} uguali, disaccordi {len(rip['disaccordi'])} "
          f"(quasi-pareggi: {sum(d['quasi_pareggio'] for d in rip['disaccordi'])})", flush=True)
    return stampa_esito(c, res["esito"], args.out / "inferenza.json")


# ---------------------------------------------------------------- memoria (GPU, una condizione per processo)

def cmd_memoria(args) -> int:
    nel_job("memoria")
    import torch

    from limite_vl.processing import EOS_ID

    if not torch.cuda.is_available():
        sys.exit("serve una GPU")
    t0 = time.time()
    device = torch.device("cuda")
    provenance.refuse_existing(args.out)
    k = args.condizione
    res: dict = {"formato": FORMATO["memoria"], "job_id": os.environ.get("SLURM_JOB_ID"), "condizione": k,
                 "metodo": E.MEMORIA, "pid": os.getpid(), "passo_slurm": os.environ.get("SLURM_STEP_ID")}
    identita_gpu(res)
    c: dict[str, bool] = {}
    res["checkpoint"] = controlla_checkpoint(args.checkpoint)
    c["checkpoint_registrato"] = res["checkpoint"]["ok"]
    base, info = config_base()
    cfgs = config_condizioni(base)
    c.update(controlli_config(base, info, cfgs))
    ingressi, info_lat = ingressi_latenza(args.campione, args.dati)
    c["campione_latenza_registrato"] = info_lat["sha256"] == E.CAMPIONE_LATENZA_SHA256 and len(ingressi) == 40
    torch.cuda.init()
    prima = {"allocata": torch.cuda.memory_allocated(device), "riservata": torch.cuda.memory_reserved(device)}
    c["nessuna_configurazione_residente_prima"] = prima["allocata"] == 0
    torch.cuda.reset_peak_memory_stats(device)
    mod = carica_condizioni(cfgs, args.checkpoint, device, condizioni=(k,))[k]
    torch.cuda.synchronize(device)
    libera, totale = torch.cuda.mem_get_info(device)
    dopo = {"allocata": torch.cuda.memory_allocated(device), "riservata": torch.cuda.memory_reserved(device),
            "picco_allocata_caricamento": torch.cuda.max_memory_allocated(device),
            "occupata_dispositivo": totale - libera, "totale_dispositivo": totale}
    res["dtype_pesi"] = dtype_modello(mod["model"], k)
    c["dtype_dei_pesi_e_attenzione"] = res["dtype_pesi"]["ok"]
    res["parametri_byte"] = {
        "encoder": sum(p.numel() * p.element_size() for p in mod["model"].vision.parameters()),
        "decoder": sum(p.numel() * p.element_size() for p in mod["model"].language_model.parameters()),
        "adapter": sum(v.numel() * v.element_size() for v in mod["model"].adapter_state_dict().values())}
    righe = []
    model, processor = mod["model"], mod["processor"]
    for x in ingressi:
        b = lotto(processor, x["png"], x["domanda"], base["contratto"], device)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        avanti(model, b)
        torch.cuda.synchronize(device)
        pre = {"picco_allocata": torch.cuda.max_memory_allocated(device), "picco_riservata": torch.cuda.max_memory_reserved(device)}
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            g = model.generate(b["input_ids"], attention_mask=b["attention_mask"], pixel_values=b.get("pixel_values"),
                               pixel_attention_mask=b.get("pixel_attention_mask"), spatial_shapes=b.get("spatial_shapes"),
                               max_new_tokens=E.MAX_NUOVI_TOKEN, do_sample=False, use_cache=True, pad_token_id=EOS_ID)
        torch.cuda.synchronize(device)
        gen = {"picco_allocata": torch.cuda.max_memory_allocated(device), "picco_riservata": torch.cuda.max_memory_reserved(device),
               "token_nuovi": int(g.shape[1] - b["input_ids"].shape[1])}
        righe.append({"chiave": x["chiave"], "famiglia": x["famiglia"], "lunghezza": int(b["input_ids"].shape[1]),
                      "patch": int(b["pixel_attention_mask"].sum()), "prefill": pre, "generazione": gen})
        del b, g
    libera, _ = torch.cuda.mem_get_info(device)
    picco = max(max(r["prefill"]["picco_allocata"], r["generazione"]["picco_allocata"]) for r in righe)
    picco_ris = max(max(r["prefill"]["picco_riservata"], r["generazione"]["picco_riservata"]) for r in righe)
    res["memoria_byte"] = {"prima_del_caricamento": prima, "dopo_il_caricamento": dopo,
                           "picco_inferenza_allocata": picco, "picco_inferenza_riservata": picco_ris,
                           "picco_prefill_allocata": max(r["prefill"]["picco_allocata"] for r in righe),
                           "picco_generazione_allocata": max(r["generazione"]["picco_allocata"] for r in righe),
                           "incremento_picco_su_caricamento": picco - dopo["allocata"],
                           "occupata_dispositivo_alla_fine": totale - libera,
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
    res["esito"] = "conforme" if all(c.values()) else "non conforme"
    res["durata_s"] = round(time.time() - t0, 1)
    provenance.write_new_json(args.out, res)
    g = res["memoria_gib"]
    print(f"{k}: dopo il caricamento {g['dopo_il_caricamento_allocata']:.3f} GiB allocati "
          f"({g['dopo_il_caricamento_riservata']:.3f} riservati), picco {g['picco_inferenza_allocata']:.3f} GiB "
          f"({g['picco_inferenza_riservata']:.3f} riservati)", flush=True)
    return stampa_esito(c, res["esito"], args.out)


# ---------------------------------------------------------------- latenza (GPU)

def tempo_encoder(model, batch: dict, sync) -> float:
    import torch

    sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        model.encode_visual(batch["pixel_values"], batch["pixel_attention_mask"], batch["spatial_shapes"])
    sync()
    return time.perf_counter() - t0


def cmd_latenza(args) -> int:
    nel_job("latenza")
    import torch

    import f1_architetture_3_latenza as L3
    import f1_architetture_latenza as L22

    if not torch.cuda.is_available():
        sys.exit("serve una GPU")
    t_start = time.time()
    device = torch.device("cuda")
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    met = {**E.LATENZA, **(L22.PROVA if args.prova else {})}
    res: dict = {"formato": FORMATO["latenza"] + ("-prova" if args.prova else ""),
                 "job_id": os.environ.get("SLURM_JOB_ID"), "metodo": met}
    identita_gpu(res)
    c: dict[str, bool] = {}
    res["checkpoint"] = controlla_checkpoint(args.checkpoint)
    c["checkpoint_registrato"] = res["checkpoint"]["ok"]
    base, info = config_base()
    cfgs = config_condizioni(base)
    c.update(controlli_config(base, info, cfgs))
    ingressi, info_ing = ingressi_latenza(args.campione, args.dati)
    res["ingressi"] = {**info_ing, "elenco": [{k: x[k] for k in ("chiave", "strato", "famiglia", "griglia")} for x in ingressi]}
    c["campione_registrato_40_ingressi"] = info_ing["sha256"] == E.CAMPIONE_LATENZA_SHA256 and len(ingressi) == 40
    mod = carica_condizioni(cfgs, args.checkpoint, device)
    contratto = base["contratto"]
    res["condizioni"] = {}
    for k, m in mod.items():
        x0 = ingressi[0]
        par = L22.parametri_visivi_attivi(m["model"], lotto(m["processor"], x0["png"], x0["domanda"], contratto, device),
                                          E.ARCHITETTURA[0])
        res["condizioni"][k] = {"config_sha256": E.sha256_config(m["cfg"]), "info_modello": m["info"],
                                "dtype_pesi": dtype_modello(m["model"], k), "parametri_visivi_attivi": par["totale"],
                                "parametri": par}
        c[f"{k}_dtype_dei_pesi_e_attenzione"] = res["condizioni"][k]["dtype_pesi"]["ok"]
        c[f"{k}_blocchi_eseguiti_0_principale_senza_testa"] = (par["blocchi_eseguiti"] == par["blocchi_attesi"]
                                                               and not par["testa_eseguita"])
    res["memoria_dopo_il_caricamento_byte_due_condizioni"] = torch.cuda.memory_allocated(device)

    def sync():
        torch.cuda.synchronize(device)

    gen = {k: [{"chiave": x["chiave"], **L22.controllo_generate(m["model"], m["processor"], x, contratto, device)}
               for x in ingressi] for k, m in mod.items()}
    res["primo_token"] = {k: {"uguali": sum(g["uguale"] for g in rs), "ingressi": len(rs),
                              "disaccordi": [g for g in rs if not g["uguale"]]} for k, rs in gen.items()}
    c["primo_token_uguale_a_generate_salvo_quasi_pareggi"] = all(
        g["uguale"] or g["distanza_primi_due"] <= E.QUASI_PAREGGIO for rs in gen.values() for g in rs)
    tok_gen = {(k, g["chiave"]): g["generate"] for k, rs in gen.items() for g in rs}
    for k in E.CONDIZIONI:
        m = mod[k]
        for x in ingressi:
            for _ in range(met["riscaldamento"]):
                L3.misura_una(m["model"], m["processor"], x, contratto, device, sync)
    righe = []
    with open(args.out / "misure.jsonl", "x", encoding="utf-8") as fh:
        for g in range(met["giri"]):
            for k in E.ordine_giro(g):
                m = mod[k]
                for x in ingressi:
                    for r in range(met["ripetizioni"]):
                        mi = L3.misura_una(m["model"], m["processor"], x, contratto, device, sync)
                        mi["token_generate"] = tok_gen[(k, x["chiave"])]
                        mi["uguale_a_generate"] = mi["token"] == mi["token_generate"]
                        row = {"variante": k, "giro": g, "id": x["chiave"], "famiglia": x["famiglia"], "ripetizione": r, **mi}
                        righe.append(row)
                        fh.write(json.dumps(row) + "\n")
            print(f"giro {g + 1}/{met['giri']} concluso", flush=True)
    diversi = [r for r in righe if not r["uguale_a_generate"]]
    res["token_cronometrati"] = {
        k: {"misure": sum(r["variante"] == k for r in righe),
            "uguali_a_generate": sum(r["variante"] == k and r["uguale_a_generate"] for r in righe),
            "diversi": [{q: r[q] for q in ("giro", "id", "ripetizione", "token", "token_generate", "secondo",
                                           "distanza_primi_due")} for r in diversi if r["variante"] == k]}
        for k in E.CONDIZIONI}
    c["token_cronometrato_uguale_a_generate_salvo_quasi_pareggi"] = all(
        r["distanza_primi_due"] <= E.QUASI_PAREGGIO and r["secondo"] == r["token_generate"] for r in diversi)
    c["argmax_cronometrato_fra_i_massimi_dei_logit"] = all(r["argmax_fra_i_massimi"] for r in righe)
    res["pareggi_esatti"] = {k: sorted({r["id"] for r in righe if r["variante"] == k and r["pareggio_esatto"]})
                             for k in E.CONDIZIONI}
    fam = {x["chiave"]: x["famiglia"] for x in ingressi}
    res["sintesi"] = S.riassumi_latenza(righe, fam)
    for k in E.CONDIZIONI:
        prep = sorted(r["preparazione_s"] for r in righe if r["variante"] == k)
        res["sintesi"][k]["preparazione_mediana_s"] = prep[len(prep) // 2]
    c["misure_complete"] = len(righe) == len(E.CONDIZIONI) * met["giri"] * len(ingressi) * met["ripetizioni"]
    # descrittivo: encoder e proiettori, ripetizioni dopo i giri, condizioni alternate per ingresso
    enc = []
    for i, x in enumerate(ingressi):
        for k in E.ordine_giro(i):
            m = mod[k]
            b = lotto(m["processor"], x["png"], x["domanda"], contratto, device)
            tempi = [tempo_encoder(m["model"], b, sync) for _ in range(met["ripetizioni"])]
            enc.append({"condizione": k, "id": x["chiave"], "famiglia": x["famiglia"], "tempi_s": tempi,
                        "mediana_s": statistics.median(tempi)})
    with open(args.out / "encoder.jsonl", "x", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in enc)
    res["encoder_e_proiettori"] = {k: {"media_delle_mediane_s": statistics.fmean(r["mediana_s"] for r in enc if r["condizione"] == k),
                                       "per_famiglia_s": {f: statistics.fmean(r["mediana_s"] for r in enc
                                                                              if r["condizione"] == k and r["famiglia"] == f)
                                                          for f in sorted(set(fam.values()))}}
                                   for k in E.CONDIZIONI}
    fine = controlla_checkpoint(args.checkpoint)
    c["checkpoint_invariato_alla_fine"] = fine["adapter_sha256"] == E.ADAPTER_SHA256
    res["controlli"] = c
    res["esito"] = "conforme" if all(c.values()) else "non conforme"
    res["durata_s"] = round(time.time() - t_start, 1)
    provenance.write_new_json(args.out / "latenza.json", res)
    for k in E.CONDIZIONI:
        s = res["sintesi"][k]
        print(f"{k}: TTFT {s['ttft_s']['mediana'] * 1000:.2f} ms (ampiezza {s['ttft_s']['ampiezza'] * 1000:.2f}), prefill "
              f"{s['prefill_s']['mediana'] * 1000:.2f} ms, encoder {res['encoder_e_proiettori'][k]['media_delle_mediane_s'] * 1000:.2f} ms",
              flush=True)
    return stampa_esito(c, res["esito"], args.out / "latenza.json")


# ---------------------------------------------------------------- punteggio (CPU)

def supplemento(s: dict, keys: dict) -> dict:
    """PlotQA e UniMER di una condizione: corrette, n, senza EOS e senza EOS con 32 token (limite raggiunto)."""
    sorgente = {k["id"]: k["sorgente"] for k in keys["supplemento-32090"]}
    preds = s["_preds"]["supplemento-32090"]
    esiti = {x["id"]: x["esito"] for x in s["supplemento-32090"]["per_id"]}
    out = {}
    for src, n in S.SORGENTI.items():
        sel = [p for p in preds if sorgente[p["id"]] == src]
        lim = sorted(p["id"] for p in sel if not p["eos"] and p["token_generati"] == E.MAX_NUOVI_TOKEN)
        out[src] = {"corrette": sum(esiti[p["id"]] == "corretto" for p in sel), "n": len(sel), "attesi": n,
                    "senza_eos": sum(not p["eos"] for p in sel), "senza_eos_al_limite_di_32_token": len(lim),
                    "id_al_limite": lim}
    return out


def esiti_per_id(s: dict, keys: dict) -> dict[str, dict[str, int]]:
    """Esito 0/1 per pacchetto e ID: componenti del primario e del supplemento (P.corretti) e sviluppo v4."""
    import f1_architetture_punteggio as P
    from limite_vl import f1_correttore

    out = P.corretti(s, keys)
    testi = {q["id"]: q["testo"] for q in s["_preds"]["f1-sviluppo"]}
    out["f1-sviluppo"] = {k["id"]: int(f1_correttore.valuta(k["compito"], testi.get(k["id"]), k["risposta"],
                                                            k.get("opzioni"))["esito"] == "corretto")
                          for k in keys["f1-sviluppo"]}
    return out


def cambi_esito(cor: dict, keys: dict) -> dict:
    """Per pacchetto e compito: esempi corretti solo in FP32, solo in BF16, in entrambe."""
    out = {}
    for p in sorted(cor["FP32"]):
        comp = {k["id"]: k.get("compito") for k in keys[p]}
        per: dict = {}
        for i, a in cor["FP32"][p].items():
            b = cor["BF16"][p][i]
            r = per.setdefault(comp.get(i) or "-", {"solo_FP32": 0, "solo_BF16": 0, "entrambe": 0, "nessuna": 0, "n": 0})
            r["n"] += 1
            r["solo_FP32" if a and not b else "solo_BF16" if b and not a else "entrambe" if a else "nessuna"] += 1
        out[p] = per
    return out


def controlli_punteggio(inf: dict, lat: dict, mem: dict[str, dict], dirs: dict[str, Path]) -> dict[str, bool]:
    c = {"inferenza_conforme": inf.get("esito") == "conforme", "latenza_conforme": lat.get("esito") == "conforme",
         "latenza_metodo_completo": lat.get("formato") == FORMATO["latenza"],
         "adapter_registrato_in_inferenza_latenza_memoria": all(
             x["checkpoint"]["adapter_sha256"] == E.ADAPTER_SHA256 for x in (inf, lat, *mem.values()))}
    for k in E.CONDIZIONI:
        c[f"memoria_{k}_conforme"] = mem[k].get("esito") == "conforme" and mem[k].get("condizione") == k
        for p in E.PACCHETTI:
            rec = inf["pacchetti"][p]["condizioni"][k]
            f = dirs[k] / f"{p}-passo-{E.PASSO:06d}.jsonl"
            c[f"predizioni_{k}_{p}_registrate_in_inferenza"] = f.exists() and provenance.sha256_file(f) == rec["sha256"]
    uu = {(lat.get("gpu") or {}).get("uuid")} | {(m.get("gpu") or {}).get("uuid") for m in mem.values()}
    c["latenza_e_memoria_sulla_stessa_gpu"] = len(uu) == 1 and None not in uu
    c["memoria_un_processo_per_condizione"] = (mem["FP32"].get("job_id") == mem["BF16"].get("job_id") == lat.get("job_id")
                                               and (mem["FP32"].get("passo_slurm"), mem["FP32"].get("pid"))
                                               != (mem["BF16"].get("passo_slurm"), mem["BF16"].get("pid")))
    return c


def cmd_punteggio(args) -> int:
    import numpy as np

    import f1_architetture_punteggio as P
    import f1_continuazione_punteggio as fcp

    t0 = time.time()
    keys = P.carica_chiavi(args.chiave, args.chiave_pilota)
    strutt = S.struttura(keys)
    inf = json.loads((args.inferenza / "inferenza.json").read_text(encoding="utf-8"))
    lat = json.loads((args.costi / "latenza" / "latenza.json").read_text(encoding="utf-8"))
    mem = {k: json.loads((args.costi / f"memoria-{k}.json").read_text(encoding="utf-8")) for k in E.CONDIZIONI}
    dirs = {k: args.inferenza / k / "predizioni" for k in E.CONDIZIONI}
    res: dict = {"formato": FORMATO["punteggio"], "job_id": os.environ.get("SLURM_JOB_ID"),
                 "codice": provenance.code_identity(ROOT), "criterio": E.CRITERIO,
                 "file": {"inferenza": {"file": str(args.inferenza / "inferenza.json"), "job_id": inf.get("job_id")},
                          "latenza": {"file": str(args.costi / "latenza" / "latenza.json"), "job_id": lat.get("job_id"),
                                      "sha256": provenance.sha256_file(args.costi / "latenza" / "latenza.json")},
                          "memoria": {k: {"file": str(args.costi / f"memoria-{k}.json"), "job_id": m.get("job_id"),
                                          "pid": m.get("pid")} for k, m in mem.items()}}}
    c = controlli_punteggio(inf, lat, mem, dirs)
    res["archivio"] = archivio(args.archivio)
    c["predizioni_archiviate_registrate"] = res["archivio"]["ok"]
    val = {k: P.valuta_passo(pacchetti_predizioni(dirs[k]), keys) for k in E.CONDIZIONI}
    val["archivio"] = P.valuta_passo(pacchetti_predizioni(args.archivio), keys)
    for k, s in val.items():
        c[f"primario_completo_{k}"] = P.ha_primario(s)
        c[f"descrittivi_completi_{k}"] = "f1-sviluppo" in s and "elenco-sviluppo" in s and not s["incompleti"]
    res["completezza"] = {k: s["completezza"] for k, s in val.items()}
    if not all(c.values()):
        res.update(controlli=c, validi=False, lettura={"esito": "nessuna lettura: controlli non conformi",
                                                       "falliti": sorted(k for k, v in c.items() if not v)})
        return scrivi_punteggio(args.out, res, None)
    stime, cont = {}, {}
    for k, s in val.items():
        stime[k], cont[k] = P.stime_passo(s, keys, strutt)
    # riferimento: FP32 rigenerato; contro l'archivio ID per ID e contro il 32224
    rip = inf["fp32_contro_archivio"]
    res["riferimento_fp32"] = {
        "predizioni_identiche_all_archivio": rip["identiche"], "uguali": rip["uguali"], "righe": rip["righe"],
        "disaccordi": len(rip["disaccordi"]), "disaccordi_tutti_quasi_pareggi": rip["disaccordi_tutti_quasi_pareggi"],
        "punteggi_uguali_al_32224": {k: float(x) for k, x in stime["FP32"].items()} == E.PUNTEGGI_32224,
        "componenti_uguali_al_32224": {n: (v["totale_c"], v["totale_n"]) for n, v in cont["FP32"].items()} == E.COMPONENTI_32224,
        "punteggi_archivio": {k: float(x) for k, x in stime["archivio"].items()}}
    c["archivio_riproduce_il_32224"] = {k: float(x) for k, x in stime["archivio"].items()} == E.PUNTEGGI_32224
    coppia = {k: cont[k] for k in E.CONDIZIONI}
    rep, comp = S3.bootstrap_componenti(coppia)
    confronto = ((E.PROVA, E.RIFERIMENTO),)
    res["punteggi"] = {k: {q: float(x) for q, x in stime[k].items()} for k in E.CONDIZIONI}
    res["ic95_condizioni"] = {k: {q: [float(y) for y in np.percentile(rep[k][q], [2.5, 97.5])] for q in S.PUNTEGGI}
                              for k in E.CONDIZIONI}
    res["differenze"] = S.differenze(stime, rep, confronti=confronto)
    res["componenti"] = {n: {k: [cont[k][n]["totale_c"], cont[k][n]["totale_n"]] for k in E.CONDIZIONI} for n in strutt}
    res["differenze_componenti"] = S3.differenze_componenti(coppia, comp, confronto)
    st_stile = {k: S3.per_stile(S3.tassi_esatti(cont[k])) for k in E.CONDIZIONI}
    rep_stile = {k: S3.per_stile(comp[k]) for k in E.CONDIZIONI}
    res["per_stile"] = {k: {q: float(x) for q, x in st_stile[k].items()} for k in E.CONDIZIONI}
    res["differenze_per_stile"] = S3.differenze_stile(st_stile, rep_stile, confronto)
    cor = {k: esiti_per_id(val[k], keys) for k in E.CONDIZIONI}
    res["coordinate"] = E.coppie_coordinate({k: cor[k]["pilota-sviluppo"] for k in E.CONDIZIONI},
                                            strutt[S3.COORDINATE]["grappoli"])
    sol = {k: [all(cor[k]["pilota-sviluppo"][i] for i in g) for g in strutt[S3.COORDINATE]["grappoli"]] for k in E.CONDIZIONI}
    res["coordinate"]["coppie_solo_FP32"] = [g for g, a, b in zip(strutt[S3.COORDINATE]["grappoli"], sol["FP32"], sol["BF16"])
                                             if a and not b]
    res["coordinate"]["coppie_solo_BF16"] = [g for g, a, b in zip(strutt[S3.COORDINATE]["grappoli"], sol["FP32"], sol["BF16"])
                                             if b and not a]
    res["supplemento"] = {k: supplemento(val[k], keys) for k in (*E.CONDIZIONI, "archivio")}
    res["cambi_di_esito"] = cambi_esito(cor, keys)
    res["descrittivi"] = {k: {"f1-sviluppo": {q: val[k]["f1-sviluppo"][q] for q in ("media_compiti", "per_famiglia", "per_compito")},
                              "elenco": fcp.pubblico(val[k]["elenco-sviluppo"])} for k in E.CONDIZIONI}
    res["uscite_bf16_uguali_a_fp32"] = inf["bf16_contro_fp32"]
    # costi
    sint = lat["sintesi"]
    res["latenza"] = {k: {"ttft_s": sint[k]["ttft_s"]["mediana"], "ttft_ampiezza_s": sint[k]["ttft_s"]["ampiezza"],
                          "ttft_per_giro_s": sint[k]["ttft_s"]["per_giro"], "prefill_s": sint[k]["prefill_s"]["mediana"],
                          "prefill_ampiezza_s": sint[k]["prefill_s"]["ampiezza"],
                          "ttft_per_famiglia_s": sint[k]["ttft_s"]["per_famiglia"],
                          "prefill_per_famiglia_s": sint[k]["prefill_s"]["per_famiglia"],
                          "preparazione_mediana_s": sint[k]["preparazione_mediana_s"],
                          "encoder_e_proiettori_s": lat["encoder_e_proiettori"][k]["media_delle_mediane_s"],
                          "parametri_visivi_attivi": lat["condizioni"][k]["parametri_visivi_attivi"]}
                      for k in E.CONDIZIONI}
    res["latenza"]["FP32_meno_BF16_ms"] = {
        "ttft": (sint["FP32"]["ttft_s"]["mediana"] - sint["BF16"]["ttft_s"]["mediana"]) * 1000,
        "prefill": (sint["FP32"]["prefill_s"]["mediana"] - sint["BF16"]["prefill_s"]["mediana"]) * 1000,
        "per_famiglia_ttft": {f: (sint["FP32"]["ttft_s"]["per_famiglia"][f] - sint["BF16"]["ttft_s"]["per_famiglia"][f]) * 1000
                              for f in sint["FP32"]["ttft_s"]["per_famiglia"]}}
    res["latenza"]["riferimento_32223_C3"] = E.LATENZA_32223
    res["latenza"]["pareggi_esatti"] = lat["pareggi_esatti"]
    res["latenza"]["token_cronometrati"] = {k: {q: v[q] for q in ("misure", "uguali_a_generate")} | {"diversi": len(v["diversi"])}
                                            for k, v in lat["token_cronometrati"].items()}
    res["memoria"] = {k: {**mem[k]["memoria_gib"], "byte": mem[k]["memoria_byte"], "parametri_byte": mem[k]["parametri_byte"]}
                      for k in E.CONDIZIONI}
    res["memoria"]["FP32_meno_BF16_gib"] = {q: mem["FP32"]["memoria_gib"][q] - mem["BF16"]["memoria_gib"][q]
                                            for q in mem["FP32"]["memoria_gib"]}
    res["tempo_generazione_s"] = {k: {p: inf["pacchetti"][p]["condizioni"][k]["secondi"] for p in E.PACCHETTI}
                                  for k in E.CONDIZIONI}
    lt = {k: {"ttft": sint[k]["ttft_s"]["mediana"], "ampiezza": sint[k]["ttft_s"]["ampiezza"]} for k in E.CONDIZIONI}
    res["lettura"] = E.lettura({k: stime[k] for k in E.CONDIZIONI}, lt)
    res["differenze_con_ic95_lontano_da_zero"] = sorted(
        [q for q, v in res["differenze"]["BF16-FP32"].items() if v["ic95"][0] > 0 or v["ic95"][1] < 0]
        + [n for n, v in res["differenze_componenti"]["BF16-FP32"].items() if v["ic95"][0] > 0 or v["ic95"][1] < 0])
    res["controlli"], res["validi"] = c, all(c.values())
    per_id = []
    for p in ("pilota-sviluppo", "lettere-sviluppo", "mm-sviluppo", "mm-sviluppo-stile-nuovo", "supplemento-32090",
              "f1-sviluppo"):
        testi = {k: {q["id"]: q for q in val[k]["_preds"].get(p, [])} for k in E.CONDIZIONI} if p == "supplemento-32090" else None
        for kk in keys[p]:
            r = {"pacchetto": p, "id": kk["id"], "compito": kk.get("compito"), "coppia": kk.get("coppia"),
                 "famiglia": kk.get("famiglia") or kk.get("sorgente"), **{k: cor[k][p][kk["id"]] for k in E.CONDIZIONI}}
            if testi:
                r["uscite"] = {k: {q: testi[k][kk["id"]][q] for q in ("testo", "eos", "token_generati")} for k in E.CONDIZIONI}
            per_id.append(r)
    res["durata_s"] = round(time.time() - t0, 1)
    return scrivi_punteggio(args.out, res, per_id)


def scrivi_punteggio(out: Path, res: dict, per_id: list[dict] | None) -> int:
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


def tabella(res: dict) -> str:
    if not res.get("validi"):
        return "Punteggio non valido: " + ", ".join(res.get("lettura", {}).get("falliti", [])) + "\n"
    pt = lambda x: f"{100 * x:.2f}"  # noqa: E731
    d = res["differenze"]["BF16-FP32"]
    righe = ["| Misura | FP32 | BF16 | BF16 − FP32 [IC95] |", "| --- | --- | --- | --- |"]
    for q in ("primario",) + S.FAMIGLIE + ("sensibilita_esposizioni",):
        righe.append(f"| {q} | {pt(res['punteggi']['FP32'][q])} | {pt(res['punteggi']['BF16'][q])} | "
                     f"{100 * d[q]['differenza']:+.2f} [{100 * d[q]['ic95'][0]:+.2f}; {100 * d[q]['ic95'][1]:+.2f}] |")
    for n, v in res["differenze_componenti"]["BF16-FP32"].items():
        a, b = v["FP32"], v["BF16"]
        righe.append(f"| {n} | {a[0]}/{a[1]} | {b[0]}/{b[1]} | {100 * v['differenza']:+.2f} "
                     f"[{100 * v['ic95'][0]:+.2f}; {100 * v['ic95'][1]:+.2f}] |")
    co = res["coordinate"]
    righe.append(f"\nCoordinate del pilota: FP32 {co['FP32']}/150, BF16 {co['BF16']}/150; solo FP32 {co['solo_FP32']}, "
                 f"solo BF16 {co['solo_BF16']}, entrambe {co['entrambe']}, nessuna {co['nessuna']}.")
    for k in E.CONDIZIONI:
        s = res["supplemento"][k]
        righe.append(f"{k}: PlotQA {s['plotqa']['corrette']}/{s['plotqa']['n']}, UniMER {s['unimer']['corrette']}/"
                     f"{s['unimer']['n']} (senza EOS al limite di 32 token: {s['unimer']['senza_eos_al_limite_di_32_token']}).")
    la, me = res["latenza"], res["memoria"]
    righe.append("\n| Costo | FP32 | BF16 | FP32 − BF16 |\n| --- | --- | --- | --- |")
    righe.append(f"| TTFT (ms, variabilità) | {la['FP32']['ttft_s'] * 1000:.2f} ({la['FP32']['ttft_ampiezza_s'] * 1000:.2f}) | "
                 f"{la['BF16']['ttft_s'] * 1000:.2f} ({la['BF16']['ttft_ampiezza_s'] * 1000:.2f}) | "
                 f"{la['FP32_meno_BF16_ms']['ttft']:+.2f} |")
    righe.append(f"| prefill (ms) | {la['FP32']['prefill_s'] * 1000:.2f} | {la['BF16']['prefill_s'] * 1000:.2f} | "
                 f"{la['FP32_meno_BF16_ms']['prefill']:+.2f} |")
    for q, nome in (("dopo_il_caricamento_allocata", "allocata dopo il caricamento (GiB)"),
                    ("picco_inferenza_allocata", "picco allocato in inferenza (GiB)"),
                    ("dopo_il_caricamento_riservata", "riservata dopo il caricamento (GiB)"),
                    ("picco_inferenza_riservata", "picco riservato in inferenza (GiB)")):
        righe.append(f"| {nome} | {me['FP32'][q]:.3f} | {me['BF16'][q]:.3f} | {me['FP32_meno_BF16_gib'][q]:+.3f} |")
    righe.append(f"\nLettura registrata: {res['lettura']['motivo']}.")
    return "\n".join(righe) + "\n"


# ---------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    spec = {"verifica": ("--checkpoint", "--archivio", "--dati", "--insiemi", "--campione-latenza", "--chiave",
                         "--chiave-pilota", "--punteggio-32224", "--out"),
            "collaudo": ("--checkpoint", "--archivio", "--dati", "--insiemi", "--campione", "--out"),
            "inferenza": ("--checkpoint", "--archivio", "--dati", "--insiemi", "--out"),
            "memoria": ("--checkpoint", "--dati", "--campione", "--out"),
            "latenza": ("--checkpoint", "--dati", "--campione", "--out"),
            "punteggio": ("--inferenza", "--costi", "--archivio", "--chiave", "--chiave-pilota", "--out")}
    for nome, opzioni in spec.items():
        p = sub.add_parser(nome)
        for o in opzioni:
            p.add_argument(o, type=Path, required=True)
        if nome == "memoria":
            p.add_argument("--condizione", choices=E.CONDIZIONI, required=True)
        if nome == "latenza":
            p.add_argument("--prova", action="store_true")
    args = ap.parse_args(argv)
    return {"verifica": cmd_verifica, "collaudo": cmd_collaudo, "inferenza": cmd_inferenza, "memoria": cmd_memoria,
            "latenza": cmd_latenza, "punteggio": cmd_punteggio}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
