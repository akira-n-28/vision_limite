"""Funzioni dell'encoder SigLIP2 in BF16 sul checkpoint C3 (docs/SCHEDA_PILOTA_1.md §24) che scripts/f1_efficienza.py
(§25) riusa: identità del checkpoint e della config registrata di C3, lotto e forward con la cache, percorso visivo
osservato con gli hook (feature dell'encoder e post_layernorm, ingressi e uscite dei proiettori, norm, logit), elementi
dei pesi per dtype, identità della GPU, pacchetti di sviluppo e predizioni archiviate, esiti per ID, tempo di encoder e
proiettori. Le definizioni registrate sono in limite_vl.f1_encoder_bf16 (E).

Modulo senza riga di comando. I sottocomandi del confronto FP32/BF16 (verifica, collaudo, inferenza, memoria, latenza
e punteggio, job 32236-32240) e i launcher slurm/f1_encoder_bf16_*.sbatch si leggono alla revisione 20d5672, per
esempio con `git show 20d5672:scripts/f1_encoder_bf16.py`.
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from limite_vl import f1_encoder_bf16 as E  # noqa: E402
from limite_vl import f1_valutazione as V  # noqa: E402
from limite_vl import provenance  # noqa: E402

ADAPTER = "vl_adapter.safetensors"
CHIAVI_LOTTO = ("input_ids", "attention_mask", "pixel_values", "pixel_attention_mask", "spatial_shapes")
# esiti 0/1 per ID confrontati fra le condizioni: componenti del primario e del supplemento e sviluppo v4
ESITI_PER_ID = V.COMPONENTI + ("f1-sviluppo",)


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


def elementi_per_dtype(params) -> dict[str, int]:
    out: dict[str, int] = {}
    for p in params:
        out[str(p.dtype)] = out.get(str(p.dtype), 0) + p.numel()
    return dict(sorted(out.items()))


def stampa_esito(c: dict, esito: str, path: Path) -> int:
    for k, ok in c.items():
        print(("ok   " if ok else "FAIL ") + k, flush=True)
    print(f"ESITO: {esito} -> {path}", flush=True)
    return 0 if esito == "conforme" else 1


def identita_gpu(res: dict) -> None:
    import torch

    import pilota1_addestramento as trainer

    res.update({"nodo": platform.node(), "codice": provenance.code_identity(ROOT), "gpu": trainer.gpu(),
                "versioni": {"torch": torch.__version__, "cuda": torch.version.cuda},
                "tf32_globale": {"matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32},
                "gpu_dei_run_32162_32224": E.GPU_RUN})
    res["stessa_gpu_dei_run"] = (res["gpu"] or {}).get("uuid") == E.GPU_RUN


# ---------------------------------------------------------------- dati e tempi

def pacchetti_sviluppo(dati_f1: Path, insiemi: Path) -> dict:
    """(righe, immagini, identità) dei sette pacchetti di sviluppo, nell'ordine di E.PACCHETTI."""
    import pilota1_addestramento as trainer

    out = {}
    for p in E.PACCHETTI:
        if "riservato" in p:
            raise ValueError(f"pacchetto {p!r}: il riservato resta chiuso")
        out[p] = trainer.pacchetto_valutazione(p, dati_f1, insiemi)
    return out


def leggi_archivio(predizioni_dir: Path, p: str) -> list[dict]:
    from limite_vl import pilota1_dati as D

    return D.leggi_jsonl(predizioni_dir / f"{p}-passo-{E.PASSO:06d}.jsonl")


def pacchetti_predizioni(cartella: Path) -> dict[str, Path]:
    return {p: cartella / f"{p}-passo-{E.PASSO:06d}.jsonl" for p in E.PACCHETTI}


def tempo_encoder(model, batch: dict, sync) -> float:
    import torch

    sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        model.encode_visual(batch["pixel_values"], batch["pixel_attention_mask"], batch["spatial_shapes"])
    sync()
    return time.perf_counter() - t0
