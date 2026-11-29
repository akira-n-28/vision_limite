#!/usr/bin/env python3
"""Collaudo minimo di inferenza: un solo forward di Limite 1B - Violetto su GPU, offline, con venvs/current.

Carica dallo snapshot locale fissato (limite_code.SOURCE_REVISION) il tokenizer, come Qwen2Tokenizer e non
AutoTokenizer (CLAUDE.md), e il checkpoint, col codice del modello dalla copia verificata in
third_party/limite-modeling (niente trust_remote_code). Esegue un forward su una frase breve con model.eval() e
torch.inference_mode() e controlla:
- modello (parametri e buffer), input e logits su CUDA;
- forma dei logits (1, T, vocab_size): T token della frase, vocab_size della config uguale alle uscite di lm_head;
- tutti i valori dei logits finiti.
Controlla anche che il job sia offline e l'identità dei pesi: sha256 di model.safetensors uguale al nome del suo blob
nella cache HF. Scrive un rapporto JSON nuovo (--out) ed esce con 1 se un controllo fallisce o c'è un errore.

Solo in un job GPU (slurm/forward_smoke.sbatch), mai sul frontend.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from limite_vl import limite_code, provenance  # noqa: E402

SNAPSHOT = ROOT / "hf/hub/models--paradigma-inc--limite-1b-violetto/snapshots" / limite_code.SOURCE_REVISION
TEXT = "The sum of the interior angles of a triangle is 180 degrees."
REQUIRED = ("offline", "revisione", "pesi", "tokenizer_class", "cuda_disponibile", "modello_su_cuda", "modello_in_eval",
            "input_su_cuda", "logits_su_cuda", "forma_logits", "logits_finiti", "inference_mode")


def nvidia_smi() -> list[dict]:
    fields = ("name", "driver_version", "memory.total")
    out = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout
    return [dict(zip(fields, (x.strip() for x in line.split(",")))) for line in out.splitlines() if line.strip()]


def run(args: argparse.Namespace, report: dict, check) -> None:
    offline = {v: os.environ.get(v) for v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
    check("offline", all(x == "1" for x in offline.values()), json.dumps(offline))

    snapshot = Path(args.model)
    weights = snapshot / "model.safetensors"
    blob = weights.resolve()
    report["checkpoint"] = {"repo": limite_code.SOURCE_REPO, "revisione": snapshot.name, "snapshot": str(snapshot),
                            "pesi": {"blob": blob.name, "byte": weights.stat().st_size}}
    check("revisione", snapshot.name == limite_code.SOURCE_REVISION,
          f"{limite_code.SOURCE_REPO}@{snapshot.name}, atteso {limite_code.SOURCE_REVISION}")
    digest = provenance.sha256_file(weights)
    report["checkpoint"]["pesi"]["sha256"] = digest
    check("pesi", digest == blob.name, f"sha256 di model.safetensors {digest[:16]}…, blob {blob.name[:16]}…")
    tok_class = json.loads((snapshot / "tokenizer_config.json").read_text(encoding="utf-8")).get("tokenizer_class")
    check("tokenizer_class", tok_class == "Qwen2Tokenizer", f"{tok_class}")

    import torch
    import transformers
    from transformers import Qwen2Tokenizer

    report["versioni"] = {"python": sys.version.split()[0], "torch": torch.__version__,
                          "torch_cuda": torch.version.cuda, "transformers": transformers.__version__}
    if not check("cuda_disponibile", torch.cuda.is_available(), f"{torch.cuda.device_count()} GPU visibili a torch"):
        raise RuntimeError("CUDA non disponibile: nessun forward")
    device = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(device)
    report["gpu"] = {"nome": props.name, "capability": f"{props.major}.{props.minor}", "memoria_byte": props.total_memory,
                     "nvidia_smi": nvidia_smi()}
    print(f"GPU: {props.name}; nvidia-smi: {report['gpu']['nvidia_smi']}", flush=True)
    torch.manual_seed(0)

    tokenizer = Qwen2Tokenizer.from_pretrained(str(snapshot), local_files_only=True)
    modeling = limite_code.load()  # verifica gli sha256 della copia del codice
    model = modeling.LimiteForCausalLM.from_pretrained(str(snapshot), local_files_only=True, dtype=torch.bfloat16,
                                                       attn_implementation="sdpa")
    model.to(device)
    model.eval()
    input_ids = tokenizer(args.text, return_tensors="pt")["input_ids"].to(device)
    with torch.inference_mode():
        # use_cache=False esplicito: la config di Limite non definisce use_cache (CLAUDE.md, job 29377)
        logits = model(input_ids=input_ids, use_cache=False).logits
        finite = bool(torch.isfinite(logits).all().item())
        lo, hi, mean = (float(x) for x in (logits.min().item(), logits.max().item(), logits.mean().item()))
        next_id = int(logits[0, -1].argmax().item())
    torch.cuda.synchronize(device)

    tensors = list(model.named_parameters()) + list(model.named_buffers())
    off_cuda = [name for name, t in tensors if t.device.type != "cuda"]
    vocab = int(model.config.vocab_size)
    expected = (1, int(input_ids.shape[1]), vocab)
    report["forward"] = {
        "testo": args.text, "token": int(input_ids.shape[1]), "input_ids": input_ids[0].tolist(),
        "dtype_pesi": str(next(model.parameters()).dtype), "dtype_logits": str(logits.dtype),
        "forma_logits": list(logits.shape), "min": lo, "max": hi, "media": mean,
        "prossimo_token": {"id": next_id, "testo": tokenizer.decode([next_id])},
        "memoria_max_byte": torch.cuda.max_memory_allocated(device),
    }
    check("modello_su_cuda", not off_cuda,
          f"{len(tensors)} tensori (parametri e buffer) su CUDA tranne {len(off_cuda)}: {off_cuda[:5]}")
    check("modello_in_eval", not any(m.training for m in model.modules()), f"model.training={model.training}")
    check("input_su_cuda", input_ids.is_cuda, f"input_ids {tuple(input_ids.shape)} su {input_ids.device}")
    check("logits_su_cuda", logits.is_cuda, f"logits su {logits.device}, {logits.dtype}")
    check("forma_logits", tuple(logits.shape) == expected and model.lm_head.out_features == vocab,
          f"{tuple(logits.shape)}, attesa {expected}; lm_head {model.lm_head.out_features} uscite")
    check("logits_finiti", finite, f"tutti finiti: {finite}; min {lo:.6g}, max {hi:.6g}, media {mean:.6g}")
    check("inference_mode", logits.is_inference(), f"logits.is_inference()={logits.is_inference()}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(SNAPSHOT), help="snapshot di Violetto nella cache HF locale")
    ap.add_argument("--text", default=TEXT, help="frase breve per il forward")
    ap.add_argument("--out", required=True, help="rapporto JSON (file nuovo)")
    args = ap.parse_args()
    out = Path(args.out)
    provenance.refuse_existing(out)

    checks: list[dict] = []

    def check(name: str, ok: bool, detail: str) -> bool:
        checks.append({"controllo": name, "ok": bool(ok), "dettaglio": detail})
        print(f"{'ok' if ok else 'NO'}  {name}: {detail}", flush=True)
        return bool(ok)

    report: dict = {"job_id": os.environ.get("SLURM_JOB_ID"), "nodo": os.uname().nodename,
                    "codice": provenance.code_identity(ROOT)}
    try:
        run(args, report, check)
    except Exception as exc:  # il rapporto registra l'errore e l'uscita è 1
        report["errore"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    report["controlli"] = checks
    done = {c["controllo"] for c in checks}
    missing = [name for name in REQUIRED if name not in done]
    ok = "errore" not in report and not missing and all(c["ok"] for c in checks)
    report["controlli_non_eseguiti"] = missing
    report["esito"] = "conforme" if ok else "non conforme"
    provenance.write_new_json(out, report)
    print(f"ESITO: {report['esito']} ({sum(c['ok'] for c in checks)} controlli superati su {len(REQUIRED)};"
          f" non eseguiti: {missing or 'nessuno'}) -> {out}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
