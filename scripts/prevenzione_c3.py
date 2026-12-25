"""Ingresso della sola catena tecnica. Nessuna modalità di addestramento."""
from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path

import prevenzione_riserve as R


def main(op, out, ids):
    R.D.pilota.nel_job(op)
    esigi = R.esigi
    esigi(out==R.ROOT/"outputs/recupero-c3"/os.environ["SLURM_JOB_ID"] and not out.exists(),"uscita")
    esigi(all(s.isdecimal() for s in ids),"job")
    esigi(os.environ["HF_HUB_OFFLINE"]=="1" and os.environ["TRANSFORMERS_OFFLINE"]=="1","offline")
    esigi(os.environ["SEED"]==str(R.A.SEME),"seme")
    args = [out.parent/j for j in ids]
    gpu = op in ("prev-zero","prev-calibra")
    esigi(gpu==bool(os.environ.get("SLURM_JOB_GPUS")),"risorse")
    print(op,ids,sys.version,sys.executable,R.D.pilota.versioni_librerie(),flush=True)
    t = time.monotonic()
    if op=="prev-riserve":
        f = R.riserve
    elif op=="prev-dati":
        from prevenzione_dati import produzione as f
    elif op=="prev-pacchetti":
        from prevenzione_piano import pacchetti as f
    elif op=="prev-verifica":
        from prevenzione_cpu import verifica as f
    elif op=="prev-tecnica":
        from prevenzione_tecnica import prepara as f
    elif op=="prev-zero":
        from prevenzione_zero import inferenza as f
    elif op=="prev-calibra":
        from prevenzione_calibrazione import calibra as f
    elif op=="prev-esito":
        from prevenzione_esito import verifica as f
    else:
        raise ValueError(op)
    f(out,*args)
    files = {p.stat().st_ino:p.stat().st_size for p in out.rglob("*") if p.is_file()}
    print("RISORSE",json.dumps(dict(secondi=time.monotonic()-t,byte=sum(files.values()),
          rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          rss_figlio_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)),flush=True)


if __name__=="__main__":
    main(sys.argv[1],Path(sys.argv[2]),sys.argv[3:])
