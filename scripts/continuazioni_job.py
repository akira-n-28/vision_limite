"""Ingresso offline. Solo dati, tokenizer, collator e riscontro indipendente."""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import matplotlib
from matplotlib.font_manager import findfont
import numpy
import PIL
import torch
import transformers

import sviluppo_job as J
from matrice_catena import checkout
import continuazioni_dati as B
import continuazioni_contratto as T
from continuazioni_grafici import CONFIG2 as CONFIG, V2 as CFG, P, esigi, originale

OPS = ["mv-p2-dati","mv-p2-token","mv-p2-spazio","mv-p2-diretto","mv-p2-c3","mv-p2-memoria","mv-p2-fine"]
DURATE = [65,45,25,54,54,54,25]
LIMITI = [f"{n//60:02}:{n%60:02}:00" for n in DURATE]
LEDGER = "38838e88c0b62696665556ab882bc3b6c81647711d4d0c91d0f323c2c0488dcb"
RIGHE = 1959
PIANO = P.sha256_file(CONFIG)


def barriera(op,out,sha,ids):
    checkout()
    e = os.environ
    n = OPS.index(op)
    esigi(n<2 and J.A.guardia.git("rev-parse","HEAD^{tree}").decode().strip()==e["R2_TREE"],"albero")
    esigi(out==J.ROOT/e["SLURM_JOB_ID"] and out.resolve()==out and len(ids)==n and
          Path.cwd()==J.ROOT.parents[1] and e["OUTPUT_ROOT"]==str(J.ROOT.parent)
          and e["SEED"]==str(CFG["seme"]) and e["CONFIG_PATH"]==str(CONFIG)
          and sha==e["C3_SHA"] and op==e["SLURM_JOB_NAME"]
          and all(i.isdigit() for i in ids) and len(set([*ids,out.name]))==n+1
          and e["HF_HUB_OFFLINE"]==e["TRANSFORMERS_OFFLINE"]=="1"
          and not e.get("SLURM_JOB_GPUS") and not e.get("SLURM_STEP_GPUS")
          and not torch.cuda.is_initialized() and e["RUN_PYTHON"]==sys.executable,"CPU o ambiente")
    line = subprocess.check_output(["scontrol","show","job","-o",out.name],text=True)
    job = dict(k.split("=",1) for k in line.split() if "=" in k)
    attesi = dict(Comment=sha,Partition="mat",Account="castelnuovo",QOS="castelnuovo_qos",
                  JobName=op,TimeLimit=LIMITI[n],Restarts="0",Requeue="0",WorkDir=str(Path.cwd()))
    tres = dict(t.split("=") for t in job["AllocTRES"].split(","))
    esigi(all(job[k]==v for k,v in attesi.items()) and tres["cpu"]=="8" and tres["mem"]=="64G"
          and int(tres.get("gres/gpu",0))==0 and int(e["SLURM_CPUS_PER_TASK"])==8,"Slurm")
    links = J.legami(sha,ids,ops=OPS,firma=PIANO,ledger=LEDGER,righe=RIGHE,limite="preparazione-8471fb9")
    return links,dict(attesi,AllocTRES=job["AllocTRES"],ReqTRES=job["ReqTRES"])


def main(op,sha,ids):
    start = time.monotonic()
    out = J.ROOT/os.environ["SLURM_JOB_ID"]
    links,risorse = barriera(op,out,sha,ids)
    tmp = out.with_name("."+out.name+".part")
    P.refuse_existing(out,tmp)
    tmp.mkdir()
    ambiente = dict(python=platform.python_version(),torch=str(torch.__version__),
        transformers=transformers.__version__,pillow=PIL.__version__,numpy=numpy.__version__,agg=matplotlib.__version__,
        font={n:P.file_entry(Path(findfont(n))) for n in ("DejaVu Sans","DejaVu Serif")})
    ref = originale(J.ROOT,33636,"ambiente.json")
    esigi(all(ref[k]==v for k,v in ambiente.items()),"versioni e font 33636")
    P.write_new_json(tmp/"ambiente.json",dict(ambiente,nodo=platform.node(),python_path=sys.executable))
    P.write_new_json(tmp/"protocollo.json",CFG)
    print(sha,op,ids,risorse,ambiente,flush=True)
    if op==OPS[0]:
        with ProcessPoolExecutor(max_workers=8) as pool:
            stats = B.produci_v2(J.ROOT,tmp,pool)
    elif op==OPS[1]:
        stats = T.simula_v2(J.ROOT/ids[0],tmp,B.leggi_json(J.ROOT/"33653/contratto.json"))
    esigi(sum(f.stat().st_blocks*512 for f in tmp.rglob("*")) < 2**31,"spazio preparazione")
    esigi(barriera(op,out,sha,ids)==(links,risorse),"mutazione")
    files = {k:dict(f,path=str(out/k)) for k,f in J.prodotti(tmp).items()}
    P.write_new_json(tmp/"indice.json",dict(job=out.name,op=op,sha=sha,ok=True,precedenti=links,
        piano=PIANO,seme=CFG["seme"],ledger=LEDGER,slurm=risorse,files=files,stats=stats,
        secondi=time.monotonic()-start))
    P.refuse_existing(out)
    tmp.rename(out)
    print("indice",out,P.sha256_file(out/"indice.json"),flush=True)


if __name__=="__main__":
    main(sys.argv[1],sys.argv[2],sys.argv[3:])
