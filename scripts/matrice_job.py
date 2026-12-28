"""Due fasi offline, ciascuna pubblicata con un solo rename."""
import os
from pathlib import Path
import platform
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
import torch
import transformers
import PIL
import matplotlib
from matplotlib.font_manager import findfont

import matrice_ricette as R
import matrice_pannello as M
import matrice_ingressi as I
import matrice_esiti as V
import matrice_storico as H
import sviluppo_job as J
from matrice_ricette import esigi, P, A, Z

OPS = ["mv-mat-dati","mv-mat-verifica"]


def barriera(op,out,ids):
    e = os.environ
    sha = e["C3_SHA"]
    esigi(op==e["SLURM_JOB_NAME"] and len(ids)==OPS.index(op) and all(j.isdigit() for j in ids) and
          out==J.ROOT/e["SLURM_JOB_ID"] and out.resolve()==out and out.name not in ids
          and Path(e["OUTPUT_ROOT"])==J.ROOT.parent and e["CONFIG_PATH"]==str(M.CONFIG)
          and e["SEED"]==str(M.SEME) and e["HF_HUB_OFFLINE"]==e["TRANSFORMERS_OFFLINE"]=="1"
          and 0<int(e["SLURM_CPUS_PER_TASK"])<=8 and 0<int(e["SLURM_MEM_PER_NODE"])<=65536
          and not e.get("SLURM_JOB_GPUS") and not e.get("SLURM_STEP_GPUS")
          and e.get("SLURM_RESTART_COUNT","0")=="0" and not torch.cuda.is_initialized(),"job CPU")
    A.assenti()
    return J.legami(sha,ids,ops=OPS,firma=P.sha256_file(M.CONFIG),ledger=R.LEDGER,righe=1918,
                    limite="matrice-preparazione")


def main(op,out,ids):
    start = time.monotonic()
    links = barriera(op,out,ids)
    tmp = out.with_name("."+out.name+".part")
    P.refuse_existing(out,tmp)
    tmp.mkdir()
    def arch(j):
        return J.ROOT/j
    if op==OPS[0]:
        R.origini(arch,tmp,True)
        print("Origini e catene RMS verificate",flush=True)
        for c in Z.CELLE:
            Z.verifica_file(c,R.leggi_json(tmp/"equivalenza.json")[c]["finali"],stato=True)
        resa = M.prepara(J.ROOT,tmp/"pannello")
        print("Pannello",resa["stato"],resa["per_tipo"],flush=True)
    else:
        pre = arch(ids[0])
        panel = pre/"pannello"
        resa = M.rileggi(panel)
        R.verifica_cpu(J.ROOT,tmp,pre)
        proc = I.L.processore()
        ctx = R.leggi_json(A.caricamento.snapshot_violetto()/"config.json")["max_position_embeddings"]
        report = I.statici(panel,tmp,[A.caricamento.processore("siglip2",None),proc],ctx)
        P.write_new_json(tmp/"ingressi.json",report)
        print("Ingressi statici",report,flush=True)
        fam = M.leggi(panel/"famiglie.jsonl")
        if fam:
            ordine,idx = V.indici(fam)
            P.write_new_json(tmp/"ordine.json",ordine)
            np.save(tmp/"bootstrap.npy",idx,allow_pickle=False)
        H.riscontro(arch,tmp,proc)
        for c in Z.CELLE:
            Z.verifica_file(c,R.leggi_json(pre/"equivalenza.json")[c]["finali"])
        R.S.zero(J.ROOT)
        A.controlla_prep(arch("33551"))
    P.write_new_json(tmp/"ambiente.json",dict(python=platform.python_version(),torch=str(torch.__version__),
        transformers=transformers.__version__,pillow=PIL.__version__,numpy=np.__version__,agg=matplotlib.__version__,
        font={n:P.file_entry(Path(findfont(n))) for n in ("DejaVu Sans","DejaVu Serif")},
        seed=M.SEME,piano=20261225,cuda_inizializzata=torch.cuda.is_initialized()))
    esigi(barriera(op,out,ids)==links,"predecessore mutato")
    files = {k:dict(f,path=str(out/k)) for k,f in J.prodotti(tmp).items()}
    P.write_new_json(tmp/"indice.json",dict(job=out.name,op=op,sha=os.environ["C3_SHA"],ok=True,
        precedenti=links,piano=P.sha256_file(M.CONFIG),files=files,secondi=time.monotonic()-start,
        pannello=resa["stato"],per_tipo=resa["per_tipo"],ledger=R.LEDGER,storico=R.FINE))
    P.refuse_existing(out)
    tmp.rename(out)
    print("indice",out,P.sha256_file(out/"indice.json"),flush=True)


if __name__=="__main__":
    main(sys.argv[1],Path(sys.argv[2]),sys.argv[3:])
