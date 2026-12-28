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
import sviluppo_job as J
from matrice_ricette import esigi, P, A, Z

OPS = ["mv-mat-estendi","mv-mat-controllo"]
LEDGER = "7491e6780d8da6880fd2d4910310ea56b1e21e1b37d07692665bf127405b55af"
PIANO = "9ea0665ca6df54df0f884d351428e3ff0db5f77c2425cb388881bb7571bc67e2"


def barriera(op,out,ids):
    e = os.environ
    sha = e["C3_SHA"]
    esigi(op==e["SLURM_JOB_NAME"] and len(ids)==OPS.index(op) and all(j.isdigit() for j in ids) and
          out==J.ROOT/e["SLURM_JOB_ID"] and out.resolve()==out and out.name not in ids
          and Path(e["OUTPUT_ROOT"])==J.ROOT.parent and e["CONFIG_PATH"]==str(M.ESTENSIONE)
          and e["SEED"]==str(M.SEME) and e["HF_HUB_OFFLINE"]==e["TRANSFORMERS_OFFLINE"]=="1"
          and 0<int(e["SLURM_CPUS_PER_TASK"])<=8 and 0<int(e["SLURM_MEM_PER_NODE"])<=65536
          and not e.get("SLURM_JOB_GPUS") and not e.get("SLURM_STEP_GPUS")
          and e.get("SLURM_RESTART_COUNT","0")=="0" and not torch.cuda.is_initialized(),"job CPU")
    esigi(P.sha256_file(M.ESTENSIONE)==PIANO and P.sha256_file(M.CONFIG)==M.PIANO["protocollo"],
          "protocollo di estensione")
    A.assenti()
    return J.legami(sha,ids,ops=OPS,firma=PIANO,ledger=LEDGER,righe=1920,
                    limite="matrice-completamento")


def main(op,out,ids):
    start = time.monotonic()
    links = barriera(op,out,ids)
    tmp = out.with_name("."+out.name+".part")
    P.refuse_existing(out,tmp)
    tmp.mkdir()
    ambiente = dict(python=platform.python_version(),torch=str(torch.__version__),
        transformers=transformers.__version__,pillow=PIL.__version__,numpy=np.__version__,agg=matplotlib.__version__,
        font={n:P.file_entry(Path(findfont(n))) for n in ("DejaVu Sans","DejaVu Serif")},
        seed=M.SEME,piano=20261225,cuda_inizializzata=torch.cuda.is_initialized())
    M.autentica(J.ROOT)
    for j in M.PIANO["indici"]:
        esigi(ambiente==R.leggi_json(J.ROOT/j/"ambiente.json"),"ambiente o font "+j)
    P.write_new_json(tmp/"ambiente.json",ambiente)
    P.write_new_json(tmp/"protocollo.json",dict(origine=M.PROTOCOLLO,estensione=M.PIANO))
    if op==OPS[0]:
        resa = M.completa(J.ROOT,tmp)
        print("Pannello",resa["stato"],resa["per_tipo"],flush=True)
    else:
        pre = J.ROOT/ids[0]
        panel = pre/"pannello"
        resa = M.verifica_estensione(J.ROOT,pre)
        idx = R.leggi_json(pre/"indice.json")
        esigi(idx["per_tipo"]==resa["per_tipo"] and idx["pannello"]==resa["stato"] and
              idx["origini"]==M.PIANO["indici"] and idx["ledger"]==LEDGER and
              idx["seme"]==M.SEME,"provenienza")
        proc = I.L.processore()
        ctx = R.leggi_json(A.caricamento.snapshot_violetto()/"config.json")["max_position_embeddings"]
        report = I.statici(panel,tmp,[A.caricamento.processore("siglip2",None),proc],ctx)
        P.write_new_json(tmp/"ingressi.json",report)
        print("Ingressi statici",report,flush=True)
        fam = M.leggi(panel/"famiglie.jsonl")
        P.write_new_json(tmp/"analisi.json",V.ricampionamenti(fam,tmp))
    riferimenti = R.leggi_json(J.ROOT/"33634/equivalenza.json")
    for c in Z.CELLE:
        ck = riferimenti[c]["finali"]
        Z.verifica_file(c,ck)
        esigi((J.destinazione(c)/"checkpoint/ULTIMO").read_text().strip()=="passo-008192",c)
    M.autentica(J.ROOT)
    esigi(barriera(op,out,ids)==links,"predecessore mutato")
    files = {k:dict(f,path=str(out/k)) for k,f in J.prodotti(tmp).items()}
    P.write_new_json(tmp/"indice.json",dict(job=out.name,op=op,sha=os.environ["C3_SHA"],ok=True,
        precedenti=links,piano=PIANO,seme=M.SEME,protocollo=M.PIANO["protocollo"],
        origini=M.PIANO["indici"],geometrie=M.D.INDICI[33486],tecnico=resa["per_tipo"]<16,
        files=files,secondi=time.monotonic()-start,
        pannello=resa["stato"],per_tipo=resa["per_tipo"],ledger=LEDGER,storico=R.FINE))
    P.refuse_existing(out)
    tmp.rename(out)
    print("indice",out,P.sha256_file(out/"indice.json"),flush=True)


if __name__=="__main__":
    main(sys.argv[1],Path(sys.argv[2]),sys.argv[3:])
