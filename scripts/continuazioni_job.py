"""Ingresso offline. Solo dati, tokenizer, collator e riscontro indipendente."""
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
DURATE = [20,45,25,54,54,54,25]
LIMITI = [f"{n//60:02}:{n%60:02}:00" for n in DURATE]
LEDGER = "c96a67f92b48755083d886a22478a62d27c0bd1f0ba6bf7c5ecb2957bc2abbf2"
RIGHE = 1960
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
        stats = B.recupera_v2(J.ROOT,tmp)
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


from continuazioni_grafici import CONFIG3,SCI,leggi_json,leggi
from limite_vl import calibrazione as S,stato_tecnico as ST

CATENA = ["mv-sc-"+k for k in ("dati","token","spazio","c3","memoria","diretto","controllo","intermedia","esiti")]
MINUTI = [55,48,44,120,120,120,40,180,15]
ORDINE = {"c3":["R0","R1","R2"],"memoria":["R1","R0","R2"],"diretto":["R1","R2","R0"]}
FIRMA = P.sha256_file(CONFIG3)
BASE = "a3c622b2d0a697d3cc88b50e1a074196845c1de06eeacefc42deb13025932795"


def guardia(*, replay=None, copie=None):
    e = os.environ
    op,sha,job = e["SLURM_JOB_NAME"],e["C3_SHA"],e["SLURM_JOB_ID"]
    ids = e["TR_PRIOR"].split(":")[1:]
    if copie:
        ops,minuti = copie["operazioni"],copie["minuti"]
        i = ops.index(op)
        tensori = op=="mv-nm-tensori"
        gpu = tensori or i==1
        config = Path("config/normuon_confronto.json" if tensori else "config/architetture_tecnica.json")
        seme = copie["training"]
        firma,base,righe,limite = P.sha256_file(config),copie["ledger"],copie["righe"],copie["radice"]
    elif replay:
        ops,minuti = replay["operazioni"],replay["minuti"]
        i = ops.index(op)
        gpu = 1<=i<=4
        config,seme = Path("config/replay_immagini.json"),replay["training"]
        firma,base,righe,limite = P.sha256_file(config),replay["ledger"],1981,S.REPLAY
    else:
        ops,minuti = CATENA,MINUTI
        i = ops.index(op)
        gpu = i in (3,4,5,7)
        config,seme = CONFIG3,SCI["seme"]
        firma,base,righe,limite = FIRMA,BASE,1967,S.SCIENZA
    esigi(e["SEED"]==str(seme) and e["CONFIG_PATH"]==str(config) and
          Path.cwd()==J.ROOT.parents[1] and e["OUTPUT_ROOT"]==str(J.ROOT.parent) and
          e["RUN_PYTHON"]==sys.executable and e["HF_HUB_OFFLINE"]==e["TRANSFORMERS_OFFLINE"]=="1"
          and len(ids)==i and len(set(ids+[job]))==i+1 and all(j.isdigit() for j in ids+[job]),"ambiente")
    checkout()
    esigi(J.A.guardia.git("rev-parse","HEAD^{tree}").decode().strip()==e["R2_TREE"],"albero")
    links = J.legami(sha,ids,ops=ops,firma=firma,ledger=base,righe=righe,limite=limite)
    if replay or copie:
        origine = (replay or copie)["base"]
        esigi(J.A.guardia.git("merge-base",sha,origine).decode().strip()==origine,"base")
        for j in ids:
            x = leggi_json(J.ROOT/j/"indice.json")
            esigi(x["albero"]==e["R2_TREE"] and x["ledger"]==base and x["stats"]["ammesso"] is True,
                  "predecessore "+j)
    line = subprocess.check_output(["scontrol","show","job","-o",job],text=True)
    dati = dict(v.split("=",1) for v in line.split() if "=" in v)
    limiti = dict(Comment=sha,Partition="mat",Account="castelnuovo",QOS="castelnuovo_qos",
                  JobName=op,TimeLimit=f"{minuti[i]//60:02}:{minuti[i]%60:02}:00",
                  Restarts="0",Requeue="0",WorkDir=str(Path.cwd()))
    tres = dict(t.split("=") for t in dati["AllocTRES"].split(","))
    esigi(all(dati[k]==v for k,v in limiti.items()) and tres["cpu"]=="8" and tres["mem"]=="96G" and
          int(tres.get("gres/gpu",0))==int(gpu) and int(e["SLURM_CPUS_PER_TASK"])==8,"assegnazione")
    if gpu:
        esigi(torch.cuda.device_count()==1 and "H100 NVL" in torch.cuda.get_device_name(),"GPU")
    else:
        esigi(not e.get("SLURM_JOB_GPUS") and not torch.cuda.is_initialized(),"CPU")
    if replay or copie:
        esigi(e["SLURM_JOB_NODELIST"]=="lagrange0" and int(e["SLURM_MEM_PER_NODE"])==98304,"risorse")
        limiti.update(StartTime=dati["StartTime"],EndTime=dati["EndTime"])
    return links,dict(limiti,AllocTRES=dati["AllocTRES"])


def vincoli(links):
    a,b = list(links)[:2]
    x = leggi_json(J.ROOT/b/"selezione.json")
    esigi(x["scientifico"] and x["lotti"]==list(range(2048)) and
          x["origine"]==P.sha256_file(J.ROOT/"33736/contratto.json"),"piano completo")
    return dict(dati=a,piano=b,indici={j:links[j] for j in (a,b)},flusso=x["piano"],
                contratto=x["contratto"],selezione=x["selezione"],lotti=x["lotti"])


def ammissione(links):
    d = J.ROOT/list(links)[2]
    x = leggi_json(d/"ammissione.json")
    esigi(x["ammesso"] is True and x==leggi_json(d/"indice.json")["stats"] and
          x["sha"]==os.environ["C3_SHA"] and x["vincoli"]==vincoli(links) and x["calendario"]==S.LUNGO and
          x["soglie"]==S.SOGLIE and x["ordine"]==ORDINE and x["spazio"]<244*2**30 and
          len(x["stime"])==21 and x["spazio"]>=sum(x["stime"].values()),"indice CPU non conforme")
    return x


def risolta(links,via,fase):
    from continuazioni_scienza import ROOT
    v = ammissione(links)["vincoli"]
    h = None
    if fase=="R2":
        gen = S.scientifica(via,"R1",v)
        padre = ROOT/gen["nome"]
        ST.confronto(leggi_json(padre/"ricetta.json"),gen,"origine R1")
        ck = ST.destinazione(padre,256)
        f, = padre.glob("esito-*-0-2048.json")
        h = leggi_json(f)["checkpoint_scientifici"]["256"]["manifesto"]
        esigi(P.sha256_file(ck/"continuazione.json")==h and ST.ultimo(padre)==
              (ST.destinazione(padre,2048),leggi_json(f)["checkpoint"]),"bivio R1")
    r = S.scientifica(via,fase,v,h)
    ref = leggi_json(J.ROOT/list(links)[2]/(r["nome"]+".json"))
    ST.confronto(ref,dict(r,bivio=None),"campi ammessi")
    return r


def autorizza(path,r,dest,job):
    from continuazioni_scienza import ROOT
    links,_ = guardia()
    i = len(links)
    esigi(i in (3,4,5) and r["via"]==list(ORDINE)[i-3] and S.valida(r)==risolta(links,r["via"],r["fase"])
          and job==os.environ["SLURM_JOB_ID"] and dest==dest.resolve()==ROOT/r["nome"]
          and path==path.resolve()==ROOT/(r["nome"]+".json"),"permesso scientifico")
    ST.controlla(path)
    from limite_vl import ricetta
    esigi(not ricetta.file_esclusiva(dest).is_symlink() and not dest.is_symlink(),"alias")


def scientifico():
    import continuazioni_regia as regia
    import r2_posizioni
    e = os.environ
    start = time.monotonic()
    op,sha = e["SLURM_JOB_NAME"],e["C3_SHA"]
    out = J.ROOT/e["SLURM_JOB_ID"]
    links,risorse = guardia()
    i = len(links)
    P.refuse_existing(out)
    out.mkdir()
    ambiente = dict(python=platform.python_version(),torch=str(torch.__version__),
        transformers=transformers.__version__,pillow=PIL.__version__,numpy=numpy.__version__,agg=matplotlib.__version__,
        font={n:P.file_entry(Path(findfont(n))) for n in ("DejaVu Sans","DejaVu Serif")})
    ref = originale(J.ROOT,33636,"ambiente.json")
    esigi(all(ref[k]==v for k,v in ambiente.items()) and ambiente["torch"]=="2.11.0+cu129","ambiente")
    ambiente.update(albero=e["R2_TREE"],nodo=platform.node(),metodo=r2_posizioni.sorgente(),python_path=sys.executable)
    P.write_new_json(out/"ambiente.json",ambiente)
    P.write_new_json(out/"protocollo.json",SCI)
    print(sha,op,links,risorse,ambiente,flush=True)
    with regia.ricetta.esclusiva(regia.ROOT,out.name):
        if i==0:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(7) as pool:
                stats = B.produci_scienza(J.ROOT,out,pool)
        elif i==1:
            B.autentica(J.ROOT)
            stats = T.simula_v2(J.ROOT/next(iter(links)),out,leggi_json(J.ROOT/"33653/contratto.json"),
                                origine=J.ROOT/"33736")
        elif i==2:
            stats = regia.ammetti(out,links)
        else:
            x = ammissione(links)
            stats = regia.esegui(out,links,x)
        regia.spazio([*links,out.name])
    esigi(guardia()==(links,risorse),"mutazione")
    P.write_new_json(out/"indice.json",dict(job=out.name,op=op,sha=sha,ok=True,precedenti=links,
        piano=FIRMA,seme=SCI["seme"],ledger=BASE,slurm=risorse,files=J.prodotti(out),stats=stats,
        secondi=time.monotonic()-start))
    print("indice",out,P.sha256_file(out/"indice.json"),flush=True)


if __name__=="__main__":
    if os.environ.get("SLURM_JOB_NAME") in CATENA:
        scientifico()
    else:
        main(sys.argv[1],sys.argv[2],sys.argv[3:])
