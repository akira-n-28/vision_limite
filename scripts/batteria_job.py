"""Catena chiusa della matrice a 8192. Un solo modello per processo GPU."""
from datetime import datetime
import gc
import hashlib
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import numpy
import PIL
import torch
import transformers

import matrice_catena as C
import sviluppo_job as J
import batteria_origini as O
import batteria_inferenza as B
import batteria_rinvii as R
import batteria_esiti as E
import batteria_registro as Z
from batteria_origini import ROOT, P, I, ORDINE, leggi, leggi_json, esigi
from batteria_rinvii import firma

OPS = ["mv-bat-piano","mv-bat-vis","mv-bat-puro","mv-bat-fine"]
TEMPI = [1500,25200,46800,1500]
LEDGER = "8f57b0549bf32656b8b553fdaf7a766b4bc421af9490e28b877726f29c9eefc7"
FIRMA = firma([O.INDICI,list(ORDINE.items()),OPS,TEMPI,LEDGER,I.LIMITI,E.PRIMARIO])
TERMINE = "matrice-batteria"
PIANO = ROOT/"33637"


def legami(sha,ids,incidenti=()):
    C.checkout()
    if not incidenti:
        return J.legami(sha,ids,ops=OPS,firma=FIRMA,ledger=LEDGER,righe=1928,limite=TERMINE)
    # Solo dopo riconciliazione esplicita sul Mac. Gli ID operativi restano quelli riusciti.
    git = C.A.guardia.git
    base = git("show","HEAD:runs/ledger.tsv")
    attuale = Path("runs/ledger.tsv").read_bytes()
    esigi(git("rev-parse","HEAD").decode().strip()==sha and
          git("branch","--show-current").strip()==b"tesi/c3-essenziale" and
          not git("ls-files","--others","--exclude-standard") and
          not git("diff","HEAD","--",".",":(exclude)runs/ledger.tsv") and
          firma_ledger(base) and attuale.startswith(base), "checkout di ripresa")
    links,falliti = {},[]
    for row in attuale[len(base):].decode().splitlines():
        _,j,op,stato,nota = row.split("\t")
        esigi(len(links)<len(OPS) and op==OPS[len(links)] and j.isdigit(), "ordine ledger")
        d = ROOT/j
        pref = f"sviluppo {TERMINE} {sha} "
        if stato=="failed":
            esigi(j in incidenti and nota.startswith(pref+str(d)+" (uscita "), "incidente")
            falliti.append(j)
            continue
        esigi(stato=="ok" and j==ids[len(links)], "predecessore")
        ix = d/"indice.json"
        x = leggi_json(ix)
        h = P.sha256_file(ix)
        esigi(nota==pref+f"indice {h} (uscita 0)" and ix.resolve()==ix and
              x["job"]==j and x["op"]==op and x["sha"]==sha and x["ok"] is True and
              x["piano"]==FIRMA and x["precedenti"]==links and x["files"]==J.prodotti(d), "indice")
        links[j] = h
    esigi(list(links)==ids and set(falliti)<=set(incidenti), "ripresa")
    return links


def firma_ledger(base):
    return len(base.splitlines())==1928 and hashlib.sha256(base).hexdigest()==LEDGER


def risorse(op,job,sha,recupero,solo_cpu):
    env = os.environ
    gpu = op in OPS[1:3] and not solo_cpu
    cpu,gb = (4,96) if gpu else (8,64)
    dati = subprocess.check_output(["scontrol","show","job","-o",job],text=True).split()
    sc = dict(v.split("=",1) for v in dati if "=" in v)
    attese = dict(JobId=job,JobName=op,Account="castelnuovo",QOS="castelnuovo_qos",Partition="mat",
                  Requeue="0",Restarts="0",Comment=sha,WorkDir=str(ROOT.parents[1]))
    esigi(all(sc[k]==v for k,v in attese.items()) and env.get("SLURM_RESTART_COUNT","0")=="0"
          and int(env["SLURM_CPUS_PER_TASK"])==cpu and int(env["SLURM_CPUS_ON_NODE"])<=12 and
          int(env["SLURM_MEM_PER_NODE"])==gb*1024 and env["SLURM_JOB_NODELIST"]=="lagrange0" and
          Path.cwd()==ROOT.parents[1] and Path(env["RUN_PYTHON"])==Path(sys.executable)==
          Path.cwd()/"venvs/current/bin/python", "Slurm o ambiente")
    tres = dict(t.split("=") for t in sc["AllocTRES"].split(","))
    esigi(tres["mem"]==f"{gb}G" and int(tres["cpu"])==cpu and int(tres.get("gres/gpu",0))==int(gpu)
          and bool(env.get("SLURM_JOB_GPUS"))==gpu, "TRES")
    h,m,s = map(int,sc["TimeLimit"].split(":"))
    durata = h*3600+m*60+s
    esigi(durata==TEMPI[OPS.index(op)] if not recupero else
          0<durata<=(72000 if gpu else 3600), "durata")
    stamp = datetime.fromisoformat(sc["EndTime"]).timestamp()
    info = dict(nodo=platform.node(),python=sys.executable,venv=Path("venvs/current").resolve().name,
                versioni=dict(python=platform.python_version(),torch=str(torch.__version__),
                              transformers=transformers.__version__,cuda=torch.version.cuda),
                pillow=PIL.__version__,numpy=numpy.__version__,fine=stamp,
                slurm={k:sc[k] for k in (*attese,"TimeLimit","ReqTRES","AllocTRES","StartTime","EndTime")})
    if gpu:
        esigi(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(), "GPU")
        info["gpu"] = O.loader.gpu()
        esigi("H100 NVL" in info["gpu"]["nome"] and info["gpu"].get("uuid"), "GPU o UUID")
        info["driver"] = sorted(set(subprocess.check_output(
            ["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],text=True).splitlines()))
        info["tf32"] = torch.backends.cuda.matmul.allow_tf32
    else:
        esigi(not torch.cuda.is_initialized() and not env.get("SLURM_STEP_GPUS"), "solo CPU")
    return info


def controllo(op,out,ids):
    env = os.environ
    sha = env["C3_SHA"]
    incidenti = env.get("BAT_INCIDENTI","").split()
    cpu = env["BAT_CERTIFICA"]=="1"
    if not cpu:
        esigi(J.ambiente(op,out,ids,OPS)==sha, "ambiente")
    lavori = ids+incidenti+[out.name]
    esigi(len(ids)==OPS.index(op) and all(re.fullmatch("[1-9][0-9]*",j) for j in lavori)
          and len(set(lavori))==len(lavori) and out==ROOT/env["SLURM_JOB_ID"] and out.resolve()==out
          and op==env["SLURM_JOB_NAME"] and env["BAT_PRIOR"]==":".join(ids)
          and env["HF_HUB_OFFLINE"]==env["TRANSFORMERS_OFFLINE"]=="1"
          and env["CONFIG_PATH"]=="scripts/batteria_job.py" and env["SEED"]=="20261225"
          and Path(env["OUTPUT_ROOT"])==ROOT.parent and Path(env["HF_HOME"])==ROOT.parents[1]/"hf"
          and (not cpu or (incidenti and op in OPS[1:3])), "job non previsto")
    amb = risorse(op,out.name,sha,incidenti,cpu)
    links = legami(sha,ids,incidenti)
    prior = []
    for j in incidenti:
        p = ROOT/j/"avvio.json"
        esigi(p.resolve()==p and p.is_file(), "tentativo non identificabile")
        a = leggi_json(p)
        esigi(a["job"]==j and a["sha"]==sha and a["piano"]==FIRMA and
              a["op"] in OPS[:len(ids)+1] and a["precedenti"]==dict(list(links.items())[:OPS.index(a["op"])]),
              "tentativo estraneo")
        if a["op"]==op:
            prior.append(j)
    esigi(not cpu or prior, "certificazione senza precedente")
    P.refuse_existing(out)
    out.mkdir()
    x = dict(op=op,job=out.name,sha=sha,piano=FIRMA,ledger=LEDGER,precedenti=links,origini=O.INDICI,
             ambiente=amb,incidenti=incidenti,ripresa=prior,certifica=cpu)
    Z.pubblica(out/"avvio.json",x)
    print("Avvio",x,flush=True)
    return x


def prepara(out,avvio):
    spazio = os.statvfs(ROOT)
    esigi(spazio.f_bavail*spazio.f_frsize>3*1024**3 and spazio.f_favail>12000, "spazio")
    ix = O.origini()
    esigi(ix["ambiente"]["versioni"]==avvio["ambiente"]["versioni"], "versioni")
    slots = O.associa()
    piano = dict(conteggi=O.piano(),slots=slots,basi=ix["basi"],snapshot=O.snapshot(slots),ctx=B.contesto())
    Z.pubblica(out/"archivio.json",O.archivio(slots))
    fam = leggi(ROOT/"33636/pannello/famiglie.jsonl")
    esigi(len(list(E.popolazioni(fam,PIANO)))==3, "popolazioni")
    print("Origini e sei run verificati",piano["conteggi"],flush=True)
    Z.pubblica(out/"tensori.json",B.statici(B.processori(),piano["ctx"]))
    carichi = {}
    for c in [*ORDINE,"puro"]:
        with B.modello(slots.get(c),piano["basi"],"cpu") as (m,proc,info):
            carichi[c] = info
            print("Carico CPU",c,firma(info),flush=True)
        del m,proc
        gc.collect()
    esigi(not torch.cuda.is_initialized(), "CUDA")
    Z.pubblica(out/"piano.json",dict(piano,carichi=carichi))
    return piano["conteggi"]


def compatibile(amb):
    return {k:amb[k] for k in ("versioni","venv","pillow","numpy")}


def generatori(a,p):
    amb = a["ambiente"]
    if a["certifica"]:
        amb = leggi_json(ROOT/a["ripresa"][0]/"avvio.json")["ambiente"]
    return {c:firma(dict(modello=info,slot=p["slots"].get(c),snapshot=p["snapshot"],
                         ambiente=compatibile(amb),gpu=amb["gpu"]["nome"],tf32=amb["tf32"],
                         driver=amb["driver"],sha=a["sha"],piano=FIRMA))
            for c,info in p["carichi"].items()}


def fonti(pre):
    return (leggi(PIANO/"richieste.jsonl"),leggi_json(PIANO/"contratti.json"),
            leggi_json(pre/"tensori.json"),leggi_json(pre/"piano.json"))


def piano_visivo(pre,a):
    rows,contratti,tensori,p = fonti(pre)
    piano,link = R.visive(rows,p["slots"],contratti,tensori,generatori(a,p))
    esigi(len(piano)==3456, "quota visiva")
    return piano,link


def piano_puro(pre,a,materiali):
    rows,contratti,tensori,p = fonti(pre)
    piano,link = R.testuali(rows,materiali,contratti,tensori,generatori(a,p)["puro"])
    esigi(128<=len(piano)<=896, "quota puro")
    return piano,link


def concorda(p,righe):
    esigi(leggi(p)==righe, "ricostruzione "+p.name)


def ricostruisci(pre,avv,out,proc):
    a = leggi_json(avv/"avvio.json")
    piano,link = piano_visivo(pre,a)
    concorda(avv/"rinvii.jsonl",link)
    prime = riconcilia(avv,a,piano,link,proc)
    rows,_,_,p = fonti(pre)
    vis = I.mappa(ROOT/"33636/pannello","visibili")
    materiali = list(R.materializza(rows,vis,prime,proc,p["ctx"]))
    esigi(len(materiali)==768, "quota dinamica")
    if out is not None:
        Z.pubblica(out/"materiali.json",materiali)
    return prime,materiali,link


def cartelle(a):
    return [ROOT/j/"risposte" for j in a["ripresa"]+[a["job"]]]


def riconcilia(out,a,piano,link,proc):
    records = Z.rileggi(cartelle(a),piano)
    for h,v in records.items():
        esigi(v["sha"]==a["sha"] and v["piano"]==FIRMA, "codice risposta")
    logiche = R.riconcilia(piano,link,records,proc)
    righe = [records[h] for h in piano]
    f = out/"risposte.jsonl"
    if f.exists():
        concorda(f,righe)
    else:
        esigi(out.name==os.environ["SLURM_JOB_ID"], "indice incompleto")
        I.scrivi(f,righe)
    return logiche


def figlio(out,c):
    a = leggi_json(out/"avvio.json")
    ids = list(a["precedenti"])
    op = a["op"]
    esigi(a["sha"]==J.ambiente(op,out,ids,OPS) and a["piano"]==FIRMA and not a["certifica"]
          and op in OPS[1:3] and c in (ORDINE if op==OPS[1] else ["puro"])
          and a["ambiente"]["gpu"]==O.loader.gpu(), "processo GPU")
    pre = ROOT/ids[0]
    p = leggi_json(pre/"piano.json")
    esigi(P.sha256_file(pre/"indice.json")==a["precedenti"][pre.name] and
          P.file_entry(pre/"piano.json")==leggi_json(pre/"indice.json")["files"]["piano.json"],
          "piano eseguibile")
    piano,_ = (piano_visivo(pre,a) if op==OPS[1] else piano_puro(pre,a,leggi_json(out/"materiali.json")))
    esigi(firma(list(piano))==leggi_json(out/"programma.json")["ordine"], "ordine fisico")
    richieste = [h for h,(r,_,_) in piano.items() if c=="puro" or r["cella"]==c]
    fine = a["ambiente"]["fine"]
    if time.time()+300>=fine:
        raise TimeoutError("margine prima del carico")
    with B.modello(p["slots"].get(c),p["basi"],"cuda:0") as (m,proc,info):
        esigi(firma(info)==firma(p["carichi"][c]), "CPU/GPU "+c)
        Z.pubblica(out/("carico-"+c+".json"),info)
        obs = B.Osservatore()
        todo = set(leggi_json(out/"programma.json")["mancanti"])
        for j,h in enumerate(x for x in richieste if x in todo):
            r,d,z = piano[h]
            b = B.ingresso(proc,r,d,p["ctx"])
            Z.prenota(out,h,fine)
            rec = dict(B.genera(obs,m,proc,r,b,z["tensori"],j==0),job=out.name,sha=a["sha"],
                       piano=FIRMA,fisica=h,ingresso=z)
            R.verifica(h,rec,piano[h],proc)
            Z.registra(out/"risposte",h,rec)
            if j==0 or (j+1)%16==0:
                print(c,j+1,h,rec["g"]["passi"],rec["g"]["arresto"],rec["g"]["tempo_s"],
                      rec["controllo"] if j==0 else "",flush=True)
    print("Concluso",c,flush=True)


def esegui(out,a,pre,avv=None):
    p = leggi_json(pre/"piano.json")
    proc = O.loader.processore("siglip2")
    if avv:
        _,materiali,vis = ricostruisci(pre,avv,out,proc)
        piano,link = piano_puro(pre,a,materiali)
        conti = R.computo(leggi(PIANO/"richieste.jsonl"),vis,link)
    else:
        piano,link = piano_visivo(pre,a)
        conti = dict(visive=len(piano))
    for j in a["ripresa"]:
        old = leggi_json(ROOT/j/"avvio.json")
        esigi(generatori(a,p)==generatori(old,p), "ambiente di ripresa")
    def verifica(h,r,voce):
        esigi(r["sha"]==a["sha"] and r["piano"]==FIRMA, "tentativo incompatibile")
        R.verifica(h,r,voce,proc)
    todo = Z.mancanti(piano,cartelle(a)[:-1],verifica)
    esigi(not a["certifica"] or not todo,"risposte mancanti")
    Z.pubblica(out/"programma.json",dict(ordine=firma(list(piano)),mancanti=todo,conti=conti))
    I.scrivi(out/"rinvii.jsonl",link)
    (out/"risposte").mkdir()
    print("Programma",conti,"mancanti",len(todo),flush=True)
    for c in (["puro"] if avv else ORDINE):
        if any(c=="puro" or piano[h][0]["cella"]==c for h in todo):
            subprocess.run([sys.executable,"-B","-u",__file__,"cella",str(out),c],check=True)
    riconcilia(out,a,piano,link,proc)
    return conti


def finale(out,pre,avv,txt):
    p = leggi_json(pre/"piano.json")
    esigi(O.piano()==p["conteggi"] and O.associa()==p["slots"], "piano")
    procs = B.processori()
    esigi(B.statici(procs,B.contesto())==leggi_json(pre/"tensori.json"), "tensori")
    proc = procs[0]
    logiche,mat,vis = ricostruisci(pre,avv,None,proc)
    esigi(mat==leggi_json(txt/"materiali.json"), "materializzazione")
    a = leggi_json(txt/"avvio.json")
    piano,link = piano_puro(pre,a,mat)
    concorda(txt/"rinvii.jsonl",link)
    logiche.update(riconcilia(txt,a,piano,link,proc))
    conti = R.computo(leggi(PIANO/"richieste.jsonl"),vis,link)
    esigi(len(logiche)==4992 and conti==leggi_json(txt/"indice.json")["esito"], "copertura")
    primario = E.analizza(out,logiche)
    esigi(O.archivio(p["slots"])==leggi_json(pre/"archivio.json"), "run mutati")
    return dict(conti,primario=primario,run_invariati=True)


def main(op,out,ids):
    start = time.monotonic()
    a = controllo(op,out,ids)
    if ids:
        pre = ROOT/ids[0]
        p = leggi_json(pre/"piano.json")
        esigi(compatibile(a["ambiente"])==compatibile(leggi_json(pre/"avvio.json")["ambiente"])
              and O.snapshot(p["slots"])==p["snapshot"] and B.contesto()==p["ctx"], "snapshot o ambiente")
        if op==OPS[-1]:
            O.origini()
        else:
            for j in ("33636","33637"):
                d = ROOT/j
                esigi(P.sha256_file(d/"indice.json")==O.INDICI[j],"indice")
                for n,f in leggi_json(d/"indice.json")["files"].items():
                    if j=="33637" or n=="pannello/visibili.jsonl" or n.startswith("pannello/png/"):
                        esigi(P.file_entry(d/n)==f, "stimoli")
        predecessori = [ROOT/j for j in ids]
        if op==OPS[-1]:
            esito = finale(out,*predecessori)
        else:
            esito = esegui(out,a,*predecessori)
    else:
        esito = prepara(out,a)
    esigi(legami(a["sha"],ids,a["incidenti"])==a["precedenti"] and leggi_json(out/"avvio.json")==a,
          "legami finali")
    if op in (OPS[0],OPS[-1]) or a["certifica"]:
        esigi(not torch.cuda.is_initialized(),"CUDA in job CPU")
    Z.pubblica(out/"indice.json",dict(a,esito=esito,ok=True,files=J.prodotti(out),secondi=time.monotonic()-start))
    print("Indice",out,P.sha256_file(out/"indice.json"),esito,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="cella":
        figlio(Path(sys.argv[2]),sys.argv[3])
    else:
        main(sys.argv[1],Path(sys.argv[2]),sys.argv[3:])
