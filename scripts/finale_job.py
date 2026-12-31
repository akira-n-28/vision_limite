"""Catena seriale offline. Il processo di generazione riceve solo il proprio blocco cieco."""
from datetime import datetime
from hashlib import sha256
from itertools import groupby
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import matplotlib
import numpy
import PIL
import torch
import transformers

import batteria_registro as Z
import finale_esiti as E
import finale_modelli as M
import finale_origini as O
import finale_piano as L
import finale_registro as R
import sviluppo_job as J
from finale_origini import ROOT, D
from finale_piano import I,P,esigi,impronta,leggi,leggi_json
from finale_registro import CFG,CONFIG
from limite_vl import ricetta
from matrice_catena import checkout

ENV = os.environ
R1 = ENV.get("SLURM_JOB_NAME","").startswith("mv-rb-")
if R1:
    from r1_piano import CFG,CONFIG
OPS = CFG["operazioni"]
FIRMA = P.sha256_file(CONFIG)


def durata_slurm(s):
    giorni,_,ora = s.rpartition("-")
    h,m,sec = map(int,ora.split(":"))
    return (24*int(giorni or 0)+h)*3600+m*60+sec


def ambiente(gpu):
    x = dict(python=platform.python_version(),torch=str(torch.__version__),transformers=transformers.__version__,
             pillow=PIL.__version__,numpy=numpy.__version__,agg=matplotlib.__version__,
             nodo=platform.node(),python_path=sys.executable)
    ref = leggi_json(ROOT/"33753/ambiente.json")
    esigi(all(ref[k]==v for k,v in x.items()),"ambiente 33753")
    if gpu:
        esigi(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported() and
              "H100 NVL" in torch.cuda.get_device_name(),"GPU")
        x.update(gpu=M.caricamento.gpu(),cuda=torch.version.cuda,tf32=torch.backends.cuda.matmul.allow_tf32)
    else:
        esigi(not torch.cuda.is_initialized() and not ENV.get("SLURM_JOB_GPUS"),"job CPU")
    return x


def controlla(i,ids,incidenti):
    job,sha,tree = ENV["SLURM_JOB_ID"],ENV["C3_SHA"],ENV["R2_TREE"]
    esigi(ENV["SEED"]==str(CFG["analisi"]["seme"]) and ENV["CONFIG_PATH"]==str(CONFIG)
          and Path.cwd()==ROOT.parents[1] and ENV["OUTPUT_ROOT"]==str(ROOT.parent)
          and ENV["RUN_PYTHON"]==sys.executable and ENV["HF_HUB_OFFLINE"]==ENV["TRANSFORMERS_OFFLINE"]=="1"
          and len(ids)==i and len(set(ids+incidenti+[job]))==i+1+len(incidenti)
          and all(j.isdigit() for j in ids+incidenti+[job]),"ambiente")
    checkout()
    git = J.A.guardia.git
    esigi(git("rev-parse","HEAD^{tree}").decode().strip()==tree and
          git("rev-parse","HEAD").decode().strip()==sha and
          git("branch","--show-current").strip()==b"tesi/c3-essenziale","revisione")
    esigi(git("merge-base",sha,CFG["base"]).decode().strip()==CFG["base"],"base")
    base = git("show","HEAD:runs/ledger.tsv")
    attuale = Path("runs/ledger.tsv").read_bytes()
    esigi(sha256(base).hexdigest()==CFG["ledger"] and len(base.splitlines())==(1987 if R1 else 1976) and attuale.startswith(base)
          and not git("ls-files","--others","--exclude-standard"),"ledger")
    links = {}
    prefix = f"sviluppo {CFG['nome']} {sha} "
    for line in attuale[len(base):].decode().splitlines():
        _,j,nome,stato,nota = line.split("\t")
        esigi(nome==OPS[len(links)] and nota.startswith(prefix),"ordine ledger")
        if stato=="failed":
            esigi(j in incidenti,"fallimento non riconciliato")
            continue
        esigi(j==ids[len(links)] and stato=="ok","predecessore")
        d = ROOT/j
        ix = leggi_json(d/"indice.json")
        h = P.sha256_file(d/"indice.json")
        esigi(ix["ok"] and ix["job"]==j and ix["op"]==nome and ix["sha"]==sha and ix["albero"]==tree
              and ix["precedenti"]==links and ix["piano"]==FIRMA and ix["ledger"]==CFG["ledger"] and
              nota==prefix+f"indice {h} (uscita 0)" and ix["stats"]["ammesso"],"indice "+j)
        # I singoli atomici sono riletti e riscontrati con il registro nelle chiusure.
        for n,entry in ix["files"].items():
            if not n.startswith("risposte/"):
                esigi((d/n).resolve()==d/n and P.file_entry(d/n)==entry,n)
        links[j] = h
    esigi(list(links)==ids,"catena")
    line = subprocess.check_output(["scontrol","show","job","-o",job],text=True)
    dati = dict(v.split("=",1) for v in line.split() if "=" in v)
    limiti = dict(Comment=sha,Partition="mat",Account="castelnuovo",QOS="castelnuovo_qos",
                  JobName=OPS[i],Restarts="0",Requeue="0",WorkDir=str(Path.cwd()))
    tres = dict(t.split("=") for t in dati["AllocTRES"].split(","))
    durata = durata_slurm(dati["TimeLimit"])
    gpu = i in (1,3) and ENV.get("FIN_SOLO_CPU","0")!="1"
    esigi(all(dati[k]==v for k,v in limiti.items()) and tres["cpu"]=="8" and tres["mem"]=="96G" and
          int(tres.get("gres/gpu",0))==int(gpu) and int(ENV["SLURM_CPUS_PER_TASK"])==8 and
          int(ENV["SLURM_MEM_PER_NODE"])==98304 and ENV["SLURM_JOB_NODELIST"]=="lagrange0","risorse")
    esigi(durata==CFG["minuti"][i]*60 if not incidenti else 0<durata<=CFG["minuti"][i]*60,"durata")
    for j in incidenti:
        d = ROOT/j
        a = leggi_json(d/"avvio.json")
        esigi(a["job"]==j and a["sha"]==sha and a["albero"]==tree and a["piano"]==FIRMA and
              OPS.index(a["op"])<=i and a["precedenti"]==dict(list(links.items())[:OPS.index(a["op"])]),
              "incidente con origine diversa")
    if not incidenti:
        R.risorse([("gpu" if j in (1,3) else "cpu",m*60,None) for j,m in enumerate(CFG["minuti"])],CFG["tetti"])
    else:
        # Il Mac riconcilia sacct e gli impegni residui prima di qualsiasi nuovo invio.
        saldi = json.loads(ENV["FIN_SALDI"])
        esigi(set(saldi)==set(incidenti+ids),"allocazioni precedenti")
        R.risorse([*saldi.values(),("gpu" if gpu else "cpu",durata,None)],CFG["tetti"])
    return links,dict(limiti,**{k:dati[k] for k in ("AllocTRES","TimeLimit","StartTime","EndTime")}),gpu


def certificato(d):
    return leggi_json(d/"stati.json"),leggi_json(d/"politica.json")


def gruppo(file):
    import backward_lotto
    out = ROOT/ENV["SLURM_JOB_ID"]
    esigi(file.parent==out and file.resolve()==file and P.sha256_file(file)==ENV["FIN_GRUPPO"]
          and ENV["SLURM_JOB_NAME"] in OPS[1::2],"blocco")
    x = leggi_json(file)
    esigi(x["job"]==out.name and x["sha"]==ENV["C3_SHA"] and x["piano"]==FIRMA,"provenienza")
    c = x["cella"]
    reg = R.Registro(out,[ROOT/j for j in x["precedenti"]],CFG)
    if R1:
        esigi(x["catena"]==reg.catena and x["certificato"]["cella"]==c and
              reg.spesa["imposti"]+8<=CFG["tetti"]["imposti"],"ricevuta o sonde")
    def addebita(tipo,n):
        reg.imposti(c,tipo,n)
    blocco = x["blocco"]
    pref = f"{blocco}-{c}"
    with backward_lotto.stretta(), M.sessione(c,x["stato"],x["politica"],addebita,x.get("certificato")) as modello:
        Z.pubblica(out/("carico-"+pref+".json"),modello.info)
        print("Carico",c,blocco,modello.info["secondi"],flush=True)
        for j,r in enumerate(x["richieste"]):
            esigi(r["blocco"]==blocco and r["dest"]==c and r["fisica"]==L.fisica(r,r["contratto"],
                  {c:x["stato"]},impronta(x["politica"])),"chiave")
            try:
                reg.prenota(r,x["fine"],reg.aperti.get(r["fisica"],{}).get("job"))
            except TimeoutError as err:
                print("Chiusura anticipata",str(err),flush=True)
                return 3
            y = modello.genera(r,D)
            dati = reg.pubblica(r,y)
            reg.salda(dati)
            if j%16==0 or j+1==len(x["richieste"]):
                print(c,blocco,j+1,r["condizione"],dict(reg.spesa),flush=True)
    return 0


def piano(ds):
    rows = []
    for d in ds[::2]:
        rows.extend(leggi(d/"ordine.jsonl"))
    esigi(len({r["fisica"] for r in rows})==len(rows)<=8208 and
          sum(r["limite"]==3072 for r in rows)<=4464,"piano fisico")
    return {r["fisica"]:r for r in rows}


def produttori(ds,incidenti):
    return sorted([d for d in [*ds[1::2],*(ROOT/j for j in incidenti)] if (d/"risposte").exists()],
                  key=lambda p:int(p.name))


def riscontro(ds,incidenti):
    dirs = produttori(ds,incidenti)
    reg = R.Registro(dirs[-1],dirs[:-1])
    tab = piano(ds)
    records = reg.verifica(tab)
    esigi(tab.keys()==records.keys(),"mancanti")
    return tab,reg,records


def riepilogo(out,tab,records,reg,completo):
    mancanti = [dict(uso=r["uso"],fisica=h) for h,r in tab.items() if h not in records]
    P.write_new_json(out/"mancanti.json",mancanti)
    I.scrivi(out/"grezzi.jsonl",[records[h] for h in tab if h in records])
    stats = dict(ammesso=completo and not mancanti,mancanti=len(mancanti),spesa=dict(reg.spesa),
                 catena=reg.catena,aperte=len(reg.aperti),risposte=len(records))
    P.write_new_json(out/"chiusura.json",stats)
    return stats


def produzione(out,ds,incidenti,fine,gpu):
    stati,pol = certificato(ds[0])
    tab = piano(ds)
    ordine = leggi(ds[-1]/"ordine.jsonl")
    dirs = produttori(ds,incidenti)
    (out/"risposte").mkdir()
    reg = R.Registro(out,dirs)
    if dirs and not incidenti:
        prec = leggi_json(dirs[-1]/"chiusura.json")
        esigi(prec["catena"]==reg.catena and prec["spesa"]==reg.spesa and prec["ammesso"],"spesa del nucleo")
    esigi(reg.spesa["imposti"]+24*8<=1024 or not gpu,"imposti residui")
    records = reg.verifica(tab,recupero=bool(incidenti))
    if not gpu:
        esigi(incidenti and len(records)==len(tab),"solo verifica")
    carichi = []
    for blocco in (0,1):
        da_fare = [r for r in ordine if r["fisica"] not in records]
        if not da_fare:
            break
        visti = [(r,records[r["fisica"]]["g"]) for r in ordine if r["fisica"] in records]
        stima = R.previsione(da_fare,visti,carichi,reg.spesa,fine-time.time())
        Z.pubblica(out/f"stima-{blocco}.json",stima)
        print("Proiezione",blocco,stima,flush=True)
        if not stima["compatibile"]:
            break
        interrotto = False
        for c,gr in groupby((r for r in da_fare if r["blocco"]==blocco),key=lambda r:r["dest"]):
            gruppo_corrente = list(gr)
            if fine-time.time()<480:
                interrotto = True
                break
            file = out/f"gruppo-{blocco}-{c}.json"
            Z.pubblica(file,dict(cella=c,blocco=blocco,job=out.name,sha=ENV["C3_SHA"],piano=FIRMA,
                                 precedenti=[d.name for d in dirs],richieste=gruppo_corrente,
                                 stato=stati[c],politica=pol,fine=fine))
            cmd = [sys.executable,"-u","-B",__file__,"gruppo",str(file)]
            print("Comando",cmd,flush=True)
            result = subprocess.run(cmd,env=dict(ENV,FIN_GRUPPO=P.sha256_file(file)))
            esigi(result.returncode in (0,3),"processo "+c)
            carichi.append(leggi_json(out/f"carico-{blocco}-{c}.json")["secondi"])
            if result.returncode==3:
                interrotto = True
                break
        reg = R.Registro(out,dirs)
        records = reg.verifica(tab)
        if interrotto:
            break
    return riepilogo(out,tab,records,reg,True)


def raccordo(out,ds,incidenti):
    tab,reg,records = riscontro(ds,incidenti)
    stati,pol = certificato(ds[0])
    procs = O.processori(out)
    E.letture(list(tab.values()),records,stati,impronta(pol),procs["c3"])
    esigi(len(tab)==5952 and not reg.aperti,"nucleo")
    Z.pubblica(out/"nucleo.json",dict(completo=True,n=len(records),spesa=dict(reg.spesa),
                                    catena=reg.catena,grezzi=P.file_entry(ds[1]/"grezzi.jsonl")))
    est = E.estrazioni(list(tab.values()),records)
    I.scrivi(out/"estrazioni.jsonl",list(est.values()))
    slots = leggi(ds[0]/"logiche.jsonl")
    seconde = L.materializza(slots,est)
    banca = [dict(est[r["origine"],r["id"]]) for r in seconde
             if r["condizione"]=="banca" and r["dest"]==L.ORIG]
    esigi(len(banca)==48,"banca")
    I.scrivi(out/"banca.jsonl",banca)
    z = L.contratti(seconde,procs,D,O.F.contesto(),stati,impronta(pol),{})
    statiche = leggi(ds[0]/"statiche.jsonl")
    ordine = L.ordina(statiche+z,False)
    dinamiche = [r for r in z if r["fisica"]]
    esigi(len({r["fisica"] for r in dinamiche})<=576 and
          len(tab)+len(ordine)<=8208 and not (set(tab)&{r["fisica"] for r in ordine}),"tetto seconde")
    I.scrivi(out/"seconde.jsonl",z)
    I.scrivi(out/"ordine.jsonl",ordine)
    stima = R.previsione(ordine,[],[],reg.spesa,CFG["minuti"][3]*60)
    Z.pubblica(out/"previsione.json",stima)
    esigi(not torch.cuda.is_initialized(),"raccordo CPU")
    return dict(ammesso=stima["compatibile"],nucleo=len(tab),diagnosi=len(ordine),previsione=stima,
                banca=len(banca),utilizzabili=len(dinamiche),astensioni=len(z)-len(dinamiche))


def chiudi(out,ds,incidenti):
    tab,reg,records = riscontro(ds,incidenti)
    stati,pol = certificato(ds[0])
    esigi(O.autentica()==stati,"origini mutate")
    procs = O.processori(out)
    usi = leggi(ds[0]/"statiche.jsonl")+leggi(ds[2]/"seconde.jsonl")
    est = {(e["cella"],e["id"]):e for e in leggi(ds[2]/"estrazioni.jsonl")}
    nuovi = E.estrazioni(leggi(ds[0]/"ordine.jsonl"),records)
    for k,x in nuovi.items():
        esigi(impronta(dict(x,secondi_cpu=None))==impronta(dict(est[k],secondi_cpu=None)),"lettura mutata")
    esigi(len(usi)==8352 and not reg.aperti and
          {r["fisica"]:r for r in leggi(ds[3]/"grezzi.jsonl")}==records,"chiusura")
    stats = E.esegui(out,usi,list(tab.values()),records,est,stati,impronta(pol),procs["c3"],O)
    return dict(stats,ammesso=True,catena=reg.catena,spesa=dict(reg.spesa))


def main():
    start = time.monotonic()
    ids = sys.argv[1:]
    i = OPS.index(ENV["SLURM_JOB_NAME"])
    incidenti = ENV.get("FIN_INCIDENTI","").split()
    out = ROOT/ENV["SLURM_JOB_ID"]
    links,slurm,gpu = controlla(i,ids,incidenti)
    ds = [ROOT/j for j in ids]
    fine = datetime.fromisoformat(slurm["EndTime"]).timestamp()
    P.refuse_existing(out)
    out.mkdir()
    with ricetta.esclusiva(ROOT.parent/CFG["nome"],out.name):
        amb = ambiente(gpu)
        print(ENV["C3_SHA"],ids,slurm,amb,flush=True)
        Z.pubblica(out/"ambiente.json",amb)
        Z.pubblica(out/"protocollo.json",CFG)
        Z.pubblica(out/"avvio.json",dict(job=out.name,op=OPS[i],sha=ENV["C3_SHA"],albero=ENV["R2_TREE"],
                                         precedenti=links,incidenti=incidenti,slurm=slurm,piano=FIRMA))
        if R1:
            import r1_job
            stats = r1_job.esegui(i,out,ds,incidenti,fine,gpu)
        elif i==0:
            stats = O.ammetti(out)
        elif i in (1,3):
            stats = produzione(out,ds,incidenti,fine,gpu)
        elif i==2:
            stats = raccordo(out,ds,incidenti)
        else:
            stats = chiudi(out,ds,incidenti)
        esigi(controlla(i,ids,incidenti)==(links,slurm,gpu),"mutazione")
        soglia = CFG["tetti"]["gib"]-3
        n = sum(M.CS.CT.dimensione(f,limite=soglia) for j in ids+incidenti+[out.name]
                for f in (ROOT/j,ROOT/(".tmp-"+j)) if f.exists())
        esigi(n<soglia<<30 and (gpu or not torch.cuda.is_initialized()),"spazio o dispositivo")
        ix = dict(job=out.name,op=OPS[i],sha=ENV["C3_SHA"],albero=ENV["R2_TREE"],ok=stats["ammesso"],
                  precedenti=links,incidenti=incidenti,piano=FIRMA,ledger=CFG["ledger"],slurm=slurm,
                  stats=stats,files=J.prodotti(out),byte=n,secondi=time.monotonic()-start)
        Z.pubblica(out/"indice.json",ix)
        print("Indice",out,P.sha256_file(out/"indice.json"),stats,flush=True)
        esigi(ix["ok"],"batteria incompleta")


if __name__=="__main__":
    if sys.argv[1:2]==["gruppo"]:
        sys.exit(gruppo(Path(sys.argv[2])))
    main()
