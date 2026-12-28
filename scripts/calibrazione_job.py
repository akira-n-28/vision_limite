"""Regia offline di verifica. Ogni tentativo GPU è un processo del trainer comune."""
from collections import Counter
import gc
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import torch
import transformers

import pilota1_addestramento as T
import calibrazione_trainer as C
from calibrazione_trainer import ROOT, I, P, S, ST, D, GIB, leggi_json, leggi, esigi
from matrice_catena import checkout
import sviluppo_job as J

OPS = ["mv-tr-cpu", "mv-tr-diretto", "mv-tr-c3", "mv-tr-memoria", "mv-tr-fine"]
DURATE = [45, 50, 50, 50, 30]
LEDGER = "e343f6d9ef81f065811dfa9e2a2b60f7b9aa1dfcce87793d16a8ba173dcfdf08"
PIANO = "82b0aa2291f0af413326c5ff8565d9a65c97122af742c2c5f3b0ed97aa362007"


def controlla_job(via=None):
    e = os.environ
    op, sha, job = e["SLURM_JOB_NAME"], e["C3_SHA"], e["SLURM_JOB_ID"]
    ids = e["TR_PRIOR"].split(":")[1:]
    i = OPS.index(op)
    gpu = 0 < i < 4
    esigi(via is None or op=="mv-tr-"+via, "via")
    esigi(Path.cwd()==ROOT.parents[1] and e["OUTPUT_ROOT"]==str(ROOT.parent) and
          e["RUN_PYTHON"]==sys.executable and e["HF_HUB_OFFLINE"]==e["TRANSFORMERS_OFFLINE"]=="1"
          and len(ids)==i and len(set(ids+[job]))==i+1 and all(j.isdigit() for j in ids+[job]), "ambiente")
    checkout()
    links = J.legami(sha, ids, ops=OPS, firma=PIANO, ledger=LEDGER, righe=1935, limite="trainer-9e18747")
    line = subprocess.check_output(["scontrol","show","job","-o",job], text=True)
    dati = dict(v.split("=",1) for v in line.split() if "=" in v)
    limiti = dict(Comment=sha,Partition="mat",Account="castelnuovo",QOS="castelnuovo_qos",
                  JobName=op,TimeLimit=f"00:{DURATE[i]}:00",Restarts="0",Requeue="0",WorkDir=str(Path.cwd()))
    tres = dict(t.split("=") for t in dati["AllocTRES"].split(","))
    esigi(all(dati[k]==v for k,v in limiti.items()) and tres["cpu"]=="8" and tres["mem"]=="96G" and
          int(tres.get("gres/gpu",0))==int(gpu) and int(e["SLURM_CPUS_PER_TASK"])==8, "assegnazione")
    if gpu and via:
        esigi(torch.cuda.device_count()==1 and "H100 NVL" in torch.cuda.get_device_name(), "GPU")
    if not gpu:
        esigi(not e.get("SLURM_JOB_GPUS") and not torch.cuda.is_initialized(), "job CPU")
    return links, dict(limiti, AllocTRES=dati["AllocTRES"])


def riserva(out, stime):
    # La stessa allocazione diventa stato.pt con rename sullo stesso volume.
    totale = sum(stime.values())
    esigi(totale < 250*GIB and shutil.disk_usage(ROOT).free > totale+4*GIB, "spazio")
    P.write_new_json(out/"stima.json", stime)
    for nome, n in stime.items():
        path = ROOT/nome
        with path.open("xb") as f:
            os.posix_fallocate(f.fileno(), 0, n)
            os.fsync(f.fileno())
        s = path.stat()
        print("riserva", path, n, s.st_blocks*512, flush=True)
        esigi(s.st_size == n and s.st_blocks*512 >= n, "riserva non fisica")
    return C.dimensione(ROOT)


def ingresso(out):
    ROOT.mkdir()
    P.write_new_json(out/"integrita.json", I.integrita())
    stime = {}
    for via in S.ORIGINI:
        model = None
        for fase in ("R0","R1","R2"):
            r = S.specifica(via, fase, "0"*64 if fase=="R2" else None)
            f = (out if fase=="R2" else ROOT)/(r["nome"]+".json")
            P.write_new_json(f,r)
            prep = T.prepara_ricetta(f)
            pn, cfg = prep["piano"], prep["cfg"]
            esigi(prep["rapporto"]["destinazione"]["stato"]=="nuova" and
                  pn.identita()["sha256_piano_tsv"]==PIANO, "piano")
            if model is None:
                model, proc, info = T.modello_reale(cfg,"cpu",prep["percorsi"]["adapter_iniziale"])
                rows = []
                for i, ids in enumerate(pn.lotti):
                    es = I.esempi(proc,prep,i,ids)
                    g,b,t = C.dati_lotto(T,prep,i,es,"cpu")
                    esigi(I.C.partizione(es,[prep["stats"][n] for n in ids],2,True) ==
                          prep["micro"][S.LOTTI[i]], "partizione 33653")
                    rows.append(dict(ids=ids, gruppi=g, t=t, firme=ST.firma(b), **T.conteggi_cpu(es,b)))
                esigi(sum(sum(x["t"]) for x in rows)==20024, "denominatore")
                P.write_new_json(out/(via+".json"),dict(modello=info,lotti=rows,stats=prep["stats"]))
                model.set_trainable("f1")
                riferimento = ST.firma(dict(T.tensori_di_stato(model)))
            st = ST.Stato(T,model,cfg,"cpu")
            init = ST.firma(dict(T.tensori_di_stato(model)))
            ST.confronto(riferimento, init, "inizializzazione")
            ident = leggi_json(prep["percorsi"]["adapter_iniziale"]/"identita.json")
            esigi(st.nomi["normuon"]+st.nomi["adamw"] == ident["gruppi"] and
                  all(not o.state for o in st.opt.ottimizzatori.values()), "gruppi genitore")
            elementi = Counter()
            for n,p in st.trainable:
                elementi[st.gruppi[n]] += p.numel()
            # Tre copie FP32 sovrastimano NorMuon. Margine per metadati e allineamento.
            prenotati = ((12*sum(elementi.values()) >> 20)+65) << 20
            for passo in cfg["salvataggi"]:
                stime[f'{r["nome"]}-{passo}.riserva'] = prenotati
            P.write_new_json(out/(r["nome"]+"-inizio.json"),dict(elementi=elementi, gruppi=st.nomi,
                             inventario=st.inv, pesi=init, ricetta=r, fissi=st.fissi))
            print("ingresso",r["nome"],pn.identita(),elementi,prenotati,flush=True)
            del st
            gc.collect()
        model.remove_hooks()
        del model
        gc.collect()
    esigi(not torch.cuda.is_initialized(), "CUDA sul precollaudo")
    return dict(byte=riserva(out, stime))


def riepilogo(via, verifica_file=False):
    tab = {}
    for fase in ("R0","R1","R2"):
        run = ROOT/f"tecnica-{via}-{fase}"
        rec = leggi(run/"passi.jsonl")
        pn = I.selezione(via)["piano"]
        C.controlla_registri(run,pn,fase,24)
        esigi(len(rec)==(20 if fase=="R2" else 24), "passi fisici")
        esiti = [leggi_json(f) for f in run.glob("esito-*.json")]
        metà = 8 if fase=="R2" else 4
        esigi(sorted((e["inizio"],e["limite"]) for e in esiti)==
              [(4 if fase=="R2" else 0,metà),(metà,24),(24,24)] and
              any(e.get("parita_bit")==metà+1 for e in esiti), "tentativi")
        for k in set(esiti[0]["gruppi"].values()):
            esigi(any(x["gruppi"][k]["norme"][3]>0 for x in rec), "nessuna variazione visibile "+k)
        firme = {}
        for passo in (metà,24):
            ck = ST.destinazione(run,passo)
            h = next(e["checkpoint"] for e in esiti if e["limite"]==passo and "checkpoint" in e)
            esigi(h == P.sha256_file(ck/"continuazione.json"),"identità salvata")
            if verifica_file:
                ST.verifica(ck,h)
            firme[str(passo)] = h
        if fase=="R2":
            esigi(leggi_json(run/"ricetta.json")["bivio"]==tab["R1"]["firme"]["4"], "origine R2")
        tab[fase] = dict(firme=firme, fisici=len(rec), sonde=leggi(run/"sonde.jsonl"),
                         file={str(p.relative_to(run)):P.sha256_file(p) for p in run.rglob("*")
                               if p.is_file() and p.name!="stato.pt"})
    return tab


def gpu(via):
    for fase in ("R0","R1","R2"):
        path = ROOT/f"tecnica-{via}-{fase}.json"
        if fase=="R2":
            r1 = ROOT/f"tecnica-{via}-R1"
            iniziale = next(r1.glob("esito-*-0-4.json"))
            digest = leggi_json(iniziale)["checkpoint"]
            esigi(P.sha256_file(ST.destinazione(r1,4)/"continuazione.json")==digest, "bivio")
            P.write_new_json(path, S.specifica(via,"R2",digest))
        for limite in (8 if fase=="R2" else 4,24,24):
            cmd = [sys.executable,"-u","-B","scripts/pilota1_addestramento.py","ricetta",str(path),
                   "--fino-al-passo",str(limite)]
            print(cmd,flush=True)
            subprocess.run(cmd, check=True)
    return riepilogo(via)


def main():
    start = time.perf_counter()
    op, sha = os.environ["SLURM_JOB_NAME"], os.environ["C3_SHA"]
    out = J.ROOT/os.environ["SLURM_JOB_ID"]
    links, risorse = controlla_job()
    out.mkdir()
    ambiente = dict(nodo=platform.node(),python=platform.python_version(),torch=str(torch.__version__),
                    transformers=transformers.__version__,cuda=torch.version.cuda,interprete=sys.executable)
    print(sha,op,risorse,ambiente,flush=True)
    if op==OPS[0]:
        stats = ingresso(out)
    else:
        cpu = J.ROOT/next(iter(links))
        C.dimensione(ROOT)
        if op==OPS[-1]:
            stats = {}
            for j, via in zip(list(links)[1:],S.ORIGINI,strict=True):
                stats[via] = riepilogo(via, True)
                ST.confronto(leggi_json(J.ROOT/j/"indice.json")["stats"], stats[via], via)
            ST.confronto(leggi_json(cpu/"integrita.json"), I.integrita(), "genitori finali")
            eventi = leggi(ROOT/"operazioni.jsonl")
            esigi(sum(e["n"] for e in eventi if e["tipo"]=="aggiornamenti")==213 and
                  sum(e.get("replica",False) for e in eventi)==9, "operazioni")
            stats["byte"] = C.dimensione(ROOT)
        else:
            stats = gpu(op.removeprefix("mv-tr-"))
    esigi(controlla_job()==(links,risorse),"mutazione")
    P.write_new_json(out/"indice.json",dict(job=out.name,op=op,sha=sha,ok=True,precedenti=links,
        piano=PIANO,slurm=risorse,files=J.prodotti(out),stats=stats,ambiente=ambiente,
        secondi=time.perf_counter()-start))


if __name__=="__main__":
    main()
