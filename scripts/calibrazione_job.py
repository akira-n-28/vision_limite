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

OPS = ["mv-tr-controllo", "mv-tr-diretto", "mv-tr-c3", "mv-tr-memoria", "mv-tr-riscontro"]
DURATE = [20, 25, 55, 55, 45]
LEDGER = "c7b2dd584edaed0728ec4f6f2ffb9310b501bedec586248c4a24603f75719979"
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
    links = J.legami(sha, ids, ops=OPS, firma=PIANO, ledger=LEDGER, righe=1939, limite="trainer-9e18747")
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


CPU = J.ROOT/"33655"
INDICE = "ad86d2c09c533a1b554d78085eb0ca5cd2a22d4fac68a4cd57fe2a9f20659eb4"
INCIDENTE = {
    "operazioni.jsonl": "15b774233959ded71da1efa9b31614e02760daa183298dab4aaaed291e1e0b63",
    "tecnica-diretto-R2/parita-negativa.json": "d06c8c200cb2a41fcf729ebafcf0cf02c1cc569831bef6cc59a1676204def0ee",
    "tecnica-diretto-R2/riferimento.json": "18ece28992aa4ef831d9f792b7ee5607e17fb120ef22a54eb03359fa06bb46b0",
    "tecnica-diretto-R2/checkpoint/passo-000008/continuazione.json":
        "8d3bffef988b7dd9ed347b82dc9304fb44c9038d47ba9a5dde342f54f74d6d5b",
    "tecnica-diretto-R2/passi.jsonl": "64cdc0a16e23f061c60d19ebcb9483681c95a5a781b87f47445a3afff12e3881",
    "tecnica-diretto-R2/consumati.tsv": "47b6692e7737cee61c48c79ef58c49875542044421eaf39829709d62e905c4cc",
}


def pregresso():
    esigi(P.sha256_file(CPU/"indice.json")==INDICE and J.prodotti(CPU)==leggi_json(CPU/"indice.json")["files"],
          "origine 33655")
    esigi(all(P.sha256_file(ROOT/n)==h for n,h in INCIDENTE.items()), "incidente 33656")
    esigi(P.sha256_file(ROOT.parent/"logs/mv-tr-diretto-33656.err")==
          "cbfd93e077b13af9a3b79c98e6e6f57ef7a925152e2c70e9cb06fa6f70703c2f", "errore iniziale")
    controllo = J.ROOT/"33660/indice.json"
    esigi(P.sha256_file(controllo)=="9ff3088dce88cf7be9e8c4a7648aab7ff2e47b6be8ca7f77249614c234985275"
          and P.sha256_file(ROOT.parent/"logs/mv-tr-diretto-33661.err")==
          "d0f3b83b32b9f57fad0f02004ef177c78768411dc895f805670a34db65276abe", "diagnosi 33661")
    for fase, info in leggi_json(controllo)["stats"]["conservati"].items():
        run = ROOT/("tecnica-diretto-"+fase)
        esigi(all(P.sha256_file(run/n)==h for n,h in info["file"].items()), "stato 33660")
    r2 = ROOT/"tecnica-diretto-R2"
    esigi(not any((r2/n).exists() for n in ("diagnosi.json","sonde.jsonl")), "diagnosi già avviata")
    esigi(ST.ultimo(r2)==(ST.destinazione(r2,8),INCIDENTE[
          "tecnica-diretto-R2/checkpoint/passo-000008/continuazione.json"]), "origine ripresa")


def recupero():
    pregresso()
    ST.confronto(leggi_json(CPU/"integrita.json"),I.integrita(),"origine iniziale")
    totali = Counter()
    for e in leggi(ROOT/"operazioni.jsonl"):
        totali[e["tipo"]] += e["n"]
    esigi(totali==dict(aggiornamenti=57,sonde=4,decode=96),"bilancio incidente")
    for nome,byte in leggi_json(CPU/"stima.json").items():
        if nome.startswith("tecnica-diretto") and nome!="tecnica-diretto-R2-24.riserva":
            continue
        st = (ROOT/nome).stat()
        esigi(st.st_size==byte and st.st_blocks*512>=byte,"riserva "+nome)
    for via in S.ORIGINI:
        for fase in ("R0","R1","R2"):
            f = ROOT/f"tecnica-{via}-{fase}.json"
            if via!="diretto" and fase=="R2":
                f = CPU/f.name
            prep = T.prepara_ricetta(f)
            esigi(prep["piano"].identita()["sha256_piano_tsv"]==PIANO and
                  (prep["rapporto"]["destinazione"]["stato"]=="nuova")== (via!="diretto"),"destinazione")
    return dict(precedenti=INCIDENTE,indice=INDICE,conto=totali,
                conservati=riepilogo("diretto",True,incidente=True),byte=C.dimensione(ROOT))


def riepilogo(via, verifica_file=False, incidente=False):
    tab = {}
    for fase in ("R0","R1","R2"):
        run = ROOT/f"tecnica-{via}-{fase}"
        rec = leggi(run/"passi.jsonl")
        pn = I.selezione(via)["piano"]
        negativo = run/"parita-negativa.json"
        parziale = fase=="R2" and (incidente or negativo.is_file())
        ultimo = 8 if parziale else 24
        C.controlla_registri(run,pn,fase,ultimo)
        esigi(len(rec)==ultimo-(4 if fase=="R2" else 0), "passi fisici")
        esiti = [leggi_json(f) for f in run.glob("esito-*.json")]
        metà = 8 if fase=="R2" else 4
        tentativi = [(4 if fase=="R2" else 0,metà)]
        if not parziale:
            tentativi += [(metà,24),(24,24)]
            esigi(any(e.get("parita_bit")==metà+1 for e in esiti), "parità")
        elif not incidente:
            tentativi.append((8,8))
            x = leggi_json(negativo)
            esigi(x["esito"]=="inconcludente" and x["passo"]==9 and x["diversi"] and
                  x["riferimento"]==P.sha256_file(run/"riferimento.json") and (run/"diagnosi.json").is_file(),
                  "arresto non documentato")
        esigi(sorted((e["inizio"],e["limite"]) for e in esiti)==tentativi, "tentativi")
        for k in set(esiti[0]["gruppi"].values()):
            esigi(any(x["gruppi"][k]["norme"][3]>0 for x in rec), "nessuna variazione visibile "+k)
        firme = {}
        for passo in ([metà] if parziale else [metà,24]):
            ck = ST.destinazione(run,passo)
            h = next(e["checkpoint"] for e in esiti if e["limite"]==passo and "checkpoint" in e)
            esigi(h == P.sha256_file(ck/"continuazione.json"),"identità salvata")
            if verifica_file:
                ST.verifica(ck,h)
            firme[str(passo)] = h
        if fase=="R2":
            esigi(leggi_json(run/"ricetta.json")["bivio"]==tab["R1"]["firme"]["4"], "origine R2")
        tab[fase] = dict(firme=firme, fisici=len(rec), parita="inconcludente" if parziale else "bit",
                         sonde=[] if parziale and incidente else leggi(run/"sonde.jsonl"),
                         file={str(p.relative_to(run)):P.sha256_file(p) for p in run.rglob("*")
                               if p.is_file() and p.name!="stato.pt"})
    return tab


def gpu(via):
    if via=="diretto":
        pregresso()
    for fase in (["R2"] if via=="diretto" else ["R0","R1","R2"]):
        path = ROOT/f"tecnica-{via}-{fase}.json"
        if fase=="R2" and via!="diretto":
            r1 = ROOT/f"tecnica-{via}-R1"
            iniziale = next(r1.glob("esito-*-0-4.json"))
            digest = leggi_json(iniziale)["checkpoint"]
            esigi(P.sha256_file(ST.destinazione(r1,4)/"continuazione.json")==digest, "bivio")
            P.write_new_json(path, S.specifica(via,"R2",digest))

        def esegui(limite):
            cmd = [sys.executable,"-u","-B","scripts/pilota1_addestramento.py","ricetta",str(path),
                   "--fino-al-passo",str(limite)]
            print(cmd,flush=True)
            return subprocess.run(cmd).returncode

        if via=="diretto":
            esigi(fase=="R2" and esegui(8)==0, "solo diagnosi dal checkpoint 8")
            continue
        esigi(esegui(8 if fase=="R2" else 4)==0, "prefisso")
        rc = esegui(24)
        if rc==3 and fase=="R2":
            esigi((ROOT/path.stem/"parita-negativa.json").is_file(), "manca il riscontro negativo")
            esigi(esegui(8)==0, "diagnosi indipendente senza aggiornamenti")
        else:
            esigi(rc==0 and esegui(24)==0, "ripresa o rilettura")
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
        stats = recupero()
    else:
        C.dimensione(ROOT)
        if op==OPS[-1]:
            stats = {}
            for j, via in zip(list(links)[1:],S.ORIGINI,strict=True):
                stats[via] = riepilogo(via, True)
                ST.confronto(leggi_json(J.ROOT/j/"indice.json")["stats"], stats[via], via)
            ST.confronto(leggi_json(CPU/"integrita.json"), I.integrita(), "genitori finali")
            eventi = leggi(ROOT/"operazioni.jsonl")
            scarti = 1+sum(stats[v]["R2"]["parita"]=="inconcludente" for v in S.ORIGINI)
            fisici = sum(x["fisici"] for via in stats.values() for x in via.values())
            esigi(sum(e["n"] for e in eventi if e["tipo"]=="aggiornamenti")==fisici+9+scarti and
                  sum(e.get("replica",False) for e in eventi)==9, "operazioni")
            stats.update(byte=C.dimensione(ROOT),fisici=fisici,scarti=scarti)
        else:
            stats = gpu(op.removeprefix("mv-tr-"))
    print("Esiti di parità", {k:v.get("parita") for k,v in stats.items() if isinstance(v,dict)},flush=True)
    esigi(controlla_job()==(links,risorse),"mutazione")
    P.write_new_json(out/"indice.json",dict(job=out.name,op=op,sha=sha,ok=True,precedenti=links,
        piano=PIANO,slurm=risorse,files=J.prodotti(out),stats=stats,ambiente=ambiente,
        secondi=time.perf_counter()-start))


if __name__=="__main__":
    main()
