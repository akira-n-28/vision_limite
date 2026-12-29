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

OPS = ["mv-tr-controllo", "mv-tr-memoria", "mv-tr-riscontro"]
DURATE = [25, 55, 40]
LEDGER = "41bdb1bf0e568cbc38f406ff7330f3e810a8d8cc194d88869f55665f6487a95e"
PIANO = "82b0aa2291f0af413326c5ff8565d9a65c97122af742c2c5f3b0ed97aa362007"


def controlla_job(via=None):
    e = os.environ
    op, sha, job = e["SLURM_JOB_NAME"], e["C3_SHA"], e["SLURM_JOB_ID"]
    ids = e["TR_PRIOR"].split(":")[1:]
    i = OPS.index(op)
    gpu = i == 1
    esigi(via is None or op=="mv-tr-"+via, "via")
    esigi(Path.cwd()==ROOT.parents[1] and e["OUTPUT_ROOT"]==str(ROOT.parent) and
          e["RUN_PYTHON"]==sys.executable and e["HF_HUB_OFFLINE"]==e["TRANSFORMERS_OFFLINE"]=="1"
          and len(ids)==i and len(set(ids+[job]))==i+1 and all(j.isdigit() for j in ids+[job]), "ambiente")
    checkout()
    links = J.legami(sha, ids, ops=OPS, firma=PIANO, ledger=LEDGER, righe=1943, limite="trainer-9e18747")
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
PRECEDENTI = {
    "33665":"e4d2b049c2950df394c8a9517cd967a984eb2b8bb7a3f8182f8f7952947b9803",
    "33666":"fcbe54142260ba13da06c3c1868a6087d356ac9f1ea402ad462a92a036a670c7",
    "33667":"dc4b3346c0fe924d0f0a7decd2b07d075a64e50c8c3b5701eddb4c36c199c159",
}
INCIDENTE = {
    "operazioni.jsonl": "2eee27e6219273f7cc682edf3f5cc388ef9692e82f00bb1b6467d6424d835db9",
    "tecnica-memoria-R0/riferimento.json": "50f5c939dfdb2e9f32272dae4c037ca4389716c81444bebd23466a350fb644c0",
    "tecnica-memoria-R0/checkpoint/passo-000004/continuazione.json":
        "5c0b7220e89770905e88077cef4628517c4e853ef3e8d3eb32b31a3b4812f8e9",
    "tecnica-memoria-R0/passi.jsonl": "017babfeeec8ef45f1504633e53b19ead81b2771441fd12da4137c864971da7d",
    "tecnica-memoria-R0/consumati.tsv": "6cb528275576ff86dae901fa3b8143ff9e9336be93a170147e1d6cb7736cda8e",
    "tecnica-memoria-R0/esito-33668-0-4.json": "7fca1d66ab19cd0105351010a2e09e7bf25591e1dbc1cde43021d52fff0939a5",
}


def pregresso():
    esigi(P.sha256_file(CPU/"indice.json")==INDICE and J.prodotti(CPU)==leggi_json(CPU/"indice.json")["files"],
          "origine 33655")
    esigi(all(P.sha256_file(J.ROOT/j/"indice.json")==h for j,h in PRECEDENTI.items()), "indici 33665–67")
    esigi(all(P.sha256_file(ROOT/n)==h for n,h in INCIDENTE.items()), "incidente 33668")
    esigi(P.sha256_file(ROOT.parent/"logs/mv-tr-memoria-33668.err")==
          "811975e2d03389974dbabe32a7472bcc0b360a5fb9381b52883b51d8b0408cfc", "arresto Memoria")
    r0 = ROOT/"tecnica-memoria-R0"
    esigi(ST.ultimo(r0)==(ST.destinazione(r0,4),INCIDENTE[
          "tecnica-memoria-R0/checkpoint/passo-000004/continuazione.json"]), "origine ripresa")


def recupero():
    pregresso()
    ST.confronto(leggi_json(CPU/"integrita.json"),I.integrita(),"origine iniziale")
    totali = Counter()
    for e in leggi(ROOT/"operazioni.jsonl"):
        totali[e["tipo"]] += e["n"]
    esigi(totali==dict(aggiornamenti=119,sonde=12,decode=212),"bilancio incidente")
    for nome,byte in leggi_json(CPU/"stima.json").items():
        if not (nome.endswith("-R2-24.riserva") or
                (nome.startswith("tecnica-memoria") and nome!="tecnica-memoria-R0-4.riserva")):
            continue
        st = (ROOT/nome).stat()
        esigi(st.st_size==byte and st.st_blocks*512>=byte,"riserva "+nome)
    for via in S.ORIGINI:
        for fase in ("R0","R1","R2"):
            f = ROOT/f"tecnica-{via}-{fase}.json"
            if via=="memoria" and fase=="R2":
                f = CPU/f.name
            prep = T.prepara_ricetta(f)
            nuova = via=="memoria" and fase!="R0"
            esigi(prep["piano"].identita()["sha256_piano_tsv"]==PIANO and
                  (prep["rapporto"]["destinazione"]["stato"]=="nuova")==nuova,"destinazione")
    for via,j in (("diretto","33666"),("c3","33667")):
        ST.confronto(leggi_json(J.ROOT/j/"indice.json")["stats"],riepilogo(via,True),via)
    return dict(precedenti=PRECEDENTI,incidente=INCIDENTE,indice=INDICE,conto=totali,
                conservati=riepilogo("memoria",True,incidente=True),byte=C.dimensione(ROOT))


def riepilogo(via, verifica_file=False, incidente=False):
    tab = {}
    for fase in (["R0"] if incidente else ["R0","R1","R2"]):
        run = ROOT/f"tecnica-{via}-{fase}"
        rec = leggi(run/"passi.jsonl")
        pn = I.selezione(via)["piano"]
        negativo = run/"parita-negativa.json"
        metà = 8 if fase=="R2" else 4
        parziale = incidente or negativo.is_file()
        ultimo = metà if parziale else 24
        C.controlla_registri(run,pn,fase,ultimo)
        esigi(len(rec)==ultimo-(4 if fase=="R2" else 0), "passi fisici")
        esiti = [leggi_json(f) for f in run.glob("esito-*.json")]
        tentativi = [(4 if fase=="R2" else 0,metà)]
        if not parziale:
            tentativi += [(metà,24),(24,24)]
            esigi(any(e.get("parita_bit")==metà+1 for e in esiti), "parità")
        elif not incidente:
            tentativi.append((metà,metà))
            x = leggi_json(negativo)
            esigi(x["esito"]=="inconcludente" and x["passo"]==metà+1 and x["diversi"] and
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
    esigi(via=="memoria", "solo recupero Memoria")
    pregresso()
    for fase in ("R0","R1","R2"):
        path = ROOT/f"tecnica-{via}-{fase}.json"
        if fase=="R2":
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

        metà = 8 if fase=="R2" else 4
        if fase!="R0":
            esigi(esegui(metà)==0, "prefisso")
        rc = esegui(24)
        if rc==3:
            esigi((ROOT/path.stem/"parita-negativa.json").is_file(), "manca il riscontro negativo")
            esigi(esegui(metà)==0, "diagnosi indipendente senza aggiornamenti")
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
            esigi(all(P.sha256_file(J.ROOT/j/"indice.json")==h for j,h in PRECEDENTI.items()), "indici precedenti")
            for via,j in (("diretto","33666"),("c3","33667"),("memoria",list(links)[1])):
                stats[via] = riepilogo(via, True)
                ST.confronto(leggi_json(J.ROOT/j/"indice.json")["stats"], stats[via], via)
            ST.confronto(leggi_json(CPU/"integrita.json"), I.integrita(), "genitori finali")
            eventi = leggi(ROOT/"operazioni.jsonl")
            scarti = 2+sum(d["parita"]=="inconcludente" for v in S.ORIGINI for d in stats[v].values())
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
