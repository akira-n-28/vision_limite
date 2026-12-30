"""Ammissione, processi e chiusura del confronto a revisione fissa."""
import os
import shutil
import subprocess
import sys

import torch

import calibrazione_job as H
import continuazioni_job as J
import continuazioni_scienza as CS
from continuazioni_scienza import ROOT,CT,S,ST,P,I,leggi,leggi_json,esigi
from limite_vl import ricetta

ARCHIVIO = H.J.ROOT
GIB = 1<<30


def spazio(ids):
    n = CT.dimensione(ROOT,limite=244) if ROOT.exists() else 0
    for j in ids:
        for f in (ARCHIVIO/j,ARCHIVIO/(".tmp-"+j)):
            n += CT.dimensione(f,limite=2)
    esigi(n<248*GIB,"spazio senza margine per i log")
    return n


def preventivo(schede):
    # Secondi del 33738-40, finestra 13..24. Modello conservativo lineare in token utili.
    riferimento = {"c3":[.485,.704,.967],"memoria":[.489,.735,.981],"diretto":[.464,.696,.942]}
    def fattore(g):
        return max(1,sum(r["token"] for r in g)/len(g)/(9140/12))
    comune,torre = fattore(schede),fattore(schede[256:])
    # 3 avvii, 7 stati, 3 riletture, margine di regia e CE.
    fissi = dict(avvio=300,stati=2*6+3*90+2*115,riletture=360,regia=210,ce=60)
    totale = {v:2048*(a+b)*comune+1792*c*torre+sum(fissi.values()) for v,(a,b,c) in riferimento.items()}
    return dict(secondi=totale,scala=[comune,torre],fissi=fissi,storico=riferimento,
                intermedia=1.92*3600+9*165+240,byte_stati=203.16*GIB)


def riserve(stime):
    return {f"scienza-{v}-{f}-{k}.riserva":stime[f"tecnica-{v}-{f}-24.riserva"]
            for v in J.ORDINE for f in H.REGIMI for k in ([256,1024,2048] if f=="R1" else [1024,2048])}


def ammetti(out,links):
    esigi(not os.path.lexists(ROOT),"radice scientifica occupata")
    J.B.autentica(ARCHIVIO)
    note = H.storici()
    v = J.vincoli(links)
    a,b = ARCHIVIO/v["dati"],ARCHIVIO/v["piano"]
    ST.confronto(J.B.verifica_scienza(ARCHIVIO/"33652",ARCHIVIO/"33735",a),
                 leggi_json(a/"controlli.json"),"corpus")
    atteso = J.T.piano_scienza(*(leggi(a/(k+".jsonl")) for k in ("geometrie","altri-train","testi-train")),
                                leggi(ARCHIVIO/"33736/piano.jsonl"))
    esigi(atteso==leggi(b/"piano.jsonl"),"riproduzione")
    import continuazioni_intermedia as E
    import batteria_inferenza as F
    panel = leggi_json(b/"intermedia.json")
    esigi(P.sha256_file(b/"ingressi.jsonl")==panel["input"] and panel["parser"]==P.sha256_file(E.__file__)
          and panel["v2"]==P.sha256_file(E.K.__file__) and
          all(t["lunghezza"]+3072<=F.contesto() for r in leggi(b/"ingressi.jsonl") for t in r["prompt"].values()),
          "pannello, sorgenti e contesto")
    piano = None
    for via in J.ORDINE:
        for fase in H.REGIMI:
            r = S.scientifica(via,fase,v,"0"*64 if fase=="R2" else None)
            f = out/(r["nome"]+".json")
            # Solo in memoria si usa il segnaposto. Il file incompleto non è una ricetta caricabile.
            P.write_new_json(f,dict(r,bivio=None))
            if fase=="R2":
                cfg = ricetta.config_trainer(S.valida(r))
                prep = I.prepara(r,cfg,ricetta.percorsi(r))
            else:
                prep = H.T.prepara_ricetta(f)
            esigi(prep["rapporto"]["destinazione"]["stato"]=="nuova","destinazione")
            piano = piano or prep["piano"].identita()
            ST.confronto(piano,prep["piano"].identita(),"piano comune")
            esigi(len(prep["piano"].lotti)==2048 and prep["cfg"]["seme"]==J.SCI["seme"],"durata")
    forme = {tuple(g) for row in leggi(b/"per-id.jsonl") for g in row["griglie"]}
    vecchie = leggi_json(ARCHIVIO/"33737/griglie-cpu.json")
    esigi(len(vecchie)==51 and all(len(p["prove"])==6 for p in vecchie),"copertura 33737")
    note.update(tuple(p["forma"]) for p in vecchie)
    with H.L.stretta():
        prove = [H.N.verifica(*H.N.ingressi(forma,"cpu",32),lambda *a:None) for forma in sorted(forme-note)]
    P.write_new_json(out/"griglie-cpu.json",prove)
    costo = preventivo(leggi_json(b/"selezione.json")["schede"])
    print("previsione",costo,flush=True)
    P.write_new_json(out/"previsione.json",costo)
    esigi(max(costo["secondi"].values())<=7200 and costo["intermedia"]<=10800,"previsione fuori tetto")
    stime = riserve(leggi_json(ARCHIVIO/"33737/stima.json"))
    esigi(len(stime)==21 and sum(stime.values())<210*GIB and
          shutil.disk_usage(ARCHIVIO).free>sum(stime.values())+35*GIB and not torch.cuda.is_initialized(),"capienza")
    ROOT.mkdir()
    spazio_riservato = H.riserva(out,stime,root=ROOT)
    x = dict(ammesso=True,sha=os.environ["C3_SHA"],vincoli=v,genitori=H.INDICE,calendario=S.LUNGO,
             soglie=S.SOGLIE,ordine=J.ORDINE,piano=piano,stime=stime,spazio=spazio_riservato,
             griglie=sorted(forme),nuove=len(prove),preventivo=costo,pannello=panel)
    P.write_new_json(out/"ammissione.json",x)
    return x


def cella(links,via,fase,pesante=False,*,replay=None):
    if replay is None:
        r = J.risolta(links,via,fase)
        run = ROOT/r["nome"]
    else:
        r = S.valida(replay)
        esigi(r["autorizzazione"]==S.REPLAY and r["via"]==via and fase=="R1" and r["replay"]["dose"]==1,
              "controllo replay")
        run = ROOT.parent/S.REPLAY/r["nome"]
    cfg = ricetta.config_trainer(r)
    v = r["vincoli"]
    lotti = leggi(ARCHIVIO/v["piano"]/"piano.jsonl")
    pn = S.Piano(cfg["seme"],1,8,1,tuple(tuple(row["id"] for row in g) for g in lotti))
    ricetta.stato_destinazione(run,r,cfg,pn)
    CT.controlla_registri(run,pn,fase,2048,256)
    primo = 256 if fase=="R2" else 0
    def esito(inizio):
        f, = run.glob(f"esito-*-{inizio}-2048.json")
        return leggi_json(f)
    avvio,fine = esito(primo),esito(2048)
    esigi(avvio["inizio"]==primo and avvio["limite"]==2048 and fine["inizio"]==2048 and
          avvio["checkpoint"]==fine["origine"]==ST.ultimo(run)[1],"rilettura finale")
    if primo:
        esigi(avvio["origine"]==r["bivio"] and avvio["bivio"]["momenti_torre"]==0,"importazione")
    firme = {}
    for n in cfg["salvataggi"]:
        d = ST.destinazione(run,n)
        h = avvio["checkpoint_scientifici"][str(n)]["manifesto"]
        x = ST.verifica(d,h) if pesante else leggi_json(d/"continuazione.json")
        esigi(P.sha256_file(d/"continuazione.json")==h and x["passo"]==n and x["via"]==via and
              x["fase"]==fase and x["extra"]["numerica"]==r["numerica"] and
              x["byte"]==(d/"stato.pt").stat().st_size,"identità")
        ST.verifica_prefisso(d,x,pn,256)
        if n==2048:
            ST.confronto(x["extra"]["imposti"],fine["imposti"],"rilettura")
        if fase!="R0":
            esigi(sum(k.startswith("language_model.") for k in x["firma"]["stato"]["master"])==599,"decoder")
        esigi(sum(k.startswith("vision.") for k in x["firma"]["stato"]["master"])==
              (405 if fase=="R2" else 0),"torre")
        firme[str(n)] = dict(manifesto=h,stato=x["sha256"],byte=x["byte"])
    passi = leggi(run/"passi.jsonl")
    esigi(len(passi)==2048-primo and all(any(p["gruppi"][k]["norme"] and p["gruppi"][k]["norme"][1]>0
          for p in passi) for k in avvio["ordine"]),"gruppo immobile")
    token = {x["id"]:x["utili"] for x in leggi(ARCHIVIO/v["piano"]/"per-id.jsonl") if x["via"]==via}
    for p in passi:
        j = p["passo"]
        esigi(j==p["lotto"] and sum(token[k] for k in p["ids"])==p["token_supervisionati"] and
              all(not g["assenti"] for g in p["gruppi"].values()),"registro")
        for k,g in p["gruppi"].items():
            lr = dict(violetto=1e-5,siglip2=2e-6,normuon=6e-4,adamw=5e-5)[k]
            f = CS.fattore(j-256,1792,90) if k=="siglip2" else CS.fattore(j,2048,102)
            esigi(abs(g["lr"]/lr-f)<1e-15,"LR")
    for n in ([0] if fase=="R0" or replay else [])+[1024,2048]:
        ce = leggi_json(run/f"ce-{n}.json")
        esigi(len(ce)==len({r["id"] for r in ce})==32 and sum(r["split"]=="train" for r in ce)==16 and
              all(sum(x["token"] for x in r["parti"].values())==r["token"] and
                  abs(sum(x["nll"] for x in r["parti"].values())-r["nll"])<1e-8 for r in ce),"CE forzata")
    return dict(firme=firme,aggiornamenti=len(passi),prefisso=primo,logici=2048,
                file={str(p.relative_to(run)):P.sha256_file(p) for p in run.rglob("*")
                      if p.is_file() and p.name!="stato.pt"})


def confronto(via):
    def apri(f,n):
        return leggi_json(ROOT/f"scienza-{via}-{f}/confronto-{n}.json")
    a,b = apri("R0",1),apri("R1",1)
    c,d = apri("R1",257),apri("R2",257)
    esigi(a["ids"]==b["ids"] and c["ids"]==d["ids"] and c["dopo"]["stato"]["rng"]==
          d["dopo"]["stato"]["rng"],"input o RNG")
    return dict(primo=H.comune(a,b,False),bivio=H.comune(c,d,True),
                loss_iniziali=[a["loss"],b["loss"]],scarto_norme=max(
                    abs(a["norme"][k]-b["norme"][k]) for k in a["norme"]))


def addestra(out,links,x):
    i = len(links)-3
    via = list(J.ORDINE)[i]
    spesa = CS.Spesa()
    esigi(spesa.totali["aggiornamenti"]==5888*i,"avanzamento")
    for nome,n in x["stime"].items():
        if nome.startswith("scienza-"+via+"-"):
            ST.controlla(ROOT/nome)
            s = (ROOT/nome).stat()
            esigi(s.st_size==n and s.st_blocks*512>=n,"riserva")
    risultati = {}
    for fase in J.ORDINE[via]:
        r = J.risolta(links,via,fase)
        path = ROOT/(r["nome"]+".json")
        P.write_new_json(path,r)
        cmd = [sys.executable,"-u","-B","scripts/pilota1_addestramento.py","ricetta",str(path),
               "--fino-al-passo","2048"]
        for operazione in ("training","rilettura"):
            print(operazione,cmd,flush=True)
            subprocess.run(cmd,check=True)
            esigi(ST.ultimo(ROOT/r["nome"])[0]==ST.destinazione(ROOT/r["nome"],2048),"finale")
        risultati[fase] = cella(links,via,fase)
        P.write_new_json(out/(fase+".json"),risultati[fase])
    risultati["confronti"] = confronto(via)
    risultati["operazioni"] = CS.Spesa().verifica()
    esigi(risultati["operazioni"]["aggiornamenti"]==5888*(i+1),"conteggio")
    return risultati


def chiudi_training(links):
    H.storici()
    spesa = CS.Spesa().verifica()
    esigi(spesa["aggiornamenti"]==17664 and spesa["ce"]==672 and spesa["decode"]<=1024,"contabilità")
    celle,puro,stessi = {},None,None
    lavori = list(links)[3:6]
    for via,j in zip(J.ORDINE,lavori,strict=True):
        x = leggi_json(ARCHIVIO/j/"indice.json")["stats"]
        ST.confronto(x["confronti"],confronto(via),via)
        for fase in J.ORDINE[via]:
            stato = cella(links,via,fase,True)
            ST.confronto(stato,x[fase],via+" "+fase)
            nome = f"scienza-{via}-{fase}"
            celle[nome] = stato["firme"]
            ce = leggi_json(ROOT/nome/"ce-1024.json")
            attesi = [(r["id"],r["input"],r["token"],r["consumo"]) for r in ce]
            stessi = stessi or attesi
            ST.confronto(stessi,attesi,"pannello CE")
            if fase=="R0":
                (apertura,) = (ROOT/nome).glob("esito-*-0-2048.json")
                riferimento = leggi_json(apertura)["imposti"]["fp32"]["richieste"]["testo"]
                for n in (1024,2048):
                    m = leggi_json(ST.destinazione(ROOT/nome,n)/"continuazione.json")
                    dec = {k:v for k,v in m["fissi"].items() if k.startswith("language_model.")}
                    firma = dict(pesi=dec,logit=m["extra"]["imposti"]["fp32"]["richieste"]["testo"])
                    esigi(len(dec)==599 and firma["logit"]==riferimento,"base pura")
                    puro = puro or firma
                    ST.confronto(puro,firma,"identità R0")
    esigi(len(celle)==9 and sum(map(len,celle.values()))==21,"copertura")
    return dict(celle=celle,spesa=spesa,puro=I.C.C.impronta(puro),logici=18432,ammesso=True)


def esegui(out,links,x):
    i = len(links)
    if i in (3,4,5):
        return addestra(out,links,x)
    if i==6:
        return chiudi_training(links)
    import continuazioni_intermedia as E
    verifica = leggi_json(ARCHIVIO/list(links)[6]/"indice.json")["stats"]
    esigi(verifica["ammesso"] and len(verifica["celle"])==9,"chiusura training")
    if i==7:
        return E.genera(out,x,verifica)
    esigi(i==8,"fase")
    return E.punteggio(out,x,verifica,ARCHIVIO/list(links)[7])
