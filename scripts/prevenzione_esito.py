"""Rilettura dai byte, punteggi tecnici e proiezioni per frequenza e forma."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import math
import statistics

from prevenzione_tecnica import (A, C, D, G, P, H, T, leggi, scrivi, esigi, controlla, sorgenti, sigilla, archivio)
from prevenzione_zero import TESTO, dettagli, decode_until_eos
from limite_vl import algebra_grafico_correttore as K


def effetti(x):
    a,b,c,d = [x[k] for k in ("000","001","100","101")]
    return {"000-testo":a-x[TESTO],"001-000":b-a,"101-100":d-c,"100-000":c-a,"101-001":d-b,
            "interazione":d-c-b+a}


def giudica(r,k,tok):
    g = r["g"]
    testo,eos,n = decode_until_eos(tok,g["token_ids"])
    esigi((testo,eos,n)==(g["testo"],g["eos"],g["token_generati"]) and n+eos==len(g["token_ids"])==g["passi"]
          and (eos or n==3072) and g["argmax"]==g["token_ids"][0],"arresto")
    voto = K.valuta("somma",testo,k["gold"])
    return dict(id=k["id"],famiglia=k["famiglia"],tipo=k["tipo"],cella=r["cella"],riuso=r["riuso"],
                valore=voto["valore"],estratta=voto["estratta"],gold=k["gold"],corretto=voto["esito"]=="corretto",
                boxed=K.ha_boxed(testo),limite=not eos,immediato=r["eos_immediato"],breve=r["entro_quattro"],
                lunghezza=n,secondi=g["tempo_s"],picco=g["picco_byte"],ripetizioni=r["ripetizioni_8grammi"],
                p_eos=g["p_eos"],rango_eos=g["rango_eos"],nll=r["nll"]["segmenti"]["totale"]["media"],
                prefissi={j:K.valuta("somma",s,k["gold"])["esito"] for j,s in r["prefissi"].items()})


def budget(cpu,cal,batch):
    punti = defaultdict(list)
    for j in range(14):
        l = H.leggi(cal/f"lotto-{batch}-{j}.json")
        esigi(l["batch"]==batch and l["grad_pre"].keys()==l["grad_post"].keys()
              and len(l["grad_pre"])==19 and math.isfinite(l["norma"]),"misura")
        punti[l["tipo"],l["con_D"]].append(l)
    scenari = H.leggi(cpu/"scenari.json")
    out = {}
    for nome in scenari:
        if not nome.isdecimal():
            continue
        out[nome] = {}
        for v in A.VARIANTI:
            sec = []
            superati = Counter()
            for b in leggi(cpu/f"lotti-{nome}-{v}.jsonl"):
                camp = punti[b["tipo"],b["derivazione"]]
                esigi(len(camp)==2,"copertura forme")
                def dist(l):
                    return abs(math.log(l["larghezza"]/b["larghezza"]))+abs(math.log(l["patch"]/b["patch"]))
                if b["larghezza"]>max(l["larghezza"] for l in camp):
                    superati[b["tipo"]] += 1
                tempi = [l["secondi"] for l in camp]
                sec.append((min(tempi),min(camp,key=dist)["secondi"],max(tempi)))
            out[nome][v] = dict(secondi=[sum(a) for a in zip(*sec)],oltre=superati)
    return out


def verifica(out,ris,base,pac,cpu,pre,zero,cal):
    out.mkdir(parents=True)
    cartelle = [ris,base,pac,cpu,pre,zero,cal]
    indici = [controlla(path) for path in cartelle]
    esigi(indici[4]["sorgenti"]==sorgenti(pac) and indici[-1]["zero"]==zero.name and
          indici[-2]["pre"]==indici[-1]["pre"]==pre.name,"catena")
    proc = D.pilota.processore_cpu()
    old = archivio(proc)
    inputs = leggi(pre/"ingressi.jsonl")
    keys = {k["id"]:k for k in leggi(pre/"chiavi.jsonl")}
    misure, contrasti = [], []
    for j,i in enumerate(inputs):
        x = i["id"]
        celle = {TESTO,"101"}
        if i["matrice"]:
            celle.update(["000","001","100"])
        if "grafico" in i:
            celle.update(["coerente","irrilevante","griglia"])
        rows = leggi(zero/f"misure-{j:02}.jsonl")
        esigi(len(rows)==len(celle) and {r["cella"] for r in rows}==celle,"copertura")
        by = {}
        for r in rows:
            c = r["cella"]
            g = r["g"]
            esigi(r["id"]==x and r["riuso"]==((x,c) in old),"ID")
            if r["riuso"]:
                esigi(g==old[x,c],"riuso")
            campo = dict(coerente="grafico",irrilevante="righe",griglia="griglia").get(c,"bianco")
            ex = (T.pilota.esempio_violetto(proc,i["testo"]) if c==TESTO else
                  T.pilota.esempio_c3(proc,(pre/i[campo]).read_bytes(),i["testo"]))
            esigi(g["prompt_ids"]==ex.input_ids.tolist(),"prompt")
            by[c] = giudica(r,keys[x],proc.tokenizer)
            misure.append(by[c])
        if i["matrice"]:
            contrasti.append(dict(id=x,effetti={k:effetti({c:b[k] for c,b in by.items()})
                                  for k in ("corretto","boxed","limite","lunghezza","p_eos","nll","ripetizioni")}))
    esigi(len(misure)==62 and len(contrasti)==8,"matrice")
    scrivi(out/"per_id.jsonl",misure)
    scrivi(out/"contrasti.jsonl",contrasti)
    P.write_new_json(out/"costi.json",budget(cpu,cal,indici[-1]["batch"]))
    sigilla(out,job_origini={p.name:P.sha256_file(p/"indice.json") for p in cartelle},
            assenti=indici[-1]["assenti"],conti=Counter(r["cella"] for r in misure),integrita=True)
