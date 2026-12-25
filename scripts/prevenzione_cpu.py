"""Sola verifica delle ricette e collazione completa. Le curve brevi usano indici."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import accumulate
from multiprocessing import get_context

import prevenzione_piano as L
import recupero_verifica as H
from prevenzione_piano import A, C, D, F, G, P, W, esigi, leggi, scrivi, sigilla, controlla, piano, ricetta, tipo
from limite_vl import processing


def segmenta(tok, parti, target):
    testo = "".join(parti.values())
    esigi(tok.decode(target[:-1],clean_up_tokenization_spaces=False)==testo, "testo effettivo")
    if len(parti)==1:
        return {next(iter(parti)):len(target)-1,"EOS":1}, []
    limiti = list(accumulate(map(len,parti.values())))
    cnt = Counter(EOS=1)
    fine = 0
    fusioni = []
    for t in target[:-1]:
        pezzo = tok.decode([t], clean_up_tokenization_spaces=False)
        start, fine = fine, fine+len(pezzo)
        esigi(testo[start:fine]==pezzo, "BPE")
        cnt[next(k for k,b in zip(parti,limiti) if fine<=b)] += 1
        if any(start<b<fine for b in limiti):
            fusioni.append(pezzo)
    esigi(fine==len(testo) and sum(cnt.values())==len(target), "segmenti")
    return dict(cnt), fusioni


def inizializza():
    global proc
    proc = D.pilota.processore_cpu()


def verifica_lotto(arg):
    j, rows, png = arg
    t = tipo(rows[0])
    gruppi = defaultdict(list)
    for v in A.VARIANTI:
        gruppi[tuple(r["target"][v] for r in rows)].append(v)
    def osserva(r,v,prefix,target,m):
        parti = r["parti"][v] if "parti" in r else dict(mm=r["target"][v])
        seg, fusioni = segmenta(proc.tokenizer,parti,target)
        vis = prefix.count(processing.IMAGE_PAD_ID)
        esigi(vis*4==m["patch"],"shuffle")
        m.update(tipo=t,visivi=vis,segmenti=seg,fusioni=fusioni,passaggio=r["passaggio"])
    reps = {vs[0]:vs for vs in gruppi.values()}
    misure = H.controlla_lotto(proc,rows,png,j,tuple(reps),osserva)
    out = [dict(m,variante=v) for m in misure for v in reps[m["variante"]]]
    esigi(len({(m["id"],m["sha_prefisso"]) for m in out})==len(rows),"prefissi")
    return out


def sintetizza(lotti, misure, v):
    gruppi = defaultdict(list)
    passi = []
    for j,b in enumerate(lotti):
        rs = [misure[x,v] for x in b]
        w = max(r["lunghezza"] for r in rs)
        u = max(r["patch"] for r in rs)
        for r in rs:
            gruppi[r["tipo"]].append(dict(r,passo=j,larghezza=w,padding=w-r["lunghezza"],padding_patch=u-r["patch"]))
        passi.append(dict(passo=j,tipo=rs[0]["tipo"], larghezza=w, patch=u, denominatore=sum(r["token"] for r in rs),
                          derivazione=any("D" in r["segmenti"] for r in rs)))
    def riassunto(rr):
        seg = Counter()
        for r in rr:
            seg.update(r["segmenti"])
        out = {k:H.riepilogo([r[k] for r in rr]) for k in ("lunghezza","token","prefisso","visivi","patch",
                                                            "padding","padding_patch","larghezza")}
        out.update(esposizioni=len(rr),segmenti=seg, fusioni=Counter(x for r in rr for x in r["fusioni"]),
                   densita=out["token"]["totale"]/out["lunghezza"]["totale"],
                   lunghi=sorted({(r["larghezza"],r["passo"]) for r in rr},reverse=True)[:5])
        return out
    return dict(compiti={k:riassunto(rr) for k,rr in gruppi.items()},
                totale=riassunto([r for rr in gruppi.values() for r in rr]),
                aggiornamenti=len(lotti), con_D=sum(p["derivazione"] for p in passi),
                denominatori=H.riepilogo([p["denominatore"] for p in passi])), passi


def problemi_distinti(alg):
    """Un prefisso può contenere una sola delle due viste, in qualunque ordine."""
    return len({r["meta"]["problema"] for r in alg if tipo(r) in ("figura", "premesse")})


def dimensioni(out, rows, pn, misure, cfg):
    n = len(rows)//16
    piani = {}
    for g in (512,1024,2048,4096,n):
        if g>n or str(g*16) in piani:
            continue
        sott = [dict(r,passaggio=1+j//(4*g)) for j,r in enumerate(rows[:8*g])] + rows[8*n:8*n+8*g]
        p = piano.costruisci(sott,A.SEME,1,8)
        L.verifica_gruppi(p,{r["scena"]:r for r in sott})
        piani[str(16*g)] = p.lotti
    esigi(piani[str(len(rows))]==pn.lotti,"piano massimo")
    for nesp in (8192,16384,32768):
        if nesp<len(rows):
            piani[f"prefisso-{nesp}"] = pn.lotti[:nesp//8]
    indice = {r["scena"]:r for r in rows}
    risultato = {}
    for nome,lotti in piani.items():
        subset = [indice[x] for b in lotti for x in b]
        mm = [r for r in subset if tipo(r)=="mm"]
        alg = [r for r in subset if tipo(r)!="mm"]
        t = len(lotti)
        warm = math.ceil(t*.05)
        sched = {s:{j:H.trainer.lr_lambda(dict(cfg,schedule=s,warmup_passi=warm),t)(j-1)
                    for j in sorted({1,warm,t,*[i for i in L.configurazione()["passi"] if 0<i<=t]})}
                 for s in ("coseno","costante")} if nome.isdecimal() else {}
        ris = dict(mm=len(mm), png_mm=len({r["sha256"] for r in mm}), geometrie=len({r["sha256"] for r in alg}),
                   problemi=problemi_distinti(alg), ripetizioni_estrazione=sum(tipo(r)=="estrazione" for r in alg)
                   -len({r["sha256"] for r in alg if tipo(r)=="estrazione"}), moltiplicatori=sched,
                   sequenza=C.impronta(lotti))
        denominatori = {}
        for v in A.VARIANTI:
            ris[v],passi = sintetizza(lotti,misure,v)
            denominatori[v] = [p["denominatore"] for p in passi]
            if nome.isdecimal():
                scrivi(out/f"lotti-{nome}-{v}.jsonl",passi)
        ris["passi_denominatore_V_T_diverso"] = sum(a!=b for a,b in zip(denominatori["V"],denominatori["T"]))
        risultato[nome] = ris
    P.write_new_json(out/"scenari.json",risultato)


def verifica(out, ris, base, pac):
    out.mkdir(parents=True)
    esigi(not H.torch.cuda.is_initialized() and not os.getenv("SLURM_JOB_GPUS"), "solo CPU")
    controlla(ris)
    idx = controlla(pac)
    esigi(idx["produzione"]==P.sha256_file(base/"indice.json"),"provenienza")
    n = idx["piano"]["esposizioni"]//16
    rows = list(L.comune(base,n))
    indice = {r["scena"]:r for r in rows}
    pn = piano.costruisci(rows,A.SEME,1,8)
    tempi = {}
    for v in A.VARIANTI:
        path = pac/(v+".json")
        r,cfg,sha = H.trainer.carica_ricetta(path)
        pp = ricetta.percorsi(r)
        esigi(pp["adapter_iniziale"]==H.I and pp["corpus"]==pac/v and
              cfg["inizializzazione"]["adapter_sha256"]==H.SHA_I,"I")
        P.refuse_existing(pp["destinazione"])
        t = time.monotonic()
        subprocess.run([sys.executable,"-B","scripts/pilota1_addestramento.py","ricetta",str(path),
                        "--verifica","--out",str(out/v)],check=True)
        tempi[v] = time.monotonic()-t
        P.refuse_existing(pp["destinazione"])
        rep = H.leggi(out/v/f"verifica-{os.environ['SLURM_JOB_ID']}.json")
        esigi(rep["esito"]=="conforme" and not rep["cuda_inizializzata"] and rep["ricetta"]["sha256"]==sha
              and rep["codice"]["commit"]==P.code_identity()["commit"],"verifica")
        scene,_ = F.scene_selezione(pac/v/"selezione.jsonl")
        esigi(all(s==L.scena(a,v) for s,a in zip(scene,rows,strict=True)), "fattori")
        letto = piano.costruisci(scene,A.SEME,1,8)
        esigi((out/v/"piano.tsv").read_bytes()==letto.tsv().encode()==pn.tsv().encode(), "piano.tsv")
        L.verifica_gruppi(letto,{r["scena"]:r for r in scene})
    png = H.D.carica_png(pac/"S"/L.TAR,scene)
    def blocchi():
        for j,b in enumerate(pn.lotti):
            yield j,[indice[x] for x in b],{x:png[x] for x in b}
    inizializza()
    for t in ("mm",*L.B.COMPITI):
        verifica_lotto(next(a for a in blocchi() if tipo(a[1][0])==t))
    for k in leggi(ris/"chiavi/finale.jsonl"):
        q = G.DOMANDA_ALGEBRICA.format(op=G.OPERAZIONE[k["operazione"]])
        testo = k["fatti"]
        x,y = testo.split(". ")
        a,b = [A.ingresso(s,q)[0] for s in (testo,y+" "+x+".")]
        esigi(D.pilota.esempio_violetto(proc,a).input_ids.tolist()==D.pilota.esempio_violetto(proc,b).input_ids.tolist(),
              "prompt canonico")
    misure = {}
    t = time.monotonic()
    with ProcessPoolExecutor(max_workers=6,mp_context=get_context("spawn"),initializer=inizializza) as pool:
        for j,mm in enumerate(pool.map(verifica_lotto,blocchi(),chunksize=4)):
            for m in mm:
                misure[m["id"],m["variante"]] = m
            if j%256==0:
                print("collazione",j,flush=True)
    tempi["collazione"] = time.monotonic()-t
    esigi(len(misure)==len(rows)*4, "copertura")
    scrivi(out/"per_id.jsonl",misure.values())
    dimensioni(out,rows,pn,misure,cfg)
    sigilla(out,tempi=tempi,pacchetto=P.sha256_file(pac/"indice.json"),identita=pn.identita())
