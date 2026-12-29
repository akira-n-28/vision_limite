"""Lotti diagnostici senza aggiornamenti. Un processo per checkpoint."""
import math
import time

import torch

import backward_lotto as L
import calibrazione_trainer as C
from calibrazione_trainer import ST,D,esigi,leggi_json,P,S,I,U
import r2_numeri as N
import r2_posizioni as R


def comuni(prep):
    def budget(k,n):
        C.prenota(k,n,cella="comune")
    forme = N.copertura(prep)
    prima = L.ambiente()
    esigi(not prima["strict"] and not prima["warn"] and prima["workspace"] is None,"ambiente iniziale")
    with L.stretta():
        prove = [N.verifica(*N.ingressi(s,"cuda",1152),budget) for s,_ in forme]
    tempi = [N.tempi(*N.ingressi(s,"cuda",1152),budget) for s in N.REALI]
    ST.confronto(prima,L.ambiente(),"ripristino")
    return dict(prove=prove,tempi=tempi,ambiente=prima,sorgente=R.sorgente(),memoria=D.memoria())


def storico_r1(st,ck,h,pn):
    # Solo dopo il controllo integrale con l'indice in origine(). Nessuna ripresa dei registri.
    esigi(st.cfg["fase"]=="R1" and st.cfg["via"] in ("c3","diretto") and
          h==S.BIVI[st.cfg["via"]] and ck.name=="passo-000004","controllo R1")
    x = ST.verifica(ck,h)
    esigi(x["passo"]==4 and x["fase"]=="R1" and x["via"]==st.cfg["via"] and
          x["prefisso"]==P.sha256_text(ST.prefisso(pn,"R1",4)) and
          (ck.parents[1]/"consumati.tsv").read_bytes()==ST.prefisso(pn,"R1",24).encode(),"cursore R1")
    ST.confronto(st.inv,x["inventario"],"inventario")
    ST.confronto(st.fissi,x["fissi"],"fissi")
    st.importa(torch.load(ck/"stato.pt",weights_only=True,mmap=True,map_location="cpu"),4,False)
    ST.confronto(x["firma"],st.confine(4),"R1 al 4")
    return x


def strumenta(T,st,batches,pesi,budget):
    tracce,loss = [],[]
    budget("backward",4)
    with R.stretta(st.model,tracce), torch.autograd.profiler.profile() as prof:
        for b,w in zip(batches,pesi,strict=True):
            L.passo(T,st,b,w,loss,True)
    ops = sorted({e.name for e in prof.function_events
                  if any(k in e.name.lower() for k in ("upsample","bilinear","attention","aten::mm","aten::bmm"))})
    esigi(len(tracce)==6 and all(t["nodo"]=="BilineareBackward" and "dx" in t for t in tracce)
          and any("upsample_bilinear2d_aa" in n for n in ops)
          and not any("upsample" in n.lower() and "backward" in n.lower() for n in ops),"operatori")
    locali = []
    with L.stretta():
        for forma in N.REALI:
            t, = [e for e in tracce if e["dy"].shape[-2:]==forma]
            esigi(t["dy"].count_nonzero(),"dY reale nullo")
            locali.append(N.verifica(t["x"],t["dy"],budget,t))
    return dict(operatori=ops,forme=[list(t["dy"].shape) for t in tracce],locali=locali,loss=loss)


def diagnosi(T,prep,ck,h,out):
    t0 = time.perf_counter()
    cfg,pn = prep["cfg"],prep["piano"]
    torre = cfg["fase"]=="R2"
    run = ck.parents[1]
    device = torch.device("cuda",0)
    def budget(k,n):
        C.prenota(k,n,cella=run.name)
    model,proc,info = T.modello_reale(cfg,device,prep["percorsi"]["adapter_iniziale"])
    st = ST.Stato(T,model,cfg,device)
    t1 = time.perf_counter()
    x = st.carica(ck,h,pn) if torre else storico_r1(st,ck,h,pn)
    t2 = time.perf_counter()
    step,prima = x["passo"],x["firma"]
    ST.confronto(prep["padre"],x["extra"]["padre"],"padre")
    storico = leggi_json(run/"riferimento.json")
    ids = pn.lotti[step]
    gruppi,batches,t = C.dati_lotto(T,prep,step,I.esempi(proc,prep,step,ids),device)
    pesi = U.pesi_accumulo(t)
    dati = dict(prima=prima,ids=list(ids),ingressi=ST.firma(batches),lr=T.lr_per_tensore(st.opt,st.trainable))
    for k,v in dati.items():
        ST.confronto(storico[k],v,k)
    esigi(t==([362,63,20,410] if torre else [99,58,326,374]) and
          gruppi==[a["posizioni"] for a in storico["micro"]] and
          pesi==[a["peso"] for a in storico["micro"]],"lotto storico")
    ambiente = L.ambiente()
    esigi(not ambiente["strict"] and not ambiente["warn"] and ambiente["workspace"] is None,"ambiente")
    rng = ST.rng()
    prove = []
    risultato = dict(**dati,ambiente=ambiente,modello=info,passo=step,t=t,manifesto=h,
                     avvio=t1-t0,lettura=t2-t1,prove=prove)
    try:
        if torre:
            L.azzera(st,rng)
            risultato["strumentata"] = strumenta(T,st,batches,pesi,budget)
        for _ in range(2 if torre else 1):
            L.azzera(st,rng)
            ST.confronto(prima,st.confine(step),"prima")
            budget("backward",4)
            loss = []
            ingresso = ST.firma(batches)
            with R.stretta(model) if torre else L.stretta():
                modo = L.ambiente()
                for b,w in zip(batches,pesi,strict=True):
                    L.passo(T,st,b,w,loss,True)
            g = L.gradienti(st)
            norma = float(g[R.TABELLA].norm()) if torre else None
            esigi(all(map(math.isfinite,loss)) and ingresso==ST.firma(batches)==dati["ingressi"],"loss o input")
            prove.append(dict(ingressi=ingresso,loss=loss,pesi=pesi,gradienti=ST.firma(g),
                              norma_tabella=norma,media=math.fsum(l*w for l,w in zip(loss,pesi)),
                              rng=ST.firma(ST.rng()),strict=modo["strict"],warn=modo["warn"]))
            del g
            L.azzera(st,rng)
            ST.confronto(prima,st.confine(step),"dopo")
    except RuntimeError as err:
        if "deterministic" not in str(err).lower():
            raise
        risultato["incompatibile"] = str(err)
        print(run.name,"operatore incompatibile",err,flush=True)
    finally:
        L.azzera(st,rng)
        model.remove_hooks()
        D.pulito(model)
        ST.confronto(ambiente,L.ambiente(),"ambiente")
        ST.confronto(prima,st.confine(step),"stato dopo diagnosi")
    risultato.update(dopo=prima,memoria=D.memoria(),secondi=time.perf_counter()-t0)
    P.write_new_json(out/(run.name+".json"),risultato)
