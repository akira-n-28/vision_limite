"""Diagnosi senza optimizer.step. La modalità stretta è solo un esperimento locale al processo."""
from contextlib import contextmanager, nullcontext
import math
import os
import time

import torch

import backward_sdpa as B
import calibrazione_trainer as C
from calibrazione_trainer import ST,D,esigi,leggi_json,P,S,I
from limite_vl import train_utils as U


@contextmanager
def stretta():
    esigi(not torch.are_deterministic_algorithms_enabled(), "ambiente già modificato")
    torch.use_deterministic_algorithms(True,warn_only=False)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(False,warn_only=False)


def ambiente():
    b = torch.backends.cuda
    return dict(build=torch.__config__.show(),gpu=torch.cuda.get_device_name(),cudnn=torch.backends.cudnn.version(),
                tf32=[b.matmul.allow_tf32,torch.backends.cudnn.allow_tf32], precisione=torch.get_float32_matmul_precision(),
                riduzione_bf16=b.matmul.allow_bf16_reduced_precision_reduction,
                strict=torch.are_deterministic_algorithms_enabled(),warn=torch.is_deterministic_algorithms_warn_only_enabled(),
                workspace=os.getenv("CUBLAS_WORKSPACE_CONFIG"), sdpa={n:getattr(b,n+"_sdp_enabled")()
                for n in ("math","flash","mem_efficient","cudnn")})


def azzera(st, rng):
    st.model.zero_grad(set_to_none=True)
    st.opt.zero_grad(set_to_none=True)
    ST.ripristina(rng)
    esigi(all(p.grad is None for p in (*st.model.parameters(),*st.master.pesi.values())), "gradiente residuo")


def gradienti(st):
    g = {n:p.grad.detach() if p.grad is not None else None for n,p in st.trainable}
    norme = torch._foreach_norm([p for p in g.values() if p is not None])
    esigi(torch.isfinite(torch.stack(norme)).all(), "gradienti non finiti")
    return g


def passo(T,st,b,peso,ricevuta,strict):
    esigi(torch.are_deterministic_algorithms_enabled()==strict and
          not torch.is_deterministic_algorithms_warn_only_enabled(), "determinismo prima")
    loss = T.forward_backward(st.model,b,U.chunked_ce,st.model.projector_matmul,{},"diagnosi",peso)
    ricevuta.append(float(loss))
    esigi(torch.are_deterministic_algorithms_enabled()==strict,"determinismo dopo")
    st.master.accumula()
    D.pulito(st.model)


def differenze(a,b):
    return [n for n in a if a[n]!=b[n]]


def lotto(T,st,batches,pesi,budget,strict,storico):
    def esegui(i,batches,pesi):
        loss = []
        budget("backward",len(batches))
        for b,peso in zip(batches,pesi,strict=True):
            passo(T,st,b,peso,loss,strict)
        g = gradienti(st)
        sig = ST.firma(g)
        return dict(gradienti=sig,loss=loss,media=math.fsum(l*w for l,w in zip(loss,pesi)),
                    strict=strict,rng=ST.firma(ST.rng())),g
    (a,primo),(b,g) = D.ripeti_backward(T,st,batches,pesi,lotto=esegui)
    prove = [a,b]
    diff = differenze(a["gradienti"],b["gradienti"])
    delta = {n:B.delta(primo[n],g[n]) for n in diff if primo[n] is not None and g[n] is not None}
    return dict(prove=prove,uguali=prove[0]==prove[1],diversi=diff,delta=delta,
                storico=[dict(loss=[m["loss"] for m in r["micro"]]==p["loss"],
                              diversi=differenze(r["gradienti"],p["gradienti"])) for r in storico for p in prove])


def coppie(T,st,batches,pesi,budget):
    rng = ST.rng()
    dati,scelti = [],{}
    # Le quattro coppie sono esaminate tutte prima dell'isolamento.
    somme = {}
    for i,(b,w) in enumerate(zip(batches,pesi,strict=True)):
        tracce,prove = [],[]
        for j in range(2):
            azzera(st,rng)
            t,loss = {},[]
            budget("backward",1)
            with (torch.autograd.profiler.profile() if j==0 else nullcontext()) as prof, B.osserva(st.model,t):
                passo(T,st,b,w,loss,False)
            if prof is not None:
                operatori = sorted({e.name for e in prof.function_events if "attention" in e.name.lower()})
            g = gradienti(st)
            tracce.append(t)
            prove.append(dict(loss=loss,gradienti=ST.firma(g)))
            if j==0:
                primo = g
                for n,p in g.items():
                    if p is not None:
                        if n not in somme:
                            somme[n] = p.clone()
                        else:
                            somme[n].add_(p)
        a,bis = tracce
        esigi(a.keys()==bis.keys() and a, "siti")
        siti = {n:B.confronto(x,bis[n]) for n,x in a.items()}
        for n,r in siti.items():
            if r["fissi"] and r["discordi"]:
                scelti.setdefault(n,(i,a[n]))
        diff = differenze(*(r["gradienti"] for r in prove))
        dati.append(dict(coppia=i,prove=prove,siti=siti,diversi=diff,operatori=operatori,
                         delta={n:B.delta(primo[n],g[n]) for n in diff if primo[n] is not None and g[n] is not None}))
        del primo,g
    azzera(st,rng)
    return dict(coppie=dati,somma=ST.firma(somme)),scelti


def locale(x, budget, sito, pubblica):
    ref = B.esplicito(x)
    budget("originale-"+sito,6)
    base = B.isolata(x,ref)
    causa = base["stesso_kernel"] and base["stessa_uscita"] and B.variabile(base)
    pubblica(base)
    if not causa:
        return dict(causa=False,ok=False)
    budget("stretta-"+sito,6)
    with stretta():
        prova = B.isolata(x,ref)
    criteri = B.criterio(base["prove"],prova["prove"])
    ok = (all(criteri.values()) and not B.variabile(prova) and
          all(o["strict"] and not o["warn_only"] for o in prova["operatori"]))
    costi = []
    for i in range(5):
        row = {}
        for modo in (("originale","stretta") if i%2==0 else ("stretta","originale")):
            budget(modo+"-"+sito,1)
            with (stretta() if modo=="stretta" else nullcontext()):
                torch.cuda.synchronize()
                t = time.perf_counter()
                B.replica(x)
                torch.cuda.synchronize()
                row[modo] = time.perf_counter()-t
        costi.append(row)
    return dict(causa=True,stretta=prova,criteri=criteri,ok=ok,riscaldamento=costi[0],secondi=costi[1:])


def diagnosi(T,prep,ck,h,out,tipo):
    run = ck.parents[1]
    cfg,pn = prep["cfg"],prep["piano"]
    device = torch.device("cuda",0)
    nome = run.name+"-"+tipo

    def salva(k,dati):
        P.write_new_json(out/(nome+"-"+k+".json"),dati)

    def budget(k,n):
        C.prenota(k,n,cella=run.name,prova=tipo)

    model,proc,info = T.modello_reale(cfg,device,prep["percorsi"]["adapter_iniziale"])
    st = ST.Stato(T,model,cfg,device)
    x = st.carica(ck,h,pn)
    step = x["passo"]
    ST.confronto(prep["padre"],x["extra"]["padre"],"padre")
    prima = x["firma"]
    storico = [leggi_json(run/"riferimento.json"),leggi_json(run/"parita-negativa.json")["prova"]]
    for r in storico:
        ST.confronto(prima,r["prima"],"confine storico")
    ambiente0 = ambiente()
    esigi(not ambiente0["strict"] and not ambiente0["warn"],"modo storico")
    try:
        if tipo in ("base","lettura"):
            y = D.rileggi(T,model,cfg,C.coppia(prep,proc),device,budget)
            ST.confronto(x["extra"]["imposti"],y["bf16"]["richieste"],"BF16 storico")
            salva("imposti",y)
            if tipo=="lettura":
                ST.confronto(y,leggi_json(out/(run.name+"-base-imposti.json")),"due caricamenti")
                return dict(lettura=True)
        ids = pn.lotti[step]
        gruppi,batches,t = C.dati_lotto(T,prep,step,I.esempi(proc,prep,step,ids),device)
        pesi = U.pesi_accumulo(t)
        checks = dict(prima=prima,ids=list(ids),ingressi=ST.firma(batches),lr=T.lr_per_tensore(st.opt,st.trainable))
        for r in storico:
            for n,v in checks.items():
                ST.confronto(v,r[n],n)
            esigi(gruppi==[a["posizioni"] for a in r["micro"]] and
                  pesi==[a["peso"] for a in r["micro"]],"partizione storica")
        salva("origine",dict(ambiente=ambiente0,modello=info,passo=step,t=t,manifesto=h,**checks))
        if tipo=="math":
            import backward_matematica as M
            base = I.O.ROOT/"33674"/(run.name+"-base") if (cfg["via"],cfg["fase"]) in (("diretto","R2"),("memoria","R0")) else None
            return M.esamina(T,st,batches,pesi,budget,storico,salva,base)
        if tipo=="base":
            base = lotto(T,st,batches,pesi,budget,False,storico)
            salva("ordinario",base)
            esigi(all(r["loss"] for r in base["storico"]),"loss storiche")
            righe,scelti = coppie(T,st,batches,pesi,budget)
            salva("coppie",righe)
            locali = {}
            for n,(i,a) in scelti.items():
                r = locale(a,budget,n,lambda d:salva(n+"-originale",d))
                salva(n+"-esito",dict(r,coppia=i))
                locali[n] = r["ok"]
            if not locali or not all(locali.values()):
                return dict(ok=False,siti=locali)
        else:
            locali = {}
        with stretta():
            modo = ambiente()
            prova = lotto(T,st,batches,pesi,budget,True,storico)
        salva("stretta",dict(prova,ambiente=modo))
        return dict(ok=prova["uguali"],siti=locali)
    finally:
        model.remove_hooks()
        D.pulito(model)
        ST.confronto(ambiente0,ambiente(),"ambiente")
        ST.confronto(prima,st.confine(step),"stato dopo diagnosi")
        salva("fine",dict(firma=prima,memoria=D.memoria()))
