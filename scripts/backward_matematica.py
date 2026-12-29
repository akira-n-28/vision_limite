"""SDPA matematica circoscritta a moduli delle copie tecniche. Nessun cambio nel decoder."""
from contextlib import contextmanager, ExitStack
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

from limite_vl.recupero_c3 import esigi
from backward_sdpa import layout


def backend():
    return {n:getattr(torch.backends.cuda,n+"_sdp_enabled")()
            for n in ("math","flash","mem_efficient","cudnn")}


def siti(model,torre,lettori):
    moduli = {}
    if torre:
        moduli.update({f"siglip2-{i}":model.vision.encoder.layers[i].self_attn for i in range(25)})
    if lettori:
        esigi(list(model.readers)==["3","15","27","39"],"lettori")
        moduli.update({"lettore-"+s:m for s,m in model.readers.items()})
    esigi(moduli,"nessun sito")
    return moduli


def grafo(y,q,k,v):
    stop = {t.grad_fn for t in (q,k,v)}
    nodi, coda = set(),[y.grad_fn]
    while coda:
        f = coda.pop()
        if f in stop or f is None or f in nodi:
            continue
        nodi.add(f)
        coda.extend(p for p,_ in f.next_functions)
    return sorted({f.name() for f in nodi})


@contextmanager
def circoscritta(moduli, *, osservati=None, storico=False):
    """I moduli non sono annidati. I loro hook delimitano la sola scelta del kernel nel forward."""
    prima = backend()
    nomi = {m:n for n,m in moduli.items()}
    attivi = []
    conteggi = dict.fromkeys(moduli,0)

    def entra(m,args):
        esigi(not attivi and backend()==prima,"SDPA annidata")
        ctx = ExitStack()
        attivi.append((m,ctx))
        if not storico:
            ctx.enter_context(sdpa_kernel(SDPBackend.MATH))
            esigi([k for k,v in backend().items() if v]==["math"],"selezione SDPA")
        conteggi[nomi[m]] += 1

    def esci(m,args,y):
        if attivi:
            p,ctx = attivi.pop()
            ctx.close()
            esigi(m is p and backend()==prima,"ripristino SDPA")

    reale = F.scaled_dot_product_attention
    def traccia(q,k,v,**kw):
        y = reale(q,k,v,**kw)
        if attivi:
            n = nomi[attivi[-1][0]]
            eventi = grafo(y,q,k,v)
            osservati.setdefault(n,[]).append(dict(q=layout(q),k=layout(k),v=layout(v),
                mask=layout(kw.get("attn_mask")),nodi=eventi,backend=backend(),
                **{a:b for a,b in kw.items() if a!="attn_mask"}))
            if not storico:
                esigi(any("BmmBackward" in f for f in eventi) and any("SoftmaxBackward" in f for f in eventi)
                      and not any("AttentionBackward" in f for f in eventi),"grafo matematico")
        return y

    with ExitStack() as stack:
        for m in nomi:
            stack.callback(m.register_forward_pre_hook(entra).remove)
            stack.callback(m.register_forward_hook(esci,always_call=True).remove)
        if osservati is not None:
            stack.enter_context(patch.object(F,"scaled_dot_product_attention",traccia))
        try:
            yield conteggi
        finally:
            while attivi:
                attivi.pop()[1].close()
            esigi(backend()==prima,"backend finale")


def pesi(n,m,device):
    """Centro del pixel, supporto triangolare allargato in riduzione, rinormalizzazione ai bordi."""
    a = torch.arange(n,device=device,dtype=torch.double)+.5
    b = (torch.arange(m,device=device,dtype=torch.double)+.5)*(n/m)
    w = (1-(b[:,None]-a).abs()/max(1.,n/m)).clamp_min(0)
    return w/w.sum(-1,keepdim=True)


def bilineare(x,dy):
    h,w = [pesi(n,m,x.device) for n,m in zip(x.shape[-2:],dy.shape[-2:])]
    return h @ x.double() @ w.T, h.T @ dy.double() @ w


@contextmanager
def interpolazione(eventi):
    reale = F.interpolate

    def osserva(x,*args,**kw):
        y = reale(x,*args,**kw)
        if x.requires_grad and kw.get("antialias") and kw.get("mode")=="bilinear":
            esigi(not args and kw["align_corners"] is False,"interpolazione inattesa")
            t = dict(x=x.detach(),y=y.detach(),op=y.grad_fn.name(),kw=kw)
            def ingresso(gi,go):
                t.update(dx=gi[0].detach(),dy=go[0].detach())
            y.grad_fn.register_hook(ingresso)
            eventi.append(t)
        return y

    with patch.object(F,"interpolate",osserva):
        yield


def isola_interpolazione(t):
    import backward_sdpa as B
    from limite_vl.stato_tecnico import firma
    x,dy = t["x"],t["dy"]
    y64,g64 = bilineare(x,dy)
    prove = []
    for i in range(3):
        q = x.detach().requires_grad_()
        y = F.interpolate(q,**t["kw"])
        (g,) = torch.autograd.grad(y,q,dy)
        esigi(t["op"]==y.grad_fn.name() and torch.equal(y,t["y"]),"interpolazione isolata")
        prove.append(g)
    return dict(ingresso=layout(x),uscita=layout(dy),reale=firma(t),repliche=firma(prove),
                uscita_fp64=B.delta(y64,y.detach()),gradiente_fp64=[B.delta(g64,r) for r in prove],
                intervallo=B.intervallo(g64,x.dtype),delta=[B.delta(prove[0],r) for r in prove[1:]])


def esamina(T, st, batches, pesi, budget, storico, salva, base):
    """Seconda e ultima alternativa. Non replica il lotto storico già misurato."""
    import time
    import backward_lotto as L
    import backward_sdpa as B
    from limite_vl.stato_tecnico import firma, rng
    from calibrazione_trainer import leggi_json

    torre = st.cfg["fase"]=="R2"
    memoria = st.cfg["via"]=="memoria"
    moduli = siti(st.model,torre,memoria)
    stato = rng()
    locali = {}
    if base:
        def leggi(n):
            return leggi_json(base.parent/(base.name+"-"+n+".json"))
        prima = leggi("coppie")["coppie"][0]
        tracce,originali = {},{}
        L.azzera(st,stato)
        budget("backward",1)
        with circoscritta(moduli,osservati=originali,storico=True), B.osserva(st.model,tracce):
            L.passo(T,st,batches[0],pesi[0],[],False)
        L.azzera(st,stato)
        salva("siti-storici",originali)
        esigi(set(originali)==set(moduli) and all("ScaledDotProductCudnnAttentionBackward0" in r["nodi"]
              for rows in originali.values() for r in rows),"siti non omogenei")
        for n,t in tracce.items():
            a = prima["siti"][n]["a"]
            esigi(leggi(n+"-esito")["coppia"]==0 and all(firma(t[k])==a[k] for k in B.FISSI if k!="dy")
                  and t["nodo"]==a["nodo"] and t["layout"]==a["layout"],"ingressi locali "+n)
            if firma(t["dy"])!=a["dy"]:
                salva(n+"-dy-diverso",B.descrivi(t))
                locali[n] = False
                continue
            originale = leggi(n+"-originale")
            ref = B.esplicito(t)
            budget("math-"+n,6)
            with sdpa_kernel(SDPBackend.MATH):
                prova = B.isolata(t,ref)
            criteri = B.criterio(originale["prove"],prova["prove"])
            trace = prova["operatori"][-1]["operatori"]
            esigi("aten::_scaled_dot_product_attention_math" in trace and "aten::bmm" in trace and
                  any("SoftmaxBackward" in op for op in trace),"operatore")
            locali[n] = all(criteri.values()) and not B.variabile(prova)
            tempi = []
            for i in range(5):
                row = {}
                for modo in (("originale","math") if i%2==0 else ("math","originale")):
                    budget(modo+"-"+n,1)
                    with (sdpa_kernel(SDPBackend.MATH) if modo=="math" else ExitStack()):
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        B.replica(t)
                        torch.cuda.synchronize()
                        row[modo] = time.perf_counter()-t0
                tempi.append(row)
            salva(n+"-math",dict(prova=prova,criteri=criteri,ingressi=B.descrivi(t),
                                   riscaldamento=tempi[0],secondi=tempi[1:]))
        esigi(set(locali)==({"39","27"} if memoria else {"24"}),"copertura")
        if not all(locali.values()):
            return dict(ok=False,locali=locali)
    # Sonda strumentata singola separata da entrambe le repliche ordinarie.
    osservati,aa = {},[]
    L.azzera(st,stato)
    budget("backward",1)
    with circoscritta(moduli,osservati=osservati), interpolazione(aa):
        L.passo(T,st,batches[0],pesi[0],[],False)
    L.azzera(st,stato)
    esigi(set(osservati)==set(moduli),"siti effettivi")
    salva("siti-math",osservati)
    with circoscritta(moduli) as contati:
        risultato = L.lotto(T,st,batches,pesi,budget,False,storico)
    esigi(set(contati.values())=={8},"attraversamenti")
    salva("lotto",dict(risultato,attraversamenti=contati))
    if torre and not risultato["uguali"] and "vision.embeddings.position_embedding.weight" in risultato["diversi"]:
        esigi(len(aa)==1,"interpolazione prima coppia")
        budget("interpolazione",3)
        salva("interpolazione",isola_interpolazione(aa[0]))
    return dict(ok=risultato["uguali"],locali=locali,siti=list(moduli),diversi=risultato["diversi"])
