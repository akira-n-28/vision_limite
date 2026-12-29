"""Osservazione temporanea del confine SDPA, replica locale e oracolo analitico."""
from contextlib import contextmanager, nullcontext
from unittest.mock import patch

import torch
import torch.nn.functional as F

from limite_vl import stato_tecnico as ST
from limite_vl.recupero_c3 import esigi

USCITE = ("y","dq","dk","dv")
FISSI = ("q","k","v","mask","vis","y","dy")


def delta(x, y):
    esigi(x.shape==y.shape, "forme")
    a,b = x.double(),y.double()
    d = a-b
    n,m,r = map(float,(a.norm(),b.norm(),d.norm()))
    esigi(torch.isfinite(d).all(), "differenza non finita")
    return dict(n=x.numel(), diversi=int(d.count_nonzero()), massimo=float(d.abs().max()) if d.numel() else 0.,
                l2_a=n, l2_b=m, l2_delta=r, relativa=r/n if n>1e-30 else None, nulla_a=n==0, nulla_b=m==0)


def intervallo(ref, dtype):
    z = ref.to(dtype).abs()
    passo = torch.nextafter(z,torch.full_like(z,torch.inf)).double()-z.double()
    esigi(torch.isfinite(passo).all() and (passo>0).all(), "intervallo non finito")
    return float(passo.norm())


def regioni(x):
    q,k = x["q"],x["k"]
    b,h,n,d = q.shape
    m = k.size(2)
    ok = torch.ones(b,1,n,m,dtype=torch.bool,device=q.device)
    mask = x["mask"]
    if mask is not None:
        esigi(mask.dtype==torch.bool and mask.shape[1]==1, "maschera inattesa")
        ok &= mask
    esigi(ok.any(-1).all(), "riga interamente esclusa")
    vis = x["vis"][:,None,:,None]
    chiavi = (ok & vis).any(-2).unsqueeze(-1)
    return ok, dict(y=vis,dq=vis,dk=chiavi,dv=chiavi)


def esplicito(x):
    """Una testa Q per volta, tutte le posizioni. VJP della softmax e somma per testa KV."""
    q,k,v,g = (x[t].double() for t in ("q","k","v","dy"))
    ok,_ = regioni(x)
    scala = x["scala"]
    gruppo, resto = divmod(q.size(1),k.size(1))
    esigi(not resto and (gruppo==1 or x["gqa"]), "GQA")
    y,dq,dk,dv = (torch.zeros_like(t) for t in (q,q,k,v))
    for i in range(q.size(1)):
        j = i//gruppo
        a,b,c,u = q[:,i],k[:,j],v[:,j],g[:,i]
        s = (a @ b.mT)*scala
        p = torch.softmax(s.masked_fill(~ok[:,0],-torch.inf),-1)
        y[:,i] = p @ c
        dp = u @ c.mT
        ds = scala*p*(dp-(dp*p).sum(-1,keepdim=True))
        dq[:,i] = ds @ b
        dk[:,j].add_(ds.mT @ a)
        dv[:,j].add_(p.mT @ u)
    return dict(y=y,dq=dq,dk=dk,dv=dv)


def misura(x, result, ref):
    _,attivi = regioni(x)
    righe = {}
    for n in USCITE:
        a,b = result[n],ref[n]
        r = attivi[n].expand_as(a)
        esigi(torch.isfinite(a).all() and torch.isfinite(b).all(), "attenzione non finita")
        if n!="y":
            esigi(not a[~r].count_nonzero() and not b[~r].count_nonzero(), "gradiente escluso "+n)
        righe[n] = dict(**delta(b[r],a[r]), intervallo=intervallo(b[r],a.dtype),
                        esclusi=int((~r).sum()), sha=ST.firma(a), fp64=ST.firma(b))
    return righe


def criterio(base, prove):
    esigi(len(base)==len(prove)==3, "repliche")
    return {n: all(r[n]["fp64"]==base[0][n]["fp64"] and r[n]["sha"]==prove[0][n]["sha"]
                   and r[n]["l2_delta"]<=max(z[n]["l2_delta"] for z in base)+base[0][n]["intervallo"]
                   for r in prove) for n in USCITE}


def layout(t):
    return None if t is None else dict(forma=list(t.shape),stride=list(t.stride()),dtype=str(t.dtype),
                                       grad=t.requires_grad,offset=t.storage_offset())


def nodo(y):
    # Il nodo concreto registra il backward scelto nel forward, anche sotto transpose/view.
    coda = [y.grad_fn]
    visti = set()
    while coda:
        f = coda.pop(0)
        if f is None or f in visti:
            continue
        visti.add(f)
        if "Attention" in f.name():
            return f
        if not any(z in f.name() for z in ("MmBackward","AddmmBackward","AccumulateGrad")):
            coda.extend(p for p,_ in f.next_functions)
    return y.grad_fn


@contextmanager
def osserva(model, tracce):
    """Solo nelle due prove per coppia, mai nei lotti ordinari."""
    siti = ({"39":model.readers["39"],"27":model.readers["27"]} if model.readers else
            {"24":model.vision.encoder.layers[24].self_attn})
    reale = F.scaled_dot_product_attention
    attivo = []
    hooks = []

    def entra(p, args):
        attivo.append((next(k for k,v in siti.items() if v is p),args))

    def esci(p,args,y):
        sito,_ = attivo.pop()
        if sito!="24" and y is not None:
            vis = tracce[sito]["vis"]
            esigi(torch.equal(y[~vis],args[0][~vis]), "residuo fittizio")

    def registra(q,k,v,attn_mask=None,dropout_p=0.,is_causal=False,*,scale=None,enable_gqa=False):
        kw = dict(attn_mask=attn_mask,dropout_p=dropout_p,is_causal=is_causal,scale=scale,enable_gqa=enable_gqa)
        y = reale(q,k,v,**kw)
        if not attivo:
            return y
        sito,args = attivo[-1]
        nome = sito if sito not in tracce else sito+"-"+str(len(tracce))
        esigi(dropout_p==0 and not is_causal, "semantica SDPA")
        if sito=="24":
            vis = (torch.ones_like(q[:,0,:,0],dtype=torch.bool) if attn_mask is None
                   else attn_mask[:,0].any(-2))
        else:
            mask = args[2]
            vis = mask.any(-1)
            esigi(torch.equal(attn_mask[:,0],mask|(~vis[:,:,None] & (torch.arange(k.size(2),device=k.device)==0))),
                  "cella fittizia")
        t = tracce[nome] = dict(mask=attn_mask,vis=vis,scala=scale if scale is not None else q.size(-1)**-.5,
                                gqa=enable_gqa,dropout=dropout_p,causale=is_causal,scale=scale,
                                nodo=nodo(y).name(),layout=dict(mask=layout(attn_mask)))
        def eseguito(*args):
            t["eseguito"] = True
        nodo(y).register_hook(eseguito)
        def grad(n,g):
            t["d"+n] = g.detach()
            t["layout"]["d"+n] = layout(g)
            t["strict_backward"] = torch.are_deterministic_algorithms_enabled()
        for n,z in dict(q=q,k=k,v=v,y=y).items():
            t[n] = z.detach()
            t["layout"][n] = layout(z)
            z.register_hook(lambda g,n=n:grad(n,g))
        return y

    for p in siti.values():
        hooks += [p.register_forward_pre_hook(entra),p.register_forward_hook(esci)]
    try:
        with patch.object(F,"scaled_dot_product_attention",registra):
            yield
    finally:
        for h in hooks:
            h.remove()


def descrivi(t):
    return {n:ST.firma(z) for n,z in t.items()}


def confronto(a,b):
    esigi(a["eseguito"] and b["eseguito"], "backward assente")
    f,g = descrivi(a),descrivi(b)
    _,r = regioni(a)
    out = {}
    for n in ("q","k","v","y","dy","dq","dk","dv"):
        regione = r[{"q":"dq","k":"dk","v":"dv","dy":"y"}.get(n,n)].expand_as(a[n])
        out[n] = {k:delta(a[n][idx],b[n][idx]) for k,idx in (("attive",regione),("escluse",~regione))}
    esigi(not a["dy"][~r["y"].expand_as(a["dy"])].count_nonzero() and
          not b["dy"][~r["y"].expand_as(b["dy"])].count_nonzero(), "dY escluso")
    fissi = all(f[k]==g[k] for k in a if k not in ("dq","dk","dv"))
    return dict(a=f,b=g,delta=out,fissi=fissi,discordi=[n for n in USCITE[1:] if f[n]!=g[n]])


def replica(x, volte=1, profilo=False):
    """Nessuna copia o cambio di stride, dY esplicito, niente AccumulateGrad."""
    args = [x[n].detach().requires_grad_() for n in "qkv"]
    trace = []
    ctx = (torch.autograd.profiler.profile(use_kineto=True, use_device="cuda" if args[0].is_cuda else None)
           if profilo else nullcontext())
    with ctx as prof:
        y = F.scaled_dot_product_attention(*args,attn_mask=x["mask"],scale=x["scale"],enable_gqa=x["gqa"],
                                           dropout_p=x["dropout"],is_causal=x["causale"])
        nome = nodo(y).name()
        out = []
        for i in range(volte):
            grad = torch.autograd.grad(y,args,x["dy"],retain_graph=i+1<volte)
            out.append(dict(y=y.detach(),**dict(zip(USCITE[1:],grad))))
    if profilo:
        trace = sorted({e.name for e in prof.function_events
                        if any(t in e.name.lower() for t in ("attention","fmha","flash","cutlass","softmax","bmm"))})
    return out,dict(nodo=nome,operatori=trace,strict=torch.are_deterministic_algorithms_enabled(),
                    warn_only=torch.is_deterministic_algorithms_warn_only_enabled())


def isolata(x, ref):
    repliche, operatori = [],[]
    for i in range(3):
        (y,),op = replica(x,profilo=i==2)
        repliche.append(y)
        operatori.append(op)
    grafo,_ = replica(x,3)
    info = [misura(x,r,ref) for r in repliche]
    return dict(operatori=operatori,prove=info,grafo=ST.firma(grafo),
                scarti=[{n:delta(r[n],s[n]) for n in USCITE}
                        for r,s in ((repliche[0],repliche[1]),(repliche[0],repliche[2]),
                                    (grafo[0],grafo[1]),(grafo[0],grafo[2]))],
                stesso_kernel=all(o["nodo"]==x["nodo"] for o in operatori),
                stessa_uscita=all(r["y"]["sha"]==ST.firma(x["y"]) for r in info))


def variabile(r):
    return any(len({s[n]["sha"] for s in r["prove"]})>1 or len({s[n] for s in r["grafo"]})>1
               for n in USCITE[1:])
