"""Oracolo indipendente e criteri fissati prima dell'esecuzione CUDA."""
from collections import Counter
import time

import torch

import r2_posizioni as R
from limite_vl.stato_tecnico import firma
from limite_vl.recupero_c3 import esigi

REALI = [(32,34),(10,18)]


def copertura(prep):
    pn, stats = prep["piano"], prep["stats"]
    def forme(inizio):
        return Counter(tuple(g) for lotto in pn.lotti[inizio:] for i in lotto for g in stats[i]["griglie"])
    a,b = forme(0),forme(4)
    esigi((len(a),a.total(),len(b),b.total())==(47,144,46,120)
          and sum(min(s)<16 for s in b)==13 and sum(min(s)<16<max(s) for s in b)==8
          and set([*REALI,(6,10),(6,16),(40,40)])<=b.keys(),"copertura")
    return sorted(b.items())


def matrici(forma):
    # J ha per colonne le risposte agli impulsi della base canonica.
    base = torch.eye(256,dtype=torch.float64).reshape(256,1,16,16)
    j = torch.nn.functional.interpolate(base,size=forma,mode="bilinear",
                                        antialias=True,align_corners=False).flatten(1).T
    h,w = [R.pesi(16,n,"cpu") for n in forma]
    return j,torch.kron(h,w)


def misura(dy,fp32,dx,j,j0):
    h,w = dy.shape[-2:]
    g = dy.detach().cpu().double().reshape(-1,h*w)
    x = fp32.detach().cpu().double().reshape(-1,256)
    esigi(fp32.dtype==torch.float32 and R.identici(dx,fp32.to(dx.dtype)), "cast")
    d = (j0-j).abs()
    riga = float(d.sum(1).max())
    esigi(riga<=1e-12,"pesi ai bordi o assi")
    ku = (2*(h+w)+4)*2**-24
    ref = g @ j
    s = g.abs() @ j0.abs()
    b = ku/(1-ku)*s + g.abs() @ d + 1e-12*g.abs().amax(1,keepdim=True)
    err = (x-ref).abs()
    esigi(all(t.isfinite().all() for t in (g,x,b,ref,dx)), "non finito")
    esigi(not ((g!=0)&(g.abs()<torch.finfo(torch.float32).tiny)).any(), "dY subnormale")
    zeri = s==0
    esigi(not x[zeri].count_nonzero() and (err<=b).all(),"margine FP32 o zeri")
    ratio = torch.where(b>0,err/b,0.)
    l2,n = float(err.norm()),float(ref.norm())
    return dict(riga=riga,massimo=float(err.max()),l2=l2,relativa=l2/n if n else None,
                rapporto=float(ratio.max()),peggiore=list(divmod(int(ratio.argmax()),256)),
                zeri=int(zeri.sum()),cancellazioni=int(((ref.abs()<s*.01)&~zeri).sum()),
                elementi=err.numel(),max_g=float(g.abs().max()),canali=len(g))


def ingressi(forma,device,canali):
    h,w = forma
    gen = torch.Generator().manual_seed(20261229+100*h+w)
    tab = torch.randn(16,16,canali,generator=gen)
    g = torch.randn(1,canali,h,w,generator=gen)
    g[:,:,0,:] += 3
    g[:,:,-1,:] -= 3
    g[:,:,:,0] -= 2
    g[:,:,:,-1] += 2
    g[:,0] = 0
    g[:,1] = 0
    g[:,1,0,0] = 1
    tipo = torch.bfloat16 if device=="cuda" else torch.float32
    return tab.to(device,tipo).permute(2,0,1).unsqueeze(0),g.to(device,tipo)


def verifica(x,g,budget,evento=None):
    forma = tuple(g.shape[-2:])
    esigi(torch.are_deterministic_algorithms_enabled() and not torch.is_deterministic_algorithms_warn_only_enabled(),
          "modo")
    budget("interpolazione",6)
    firme = []
    j,j0 = matrici(forma)
    atteso = R.nativa(x,forma)
    h,w = forma
    tab = x[0].permute(1,2,0)
    shapes = torch.tensor([forma],device=x.device)
    padding = R.NATIVO(tab,shapes,h*w+7)
    prova = R.ridimensiona(tab,shapes,h*w+7)
    esigi(R.identici(padding,prova),"padding")
    for i in range(6):
        if i<=3:  # tre grafi nuovi, poi tre derivate sul quarto
            q = x.detach().requires_grad_()
            obs = {}
            y = R.Bilineare.apply(q,forma,obs)
            esigi(R.identici(atteso,y) and y.grad_fn.name()=="BilineareBackward","forward o grafo")
        dx, = torch.autograd.grad(y,q,g,retain_graph=i in (3,4))
        esigi(R.identici(dx,obs["dx"]) and dx.dtype==x.dtype,"ritorno")
        firme.append(firma(dict(dx=dx,fp32=obs["fp32"])))
    esigi(all(s==firme[0] for s in firme),"derivate discordanti")
    if evento is not None:
        esigi(evento["nodo"]=="BilineareBackward" and
              all(R.identici(evento[k],obs[k]) for k in ("x","y","dy","fp32","dx")),"gradiente reale")
    return dict(forma=list(forma),prove=firme,forward=firma(atteso),padding=firma(padding),
                x=firma(x),dy=firma(g),dtype=str(x.dtype),nodo=y.grad_fn.name(),
                errori=misura(g,obs["fp32"],dx,j,j0))


def tempi(x,g,budget):
    """Solo backward, inclusa costruzione coefficienti. Flag ordinario per entrambi."""
    esigi(not torch.are_deterministic_algorithms_enabled(),"tempi isolati")
    budget("interpolazione",10)
    tempi = []
    forma = tuple(g.shape[-2:])
    for i in range(5):
        row = {}
        for modo in (("nativo","locale") if i%2==0 else ("locale","nativo")):
            q = x.detach().requires_grad_()
            y = R.nativa(q,forma) if modo=="nativo" else R.Bilineare.apply(q,forma,None)
            torch.cuda.synchronize()
            t = time.perf_counter()
            torch.autograd.grad(y,q,g)
            torch.cuda.synchronize()
            row[modo] = time.perf_counter()-t
        tempi.append(row)
    return dict(forma=list(forma),riscaldamento=tempi[0],secondi=tempi[1:],strict=False)
