"""Misure sui forward già in quota e sonde a token imposti."""
from contextlib import contextmanager, ExitStack
from dataclasses import replace
import math

import numpy as np
from PIL import Image
import torch

import architetture_polare as PE
import calibrazione_sonde as D
import normuon_riferimento as N
from limite_vl import (memoria as M, innesti as B, stato_tecnico as ST, continuazioni as K,
                       generation)
from limite_vl.optim import normuon
from limite_vl.recupero_c3 import esigi


@contextmanager
def protetta(m):
    prima = ST.rng()
    esigi(m.training and not m.vision.training and all(p.grad is None for p in m.parameters()),"confine sonda")
    try:
        m.eval()
        with torch.no_grad():
            yield
    finally:
        m.train()
        m.vision.eval()
        ST.ripristina(prima)
    ST.confronto(ST.firma(prima),ST.firma(ST.rng()),"RNG sonda")
    D.pulito(m)
    esigi(not D.costanti(m) and all(p.grad is None for p in m.parameters()),"cache o gradienti")


def sonde(m,proc,righe,files,device,budget,*,zero=False):
    """Stesso prefisso testuale e due token imposti. Anche la cache ha un riferimento nativo."""
    r = righe[0]
    im = K.dati.immagine(files[r["png"]])
    altro = K.dati.immagine(files[righe[1]["png"]])
    viste = dict(puro=None,pertinente=im,estranea=altro,bianca=Image.new("RGB",im.size,"white"))
    prove = {}
    with protetta(m):
        for k,img in (viste.items() if zero else [("pertinente",im)]):
            e = K.prompt_v2(proc,r["domanda"],r["compito"],img)
            batch = D.tensori(generation.left_pad([e]),device)
            ids = e.input_ids.tolist()
            if img is not None and not proc.memory:
                j = ids.index(151652)
                ids = ids[:j]+ids[j+len(e.patches[0])//4+2:]
            if not img:
                puro = ids
            if zero:
                esigi(ids==puro,"posizioni testuali")
            tokens = [151665,198]
            log,lettori = [],{}
            def hook(sito):
                def monitor(layer,args,y):
                    h,(keys,values),mask = args
                    lettori.setdefault(sito,[]).append(ST.firma([h,keys,values,mask,y]))
                return monitor
            with ExitStack() as stack:
                for s,t in m.readers.items():
                    stack.callback(t.register_forward_hook(hook(s)).remove)
                budget(esempi=1,decode=2)
                out = m(**batch,use_cache=True)
                def ultima(y):
                    z = m.logits(y[:,-1:])
                    esigi(z.dtype==torch.float32 and torch.isfinite(z).all(),"logit")
                    return z
                log.append(ultima(out.hidden_states))
                if not img:
                    budget(esempi=1,decode=2)
                    base = m.language_model.model(**batch,use_cache=True,return_dict=True)
                    ST.confronto(ST.firma(log[-1]),ST.firma(ultima(base.last_hidden_state)),"puro Violetto")
                for t in tokens:
                    x = torch.tensor([[t]],device=device)
                    out = m(input_ids=x,past_key_values=out.past_key_values,use_cache=True)
                    log.append(ultima(out.hidden_states))
                    if not img:
                        base = m.language_model.model(input_ids=x,past_key_values=base.past_key_values,
                                                      use_cache=True,return_dict=True)
                        ST.confronto(ST.firma(log[-1]),ST.firma(ultima(base.last_hidden_state)),"decode nativo")
            if m.sites and img:
                esigi(len(lettori)==4 and all(len(a)==3 and a[0][1:3]==a[1][1:3]==a[2][1:3]
                      for a in lettori.values()),"riuso banca")
            esteso = replace(e,input_ids=np.append(e.input_ids,tokens).astype(e.input_ids.dtype),
                             labels=np.append(e.labels,[-100,-100]).astype(e.labels.dtype))
            budget(esempi=1)
            y = m(**D.tensori(generation.left_pad([esteso]),device),use_cache=False)
            last = ultima(y.hidden_states)
            if not img:
                ref = log
            prove[k] = dict(input=ST.firma(batch),cache=ST.firma(log),lettori=lettori,
                pieno=ST.firma(last),scarto_cache=float((last-log[-1]).abs().max()),
                scarti_puro=[float((a-b).abs().max()) for a,b in zip(log,ref)] if zero else [])
    return prove


@torch.no_grad()
def perturba(m,proc,righe,files,device,budget):
    """Copia indipendente, con un solo cambiamento per confronto."""
    lettori = list(m.readers.values())
    for r in lettori:
        r.alpha.fill_(.35)
    def lega():
        return sonde(m,proc,righe,files,device,budget)["pertinente"]["cache"]
    iniziale = lega()
    out = {}
    for tipo in ("U","w"):
        ps = [t.u.weight if tipo=="U" else t.w for t in lettori]
        for p in ps:
            p.copy_(torch.arange(p.numel(),device=p.device).reshape(p.shape).float().sin()*.1)
        out[tipo] = lega()
        esigi(out[tipo]!=iniziale,"perturbazione inefficace "+tipo)
        for p in ps:
            p.zero_()
    return dict(out,iniziale=iniziale)


@contextmanager
def lettori(m,misure):
    """Non conserva attivazioni fra i microbatch."""
    con = {}
    def strato(s,k):
        def osserva(layer,args,y):
            con[s,k] = y.detach()
        return osserva

    def misura(s):
        @torch.no_grad()
        def osserva(r,args,y):
            h,(k,_),mask = args
            valid = mask.sum(-1)>1
            base = con.pop((s,"k"))
            v = h[valid].float()
            g = r.gate(M.rms(v)) if r.w is not None else v.new_ones((len(v),1))
            esigi(len(g)>0 and torch.isfinite(g).all(),"gate o visibilità")
            delta = con.pop((s,"u")) if r.u is not None else torch.zeros_like(base)
            k0 = r.heads(base)
            z = M.rms((base+delta).unflatten(-1,(-1,r.dim)))
            z0 = M.rms(base.unflatten(-1,(-1,r.dim)))
            valori = torch.stack([r.alpha,g.min(),g.mean(),g.max(),(g-1).abs().mean(),
                           ((g<.01)|(g>1.99)).float().mean(),delta.norm(),(z-z0).norm(),
                           (k.float()-k0.float()).norm(),(y[valid].float()-v).norm()/v.norm()])
            esigi(torch.isfinite(valori).all(),"statistiche lettore")
            misure.setdefault(s,[]).append(dict(zip(("alpha","min","media","max","scarto","saturazione",
                "U","normalizzata","cast","scrittura"),valori.tolist()),query=len(g)))
        return osserva

    with ExitStack() as stack:
        for s,r in m.readers.items():
            for n in ("k","u"):
                if getattr(r,n) is not None:
                    stack.callback(getattr(r,n).register_forward_hook(strato(s,n)).remove)
            stack.callback(r.register_forward_hook(misura(s)).remove)
        yield


def adam(p,g,prima,dopo,grad):
    b1,b2 = g["betas"]
    t = int(dopo["step"])
    esigi(t==int(prima.get("step",0))+1,"passo locale AdamW")
    z = torch.zeros_like(p,dtype=torch.float64)
    a = b1*prima.get("exp_avg",z).double()+(1-b1)*grad.double()
    b = b2*prima.get("exp_avg_sq",z).double()+(1-b2)*grad.double().square()
    rif = p.double()*(1-g["lr"]*g["weight_decay"])-g["lr"]*a/(1-b1**t)/(
        (b/(1-b2**t)).sqrt()+g["eps"])
    # La media firmata può cancellarsi. Limite assoluto dalla somma dei moduli
    # degli addendi di lerp, anche quando il risultato esatto tende a zero.
    eps = torch.finfo(torch.float32).eps
    err = 8*eps*(prima.get("exp_avg",z).double().abs()+(1-b1)*grad.double().abs())
    esigi(((dopo["exp_avg"].double()-a).abs()<=err).all(),"primo momento AdamW")
    torch.testing.assert_close(dopo["exp_avg_sq"].double(),b,rtol=8*eps,atol=1e-38)
    sensibilita = g["lr"]*err/(1-b1**t)/((b/(1-b2**t)).sqrt()+g["eps"])
    return rif,sensibilita


@contextmanager
def numeri(st,info,criteri,*,cartella=None,guasto=None):
    prima = {}
    for n in sorted(B.aggiunte(st.cfg["variante"])):
        p = st.master.pesi[n]
        if p.grad is None:
            continue
        o = st.opt.ottimizzatori[st.gruppi[n]]
        g, = [g for g in o.param_groups if any(w is p for w in g["params"])]
        prima[n] = (p.detach().clone(),p.grad.detach().clone(),o,g,
                    {k:a.clone() if torch.is_tensor(a) else a for k,a in o.state.get(p,{}).items()})
    if cartella is not None:
        cartella.mkdir()
    cap = N.Cattura(normuon)
    backend = normuon.stato_bf16()
    atteso = (False, backend[1])
    with cap.attiva():
        yield
    esigi(normuon.stato_bf16()==backend and all(c["backend_bf16"]==atteso for c in cap.chiamate),
          "isolamento o esecuzione della politica")
    nomi = [n for n in sum(st.nomi["normuon"],[]) if st.master.pesi[n].grad is not None]
    chiamate = dict(zip(nomi,cap.chiamate,strict=True))
    registro = dict(chiamate=nomi, assenti=sorted(B.aggiunte(st.cfg["variante"])-prima.keys()),
                    siti=[], primo_errore=None)
    errori = []
    for n,(w,grad,o,g,x) in prima.items():
        p = st.master.pesi[n].detach()
        y = o.state[st.master.pesi[n]]
        valido = int(y["step"])==int(x.get("step",0))+1 and bool(torch.isfinite(p).all()) and all(
            torch.isfinite(t).all() for t in y.values() if torch.is_tensor(t))
        if not valido:
            errori.append("aggiornamento "+n)
        r = info[n] = dict(passo=int(y["step"]),gradiente=float(grad.norm()),prima=float(w.norm()),
                           dopo=float(p.norm()),delta=float((w-p).norm()),lr=g["lr"])
        if n.endswith(".w"):
            rif,sens = adam(w,g,x,y,grad)
            soglia = criteri["w_atol"]+criteri["w_rtol"]*(rif-w).abs()+sens+4*torch.finfo(w.dtype).eps*w.abs()
            esigi(((rif-p).abs()<=soglia).all() and (not (rif-w).count_nonzero() or
                  ((rif-w)*(p-w)).sum()>0),"incremento AdamW")
            r.update(errore=float((rif-p).abs().max()),riferimento=float((rif-w).norm()),
                     rapporto=float(((rif-p).abs()/soglia).max()))
        else:
            c = chiamate[n]
            associata = (g["polar_express"]==o.politica==normuon.RIDUZIONI_FP32 and
                         c["id_nu"]==id(y["nu"]) and c["stessa_uscita"]
                         and torch.equal(c["nu_dopo"],y["nu"])
                         and torch.equal(c["nu_prima"],x.get("nu",torch.zeros_like(y["nu"]))))
            asse = (associata and c["r"]==1 and not g["shape_lr_mult"] and
                    y["nu"].shape==(p.shape[0],) and y["nu"].dtype==torch.float32)
            if not asse:
                errori.append("riduzione U "+n)
            traccia = {} if cartella is not None or guasto is not None else None
            ok = PE.osserva(c,w,p,grad,g,x,y,r,traccia)
            if not ok:
                errori.append("oracolo NorMuon "+n+" "+str(r.get("esiti","U nullo")))
            if errori and cartella is None and guasto is not None:
                cartella = guasto
                cartella.mkdir()
            if cartella is not None:
                sito = PE.conserva(cartella,n,nomi.index(n),associata,c,w,p,grad,g,x,y,r,traccia,
                                   valido and asse and ok)
                sito.update(asse=asse,stato_valido=valido)
                registro["siti"].append(sito)
    if cartella is not None:
        registro["primo_errore"] = errori[0] if errori else None
        PE.pubblica(cartella,registro)
    if errori:
        raise ValueError(errori[0])
