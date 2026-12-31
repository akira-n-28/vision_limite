"""Riscontro indipendente dei tassi prima dell'aggiornamento."""
from continuazioni_scienza import fattore
from limite_vl import calibrazione as C, architetture as A
from limite_vl.recupero_c3 import esigi


def tassi(tratto,i):
    a = tratto=="A"
    f = fattore(i,8192,410) if a else fattore(i,2048,102)
    out = dict(normuon=(.006 if a else .0006)*f,adamw=(.0005 if a else .00005)*f)
    if not a:
        out["violetto"] = 1e-5*f
    if tratto=="C":
        out["siglip2"] = 2e-6*fattore(i-256,1792,90)
    return out


def intero(T):
    for f in "ABC":
        p = A.specifica("M0",f)
        a,c = p["addestramento"],p["numerica"]["calendario"]
        rate = T.lr_lambda(a,c["totale"])
        locale = T.lr_lambda(dict(a,warmup_passi=c["torre"]),1792)
        for i in range(A.FASI[f][0]-1,A.FASI[f][1]+1):
            for k,x in tassi(f,i).items():
                picco = dict(normuon=a["ottimizzatore"]["normuon"]["lr"],adamw=a["lr"],
                             **{b:v[0] for b,v in a["basi"].items()})[k]
                r = (locale(i-256) if k=="siglip2" else rate(i))*picco
                esigi(abs(r-x)<1e-15*picco and ((r>0) if i<c["totale"] else r==0),"LR "+k)
            yield f,i,tassi(f,i)


def verifica(st,i):
    c = C.calendario(st.cfg)
    f = st.cfg["tratto"]
    valori = tassi("B" if f=="C" else f,i)
    if f=="C":
        valori["siglip2"] = tassi(f,i+256-c["bivio"])["siglip2"]
    for k,opt in st.opt.ottimizzatori.items():
        indice = i-c["bivio"] if k=="siglip2" else i
        esigi(st.sch.schedule[k].last_epoch==indice and all(g["lr"]>0 and
              abs(g["lr"]-valori[k])<1e-15*g["initial_lr"] for g in opt.param_groups),"orologio "+k)
    return valori
