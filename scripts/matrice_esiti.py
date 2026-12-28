"""Voti e contrasti fissati prima di qualunque predizione sul pannello."""
from collections import Counter
import re
from fractions import Fraction as Q
import numpy as np

from limite_vl import prevenzione_diagnosi as D
from matrice_ingressi import V, L, CELLE, esigi, G, PROTOCOLLO


def voto(g,op,gold,prima=None):
    esigi(g is not None and not g.get("errore"),"errore tecnico: recuperare")
    L.E.arresto(g,3072)
    if prima is not None:
        L.E.arresto(prima,128)
        esigi(prima["eos"],"seconda chiamata con prima troncata")
    v = L.voto(g,dict(operazione=op,gold=gold))
    conclusioni = {x for s in re.findall(r"\\boxed\{([^{}]+)\}",g["testo"])
                   if (x:=V.correttore.valore_razionale(s)[0]) is not None}
    if len(conclusioni)>1:
        v.update(successo=False,leggibile=False,valore=None,motivo="conclusioni discordi")
    return v


def separata(estr,seconda,domanda,op,gold):
    testo,sol,errore = L.D.secondo(estr,domanda)
    esigi((testo is None)==(seconda is None),"dipendenza o generazione mancante")
    v = voto(seconda,op,gold,estr) if testo else dict(successo=False,astensione=errore)
    return dict(v,simbolico=bool(sol and sol[op]==gold),passi_autonomi=estr["passi"]+
                (seconda["passi"] if seconda else 0))


def famiglia(tipo,righe):
    esigi(len(righe)==2 and all(set(r)==set(G.ALGEBRICI) for r in righe),"famiglia")
    ok = {o:all(r[o]["successo"] for r in righe) for o in G.ALGEBRICI}
    if tipo=="pendenza":
        a,b = (r["prodotto"] for r in righe)
        ok.update(stabile=bool(a["eos"] and b["eos"] and a["valore"] is not None and a["valore"]==b["valore"]),
                  congiunto=all(ok.values()))
    return ok


def diagnostica(testo,i,op):
    """Solo dichiarazioni esplicite. Un passaggio non letto non invalida il finale."""
    def parte(s):
        s = s.replace("−","-").replace("²","^2").replace("^{2}","^2")
        s = re.sub(r"\\(?:left|right)|\\[\[\]()]", "", s)
        s = re.sub(r"\\(?:times|cdot)", "*",s)
        s = re.sub(r"\\boxed\{([^{}]+)\}",r"\1",s)
        att = D.funzioni(i)
        st = {}

        def stato(k,xs,vero):
            vals = {x for x in xs if x is not None}
            st[k] = ("contraddittorio" if len(vals)>1 else "ND" if not vals or vero is None
                     else "esatto" if vals=={vero} else "errato")
            return next(iter(vals)) if len(vals)==1 else None

        pts = [(l,(Q(x),Q(y))) for l,x,y in re.findall(V.PUNTO,s) if Qval(x) and Qval(y)]
        veri = {i.lettera(n):xy for n,xy in i.punti().items()}
        st["fatti"] = ("contraddittorio" if len(set(pts))>len(dict(pts)) else "ND" if len(dict(pts))<4
                       else "esatto" if dict(pts)==veri else "errato")
        for n in "amc":
            cat = [v.split("=") for v in re.findall(r"\b"+n+r"\s*=\s*([^,\n;]+)",s)]
            stato(n+"_sostituzione",[D.leggi(z[0],True) for z in cat if len(z)>1],getattr(i,n))
            stato(n,[D.leggi(z[-1],True) for z in cat],getattr(i,n))
        fun = {}
        for n in "fg":
            xs = [D.leggi(z) for y in re.findall(r"\b"+n+r"\s*\(x\)\s*=\s*([^,\n;]+)",s)
                  if not re.match(r"[fg]\s*\(x\)",y) for z in y.split("=")]
            fun[n] = stato(n,xs,att[n])
        propria = None
        if all(fun.values()):
            propria = D.normalizza(tuple(x-y for x,y in zip(fun["f"],fun["g"])))
        eq = re.findall(r"(?:gives\s+|^|[,;:]\s*|\\(?:implies|Rightarrow)\s*)([^=,\n;]*x[^=,\n;]*)=\s*0\b",s,re.M)
        eq += re.findall(r"^\s*0\s*=\s*([^=,\n;]*x[^=,\n;]*)",s,re.M)
        ps = [p for z in eq if (p:=D.leggi(z)) and p[0]]
        norm = list(map(D.normalizza,ps))
        stato("polinomio_grafico",norm,D.normalizza(i.differenza()))
        stato("polinomio_proprio",norm,propria)
        dis = [D.leggi(z.split("=")[-1],True) for z in
               re.findall(r"(?:discriminant(?: is)?|\\Delta)\s*=?\s*([^<>,\n;]+)",s,re.I)]
        stato("delta",dis,D.delta(ps[-1]) if ps else None)
        cat = [v.split("=") for v in re.findall(r"\b"+G.OPERAZIONE[op]+r"\s*=\s*([^,\n;]+)",s,re.I)]
        stato("viete",[D.leggi(z[0],True) for z in cat],Q(G.gold(i,op)))
        return st

    prima,sep,dopo = testo.partition("</think>")
    return dict(testo=testo,prima=parte(prima),riscrittura=parte(dopo) if sep else None)


def Qval(s):
    return not ("/" in s and int(s.split("/")[1])==0)


def contrasti():
    for a,b in (("memoria","diretto"),("memoria","c3"),("c3","diretto")):
        for s in ("compatta","esplicita"):
            yield f"{a}-{b}/{s}",{a+"-"+s:1,b+"-"+s:-1}
        yield f"interazione/{a}-{b}",{a+"-esplicita":1,a+"-compatta":-1,b+"-esplicita":-1,b+"-compatta":1}
    for v in ("memoria","c3","diretto"):
        yield v+"/E-C",{v+"-esplicita":1,v+"-compatta":-1}


def indici(fam):
    """Un'unica estrazione per tutte le tabelle. Ordine lessicografico (tipo, famiglia)."""
    ordine = sorted((f["tipo"],f["famiglia"]) for f in fam)
    n = len(ordine)//2
    esigi(n>0 and len(set(ordine))==2*n and Counter(t for t,_ in ordine)==dict(apertura=n,pendenza=n),"strati")
    rng = np.random.Generator(np.random.PCG64(PROTOCOLLO["bootstrap"]))
    return ordine,np.hstack([rng.integers(j*n,(j+1)*n,(10000,n)) for j in (0,1)])


def analisi(tab,ordine,idx,tipo=None):
    """Tabella completa famiglia -> cella -> indicatore. Nessun filtro sul successo."""
    esigi(all(set(tab[f])==set(CELLE) and set(tab[f].values())<={0,1} for _,f in ordine),"celle")
    use = [j for j,(t,_) in enumerate(ordine) if tipo is None or t==tipo]
    for nome,pesi in contrasti():
        z = np.array([sum(w*int(tab[f][c]) for c,w in pesi.items()) for _,f in ordine])
        punti = z[use]
        q = np.quantile(z[idx[:,use]].mean(axis=1),[.025,.975])
        yield dict(contrasto=nome,n=len(use),distribuzione=dict(Counter(map(int,punti))),
                   stima=float(punti.mean()),intervallo=q.tolist(),degenere=bool(q[0]==q[1]))


def appaiati(famiglie,meta,voti):
    """Una riga per famiglia, cella e operazione. Lo stato di novità entra solo qui."""
    for f in famiglie:
        ids = sorted(f["ids"],key=lambda i:not meta[i]["presente"])
        esigi([meta[i]["presente"] for i in ids]==[True,False],"membri")
        for c in CELLE:
            esigi(all((c,i) in voti for i in ids),"risposta mancante")
            a,b = [voti[c,i] for i in ids]
            pair = famiglia(f["tipo"],[a,b])
            for o in G.ALGEBRICI:
                x,y = int(a[o]["successo"]),int(b[o]["successo"])
                yield dict(famiglia=f["famiglia"],tipo=f["tipo"],cella=c,operazione=o,
                           presente=x,assente=y,differenza=y-x,entrambi=pair[o],
                           stabile=pair.get("stabile") if o=="prodotto" else None,
                           congiunto=pair.get("congiunto") if o=="prodotto" else None)
