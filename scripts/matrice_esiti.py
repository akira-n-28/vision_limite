"""Voti e contrasti fissati prima di qualunque predizione sul pannello."""
from collections import Counter
import re
from fractions import Fraction as Q
import numpy as np

from limite_vl import prevenzione_diagnosi as D
from matrice_ingressi import P, generazione, da_lettura, V, L, CELLE, esigi, G, PROTOCOLLO


def riquadri(testo):
    """Solo numeri isolati nella coda. Un'equazione può essere intermedia."""
    coda = testo.rsplit("</think>",1)[-1]
    if V.correttore.P.finale(coda)[0] is None:
        return
    for m in re.finditer(r"\\boxed\{",coda):
        depth = 1
        for j in range(m.end(),len(coda)):
            depth += {"{":1,"}":-1}.get(coda[j],0)
            if not depth:
                s,_ = V.correttore.P.finale(coda[m.start():j+1])
                if s and "=" not in s and not re.search(r"\sis\s",s):
                    q,_ = V.correttore.valore_razionale(s)
                    if q is not None:
                        yield str(q)
                break


def voto(g,op,gold,prima=None):
    generazione(g,3072)
    if prima is not None:
        esigi(da_lettura(prima,"")[0] is not None,"seconda chiamata indebita")
    v = L.voto(g,dict(operazione=op,gold=gold))
    if len(set(riquadri(g["testo"])))>1:
        v.update(grezzo=v.copy(),esito="non interpretabile",motivo="conclusioni discordi",
                 valore=None,estratta=None,leggibile=False,corretto=False,successo=False,
                 corretto_al_limite=False)
    return dict(v,arresto=g["arresto"])


def separata(estr,seconda,domanda,op,gold):
    testo,sol,errore = da_lettura(estr,domanda)
    esigi((testo is None)==(seconda is None),"dipendenza o generazione mancante")
    if seconda is None:
        v = dict(esito="astensione",motivo=errore,eos=False,arresto=None,passi=0,lunghezza=0,
                 immediato=False,breve=False,testo=None,estratta=None,atteso=gold,valore=None,
                 leggibile=False,corretto=False,successo=False,corretto_al_limite=False)
    else:
        v = voto(seconda,op,gold)
    return dict(v,astensione=errore,seconda=seconda is not None,
                prima={k:estr[k] for k in ("arresto","passi","eos","testo")},
                simbolico=bool(sol and sol[op]==gold),passi_autonomi=estr["passi"]+v["passi"])


def famiglia(tipo,righe):
    esigi(len(righe)==2 and all(set(r)==set(G.ALGEBRICI) for r in righe),"famiglia")
    esigi(all(isinstance(v,dict) and not v.get("errore") and
              {"successo","valore","eos","leggibile"} <= v.keys() and
              (not v["successo"] or (v["eos"] and v["leggibile"] and v["valore"] is not None))
              for r in righe for v in r.values()), "esito incompleto")
    ok = {o:all(r[o]["successo"] for r in righe) for o in G.ALGEBRICI}
    ok["congiunto"] = all(ok.values())
    if tipo=="pendenza":
        a,b = (r["prodotto"] for r in righe)
        ok["stabile"] = bool(a["eos"] and b["eos"] and a["leggibile"] and b["leggibile"]
                             and a["valore"] is not None and a["valore"]==b["valore"])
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
        st["punti"] = ("contraddittorio" if len(set(pts))>len(dict(pts)) else "ND" if len(dict(pts))<4
                       else "esatto" if dict(pts)==veri else "errato")
        dichiarazioni = []
        frasi = re.split(r"\.\s+", " ".join(s.split()).rstrip("."))
        for a,b in zip(frasi,frasi[1:]):
            try:
                dichiarazioni.append(V.estrai(a+". "+b))
            except (ValueError,ZeroDivisionError):
                continue
        st["fatti"] = ("contraddittorio" if st["punti"]=="contraddittorio" or
                       any(x!=dichiarazioni[0] for x in dichiarazioni) else
                       "ND" if not dichiarazioni else
                       "esatto" if dichiarazioni[0]==V.estrai(G.premesse(i)) else "errato")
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

    prima,sep,dopo = testo.rpartition("</think>")
    a,b = list(riquadri(prima.replace("<think>",""))),list(riquadri(dopo))
    return dict(testo=testo,prima=parte(prima if sep else dopo),riscrittura=parte(dopo) if sep else None,
                cambio=[a[-1],b[-1]] if a and b and a[-1]!=b[-1] else None)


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
    esigi(n>0 and len({f for _,f in ordine})==2*n and Counter(t for t,_ in ordine)==dict(apertura=n,pendenza=n),"strati")
    rng = np.random.Generator(np.random.PCG64(PROTOCOLLO["bootstrap"]))
    return ordine,np.hstack([rng.integers(j*n,(j+1)*n,(PROTOCOLLO["ricampionamenti"],n)) for j in (0,1)])


def analisi(tab,ordine,idx,tipo=None):
    """Tabella completa famiglia -> cella -> indicatore. Nessun filtro sul successo."""
    esigi(set(tab)=={f for _,f in ordine} and idx.shape==(PROTOCOLLO["ricampionamenti"],len(ordine))
          and all(set(tab[f])==set(CELLE) and set(tab[f].values())<={0,1} for _,f in ordine),"celle")
    use = [j for j,(t,_) in enumerate(ordine) if tipo is None or t==tipo]
    esigi(use and (idx>=0).all() and (idx<len(ordine)).all(),"strato o indici")
    for nome,pesi in contrasti():
        z = np.array([sum(w*int(tab[f][c]) for c,w in pesi.items()) for _,f in ordine])
        punti = z[use]
        q = np.quantile(z[idx[:,use]].mean(axis=1),[.025,.975],method="linear")
        yield dict(contrasto=nome,n=len(use),distribuzione=dict(Counter(map(int,punti))),
                   positivi=int((punti>0).sum()),negativi=int((punti<0).sum()),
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


def simbolica(estr,domanda,op,gold):
    _,sol,motivo = da_lettura(estr,domanda)
    valore = sol[op] if sol else None
    return dict(valore=valore,leggibile=sol is not None,successo=valore==gold and sol is not None,
                eos=estr["eos"],motivo=motivo,passi_autonomi=estr["passi"])


def da_descrizione(f,estr,seconda,domanda,op,gold):
    """La separata può mancare per disegno. La simbolica resta sempre valutabile."""
    if f["ridotto"]:
        v = separata(estr,seconda,domanda,op,gold)
        return dict(simbolica=v["simbolico"],separata=v)
    esigi(seconda is None,"seconda fuori piano")
    simb = simbolica(estr,domanda,op,gold)
    return dict(simbolica=simb["successo"],separata="fuori piano",motivo=simb["motivo"])


def confronta_vie(tabelle,ordine,idx):
    """Tabelle della stessa popolazione, una per via e indicatore."""
    from itertools import combinations
    for via,tab in tabelle.items():
        esigi(set(tab)=={f for _,f in ordine} and all(set(r)==set(CELLE) and
              set(r.values())<={0,1} for r in tab.values()),"popolazione "+via)
    for a,b in combinations(tabelle,2):
        for c in CELLE:
            z = np.array([int(tabelle[a][f][c])-int(tabelle[b][f][c]) for _,f in ordine])
            q = np.quantile(z[idx].mean(axis=1),[.025,.975],method="linear")
            yield dict(cella=c,prima=a,seconda=b,n=len(z),stima=float(z.mean()),
                       solo_prima=int((z>0).sum()),solo_seconda=int((z<0).sum()),intervallo=q.tolist())


def popolazioni(fam):
    n = len(fam)//2
    for nome,flag in (("comune",None),("ridotta","ridotto"),("premesse","testo")):
        if flag=="ridotto" and n<16:
            continue
        sub = [f for f in fam if flag is None or f[flag]]
        esigi(len(sub)==2*{"comune":n,"ridotta":16,"premesse":min(n,4)}[nome],"quota analisi")
        vie = ["integrata","simbolica"]
        if all(f["ridotto"] for f in sub):
            vie.extend(["separata","esatto"])
        if all(f["testo"] for f in sub):
            vie.extend(["coerente","bianco"])
        yield nome,sub,vie


def ricampionamenti(fam,out):
    salvati,analisi = {},{}
    for nome,sub,vie in popolazioni(fam):
        ids = frozenset(f["famiglia"] for f in sub)
        if ids not in salvati:
            ordine,idx = indici(sub)
            salvati[ids] = nome
            P.write_new_json(out/(nome+"-ordine.json"),ordine)
            np.save(out/(nome+"-bootstrap.npy"),idx,allow_pickle=False)
        analisi[nome] = dict(indici=salvati[ids],famiglie=len(sub),vie=vie)
    return dict(popolazioni=analisi,tecnico=len(fam)<32,primario="comune/integrata/somma/entrambi",
                unita="famiglia entro tipo",seme=PROTOCOLLO["bootstrap"],generatore="PCG64",
                repliche=PROTOCOLLO["ricampionamenti"],percentili=[2.5,97.5],interpolazione="linear")
