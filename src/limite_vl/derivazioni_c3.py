"""Lettura descrittiva a valle del greedy. Solo il correttore ufficiale assegna il voto."""
from collections import Counter
from fractions import Fraction as Q
import re

from . import prevenzione as A, prevenzione_diagnosi as D
from .recupero_c3 import esigi


def unica(pattern, testo):
    candidati = re.findall(pattern, testo, re.M)
    return candidati[0] if len(candidati)==1 else None


def dichiarazioni(testo):
    """Solo le due righe a, m del formato C3. Nessun accesso alla chiave."""
    out = {}
    for lettera in ("a","m"):
        righe = re.findall(rf"^{lettera}\s*=\s*(.*)$",testo,re.M)
        r = righe[0] if len(righe)==1 else ""
        termine = unica(r"^\(\s*([+-]?\d+(?:/\d+)?)\s*-\s*\(",r)
        formula = unica(r"^([^=,\n]+)=",r)
        valore = unica(r"^[^=,\n]+=\s*([^=,\n]+)(?:,|$)",r)
        out[lettera] = dict(dato=D.leggi(termine,True), formula=D.leggi(formula,True),
                            valore=D.leggi(valore,True),righe=len(righe),riga=r)
    for f in "fg":
        s = unica(rf"(?:^|,\s*so\s+){f}\(x\)\s*=\s*([^\n,]+)",testo)
        out[f] = D.leggi(s)
    return out


def fonte(x, t, f, presente=False):
    if x is None:
        return "illeggibile" if presente else "assente"
    if x == t == f:
        return "entrambe"
    if x == t:
        return "testo"
    if x == f:
        return "figura"
    return "nessuna"


def rapporto(p,op):
    if p and p[0]:
        return (-p[1] if op=="somma" else p[2])/p[0]


def stringhe(x):
    if isinstance(x,Q):
        return str(x)
    if isinstance(x,dict):
        return {k:stringhe(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):
        return [stringhe(v) for v in x]
    return x


def soluzione(testo,k,m):
    fatti = testo.split("\n")[0]
    i = A.estrai(fatti)
    op = k["operazione"]
    gold = A.risolvi(i)[op]
    p = i.differenza()
    j = "AB".index(m)
    y = (i.P if k["tipo"]=="apertura" else i.B)[1]
    esigi(gold == k["valori"]["algebra"][j] and str(y) == k["valori"]["lettura"][j]
          and Q(gold) == rapporto(p,op), "soluzione implicata")
    return dict(fatti=fatti,operazione=op,gold=gold,dato=y,coefficiente=i.a if k["tipo"]=="apertura" else i.m,
                funzioni=D.funzioni(i),polinomio=p,viete=Q(gold),parabola=i.nome_parabola,retta=i.nome_retta)


def coerenza(p, funzioni, op, viete, finale):
    def pari(a,b):
        return a == b if a is not None and b is not None else None
    diff = None
    if all(funzioni.values()):
        diff = tuple(a-b for a,b in zip(funzioni["f"],funzioni["g"]))
    a,b = D.normalizza(diff),D.normalizza(p)
    return dict(polinomio_da_funzioni=pari(a,b), lineare=pari(a[1] if a else None,b[1] if b else None),
                costante=pari(a[2] if a else None,b[2] if b else None),
                viete_da_polinomio=pari(rapporto(p,op),viete), finale_da_polinomio=pari(rapporto(p,op),finale),
                finale_da_viete=pari(viete,finale),implicato=rapporto(p,op),differenza=diff)


def deriva(g,t,f,tipo):
    testo = g["testo"]
    d = dichiarazioni(testo)
    op = t["operazione"]
    automatici = {}
    for lato,k in (("testo",t),("figura",f)):
        voto = A.correttore.valuta(op,testo,k["gold"])
        automatici[lato] = dict(voto=voto,analisi=D.analizza(testo,k,voto))
    auto = automatici["testo"]["analisi"]
    voto = automatici["testo"]["voto"]
    p = tuple(map(Q,auto["coeff"])) if auto["coeff"] else None
    vv = auto["viete_scritto"]
    v = Q(vv) if vv is not None else None
    finale = Q(voto["valore"]) if voto["valore"] is not None else None
    lettera = "a" if tipo=="apertura" else "m"
    coeff = d[lettera]
    fun = {i:d[i] for i in "fg"}
    stadi = {}
    for nome,campo in (("dato","dato"),("coefficiente","valore")):
        stadi[nome] = fonte(coeff[campo],t[nome],f[nome],coeff["righe"]>0)
    for nome in ("parabola","retta"):
        i = t[nome]
        stadi[nome] = fonte(fun[i],t["funzioni"][i],f["funzioni"][i],auto[nome]!="assente")
    stadi["funzioni"] = fonte(fun if all(fun.values()) else None,t["funzioni"],f["funzioni"],
                              any(stadi[n]!="assente" for n in ("parabola","retta")))
    stadi["polinomio"] = fonte(D.normalizza(p),D.normalizza(t["polinomio"]),
                               D.normalizza(f["polinomio"]),auto["polinomio"]!="assente")
    stadi["viete"] = fonte(v,t["viete"],f["viete"],auto["viete"]!="assente")
    stadi["finale"] = fonte(finale,t["viete"],f["viete"],voto["estratta"] is not None)
    co = coerenza(p,fun,op,v,finale)
    for l,n,j in (("a","parabola",0),("m","retta",1)):
        z = d[l]
        w = fun[t[n]]
        co[l+"_calcolato"] = z["formula"]==z["valore"] if None not in (z["formula"],z["valore"]) else None
        co[l+"_propagato"] = w[j]==z["valore"] if w and z["valore"] is not None else None
    operazione = unica(r"\b(sum|product)\s*=",testo.lower())
    co["operazione"] = operazione == ("sum" if op=="somma" else "product") if operazione else None
    if co["operazione"] is False:
        stadi["viete"] = "nessuna"
    return stringhe(dict(automatici=automatici,dichiarazioni=d,stadi=stadi,coerenza=co,polinomio=p,
                         viete=v,finale=finale,eos=g["eos"],passi=g["passi"],estratto=testo[:850]))


def esito(g,k,m):
    voto = A.correttore.valuta(k["operazione"],g["testo"],k["valori"]["algebra"]["AB".index(m)])
    n,eos = g["token_generati"],g["eos"]
    ids = g["token_ids"][:n]
    grammi = Counter(tuple(ids[i:i+8]) for i in range(n-7))
    finestre = max(n-7,0)
    extra = finestre-len(grammi)
    stato = "troncata" if not eos else ("EOS immediato" if not n else voto["esito"])
    return dict(voto=voto,corretto=voto["esito"]=="corretto",con_eos=eos and voto["esito"]=="corretto",
                stato=stato,eos=eos,passi=g["passi"],senza_eos=n,ripetizioni=extra,finestre=finestre,
                frazione=extra/finestre if finestre else None,inizio=g["testo"][:150],coda=g["testo"][-220:])


def divergenza(a,b):
    for j,(x,y) in enumerate(zip(a,b)):
        if x!=y:
            return [j+1,x,y]
    if len(a)!=len(b):
        j=min(len(a),len(b))
        return [j+1,a[j] if j<len(a) else None,b[j] if j<len(b) else None]


def tabelle(record,visibili,chiavi):
    sol = {n:{m:soluzione(x["testi"]["algebra"+m],chiavi[n],m) for m in "AB"} for n,x in visibili.items()}
    aa,bb,rif,zero,token = [],[],[],{},{}
    for r in record:
        a,g = r["richiesta"],r["g"]
        if a["uso"]=="replica":
            continue
        n,m,c,v = (a[k] for k in ("nome","membro","contesto","blocco"))
        k = chiavi[n]
        ident = dict(ordine=a["ordine"],nome=n,membro=m,contesto=c,blocco=v,assetto=a["assetto"])
        if v in ("T","VT"):
            b = deriva(g,sol[n][m],sol[n][c],k["tipo"])
            bb.append(dict(ident,caso=m+c,**b))
        elif v=="rif":
            rif.append(dict(ident,**esito(g,k,m)))
        else:
            (zero if a["politica"]=="zero" else token)[a["ordine"]] = (ident,g)
    esigi(len(bb)==32 and len(rif)==8 and len(zero)==32 and (not token or token.keys()==zero.keys()),"tabelle")
    for j,(ident,g) in zero.items():
        n,m = ident["nome"],ident["membro"]
        z = esito(g,chiavi[n],m)
        r = dict(ident,zero=z)
        if token:
            altro,h = token[j]
            esigi(altro==ident,"coppia")
            y = esito(h,chiavi[n],m)
            r.update(token=y,divergenza=divergenza(g["token_ids"],h["token_ids"]),
                     delta=int(y["corretto"])-int(z["corretto"]),delta_eos=int(y["con_eos"])-int(z["con_eos"]))
        aa.append(r)
    return dict(confronti=aa,derivazioni=bb,riferimento=rif,
                soluzioni=[dict(nome=n,membro=m,**stringhe(s)) for n,z in sol.items() for m,s in z.items()])
