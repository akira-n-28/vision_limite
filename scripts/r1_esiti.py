"""Voto CPU e contrasti appaiati. I campi diagnostici non entrano mai nei voti."""
from collections import Counter
from fractions import Fraction
import re

import numpy as np

import finale_chiavi as C
import finale_voto as V
from r1_piano import CFG, CELLE, VIE, VISTE, A, E, L, esigi, impronta, leggi, file


def riferimenti(b,d,src):
    dati,pan = src["dati"],src["pan"]
    refs,info = C.riferimenti(b,d,dati,pan,src["tab"])
    esigi(impronta(info)==A.STORICO["trasferimento"],"chiavi storiche")
    for r in src["usi"]:
        k,i = r["condizione"],r["id"]
        if k in VISTE:
            t = refs["puro",i]
            esigi(t["png"] is None and t["domanda"]==r["domanda"] and t["compito"]==r["compito"]
                  and t["compito"].startswith("testo/") and i not in pan["T16"],"chiave del puro")
            refs[k,i] = t
    mappa = {}
    for r in src["usi"]:
        i,k = r["id"],r["condizione"]
        f = "testo" if i in pan["T64"] else "supplemento" if i in pan["S32"] else \
            "altri" if k=="altri" else "algebra"
        mappa[r["uso"]] = dict(id=i,uso=r["uso"],file=f"33736/chiavi/{f}.jsonl",
                               op=refs[k,i].get("op") if f=="algebra" else None)
    esigi(len(src["refs"])==len(mappa)==504 and {r["uso"]:r for r in src["refs"]}==mappa,"rinvii chiavi")
    testi,figure,coincidenze = set(),set(),[]
    for a in src["coppie"]:
        i = a["id"]
        testi.add(refs["puro",i]["famiglia"])
        gold = valore(refs["puro",i])
        for u in a["membri"]:
            figure.add(info[u]["famiglia"])
            m = info[u]["misure"]
            for op in ("somma","prodotto"):
                if gold==m[op]:
                    coincidenze.append((i[:8],op,gold))
    esigi(len(testi)==len(figure)==48 and coincidenze==[("ea5db0d7","prodotto","22")],
          "famiglie o coincidenze "+str((len(testi),len(figure),coincidenze)))
    return refs,info


def valore(ref):
    return str(L.K.razionale(ref["risposta"][7:-1]))


def indizi(o):
    t = o["testo"]
    doppio = bool(re.match(r"^\s*<think>\s*<think>",t) and t.count("<think>")==2 and t.count("</think>")==1)
    suffisso = None
    if doppio and o["eos"]:
        s = t.split("</think>")[1]
        if not V.TAG.search(s):
            try:
                suffisso = str(V.riquadro(s)[0])
            except (ValueError,ZeroDivisionError):
                pass
    fuori = o.get("esterno","")
    calcoli = [l for l in t.splitlines() if re.search(
        r"(?i)\b(?:sum|product)\s*(?:of (?:the )?(?:roots|x-coordinates)[^=\n]{0,80})?=",l)]
    figura = bool(re.search(r"(?i)parabola|vertex|intersection|subtracting the line|line through",t))
    return dict(doppio=doppio,suffisso=suffisso,vuoto=o["eos"] and o["passi"]==1,
                rapido=o["eos"] and o["passi"]<=4,limite=not o["eos"],
                ambiguo=V.regioni(t)[2],senza_box="\\boxed" not in fuori and bool(re.search(r"\d",fuori)),
                figura=figura,calcoli=calcoli)


def osserva(ordine,records,stati,pol,proc=None,out=None):
    obs = E.letture(ordine,records,stati,pol,proc)
    for o in obs.values():
        o["indizi"] = indizi(o)
    if out:
        L.I.scrivi(out,[dict(fisica=h,**o) for h,o in obs.items()])
    return obs


def equazione(z,op):
    v,s,c = z["valori"],z["stadi"],z["coerenza"]
    p = v.get("polinomio")
    valido = p and Fraction(p[0])!=0
    delta = Fraction(v["delta_polinomio"]) if valido else None
    dominio = ("positivo" if delta>0 else "negativo" if delta<0 else "nullo") if valido else \
              ("assente" if s["polinomio"]=="assente" else "non interpretabile")
    dd = c.get("discriminante","assente" if s["discriminante"]=="assente" else "non interpretabile")
    return dict(equazione=s["polinomio"],dominio=dominio,delta_scritto=dd,
                implica=s.get("implica_"+op,dominio),viete=s["viete_"+op],
                box=c.get("box_da_equazione","non verificabile"),
                contraddizione="errato" in c.values())


def vota(ordine,raw,obs,refs,info,stati,pol,coppie,storici=None):
    esiti = E.ricostruisci(ordine,raw,obs,refs,{},stati,pol)
    don = {(a["id"],f"estranea-{j}"):u for a in coppie for j,u in enumerate(a["membri"])}
    for e in esiti:
        h,k,i = e["fisica"],e["condizione"],e["id"]
        if storici is not None:
            esigi(impronta(e)==impronta(storici[e["uso"]]),"voto storico "+e["uso"])
        o = obs[h]
        z = o["indizi"]
        e.update(indizi=z,storica=storici is not None)
        if k=="altri":
            continue
        gold = valore(refs[k,i])
        box = e["riquadro"] if e["eos"] else None
        e.update(suffisso_esatto=z["suffisso"]==gold,errore_numerico=box is not None and box!=gold)
        if (i,k) in don:
            u = don[i,k]
            m = info[u]["misure"]
            e.update(grafico=u,somma=m["somma"],prodotto=m["prodotto"],
                     coincidenze=[op for op in ("somma","prodotto") if box==m[op]],
                     calcolo_alternativo=z["figura"] and bool(z["calcoli"]))
        if k in ("somma","prodotto"):
            e["polinomi"] = {zona:equazione(v,k) for zona,v in e["diagnosi"].items()}
    return esiti


def riscontro(bat,ix,src,originali,raw,obs,refs,info,stati,pol):
    old = {x["uso"]:x for x in leggi(file(ix,bat/"33766","esiti.jsonl"))}
    esigi(len(old)==8352,"esiti 33766")
    esiti = vota(originali,raw,obs,refs,info,stati,pol,src["coppie"],old)
    for via,atteso in zip(VIE,[(54,2,14),(52,6,10),(51,16,0)],strict=True):
        rows = [e for e in esiti if e["cella"]==via+"-R1"]
        somme = {e["id"]:e["corretto"] for e in rows if e["condizione"]=="somma"}
        punti = [e for e in rows if e["condizione"]=="punti"]
        v = (sum(somme[i] and somme[j] for i,j in src["pan"]["F64"]),
             sum(e["esterno"] for e in punti),sum(e["suffisso_esatto"] and not e["esterno"] for e in punti))
        esigi(v==atteso,f"riscontro {via} {v}")
    return esiti


def indicatori(p,e,f,b,s,t,testo="esterno",figura="corretto"):
    def bit(x,k):
        return int(x[k]) if x is not None else None
    P,E0,E1,B = [bit(x,testo) for x in (p,e,f,b)]
    S0,S1 = bit(s,figura),bit(t,figura)
    def tutti(*args):
        return None if None in args else int(all(args))
    G,S = tutti(E0,E1),tutti(S0,S1)
    valori = [x["riquadro"] if x and x["eos"] else None for x in (e,f)]
    classe = "mancante" if G is None else "illeggibili" if None in valori else \
             "diverse" if valori[0]!=valori[1] else "uguali esatte" if G else "uguali errate"
    return dict(P=P,E0=E0,E1=E1,B=B,S0=S0,S1=S1,G=G,S=S,PG=tutti(P,G),congiunto=tutti(P,G,S),
                grafici=E0+E1 if G is not None else None,classe=classe,
                effetto_E=(E0+E1)/2-P if None not in (G,P) else None,
                effetto_B=B-P if None not in (B,P) else None)


def passaggio(a,b):
    if None in (a,b):
        return "mancante"
    return ("falliti","guadagnati","persi","entrambi")[2*int(a)+int(b)]


def differenza(a,b):
    esigi(len(a)==len(b)>0,"appaiamento")
    return None if None in a or None in b else 100*(sum(b)-sum(a))/len(a)


def confronti(coppie,esiti):
    tab = {(e["cella"],e["condizione"],e["id"]):e for e in esiti}
    esigi(len(tab)==len(esiti),"duplicati")
    cfg = CFG["analisi"]
    rng = np.random.default_rng(cfg["seme"])
    ids = sorted(coppie,key=lambda a:a["procedura"])
    esigi(len(ids)==48 and set(Counter(a["procedura"] for a in ids).values())=={8},"bootstrap")
    ind = (rng.integers(8,size=(cfg["repliche"],6,8))+8*np.arange(6)[None,:,None]).reshape(-1,48)
    usi,contrasti = [],[]
    for via in VIE:
        for voto in ("principale",*E.VOTI):
            criteri = () if voto=="principale" else (voto,voto)
            righe = []
            for a in ids:
                i = a["id"]
                def leggi_stato(c):
                    p,e,f,b = [tab.get((c,k,i)) for k in ("puro",*VISTE)]
                    s,t = [tab.get((c,"somma",u)) for u in a["membri"]]
                    return indicatori(p,e,f,b,s,t,*criteri)
                x,y = leggi_stato(via+"-R1"),leggi_stato(via+"-replay")
                righe.append(dict(a,via=via,voto=voto,storico=x,nuovo=y,
                                  transizioni={k:passaggio(x[k],y[k]) for k in ("P","G","PG","S","congiunto","B")}))
            usi.extend(righe)
            for k in ("P","G","PG","S","congiunto","B","effetto_E","effetto_B"):
                x,y = [[r[z][k] for r in righe] for z in ("storico","nuovo")]
                delta = differenza(x,y)
                d = dict(via=via,voto=voto,misura=k,pp=delta,
                         storico=None if None in x else sum(x),nuovo=None if None in y else sum(y))
                if k in righe[0]["transizioni"]:
                    d["gruppi"] = {s:[r["id"] for r in righe if r["transizioni"][k]==s]
                                   for s in ("guadagnati","persi","entrambi","falliti","mancante")}
                if delta is not None and k in ("G","congiunto"):
                    rep = (np.array(y)-np.array(x))[ind].sum(1)*100/48
                    d.update(ic=np.quantile(rep,[.025,.975],method="linear").tolist(),
                             degenere=bool(np.ptp(rep)==0))
                contrasti.append(d)
    return usi,contrasti
