"""Solo CPU. L'associazione delle chiavi è distinta dalla costruzione delle richieste."""
from collections import Counter

import finale_piano as L
from finale_piano import B,C,G,V,esigi,indicizza,leggi
from finale_voto import grafico


def esposizione(x,t):
    m = B.A.misure(x,t)
    a,b,c = x.differenza()
    return dict(grafico=G.digest_geometria(x),polinomio=(str(b/a),str(c/a)),somma=str(-b/a),
                prodotto=str(c/a),coefficiente=m["valore"],rapporto=m["rapporto"],
                scala=(m["valore"],abs(m["dx"]),abs(m["dy"]),abs(m["grezzo"])))


def riferimenti(b,d,dati,pan,tab):
    alg = indicizza(leggi(b/"chiavi/algebra.jsonl"),tab)
    esigi(alg==indicizza(leggi(d/"chiavi.jsonl")),"chiavi sviluppo")
    altri = indicizza(leggi(b/"chiavi/altri.jsonl"))
    testi = indicizza(leggi(b/"chiavi/testo.jsonl")+leggi(b/"chiavi/supplemento.jsonl"))
    esigi(len(testi)==96 and len(altri)==56 and Counter(Counter(x["famiglia"] for x in altri.values()).values())
          =={2:28} and len(alg.keys()|altri.keys()|testi.keys())==280,"popolazioni")
    train = [G.da_specifica(g["specifiche"][0]) for g in leggi(d/"geometrie.jsonl")]
    esigi(len(train)==1024,"geometrie")
    visti = {}
    for tipo in ("apertura","pendenza"):
        for x in train:
            for k,v in esposizione(x,tipo).items():
                visti.setdefault((tipo,k),set()).add(v)
    info = {}
    for i,(g,x) in tab.items():
        a = alg[i]
        t = g["tipo"]
        coeff = x.a if t=="apertura" else x.m
        ruolo = "parabola" if t=="apertura" else next(k for k in ("retta_1","retta_2")
                        if x.lettera(k)==dati["ordinata",i]["domanda"].split()[-1].strip("?"))
        esigi(a["famiglia"]==g["famiglia"] and a["fatti"]==G.premesse(x) and a["coefficiente"]==str(coeff)
              and dati["ordinata",i]["domanda"]==f"What is the y-coordinate of point {x.lettera(ruolo)}?"
              and a["ordinata"]==str(x.punti()[ruolo][1]) and a["misure"]==B.A.misure(x,t)
              and a["gold"]=={k:str(G.gold(x,k)) for k in ("somma","prodotto")},"chiavi "+i)
        if ("calcolo",i) in dati:
            m = a["misure"]
            fine = "a = dy/(dx)^2." if t=="apertura" else "m = dy/dx."
            esigi(dati["calcolo",i]["domanda"]==f"Given dy = {m['dy']} and dx = {m['dx']}, compute "+fine,"calcolo")
        es = esposizione(x,t)
        info[i] = dict(famiglia=g["famiglia"],tipo=t,parte=g["parte"],abbinamento=g["abbinamento"],
                       modulo=g["misure"]["modulo"],nuovo=a["nuovo"],misure=es,
                       visto={k:v in visti[t,k] for k,v in es.items()})
    for i,j in pan["F64"]:
        esigi(alg[i]["nuovo"]!=alg[j]["nuovo"] and alg[i]["gold"]["somma"]!=alg[j]["gold"]["somma"] and
              (alg[i]["gold"]["prodotto"]!=alg[j]["gold"]["prodotto"])==(info[i]["tipo"]=="apertura"),
              "coppia")
    esigi(Counter(sum(info[i]["visto"]["polinomio"] for i in g) for g in pan["F64"])=={0:20,1:29,2:15}
          and all(info[i]["visto"]["somma"] for g in pan["D8"] for i in g),"trasferimento")
    out = {}
    for (k,i),r in dati.items():
        if i not in alg:
            x = (testi if i in testi else altri)[i]
            esigi(x["compito"]==r["compito"] and x["domanda"]==r["domanda"] and
                  (x["png"]==r["png"] or k in ("neutra","estranea")),"chiave testo o altro")
            if i in testi:
                B.identita(x)
            out[k,i] = x
            continue
        a = alg[i]
        ref = dict(id=i,compito=r["compito"],famiglia=a["famiglia"],domanda=r["domanda"],reasoning_content="")
        if k in ("ordinata","estrazione"):
            ref.update(risposta=a["ordinata"] if k=="ordinata" else a["fatti"])
        elif k=="calcolo":
            ref.update(risposta=B.box(a["coefficiente"]))
        else:
            op = "prodotto" if k=="prodotto" else "somma"
            g,x = tab[i]
            h = dati["somma",i]["png"]
            spec = g["specifiche"][g["png"].index(h)]
            base = dict(specifiche=[spec],famiglia=C.famiglia([x]),png=[h])
            y, = [z for j in (0,1) for z in B.algebra(base,j,1)
                  if z["compito"]==r["compito"] and z["meta"]["op"]==op]
            esigi(y["risposta"]==B.box(a["gold"][op]),"target v2")
            ref.update(op=op,risposta=y["risposta"],reasoning_content=y["reasoning_content"],riferimento=a["fatti"])
            if k in L.PUNTI:
                ref.update(premessa=r["domanda"].splitlines()[0])
            if k=="distrattore":
                ref.update(donatore=alg[pan["donatori"][i]]["gold"][op])
        out[k,i] = ref
    return out,info


def verifica_derivazioni(piano):
    n = 0
    for lotto in leggi(piano):
        for r in lotto:
            if r["compito"] not in ("algebra/figura","algebra/premesse"):
                continue
            t = r["reasoning_content"]
            prem = r["domanda"].splitlines()[0] if r["compito"]=="algebra/premesse" else None
            op = r["meta"]["op"]
            z = grafico(t,prem or t.splitlines()[0],op,r["risposta"][7:-1],prem)
            esigi(all(z["stadi"].get(k)=="esatto" for k in ("polinomio","discriminante","viete_"+op,
                  "implica_"+op,"conclusione","a","m")) and "errato" not in z["coerenza"].values(),
                  f"traccia {r['id']} {z}")
            n += 1
    esigi(n==4096,"derivazioni")
    return n
