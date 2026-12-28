"""Sole figure di sviluppo. La selezione non riceve risposte di modelli."""
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
from itertools import groupby
import math
from pathlib import Path

from PIL import Image
import numpy as np

import prevenzione_riserve as R
import memoria_dati as D
from prevenzione_riserve import C, G, P, esigi, leggi, leggi_json, scrivi
from limite_vl import prevenzione as V

CONFIG = Path("config/matrice_sviluppo.json")
PROTOCOLLO = leggi_json(CONFIG)
SEME = PROTOCOLLO["seme"]
TIPI = ("apertura","pendenza")
SENSIBILE = {"apertura":dict(somma=True,prodotto=True), "pendenza":dict(somma=True,prodotto=False)}


def firma(*args):
    return C.impronta([SEME,*args])


def valore(i,t):
    return i.a if t == "apertura" else i.m


def repertori(root):
    D.verifica(root,33486,"geometrie.jsonl","calendario.jsonl")
    d = root/"33486"
    rows = leggi(d/"geometrie.jsonl")
    cal = leggi(d/"calendario.jsonl")
    indice = {r["geometria"]:G.da_specifica(r["specifica"]) for r in rows}
    esigi(len(indice) == len(rows) and len({r["g"] for r in cal}) == len(cal) == 4096
          and all(G.digest_geometria(i) == k for k,i in indice.items()), "calendario")
    freq = {t:Counter(valore(indice[r["g"]],t) for r in cal) for t in TIPI}
    for t, vals in zip(TIPI,((Q(1,4),Q(1,2),1,2),(Q(1,2),1,2,3))):
        esigi(set(freq[t]) == {s*v for v in vals for s in (-1,1)}, "repertorio")
    return freq


def esclusioni(root, originali):
    files = ("chiavi/istanze.jsonl","chiavi/mm.jsonl","chiavi/mm-tecnica.jsonl")
    frozen = D.verifica(root,33485,*files)
    usati = set()
    if originali:
        train,usati,_ = R.storiche()
    else:
        f = root.parent/"recupero-c3-dati-06df33d-33400/chiavi/istanze.jsonl"
        esigi(P.sha256_file(f)==R.ORIGINE["istanze.jsonl"],"33400")
        rows = leggi(f)
        train = [r for r in rows if r["split"]=="train"]
        for _,g in groupby(rows,lambda r:r["famiglia"]):
            C.verifica_famiglia(list(g),usati)
    ris = leggi(root/"33485"/files[0])
    for _,g in groupby(ris,lambda r:r["famiglia"]):
        C.verifica_famiglia(list(g),usati)
    if originali:
        esigi(C.impronta(sorted(usati)) == frozen["esclusioni"], "33400 e 33485")
    geos = leggi(root/"33486/geometrie.jsonl")
    esigi(train == geos[:1024], "sovrapposizione nota")
    for r in geos[1024:]:
        C.verifica_famiglia([r],usati)
    D.verifica(root,33487,"metadati.jsonl")
    for f in files[1:]:
        usati.update("png/"+r["sha256"] for r in leggi(root/"33485"/f))
    usati.update("png/"+r["png"] for r in leggi(root/"33487/metadati.jsonl"))
    usati.update("png/"+h for k,h in frozen["file"].items() if k.endswith(".png"))
    return usati


def gold(i):
    esigi(i.a and i.m and not G.problemi_matematici(i), "dominio")
    # risolvi interpola gli scarti in 0, ±1. Secondo riscontro sui valori di Viète.
    v = V.risolvi(i)
    for op,q in zip(G.ALGEBRICI,(2*i.h+i.m/i.a, i.h*i.h+(i.k-i.c)/i.a)):
        esigi(v[op] == G.gold(i,op) == str(q), op)
    return {op:v[op] for op in G.ALGEBRICI}


def coppia(a,b,t,freq,sensibile):
    C.verifica_coppia(a,b,t)
    altro = TIPI[1-TIPI.index(t)]
    esigi(a.stile == b.stile and a.c == b.c and valore(a,t) in freq[t] and valore(b,t) not in freq[t]
          and valore(a,altro) == valore(b,altro) in freq[altro], "controllo di ruolo")
    g,h = gold(a),gold(b)
    esigi(all(G.domanda(a,o) == G.domanda(b,o) for o in G.ALGEBRICI)
          and {o:g[o]!=h[o] for o in g} == sensibile == SENSIBILE[t], "sensibilità")


def misure(i,t):
    p,q = (i.V,i.P) if t == "apertura" else (i.A,i.B)
    dx,dy = (abs(u-v) for u,v in zip(p,q))
    den = dx**2 if t == "apertura" else dx
    v = valore(i,t)
    return dict(valore=str(v),segno=int(v>0),dx=dx,dy=dy,dist2=dx*dx+dy*dy,
                prima=den,dopo=v.denominator,mcd=math.gcd(den,dy),finestra=G.finestra(i),
                **i.stile,**{f"cifre_{o}":len(G.gold(i,o)) for o in G.ALGEBRICI})


def candidati(t,split,limite,freq,usati,scarti):
    for n in range(limite):
        key = f"matrice/{SEME}/{split}/{t}/{n}"
        a = G.campiona(key,True if t == "pendenza" else None)
        if not a:
            scarti["campionamento"] += 1
            continue
        if err := G.problemi_matematici(a):
            scarti["base "+err[0]] += 1
            continue
        if (t == "apertura" and a.k == a.c) or C.indici(a)&usati:
            scarti["invariante o esclusa"] += 1
            continue
        for y in G.nuovi_valori(a,t):
            b = G.controfattuale(a,t,y)
            if not b.a or not b.m or valore(b,t) in freq[t]:
                scarti["degenere o presente"] += 1
                continue
            if err := G.problemi_matematici(b):
                scarti["variante "+err[0]] += 1
                continue
            keys = C.indici(a)|C.indici(b)
            if keys & usati:
                scarti["parentela esterna"] += 1
                continue
            u,v = valore(a,t),valore(b,t)
            fascia = "interno" if abs(v) <= max(freq[t]) else "esterno"
            dy = abs(a.punti()[G.RUOLO_SPOSTATO[t]][1]-y)
            termini = (v,u,v>0,u>0,v*u>0,fascia,dy,a.stile["font_family"])
            delta = abs(misure(a,t)["dy"]-misure(b,t)["dy"])
            yield firma(key,y), (key,y,a,b,keys,termini,delta)


def seleziona(t,split,limite,quota,freq,usati):
    scarti, conta, scelti = Counter(), Counter(), []
    pool = dict(candidati(t,split,limite,freq,usati,scarti))
    tot = len(pool)
    fallite = set()
    def costo(h):
        *_, termini, delta = pool[h]
        return sum(w*conta[j,x] for j,(w,x) in enumerate(zip((8,4,2,2,1,1,1,1),termini)))+delta/4,h
    tentativi = 0
    while pool and len(scelti)<quota and tentativi<PROTOCOLLO["massimo_coppie_da_disegnare_per_tipo"]:
        h = min(pool,key=costo)
        key,y,a,b,keys,termini,_ = pool.pop(h)
        if key in fallite or keys & usati:
            scarti["base già scartata o parentela interna"] += 1
            continue
        tentativi += 1
        coppia(a,b,t,freq,SENSIBILE[t])
        png = []
        for i in (a,b):
            err,raw = R.D.disegna(i)
            if err:
                scarti[("base " if not png else "variante ")+err] += 1
                if not png:
                    fallite.add(key)
                break
            png.append(raw)
        if len(png)!=2:
            continue
        hashes = {"png/"+sha256(p).hexdigest() for p in png}
        if len(hashes)!=2 or hashes & usati:
            scarti["collisione raster"] += 1
            continue
        usati.update(keys|hashes)
        conta.update(enumerate(termini))
        scelti.append((key,y,a,b,png))
        if len(scelti)%8 == 0:
            print(t,len(scelti),tentativi,flush=True)
    return scelti,dict(basi=limite,candidate=tot,restanti=len(pool),tentativi=tentativi,
                       valide=len(scelti),scarti=scarti)


def posizione(t,j,split):
    return (j+int(firma(split,t,"fase")[:8],16))%2


def record(i,t,ident,h):
    ruolo = G.RUOLO_SPOSTATO[t]
    vis = dict(id=ident,png=h,dimensioni=[i.stile["width"],i.stile["height"]],
               ordinata=f"What is the y-coordinate of point {i.lettera(ruolo)}?",estrazione=V.LETTURA,
               **{o:G.domanda(i,o) for o in G.ALGEBRICI})
    k = dict(id=ident,gold=gold(i),ordinata=str(i.punti()[ruolo][1]),fatti=G.premesse(i))
    return vis,k


def prepara(root,out,split="sviluppo",originali=True):
    freq = repertori(root)
    usati = esclusioni(root,originali)
    tecnica = split == "tecnica"
    if not tecnica:
        for t,n,y in PROTOCOLLO["prova_mac"]+PROTOCOLLO["sonda_preliminare"]:
            a = G.campiona(f"matrice/{SEME}/tecnica/{t}/{n}",True if t=="pendenza" else None)
            for x in (a,G.controfattuale(a,t,y)):
                usati.update(C.indici(x))
    prima = set(usati)
    piena,ridotta,testo = PROTOCOLLO["quote_per_tipo"]
    scelta,stat = {},{}
    for t in TIPI:
        limite = PROTOCOLLO["tecnica" if tecnica else "candidati"][t]
        scelta[t],stat[t] = seleziona(t,split,limite,2 if tecnica else piena,freq,usati)
    n = min(map(len,scelta.values()))//2*2
    stato = "tecnica" if tecnica else "pieno" if n==piena else "parziale" if n>=ridotta else "fattibilità"
    (out/"png").mkdir(parents=True)
    fam,vis,chiavi,spec,meta = [],[],[],[],[]
    for t in TIPI:
        for j,(key,y,a,b,png) in enumerate(scelta[t][:n]):
            f = firma(split,"famiglia",key)[:24]
            ids = [firma(f,p)[:24] for p in range(2)]
            fam.append(dict(famiglia=f,ids=ids,tipo=t,ridotto=j<ridotta,testo=j<testo))
            for z,(i,raw) in enumerate(zip((a,b),png)):
                h = sha256(raw).hexdigest()
                with (out/"png"/(h+".png")).open("xb") as file:
                    file.write(raw)
                ident = ids[z^posizione(t,j,split)]
                v,k = record(i,t,ident,h)
                vis.append(v)
                chiavi.append(k)
                spec.append(dict(id=ident,specifica=G.specifica(i)))
                meta.append(dict(id=ident,chiave=key,y=y,indice=j,presente=z==0,
                                 **misure(i,t)))
    for nome,rows in (("famiglie",fam),("visibili",vis),("chiavi",chiavi),("specifiche",spec),("metadati",meta)):
        scrivi(out/(nome+".jsonl"),sorted(rows,key=lambda x:firma("ordine",x.get("id",x.get("famiglia")))))
    P.write_new_json(out/"esclusioni.json",sorted(prima))
    P.write_new_json(out/"future.json",sorted(usati))
    P.write_new_json(out/"resa.json",dict(stato=stato,per_tipo=n,split=split,stat=stat,
        repertori={t:{str(k):v for k,v in sorted(c.items())} for t,c in freq.items()},
        font="DejaVu Sans e Serif, Agg. Sintesi del progetto, SCHEDA_PILOTA_1 §§6,16",
        protocollo=P.sha256_file(CONFIG),copertura="storiche" if originali else "parziale Mac"))
    return rileggi(out)


def mappa(out,nome):
    rows = leggi(out/(nome+".jsonl"))
    d = {r["id"]:r for r in rows}
    esigi(len(rows)==len(d),"duplicato")
    return d


def rileggi(out):
    info = leggi_json(out/"resa.json")
    freq = {t:{Q(k) for k in v} for t,v in info["repertori"].items()}
    usati = set(leggi_json(out/"esclusioni.json"))
    vis,keys,spec,meta = [mappa(out,n) for n in ("visibili","chiavi","specifiche","metadati")]
    fam = leggi(out/"famiglie.jsonl")
    n = info["per_tipo"]
    esigi(len(fam)==len({r["famiglia"] for r in fam})==2*n and len(vis)==4*n and
          vis.keys()==keys.keys()==spec.keys()==meta.keys() and
          sorted(i for r in fam for i in r["ids"])==sorted(vis),"copertura")
    for t in TIPI:
        esigi(sorted(meta[r["ids"][0]]["indice"] for r in fam if r["tipo"]==t)==list(range(n)),t)
    for r in fam:
        t = r["tipo"]
        i,j = r["ids"]
        m = meta[i]
        k = m["indice"]
        esigi(r["ridotto"] == (k<16) and r["testo"] == (k<4) and m["presente"] != meta[j]["presente"]
              and m["presente"] == (posizione(t,k,info["split"])==0), "ordine")
        a,b = [G.da_specifica(spec[x]["specifica"]) for x in ((i,j) if m["presente"] else (j,i))]
        base = G.campiona(m["chiave"],True if t=="pendenza" else None)
        esigi(G.specifica(a)==G.specifica(base) and G.specifica(b)==G.specifica(G.controfattuale(a,t,m["y"])), "origine")
        coppia(a,b,t,freq,SENSIBILE[t])
        nuovi = set()
        for id_ in (i,j):
            x = G.da_specifica(spec[id_]["specifica"])
            h = vis[id_]["png"]
            f = out/"png"/(h+".png")
            esigi(P.sha256_file(f)==h and (vis[id_],keys[id_])==record(x,t,id_,h),"PNG o gold")
            im,layout = G.rendi(x)
            with Image.open(f) as salvata:
                px = np.asarray(salvata.convert("RGB"))
            err,det = R.D.pilota.verifica_figura(x,px,layout)
            esigi(np.array_equal(px,np.asarray(im)) and not err and det["gold_dal_disegno"]==keys[id_]["gold"],"layout")
            markers = C.indici(x)|{"png/"+h}
            esigi(not markers & usati and "png/"+h not in nuovi, "parentela")
            nuovi.update(markers)
        usati.update(nuovi)
    esigi(usati <= set(leggi_json(out/"future.json")), "esclusioni future")
    return info
