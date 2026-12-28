"""Sole figure di sviluppo. La selezione non riceve risposte di modelli."""
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
from itertools import groupby
import math
import io
from pathlib import Path

from PIL import Image
import numpy as np

import prevenzione_riserve as R
import memoria_dati as D
from prevenzione_riserve import C, G, P, esigi, leggi, leggi_json, scrivi
from limite_vl import prevenzione as V

CONFIG = Path("config/matrice_sviluppo.json")
PROTOCOLLO = leggi_json(CONFIG)
ESTENSIONE = Path("config/matrice_estensione.json")
PIANO = leggi_json(ESTENSIONE)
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


def varieta(a,b,t,freq,y):
    u,v = valore(a,t),valore(b,t)
    fascia = "interno" if abs(v) <= max(freq[t]) else "esterno"
    dy = abs(a.punti()[G.RUOLO_SPOSTATO[t]][1]-y)
    return (v,u,v>0,u>0,v*u>0,fascia,dy,a.stile["font_family"])


def candidati(t,split,limite,freq,usati,scarti,inizio=0):
    for n in range(inizio,limite):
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
            termini = varieta(a,b,t,freq,y)
            delta = abs(misure(a,t)["dy"]-misure(b,t)["dy"])
            yield firma(key,y), (key,y,a,b,keys,termini,delta)


def preferenze(a,b):
    return (a.somma().denominator!=b.somma().denominator,
            (a.m.denominator==1)!=(b.m.denominator==1))


def contatori(t,freq,precedenti):
    conta = Counter()
    for _,y,a,b,_ in precedenti:
        conta.update(enumerate(varieta(a,b,t,freq,y)))
    return conta


def seleziona(t,split,limite,quota,freq,usati,*,inizio=0,precedenti=(),massimo=None):
    scarti, conta, scelti = Counter(), contatori(t,freq,precedenti), []
    pool = dict(candidati(t,split,limite,freq,usati,scarti,inizio))
    tot = len(pool)
    iniziali = scarti.copy()
    scarti.clear()
    if massimo is None:
        massimo = PROTOCOLLO["massimo_coppie_da_disegnare_per_tipo"]
    spareggi = {h:(*preferenze(a,b),h) if inizio else (h,) for h,(_,_,a,b,*_) in pool.items()}
    fallite = set()
    def costo(h):
        *_, termini, delta = pool[h]
        punti = sum(w*conta[j,x] for j,(w,x) in enumerate(zip((8,4,2,2,1,1,1,1),termini)))+delta/4
        return punti,spareggi[h]
    tentativi = 0
    while pool and len(scelti)<quota and tentativi<massimo:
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
    basi = {k:v for k,v in iniziali.items() if k.startswith("base ") or k in ("campionamento","invariante o esclusa")}
    varianti = {k:v for k,v in iniziali.items() if k not in basi}
    saltate = scarti["base già scartata o parentela interna"]
    esigi(tot==tentativi+saltate+len(pool) and sum(scarti.values())-saltate+len(scelti)==tentativi,"resa")
    return scelti,dict(basi=limite-inizio,candidate=tot,restanti=len(pool),tentativi=tentativi,
                       valide=len(scelti),scarti=iniziali+scarti,inizio=inizio,fine_esclusa=limite,
                       ordinate=tot+sum(varianti.values()),scarti_basi=basi,scarti_ordinate=varianti,
                       scarti_selezione=scarti,arresto="quota" if len(scelti)==quota else
                       "limite disegni" if pool else "esaurimento")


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
    return pubblica(out,split,scelta,stat,freq,prima,usati,originali)


def quota(a,b):
    piena,ridotta,_ = PROTOCOLLO["quote_per_tipo"]
    n = min(a,b,piena)//2*2
    return n,"pieno" if n==piena else "parziale" if n>=ridotta else "fattibilità"


def identita(split,key):
    f = firma(split,"famiglia",key)[:24]
    return f,[firma(f,p)[:24] for p in range(2)]


def sequenza(scelta,split):
    for t in TIPI:
        for j,(key,y,a,b,png) in enumerate(scelta[t]):
            f,ids = identita(split,key)
            membri = []
            for z,(i,raw) in enumerate(zip((a,b),png,strict=True)):
                h = sha256(raw).hexdigest()
                membri.append(dict(id=ids[z^posizione(t,j,split)],presente=z==0,
                                    specifica=G.specifica(i),impronte=sorted(C.indici(i)|{"png/"+h}),png=h))
            yield dict(tipo=t,indice=j,chiave=key,y=y,famiglia=f,ids=ids,membri=membri)


def pubblica(out,split,scelta,stat,freq,prima,usati,originali):
    _,ridotta,testo = PROTOCOLLO["quote_per_tipo"]
    n,stato = quota(*(len(scelta[t]) for t in TIPI))
    if split=="tecnica":
        stato = "tecnica"
    (out/"png").mkdir(parents=True)
    scrivi(out/"sequenza.jsonl",list(sequenza(scelta,split)))
    fam,vis,chiavi,spec,meta = [],[],[],[],[]
    for t in TIPI:
        for j,(key,y,a,b,png) in enumerate(scelta[t]):
            if j>=n:
                (out/"fuori").mkdir(exist_ok=True)
                for raw in png:
                    with (out/"fuori"/(sha256(raw).hexdigest()+".png")).open("xb") as file:
                        file.write(raw)
                continue
            f,ids = identita(split,key)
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
            buf = io.BytesIO()
            im.save(buf,format="PNG")
            esigi(buf.getvalue()==f.read_bytes() and list(im.size)==vis[id_]["dimensioni"],"raster")
            esigi(np.array_equal(px,np.asarray(im)) and not err and det["gold_dal_disegno"]==keys[id_]["gold"],"layout")
            markers = C.indici(x)|{"png/"+h}
            esigi(not markers & usati and "png/"+h not in nuovi, "parentela")
            nuovi.update(markers)
        usati.update(nuovi)
    if (out/"sequenza.jsonl").exists():
        scelte = ricostruisci(out,info,freq,meta,vis)
        esigi(quota(*(len(scelte[t]) for t in TIPI))[0]==n,"quota")
        unione(leggi_json(out/"esclusioni.json"),leggi(out/"sequenza.jsonl"),leggi_json(out/"future.json"))
    else:
        esigi(usati <= set(leggi_json(out/"future.json")), "esclusioni future")
    return info


def unione(iniziali,seq,future):
    usati = set(iniziali)
    esigi(iniziali==sorted(usati),"esclusioni iniziali")
    for r in seq:
        indici = {k for m in r["membri"] for k in m["impronte"]}
        esigi(not usati & indici,"parentela esterna")
        usati.update(indici)
    esigi(sorted(usati)==future,"unione esatta delle impronte")


def ricostruisci(out,info,freq,meta,vis):
    """Controlla anche le ammissioni fuori taglio, senza ripetere la ricerca."""
    split,n = info["split"],info["per_tipo"]
    seq = leggi(out/"sequenza.jsonl")
    scelte = {t:[] for t in TIPI}
    fam = {r["famiglia"]:r for r in leggi(out/"famiglie.jsonl")}
    for r in seq:
        t,j,key,y = (r[k] for k in ("tipo","indice","chiave","y"))
        a = G.campiona(key,True if t=="pendenza" else None)
        esigi(a and y in G.nuovi_valori(a,t),"base o ordinata")
        b = G.controfattuale(a,t,y)
        coppia(a,b,t,freq,SENSIBILE[t])
        png = []
        for z,(x,m) in enumerate(zip((a,b),r["membri"],strict=True)):
            h,i = m["png"],m["id"]
            esigi(h.isalnum() and len(h)==64,"digest PNG")
            raw = (out/("png" if j<n else "fuori")/(h+".png")).read_bytes()
            if j<n:
                esigi(fam.get(r["famiglia"])==dict(famiglia=r["famiglia"],ids=r["ids"],tipo=t,
                      ridotto=j<16,testo=j<4) and vis[i]["png"]==h and
                      meta[i]==dict(id=i,chiave=key,y=y,indice=j,presente=z==0,**misure(x,t)), "metadati")
            else:
                esigi(R.D.disegna(x)==("",raw),"raster fuori taglio")
            png.append(raw)
        scelte[t].append((key,y,a,b,png))
    esigi(list(sequenza(scelte,split))==seq,"ordine, specifiche o impronte")
    return scelte


def autentica(root):
    esigi(P.sha256_file(CONFIG)==PIANO["protocollo"] and SEME==PIANO["seme"]==20261228
          and PIANO["split"]=="sviluppo" and PIANO["pendenza"]==
          dict(inizio=PROTOCOLLO["candidati"]["pendenza"],fine_esclusa=72000,massimo_disegni=1800,quota=21),
          "protocollo")
    for nome,digest in PIANO["renderer"].items():
        esigi(P.sha256_file(Path(nome))==digest,nome)
    for j,digest in PIANO["indici"].items():
        d = root/j
        esigi(P.sha256_file(d/"indice.json")==digest,"indice "+j)
        idx = leggi_json(d/"indice.json")
        esigi(idx["job"]==j and idx["ok"] and idx["piano"]==PIANO["protocollo"] and
              idx["sha"]=="6090a1735319687e48ce98efe23ccf3c561aedb0","origine "+j)
        for nome,x in idx["files"].items():
            f = d/nome
            esigi(not f.is_symlink() and f.stat().st_size==x["bytes"] and
                  P.sha256_file(f)==x["sha256"],nome)


def prefisso(old,nuovo):
    for nome in ("famiglie","visibili","chiavi","specifiche","metadati"):
        k = "famiglia" if nome=="famiglie" else "id"
        orig = leggi(old/(nome+".jsonl"))
        ids = {x[k] for x in orig}
        esigi([x for x in leggi(nuovo/(nome+".jsonl")) if x[k] in ids]==orig,"prefisso "+nome)
    for x in leggi(old/"visibili.jsonl"):
        file = "png/"+x["png"]+".png"
        esigi((old/file).read_bytes()==(nuovo/file).read_bytes(),"PNG storico")


def recupero(old,d,freq):
    info,ref = rileggi(d),leggi_json(old/"resa.json")
    esigi(info["per_tipo"]==10 and info["split"]=="sviluppo" and info["repertori"]==ref["repertori"]==
          {t:{str(k):v for k,v in c.items()} for t,c in freq.items()},"repertori")
    for t,attesi in zip(TIPI,((32,336),(11,203))):
        x = info["stat"][t]
        esigi((x["valide"],x["tentativi"])==attesi and all(x[k]==v for k,v in ref["stat"][t].items()),t)
    prefisso(old,d)
    seq = leggi(d/"sequenza.jsonl")
    esigi(Counter(r["tipo"] for r in seq)==dict(apertura=32,pendenza=11),"43 famiglie")
    iniziali = leggi_json(old/"esclusioni.json")
    esigi(iniziali==leggi_json(d/"esclusioni.json"),"partenza")
    unione(iniziali,seq,leggi_json(old/"future.json"))
    extra = {k for r in seq if r["indice"]>=10 for m in r["membri"] for k in m["impronte"]}
    esigi(Counter(k.split("/")[0] for k in extra)==dict(png=46,g=46,p=46,a=24,m=45),"207 impronte")
    return seq


def verifica_estensione(root,out):
    old = root/"33634/pannello"
    freq = repertori(root)
    prima = recupero(old,out/"recupero",freq)
    d = out/"pannello"
    info = rileggi(d)
    prefisso(old,d)
    seq = leggi(d/"sequenza.jsonl")
    ref = leggi_json(out/"recupero/resa.json")
    stat = info["stat"]["estensione"]
    esigi(seq[:43]==prima and info["split"]==ref["split"] and info["repertori"]==ref["repertori"]
          and all(info["stat"][t]==ref["stat"][t] for t in TIPI)
          and info["stato"]==quota(32,11+len(seq)-43)[1] and len(seq)-43==stat["valide"]<=21
          and stat["tentativi"]<=1800 and stat["basi"]==60000 and
          (stat["valide"]==21 or not stat["restanti"] or stat["tentativi"]==1800),"estensione")
    esigi(leggi_json(d/"esclusioni.json")==leggi_json(old/"esclusioni.json"),"partenza")
    unione(leggi_json(old/"future.json"),seq[43:],leggi_json(d/"future.json"))
    for j,r in enumerate(seq):
        t = r["tipo"]
        lo,hi = (0,PROTOCOLLO["candidati"][t]) if j<43 else (12000,72000)
        n = int(r["chiave"].split("/")[-1])
        esigi(r["chiave"]==f"matrice/{SEME}/sviluppo/{t}/{n}" and lo<=n<hi and
              (j<43 or t=="pendenza"),"intervallo")
    return info


def completa(root,out):
    """Un solo recupero, poi un solo blocco di nuove pendenze."""
    autentica(root)
    old = root/"33634/pannello"
    freq = repertori(root)
    iniziali = set(leggi_json(old/"esclusioni.json"))
    usati = iniziali.copy()
    split = PIANO["split"]
    scelta,stat = {},{}
    for t in TIPI:
        scelta[t],stat[t] = seleziona(t,split,PROTOCOLLO["candidati"][t],32,freq,usati)
    pubblica(out/"recupero",split,scelta,stat,freq,iniziali,usati,True)
    recupero(old,out/"recupero",freq)
    print("Recupero verificato, 43 famiglie, 20 pubblicate, 207 impronte aggiuntive",flush=True)
    t = "pendenza"
    p = PIANO[t]
    usati = set(leggi_json(old/"future.json"))
    nuove,stat["estensione"] = seleziona(t,split,p["fine_esclusa"],p["quota"],freq,usati,
        inizio=p["inizio"],precedenti=scelta[t],massimo=p["massimo_disegni"])
    scelta[t].extend(nuove)
    pubblica(out/"pannello",split,scelta,stat,freq,iniziali,usati,True)
    return verifica_estensione(root,out)
