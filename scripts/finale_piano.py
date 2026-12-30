"""Sviluppo a pesi fissi. Le destinazioni logiche precedono il caricamento delle chiavi."""
from collections import Counter
from hashlib import sha256
from time import perf_counter

from PIL import Image

import continuazioni_intermedia as I
from continuazioni_intermedia import B, C, G, K, P, esigi, indicizza, leggi, leggi_json
from limite_vl import prevenzione as V
from limite_vl.recupero_c3 import impronta

VIE = ("c3","memoria","diretto")
FASI = ("P","R0","R1","R2")
CELLE = tuple(f"{v}-{f}" for v in VIE for f in FASI)
ORIG = "c3-R0"
PURI = (ORIG,)+tuple(c for c in CELLE if c.endswith(("R1","R2")))
NUCLEO = ("somma","ordinata","estrazione","altri","puro")
BREVI = dict(ordinata=64,estrazione=128,altri=128)
PUNTI = ("punti","bianco","coerente","distrattore","differenze")
SECONDE = ("originale","corrente","banca")
NUMERI = dict(somma=1536,ordinata=1536,estrazione=1536,altri=672,puro=672,prodotto=384,
              estranea=192,neutra=192,punti=112,differenze=112,calcolo=112,
              coerente=192,bianco=192,distrattore=192,originale=192,corrente=192,banca=336)


def decoder(c):
    return ORIG if c.endswith(("-P","-R0")) else c


def associa(fam, vis):
    esigi(len(vis)==len({r["png"] for r in vis.values()})==2*len(fam),"biunivocità PNG")
    tab = {}
    for g in fam:
        spec = dict(zip(g["png"],g["specifiche"],strict=True))
        esigi(len(spec)==2 and len(g["ids"])==2 and {vis[i]["png"] for i in g["ids"]}==spec.keys(),
              "associazione ID/PNG")
        for i in g["ids"]:
            v = vis[i]
            x = G.da_specifica(spec[v["png"]])
            esigi(i not in tab and v["senza_figura"]["somma"]==G.premesse(x)+"\n"+v["somma"]
                  and [x.stile["width"],x.stile["height"]]==v["dimensioni"]
                  and all(v[k]==G.domanda(x,k) for k in ("somma","prodotto")), "specifica o membro scambiato")
            tab[i] = (g,x)
    esigi(tab.keys()==vis.keys(), "ID")
    return tab


def normalizza(domanda, q):
    a,*diff,fine = domanda.splitlines()
    testo, _ = V.ingresso(a,q)
    fatti = testo.splitlines()[0]
    x = V.estrai(fatti)
    esigi(fine==q and V.estrai(a)==x and V.estrai(a).lettere==x.lettere,"normalizzazione")
    if diff:
        esigi(diff==[f"{k}: dx = {u[0]-v[0]}, dy = {u[1]-v[1]}"
                     for k,u,v in (("apertura",x.P,x.V),("pendenza",x.B,x.A))],"ordine differenze")
    return "\n".join([fatti,*diff,q])


def ordine(j):
    return [VIE[(k+j)%3]+"-"+FASI[(p+k+j)%4] for p in range(4) for k in range(3)]


def popolazione(b,d,inter):
    def vista(k):
        rows = leggi(b/"sviluppo"/(k+".jsonl"))
        esigi(all(set(r) <= {"id","png","domanda","compito"} for r in rows),"stimoli")
        return indicizza(rows)
    bat = leggi_json(b/"batteria.json")
    fam = sorted(leggi(d/"famiglie.jsonl"),key=lambda g:(g["abbinamento"],g["tipo"],g["parte"]))
    vis = indicizza(leggi(d/"visibili.jsonl"))
    tab = associa(fam,vis)
    esigi(len(fam)==len({g["famiglia"] for g in fam})==64 and
          {(g["tipo"],g["parte"],g["abbinamento"]) for g in fam}==
          {(t,a,j) for t in ("apertura","pendenza") for a in ("train","fuori") for j in range(16)}, "strati")
    pannelli = {k:[sorted(g["ids"]) for g in fam if g["abbinamento"] in js]
                for k,js in dict(F64=range(16),D8=[0,1],P16=[0,1,8,9]).items()}
    for k,n in (("primario","F64"),("diagnostica","D8")):
        esigi(sorted(pannelli[n])==sorted(sorted(x) for x in bat[k]), n)
    f64,d8,p16 = (sum(pannelli[n],[]) for n in ("F64","D8","P16"))
    old = indicizza(leggi(inter/"ingressi.jsonl"))
    t16 = [i for i,x in old.items() if x["condizione"]=="puro"]
    esigi(set(old)==set(d8+t16) and Counter(old[i]["compito"] for i in t16)==
          {"testo/"+t:4 for t in I.TESTI}, "intermedia")
    dati = {}
    def aggiungi(k,i,q,png,t,inizio,originale=None):
        esigi((k,i) not in dati and K.breve(t)==(k in BREVI),"condizione")
        dati[k,i] = dict(id=i,condizione=k,domanda=q,png=png,compito=t,limite=BREVI.get(k,3072),
                         inizio=inizio)
        if originale:
            dati[k,i].update(originale=originale,origine_sha=impronta(originale),derivato_sha=impronta(q))
    for k,t in dict(somma="figura",ordinata="lettura",estrazione="estrazione",prodotto="figura").items():
        rows = vista(k)
        esigi(rows.keys()==vis.keys(),"copertura figure")
        for i in (p16 if k=="prodotto" else f64):
            r,v = rows[i],vis[i]
            esigi((r["png"],r["domanda"])==(v["png"],v[k]),"ingresso figura")
            j = tab[i][0]["abbinamento"]
            aggiungi(k,i,v[k],v["png"],"algebra/"+t,j in ([0] if k=="prodotto" else [0,8]))
    altri = vista("altri")
    esigi(Counter(x["compito"] for x in altri.values())=={"formule/dettaglio":12,"formule/trascrizione":12,
          "tabella/cella":16,"spazio/lato":16},"altri")
    for i,r in sorted(altri.items()):
        aggiungi("altri",i,r["domanda"],r["png"],r["compito"],False)
    dimensioni = {v["png"]:v["dimensioni"] for v in vis.values()}
    for n,k,conteggi in (("T64","testo",dict(sistema=16,quadratica=16,conteggio=32)),
                         ("S32","supplemento",dict(scorte=8,resto=8,urne=16))):
        pure = vista(k)
        est = vista(k+"-interferenza")
        esigi(Counter(x["compito"] for x in pure.values())=={"testo/"+t:v for t,v in conteggi.items()}
              and pure.keys()==est.keys() and len(set(t16)&pure.keys())==(12 if n=="T64" else 4), n)
        pannelli[n] = sorted(pure)
        for i,r in sorted(pure.items()):
            q,t = r["domanda"],r["compito"]
            esigi(r["png"] is None and r==dict(est[i],png=None),"testo indipendente")
            aggiungi("puro",i,q,None,t,i in t16)
            if i in t16:
                h = est[i]["png"]
                primo = i==next(j for j in t16 if old[j]["compito"]==t)
                aggiungi("estranea",i,q,h,t,primo)
                aggiungi("neutra",i,q,dict(bianco=dimensioni[h]),t,primo)
    ds = indicizza(leggi(inter/"distrattori.jsonl"),d8)
    esigi(len({r["donatore"] for r in ds.values()})==16,"donatori")
    cambiati = 0
    for k in PUNTI:
        rows = vista(k)
        esigi(set(rows)==set(d8),"D8")
        for i in d8:
            v,r,a = vis[i],rows[i],ds[i]
            q = v["somma"]
            primo = tab[i][0]["abbinamento"]==0
            j = a["donatore"]
            esigi(a["png"]==vis[j]["png"]!=v["png"] and v["dimensioni"]==vis[j]["dimensioni"]
                  and a["famiglia"]==tab[i][0]["famiglia"]!=tab[j][0]["famiglia"]==a["altra"]
                  and a["domanda"]==v["senza_figura"]["somma"]!=vis[j]["senza_figura"]["somma"]
                  and not a["eccezione_dimensioni"],"distrattore")
            png = dict(coerente=v["png"],bianco=dict(bianco=v["dimensioni"]),distrattore=a["storico"]).get(k)
            esigi(r["png"]==png and (r["domanda"]==a["domanda"] if k!="differenze" else
                  len(r["domanda"].splitlines())==4 and r["domanda"].splitlines()[0]==a["domanda"].splitlines()[0]),
                  "premesse o PNG")
            testo = normalizza(r["domanda"],q)
            aggiungi(k,i,testo,a["png"] if k=="distrattore" else png,"algebra/premesse",primo,r["domanda"])
            if k=="punti":
                cambiati += int(testo!=r["domanda"])
                aggiungi("calcolo",i,v["calcolo"],None,"testo/rapporto",primo)
    esigi(cambiati==8,"ordine punti")
    for i,r in old.items():
        esigi(all(dati[r["condizione"],i][k]==r[k] for k in ("compito","domanda","png")),"sovrapposizione")
    pannelli.update(T16=t16,donatori={i:a["donatore"] for i,a in ds.items()},cambiati=cambiati)
    return dati,pannelli,tab


def logiche(dati,pan):
    rows = []
    def usa(r,dest,origine=None):
        k,i = r["condizione"],r["id"]
        uso = "/".join([dest,k,i]+([origine] if origine else []))
        rows.append(dict(r,uso=uso,dest=dest,origine=origine))
    for (k,i),r in dati.items():
        for dest in PURI if r["png"] is None else CELLE:
            usa(r,dest)
    for pair in pan["D8"]:
        for i in pair:
            r = dati["punti",i]
            spec = dict(id=i,domanda=dati["somma",i]["domanda"],png=None,compito="algebra/premesse",
                        limite=3072,inizio=r["inizio"])
            for c in CELLE:
                usa(dict(spec,condizione="originale"),ORIG,c)
                usa(dict(spec,condizione="corrente"),decoder(c),c)
                if c.endswith("-P"):
                    for dest in PURI:
                        usa(dict(spec,condizione="banca"),dest,c)
    esigi(len({r["uso"] for r in rows})==8352 and Counter(r["condizione"] for r in rows)==NUMERI
          and sum(r["condizione"] in NUCLEO for r in rows)==5952 and
          sum(r["limite"]<3072 for r in rows)==3744, "denominatori")
    return rows


def secondo(g, domanda):
    from soluzione_piano import secondo as simbolico
    t0 = perf_counter()
    testo,sol,errore = simbolico(g,domanda)
    dt = perf_counter()-t0
    if not errore:
        z = K.trasferisci(g["testo"],domanda)
        esigi(z["simbolico"]==sol and [r["via"] for r in z["richieste"]]==["originale","corrente"]
              and all(r["cache"] is None and r["messaggi"]==[dict(role="user",content=testo)]
                      for r in z["richieste"]), "trasferimento")
    return dict(domanda=testo,implicata=sol,astensione=errore,secondi_cpu=dt)


def materializza(rows, estratte):
    esigi(len(estratte)==1536,"estrazioni mancanti")
    out = []
    for r in rows:
        if r["condizione"] not in SECONDE:
            continue
        x = estratte[r["origine"],r["id"]]
        out.append(dict(r,domanda=x["domanda"],astensione=x["astensione"],da=x["fisica"]))
    esigi(len(out)==720 and sum(x["condizione"]=="banca" for x in out)==336,"seconde")
    return out


def immagine(d,png):
    if png is None:
        return None
    if isinstance(png,dict):
        esigi(set(png)=={"bianco"} and len(png["bianco"])==2, "bianco")
        return Image.new("RGB",tuple(png["bianco"]),"white")
    p = d/"png"/(png+".png")
    raw = p.read_bytes()
    esigi(p.resolve()==p.absolute() and sha256(raw).hexdigest()==png,"digest PNG")
    return K.dati.immagine(raw)


def specifica(r):
    via = r["dest"].split("-")[0]
    k = r["condizione"]
    puro = r["png"] is None
    esigi(puro==(k in ("puro","punti","differenze","calcolo",*SECONDE)) and
          r["limite"]==BREVI.get(k,3072) and K.breve(r["compito"])==(k in BREVI),"modalità")
    # I nomi passati a inoltra servono esclusivamente a verificare modalità e limite.
    t = "esatto" if puro else {64:"ordinata",128:"estrazione",3072:"integrata"}[r["limite"]]
    return dict(modello="puro" if puro else via,compito=t,cella=r["dest"],png=r["png"],limite=r["limite"])


def ingresso(proc,r,d,ctx):
    import batteria_inferenza as F
    q = r["domanda"]
    spec = specifica(r)
    im = immagine(d,r["png"])
    e = K.prompt_v2(proc,q,r["compito"],im)
    I.pixel(e,im)
    esigi((e.labels==-100).all() and len(e)+r["limite"]<=ctx and proc.patch_order=="rows","label o contesto")
    b = F.I.left_pad([e])
    F.I.coerente(spec,b)
    ids = e.input_ids.tolist()
    chat = proc.tokenizer.apply_chat_template([dict(role="user",content=q)],tokenize=False,add_generation_prompt=True)
    ref = proc.tokenizer(chat,add_special_tokens=False,return_offsets_mapping=True)
    residuo = ids
    if im:
        w,h = im.size
        esigi(im.mode=="RGB" and b["spatial_shapes"].tolist()==[[h//16,w//16]]
              and b["pixel_attention_mask"].all() and b["pixel_values"].shape==(1,w*h//256,768)
              and (b["pixel_values"][0].numpy()==e.patches[0]).all(),"dimensioni o patch")
        if proc.memory:
            start = chat.index(q,chat.index("<|im_start|>user"))
            j = next(z for z,(_,end) in enumerate(ref["offset_mapping"]) if end>start)
            esigi(b["memory_layout"].tolist()==[[j,-1,0]] and e.memory_start==j,"layout")
        else:
            j,n = ids.index(151652),w*h//1024
            esigi(ids[j:j+n+2]==[151652]+[151655]*n+[151653],"blocchi visivi")
            residuo = ids[:j]+ids[j+n+2:]
    else:
        esigi(set(b)=={"input_ids","attention_mask"} and not e.patches and e.memory_start is None,"puro")
    atteso = ref["input_ids"]+([151665,151666] if r["condizione"] in BREVI else [])
    esigi(chat.endswith("assistant\n") and residuo==atteso and not set(residuo)&{151652,151653,151655}
          and b["input_ids"].tolist()==[ids],"prefill o residuo")
    prompt = dict(input=impronta(ids),lunghezza=len(e),png=r["png"],griglie=[list(x) for x in e.grids],
                  banca=e.memory_start)
    return b,dict(prompt=prompt,lotto=F.impronte(b),residuo=impronta(residuo),posizioni=[0,len(e)-1])


def fisica(r, contratto, stati, politica):
    puro = r["png"] is None
    stato = stati[r["dest"]]
    return impronta(dict(politica=politica,limite=r["limite"],contesto="vuoto",precisione="bf16",
                         decoder=stato["decoder"],contratto=contratto,visivo=None if puro else [r["uso"],stato]))


def contratti(rows,procs,d,ctx,stati,politica,old):
    cache = {}
    out = []
    for r in rows:
        v = r["dest"].split("-")[0]
        if r.get("astensione"):
            out.append(dict(r,fisica=None))
            continue
        key = impronta([v,r["compito"],r["domanda"],r["png"],r["limite"]])
        if key not in cache or r["png"] is None:
            _,cache[key] = ingresso(procs[v],r,d,ctx)
        sig = cache[key]
        if (r["condizione"],r["id"]) in old:
            esigi(sig["prompt"]==old[r["condizione"],r["id"]][v],"prompt 33747")
        out.append(dict(r,contratto=sig,fisica=fisica(r,sig,stati,politica)))
    return out


def ordina(rows, nucleo):
    """Turnazione deterministica. Rinvii soltanto per ingressi puri indipendentemente costruiti."""
    f = {}
    for j in (0,1):
        for c in ordine(j+(0 if nucleo else 2)):
            for puro in (False,True):
                for r in rows:
                    if (r["dest"]!=c or r["inizio"]!=(j==0) or (r["png"] is None)!=puro
                            or (r["condizione"] in NUCLEO)!=nucleo or not r["fisica"]):
                        continue
                    h = r["fisica"]
                    if h in f:
                        a = f[h]
                        esigi(puro and a["png"] is None and r["contratto"]==a["contratto"] and
                              r["dest"]==a["dest"] and r["limite"]==a["limite"],"rinvio improprio")
                    else:
                        f[h] = dict(r,blocco=j)
    return list(f.values())
