"""Richieste di sviluppo. Il solo confine con l'inferenza è inoltra."""
from collections import Counter
from hashlib import sha256
import io
from itertools import product

import numpy as np
from PIL import Image

import algebra_grafico as pilota
import prevenzione_ingressi as I
import soluzione_libera as L
from matrice_pannello import G, V, C, PROTOCOLLO, esigi, mappa, leggi, scrivi, P
from limite_vl.generation import left_pad

VIE = ("c3","diretto","memoria")
CELLE = tuple(v+"-"+s for v,s in product(VIE,("compatta","esplicita")))
PURO = ("esatto","separata")
LIMITI = PROTOCOLLO["generazione"]


def richieste(famiglie, vis, fatti, checkpoint):
    esigi(set(checkpoint)==set(CELLE) and len({f["famiglia"] for f in famiglie})==len(famiglie)
          and all(len(f["ids"])==2 and (not f["testo"] or f["ridotto"]) for f in famiglie) and
          sorted(vis)==sorted(i for f in famiglie for i in f["ids"]), "popolazione")
    for f in famiglie:
        for i in f["ids"]:
            v = vis[i]
            for c in CELLE:
                def r(compito, op, testo, da=None):
                    puro = compito in PURO
                    return dict(pannello="matrice-sviluppo",famiglia=f["famiglia"],id=i,cella=c,
                                checkpoint=checkpoint[c],modello="puro" if puro else c.split("-")[0],
                                compito=compito,operazione=op,testo=testo,da=da,
                                png=None if puro else "bianco" if compito=="bianco" else v["png"],
                                limite=LIMITI.get(compito,LIMITI["soluzione"]))
                for t in ("ordinata","estrazione"):
                    yield r(t,None,v[t])
                for o in G.ALGEBRICI:
                    yield r("integrata",o,v[o])
                    if not f["ridotto"]:
                        continue
                    yield r("separata",o,None,"estrazione")
                    esatto = V.ingresso(fatti[i],v[o])[0]
                    yield r("esatto",o,esatto)
                    if f["testo"]:
                        for t in ("coerente","bianco"):
                            yield r(t,o,esatto)


def identita(r):
    return tuple(r[k] for k in ("pannello","famiglia","id","cella","checkpoint","compito","operazione"))


def copertura(attese,righe):
    d = {identita(r):r for r in righe}
    esigi(len(d)==len(righe)==len(attese)==len(set(map(identita,attese))) and
          all(d.get(identita(r))==r for r in attese),"duplicati, omissioni o scambi")


def contratto(r):
    return C.impronta([r[k] for k in ("modello","id","compito","operazione","png","testo","limite")])


def rinvii(rows,link,contratti):
    attesi = {identita(r):contratto(r) for r in rows if r["compito"]!="separata"}
    esigi(len(link)==len(attesi) and {tuple(x["chiave"]):x["contratto"] for x in link}==attesi
          and set(attesi.values())==set(contratti),"rinvii statici")


def conteggi(fam,rows):
    n = 2*len(fam)
    m = 2*sum(f["ridotto"] for f in fam)
    k = 2*sum(f["testo"] for f in fam)
    attesi = dict(ordinata=n,estrazione=n,integrata=2*n,esatto=2*m,separata=2*m,coerente=2*k,bianco=2*k)
    for c in CELLE:
        esigi(Counter(r["compito"] for r in rows if r["cella"]==c)==Counter(attesi),"quota per cella")
    return dict(per_cella=attesi,logiche=6*sum(attesi.values()),dinamiche=12*m,
                statiche=6*(4*n+2*m+4*k),distinte=3*(4*n+4*k)+2*m,
                fisiche_puro_comune=6*sum(attesi.values())-10*m)


def dipendenze(fam,rows):
    """Una descrizione per membro e checkpoint. Le simboliche non sono chiamate."""
    indice = {(r["cella"],r["id"],r["compito"],r["operazione"]):r for r in rows}
    esigi(len(indice)==len(rows),"duplicati")
    for f in fam:
        for i,c,o in product(f["ids"],CELLE,G.ALGEBRICI):
            prima = indice[c,i,"estrazione",None]
            seconda = indice.get((c,i,"separata",o))
            esigi(bool(seconda)==f["ridotto"] and (not seconda or (
                seconda["da"]=="estrazione" and seconda["testo"] is None and
                identita(prima)[:5]==identita(seconda)[:5])),"seconda fuori quota o mancante")
            yield dict(lettura=list(identita(prima)),operazione=o,simbolica="in attesa",
                       separata=list(identita(seconda)) if seconda else "fuori piano")


def generazione(g,limite):
    esigi(isinstance(g,dict) and not g.get("errore") and isinstance(g.get("testo"),str)
          and type(g.get("eos")) is bool and type(g.get("passi")) is int
          and type(g.get("token_generati")) is int and "arresto" in g
          and isinstance(g.get("token_ids"),list)
          and all(type(t) is int and t>=0 for t in g["token_ids"]), "errore tecnico o record incompleto")
    L.E.arresto(g,limite)


def da_lettura(g,domanda):
    generazione(g,LIMITI["estrazione"])
    return L.D.secondo(g,domanda)


def dinamica(r,vis,g):
    esigi(r["compito"]=="separata" and r["modello"]=="puro" and r["testo"] is None
          and r["da"]=="estrazione" and not r["png"], "dipendenza")
    testo,sol,errore = da_lettura(g,vis[r["id"]][r["operazione"]])
    return (dict(r,testo=testo) if testo else None),sol,errore


def coerente(r,b):
    v = r["modello"]
    puro = r["compito"] in PURO
    esigi(v==("puro" if puro else r["cella"].split("-")[0]) and v in (*VIE,"puro")
          and puro==(r["png"] is None) and ("memory_layout" in b)==(v=="memoria")
          and ("pixel_values" in b)==(not puro) and b["input_ids"].shape[0]==1
          and b["attention_mask"].all() and r["limite"]==LIMITI.get(r["compito"],3072), "via")


def prepara(proc,r,raw,dim,ctx):
    """Anche dopo materializzazione dinamica viene ricontrollato il budget."""
    v,q = r["modello"],r["testo"]
    esigi(bool(q) and (raw is None)==(v=="puro") and proc.patch_order=="rows"
          and proc.memory==(v=="memoria"), "processore")
    tok = proc.tokenizer
    chat = tok.apply_chat_template([dict(role="user",content=q)],tokenize=False,add_generation_prompt=True)
    ref = tok(chat,add_special_tokens=False,return_offsets_mapping=True)
    nativi = ref["input_ids"]+[151665,151666]
    nome,info = None,None
    if raw is not None:
        w,h = dim
        nome = f"bianco/{w}x{h}.png" if r["compito"]=="bianco" else "png/"+r["png"]+".png"
        info = I.immagine(nome,raw,dim)
        esigi(r["png"]==("bianco" if r["compito"]=="bianco" else info["sha256"]), "PNG")
    if v=="memoria":
        ex = pilota.esempio_c3(proc,raw,q,L.A.CONTRATTO)
        b = left_pad([ex])
        start = chat.index(q,chat.index("<|im_start|>user"))
        j = next(k for k,(_,end) in enumerate(ref["offset_mapping"]) if end>start)
        esigi(b["memory_layout"].tolist()==[[j,-1,0]], "visibilità")
        d = dict(ids=b["input_ids"][0].tolist(),inizio_memoria=j,sha256=info["sha256"],immagine=nome)
    else:
        b,d = I.codifica(proc,dict(immagine=nome),q,{nome:raw},{nome:info})
    coerente(r,b)
    ids = d["ids"]
    if v in ("c3","diretto"):
        j,n = d["inizio"],d["token_visivi"]
        residuo = ids[:j-1]+ids[j+n+1:]
    else:
        residuo = ids
    esigi(residuo==nativi and len(ids)+r["limite"]<=ctx, "testo o contesto")
    if raw is not None:
        with Image.open(io.BytesIO(raw)) as im:
            a = np.asarray(im).reshape(h//16,16,w//16,16,3).transpose(0,2,1,3,4).reshape(-1,768)
        esigi(np.array_equal(a,b["pixel_values"][0].numpy()) and b["pixel_attention_mask"].all()
              and b["spatial_shapes"].tolist()==[[h//16,w//16]],"patch native")
        d.update(pixel=sha256(a.tobytes()).hexdigest(),griglia=[h//16,w//16],celle=len(a)//4)
    d.update(residuo=C.impronta(residuo),modello=v,limite=r["limite"],contesto=ctx,liberi=ctx-len(ids)-r["limite"])
    return b,d


def inoltra(m,proc,r,b):
    """Punto di passaggio al generatore comune, mai invocato dai job CPU."""
    coerente(r,b)
    if r["modello"]=="memoria":
        esigi(m._bank is None and len(m.readers)==4,"lettori")
    return pilota.genera(m,b,r["modello"]!="puro",r["limite"],proc.tokenizer)


def statici(panel,out,procs,ctx):
    fam = leggi(panel/"famiglie.jsonl")
    vis = mappa(panel,"visibili")
    fatti = {i:G.premesse(G.da_specifica(s["specifica"])) for i,s in mappa(panel,"specifiche").items()}
    # Slot per il futuro confronto. L'identità dei pesi effettivi va fissata prima della generazione.
    ck = {c:c+"/passo-008192" for c in CELLE}
    rows = list(richieste(fam,vis,fatti,ck))
    conti = conteggi(fam,rows)
    scrivi(out/"dipendenze.jsonl",list(dipendenze(fam,rows)))
    scrivi(out/"richieste.jsonl",rows)
    copertura(rows,leggi(out/"richieste.jsonl"))
    contratti,tab,link = {},{},[]
    for r in rows:
        i,t,v = r["id"],r["compito"],r["modello"]
        dim = vis[i]["dimensioni"]
        if not r["testo"]:
            esigi(t=="separata","mancanza")
            continue
        key = contratto(r)
        link.append(dict(chiave=identita(r),contratto=key))
        if key in contratti:
            continue
        raw = None
        if t=="bianco":
            buf = io.BytesIO()
            Image.new("RGB",tuple(dim),"white").save(buf,format="PNG")
            raw = buf.getvalue()
        elif r["png"]:
            raw = (panel/"png"/(r["png"]+".png")).read_bytes()
        _,d = prepara(procs[v=="memoria"],r,raw,dim,ctx)
        contratti[key] = tab[i,v,t,r["operazione"]] = d
    for (i,v,t,o),d in tab.items():
        if v=="c3":
            esigi(dict(d,modello="diretto")==tab[i,"diretto",t,o] and
                  all(d[k]==tab[i,"memoria",t,o][k] for k in ("pixel","residuo","griglia")), "stessa figura")
    for f in fam:
        i,j = f["ids"]
        for v in VIE:
            for t,o in [("ordinata",None),("estrazione",None),*(("integrata",o) for o in G.ALGEBRICI)]:
                x,y = tab[i,v,t,o],tab[j,v,t,o]
                esigi(x["ids"]==y["ids"] and x["pixel"]!=y["pixel"], "prompt appaiato")
            if f["testo"]:
                for k,o in product((i,j),G.ALGEBRICI):
                    a,b = [tab[k,v,t,o] for t in ("coerente","bianco")]
                    puro = tab[k,"puro","esatto",o]
                    esigi(a["residuo"]==b["residuo"]==puro["residuo"] and
                          a["griglia"]==b["griglia"] and a["pixel"]!=b["pixel"] and
                          a["pixel"]==tab[k,v,"integrata",o]["pixel"],"premesse sufficienti")
    P.write_new_json(out/"contratti.json",contratti)
    scrivi(out/"rinvii.jsonl",link)
    rinvii(rows,leggi(out/"rinvii.jsonl"),contratti)
    esigi((len(rows),len(link),len(tab),len(rows)-len(link))==
          tuple(conti[k] for k in ("logiche","statiche","distinte","dinamiche")),"conteggi")
    return dict(conti,generazione=LIMITI,esiti="in attesa",tecnico=len(fam)<32,
                minimo_libero=min((x["liberi"] for x in tab.values()),default=None))
