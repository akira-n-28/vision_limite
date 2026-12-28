"""Dipendenze cieche e riconciliazione delle risposte, prima dell'accesso alle chiavi."""
from collections import Counter

import batteria_inferenza as B
from batteria_origini import I, ORDINE, esigi, controlla_slot

firma = B.firma


def identita(r):
    return list(I.identita(r))


def visive(rows,slots,contratti,tensori,generatori):
    piano,link = {},[]
    for c in ORDINE:
        for r in rows:
            if r["cella"] != c or r["modello"] == "puro":
                continue
            controlla_slot(c,slots[c],r)
            k = I.contratto(r)
            ingresso = dict(chiave=identita(r),contratto=k,tensori=tensori[k],generatore=generatori[c])
            h = firma(ingresso)
            esigi(h not in piano, "duplicato visivo")
            piano[h] = (r,contratti[k],ingresso)
            link.append(dict(chiave=identita(r),fisica=h))
    return piano,link


def verifica(h,rec,voce,proc):
    r,d,ingresso = voce
    esigi(rec["fisica"] == h == firma(ingresso) and rec["ingresso"] == ingresso,
          "identità fisica o generatore")
    g,z = rec["g"],rec["controllo"]
    B.valida(proc,g,r["limite"],len(d["ids"]))
    esigi(z["via"] == r["modello"] and z["passi"] == g["passi"] and z["lunghezza"] == 0
          and z["argmax"] == g["token_ids"][0] and z["finiti"] and z["prefill"] == len(d["ids"])
          and 0 < rec["allocati"] <= rec["riservati"], "certificato")


def riconcilia(piano,link,records,proc):
    esigi(piano.keys() == records.keys() == {x["fisica"] for x in link if x["fisica"]}, "copertura fisica")
    visti = set()
    for h,voce in piano.items():
        rec = records[h]
        verifica(h,rec,voce,proc)
        c = voce[2]["generatore"]
        esigi(c in visti or rec["controllo"]["sonda"], "prima chiamata senza sonda")
        visti.add(c)
    logiche = {tuple(x["chiave"]):records.get(x["fisica"]) for x in link}
    esigi(len(logiche) == len(link), "doppio rinvio")
    return logiche


def materializza(rows,vis,prime,proc,ctx):
    """prime contiene soltanto le risposte visive già riconciliate. Nessun lookup di esatti."""
    for r in rows:
        if r["compito"] != "separata":
            continue
        key = I.identita(r)[:5]+("estrazione",None)
        x = prime.get(key)
        esigi(x and x["ingresso"]["chiave"] == list(key) and firma(x["ingresso"]) == x["fisica"],
              "prima mancante o di altra cella")
        q,_,motivo = I.dinamica(r,vis,x["g"])
        d = mask = tensori = None
        if q:
            b,d = I.prepara(proc,q,None,None,ctx)
            mask = b["attention_mask"][0].tolist()
            tensori = B.impronte(b)
        esigi((q is None) == bool(motivo), "astensione")
        yield dict(chiave=identita(r),prima=list(key),fisica_prima=x["fisica"],risposta_prima=firma(x),
                   domanda=vis[r["id"]][r["operazione"]],motivo=motivo,limite=r["limite"],
                   testo=q["testo"] if q else None,contratto=d,maschera=mask,tensori=tensori)


def ingresso_puro(r,d,mask,tensori,gen):
    esigi(r["modello"] == d["modello"] == "puro" and r["png"] is d["immagine"] is None
          and d["limite"] == r["limite"] == 3072 and d["liberi"] == d["contesto"]-len(d["ids"])-3072 >= 0
          and mask == [1]*len(d["ids"]) and d["residuo"] == firma(d["ids"]), "identità testuale")
    return dict(testo=r["testo"],contratto=d,maschera=mask,tensori=tensori,
                generatore=gen,cache="nativa vuota",batch=1,greedy=True)


def testuali(rows,materiali,contratti,tensori,gen):
    """Prima gli esatti, poi ogni secondo ingresso distinto anche quando i fatti sono errati."""
    piano,link = {},[]
    seconde = {tuple(x["chiave"]):x for x in materiali}
    esigi(len(seconde) == len(materiali) and set(seconde) ==
          {I.identita(r) for r in rows if r["compito"]=="separata"}, "seconde fuori piano o mancanti")
    for t in ("esatto","separata"):
        for r in rows:
            if r["compito"] != t:
                continue
            a = dict(chiave=identita(r),fisica=None,riuso=False)
            link.append(a)
            if t=="esatto":
                k = I.contratto(r)
                d,w = contratti[k],tensori[k]
                mask = [1]*len(d["ids"])
            else:
                x = seconde[I.identita(r)]
                a.update(prima=x["fisica_prima"],materiale=firma(x),astensione=x["motivo"])
                if x["motivo"]:
                    esigi(x["testo"] is x["contratto"] is x["maschera"] is x["tensori"] is None, "indebita")
                    continue
                r = dict(r,testo=x["testo"])
                d,mask,w = x["contratto"],x["maschera"],x["tensori"]
            z = ingresso_puro(r,d,mask,w,gen)
            h = firma(z)
            a.update(fisica=h,riuso=h in piano)
            esigi(piano.setdefault(h,(r,d,z))[2] == z, "collisione")
    return piano,link


def computo(rows,vis,txt):
    link = vis+txt
    esigi(Counter(tuple(x["chiave"]) for x in link) == Counter(map(I.identita,rows))
          and len(rows) == len({I.identita(r) for r in rows}) == 4992, "copertura logica")
    unici = {x["fisica"] for x in txt if x["fisica"]}
    ref = {x["fisica"] for x in txt if x["chiave"][-2]=="esatto"}
    a = sum(x["fisica"] is None for x in txt)
    r = sum(x["riuso"] for x in txt)
    esigi(len(vis) == len({x["fisica"] for x in vis}) == 3456 and len(ref) == 128 and None not in ref
          and len(txt) == 1536 == a+r+len(unici) and len(unici) <= 896, "tetto")
    return dict(logiche=len(link),visive=len(vis),esatti=len(ref),seconde_distinte=len(unici-ref),
                fisiche=len(vis)+len(unici),rinvii=r,astensioni=a,simboliche=1536)
