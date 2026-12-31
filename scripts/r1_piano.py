"""Batteria 33918. Gli ordini e i rinvii si costruiscono senza consultare le risposte attese."""
from collections import Counter
from itertools import combinations
from pathlib import Path

import finale_esiti as E
import finale_registro as R
import replay_piano as A
from replay_piano import VIE, I, L, P, esigi, impronta, leggi, leggi_json

CONFIG = Path("config/replay_batteria.json")
CFG = leggi_json(CONFIG)
CELLE = tuple(CFG["stati"])
VISTE = ("estranea-0","estranea-1","neutra")
ARCHIVIO = Path("/home/lebone/vision_limite/outputs/recupero-c3")


def catena(bat,rep):
    ix = {}
    for d,primo,ultimo,sha,digest,cfg in (
        (bat,33762,33766,A.CFG["batteria"],A.CFG["33766"],R.CONFIG),
        (rep,33918,33923,CFG["replay"],CFG["33923"],A.CONFIG)):
        prev = {}
        for j in map(str,range(primo,ultimo+1)):
            f = d/j/"indice.json"
            h = P.sha256_file(f)
            x = ix[j] = leggi_json(f)
            esigi(f.resolve()==f and x["ok"] and x["job"]==j and x["sha"]==sha and
                  x["precedenti"]==prev and x["piano"]==P.sha256_file(cfg),"produttore "+j)
            prev[j] = h
        esigi(h==digest,"radice "+str(ultimo))
    esigi(ix["33923"]["precedenti"]["33918"]==CFG["33918"],"origine piano")
    return ix


def file(ix,d,n):
    f = d/n
    esigi(f.resolve()==f and dict(P.file_entry(f),path=str(ARCHIVIO/d.name/n))==ix[d.name]["files"][n],
          "prodotto "+str(f))
    return f


def primo(coppie):
    procedure = sorted({a["procedura"] for a in coppie})
    strati = sorted({a["strato"] for a in coppie})
    esigi(len(procedure)==6 and len(strati)==4 and
          Counter((a["procedura"],a["strato"]) for a in coppie)==
          {(p,s):2 for p in procedure for s in strati},"incroci")
    return [next(a["id"] for a in coppie if (a["procedura"],a["strato"])==(p,s))
            for p,pair in zip(procedure,combinations(strati,2),strict=True) for s in pair]


def priorita(coppie,pan,usi,firme,tab):
    ids = {a["id"] for a in coppie}
    inizio = set(primo(coppie))
    esigi(len(ids)==48 and not ids.intersection(pan["T16"]) and len(inizio)==12
          and {tuple(a["membri"]) for a in coppie}=={tuple(g) for g in pan["F64"] if g not in pan["P16"]},
          "famiglie o ordine")
    dati = {r["uso"]:r for r in usi}
    esigi(len(dati)==len(usi)==504 and len(firme)==1512,"viste o firme")
    prior = {}
    for a in coppie:
        i = a["id"]
        t = dati["puro/"+i]
        esigi(t["compito"]=="testo/"+a["procedura"] and t["png"] is None,"testo")
        b = int(i not in inizio)
        prior[t["uso"]] = b
        prior["neutra/"+i] = 2*b
        for j,u in enumerate(a["membri"]):
            g,x = tab[u]
            s = dati["somma/"+u]
            v = dati[f"estranea-{j}/"+i]
            prior[s["uso"]] = prior[v["uso"]] = b
            z = dati["neutra/"+i]
            esigi(g["tipo"]+"/"+g["parte"]==a["strato"] and
                  v["png"]==s["png"] and z["png"]==dict(bianco=[x.stile["width"],x.stile["height"]])
                  and all(t[k]==v[k]==z[k] for k in ("domanda","compito","id","limite")),"vista "+i)
            for via in VIE:
                pure,w,e,y = [firme[via,r["uso"]]["contratto"] for r in (t,z,v,s)]
                esigi(pure["residuo"]==e["residuo"]==w["residuo"] and
                      w["prompt"]["griglie"]==e["prompt"]["griglie"]==y["prompt"]["griglie"] and
                      all(e["lotto"][k]==y["lotto"][k] for k in
                          ("pixel_values","spatial_shapes","pixel_attention_mask")),"pixel o testo "+i)
    return prior


def sorgenti(b,d,inter,bat,rep,ix):
    A.autentica(b,d,inter,bat)
    cpu = rep/"33918"
    esigi(leggi_json(file(ix,cpu,"protocollo.json"))==A.CFG,"protocollo")
    coppie,usi,refs,sigs = [leggi(file(ix,cpu,k+".jsonl")) for k in
                            ("abbinamenti","sviluppo","riferimenti","firme-sviluppo")]
    pan = leggi_json(bat/"33762/pannelli.json")
    # Confronto col materiale già certificato, senza ripetere l'assegnazione.
    dati,p,tab = L.popolazione(b,d,inter)
    esigi(pan==p and len(sigs)==1512,"pannelli e firme")
    for r in usi:
        i,k = r["id"],r["condizione"]
        base = dati["puro" if k in VISTE else k,i]
        esigi(r==dict(base,condizione=k,png=r["png"] if k in VISTE else base["png"],uso=k+"/"+i,
                      firma=impronta([r[n] for n in ("domanda","compito","png","limite")])),"vista "+i)
    firme = {(f["via"],f["uso"]):f for f in sigs}
    prior = priorita(coppie,pan,usi,firme,tab)
    return dict(coppie=coppie,usi=usi,firme=firme,prior=prior,pan=pan,tab=tab,dati=dati,refs=refs)


def pianifica(src,stati,pol):
    logiche,nuove,riusi = [],[],[]
    altri = dict(puro=2,somma=2,prodotto=3,punti=4,coerente=4,distrattore=4,altri=5)
    for c in CELLE:
        via = c.split("-")[0]
        for z in src["usi"]:
            u,k = z["uso"],z["condizione"]
            f = src["firme"][via,u]
            esigi(bool(f["candidato"])==(k not in VISTE),"candidato "+u)
            b = src["prior"].get(u,altri.get(k))
            r = dict(z,dest=c,uso=c+"/"+u,origine=None,contratto=f["contratto"],blocco=b)
            h = L.fisica(r,r["contratto"],stati,pol)
            r["fisica"] = h
            rinvio = c.endswith("-R1") and k not in VISTE
            if rinvio:
                esigi(h==f["candidato"],"chiave storica "+r["uso"])
            (riusi if rinvio else nuove).append(r)
            logiche.append(dict(r,storica=rinvio))
    # Nell'apertura si esaurisce la visione prima del puro. Non ordinare i
    # membri per digest del prompt, che può invertire l'ordine del pannello.
    sequenza = []
    for a in src["coppie"]:
        sequenza.extend((k,a["id"]) for k in (*VISTE,"puro"))
        sequenza.extend(("somma",u) for u in a["membri"])
    for g in src["pan"]["P16"]:
        sequenza.extend((k,u) for k in ("somma","prodotto") for u in g)
    for g in src["pan"]["D8"]:
        sequenza.extend((k,u) for k in ("coerente","distrattore","punti") for u in g)
    pos = {k:j for j,k in enumerate(sequenza)}
    nuove.sort(key=lambda r:(r["blocco"],CELLE.index(r["dest"]),r["png"] is None,
                             pos.get((r["condizione"],r["id"]),len(pos))))
    esigi(len({r["uso"] for r in logiche})==len({r["fisica"] for r in logiche})==3024
          and len(riusi)==1080 and sum(r["blocco"]==0 for r in riusi)==108
          and Counter(r["blocco"] for r in nuove)==dict(enumerate(CFG["nuove"]))
          and Counter(r["limite"] for r in nuove)=={3072:1776,128:168},"copertura")
    return logiche,nuove,riusi


def collega(r,x,y,saldo,carico):
    h,c = r["fisica"],r["dest"]
    esigi(c.endswith("-R1") and r["condizione"] not in VISTE and
          {k:v for k,v in r.items() if k not in ("firma","blocco")}==
          {k:v for k,v in x.items() if k!="blocco"} and y["identita"]==impronta(x)
          and y["fisica"]==h==saldo["fisica"] and saldo["produttore"]==y["job"]
          and saldo["tentativo"]==y["tentativo"] and saldo["digest"]==impronta(y)
          and saldo["n"]==len(y["g"]["token_ids"]) and carico["cella"]==c
          and carico["stato"]==y["stato"] and carico["politica"]==y["politica"],
          "rinvio "+r["uso"])
    return dict(uso=r["uso"],attuale=impronta(r),fisica=h,job=y["job"],blocco=x["blocco"],
                identita=y["identita"],record=impronta(y),saldo=impronta(saldo),carico=impronta(carico))


def storico(bat,ix,riusi,stati,pol,proc=None):
    prev,carichi = {},{}
    for a,j in (("33762","33763"),("33764","33765")):
        for x in leggi(file(ix,bat/a,"ordine.jsonl")):
            esigi(x["uso"] not in prev,"ordine storico")
            prev[x["uso"]] = x
        for n in ix[j]["files"]:
            if n.startswith("carico-") and n.endswith("-R1.json"):
                carichi[j,n] = leggi_json(file(ix,bat/j,n))
        file(ix,bat/j,"spesa.jsonl")
        reg = R.Registro(bat/j,[] if j=="33763" else [bat/"33763"])
        fine = leggi_json(file(ix,bat/j,"chiusura.json"))
        esigi(fine==ix[j]["stats"] and fine["ammesso"] and not reg.aperti and
              reg.spesa==fine["spesa"] and reg.catena==fine["catena"],"saldi "+j)
    grezzi = file(ix,bat/"33765","grezzi.jsonl")
    raw = {y["fisica"]:y for y in leggi(grezzi)}
    esigi(len(raw)==len(prev)==7676 and raw.keys()==reg.chiusi.keys(),"grezzi cumulativi")
    rinvii,originali,records = [],[],{}
    for r in riusi:
        x = prev[r["uso"]]
        h = r["fisica"]
        y = raw[h]
        n = f"carico-{x['blocco']}-{x['dest']}.json"
        link = collega(r,x,y,reg.chiusi[h],carichi[y["job"],n])
        rinvii.append(dict(link,prodotto=ix["33765"]["files"]["grezzi.jsonl"]["sha256"]))
        originali.append(x)
        records[h] = y
    osservati = E.letture(originali,records,stati,pol,proc)
    esigi(len(rinvii)==len(records)==1080 and impronta(rinvii)==CFG["rinvii"],
          "rinvii incompleti o alterati")
    return rinvii,originali,records,osservati,carichi
