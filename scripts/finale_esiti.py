"""Voto dei prodotti chiusi, aggregazione per famiglia e contrasti appaiati."""
from collections import Counter, defaultdict
from itertools import combinations
import math
import numpy as np

import finale_piano as L
import finale_voto as V
from finale_piano import esigi, impronta, I, P, leggi
from finale_registro import CFG

VOTI = ("corretto","matematico","esterno","univoco")
CONTRASTI = CFG["analisi"]["contrasti"]


def verifica_record(r,y,stati,pol,proc=None):
    g,z = y["g"],y["controllo"]
    sig = r["contratto"]
    spec = L.specifica(r)
    esigi(y["fisica"]==r["fisica"]==L.fisica(r,sig,stati,pol) and y["identita"]==impronta(r)
          and y["uso"]==r["uso"] and y["stato"]==stati[r["dest"]] and y["contratto"]==impronta(sig)
          and y["politica"]==pol and z["via"]==spec["modello"] and z["lunghezza"]==0 and
          z["prefill"]==g["token_prompt"]==sig["prompt"]["lunghezza"] and z["argmax"]==g["token_ids"][0]
          and z["passi"]==g["passi"] and z["finiti"] and 0<y["allocati"]<=y["riservati"]
          and math.isfinite(g["tempo_s"]) and 0<=g["ttft_s"]<=g["tempo_s"],"provenienza "+r["uso"])
    if proc:
        import batteria_inferenza as F
        F.valida(proc,g,r["limite"],z["prefill"])
    return V.osserva(proc.tokenizer if proc else V.Trascrizione(g),g,r["domanda"],r["limite"],
                     r["condizione"] in L.BREVI)


def letture(ordine,records,stati,pol,proc=None):
    esigi(len(ordine)==len(records) and {r["fisica"] for r in ordine}==records.keys(),"lacune fisiche")
    return {r["fisica"]:verifica_record(r,records[r["fisica"]],stati,pol,proc) for r in ordine}


def estrazioni(nucleo,records):
    somme = {(r["dest"],r["id"]):r["domanda"] for r in nucleo if r["condizione"]=="somma"}
    out = {}
    for r in nucleo:
        if r["condizione"]=="estrazione":
            h = r["fisica"]
            key = r["dest"],r["id"]
            esigi(key not in out,"doppia lettura")
            x = L.secondo(records[h]["g"],somme[key])
            out[key] = dict(x,cella=key[0],id=key[1],fisica=h)
    esigi(len(out)==1536,"estrazioni")
    return out


def ricostruisci(usi,records,osservati,refs,est,stati,pol):
    esigi(len({r["uso"] for r in usi})==len(usi) and
          {r["fisica"] for r in usi if r["fisica"]}==records.keys(),"usi o rinvii")
    esiti = []
    for r in usi:
        i,k,c,h = r["id"],r["condizione"],r["dest"],r["fisica"]
        dinamica = k in L.SECONDE
        chiave = "punti" if dinamica else k
        ref = refs[chiave,i]
        e = dict(id=i,cella=c,condizione=k,origine=r["origine"],uso=r["uso"],fisica=h,
                 famiglia=ref["famiglia"],compito=r["compito"],gold=ref["risposta"],
                 astensione=r.get("astensione"))
        if dinamica:
            x = est[r["origine"],i]
            esigi(x["fisica"]==r["da"] and x["domanda"]==r["domanda"] and
                  x["astensione"]==r["astensione"] and bool(h)==(not x["astensione"]),"astensione")
            e.update(da=r["da"],implicata=x["implicata"])
            if not h:
                esiti.append(dict(e,eos=False,passi=0,secondi=0,coerente=False,
                                  **dict.fromkeys(VOTI,False)))
                continue
            ref = dict(ref,domanda=r["domanda"],premessa=r["domanda"].splitlines()[0])
        y = records[h]
        esigi(h==L.fisica(r,r["contratto"],stati,pol) and (y["uso"]==r["uso"] or r["png"] is None),
              "rinvio non autorizzato")
        g,o = y["g"],osservati[h]
        v = V.valuta(V.Trascrizione(g),g,o,ref)
        e.update(v,rinvio=y["uso"]!=r["uso"],job=y["job"],passi=g["passi"],secondi=g["tempo_s"],
                 primo=g["ttft_s"],arresto=g["arresto"])
        if k=="estrazione":
            x = est[c,i]
            e.update(simbolico=x)
            if e["corretto"]:
                esigi(x["domanda"]==L.normalizza(ref["risposta"]+"\n"+refs["somma",i]["domanda"],
                      refs["somma",i]["domanda"]),"serializzazione esatta")
            for op in ("somma","prodotto"):
                if (op,i) in refs:
                    e["simbolico_"+op] = bool(x["implicata"] and x["implicata"][op]==refs[op,i]["risposta"][7:-1])
        elif dinamica:
            e.update(coerente=e["eos"] and e["riquadro"]==x["implicata"]["somma"])
        elif k=="distrattore":
            don = e["eos"] and e["riquadro"]==ref["donatore"]
            e.update(donatore=ref["donatore"],fonte=("entrambi" if don else "testo") if e["esterno"]
                     else ("donatore" if don else "nessuno"))
        esiti.append(e)
    return esiti


def coppia(a,b,voto):
    esigi(a["famiglia"]==b["famiglia"] and a["id"]!=b["id"],"coppia")
    n = int(a[voto])+int(b[voto])
    def leggi_valore(x):
        if not x["eos"]:
            return None
        if voto=="matematico":
            return x["valore"]
        return x["riquadro"]
    x,y = map(leggi_valore,(a,b))
    tipo = "illeggibile" if None in (x,y) else "costante" if x==y else "cambio"
    return dict(famiglia=a["famiglia"],membri=sorted((a["id"],b["id"])),esatti=n,entrambi=n==2,
                andamento=tipo,corretta=n==2,invariante=a["gold"]==b["gold"])


def bilancio(dopo,prima):
    esigi(dopo.keys()==prima.keys() and len(dopo)>0,"denominatore")
    x = {k:[] for k in ("guadagnate","perse","entrambe","nessuna")}
    for i in sorted(dopo):
        k = ("entrambe" if prima[i] else "guadagnate") if dopo[i] else ("perse" if prima[i] else "nessuna")
        x[k].append(i)
    return dict(n=len(dopo),delta=100*(len(x["guadagnate"])-len(x["perse"]))/len(dopo),**x)


def intervallo(x,n):
    a,b = np.percentile(x,[2.5,97.5],method="linear")
    return dict(ic=[float(a),float(b)],degenere=bool(x.min()==x.max()),
                limite_discordanza=100*(1-.05**(1/n)) if np.all(x==0) else None)


def confronti(valori,info):
    """Campionamento comune anche per media e differenze delle differenze."""
    fam = sorted(next(iter(valori.values())).keys())
    strati = defaultdict(list)
    for j,f in enumerate(fam):
        strati[info[f]["tipo"],info[f]["parte"]].append(j)
    esigi(sorted(map(len,strati.values()))==[16]*4,"bootstrap")
    rng = np.random.default_rng(CFG["analisi"]["seme"])
    estratti = np.concatenate([rng.choice(strati[k],(10000,16)) for k in sorted(strati)],axis=1)
    out = []
    for dopo,prima in CONTRASTI:
        base = dict(dopo=dopo,prima=prima)
        delta = {}
        for v in L.VIE:
            a,b = (valori[v+"-"+p] for p in (dopo,prima))
            x = np.array([int(a[i])-int(b[i]) for i in fam])*100.
            delta[v] = x
            interv = intervallo(x[estratti].mean(axis=1),64)
            if np.any(x):
                interv["limite_discordanza"] = None
            out.append(dict(base,via=v,**bilancio(a,b),**interv))
        for nome,x in [("media",np.mean(list(delta.values()),axis=0))]+[
                (v+" meno "+w,delta[v]-delta[w]) for v,w in combinations(L.VIE,2)]:
            interv = intervallo(x[estratti].mean(axis=1),64)
            interv["limite_discordanza"] = None
            out.append(dict(base,via=nome,n=64,delta=float(x.mean()),**interv))
    return out


def aggrega(esiti,pan,info):
    idx = {(e["cella"],e["condizione"],e["id"]):e for e in esiti if e["condizione"] not in L.SECONDE}
    fam = {x["famiglia"]:x for x in info.values()}
    risultati = {}
    for voto in VOTI:
        matrice,tab,prod = {},{},{}
        for c in L.CELLE:
            for k,p,t in (("somma","F64",tab),("prodotto","P16",prod)):
                if not (c,k,pan[p][0][0]) in idx:
                    continue
                z = [coppia(idx[c,k,a],idx[c,k,b],voto) for a,b in pan[p]]
                t[c] = z
                if k=="somma":
                    matrice[c] = {r["famiglia"]:r["entrambi"] for r in z}
        risultati[voto] = dict(somma=tab,prodotto=prod,contrasti=confronti(matrice,fam),
                                 matrice={c:sum(z.values()) for c,z in matrice.items()})
    return risultati


def esegui(out,usi,ordine,records,est,stati,pol,proc,origini):
    oss = letture(ordine,records,stati,pol,proc)
    I.scrivi(out/"dubbi.jsonl",V.anonime((r["domanda"],oss[r["fisica"]]) for r in ordine))
    dati,pan,tab = L.popolazione(origini.B,origini.D,origini.INTER)
    refs,info = origini.A.riferimenti(origini.B,origini.D,dati,pan,tab)
    esiti = ricostruisci(usi,records,oss,refs,est,stati,pol)
    esigi(Counter(e["condizione"] for e in esiti)=={k:n for k,n in L.NUMERI.items()
          if len(usi)>5952 or k in L.NUCLEO},"copertura per condizione")
    I.scrivi(out/"esiti.jsonl",esiti)
    risultati = aggrega(esiti,pan,info)
    P.write_new_json(out/"confronti.json",risultati)
    return dict(usi=len(usi),fisiche=len(records),astensioni=sum(not e["fisica"] for e in esiti),
                rinvii=sum(e.get("rinvio",False) for e in esiti),matrice=risultati["corretto"]["matrice"])
