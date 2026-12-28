"""Ricostruzione e confronto sulle popolazioni predefinite, solo dopo la riconciliazione."""
from collections import defaultdict
from time import perf_counter

import numpy as np

import matrice_esiti as E
from batteria_origini import M, I, ROOT, leggi_json, leggi, esigi

OPS = I.G.ALGEBRICI
PRIMARIO = "comune/integrata/somma/entrambi"


def popolazioni(fam,d):
    a = leggi_json(d/"analisi.json")
    esigi(a["primario"] == PRIMARIO and a["seme"] == 20261229 and a["repliche"] == 10000 and
          a["generatore"] == "PCG64" and a["interpolazione"] == "linear", "piano analisi")
    for nome,sub,vie in E.popolazioni(fam):
        esigi(a["popolazioni"][nome] == dict(indici=nome,famiglie=len(sub),vie=vie), "popolazione")
        ordine = [tuple(x) for x in leggi_json(d/(nome+"-ordine.json"))]
        idx = np.load(d/(nome+"-bootstrap.npy"),allow_pickle=False)
        originale,check = E.indici(sub)
        esigi(ordine == originale and np.array_equal(idx,check) and idx.dtype == check.dtype, "bootstrap")
        famiglie = {f["famiglia"]:f for f in sub}
        yield nome,[famiglie[k] for _,k in ordine],vie,ordine,idx


def chiavi(panel,fam,vis,meta):
    keys,spec = (M.mappa(panel,k) for k in ("chiavi","specifiche"))
    seq = {v["famiglia"]:v for v in leggi(panel/"sequenza.jsonl")}
    ist = {}
    esigi(keys.keys() == spec.keys() == vis.keys() == meta.keys(), "metadati")
    for f in fam:
        t = f["tipo"]
        s = seq[f["famiglia"]]
        esigi(t == s["tipo"] and f["ids"] == s["ids"] and f["ridotto"] == (s["indice"]<16)
              and f["testo"] == (s["indice"]<4), "famiglia")
        for z,u in enumerate(s["membri"]):
            i = u["id"]
            x = ist[i] = I.G.da_specifica(spec[i]["specifica"])
            esigi(i == f["ids"][z^M.posizione(t,s["indice"],"sviluppo")] and
                  u["specifica"] == spec[i]["specifica"] and u["presente"] == (z==0) and
                  meta[i] == dict(id=i,presente=z==0,chiave=s["chiave"],indice=s["indice"],
                                  y=s["y"],**M.misure(x,t)) and
                  (vis[i],keys[i]) == M.record(x,t,i,u["png"]), "scambio metadati o chiavi")
    esigi(ist.keys() == keys.keys(), "ID senza chiavi")
    return keys,ist


def percezione(ordinata,estr,k,alt,x,t,o):
    key = dict(k,operazione=o,gold=k["gold"][o])
    # Il correttore numerico usa lo stesso parser razionale di entrambe le operazioni.
    y = I.L.E.correggi(ordinata,key,"ordinata",alt)
    e = I.L.E.correggi(estr,key,"estrazione",None)
    mobile = I.G.RUOLO_SPOSTATO[t]
    punti = {n:e["fatti"].get(x.lettera(n)) == list(map(str,xy)) for n,xy in x.punti().items()}
    lettera = x.lettera(mobile)
    pred = e["fatti"].get(lettera)
    e.update(mobile=lettera,y_mobile=pred[1] if pred else None,
             y_esatta=bool(estr["eos"] and pred and pred[1] == key["ordinata"]),
             per_lettera=punti, invarianti=estr["eos"] and all(v for n,v in punti.items() if n!=mobile))
    return y,e


def costo(rec):
    if rec is None:
        return dict(passi=0,tempo_s=0,ttft_s=0)
    return {k:rec["g"][k] for k in ("passi","tempo_s","ttft_s")}


def correggi(fam,vis,meta,keys,ist,logiche):
    """Ogni riga conserva le vie per membro e operazione. ND e contraddizioni restano diagnostici."""
    ris,letture,diagnosi = [],[],[]
    voti = defaultdict(dict)
    lookup = {(k[3],k[2],k[5],k[6]):v for k,v in logiche.items()}
    esigi(len(lookup)==len(logiche), "collisione logica")
    for f in fam:
        for c in I.CELLE:
            for i,alt in (f["ids"],f["ids"][::-1]):
                k,t = keys[i],f["tipo"]
                base = dict(famiglia=f["famiglia"],cella=c,id=i,tipo=t,presente=meta[i]["presente"],
                            ridotto=f["ridotto"],premesse=f["testo"])
                ord_y,prima = (lookup[c,i,q,None] for q in ("ordinata","estrazione"))
                estr = prima["g"]
                for o in OPS:
                    y,e = percezione(ord_y["g"],estr,k,keys[alt],ist[i],t,o)
                    if o == "somma":
                        letture.append(dict(base,ordinata=y,estrazione=e))
                    gold,q = k["gold"][o],vis[i][o]
                    attese = ["integrata"] + (["separata","esatto"] if f["ridotto"] else [])
                    if f["testo"]:
                        attese += ["coerente","bianco"]
                    rec = {v:lookup[c,i,v,o] for v in attese}
                    v = {a:E.voto(b["g"],o,gold) for a,b in rec.items() if a!="separata"}
                    start = perf_counter()
                    s = v["simbolica"] = E.simbolica(estr,q,o,gold)
                    esterno = perf_counter()-start
                    s["calcolo"] = "risolutore esterno"
                    if f["ridotto"]:
                        sec = rec["separata"]
                        v["separata"] = E.separata(estr,sec and sec["g"],q,o,gold)
                    else:
                        esigi((c,i,"separata",o) not in lookup, "fuori piano")
                    for via,voto in v.items():
                        voti[via].setdefault((c,i),{})[o] = voto
                    diag = E.diagnostica(v["integrata"]["testo"],ist[i],o)
                    diagnosi.append(dict(base,operazione=o,**diag))
                    costi = {a:costo(b) for a,b in rec.items()}
                    costi["estrazione"] = costo(prima)
                    costi["ordinata"] = costo(ord_y)
                    costi["risolutore_s"] = esterno
                    if f["ridotto"]:
                        costi["separata_autonoma"] = {a:costi["estrazione"][a]+costi["separata"][a]
                                                      for a in ("passi","tempo_s")}
                    ris.append(dict(base,operazione=o,gold=gold,voti=v,costi=costi,
                                    separata=v["separata"]["esito"] if f["ridotto"] else "fuori piano",
                                    fedele=e["successo"],sufficiente=s["leggibile"],
                                    implicata_giusta_infedele=not e["successo"] and s["successo"]))
    return ris,letture,diagnosi,voti


def coppie(sub,meta,voti):
    fam = {f["famiglia"]:f for f in sub}
    for r in E.appaiati(sub,meta,voti):
        ids = fam[r["famiglia"]]["ids"]
        a,b = (voti[r["cella"],i][r["operazione"]] for i in ids)
        ok = all(v["leggibile"] and v["eos"] and v["valore"] is not None for v in (a,b))
        uguali = ok and a["valore"] == b["valore"]
        yield dict(r,concluse_leggibili=ok,uguali=uguali,cambiate=ok and not uguali,
                   uguali_errate=uguali and not a["successo"] and not b["successo"])


def confronti(nome,sub,vie,ordine,idx,meta,voti):
    righe,contrasti,tra_vie = [],[],[]
    tabelle = defaultdict(dict)
    for via in vie:
        for r in coppie(sub,meta,voti[via]):
            righe.append(dict(r,popolazione=nome,via=via))
            o = r["operazione"]
            for indicatore in ("entrambi","congiunto","cambiate","uguali","concluse_leggibili"):
                if r[indicatore] is None:
                    continue
                tab = tabelle[o,indicatore].setdefault(via,{f:{} for _,f in ordine})
                tab[r["famiglia"]][r["cella"]] = r[indicatore]
    for (o,indicatore),tabs in tabelle.items():
        esigi(list(tabs)==vie and all(list(tab)==[f for _,f in ordine] for tab in tabs.values()), "allineamento")
        base = dict(popolazione=nome,operazione=o,indicatore=indicatore)
        for via,tab in tabs.items():
            if via=="esatto":
                esigi(all(len(set(r.values()))==1 for r in tab.values()), "esatto comune")
                continue
            key = "/".join([nome,via,o,indicatore])
            for tipo in ([None,*M.TIPI] if indicatore=="entrambi" else [None]):
                for a in E.analisi(tab,ordine,idx,tipo):
                    contrasti.append(dict(base,via=via,tipo=tipo,primario=key==PRIMARIO and not tipo,
                                          pp=100*a["stima"],**a))
        tra_vie.extend(dict(base,**x) for x in E.confronta_vie(tabs,ordine,idx))
    return righe,contrasti,tra_vie


def analizza(out,logiche):
    panel = ROOT/"33636/pannello"
    fam = leggi(panel/"famiglie.jsonl")
    vis,meta = (M.mappa(panel,k) for k in ("visibili","metadati"))
    keys,ist = chiavi(panel,fam,vis,meta)
    ris,letture,diag,voti = correggi(fam,vis,meta,keys,ist,logiche)
    esigi(len(ris)==len(diag)==1536 and len(letture)==768, "conteggi finali")
    for n,rows in [("esiti",ris),("letture",letture),("diagnosi",diag)]:
        I.scrivi(out/(n+".jsonl"),rows)
    t = [[],[],[]]
    for blocco in popolazioni(fam,ROOT/"33637"):
        for dest,rows in zip(t,confronti(*blocco,meta,voti),strict=True):
            dest.extend(rows)
    esigi(sum(x["primario"] for x in t[1]) == 12, "contrasti primari")
    for n,rows in zip(("famiglie","contrasti","vie"),t,strict=True):
        I.scrivi(out/(n+".jsonl"),rows)
    return {c:sum(x["entrambi"] for x in t[0] if x["popolazione"]=="comune" and x["cella"]==c
                  and x["via"]=="integrata" and x["operazione"]=="somma") for c in I.CELLE}
