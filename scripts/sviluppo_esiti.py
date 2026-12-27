"""Correzione a valle. Le risposte troncate restano nel denominatore."""
import math
from statistics import mean

from limite_vl import prevenzione_traiettoria as Q, prevenzione_analisi as B
from sviluppo_piano import V, PURO, PR, identita, esigi, CELLE, A, P, leggi, leggi_json, storico


def copertura(attese,righe):
    tab = {identita(r):r for r in righe}
    esigi(len(tab)==len(righe)==len(attese) and all(tab.get(identita(r),{}).get("richiesta")==r
                                                    for r in attese),"mancanze, duplicati o provenienza")
    return tab


def arresto(g,limite):
    ids = g["token_ids"]
    esigi(0<len(ids)==g["passi"]<=limite and PR.EOS_ID not in ids[:-1] and
          g["eos"]==(ids[-1]==PR.EOS_ID) and g["arresto"]==("eos" if g["eos"] else "limite")
          and (g["eos"] or len(ids)==limite) and g["token_generati"]==len(ids)-int(g["eos"]),"arresto")


def correggi(g,k,t,alt):
    eos = g["eos"]
    s = g["testo"]
    r = dict(eos=eos,immediato=eos and g["passi"]==1,breve=eos and g["passi"]<=4,
             passi=g["passi"],lunghezza=g["token_generati"],testo=s)
    if t=="estrazione":
        x = Q.estrazione(s,k)
        sol, fatti = None, {}
        if x["grammatica"]:
            i = V.estrai(s)
            fatti = {i.lettera(n):list(map(str,v)) for n,v in i.punti().items()}
            if x["sufficiente"]:
                sol = V.risolvi(i)
        r.update(**x,fatti=fatti,soluzione=sol,corretto=x["fedele"])
    else:
        campo = "ordinata" if t=="ordinata" else "gold"
        voto = V.correttore.valuta(k["operazione"],s,k[campo])
        r.update(voto,corretto=voto["esito"]=="corretto",leggibile=voto["valore"] is not None)
        if t=="ordinata":
            r["incrociata"] = eos and V.correttore.valuta(k["operazione"],s,alt[campo])["esito"]=="corretto"
    return dict(r,successo=eos and r["corretto"],corretto_al_limite=not eos and r["corretto"])


def coppia(p,t,righe,keys):
    a,b = righe
    r = dict(base=a["successo"],modifica=b["successo"],entrambe=a["successo"] and b["successo"],
             nessuna=not (a["successo"] or b["successo"]),limiti=sum(not v["eos"] for v in righe))
    if t=="ordinata":
        ok = a["leggibile"] and b["leggibile"]
        r.update(invariata=ok and a["valore"]==b["valore"],cambiata=ok and a["valore"]!=b["valore"],
                 invertita=a["incrociata"] and b["incrociata"],leggibili=ok,
                 entrambe_errate=ok and not (a["corretto"] or b["corretto"]))
    if t=="estrazione":
        gold = [V.estrai(keys[i]["fatti"]) for i in p["ids"]]
        def esatto(lettera):
            for x,i in zip(righe,gold):
                v = next(xy for n,xy in i.punti().items() if i.lettera(n)==lettera)
                if not x["eos"] or x["fatti"].get(lettera)!=list(map(str,v)):
                    return False
            return True
        fissi = {l:esatto(l) for l in p["invarianti"]}
        cambia = esatto(p["lettera"])
        r.update(punti_fissi=fissi,cambiata=cambia,invarianti=all(fissi.values()),
                 aggiornamento=cambia and all(fissi.values()) and all(x["nomi"] and x["lettere"] for x in righe))
        if p["tipo"]=="pendenza":
            r["somma_e_prodotto"] = all(x["eos"] and x["sufficiente"] and
                x["soluzione"]["somma"]==keys[i]["gold"] and x["soluzione"]["prodotto"]==keys[i]["prodotto"]
                for x,i in zip(righe,p["ids"]))
    return r


def contrasto(valori,targets):
    a,b = targets
    d = next(i for i,(x,y) in enumerate(zip(a,b)) if x!=y)
    for row in valori:
        esigi([len(x) for x in row]==[len(a),len(b)] and
              all(math.isfinite(z) and z>=0 for x in row for z in x),"NLL ordinate")
    def vantaggio(fn):
        (aa,ab),(ba,bb) = [[-fn(x) for x in row] for row in valori]
        return dict(L=[aa,ab,ba,bb],gA=aa-ba,gB=bb-ab,medio=((aa-ba)+(bb-ab))/2,
                    doppia=aa>ab and bb>ba)
    v = vantaggio(math.fsum)
    return dict(v,lunghezze=[len(a),len(b)],bivio=d,primo=vantaggio(lambda x:x[d]),
                eos=vantaggio(lambda x:x[-1]),proprie=[math.exp(v["L"][i]) for i in (0,3)])


def scarto(x,y):
    esigi(len(x)==len(y)>0,"storia")
    diff = [u-v for u,v in zip(x,y)]
    return dict(avvio=mean(diff[:16]),intera=mean(diff),seguito=mean(diff[16:]) if len(diff)>16 else None)


def storico_puro(root,ids):
    idx = storico(root,"33522")
    result = {}
    for n in idx["file"]:
        if n.startswith("record/"):
            storico(root,"33522",n)
            x = leggi_json(root/"33522"/n)
            i = x["richiesta"]["id"]
            if i in ids:
                esigi(x["richiesta"]["condizione"]==PURO,"storico")
                result.setdefault(i,x)
    esigi(result.keys()==set(ids),"ID puro")
    return result


def intervalli(famiglie):
    # Le due differenze appaiate usano i medesimi indici del bootstrap comune.
    tab = {}
    for v,c in zip(B.A.VARIANTI,("oc","re","oe","rc"),strict=True):
        tab[v] = {(r["tipo"],r["famiglia"],*r["ids"]):(int(r["entrambe"]),1) for r in famiglie
                  if r["cella"]==c and r["passo"]==1024 and r["compito"]=="ordinata"}
        esigi(len(tab[v])==64,"strati bootstrap")
    x = B.bootstrap(tab,seme=20261225)
    return dict(seme=x["seme"],indici=x["indici"],ordine=x["ordine"],repliche=10000,
                **{k:next(r["ic95_pp"] for r in x["contrasti"] if r["contrasto"]==v)
                   for k,v in (("rc-oc","VT-S"),("re-oe","V-T"))})


def punteggio(root,out,disegno,cartelle):
    rows,pairs,batches,proc,targets,keys,_ = disegno
    tutti = [r for d in cartelle for r in leggi(d/"libere.jsonl")]
    lib = copertura([x for x in rows if x["modo"]=="greedy"],tutti)
    imp = copertura([x for x in rows if x["modo"]!="greedy"],
                    [r for d in cartelle for r in leggi(d/"imposte.jsonl")])
    ids = [i for p in pairs if p["testo"] for i in p["ids"]]
    old = storico_puro(root,ids)
    per_id, fam, y, delta = [],[],[],[]
    for p in pairs:
        a,b = p["ids"]
        for c in ("puro",*CELLE):
            for k,t in ([(0,PURO)] if c=="puro" else
                        [(512,"ordinata"),(1024,"ordinata"),(1024,"estrazione"),(1024,"bianco")]):
                if t in ("bianco",PURO) and not p["testo"]:
                    continue
                voti = []
                meta = dict(cella=c,passo=k,compito=t,**p)
                for i,j in ((a,b),(b,a)):
                    r = lib[c,k,t,i,"greedy"]
                    g = r["g"]
                    arresto(g,r["richiesta"]["limite"])
                    esigi(decodifica(proc,g)==(g["testo"],g["eos"],g["token_generati"]),"decodifica")
                    v = correggi(g,keys[i],t,keys[j])
                    if c=="puro":
                        esigi(old[i]["ingresso"]["ids"]==r["richiesta"]["prompt"],"prompt puro")
                        storico_g = old[i]["g"]
                        v.update(uguale_33522=g["token_ids"]==storico_g["token_ids"],
                                 successo_33522=correggi(storico_g,keys[i],t,keys[j])["successo"])
                    voti.append(v)
                    per_id.append(dict(meta,id=i,membro=keys[i]["membro"],**v))
                fam.append(dict(meta,**coppia(p,t,voti,keys)))
        for c in CELLE:
            for k in (256,512,1024):
                numeri = [imp[c,k,"ordinata",i,"imposta"]["valori"] for i in (a,b)]
                v = contrasto(numeri,[targets[a],targets[b]])
                y.append(dict(p,cella=c,passo=k,solo_segno=int(keys[a]["ordinata"])==-int(keys[b]["ordinata"]),**v))
                if p["testo"]:
                    for i in (a,b):
                        x = imp[c,k,"bianco",i,"imposta"]["valori"][0]
                        z = imp["puro",0,PURO,i,"imposta"]["valori"][0]
                        ref = lib["puro",0,PURO,i,"greedy"]["g"]
                        esigi(len(x)==ref["passi"],"censura")
                        delta.append(dict(p,cella=c,passo=k,id=i,n=len(x),censura=not ref["eos"],**scarto(x,z)))
    for n,tab in (("per_id",per_id),("per_famiglia",fam),("vantaggi",y),("scarti",delta)):
        A.scrivi(out/(n+".jsonl"),tab)
    P.write_new_json(out/"bootstrap.json",intervalli(fam))
    costi = {c:dict(richieste=len(v),passi=sum(r["g"]["passi"] for r in v),
                    prefill_s=sum(r["g"]["ttft_s"] for r in v),greedy_s=sum(r["g"]["tempo_s"] for r in v))
             for c in ("puro",*CELLE) for v in [[r for r in tutti if r["cella"]==c]]}
    esigi(sum(x["passi"] for x in costi.values())<=376832,"tetto")
    P.write_new_json(out/"costi.json",costi)


def decodifica(proc,g):
    from limite_vl.generation import decode_until_eos
    return decode_until_eos(proc.tokenizer,g["token_ids"])
