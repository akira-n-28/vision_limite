"""Correzione a valle. Le risposte troncate restano nel denominatore."""
import math
from fractions import Fraction
from statistics import mean

from limite_vl import prevenzione_traiettoria as Q, prevenzione_analisi as B
from sviluppo_piano import V, PURO, PR, identita, esigi, CELLE, A, P, leggi, leggi_json, storico


def coincide(x,r):
    return x.get("richiesta")==r and all(x.get(k)==v for k,v in r.items())


def copertura(attese,righe):
    tab = {identita(r):r for r in righe}
    esigi(len(tab)==len(righe)==len(attese) and all(coincide(tab.get(identita(r),{}),r)
                                                    for r in attese),"mancanze, duplicati o provenienza")
    return tab


def arresto(g,limite):
    ids = g["token_ids"]
    esigi(0<len(ids)==g["passi"]<=limite and PR.EOS_ID not in ids[:-1] and
          g["eos"]==(ids[-1]==PR.EOS_ID) and g["arresto"]==("eos" if g["eos"] else "limite")
          and (g["eos"] or len(ids)==limite) and g["token_generati"]==len(ids)-int(g["eos"]),"arresto")


def ruoli(s,k):
    gold = V.estrai(k["fatti"])
    try:
        x = V.estrai(s)
    except (ValueError,ZeroDivisionError):
        x = None
    return {n:dict(coordinate=x is not None and x.punti()[n]==xy,
                   con_lettera=x is not None and x.punti()[n]==xy and x.lettera(n)==gold.lettera(n))
            for n,xy in gold.punti().items()}


def segno(v):
    if v is None:
        return "illeggibile"
    y = Fraction(v)
    return "-" if y<0 else "+" if y>0 else "0"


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
        r.update(**x,ruoli=ruoli(s,k),fatti=fatti,soluzione=sol,corretto=x["fedele"])
    else:
        campo = "ordinata" if t=="ordinata" else "gold"
        voto = V.correttore.valuta(k["operazione"],s,k[campo])
        if t=="scambiato":
            valore = voto["valore"]
            esigi(k["gold"]!=alt["gold"],"conflitto senza contrasto")
            fonte = ("illeggibile" if valore is None else "testo" if valore==k["gold"] else
                     "grafico" if valore==alt["gold"] else "altro")
            return dict(r,valore=valore,leggibile=valore is not None,estratta=voto["estratta"],
                        motivo=voto["motivo"] if valore is None else "",fonte=fonte if eos else "limite",compatibilita=fonte,
                        riferimento_testo=k["gold"],riferimento_grafico=alt["gold"])
        r.update(voto,corretto=voto["esito"]=="corretto",leggibile=voto["valore"] is not None)
        if t=="ordinata":
            r.update(segno=segno(r["valore"]),segno_atteso=segno(k[campo]))
            r["incrociata"] = eos and V.correttore.valuta(k["operazione"],s,alt[campo])["esito"]=="corretto"
    return dict(r,successo=eos and r["corretto"],corretto_al_limite=not eos and r["corretto"])


def coppia(p,t,righe,keys):
    a,b = righe
    if t=="scambiato":
        return dict(fonti=[v["fonte"] for v in righe],limiti=sum(not v["eos"] for v in righe))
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


def intervalli(famiglie,termine=1024):
    # Le due differenze appaiate usano i medesimi indici del bootstrap comune.
    tab = {}
    for v,c in zip(B.A.VARIANTI,("oc","re","oe","rc"),strict=True):
        tab[v] = {(r["tipo"],r["famiglia"],*r["ids"]):(int(r["entrambe"]),1) for r in famiglie
                  if r["cella"]==c and r["passo"]==termine and r["compito"]=="ordinata"}
        esigi(len(tab[v])==64,"strati bootstrap")
    x = B.bootstrap(tab,seme=20261225)
    return dict(seme=x["seme"],indici=x["indici"],ordine=x["ordine"],repliche=10000,
                **{k:next(r["ic95_pp"] for r in x["contrasti"] if r["contrasto"]==v)
                   for k,v in (("rc-oc","VT-S"),("re-oe","V-T"))})


def punteggio(root,out,disegno,cartelle,continua=False):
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
            prove = sorted({(x[1],x[2]) for x in lib if x[0]==c and x[3]==a})
            for k,t in prove:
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
            for k in ((1024,2048,4096,8192) if continua else (256,512,1024)):
                numeri = [imp[c,k,"ordinata",i,"imposta"]["valori"] for i in (a,b)]
                v = contrasto(numeri,[targets[a],targets[b]])
                y.append(dict(p,cella=c,passo=k,solo_segno=int(keys[a]["ordinata"])==-int(keys[b]["ordinata"]),**v))
                if p["testo"]:
                    for i in (a,b):
                        x = imp[c,k,"bianco",i,"imposta"]["valori"][0]
                        z = imp["puro",0,PURO,i,"imposta"]["valori"][0]
                        ref = lib["puro",0,PURO,i,"greedy"]["g"]
                        esigi(len(x)==ref["passi"],"censura")
                        confronti = [("bianco-puro",x,z)]
                        if continua:
                            h = imp[c,k,"coerente",i,"imposta"]["valori"][0]
                            confronti.extend([("coerente-puro",h,z),("coerente-bianco",h,x)])
                        if continua and k>=4096:
                            sc = imp[c,k,"scambiato",i,"imposta"]["valori"][0]
                            confronti.extend([("scambiato-puro",sc,z),("scambiato-coerente",sc,h)])
                        for confronto,u,v in confronti:
                            esigi(all(math.isfinite(n) and n>=0 for n in u+v),"NLL testo")
                            delta.append(dict(p,cella=c,passo=k,id=i,n=len(x),censura=not ref["eos"],
                                              confronto=confronto,**scarto(u,v)))
    for n,tab in (("per_id",per_id),("per_famiglia",fam),("vantaggi",y),("scarti",delta)):
        A.scrivi(out/(n+".jsonl"),tab)
    P.write_new_json(out/"bootstrap.json",intervalli(fam,8192 if continua else 1024))
    if continua:
        return
    costi = {c:dict(richieste=len(v),passi=sum(r["g"]["passi"] for r in v),
                    prefill_s=sum(r["g"]["ttft_s"] for r in v),greedy_s=sum(r["g"]["tempo_s"] for r in v))
             for c in ("puro",*CELLE) for v in [[r for r in tutti if r["cella"]==c]]}
    esigi(sum(x["passi"] for x in costi.values())<=376832,"tetto")
    P.write_new_json(out/"costi.json",costi)


def decodifica(proc,g):
    from limite_vl.generation import decode_until_eos
    return decode_until_eos(proc.tokenizer,g["token_ids"])


def controlla_record(d,attese,proc):
    lib = leggi(d/"libere.jsonl")
    imp = leggi(d/"imposte.jsonl")
    copertura(attese,lib+imp)
    massimo = 0
    for r,p in zip(lib,leggi(d/"prenotazioni.jsonl"),strict=True):
        g = r["g"]
        massimo += r["limite"]
        esigi(p==dict(chiave=list(identita(r)),limite=r["limite"],massimo=massimo),"prenotazione")
        arresto(g,r["limite"])
        esigi(decodifica(proc,g)==(g["testo"],g["eos"],g["token_generati"]),"token")
    info = leggi_json(d/"profilo.json")
    esigi(info["richieste"]==len(lib) and info["passi"]==sum(x["g"]["passi"] for x in lib)<=massimo,"profilo")
    return lib,imp


def riuso(root,proc,basi,ct=None):
    piano = leggi_json(root/"33587/indice-valutazione.json")
    dirs = [root/str(j) for j in (33588,33593,33594,33595,33596)]
    for c,d in zip(("puro",*CELLE),dirs,strict=True):
        attese = [r for r in piano if r["cella"]==c or c=="puro" and r["modo"]=="zero"]
        lib,imp = controlla_record(d,attese,proc)
        if c=="puro":
            storie = {r["id"]:r["g"]["passi"] for r in lib}
            esigi(len(storie)==16 and all(r["g"]["eos"] for r in lib) and all(leggi_json(d/(s+".json"))["basi"]==basi
                  for s in ("originale","rms")),"puro")
        else:
            x = leggi_json(root/str(int(d.name)-4)/"produzione.json")
            m = leggi_json(d/"carico-1024.json")
            esigi(m["adapter"]==x["checkpoint"]["1024"]["adapter"] and x["cella"]==c and
                  m["basi"]==x["basi"]==basi and set(m["scala"].values())=={x["scala"]},"carico storico")
        for r in imp:
            if r["compito"]!="ordinata":
                esigi(len(r["valori"])==1 and len(r["valori"][0])==storie[r["id"]],"storia pura")
    if ct is not None:
        piano += leggi_json(ct/"33598/indice-valutazione.json")
        for j,c in enumerate(CELLE,33603):
            d = ct/str(j)
            dirs.append(d)
            attese = [r for r in leggi_json(ct/"33598/indice-valutazione.json") if r["cella"]==c]
            _,imp = controlla_record(d,attese,proc)
            x = leggi_json(ct/str(j-4)/"produzione.json")
            for k in (1024,2048,4096):
                m = leggi_json(d/f"carico-{k}.json")
                esigi(m==dict(leggi_json(dirs[1+CELLE.index(c)]/"carico-1024.json"),
                              adapter=x["checkpoint"][str(k)]["adapter"]),"carico "+str(k))
            for r in imp:
                if r["compito"]!="ordinata":
                    esigi(len(r["valori"])==1 and len(r["valori"][0])==storie[r["id"]] and
                          r["riferimento"]=="puro/"+r["id"],"storia ricevente")
        esigi(len(set(map(identita,piano)))==len(piano)==7360,"storico")
    return piano,dirs


def chiudi(root,out,disegno,cartelle,basi):
    rows,pairs,batches,proc,targets,keys,avvio = disegno
    storiche,dirs = riuso(root,proc,basi,root)
    costi = []
    for c,d in zip(CELLE,cartelle,strict=True):
        attese = [r for r in rows if r["cella"]==c]
        lib,imp = controlla_record(d,attese,proc)
        prove = leggi(d/"sentinelle.jsonl")
        esigi(len(prove)==40 and {tuple(x["chiave"]) for x in prove}==
              {identita(r) for r in imp if r["sentinella"]},"sentinelle")
        produzione = leggi_json(d/"avvio-valutazione.json")
        for k in (4096,8192):
            carico = leggi_json(d/f"carico-{k}.json")
            old = leggi_json(dirs[1+CELLE.index(c)]/"carico-1024.json")
            esigi(dict(carico,adapter=old["adapter"])==old and
                  carico["adapter"]==produzione[str(k)]["adapter"],"precisione o modello")
            for t in sorted({r["compito"] for r in lib if r["passo"]==k}):
                g = [r["g"] for r in lib if r["compito"]==t and r["passo"]==k]
                v = [r for r in imp if r["compito"]==t and r["passo"]==k]
                costi.append(dict(cella=c,passo=k,compito=t,richieste=len(g),imposte=len(v),
                             passi=sum(x["passi"] for x in g),prefill_s=sum(x["ttft_s"] for x in g),
                             decode_s=sum(x["tempo_s"]-x["ttft_s"] for x in g),
                             imposte_s=sum(x["secondi"] for x in v)))
    esigi(sum(x["passi"] for x in costi)<=884736 and sum(x["richieste"] for x in costi)==1280
          and sum(x["imposte"] for x in costi)==768,"costo")
    P.write_new_json(out/"costi.json",costi)
    punteggio(root,out,(storiche+rows,pairs,batches,proc,targets,keys,avvio),dirs+cartelle,continua=True)
