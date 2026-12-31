"""Solo stimoli e oracoli. Nessun caricamento di modelli o predizioni."""
from collections import Counter
from pathlib import Path
import re

import architetture_dati as D
import architetture_ingresso as I
import finale_piano as L
from architetture_dati import P, esigi, impronta, leggi, leggi_json, scrivi

FINE = "1b7ac62e7844622f33f53c1ded1e9cb8ecf88367d6e2e84b2abd978c6d0ae389"
CHIAVI = "f39c0f375f0e9b82b1ef1b615b29a53f7fc5d7557f601274095f4e4c22e3ce79"
CE = "44e52572e790e2fe872a112dfd6e5b50fb6a909dfafd441809266a7e6a2245b7"
STORICI = {"puro":96,"somma":128,"prodotto":32,"altri":56,"estranea-0":48,"estranea-1":48,"neutra":48}
NUOVI = dict(letture=128,spazio=64,trasferimento=32,ce=16,integrata=32,premesse=32)


def storico(cont,rep,bat,base):
    b,v,d = bat/"33943",rep/"33918",cont/"33746"
    x = I.autentica(bat/"33945",FINE,[])
    y = I.autentica(bat/"33944",x["precedenti"]["33944"],[],x["sha"])
    z = I.autentica(b,x["precedenti"]["33943"],["logiche.jsonl","abbinamenti.jsonl","politica.json"],x["sha"])
    esigi(y["precedenti"]=={"33943":x["precedenti"]["33943"]} and not z["precedenti"],"33945")
    I.autentica(v,I.INDICE,["sviluppo.jsonl","firme-sviluppo.jsonl","abbinamenti.jsonl"])
    I.autentica(d,I.RP.STORICO["origini"]["33746"],["controlli-ce.jsonl","ce.jsonl","visibili.jsonl","chiavi.jsonl"])
    files = [f"chiavi/{k}.jsonl" for k in ("testo","supplemento","altri","algebra")]
    I.autentica(base,CHIAVI,files)
    usi = leggi(v/"sviluppo.jsonl")
    coppie = leggi(b/"abbinamenti.jsonl")
    esigi(coppie==leggi(v/"abbinamenti.jsonl") and len(coppie)==48,"abbinamenti")
    firme = {(a["via"],a["uso"]):a["contratto"] for a in leggi(v/"firme-sviluppo.jsonl")}
    logiche = leggi(b/"logiche.jsonl")
    for dest in L.VIE:
        for suffisso in ("-R1","-replay"):
            ls = [r for r in logiche if r["dest"]==dest+suffisso]
            for a,r in zip(usi,ls,strict=True):
                esigi(dict(a,uso=r["dest"]+"/"+a["uso"])=={k:r[k] for k in a}
                      and r["contratto"]==firme[dest,a["uso"]],"richiesta storica")
    politica = leggi_json(b/"politica.json")
    esigi(politica["batch"]==1 and politica["greedy"] and politica["cache"] and
          politica["testa"]=="oracle_exact","politica")
    usi = [r for r in usi if r["condizione"] in STORICI]
    esigi(Counter(r["condizione"] for r in usi)==STORICI,"456")
    keys = {r["id"]:r for f in files for r in leggi(base/f)}
    esigi(all(keys[r["id"]]==r for r in leggi(d/"chiavi.jsonl")),"chiavi algebriche")
    return usi,coppie,keys,politica


def controlli(d):
    esigi(P.sha256_file(d/"controlli-ce.jsonl")==CE,"controlli")
    ce = leggi(d/"controlli-ce.jsonl")
    ident = lambda r:r["id"]
    esigi(sorted([dict(r,split="controllo") for r in ce],key=ident)==
          sorted([r for r in leggi(d/"ce.jsonl") if r["split"]=="controllo"],key=ident),"split CE")
    casi = Counter()
    for r in ce:
        h,info = D.prof.verifica(r)
        esigi(info==r["meta"]["analisi"] and h==r["famiglia"],"verifica CE")
        casi[info["caso"]] += 1
    esigi(casi=={k:4 for s in D.CASI.values() for k in s},"sottocasi CE")
    return ce


def scegli(coppie,fam):
    """Nessun valore di cella né risposta. Blocchi 2×2 per posizione."""
    def sort(g,k):
        return D.ordina(g,"assegna/"+k,lambda x:x,"sviluppo")
    dist,calc = [],[]
    for j in range(16):
        for lista,ordine in ((dist,j%2),(calc,j//2%2)):
            f, = [f["famiglia"] for f in fam if f["pos"]==j and f["permutata"]==ordine]
            lista.append(f)
    for t in ("conteggio","urne"):
        ids = sort([r["id"] for r in coppie if r["procedura"]==t],t)
        js = sort([j for j in range(16) if j//4%2==int(t=="urne")],t+"/posizioni")
        for j,i in zip(js,ids,strict=True):
            dist[j] = dict(pos=j,id=i,procedura=t,famiglia=dist[j])
    calcoli = [dict(pos=j,famiglia=f,op="+-"[j//4%2],scambia=bool(j//8%2)) for j,f in enumerate(calc)]
    esigi(len({r["id"] for r in dist})==16 and len({r["famiglia"] for r in dist}&set(calc))==8,
          "trasferimento")
    return dist,calcoli


def cieco(k,r):
    t,q = r["compito"],r["domanda"]
    breve = I.K.breve(I.modalita_v2(t,q))
    limite = (64 if k=="ordinata" else 128) if breve else 3072
    return dict(id=r["id"],uso=k+"/"+r["id"],condizione=k,compito=t,domanda=q,png=r["png"],
                firma=impronta([q,t,r["png"],limite]),limite=limite,inizio=False)


def simbolico(a,b,op):
    if op not in ("+","-"):
        raise ValueError("operazione")
    if not all(isinstance(t,str) and re.fullmatch(r"[1-9][0-9]{2}",t.strip()) for t in (a,b)):
        return None
    return int(a)+int(b) if op=="+" else int(a)-int(b)


def voto_lungo(s,gold,eos):
    if not eos or s.count("\\boxed")!=1 or s.count("<think>")!=1 or s.count("</think>")!=1:
        return None
    m = re.fullmatch(r"\s*<think>\s*\S.*?</think>\s*\\boxed\{(-?\d+(?:/[1-9]\d*)?)\}\s*",s,re.S)
    return m[1]==str(gold) if m else None


def voto_breve(s,gold,eos):
    if not eos or not isinstance(s,str) or not re.fullmatch(r"[1-9][0-9]{2}|left|right|above|below",s.strip()):
        return None
    return s.strip()==gold


def valuta(a,b,op,valori,integrata,premesse):
    x = simbolico(a,b,op)
    y = simbolico(*map(str,valori),op)
    esigi(y is not None,"chiave illeggibile")
    esatte = x is not None and [int(a),int(b)]==valori
    return dict(lettura=esatte,simbolico=x,compensazione=x==y and not esatte,
                integrata=voto_lungo(integrata[0],y,integrata[1]),
                premesse=voto_lungo(premesse[0],y,premesse[1]))


def separa(lotti,usi,keys):
    train = [r for l in lotti for r in l]
    hashes = {x["png"] for x in usi if isinstance(x["png"],str)}
    fam = {r["famiglia"] for r in keys.values()}
    dom = {r["domanda"] for r in usi if r["compito"].startswith("testo/")}
    esigi(not hashes.intersection({r[k] for r in train for k in ("png","donatore") if r.get(k)})
          and not fam.intersection({r["famiglia"] for r in train})
          and not dom.intersection({r["domanda"] for r in train if r["fonte"]=="testo"})
          and not {x["id"] for x in usi}.intersection({r["id"] for r in train}),"sovrapposizione")
    return dict(png=len(hashes),famiglie=len(fam),domande_testuali=len(dom))


def prepara(cont,rep,bat,base,dati,out,lotti):
    storici,coppie,stor,politica = storico(cont,rep,bat,base)
    d = cont/"33746"
    ce = controlli(d)
    dev = leggi(dati/"sviluppo.jsonl")
    fam = [f for f in leggi(dati/"famiglie.jsonl") if f["split"]=="sviluppo"]
    tab = {f["famiglia"]:f for f in fam if f["tipo"]=="tabella"}
    esigi(len(tab)==32 and sum(f["riga"] for f in tab.values())==16 and
          Counter(f["iniziale"] for f in fam if f["tipo"]=="spazio")==dict(left=8,right=8,above=8,below=8),
          "quote")
    privi = [{k:x[k] for k in ("pos","permutata","famiglia")} for x in tab.values()]
    dist,calc = scegli(coppie,privi)
    esigi((dist,calc)==scegli([dict(id=x["id"],procedura=x["procedura"]) for x in reversed(coppie)],
                             privi[::-1]),"scelta dipendente")
    richieste = {r["uso"]:r for r in storici}
    keys = {r["uso"]:stor[r["id"]] for r in storici}
    def nuovo(k,r,chiave=None):
        x = cieco(k,r)
        esigi(x["uso"] not in richieste,"ID riusato")
        richieste[x["uso"]] = x
        keys[x["uso"]] = r if chiave is None else chiave
        return x
    for r in dev:
        nuovo("letture" if r["tipo"]=="tabella" else "spazio",r)
    for r in ce:
        nuovo("ce",r)
    for a in dist:
        puro = richieste["puro/"+a["id"]]
        for j,h in enumerate(tab[a["famiglia"]]["png"]):
            i = D.seme("sviluppo","trasferimento",a["id"],h,puro["domanda"])[:24]
            nuovo("trasferimento",dict(puro,id=i,png=h),dict(stor[a["id"]],puro=a["id"],
                  tabella=a["famiglia"],membro=j))
    join = []
    for a in calc:
        s = tab[a["famiglia"]]
        for h,g in zip(s["png"],s["spec"],strict=True):
            letture = [r for r in dev if r["png"]==h]
            esigi(len(letture)==2 and all(D.leggi_cella(g,r["domanda"][5:-1])==int(r["risposta"])
                  for r in letture),"indirizzi")
            if a["scambia"]:
                letture.reverse()
            record = dict(png=h,letture=[r["id"] for r in letture],op=a["op"])
            for k in ("integrata","premesse"):
                r = D.calcolo(a["famiglia"],h,g,a["pos"],s["altro"],a["op"],a["scambia"],k=="premesse")
                esigi(list(map(int,[u["risposta"] for u in letture]))==r["meta"]["valori"] and
                      D.B.box(simbolico(*(u["risposta"] for u in letture),a["op"]))==r["risposta"],"calcolo")
                record[k] = nuovo(k,D.identita(r,k,"sviluppo"))["id"]
            join.append(record)
    esigi(Counter(r["condizione"] for r in richieste.values())=={**STORICI,**NUOVI},"760 usi")
    nuovi = D.ordina(list(richieste.values())[456:],"ordine",lambda r:r["uso"],"sviluppo")
    usi = storici+nuovi
    tr = []
    vis = {r["id"]:r for r in leggi(d/"visibili.jsonl")}
    for j,x in enumerate(D.ordina(coppie,"piccolo",lambda r:r["id"],"sviluppo")[:4]):
        i = x["membri"][j%2]
        tr.extend(richieste[k+"/"+n] for k,n in (("puro",x["id"]),("estranea-"+str(j%2),x["id"]),("somma",i)))
        for k,t in (("ordinata","lettura"),("estrazione","estrazione")):
            r = cieco(k,dict(id=i,domanda=vis[i][k],compito="algebra/"+t,png=vis[i]["png"]))
            tr.append(r)
            keys[r["uso"]] = stor[i]
    tr.extend(richieste["letture/"+r["id"]] for r in dev[:4])
    esigi(len(set(x["uso"] for x in tr))==24,"traiettoria")
    count = separa(lotti,usi,keys)
    for k,v in (("cieco",usi),("traiettoria",tr),("J",coppie),("trasferimento",dist),
                ("calcoli",calc),("operandi",join),("chiavi",[dict(uso=u,chiave=c) for u,c in keys.items()])):
        scrivi(out/(k+".jsonl"),v)
    P.write_new_json(out/"politica.json",politica)
    P.write_new_json(out/"criteri.json",leggi_json(Path("config/architetture_sviluppo.json")))
    return dict(usi=len(usi),firme=len({r["firma"] for r in usi}),pure=len({r["firma"] for r in usi
                if r["png"] is None}),traiettoria=len(tr),separazione=count,cieco=P.sha256_file(out/"cieco.jsonl"))


def ingressi(procs,cont,rep,dati,out,ctx):
    firme = {(a["via"],a["uso"]):a["contratto"] for a in leggi(rep/"33918/firme-sviluppo.jsonl")}
    usi = {r["uso"]:r for f in ("cieco","traiettoria") for r in leggi(out/(f+".jsonl"))}
    trasferiti = {x["id"] for x in leggi(out/"trasferimento.jsonl")}
    for via,proc in procs.items():
        risultati,imm,puri = {},{},{}
        for u,r in usi.items():
            k = r["condizione"]
            archivio = cont/"33746" if k not in NUOVI else dati
            t = I.modalita_v2(r["compito"],r["domanda"])
            modo = ("altri" if r["limite"]==128 else "puro" if not r["png"] else "somma") if k in NUOVI else k
            _,sig = L.ingresso(proc,dict(r,dest=via+"-copia",condizione=modo,compito=t),archivio,ctx)
            risultati[u] = sig
            if k in STORICI:
                esigi(firme[via,u]==sig,"firma storica "+u)
            if k=="puro" and r["id"] in trasferiti:
                puri[r["domanda"]] = sig["residuo"]
            if k in ("letture","trasferimento","integrata"):
                h = r["png"]
                v = {p:sig["lotto"][p] for p in ("pixel_values","spatial_shapes","pixel_attention_mask")}
                esigi(imm.setdefault(h,v)==v,"pixel o griglia diversi")
            if k=="trasferimento":
                esigi(puri[r["domanda"]]==sig["residuo"],"distrattore testuale")
        esigi(len(imm)==64 and len(puri)==16,"trasferimento incompleto")
        P.write_new_json(out/("richieste-"+via+".json"),risultati)
