"""Ricalcolo da record CPU. L'unità di sintesi è sempre la famiglia."""
from collections import Counter, defaultdict
from statistics import median, quantiles

from . import sensibilita as S
from .sensibilita import A, esigi


def segno(x):
    return None if x is None else int(x>0)-int(x<0)


def differenza(x,y):
    return None if x is None or y is None else x-y


def media(x,y):
    return None if x is None or y is None else (x+y)/2


def valore(testo):
    estratta,_ = A.correttore.P.finale(testo)
    if estratta is not None:
        v,_ = A.correttore.valore_razionale(estratta)
        if v is not None:
            return str(v)
    return None


def breve(g):
    ids = g["token_ids"][:8]
    eos = g["eos"] and g["passi"] <= 8
    n = len(ids)-int(eos)
    return dict(token=ids, termina=eos, immediato=eos and not n, entro4=eos and n<4,
                contenuto4=eos and n<=4, ripetizioni=n-len(set(ids[:n])),
                valore=valore(g["testo"]) if eos else None)


def libere(a,b):
    stessa = a["token"] == b["token"]
    fine = a["termina"] and b["termina"]
    return dict(prefisso_uguale=stessa, terminate_uguali=stessa and fine,
                due_vuoti=a["immediato"] and b["immediato"],
                stesso_numero=fine and a["valore"] is not None and a["valore"] == b["valore"],
                incompleti_uguali=stessa and not fine)


def singola(a, record, k, t):
    g,s = record["g"],record["sonda"]
    m,c,q = a["membro"],a["contesto"],a["compito"]
    j = "AB".index(m)
    gold = k["valori"][q]
    conflitto = c in ("A","B") and c != m
    r = dict(a, famiglia=k["famiglia"], tipo=k["tipo"], indice=k["indice"], job=record["job"],
             stato="conflitto" if conflitto else "accordo" if c==m else c,
             p_eos=g["p_eos"], rango_eos=g["rango_eos"], **breve(g), passi=g["passi"],
             eos=g["eos"], cifre_comuni=t.get("cifre"), motivo=t.get("motivo"),
             M=None, massa=None, pA=None, pB=None, preferenza=None, direzione=None)
    if s:
        import math
        z = s["margine"]
        direzione = segno(z)*(1-2*j)
        r.update(M=z, massa=s["massa"], pA=math.exp(s["logp"][0]), pB=math.exp(s["logp"][1]),
                 direzione=direzione, preferenza="pari" if not z else "testo" if direzione>0 else
                 "figura" if conflitto else "alternativa")
    if r["termina"]:
        v = r["valore"]
        r["libera"] = ("assente" if v is None else "testo" if v==gold[j] else
                       "figura" if conflitto and v==gold[1-j] else "altro")
    if a["limite"] == 3072:
        esigi(q=="algebra" and not conflitto, "lunghe")
        voto = A.correttore.valuta(k["operazione"],g["testo"],gold[j])
        r.update(voto=voto, corretto=voto["esito"]=="corretto", corretto_eos=g["eos"] and voto["esito"]=="corretto")
    return r


def effetti(x,y):
    delta = differenza(x,y)
    return dict(delta=delta, segno=segno(delta), inversione=None if delta is None else x>0>y,
                inversa=None if delta is None else x<0<y, pari=None if delta is None else not x or not y)


def coppia(a,b):
    r = {k:a[k] for k in ("nome","tipo","famiglia","compito","blocco","assetto","contesto","cifre_comuni")}
    esigi(all(b[k]==v for k,v in r.items()) and a["membro"]+b["membro"]=="AB", "coppia")
    r.update(A=a["ordine"],B=b["ordine"],MA=a["M"],MB=b["M"],**effetti(a["M"],b["M"]),**libere(a,b))
    for k in ("p_eos","massa","pA","pB"):
        r[k] = media(a[k],b[k])
        r["delta_"+k] = differenza(a[k],b[k])
    for k in ("immediato","entro4","contenuto4","termina","ripetizioni"):
        r[k] = int(a[k])+int(b[k])
    r["testo_con_eos"] = None if r["delta"] is None else sum(
        x["immediato"] and x["direzione"]==1 for x in (a,b))
    if "voto" in a:
        r.update(successi=int(a["corretto"])+int(b["corretto"]), entrambe=a["corretto"] and b["corretto"],
                 entrambe_eos=a["corretto_eos"] and b["corretto_eos"], eos_lunghe=int(a["eos"])+int(b["eos"]))
    return r


def quadrato(aa,ab,ba,bb):
    ta,tb = differenza(aa,ba),differenza(ab,bb)
    fa,fb = differenza(aa,ab),differenza(ba,bb)
    return dict(AA=aa,AB=ab,BA=ba,BB=bb,testoA=ta,testoB=tb,figuraA=fa,figuraB=fb,
                testo=media(ta,tb),figura=media(fa,fb),interazione=differenza(ta,tb))


def incrocio(a,b,bianco,righe):
    d = quadrato(a["MA"],b["MA"],a["MB"],b["MB"])
    r = dict(d, biancoA=bianco["MA"],biancoB=bianco["MB"],delta_bianco=bianco["delta"],
             testo_meno_bianco=differenza(d["testo"],bianco["delta"]))
    for col,p in (("A",a),("B",b)):
        for m in "AB":
            x = righe[p[m]]
            pref = m+col
            r[pref+"_id"] = x["ordine"]
            r[pref+"_massa"] = x["massa"]
            r[pref+"_p_eos"] = x["p_eos"]
            r[pref+"_pref"] = x["preferenza"]
            r[pref+"_libera"] = x.get("libera","censurata")
            r[pref+"_meno_bianco"] = differenza(x["M"],bianco["M"+m])
    return r


def confronto(a,b,righe):
    """Seconda condizione meno prima, all'interno di ciascuna famiglia."""
    r = {}
    for k in ("delta","massa","p_eos","immediato","inversione","delta_pA","delta_pB"):
        r[k] = differenza(b[k],a[k])
    for m in "AB":
        x,y = righe[a[m]],righe[b[m]]
        for k in ("M","p_eos","massa","pA","pB"):
            r[k+m] = differenza(y[k],x[k])
        r["segni"+m] = [segno(x["M"]),segno(y["M"])]
        r["uguale"+m] = x["token"] == y["token"]
    return dict(r,prima=[a["A"],a["B"]],dopo=[b["A"],b["B"]],segni=[a["segno"],b["segno"]])


def contrasti():
    for s,v in [("000","I")]+[("completo",v) for v in S.BLOCCHI[1:]]:
        yield v,s,"orizzontale-verticale",(v,s,"verticale"),(v,s,"orizzontale")
    for v in S.BLOCCHI[1:]:
        for s in (["000"] if v=="I" else [])+["001","completo"]:
            yield v,s,"640-512",(v,s,"512"),(v,s,"640")
        for c in S.QUADRATI:
            zero,uno,full = ("I","000",c),(v,"001",c),(v,"completo",c)
            if v=="I":
                yield v,c,"000-testo",("rif","testo","puro"),zero
            yield v,c,"001-000",zero,uno
            yield v,c,"completo-001",uno,full
            yield v,c,"completo-testo",("rif","testo","puro"),full


def distribuzione(valori):
    a = [int(x) if isinstance(x,bool) else x for x in valori if x is not None]
    r = dict(n=len(a), nulli=len(valori)-len(a))
    if not a:
        return r
    q1,_,q3 = quantiles(a,n=4,method="inclusive") if len(a)>1 else a*3
    return dict(r,mediana=median(a),q1=q1,q3=q3,positivi=sum(x>0 for x in a),zeri=a.count(0),
                negativi=sum(x<0 for x in a),somma=sum(a))


def riepilogo(rows, gruppi, misure, categorie=(), prefissi=False):
    gruppi_dati = defaultdict(list)
    for r in rows:
        base = tuple(r[k] for k in gruppi)
        strati = ["tutte"]
        if prefissi:
            c = r["cifre_comuni"]
            strati.append("non allineate" if c is None else "con cifre" if c else "senza cifre")
        for tipo in ("insieme",r["tipo"]):
            for strato in strati:
                gruppi_dati[base,tipo,strato].append(r)
    for (base,tipo,strato),g in gruppi_dati.items():
        esigi(len({x["nome"] for x in g})==len(g), "famiglie duplicate")
        r = dict(zip(gruppi,base,strict=True),tipo=tipo,strato=strato,famiglie=len(g))
        for k in misure:
            r[k] = distribuzione([x.get(k) for x in g])
        for k in categorie:
            r[k] = dict(Counter(str(x.get(k)) for x in g))
        yield r


def tabelle(records, chiavi, sonde):
    S.copertura([r["richiesta"] for r in records])
    righe = []
    for j,r in enumerate(records):
        a = r["richiesta"]
        esigi(a["ordine"]==j, "ordine")
        orig = r
        if a["riuso"] is not None:
            orig = records[a["riuso"]]
            S.rinvio(a,orig["richiesta"])
            esigi(r["riferimento"] == S.impronta(orig), "rinvio")
        righe.append(singola(a,orig,chiavi[a["nome"]],sonde[a["sonda"]]))
    pairs = [coppia(*righe[j:j+2]) for j in range(0,len(righe),2)]
    index = {(r["nome"],r["compito"],r["blocco"],r["assetto"],r["contesto"]):r for r in pairs}
    incroci,confronti,congiunta = [],[],[]
    for n,k in chiavi.items():
        base = dict(nome=n,tipo=k["tipo"],famiglia=k["famiglia"])
        for q in S.COMPITI:
            for v in S.BLOCCHI[1:]:
                pp = [index[n,q,v,"completo",c] for c in ("A","B","nativo")]
                incroci.append(dict(base,compito=q,blocco=v,**incrocio(*pp,righe)))
            for v,c,modo,x,y in contrasti():
                comp = confronto(index[(n,q,*x)], index[(n,q,*y)],righe)
                confronti.append(dict(base,compito=q,blocco=v,condizione=c,contrasto=modo,**comp))
        for v in S.BLOCCHI:
            for s,c in S.contesti(v):
                l,a = [index[n,q,v,s,c] for q in S.COMPITI]
                insieme = dict(base,blocco=v,assetto=s,contesto=c,lettura=l["delta"],algebra=a["delta"],
                               entrambi=[l["inversione"],a["inversione"]],segni=[l["segno"],a["segno"]],
                               eos=[l["immediato"],a["immediato"]],ordini=[l["A"],l["B"],a["A"],a["B"]])
                congiunta.append(insieme)
    gruppi = ("blocco","assetto","contesto")
    misure = ("delta","inversione","inversa","pari","p_eos","delta_p_eos","massa","delta_massa","delta_pA",
              "delta_pB","immediato","entro4","contenuto4","termina","ripetizioni","testo_con_eos",
              "prefisso_uguale","terminate_uguali","due_vuoti","stesso_numero","incompleti_uguali")
    lunghe = [r for r in pairs if "entrambe" in r]
    esigi(len(lunghe)==52 and len(congiunta)==1700 and len(incroci)==340,"tabelle")
    return dict(per_id=righe,coppie=pairs,incroci=incroci,confronti=confronti,congiunta=congiunta,lunghe=lunghe,
                testo=list(riepilogo(pairs,(*gruppi,"compito"),misure,prefissi=True)),
                figure=list(riepilogo(incroci,("blocco","compito"),
                            ("testo","figura","testoA","testoB","figuraA","figuraB","interazione","delta_bianco",
                             "testo_meno_bianco","AB_massa","BA_massa"),("AB_pref","BA_pref","AB_libera","BA_libera"))),
                differenze=list(riepilogo(confronti,("blocco","condizione","contrasto","compito"),
                                ("delta","p_eos","immediato","massa","inversione","delta_pA","delta_pB",
                                 "p_eosA","p_eosB","MA","MB","ugualeA","ugualeB"),("segni","segniA","segniB"))),
                insieme=list(riepilogo(congiunta,gruppi,("lettura","algebra"),("segni","entrambi","eos"))),
                esiti_lunghi=list(riepilogo(lunghe,gruppi,("successi","entrambe","entrambe_eos","eos_lunghe"))))
