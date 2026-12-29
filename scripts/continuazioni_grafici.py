"""Pilota di trasferimento. La selezione non riceve risposte di modelli."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import math

import matrice_pannello as M
import prevenzione_dati as D
from matrice_pannello import G, C, P, esigi, leggi, leggi_json, scrivi, TIPI, valore

CONFIG = Path("config/continuazioni_dati.json")
CFG = leggi_json(CONFIG)
PARTI = ("train", "fuori")


def firma(*args):
    return C.impronta([CFG["seme"], *args])


def originale(root, job, nome):
    d = root/str(job)
    f = d/nome
    esigi(P.sha256_file(d/"indice.json") == CFG[f"indice{job}"], "indice "+str(job))
    idx = leggi_json(d/"indice.json")
    x = idx["files"][nome]
    esigi(idx["ok"] and idx["job"] == str(job) and not f.is_symlink() and f.stat().st_size == x["bytes"]
          and P.sha256_file(f) == x["sha256"], nome)
    return leggi_json(f)


def origini(root, pannello, out):
    freq = M.repertori(root)
    rows = leggi(root/"33486/geometrie.jsonl")
    esigi(leggi(root/"33486/calendario.jsonl") ==
          [dict(g=r["geometria"], turno=j, bit=b) for r,j,b in D.calendario(rows)], "ordine storico")
    vecchie = originale(pannello, 33636, "pannello/future.json")
    usati = set(vecchie)
    esigi(sorted(usati) == vecchie and len(usati) == 90867, "unione 33636")
    # Solo indici disponibili, senza riaprire i pannelli.
    rs = M.D.verifica(root, 33485)
    meta = M.D.verifica(root, 33487, "metadati.jsonl")
    esigi(rs["job"] == "33485" and meta["job"] == "33487", "riserve")
    png = {"png/"+v for k,v in rs["file"].items() if k.endswith(".png")}
    png.update("png/"+r["png"] for r in leggi(root/"33487/metadati.jsonl"))
    esigi(png <= usati, "riserve tecniche e sviluppo")
    for t,n,y in M.PROTOCOLLO["prova_mac"]+M.PROTOCOLLO["sonda_preliminare"]:
        a = G.campiona(f"matrice/{M.SEME}/tecnica/{t}/{n}", True if t == "pendenza" else None)
        esigi((C.indici(a) | C.indici(G.controfattuale(a,t,y))) <= usati, "fixture matrice")
    usati.update(CFG["tecnica_mac"])
    for i in fixture():
        usati.update(C.indici(i))
    storico = []
    for r in rows:
        i = G.da_specifica(r["specifica"])
        esigi(C.indici(i) | {"png/"+r["png"]} <= usati, "33486")
        storico.append(dict(g=r["geometria"], **{t:misure(i,t) for t in TIPI}))
    scrivi(out/"storico.jsonl", storico)
    P.write_new_json(out/"esclusioni.json", sorted(usati))
    return freq, usati


def fixture():
    # Due famiglie tecniche, riservate anche se si cambiano lettere e stile.
    for i,t,y in [(G.Istanza((1,-3),(-2,6),(-2,-5),(1,1)), "apertura", 3),
                  (G.Istanza((-3,-3),(1,1),(0,6),(4,-6)), "pendenza", -5)]:
        yield i
        yield G.controfattuale(i,t,y)


def misure(i,t):
    a = t == "apertura"
    p,q = (i.V,i.P) if a else (i.A,i.B)
    dx,dy = (v-u for u,v in zip(p,q))
    den = dx**2 if a else dx
    v = valore(i,t)
    ordine = i.lettere[:2] if a else i.lettere[2:]
    return dict(valore=str(v), modulo=str(abs(v)), segno=int(v>0), intero=v.denominator==1,
                dx=dx, dy=dy, grezzo=den, ridotto=v.denominator, mcd=math.gcd(dy,den),
                distanza=math.hypot(dx,dy), ordine=list(ordine), rapporto=f"{dy}/({den})",
                espressione=f"({dy})/({dx})"+("^2" if a else ""),
                somma_intera=i.somma().denominator==1, prodotto_intero=i.prodotto().denominator==1)


def classe(m):
    return m["intero"], m["segno"], m["mcd"]>1, m["somma_intera"]


def assegna(t, supporto):
    """supporto per modulo senza separare i due segni. Blocchi locali disgiunti."""
    ret = {}
    for intero in (False,True):
        vals = [q for q in supporto if (q.denominator==1)==intero]
        vals.sort(key=lambda q:(supporto[q].bit_length(),q.denominator,supporto[q],q))
        for j in range(0,len(vals),2):
            blocco = f"{t}-{int(intero)}-{j//2}"
            fase = int(firma("allocazione",blocco),16)%2
            for b,q in enumerate(vals[j:j+2]):
                ret[str(q)] = dict(blocco=blocco, parte=PARTI[b^fase], geometrie=supporto[q])
    return ret


def parte(i,t,freq,alloc):
    q = valore(i,t)
    return "storico" if q in freq[t] else alloc[t][str(abs(q))]["parte"]


def train_ok(i,freq,alloc):
    esigi(all(parte(i,t,freq,alloc)!="fuori" for t in TIPI), "modulo escluso")


def registra(usati, markers):
    esigi(not usati.intersection(markers), "parentela o collisione di split")
    usati.update(markers)


def indici(i,h):
    return C.indici(i) | {"png/"+h, "fatti/"+C.impronta(G.premesse(i))}


def sonda(i,t):
    m = misure(i,t)
    return f"Given dy = {m['dy']} and dx = {m['dx']}, compute " + (
        "a = dy/(dx)^2." if t=="apertura" else "m = dy/dx.")


def controlla_split(split, origine):
    esigi(split==origine, "derivato nello split errato")


def coppia(a,b,t,freq,attesi):
    M.coppia(a,b,t,freq,M.SENSIBILE[t])
    esigi(attesi==[M.gold(a),M.gold(b)], "gold alterato")


def ricerca(arg):
    t,lo,hi,freq,usati = arg
    scarti = Counter()
    if t=="storico":
        rows = []
        for n in range(lo, hi):
            key = f"continuazioni/{CFG['seme']}/storico/{n}"
            i = G.campiona(key)
            if not i:
                scarti["campionamento"] += 1
            elif err := G.problemi_matematici(i):
                scarti[err[0]] += 1
            elif C.indici(i)&usati:
                scarti["esclusa"] += 1
            else:
                rows.append((key,None,i,i))
    else:
        rows = [(k,y,a,b) for _,(k,y,a,b,*_) in M.candidati(
            t,"continuazioni-"+str(CFG["seme"]),hi,freq,usati,scarti,lo)]
    return rows,scarti


def supporto(pool,out,freq,usati):
    raccolta, stat, alloc = {}, {}, {}
    passo = CFG["blocco_cpu"]
    for t in (*TIPI,"storico"):
        n = CFG["basi_storiche" if t=="storico" else "basi_per_tipo"]
        rows, scarti = [], Counter()
        for r,c in pool.map(ricerca,[(t,j,min(j+passo,n),freq,usati) for j in range(0,n,passo)]):
            rows.extend(r)
            scarti.update(c)
        raccolta[t] = rows
        stat[t] = dict(basi=n, candidati=len(rows), scarti=scarti)
        if t!="storico":
            geo, classi = defaultdict(set), defaultdict(Counter)
            for _,_,a,b in rows:
                q = abs(valore(b,t))
                geo[q].add(G.digest_geometria(b))
                classi[str(q)][str(classe(misure(b,t)))] += 1
            stat[t]["classi"] = classi
            alloc[t] = assegna(t,{q:len(v) for q,v in geo.items()})
        print("supporto", t, len(rows), flush=True)
    P.write_new_json(out/"supporto.json",stat)
    P.write_new_json(out/"assegnazione.json",alloc)
    return raccolta, leggi_json(out/"assegnazione.json")


def ordine(rows,t):
    strati = defaultdict(list)
    for k,y,a,b in rows:
        m = misure(b, "apertura" if t=="storico" else t)
        strati[m["valore"],m["mcd"]>1].append((firma(k,y),k,y,a,b))
    return [r[2:] for r in sorted((j,*x) for s in strati.values() for j,x in enumerate(sorted(s)))]


def disegna(istanze):
    png = []
    for j,i in enumerate(istanze):
        err,raw = M.R.D.disegna(i)
        if err:
            return str(j)+" "+err.split(":")[0], []
        png.append(raw)
    return "",png


def seleziona(pool,rows,t,sviluppo,quota,usati,*,limite=None,priorita=None):
    """Valuta serie fisse, commette in ordine, mai nell'ordine di fine worker."""
    limite = limite or CFG["limite_disegni_per_tipo" if sviluppo else "limite_disegni_train_per_tipo"]
    coda = ordine(rows,t)
    if priorita:
        coda.sort(key=priorita)
    coda = iter(coda)
    scarti, validi, n = Counter(), [], 0
    while n<limite and len(validi)<quota:
        batch = []
        for k,y,a,b in coda:
            xs = [a,b] if sviluppo else [b]
            if any(C.indici(i)&usati for i in xs):
                scarti["parentela prima"] += 1
                continue
            batch.append((k,y,xs))
            if len(batch)==min(CFG["serie"],limite-n):
                break
        if not batch:
            break
        n += len(batch)
        for (k,y,xs),(err,png) in zip(batch,pool.map(disegna,[z[2] for z in batch]),strict=True):
            if err:
                scarti[err] += 1
                continue
            hashes = [sha256(p).hexdigest() for p in png]
            markers = set().union(*(indici(i,h) for i,h in zip(xs,hashes)))
            fam = C.famiglia(xs)
            markers.add("coppia/"+fam)
            if markers&usati or len(set(hashes))!=len(xs):
                scarti["collisione"] += 1
                continue
            if len(validi)==quota:
                scarti["finita quota nella serie"] += 1
                continue
            registra(usati,markers)
            validi.append((dict(chiave=k,y=y,famiglia=fam,impronte=sorted(markers),png=hashes,
                                specifiche=list(map(G.specifica,xs))),png))
    stat = dict(pool=len(rows),prove=n,ammessi=len(validi),scarti=scarti)
    print(t,sviluppo,stat,flush=True)
    return validi,stat


def appaia(rose):
    usi = Counter()
    def costo(u,v):
        a,b = (r["misure"] for r in (u,v))
        return (*(x!=y for x,y in zip(classe(a),classe(b))),
                usi[a["modulo"]]+usi[b["modulo"]], abs(a["ridotto"]-b["ridotto"]),
                firma(u["famiglia"],v["famiglia"]))
    a,b = [list(rose[p]) for p in PARTI]
    for _ in range(min(len(a),len(b),CFG["famiglie_per_parte"])):
        x,y = min(((x,y) for x in a for y in b),key=lambda p:costo(*p))
        a.remove(x)
        b.remove(y)
        usi.update(r["misure"]["modulo"] for r in (x,y))
        yield x,y


def salva_png(out,h,raw):
    with (out/"png"/(h+".png")).open("xb") as f:
        f.write(raw)


def grafici(pool,root,pannello,out):
    (out/"png").mkdir()
    freq,usati = origini(root,pannello,out)
    raccolta,alloc = supporto(pool,out,freq,usati)
    fam,vis,keys,riserva,stat = [],[],[],[],{}
    for t in TIPI:
        rose = {}
        for p in PARTI:
            rows = [r for r in raccolta[t] if parte(r[3],t,freq,alloc)==p]
            validi,stat[t+"-"+p] = seleziona(pool,rows,t,True,CFG["rosa_per_parte"],usati)
            rose[p] = []
            for r,png in validi:
                a,b = map(G.da_specifica,r["specifiche"])
                coppia(a,b,t,freq,[M.gold(a),M.gold(b)])
                m = misure(b,t)
                r.update(tipo=t,parte=p,misure=m,blocco=alloc[t][m["modulo"]]["blocco"])
                for h,raw in zip(r["png"],png):
                    salva_png(out,h,raw)
                rose[p].append(r)
        for j,duo in enumerate(appaia(rose)):
            for z,r in enumerate(duo):
                ids = [firma(r["famiglia"],n)[:24] for n in range(2)]
                r.update(ids=ids,abbinamento=j,primario="somma")
                fam.append(r)
                for n,(s,h) in enumerate(zip(r["specifiche"],r["png"])):
                    i = G.da_specifica(s)
                    ident = ids[n^((j+z)%2)]
                    v,k = M.record(i,t,ident,h)
                    fatti = G.premesse(i)
                    domanda = sonda(i,t)
                    usati.add("sonda/"+C.impronta(domanda))
                    vis.append(dict(v,senza_figura={op:fatti+"\n"+G.domanda(i,op) for op in G.ALGEBRICI},
                                    calcolo=domanda))
                    keys.append(dict(k,famiglia=r["famiglia"],nuovo=bool(n),coefficiente=str(valore(i,t)),
                                     misure=misure(i,t),finestra=G.finestra(i),split="sviluppo"))
        riserva.extend(r for p in PARTI for r in rose[p] if "ids" not in r)
    for nome,rows in [("famiglie",fam),("riserve",riserva),("visibili",vis),("chiavi",keys)]:
        scrivi(out/(nome+".jsonl"),sorted(rows,key=lambda r:firma("vis",r.get("id",r.get("famiglia")))))
    train = []
    for t,n in CFG["train"].items():
        rows = [r for r in raccolta[t] if t=="storico" or parte(r[3],t,freq,alloc)=="train"]
        validi,stat["train-"+t] = seleziona(pool,rows,t,False,n,usati)
        for r,(raw,) in validi:
            i = G.da_specifica(r["specifiche"][0])
            train_ok(i,freq,alloc)
            salva_png(out,r["png"][0],raw)
            train.append(dict(r,tipo=t,**{u:misure(i,u) for u in TIPI}))
    scrivi(out/"geometrie.jsonl", sorted(train,key=lambda r:firma("train",r["famiglia"])))
    P.write_new_json(out/"resa.json",stat)
    return usati

def rileggi(out):
    """Riparte dai file. Ricalcola origine, famiglie, supporto pubblicato ed esposizioni."""
    alloc = leggi_json(out/"assegnazione.json")
    freq = {t:set(v) for t,v in zip(TIPI,(G.APERTURE,G.PENDENZE))}
    used = set(leggi_json(out/"esclusioni.json"))
    vis,keys = [M.mappa(out,n) for n in ("visibili","chiavi")]
    sonde,conteggi = defaultdict(list),Counter()
    for nome in ("famiglie","riserve","geometrie"):
        for r in leggi(out/(nome+".jsonl")):
            t = r["tipo"]
            xs = list(map(G.da_specifica,r["specifiche"]))
            base = G.campiona(r["chiave"],True if t=="pendenza" else None)
            ultima = base if t=="storico" else G.controfattuale(base,t,r["y"])
            attese = [ultima] if nome=="geometrie" else [base,ultima]
            esigi(r["specifiche"]==list(map(G.specifica,attese)) and C.famiglia(xs)==r["famiglia"],"origine")
            markers = {"coppia/"+C.famiglia(xs)}
            for i,h in zip(xs,r["png"],strict=True):
                esigi(P.sha256_file(out/"png"/(h+".png"))==h and "png/"+h not in markers,"PNG")
                markers.update(indici(i,h))
            esigi(sorted(markers)==r["impronte"],"impronte")
            registra(used,markers)
            if nome=="geometrie":
                train_ok(ultima,freq,alloc)
                for u in TIPI:
                    m = misure(ultima,u)
                    esigi(m==r[u],"misure")
                    for campo in ("valore","rapporto","espressione"):
                        conteggi[u,campo,m[campo]] += 1
                continue
            coppia(*xs,t,freq,[M.gold(i) for i in xs])
            esigi(parte(ultima,t,freq,alloc)==r["parte"] and r["misure"]==misure(ultima,t),"parte")
            if nome=="riserve":
                continue
            for n,i in enumerate(xs):
                ident = r["ids"][n^((r["abbinamento"]+PARTI.index(r["parte"]))%2)]
                v,k = M.record(i,t,ident,r["png"][n])
                q = sonda(i,t)
                controlla_split(keys[ident]["split"],"sviluppo")
                esigi(vis.pop(ident)==dict(v,calcolo=q,senza_figura={
                    op:G.premesse(i)+"\n"+G.domanda(i,op) for op in G.ALGEBRICI})
                    and keys[ident]==dict(k,famiglia=r["famiglia"],nuovo=bool(n),coefficiente=str(valore(i,t)),
                    misure=misure(i,t),finestra=G.finestra(i),split="sviluppo"),"derivato")
                sonde[q].append((ident,t))
                used.add("sonda/"+C.impronta(q))
    esigi(not vis and len(keys)==sum(map(len,sonde.values())),"copertura sonde")
    return used,[dict(id=x,tipo=t,duplicati=[i for i,_ in group if i!=x],
                      **{k:conteggi[t,k,keys[x]["misure"][k]] for k in ("valore","rapporto","espressione")})
                 for group in sonde.values() for x,t in group]


CONFIG2 = Path("config/continuazioni_v2.json")
V2 = leggi_json(CONFIG2)


def chiave(*args):
    return C.impronta([V2["seme"], *args])


def scala(m):
    return abs(m["dx"]), abs(m["dy"]), abs(m["grezzo"])


def pilota(root, *, png=True):
    """Autentica gli archivi usati. Le copie leggere non sostituiscono il controllo dei PNG."""
    from limite_vl.calibrazione import INDICI
    prec = {}
    for job,h in INDICI.items():
        d = root/job
        f = d/"indice.json"
        esigi(f.resolve()==f and P.sha256_file(f)==h, "indice "+job)
        idx = leggi_json(f)
        esigi(idx["job"]==job and idx["ok"] is True and idx["precedenti"]==prec,"catena")
        prec[job] = h
        for nome,x in idx["files"].items():
            if not png and nome.startswith("png/"):
                continue
            if job=="33652" or nome in ("contratto.json","controlli.json"):
                f = d/nome
                esigi(f.resolve()==f and f.stat().st_size==x["bytes"] and P.sha256_file(f)==x["sha256"],nome)
    base = root/"33652"
    for nome in ("assegnazione","future"):
        esigi(P.sha256_file(base/(nome+".json"))==V2[nome],nome)
    f = CONFIG2.with_name("continuazioni_fixture_mac.txt")
    esigi(P.sha256_file(f)==V2["fixture"],"fixture")
    used = set(leggi_json(base/"future.json"))
    registra(used,set(f.read_text().splitlines()))
    esigi(len(used)==95462,"unione pilota")
    return base,used


def differenze(t, valori):
    # Raggruppare per coefficiente evita di pesare i valori per numero di traslazioni.
    delta = defaultdict(list)
    for v in valori:
        for x in range(-2*G.R,2*G.R+1):
            y = v*(x*x if t=="apertura" else x)
            if x and y.denominator==1 and abs(y)<=2*G.R:
                delta[v].append((x,int(y)))
    return delta


def singoli(arg):
    from fractions import Fraction
    t,lo,hi,alloc,riserva,*nuovo = arg
    opzioni = []
    for u,freq in zip(TIPI,(G.APERTURE,G.PENDENZE)):
        valori = [s*Fraction(k) for k,v in alloc[u].items() if v["parte"]=="train" for s in (-1,1)]
        dd = differenze(u,valori if t==u else freq)
        punti = defaultdict(list)
        for v,ds in dd.items():
            for x,y in ds:
                if (abs(x),abs(y),abs(x*x if u=="apertura" else x)) in riserva[u]:
                    continue
                for a in G.ASCISSE_PUNTI:
                    if a+x not in G.ASCISSE_PUNTI or u=="apertura" and abs(a)>4:
                        continue
                    lim = 5 if u=="apertura" else G.R
                    for b in range(max(-lim,-G.R-y),min(lim,G.R-y)+1):
                        punti[v].append(((a,b),(a+x,b+y)))
        opzioni.append(punti)
    par,rette = opzioni
    coeff = [(a,m) for a in par for m in rette if (m/a).denominator<=2]
    rows = []
    if not coeff:
        return rows
    for j in range(lo,hi):
        k = (seme3("train","singolo",t,j) if nuovo else chiave("singolo",t,j))
        rng = G.synth.rng_for(k)
        a,m = rng.choice(coeff)
        v,p = rng.choice(par[a])
        r,s = rng.choice(rette[m])
        prod = v[0]**2+(v[1]-r[1]+m*r[0])/a
        if prod.denominator>2 or abs(prod)>G.MAX_GOLD:
            continue
        i = G.Istanza(v,p,r,s,rng.choice(("f","g")),tuple(rng.sample(G.LETTERE_CASUALI,4)),G.stile(rng))
        if not G.problemi_matematici(i):
            rows.append((k,None,i,i))
    return rows


def sviluppo_v2(arg):
    t,lo,hi,freq,used = arg
    return [(k,y,a,b) for _,(k,y,a,b,*_) in M.candidati(
        t,"sviluppo-"+str(V2["seme"]),hi,freq,used,Counter(),lo)]


def grafici_v2(pool,base,out,used):
    (out/"png").mkdir()
    alloc = leggi_json(base/"assegnazione.json")
    freq = {t:set(v) for t,v in zip(TIPI,(G.APERTURE,G.PENDENZE))}
    fam,vis,keys,ris,train = [leggi(base/(n+".jsonl")) for n in
                             ("famiglie","visibili","chiavi","riserve","geometrie")]
    esigi((len(fam),len(ris),len(train))==(32,48,168),"pilota")
    for r in fam+ris+train:
        xs = list(map(G.da_specifica,r["specifiche"]))
        if len(xs)==2:
            coppia(*xs,r["tipo"],freq,[M.gold(i) for i in xs])
        else:
            train_ok(xs[0],freq,alloc)
            M.gold(xs[0])
        esigi(set(r["impronte"])<=used,"riuso")
        for h in r["png"]:
            salva_png(out,h,(base/"png"/(h+".png")).read_bytes())
    for r in train:
        r["origine"] = "33652"
    stat = {}
    for t in TIPI:
        n = V2["basi_sviluppo"]
        rows = [r for blocco in pool.map(sviluppo_v2,[(t,j,min(j+20000,n),freq,used)
                 for j in range(0,n,20000)]) for r in blocco if str(abs(valore(r[3],t))) in alloc[t]]
        note = {scala(r[t]) for r in train}
        visti = {r[t]["valore"] for r in train}
        def priorita(m):
            return (scala(m) in note,m["valore"] not in visti)
        rose = {}
        for p in PARTI:
            validi,stat[t+"-"+p] = seleziona(pool,[r for r in rows if parte(r[3],t,freq,alloc)==p],
                t,True,V2["rosa"],used,limite=V2["disegni_sviluppo"],
                priorita=(lambda r:priorita(misure(r[3],t))) if p=="train" else None)
            rose[p] = []
            for r,raw in validi:
                a,b = map(G.da_specifica,r["specifiche"])
                coppia(a,b,t,freq,[M.gold(a),M.gold(b)])
                m = misure(b,t)
                r.update(tipo=t,parte=p,misure=m,blocco=alloc[t][m["modulo"]]["blocco"],origine="v2",
                         finestra=G.finestra(b))
                for h,png in zip(r["png"],raw,strict=True):
                    salva_png(out,h,png)
                rose[p].append(r)
        usi = Counter()
        for j in range(8,8+V2["obiettivo"]):
            if not all(rose.values()):
                break
            def costo(pair):
                a,b = pair
                u,v = a["misure"],b["misure"]
                return (priorita(u),*(x!=y for x,y in zip(classe(u),classe(v))),
                    a["finestra"]!=b["finestra"],usi[u["modulo"]]+usi[v["modulo"]],
                    abs(u["distanza"]-v["distanza"]),chiave(a["famiglia"],b["famiglia"]))
            duo = min(((a,b) for a in rose["train"] for b in rose["fuori"]),key=costo)
            for z,r in enumerate(duo):
                rose[r["parte"]].remove(r)
                usi[r["misure"]["modulo"]] += 1
                ids = [chiave(r["famiglia"],n)[:24] for n in range(2)]
                r.update(ids=ids,abbinamento=j,primario="somma")
                fam.append(r)
                for n,(s,h) in enumerate(zip(r["specifiche"],r["png"])):
                    i = G.da_specifica(s)
                    v,k = M.record(i,t,ids[n^((j+z)%2)],h)
                    q = sonda(i,t)
                    used.add("sonda/"+C.impronta(q))
                    vis.append(dict(v,calcolo=q,senza_figura={op:G.premesse(i)+"\n"+G.domanda(i,op)
                                                             for op in G.ALGEBRICI}))
                    keys.append(dict(k,famiglia=r["famiglia"],nuovo=bool(n),coefficiente=str(valore(i,t)),
                                     misure=misure(i,t),finestra=G.finestra(i),split="sviluppo"))
        ris.extend(r for p in PARTI for r in rose[p])
    for nome,rows in [("famiglie",fam),("riserve",ris),("visibili",vis),("chiavi",keys)]:
        scrivi(out/(nome+".jsonl"),rows)
    riserva = {t:{scala(r["misure"]) for r in fam if r["tipo"]==t and r["parte"]=="train"}
               -{scala(r[t]) for r in train} for t in TIPI}
    P.write_new_json(out/"scale.json",{k:sorted(v) for k,v in riserva.items()})
    for t,quota in V2["train"].items():
        n = V2["tentativi_singoli"]
        rows = [r for blocco in pool.map(singoli,[(t,j,min(j+10000,n),alloc,riserva)
                for j in range(0,n,10000)]) for r in blocco]
        riusi = sum(r["tipo"]==t for r in train)
        validi,s = seleziona(pool,rows,t,False,quota-riusi,used,limite=V2["disegni_train"])
        stat["train-"+t] = dict(s,tentativi=n,riusi=riusi,deficit=quota-riusi-len(validi))
        for r,(raw,) in validi:
            i = G.da_specifica(r["specifiche"][0])
            train_ok(i,freq,alloc)
            M.gold(i)
            salva_png(out,r["png"][0],raw)
            train.append(dict(r,tipo=t,origine="v2",**{u:misure(i,u) for u in TIPI}))
    scrivi(out/"geometrie.jsonl",sorted(train,key=lambda r:chiave("train",r["famiglia"])))
    P.write_new_json(out/"resa.json",stat)


CONFIG3 = CONFIG2.with_name("continuazioni_scienza.json")
SCI = leggi_json(CONFIG3)


def seme3(*args):
    return C.impronta([SCI["seme"],*args])


def spazi(i):
    a,b,c = i.differenza()
    esigi((b,c)==(-2*a*i.h-i.m,a*i.h**2+i.k-i.c) and b*b>4*a*c, "intersezione")
    return dict(curve=(a,i.h,i.k,i.m,i.c),abc=(a,b,c),ab=(a,b),am=(a,i.m),hr=(i.h,i.m/a),
                somma=-b/a,apertura=a,pendenza=i.m,h=i.h,
                **{u+"_"+k:m[k] for u in TIPI for m in [misure(i,u)] for k in ("segno","rapporto","mcd")})


def chiavi(i):
    return {k:" ".join(map(str,v)) if isinstance(v,tuple) else str(v) for k,v in spazi(i).items()}


def frequenze(geo):
    f = defaultdict(Counter)
    for r in geo:
        for k,v in chiavi(G.da_specifica(r["specifiche"][0])).items():
            f[k][v] += 1
    return f


def diversita(geo,famiglie):
    prima,dopo = frequenze(geo[:512]),frequenze(geo)
    esigi([len(prima[k]) for k in ("curve","abc","ab","am","hr","somma")]==[512,491,341,184,182,74],
          "base 33735")
    nuove = {k:len(set(dopo[k])-set(prima[k])) for k in prima}
    # Lo sviluppo entra solo qui, a selezione già chiusa.
    def ricorrenze(f):
        membri = [dict(famiglia=r["famiglia"],png=h,
                    **{k:v in f[k] for k,v in chiavi(G.da_specifica(s)).items()})
                   for r in famiglie for h,s in zip(r["png"],r["specifiche"],strict=True)]
        return dict(membri=membri,famiglie={r["famiglia"]:{k:sum(m[k] for m in membri
                    if m["famiglia"]==r["famiglia"]) for k in f} for r in famiglie})
    dati = {}
    for nome,f in (("prima",prima),("dopo",dopo)):
        dati[nome] = dict(frequenze=f,massimi={k:max(v.values()) for k,v in f.items()},**ricorrenze(f))
    esigi([sum(r[k] for r in dati["prima"]["membri"]) for k in ("hr","somma")]==[110,127],"sviluppo 33735")
    return dict(dati,aggiunte=nuove)


def estensione(pool,base,out,used,geo):
    alloc = leggi_json(base/"assegnazione.json")
    ris = {t:set(map(tuple,v)) for t,v in leggi_json(out/"scale.json").items()}
    esigi(ris==dict(apertura={(3,1,9)},pendenza=set()),"scale")
    n = SCI["tentativi_singoli"]
    freq = frequenze(geo)
    code,stat = {},{}
    for t in SCI["train"]:
        blocchi = [(t,j,min(j+10000,n),alloc,ris,True) for j in range(0,n,10000)]
        code[t] = [(k,i,chiavi(i)) for g in pool.map(singoli,blocchi) for k,_,i,_ in g]
        stat[t] = Counter(tentativi=n,pool=len(code[t]),dominio=n-len(code[t]))
    def costo(r):
        k,_,x = r
        return (freq["hr"][x["hr"]],freq["ab"][x["ab"]],freq["abc"][x["abc"]],
                freq["am"][x["am"]],sum(freq[u][x[u]] for u in
                ("h","apertura_segno","pendenza_segno","apertura_mcd","pendenza_mcd",
                 "apertura_rapporto","pendenza_rapporto")),k)
    while True:
        attivo = False
        for t,quota in SCI["train"].items():
            s = stat[t]
            limite = min(SCI["serie"],SCI["disegni_train"]-s["prove"])
            if s["ammessi"]>=quota or not limite or not code[t]:
                continue
            attivo = True
            batch = []
            code[t].sort(key=costo,reverse=True)
            while code[t] and len(batch)<limite:
                k,i,x = code[t].pop()
                if used&C.indici(i):
                    s["parentela"] += 1
                else:
                    batch.append((k,i,x))
            for (k,i,x),(err,png) in zip(batch,pool.map(disegna,[[i] for _,i,_ in batch]),strict=True):
                s["prove"] += 1
                if err or s["ammessi"]>=quota:
                    s[err or "fine quota"] += 1
                    continue
                raw, = png
                h = sha256(raw).hexdigest()
                fam = C.famiglia([i])
                marks = indici(i,h)|{"coppia/"+fam}
                if used&marks:
                    s["collisione"] += 1
                    continue
                M.gold(i)
                registra(used,marks)
                salva_png(out,h,raw)
                geo.append(dict(chiave=k,y=None,famiglia=fam,impronte=sorted(marks),png=[h],
                                specifiche=[G.specifica(i)],tipo=t,origine="360dec1",
                                **{u:misure(i,u) for u in TIPI}))
                for u,v in x.items():
                    freq[u][v] += 1
                s["ammessi"] += 1
        if not attivo:
            break
    print("grafici",stat,flush=True)
    scrivi(out/"geometrie.jsonl",geo)
    P.write_new_json(out/"resa.json",stat)
    copertura = diversita(geo,leggi(out/"famiglie.jsonl"))
    P.write_new_json(out/"diversita.json",copertura)
    print("aggiunte",copertura["aggiunte"],flush=True)
    esigi(all(copertura["aggiunte"][k]>=n for k,n in SCI["minimi"].items()) and
          all(stat[t]["ammessi"]==n for t,n in SCI["train"].items()),"deficit algebrico")
