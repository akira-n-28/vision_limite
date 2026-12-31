"""Piano A offline. Le famiglie precedono le viste, le assegnazioni precedono la contabilità."""
from collections import Counter, defaultdict
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
from itertools import combinations
from pathlib import Path
import re

from PIL import Image, ImageChops

import continuazioni_dati as B
import continuazioni_profondi as prof
import memoria_dati as MD
from continuazioni_dati import C, D, G, P, esigi, leggi, leggi_json, scrivi, synth, synth_check
from limite_vl.architetture import SEME_A, SVILUPPO
from limite_vl.recupero_c3 import impronta

FUTURE = "f9608c1933abbbe7de4c00e37078c33e1ca92103beb63bc99aa3efda1f502c6f"
QUOTE = dict(mm=6, tabella=1, spazio=1, lettura=2, estrazione=2, figura=2, premesse=1, replay=1)
TESTI = dict(sistema=768, quadratica=256, scorte=512, resto=512,
             statistica=1024, cammini=1024)
CASI = dict(statistica=("iniziale","trasferimento"), cammini=("ordinati","incomparabili"))


def seme(split, *args):
    return impronta([{"train":SEME_A,"sviluppo":SVILUPPO}[split],split,*args])


def ordina(rows, spazio, chiave, split="train"):
    return sorted(rows, key=lambda x:(seme(split,spazio,chiave(x)),chiave(x)))


def identita(r, ruolo, split="train"):
    r["contenuto"] = impronta([r[k] for k in ("png","domanda","compito","risposta","reasoning_content")])
    r.update(split=split, ruolo=ruolo, id=seme(split,"uso",r["famiglia"],r["compito"],
                                              r["png"],r["domanda"],ruolo)[:24])
    return r


def quadratiche(used):
    possibili = []
    for x,y in combinations(range(2,56),2):
        f = impronta(["quadratica",x+y,x*y])
        q = f"Find the larger real root of x^2 - {x+y}x + {x*y} = 0."
        if not {"quadratica/"+f,"testo/"+f,"domanda/"+impronta(q)} & used:
            possibili.append(f)
    return dict(universo=1431,disponibili=len(possibili),firma=impronta(possibili))


def replay(used, stat):
    vietate = {q for _,q,_ in B.recupero_pannelli.procedure()}
    stat["quadratiche"] = quadratiche(used)
    for t,n in TESTI.items():
        for caso in CASI.get(t,(None,)):
            quota = n//(2 if caso else 1)
            s = stat["testo/"+t+"/"+str(caso)] = Counter()
            for j in range(50000):
                if s["ammessi"]==quota:
                    break
                key = seme("train","testo",t,caso,j)
                rng = synth.rng_for(key)
                s["tentativi"] += 1
                dati = getattr(prof,t)(rng,caso,bool(s["ammessi"]%2)) if caso else B.problema(t,rng)
                if not dati:
                    s["dominio"] += 1
                    continue
                q,rag,x = dati
                if q in vietate or str(x) in re.findall(r"\d+",q):
                    s["copia"] += 1
                    continue
                r = B.record(None,"testo","testo/"+t,q,B.box(x),derivazione=rag,indice=j,chiave=key)
                if caso:
                    f,meta = prof.verifica(r)
                    esigi(meta["caso"]==caso and meta["intermedi"]>=3 and meta["catena"]>=2,"dipendenze")
                    r["meta"]["analisi"] = meta
                else:
                    f,_ = B.identita(r)
                r["famiglia"] = f
                marks = B.impronte_testo(r)
                if used & marks:
                    s["equivalenza"] += 1
                    continue
                B.A.registra(used,marks)
                s["ammessi"] += 1
                yield identita(r,"replay")
            s["deficit"] = quota-s["ammessi"]


def indirizzo(s,pos):
    i,j = divmod(pos,4)
    return f"row {s['righe'][i]}, column {s['colonne'][j]}"


def leggi_cella(s,dom):
    a,b = re.fullmatch(r"row ([A-H]), column ([P-W])",dom).groups()
    return int(dict(zip(s["colonne"],dict(zip(s["righe"],s["celle"],strict=True))[a],strict=True))[b])


def calcolo(fam,h,s,pos,cella,op,scambia,puro=False):
    a,b = [indirizzo(s,k) for k in ((cella,pos) if scambia else (pos,cella))]
    x,y = leggi_cella(s,a),leggi_cella(s,b)
    esigi(op in ("+","-") and x!=y,"operandi")
    z = x+y if op=="+" else x-y
    esigi(z-x==y if op=="+" else z+y==x,"verifica inversa")
    q = f"Compute {x} {op} {y}." if puro else f"Compute (value at {a}) {op} (value at {b})."
    rag = ("" if puro else f"The values in order are {x} and {y}. ")+f"{x} {op} {y} = {z}."
    return B.record(fam,"testo" if puro else "tabella","testo/calcolo" if puro else "tabella/calcolo",
                    q,B.box(z),None if puro else h,rag,op=op,scambia=scambia,valori=[x,y])


def tabella(split,n,key):
    rng = synth.rng_for(key)
    gruppo,pos = divmod(n,16)
    i,j = divmod(pos,4)
    dev = split=="sviluppo"
    permuta = gruppo%2
    riga = bool((i+j+permuta)%2 if dev else (gruppo//4)%2)
    d = 1+rng.randrange(3)
    altro = 4*i+(j+d)%4 if riga else 4*((i+d)%4)+j
    rows,cols = list("ABCD"),list("PQRS")
    if permuta:
        for x in (rows,cols):
            while x==sorted(x):
                rng.shuffle(x)
    numeri = list(map(str,rng.sample(range(100,1000),17)))
    s = dict(righe=rows,colonne=cols,celle=[numeri[k:k+4] for k in range(0,16,4)])
    t = deepcopy(s)
    t["celle"][i][j] = numeri[-1]
    raw = [B.griglia(a) for a in (s,t)]
    ims = [Image.open(BytesIO(b)).convert("RGB") for b in raw]
    x,y,u,v = ImageChops.difference(*ims).getbbox()
    esigi(16+(j+1)*96<x<u<16+(j+2)*96 and 16+(i+1)*64<y<v<16+(i+2)*64,"ritaglio")
    hashes = [sha256(b).hexdigest() for b in raw]
    fam,marks = B.marcatori("tabella",[dict(record=a) for a in (s,t)],hashes)
    records = []
    for a,h in zip((s,t),hashes):
        for ruolo,p in (("bersaglio",pos),("invariante",altro)):
            if ruolo=="invariante" and not dev and gruppo//2%2:
                r = calcolo(fam,h,a,pos,altro,"+-"[gruppo//8%2],bool(gruppo//16%2))
                ruolo = "calcolo"
            else:
                addr = indirizzo(a,p)
                val = str(leggi_cella(a,addr))
                esigi(a["celle"][p//4][p%4]==val,"chiave tabella")
                r = B.record(fam,"tabella","tabella/cella","Read "+addr+".",val,h)
            records.append(identita(r,ruolo,split))
    esigi([r["domanda"] for r in records[:2]]==[r["domanda"] for r in records[2:]]
          and records[0]["risposta"]!=records[2]["risposta"] and
          (records[1]["risposta"]==records[3]["risposta"])==(records[1]["ruolo"]=="invariante"),"coppia")
    return dict(pos=pos,altro=altro,riga=riga,permutata=permuta,spec=[s,t],rettangolo=[x,y,u,v],
                famiglia=fam,png=hashes),records,marks,raw


def verso(s,layout,labels,asse):
    elementi = {a["gid"]:a for a in layout["items"]}
    pos = {}
    tr = layout["transform"]
    for p in s["shapes"]:
        k = p["label"]
        lab = elementi["label:"+k]
        x,y,u,v = elementi["shape:"+k]["bbox"]
        l,t,r,b = lab["bbox"]
        esigi(k not in pos and lab["text"]==k and x<l<r<u and y<t<b<v and
              abs((x+u)/2-(tr["x0"]+tr["ux"]*p["cx"]))<.2 and
              abs((l+r)/2-(x+u)/2)<1 and
              abs((t+b)/2-(tr["y0"]+tr["uy"]*(p["cy"]-.1*p["size"])))<1 and abs((t+b)/2-(y+v)/2)<.3*(v-y),"layout etichette")
        pos[k] = (x,y,u,v)
    a,b = (pos[k] for k in labels)
    esigi(a[asse+2]<b[asse] or b[asse+2]<a[asse],"margine")
    return (("left","right"),("above","below"))[asse][int(a[asse]>b[asse])]


def spazio(split,n,key):
    rng = synth.rng_for(key)
    s = synth.make_spec(key,"shapes")
    asse = n%2
    k = ("cx","cy")[asse]
    coppie = [(p,q) for p,q in combinations(s["shapes"],2) if abs(p[k]-q[k])>3.1]
    if not coppie:
        return
    p,q = rng.choice(coppie)
    if (p[k]>q[k]) != bool((n//2%2)^asse):
        p,q = q,p
    a,b = labels = [p["label"],q["label"]]
    rel = ("to the left or to the right of","above or below")[asse]
    domanda = f"Is shape {a} {rel} shape {b}?"
    t = deepcopy(s)
    for z in t["shapes"]:
        z["label"] = {a:b,b:a}.get(z["label"],z["label"])
    raw,gold = [],[]
    for spec in (s,t):
        im,layout = synth.render(spec,layout=True)
        if synth_check.renderer_violations(spec,layout):
            return
        answer = verso(spec,layout,labels,asse)
        raw.append(synth.png_bytes(im))
        gold.append(answer)
    esigi(gold[0]==("left","above","right","below")[n%4] and gold[0]!=gold[1],"inversione")
    hashes = [sha256(b).hexdigest() for b in raw]
    fam,marks = B.marcatori("spazio",[dict(record=a) for a in (s,t)],hashes)
    rows = [identita(B.record(fam,"spazio",("spazio/lato","spazio/verticale")[asse],
                             domanda,g,h),"relazione",split) for g,h in zip(gold,hashes)]
    return dict(asse=asse,etichette=labels,iniziale=gold[0],spec=[s,t],famiglia=fam,png=hashes),rows,marks,raw


def visivi(split,tipo,tot,used,stat,png=None):
    s = stat[split+"/"+tipo] = Counter()
    for n in range(tot):
        for j in range(256):
            key = seme(split,tipo,n,j)
            s["tentativi"] += 1
            dati = (tabella if tipo=="tabella" else spazio)(split,n,key)
            if not dati:
                s["resa"] += 1
                continue
            spec,rows,marks,raw = dati
            if marks & used:
                s["collisione"] += 1
                continue
            B.A.registra(used,marks)
            if png:
                for h,data in zip(spec["png"],raw):
                    with (png/(h+".png")).open("xb") as f:
                        f.write(data)
            s["ammessi"] += 1
            yield dict(spec,tipo=tipo,indice=n,chiave=key,split=split),rows
            break
        else:
            s["deficit"] += 1


def storiche(base,used,stat):
    MD.verifica(base,33486,"geometrie.jsonl","calendario.jsonl","mm.jsonl")
    d = base/"33486"
    mm = leggi(d/"mm.jsonl")
    sel = mm[:24576]
    ids = {x["scena"] for x in sel}
    esigi(len(ids)==24576 and all("png/"+x["sha256"] in used for x in sel),"mm identità")
    for j in range(12):
        esigi(Counter(map(D.strato,sel[j*2048:(j+1)*2048]))==D.QUOTE,"strati annidati")
    for gruppo in D.componenti(mm):
        esigi(len({r["scena"] in ids for r in gruppo})==1,"chiusura mm")
    stat["mm"] = dict(strati=Counter(map(D.strato,sel)),componenti=len(D.componenti(sel)),
                      png=len({x["sha256"] for x in sel}),scene=impronta([x["scena"] for x in sel]))
    geo = leggi(d/"geometrie.jsonl")
    esigi(Counter(x["split"] for x in geo)=={"train":1024,"train-2048":1024,"train-4096":2048}
          and len({r["png"] for r in geo})==len({r["geometria"] for r in geo})==4096,"popolazione")
    return sel,geo


def immagini(base,sel,geo):
    """Solo con originali. Identità e chiusura sull'intero training mm-1."""
    from prevenzione_piano import BASE, TAR, dati
    man = D.F.leggi_manifest(D.MM,D.W.ricetta.carica(D.D.RIF)["corpus"]["manifest_sha256"])
    D.F.verifica_file(D.MM,["selezione.jsonl",TAR],man)
    rows,_ = D.F.scene_selezione(D.MM/"selezione.jsonl")
    esigi(len(rows)==57676 and sel==list(D.annidate(rows,blocchi=12)),"selezione train originale")
    ids = {r["scena"] for r in sel}
    for g in D.componenti(rows):
        esigi(len({r["scena"] in ids for r in g})==1,"componente fuori selezione")
    files = dati.carica_png(D.MM/TAR,sel)
    pngs = {r["sha256"]:files[r["scena"]] for r in sel}
    for r in geo:
        h = r["png"]
        f = (BASE if r["split"]=="train" else base/"33486")/"png"/(h+".png")
        esigi(f.resolve()==f and sha256(raw:=f.read_bytes()).hexdigest()==h,"PNG "+h)
        pngs[h] = raw
    return pngs


def algebra(base,geo,used,stat):
    cnt = Counter()
    cal = leggi(base/"33486/calendario.jsonl")
    for (r,j,b),c in zip(D.calendario(geo),cal,strict=True):
        i = G.da_specifica(r["specifica"])
        esigi(c==dict(g=r["geometria"],turno=j,bit=b) and r["problema"]==G.digest_problema(i)
              and r["geometria"]==G.digest_geometria(i) and C.indici(i)|{"png/"+r["png"]} <= used
              and r["gold"]==B.A.M.gold(i),"geometria")
        a = Fraction(i.P[1]-i.V[1],(i.P[0]-i.V[0])**2)
        m = Fraction(i.B[1]-i.A[1],i.B[0]-i.A[0])
        b1 = -2*a*i.V[0]-m
        c0 = a*i.V[0]**2+i.V[1]-i.A[1]+m*i.A[0]
        esigi((a,m)==(i.a,i.m) and b1*b1-4*a*c0==i.discriminante()>0 and
              -b1/a==i.somma() and c0/a==i.prodotto(),"segni e dominio")
        viste = list(D.viste(r,j,b))
        D.verifica_viste(viste)
        for p in (0,1):
            indici = range(4*p,4*p+3+(j%2==p))
            for x in B.da_viste(dict(r,png=[r["png"]]),i,viste,indici,p+1):
                op = x["meta"]["op"]
                t = x["compito"].split("/")[1]
                cnt[f"{p+1}/{t}/{op}"] += 1
                x["meta"].update(geometria=r["geometria"],problema=r["problema"],delta=str(i.discriminante()))
                yield identita(x,t+str(p+1))
    esigi(all(cnt[f"{p}/premesse/{op}"]==1024 and cnt[f"{p}/figura/{op}"]==2048
              for p in (1,2) for op in G.ALGEBRICI),"bilancio algebrico")
    stat["algebra"] = cnt


def assegna(testi,geo):
    # La chiave d'ordine usa solo ID e PNG. Nessun filtro sul valore.
    tx = ordina([r["id"] for r in testi],"abbinamenti/testo",str)
    px = ordina([r["png"] for r in geo],"abbinamenti/png",str)
    esigi(len(set(tx))==len(set(px))==4096,"assegnazione biunivoca")
    return dict(zip(tx,px,strict=True))


def blocchi(righe):
    gruppi = defaultdict(list)
    for r in righe:
        gruppi[r["tipo"]].append(r)
    esigi({k:len(v) for k,v in gruppi.items()}=={k:n*4096 for k,n in QUOTE.items()},"quote")
    ordine = {}
    for k,rows in gruppi.items():
        # Le metà contengono quote identiche per procedura e per condizione.
        strati = defaultdict(list)
        for x in rows:
            chiave = (x["compito"],x["meta"].get("analisi",{}).get("caso")) if k=="replay" else (
                x["meta"]["strato"] if k=="mm" else x["meta"]["indice"]%32 if k=="spazio" else
                x["meta"]["indice"]%512 if k=="tabella" else x["passaggio"])
            strati[chiave].append(x)
        parti = [[],[]]
        for g in strati.values():
            if k in ("lettura","estrazione","figura","premesse"):
                parti[g[0]["passaggio"]-1].extend(g)
            elif k in ("tabella","spazio"):
                # Una sola assegnazione per famiglia, anche per la seconda domanda.
                fam = ordina({x["famiglia"] for x in g},"metà/"+k,str)
                esigi(len(fam)%2==0,"strato famiglie dispari")
                p = {f:i%2 for i,f in enumerate(fam)}
                for x in g:
                    parti[p[x["famiglia"]]].append(x)
            else:
                esigi(len(g)%2==0,"strato dispari")
                g = ordina(g,"metà",lambda r:r["id"])
                for p in range(2):
                    parti[p].extend(g[p::2])
        esigi(len(parti[0])==len(parti[1]),"squilibrio")
        ordine[k] = iter([x for p,g in enumerate(parti) for x in
                          ordina(g,("ordine",k,p),lambda r:r["id"])])
    for n in range(512):
        classi = ordina([(k,j) for k,m in QUOTE.items() for j in range(m)],("blocco",n),lambda x:x)
        if not n:
            classi.remove(("figura",0))
            classi.insert(0,("figura",0))
        for t,_ in classi:
            yield [next(ordine[t]) for _ in range(8)]


def verifica_piano(lotti):
    flat = [r for lotto in lotti for r in lotto]
    esigi(len(lotti)==8192 and len(flat)==len({r["id"] for r in flat})==65536,"ID o lunghezza")
    for j in range(0,len(lotti),16):
        esigi(Counter(b[0]["tipo"] for b in lotti[j:j+16])==QUOTE and all(len(b)==8 and
              len({r["tipo"] for r in b})==1 for b in lotti[j:j+16]),"blocco")
    esigi(lotti[0][0]["tipo"]=="figura","apertura")
    for tipo in ("tabella","spazio"):
        gruppi = [[r for r in flat[k:k+32768] if r["tipo"]==tipo] for k in (0,32768)]
        esigi(not {r["famiglia"] for r in gruppi[0]} & {r["famiglia"] for r in gruppi[1]},"famiglia separata")
        if tipo=="spazio":
            esigi(all(Counter(r["risposta"] for r in g)==dict.fromkeys(("left","right","above","below"),512)
                      for g in gruppi),"direzioni")
    pos = defaultdict(list)
    ordine = []
    for n,r in enumerate(flat):
        esigi(r["split"]=="train","split")
        if r["fonte"]=="algebra":
            esigi(r["passaggio"]==1+n//32768,"metà")
            pos[r["png"]].append(n)
    for n,r in enumerate(flat):
        if r["tipo"]=="replay":
            h = r["donatore"]
            esigi(len(pos[h])==7,"usi pertinenti")
            ordine.append(dict(id=r["id"],png=h,estraneo=n,pertinenti=pos[h],prima=n<pos[h][0]))
    esigi(len(ordine)==len({x["png"] for x in ordine})==4096,"replay")
    return ordine


def produci(base,cont,out,*,originali=False):
    f = cont/"33746/future.json"
    esigi(P.sha256_file(f)==FUTURE,"esclusioni")
    used = set(leggi_json(f))
    esigi(len(used)==132794,"cardinalità")
    stat = {}
    out.mkdir()
    png = out/"png"
    png.mkdir()
    sel,geo = storiche(base,used,stat)
    pngs = immagini(base,sel,geo) if originali else {}
    testi = list(replay(used,stat))
    scrivi(out/"replay.jsonl",testi)
    famiglie,righe,dev = [],[],[]
    for split,tipo,n in (("train","tabella",1024),("train","spazio",2048),
                         ("sviluppo","tabella",32),("sviluppo","spazio",32)):
        for spec,rows in visivi(split,tipo,n,used,stat,png):
            famiglie.append(spec)
            (righe if split=="train" else dev).extend(dict(r,tipo=tipo,
                meta=dict(r["meta"],indice=spec["indice"])) for r in rows)
    P.write_new_json(out/"resa.json",stat)
    scrivi(out/"famiglie.jsonl",famiglie)
    scrivi(out/"visivi.jsonl",righe)
    scrivi(out/"sviluppo.jsonl",dev)
    P.write_new_json(out/"esclusioni.json",sorted(used))
    esigi(len(testi)==4096 and len(famiglie)==3136,"deficit di resa")
    coppie = assegna(testi,geo)
    esigi(coppie==assegna([dict(id=x["id"]) for x in reversed(testi)],
                          [dict(png=x["png"]) for x in reversed(geo)]),"dipendenza dal gold")
    righe.extend(dict(x,tipo="replay",donatore=coppie[x["id"]]) for x in testi)
    for g in D.componenti(sel):
        famiglia = impronta(sorted(x["scena"] for x in g))
        for r in g:
            x = B.record(famiglia,"mm-1",r["compito"],r["domanda"],r["risposta"],r["sha256"],
                         strato=D.strato(r),origine=r["origine"],coppia=r["coppia"])
            righe.append(dict(identita(x,r["scena"]),tipo="mm",origine=r["scena"]))
    righe.extend(dict(r,tipo=r["compito"].split("/")[1]) for r in algebra(base,geo,used,stat))
    piano = list(blocchi(righe))
    ordine = verifica_piano(piano)
    scrivi(out/"piano.jsonl",piano)
    h = P.sha256_file(out/"piano.jsonl")
    gold = {r["png"]:r["gold"] for r in geo}
    by_id = {r["id"]:r["risposta"] for r in testi}
    for x in ordine:
        x["coincidenze"] = [op for op,q in gold[x["png"]].items() if B.box(q)==by_id[x["id"]]]
    scrivi(out/"abbinamenti.jsonl",ordine)
    for t in QUOTE:
        g = [r for r in righe if r["tipo"]==t]
        stat["usi/"+t] = dict(usi=len(g),contenuti=len({r["contenuto"] for r in g}),
                            famiglie=len({r["famiglia"] for r in g}),esempio=g[0])
    stat["operazioni"] = Counter(f"{x['tipo']}/{x['meta'].get('op')}/{x['meta'].get('scambia')}"
                                 for x in righe if x["meta"].get("op"))
    stat["profondita"] = Counter(x["compito"]+"/"+str(x["meta"]["analisi"]["catena"])
                                 for x in testi if "analisi" in x["meta"])
    stat["spazio"] = Counter(f"{x['split']}/{x['iniziale']}" for x in famiglie if x["tipo"]=="spazio")
    stat["intestazioni"] = Counter(f"{x['split']}/{x['permutata']}/{x['pos']}" for x in famiglie
                                  if x["tipo"]=="tabella")
    P.write_new_json(out/"piano.json",dict(sha256=h,stat=stat,estraneo_prima=sum(x["prima"] for x in ordine),
        coincidenze=Counter(k for x in ordine for k in x["coincidenze"]),originali=originali,
        contratto="allineamento-v2",seme=SEME_A,sviluppo=SVILUPPO))
    return piano,pngs
