"""Record tecnici monogiro. PNG per digest e testo privo di immagine."""
from collections import Counter
from copy import deepcopy
from fractions import Fraction as Q
from hashlib import sha256
import math
import re

from PIL import Image, ImageDraw, ImageFont
from matplotlib.font_manager import findfont

import continuazioni_grafici as A
from continuazioni_grafici import G, C, D, P, esigi, firma, CFG, leggi, scrivi, leggi_json
from limite_vl import esplicita as E, mm_formule as F, synth, synth_check, piano, recupero_pannelli


def box(q):
    return "\\boxed{"+str(q)+"}"


def record(fam,fonte,tipo,domanda,risposta,png=None,derivazione="",**meta):
    return dict(id=firma(fam,tipo,png)[:24],famiglia=fam,fonte=fonte,compito=tipo,domanda=domanda,
                risposta=risposta,png=png,reasoning_content=derivazione,meta=meta)


def passaggio(i,t):
    m = A.misure(i,t)
    a,b = m["ordine"]
    x,y,d = m["dx"],m["dy"],m["grezzo"]
    p,q = (i.V,i.P) if t=="apertura" else (i.A,i.B)
    coeff = "a" if t=="apertura" else "m"
    quadrato = f"dx^2 = ({x})^2 = {d}, " if t=="apertura" else ""
    return (f"{b} minus {a}: dx = {q[0]} - ({p[0]}) = {x}, dy = {q[1]} - ({p[1]}) = {y}, "
            f"{quadrato}{coeff} = ({y})/({d}), gcd = {m['mcd']}, {coeff} = {m['valore']}.")


def controlla_passaggio(s,p,q,nomi,a):
    num = r"(-?\d+)"
    schema = (r"([A-Z]) minus ([A-Z]): dx = # - \(#\) = #, dy = # - \(#\) = #, "+
              (r"dx\^2 = \(#\)\^2 = #, a" if a else "m")+
              r" = \(#\)/\(#\), gcd = #, "+("a" if a else "m")+r" = (-?\d+(?:/\d+)?)\.")
    match = re.fullmatch(schema.replace("#",num),s)
    esigi(match and match.groups()[:2]==tuple(reversed(nomi)),"ordine o grammatica")
    *valori,finale = match.groups()[2:]
    x,y = q[0]-p[0],q[1]-p[1]
    d = x*x if a else x
    attesi = [q[0],p[0],x,q[1],p[1],y]+([x,d] if a else [])+[y,d,math.gcd(y,d)]
    esigi(valori==list(map(str,attesi)) and finale==str(Q(y,d)), "segno, quadrato o riduzione")


def algebra(r,j,giro=None):
    i = G.da_specifica(r["specifiche"][0])
    base = dict(specifica=r["specifiche"][0],geometria=G.digest_geometria(i),problema=G.digest_problema(i),
                famiglia=r["famiglia"],png=r["png"][0],split="train")
    viste = list(D.viste(base,j,j%2 ^ (j//8)%2))
    D.verifica_viste(viste)
    indici = (0,1,2,7) if giro in (None,1) else (4,5,6,3)
    yield from da_viste(r,i,viste,indici,giro)


def da_viste(r,i,viste,indici,giro):
    """Serializza le viste già verificate, mantenendo ruolo e specifica del calendario."""
    for n in indici:
        v = viste[n]
        op = v["meta"]["operazione"]
        risposta = v["target"]["VT"]
        rag = ""
        if op:
            vt = E.estendi(i,risposta)
            fatti = G.premesse(i)+"\n" if n in (2,6) else ""
            fine = box(G.gold(i,op))
            righe = [passaggio(i,t) for t in A.TIPI]
            rag = fatti+"\n".join(righe)+"\n"+vt.removeprefix(fatti).removesuffix(" = "+fine)
            if giro:
                # VT storico viene controllato prima di rimuovere i due rapporti duplicati.
                compatta = []
                for linea in rag.splitlines():
                    if linea.startswith("a = "):
                        linea = linea.split(", so ",1)[1]
                    elif linea.startswith("m = "):
                        linea = linea.split(", ",1)[1]
                    compatta.append(linea)
                rag = "\n".join(compatta)
            risposta = fine
        row = record(r["famiglia"],"algebra",v["compito"],v["domanda"],risposta,r["png"][0],rag,
                     op=op,ruolo=v["meta"]["ruolo"],sola_y=v["meta"]["sola_y"])
        if giro:
            row.update(versione=2,passaggio=giro,origine=v["scena"])
        verifica_algebra(row,i,r["png"][0])
        yield row


def verifica_algebra(r,i,h):
    tipo = r["compito"].split("/")[1]
    esigi(r["png"]==h and r["famiglia"]==C.famiglia([i]),"figura")
    fatti,dom,rag,ris = G.premesse(i),r["domanda"],r["reasoning_content"],r["risposta"]
    if tipo=="lettura":
        ruolo = r["meta"]["ruolo"]
        x,y = i.punti()[ruolo]
        sola = r["meta"]["sola_y"]
        q = f"What is the y-coordinate of point {i.lettera(ruolo)}?" if sola else G.domanda(i,"lettura",ruolo)
        esigi(dom==q and not rag and ris==(str(y) if sola else f"({x}, {y})"),"lettura")
    elif tipo=="estrazione":
        esigi(dom==D.A.LETTURA and not rag and ris==fatti,"fatti")
    else:
        op = r["meta"]["op"]
        fig = tipo=="figura"
        esigi(tipo in ("figura","premesse") and dom==("" if fig else fatti+"\n")+G.domanda(i,op),"domanda")
        righe = rag.split("\n")
        if fig:
            esigi(righe.pop(0)==fatti,"figura e fatti")
        controlla_passaggio(righe.pop(0),i.V,i.P,i.lettere[:2],True)
        controlla_passaggio(righe.pop(0),i.A,i.B,i.lettere[2:],False)
        if r.get("versione")==2:
            # L'inverso serve al solo verificatore storico, mai al target.
            a,m = C.risposte(i,op)["C"].splitlines()[1:3]
            esigi(righe[0].startswith(i.nome_parabola+"(x)") and righe[1].startswith("c = "),"duplicazione")
            righe[0] = a.split(", so ",1)[0]+", so "+righe[0]
            righe[1] = m.split(", ",1)[0]+", "+righe[1]
        estesa = (fatti+"\n" if fig else "")+"\n".join(righe)+" = "+ris
        vt = "\n".join(s for s in estesa.split("\n") if not s.startswith(("Expanded parabola:", "Subtracting the line:")))
        # Esplicita analizza gli operandi letterali, interpola e confronta la sottrazione.
        E.verifica(i,op,fig,vt,estesa)
        esigi(ris==box(A.M.gold(i)[op]),"conclusione")


def testo(tipo,rng):
    if tipo=="sistema":
        a,b = rng.sample(range(3,18),2)
        c,d = rng.sample(range(21,190),2)
        q = f"For real x and y, {a}x + y = {c} and {b}x - y = {d}. Find x."
        rag = f"Adding cancels y. ({a} + {b})x = {c} + {d}, so {a+b}x = {c+d}. Divide by {a+b}."
        return q,rag,Q(c+d,a+b)
    if tipo=="quadratica":
        x,y = sorted(rng.sample(range(2,56),2))
        q = f"Find the larger real root of x^2 - {x+y}x + {x*y} = 0."
        rag = f"{x} + {y} = {x+y} and {x} * {y} = {x*y}. Thus (x - {x})(x - {y}) = 0 with {x} < {y}."
        return q,rag,y
    k = rng.randint(4,17)
    a,b = rng.randint(30,99),rng.randint(130,250)
    q = f"How many integers from {a} to {b} inclusive are divisible by {k}?"
    rag = f"Up to {b} there are {b//k} positive multiples. Up to {a-1} there are {(a-1)//k}. Subtract the counts."
    return q,rag,b//k-(a-1)//k


def numeri(pattern,s):
    m = re.fullmatch(pattern.replace("#",r"(\d+)"),s)
    esigi(m,"domanda o passaggio incompleto")
    return tuple(map(int,m.groups()))


def verifica_testo(r):
    tipo = r["compito"].split("/")[1]
    q,rag = r["domanda"],r["reasoning_content"]
    if tipo=="sistema":
        a,c,b,d = numeri(r"For real x and y, #x \+ y = # and #x - y = #\. Find x\.",q)
        v = numeri(r"Adding cancels y\. \(# \+ #\)x = # \+ #, so #x = #\. Divide by #\.",rag)
        esigi(a+b>0 and v==(a,b,c,d,a+b,c+d,a+b),"eliminazione")
        x = Q(v[5],v[6])
        y = c-a*x
        esigi(b*x-y==d,"sostituzione")
        ident = [tipo,a,b,c,d]
    elif tipo=="quadratica":
        s,p = numeri(r"Find the larger real root of x\^2 - #x \+ # = 0\.",q)
        u,x,*v = numeri(r"# \+ # = # and # \* # = #\. Thus \(x - #\)\(x - #\) = 0 with # < #\.",rag)
        esigi(v==[s,u,x,p,u,x,u,x] and u<x and all(z*z-s*z+p==0 for z in (u,x)),"radici")
        ident = [tipo,s,p]
    else:
        a,b,k = numeri(r"How many integers from # to # inclusive are divisible by #\?",q)
        v = numeri(r"Up to # there are # positive multiples\. Up to # there are #\. Subtract the counts\.",rag)
        esigi(tipo=="conteggio" and 0<a<=b and k>0 and v==(b,b//k,a-1,(a-1)//k),"intervallo")
        x = sum(j%k==0 for j in range(a,b+1))
        ident = [tipo,a,b,k]
    esigi(r["png"] is None and r["risposta"]==box(x),"testo e conclusione")
    return C.impronta(ident)


def testi(used,sonde):
    vietate = {q for _,q,_ in recupero_pannelli.procedure()} | set(sonde)
    for split,quote in CFG["testo"].items():
        for tipo,n in quote.items():
            for j in range(CFG["tentativi_per_fonte"]):
                if not n:
                    break
                q,rag,x = testo(tipo,synth.rng_for(firma("testo",split,tipo,j)))
                r = record(None,"testo","testo/"+tipo,q,box(x),derivazione=rag,indice=j)
                fam = verifica_testo(r)
                markers = {"testo/"+fam,"domanda/"+C.impronta(q)}
                if markers&used or q in vietate:
                    continue
                A.registra(used,markers)
                n -= 1
                yield split,record(fam,"testo",r["compito"],q,box(x),derivazione=rag,indice=j)


def mm(root,out,used):
    matrice = A.originale(root,33643,"matrice.json")
    A.M.D.verifica(root,33486,"mm.jsonl")
    mm = D.MM
    man = D.F.leggi_manifest(mm,D.W.ricetta.carica(D.D.RIF)["corpus"]["manifest_sha256"])
    D.F.verifica_file(mm,["selezione.jsonl","png/addestramento.tar"],man)
    rows,_ = D.F.scene_selezione(mm/"selezione.jsonl")
    esigi(len(rows)==57676 and all("png/"+r["sha256"] in used for r in rows),"universo mm-1")
    sel = leggi(root/"33486/mm.jsonl")
    ids = {r["scena"] for r in sel}
    esigi(len(ids)==len(sel)==32768 and {r["scena"]:r for r in rows if r["scena"] in ids}==
          {r["scena"]:r for r in sel},"origine mm")
    genitori = {}
    for nome,job in zip(("mv-c3-esplicita","mv-diretto-esplicita","mv-sviluppo-1024-re"),(33641,33640,33621)):
        x = matrice[nome]
        d = root.parent/"runs"/nome
        digest = P.sha256_file(d/"consumati.tsv")
        con = piano.leggi_tsv(d/"consumati.tsv")
        esigi(int(x["job"])==job and x["passo"]==8192 and digest==x["file"]["piano.tsv"]==A.M.D.PIANO
              and len(con)==65536 and len({i for _,i in con})==65536 and ids <= {i for _,i in con},"consumi")
        genitori[nome] = dict(job=job,consumati=digest,scena_mm=len(ids))
    gruppi = []
    for g in D.componenti(rows):
        if not any(r["famiglia"]=="formule" for r in g):
            continue
        gruppi.append(dict(id=C.impronta(sorted(r["scena"] for r in g)),scene=[r["scena"] for r in g],
                           consumato=any(r["scena"] in ids for r in g),
                           escluso=any("png/"+r["sha256"] in used for r in g)))
    scrivi(out/"gruppi-mm.jsonl",gruppi)
    P.write_new_json(out/"mm.json",dict(genitori=genitori,manifest=man[1],gruppi=len(gruppi),
        liberi=sum(not r["consumato"] for r in gruppi),ammissibili=sum(not r["escluso"] for r in gruppi)))
    return {F.canonica(r["risposta"]) for r in rows if r["compito"]=="formule/trascrizione"}


def griglia(s):
    im = Image.new("RGB",(512,352),"white")
    draw = ImageDraw.Draw(im)
    font = ImageFont.truetype(findfont("DejaVu Sans"),24)
    for i,row in enumerate([[""]+s["colonne"]]+[[k]+v for k,v in zip(s["righe"],s["celle"],strict=True)]):
        for j,c in enumerate(row):
            x,y = 16+96*j,16+64*i
            draw.rectangle((x,y,x+96,y+64),fill="#dcecf4" if i*j==0 else "white",outline="#223344",width=2)
            esigi(draw.textlength(c,font=font)<80,"ritaglio")
            draw.text((x+48,y+32),c,fill="black",font=font,anchor="mm")
    return synth.png_bytes(im)


def altri(fonte,key,n):
    rng = synth.rng_for(key)
    if fonte=="formule":
        tipo = ("esponente","segno","pedice","frazione-invertita")[n%4]
        c = F.candidato_coppia(rng,tipo)
        if not c:
            return []
        stile = F.parametri_stile(rng,rng.choice(F.STILI_ADDESTRAMENTO))
        varianti = c["varianti"]
        stile["geometria"] = F.unisci_geometria([F.rendi(v["record"],stile)[1]["geometria"] for v in varianti])
        return [dict(v,stile=stile) for v in varianti]
    if fonte=="tabella":
        rows,cols = rng.sample(list("ABCDEFGH"),4),rng.sample(list("PQRSTUVW"),4)
        celle = [list(map(str,rng.sample(range(100,999),4))) for _ in range(4)]
        u,v = rng.randrange(4),rng.randrange(4)
        a = dict(righe=rows,colonne=cols,celle=celle)
        b = deepcopy(a)
        b["celle"][u][v] = str(100+(int(celle[u][v])-100+rng.randrange(1,899))%899)
        return [dict(record=s,compito="tabella/cella",domanda=f"Read row {rows[u]}, column {cols[v]}.",
                     gold=s["celle"][u][v]) for s in (a,b)]
    a = synth.make_spec(key,"shapes")
    shapes = a["shapes"]
    if len(shapes)<2:
        return []
    x,y = rng.sample(range(len(shapes)),2)
    if abs(shapes[x]["cx"]-shapes[y]["cx"])<2.3:
        return []
    b = deepcopy(a)
    p,q = b["shapes"][x],b["shapes"][y]
    p["label"],q["label"] = q["label"],p["label"]
    dom = f"Is shape {p['label']} to the left or to the right of shape {q['label']}?"
    return [dict(record=s,domanda=dom,compito="spazio/lato",
                 gold="left" if s["shapes"][u]["cx"]<s["shapes"][v]["cx"] else "right") for s,u,v in ((a,y,x),(b,x,y))]


def resa(fonte,v):
    s,q,g = v["record"],v["domanda"],v["gold"]
    if fonte=="formule":
        raw,layout = F.rendi(s,v["stile"])
        if not all(c["ok"] for c in F.controlli(v,layout)):
            return None
        esigi(q==(F.domanda_dettaglio(s["dettaglio"],s["lettera"]) if "dettaglio" in s else
                  F.DOMANDA_TRASCRIZIONE),"richiesta formula")
        return raw
    if fonte=="tabella":
        m = re.fullmatch(r"Read row ([A-H]), column ([P-W])\.",q)
        esigi(m and len(set(s["righe"]))==len(set(s["colonne"]))==len(s["celle"])==4 and
              all(len(z)==4 for z in s["celle"]),"indirizzo")
        tab = {k:dict(zip(s["colonne"],row)) for k,row in zip(s["righe"],s["celle"])}
        esigi(tab[m[1]][m[2]]==g,"cella")
        return griglia(s)
    m = re.fullmatch(r"Is shape ([A-Z]) to the left or to the right of shape ([A-Z])\?",q)
    pos = {p["label"]:p["cx"] for p in s["shapes"]}
    esigi(m and len(pos)==len(s["shapes"]) and abs(pos[m[1]]-pos[m[2]])>2 and
          ("left" if pos[m[1]]<pos[m[2]] else "right")==g,"posizione")
    im,layout = synth.render(s,layout=True)
    return None if synth_check.renderer_violations(s,layout) else synth.png_bytes(im)


def marcatori(fonte,varianti,hashes):
    def storia(v):
        s = v["record"]
        if fonte=="formule":
            return "formula/"+C.impronta(F.canonica(s["latex"]))
        if fonte=="spazio":
            return "forme/"+C.impronta(sorted((z["cx"],z["cy"],z["type"]) for z in s["shapes"]))
        return "tabella/"+C.impronta(s["celle"])
    m = {storia(v) for v in varianti}
    fam = C.impronta(sorted(m))
    return fam,m|{"coppia/"+fam}|{"png/"+h for h in hashes}


def visivi(out,used,storiche,split=None,*,estendi=False):
    scarti = Counter()
    cfg = A.SCI if estendi else A.V2 if split else CFG
    for fonte,quota in cfg["visivi_"+split if split else "visivi"].items():
        n = 0
        for j in range(cfg["tentativi_per_fonte"]):
            if n==quota:
                break
            key = (A.seme3 if estendi else A.chiave)(split,fonte,j) if split else firma("altro",fonte,j)
            vs = altri(fonte,key,n)
            if not vs:
                scarti[fonte+" campionamento"] += 1
                continue
            if fonte=="formule" and any(F.canonica(v["record"]["latex"]) in storiche for v in vs):
                scarti["formula trascritta mm"] += 1
                continue
            raw = [resa(fonte,v) for v in vs]
            if not all(raw):
                scarti[fonte+" layout"] += 1
                continue
            hs = [sha256(p).hexdigest() for p in raw]
            fam,markers = marcatori(fonte,vs,hs)
            if used&markers or len(set(hs))<2:
                scarti[fonte+" collisione"] += 1
                continue
            A.registra(used,markers)
            esigi(vs[0]["domanda"]==vs[1]["domanda"] and vs[0]["gold"]!=vs[1]["gold"],"controfattuale")
            for h,png,v in zip(hs,raw,vs):
                A.salva_png(out,h,png)
                yield record(fam,fonte,v["compito"],v["domanda"],v["gold"],h,spec=v,chiave=key)
            n += 1
        scarti[fonte+" coppie"] = n
    P.write_new_json(out/("scarti-visivi"+("-"+split if split else "")+".json"),scarti)


def produci(root,out,pool):
    used = A.grafici(pool,root,root,out)
    storico = mm(root,out,used)
    rows = [r for j,g in enumerate(leggi(out/"geometrie.jsonl")) for r in algebra(g,j)]
    rows.extend(visivi(out,used,storico))
    dev = []
    for split,r in testi(used,{r["calcolo"] for r in leggi(out/"visibili.jsonl")}):
        (rows if split=="train" else dev).append(r)
    scrivi(out/"candidato.jsonl",rows)
    scrivi(out/"testo-visibile.jsonl",[dict(id=r["id"],domanda=r["domanda"]) for r in dev])
    scrivi(out/"testo-chiavi.jsonl",dev)
    P.write_new_json(out/"future.json",sorted(used))
    verifica(out,out)


def verifica(out,dest):
    used,sonde = A.rileggi(out)
    scrivi(dest/"sonde.jsonl",sonde)
    rows = leggi(out/"candidato.jsonl")
    dev = leggi(out/"testo-chiavi.jsonl")
    esigi(len({r["id"] for r in rows+dev})==len(rows+dev) and
          leggi(out/"testo-visibile.jsonl")==[dict(id=r["id"],domanda=r["domanda"]) for r in dev],"ID")
    fam = {r["famiglia"]:r for r in leggi(out/"geometrie.jsonl")}
    altre = {}
    viste = Counter()
    for r in rows+dev:
        f,t = r["famiglia"],r["fonte"]
        if t=="algebra":
            g = fam[f]
            verifica_algebra(r,G.da_specifica(g["specifiche"][0]),g["png"][0])
            viste[f,r["compito"]] += 1
        elif t=="testo":
            esigi(f==verifica_testo(r),"identità testuale")
            A.registra(used,{"testo/"+f,"domanda/"+C.impronta(r["domanda"])})
        else:
            altre.setdefault(f,[]).append(r)
    esigi(viste==Counter((f,"algebra/"+c) for f in fam for c in D.COMPITI),"copertura viste")
    for f,(a,b) in altre.items():
        vs,hs = [],[]
        for r in (a,b):
            v,h = r["meta"]["spec"],r["png"]
            raw = resa(r["fonte"],v)
            esigi((r["domanda"],r["risposta"],r["compito"])==(v["domanda"],v["gold"],v["compito"])
                  and not r["reasoning_content"] and raw and sha256(raw).hexdigest()==h==
                  P.sha256_file(out/"png"/(h+".png")),"resa riletta")
            vs.append(v)
            hs.append(h)
        ident,markers = marcatori(a["fonte"],vs,hs)
        esigi(f==ident and hs[0]!=hs[1] and a["domanda"]==b["domanda"] and a["risposta"]!=b["risposta"],"coppia")
        A.registra(used,markers)
    esigi(sorted(used)==leggi_json(out/"future.json"),"unione finale")
    stat = dict(train=Counter(r["compito"] for r in rows),sviluppo=Counter(r["compito"] for r in dev),
                totale=len(rows),impronte=len(used),operazioni=Counter(r["compito"]+"/"+r["meta"]["op"]
                for r in rows if r["meta"].get("op")),letture=Counter(r["meta"]["ruolo"] for r in rows
                if r["compito"]=="algebra/lettura"))
    P.write_new_json(dest/"controlli.json",stat)
    print(stat,flush=True)
    return stat


def problema(t,rng):
    if t=="scorte":
        a,b = rng.randint(7,50),rng.randint(12,75)
        c,d = rng.randint(17,72),rng.randint(3,13)
        n = a*b-c
        return (f"From {a} crates of {b} tiles each, discard {c} tiles. How many full packs of {d} can be made?",
                f"There are {a*b} tiles. After discarding, {n} remain. {n} = {n//d} * {d} + {n%d}.",n//d)
    if t=="resto":
        a,b,d = rng.randint(21,190),rng.randint(11,70),rng.randint(7,20)
        n = a*a+b
        return (f"Find the least nonnegative remainder of {a} squared plus {b} modulo {d}.",
                f"The square is {a*a}. Adding gives {n} = {n//d} * {d} + {n%d}.",n%d)
    if t=="urne":
        a,b = rng.sample(range(3,20),2)
        n = a+b
        return (f"An urn has {a} red and {b} blue balls. Draw two uniformly without replacement. "
                "What is the probability of one of each color?",
                f"There are {n} balls. Count ordered draws: {n} * {n-1} = {n*(n-1)}. "
                f"Both orders give 2 * {a} * {b} = {2*a*b} favorable draws.",Q(2*a*b,n*(n-1)))
    esigi(t in ("sistema","quadratica"),"procedura esclusa")
    return testo(t,rng)


def identita(r):
    """Verifica indipendente. Anche scambio delle equazioni e segno di y."""
    t = r["compito"].split("/")[1]
    q,rag = r["domanda"],r["reasoning_content"]
    if t in ("statistica","cammini"):
        import continuazioni_profondi as prof
        f,meta = prof.verifica(r)
        esigi(r["meta"]["analisi"]==meta,"profondità")
        return f,{t+"/"+f}
    if t=="scorte":
        a,b,c,d = numeri(r"From # crates of # tiles each, discard # tiles\. How many full packs of # can be made\?",q)
        u,v,w,x,y,z = numeri(r"There are # tiles\. After discarding, # remain\. # = # \* # \+ #\.",rag)
        esigi(u==sum([a]*b) and u-c==v==w==x*y+z and y==d and 0<=z<d,"divisione")
        key = [sorted([a,b]),c,d]
    elif t=="resto":
        a,b,d = numeri(r"Find the least nonnegative remainder of # squared plus # modulo #\.",q)
        u,v,w,y,x = numeri(r"The square is #\. Adding gives # = # \* # \+ #\.",rag)
        esigi(u==a**2 and v==u+b==w*d+x and y==d and 0<=x<d and x==(pow(a,2,d)+b)%d,"resto")
        key = [v,d]
    elif t=="urne":
        a,b = numeri(r"An urn has # red and # blue balls\. Draw two uniformly without replacement\. "
                     r"What is the probability of one of each color\?",q)
        z = numeri(r"There are # balls\. Count ordered draws: # \* # = #\. "
                   r"Both orders give 2 \* # \* # = # favorable draws\.",rag)
        n = a+b
        tutti = [(i<a)!=(j<a) for i in range(n) for j in range(n) if i!=j]
        esigi(z==(n,n,n-1,len(tutti),a,b,sum(tutti)),"estrazioni")
        x = Q(sum(tutti),len(tutti))
        key = sorted([a,b])
    else:
        f = verifica_testo(r)
        if t!="sistema":
            return f,{t+"/"+f}
        a,c,b,d = map(int,re.findall(r"\d+",q))
        return f,{"sistema/"+C.impronta(sorted([(a,c),(b,d)])),f"eliminazione/{a+b}/{c+d}"}
    esigi(r["risposta"]==box(x) and r["png"] is None,"soluzione")
    f = C.impronta([t,key])
    return f,{t+"/"+f}


def impronte_testo(r):
    f,extra = identita(r)
    esigi(r["famiglia"]==f,"famiglia testo")
    return extra|{"testo/"+f,"domanda/"+C.impronta(r["domanda"])}


def testi_v2(used,vietate,split,cfg=A.V2):
    for tipo,n in cfg["testo_"+split].items():
        for j in range(cfg["tentativi_per_fonte"]):
            if not n:
                break
            q,rag,x = problema(tipo,synth.rng_for(A.chiave(split,tipo,j)))
            r = record(None,"testo","testo/"+tipo,q,box(x),derivazione=rag,indice=j)
            f,_ = identita(r)
            r = record(f,"testo",r["compito"],q,box(x),derivazione=rag,indice=j)
            marks = impronte_testo(r)
            if marks&used or q in vietate or str(x) in re.findall(r"\d+",q):
                continue
            A.registra(used,marks)
            n -= 1
            yield r


def base_testo(base,used):
    fixture_v2(used)
    alloc = leggi_json(base/"assegnazione.json")
    for t in A.V2["train"]:
        for _,_,i,_ in A.singoli((t,0,5000,alloc,{u:set() for u in A.TIPI})):
            used.update(C.indici(i))
    for r in leggi(base/"candidato.jsonl")+leggi(base/"testo-chiavi.jsonl"):
        if r["fonte"]=="testo":
            used.update(impronte_testo(r))


def verifica_v2(base,out,iniziali):
    used = iniziali.copy()
    base_testo(base,used)
    riserva = leggi_json(out/"scale.json")
    alloc = leggi_json(base/"assegnazione.json")
    freq = dict(zip(A.TIPI,(G.APERTURE,G.PENDENZE)))
    for nome in ("famiglie","riserve","geometrie"):
        old = {r["famiglia"]:r for r in leggi(base/(nome+".jsonl"))}
        for r in leggi(out/(nome+".jsonl")):
            xs = list(map(G.da_specifica,r["specifiche"]))
            t = r["tipo"]
            markers = {"coppia/"+C.famiglia(xs)}
            for i,h in zip(xs,r["png"],strict=True):
                markers.update(A.indici(i,h))
                esigi(P.sha256_file(out/"png"/(h+".png"))==h,"byte PNG")
            esigi(sorted(markers)==r["impronte"] and r["famiglia"]==C.famiglia(xs),"identità grafico")
            if r.get("origine","33652")=="33652":
                rif = old.pop(r["famiglia"])
                esigi(r==(dict(rif,origine="33652") if nome=="geometrie" else rif),"riuso alterato")
            else:
                A.registra(used,markers)
            if nome=="geometrie":
                i, = xs
                A.train_ok(i,freq,alloc)
                nuovi = [u for u in A.TIPI if A.valore(i,u) not in freq[u]]
                esigi(nuovi==([] if t=="storico" else [t]),"strato")
                for u in A.TIPI:
                    esigi(A.misure(i,u)==r[u] and list(A.scala(r[u])) not in riserva[u],"scala riservata")
                A.M.gold(i)
            else:
                A.coppia(*xs,t,freq,[A.M.gold(i) for i in xs])
                esigi(A.parte(xs[1],t,freq,alloc)==r["parte"],"modulo")
                if nome=="famiglie":
                    used.update("sonda/"+C.impronta(A.sonda(i,t)) for i in xs)
        esigi(not old,"originale mancante")
    totali = {}
    for split in ("sviluppo","train"):
        rows = leggi(out/("altri-"+split+".jsonl"))
        for a,b in zip(rows[::2],rows[1::2],strict=True):
            vs = [r["meta"]["spec"] for r in (a,b)]
            hs = [a["png"],b["png"]]
            fam,marks = marcatori(a["fonte"],vs,hs)
            A.registra(used,marks)
            esigi(a["famiglia"]==b["famiglia"]==fam and hs[0]!=hs[1] and
                  a["domanda"]==b["domanda"] and a["risposta"]!=b["risposta"],"coppia")
            for r,v,h in zip((a,b),vs,hs):
                esigi(sha256(resa(r["fonte"],v)).hexdigest()==h==P.sha256_file(out/"png"/(h+".png"))
                      and (v["domanda"],v["gold"],v["compito"])==(r["domanda"],r["risposta"],r["compito"]),"resa")
        for r in leggi(out/("testi-"+split+".jsonl")):
            esigi(r["compito"].split("/")[1] in A.V2["testo_"+split],"procedura")
            A.registra(used,impronte_testo(r))
            rows.append(r)
        totali[split] = Counter(r["compito"] for r in rows)
    esigi(sorted(used)==leggi_json(out/"future.json"),"unione finale")
    return dict(totali,impronte=len(used),geometrie=len(leggi(out/"geometrie.jsonl")),
                famiglie=len(leggi(out/"famiglie.jsonl")),riserve=len(leggi(out/"riserve.jsonl")))


def produci_v2(root,out,pool):
    base,iniziali = A.pilota(root)
    used = iniziali.copy()
    base_testo(base,used)
    A.grafici_v2(pool,base,out,used)
    storico = mm(root,out,used)
    vietate = {q for _,q,_ in recupero_pannelli.procedure()} | {r["calcolo"] for r in leggi(out/"visibili.jsonl")}
    for split in ("sviluppo","train"):
        scrivi(out/("altri-"+split+".jsonl"),list(visivi(out,used,storico,split)))
        scrivi(out/("testi-"+split+".jsonl"),list(testi_v2(used,vietate,split)))
    scrivi(out/"testo-chiavi.jsonl",leggi(base/"testo-chiavi.jsonl"))
    P.write_new_json(out/"future.json",sorted(used))
    stats = verifica_v2(base,out,iniziali)
    campione(out)
    P.write_new_json(out/"controlli.json",stats)
    return stats


def fixture_v2(used):
    used.update(leggi_json(A.CONFIG2.with_name("continuazioni_recupero.json"))["lettore_mac"])
    for t in ("sistema","quadratica","scorte","resto","urne"):
        q,rag,x = problema(t,synth.rng_for("fixture"))
        r = record(None,"testo","testo/"+t,q,box(x),derivazione=rag)
        used.update(impronte_testo(dict(r,famiglia=identita(r)[0])))
    alloc = {"apertura":{"1/3":{"parte":"train"}},"pendenza":{"3/4":{"parte":"train"}}}
    for t in A.V2["train"]:
        for _,_,i,_ in A.singoli((t,0,200,alloc,{u:set() for u in A.TIPI})):
            used.update(C.indici(i))


def condizioni(vis,famiglie):
    """Costruisce viste disgiunte dagli ingressi visibili, senza caricare le chiavi."""
    from collections import defaultdict
    gruppi = defaultdict(list)
    for r in famiglie:
        gruppi[r["tipo"],r["parte"]].append(r)
    diag = [x for g in gruppi.values() for x in sorted(g,key=lambda r:r["abbinamento"])[:2]]
    ids = {i for x in diag for i in x["ids"]}
    ingressi = defaultdict(list)
    for j,r in enumerate(vis):
        i,h = r["id"],r["png"]
        def aggiungi(c,q,png=h):
            ingressi[c].append(dict(id=i,domanda=q,png=png))
        for op in G.ALGEBRICI:
            aggiungi(op,r[op])
        aggiungi("estrazione",r["estrazione"])
        aggiungi("ordinata",r["ordinata"])
        if i in ids:
            aggiungi("senza-prefill",r["ordinata"])
            q = r["senza_figura"]["somma"]
            aggiungi("punti",q,None)
            aggiungi("coerente",q)
            aggiungi("bianco",q,dict(bianco=r["dimensioni"]))
            altro = min((v for v in vis if v["id"]!=i and v["senza_figura"]["somma"]!=q),
                        key=lambda v:(v["dimensioni"]!=r["dimensioni"],v["id"]))
            aggiungi("distrattore",q,altro["png"])
            # I punti sono già espliciti in questa condizione.
            ist = A.M.V.estrai(q.splitlines()[0])
            diff = []
            for t in A.TIPI:
                a,b = (ist.V,ist.P) if t=="apertura" else (ist.A,ist.B)
                diff.append(f"{t}: dx = {b[0]-a[0]}, dy = {b[1]-a[1]}")
            aggiungi("differenze",q.splitlines()[0]+"\n"+"\n".join(diff)+"\n"+r["somma"],None)
            aggiungi("autonomi",r["somma"],None)
    return ingressi,dict(primario=[r["ids"] for r in famiglie],prodotti=[r["ids"] for r in famiglie],
        diagnostica=[r["ids"] for r in diag],condizione="entrambe le somme a EOS, denominatore fisso",
        premesse="estrazione cieca per ID e genitore, tutte le uscite inclusi fallimenti, nessuna banca popolata",
        testo="stesso quesito al puro e con immagine, cache nuova per ogni richiesta",
        voto="v2, unico boxed esterno intero o frazione, anche frac e dfrac. EOS obbligatorio. Formato separato.")


def sviluppo_separato(dati,out):
    d = out/"sviluppo"
    d.mkdir()
    chiavi = out/"chiavi"
    chiavi.mkdir()
    vis = leggi(dati/"visibili.jsonl")
    ingressi,manifesto = condizioni(vis,leggi(dati/"famiglie.jsonl"))
    for nome,rows in ingressi.items():
        scrivi(d/(nome+".jsonl"),rows)
    scrivi(chiavi/"algebra.jsonl",leggi(dati/"chiavi.jsonl"))
    for nome,file in [("testo","testo-chiavi"),("supplemento","testi-sviluppo"),("altri","altri-sviluppo")]:
        rows = leggi(dati/(file+".jsonl"))
        scrivi(chiavi/(nome+".jsonl"),rows)
        richieste = [{k:r[k] for k in ("id","domanda","png","compito")} for r in rows]
        scrivi(d/(nome+".jsonl"),richieste)
        if nome!="altri":
            scrivi(d/(nome+"-interferenza.jsonl"),[dict(r,png=vis[j%len(vis)]["png"])
                                                  for j,r in enumerate(richieste)])
    P.write_new_json(out/"batteria.json",manifesto)


def campione(out):
    esempi = []
    geo = leggi(out/"geometrie.jsonl")
    for t in A.V2["train"]:
        def peso(r):
            return sum(len(x["reasoning_content"]) for x in algebra(r,0,1))
        for r in sorted((g for g in geo if g["tipo"]==t),key=lambda g:(-peso(g),g["famiglia"]))[:2]:
            esempi.append(dict(png=r["png"][0],tipo=t,id=r["famiglia"]))
    fam = leggi(out/"famiglie.jsonl")
    for t in A.TIPI:
        for p in A.PARTI:
            xs = [r for r in fam if r["tipo"]==t and r["parte"]==p]
            if xs:
                r = min(xs,key=lambda g:(g["misure"]["distanza"],g["famiglia"]))
                esempi.extend(dict(png=h,tipo=t+"-"+p,id=r["famiglia"]) for h in r["png"])
    visti = set()
    rows = leggi(out/"altri-sviluppo.jsonl")
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        if a["compito"] not in visti:
            esempi.extend(dict(png=r["png"],tipo=r["compito"],id=r["id"]) for r in (a,b))
            visti.add(a["compito"])
    scrivi(out/"campione.jsonl",esempi)


def recupera_v2(root,out):
    """Riprende solo la produzione chiusa prima dell'errore nel controllo delle riserve."""
    cfg = leggi_json(A.CONFIG2.with_name("continuazioni_recupero.json"))
    d = root/("."+cfg["job"]+".part")
    base,iniziali = A.pilota(root)
    esigi(d.resolve()==d and cfg["file"]["protocollo.json"]==P.sha256_file(out/"protocollo.json")
          and cfg["file"]["ambiente.json"]==P.sha256_file(out/"ambiente.json"),"protocollo transitorio")
    (out/"png").mkdir()
    for nome,digest in cfg["file"].items():
        f = d/nome
        esigi(f.resolve()==f and P.sha256_file(f)==digest,nome)
        if nome not in ("ambiente.json","protocollo.json","future.json"):
            with (out/nome).open("xb") as dest:
                dest.write(f.read_bytes())
    storiche = {h for r in leggi(base/"riserve.jsonl") for h in r["png"]}
    hashes = [h for n in ("geometrie","famiglie","riserve") for r in leggi(out/(n+".jsonl")) for h in r["png"]]
    hashes.extend(r["png"] for s in ("train","sviluppo") for r in leggi(out/("altri-"+s+".jsonl")))
    esigi(len(hashes)==len(set(hashes)) and len(storiche)==96 and storiche<=set(hashes),"PNG o riserve")
    for h in hashes:
        f = (base if h in storiche else d)/"png"/(h+".png")
        esigi(f.resolve()==f and sha256(raw:=f.read_bytes()).hexdigest()==h,"PNG del transitorio")
        A.salva_png(out,h,raw)
    used = set(leggi_json(d/"future.json"))
    A.registra(used,set(cfg["lettore_mac"]))
    P.write_new_json(out/"future.json",sorted(used))
    P.write_new_json(out/"recupero.json",dict(cfg,riserva33652=sorted(storiche),png=len(hashes)))
    stats = verifica_v2(base,out,iniziali)
    campione(out)
    P.write_new_json(out/"controlli.json",stats)
    return stats


CONGELATI = ("famiglie.jsonl","riserve.jsonl","visibili.jsonl","chiavi.jsonl","testo-chiavi.jsonl",
             "testi-sviluppo.jsonl","altri-sviluppo.jsonl","scale.json")


def autentica(root,*,leggeri=False):
    """Segue i predecessori dal riscontro finale, senza riaprire copie, riserve tecniche o transitori."""
    cfg = A.SCI
    ref = cfg["indici"]
    ultimo = root/"33741/indice.json"
    esigi(P.sha256_file(ultimo)==ref["33741"],"33741")
    attesi = dict(leggi_json(ultimo)["precedenti"],**{"33741":ref["33741"]})
    links = {}
    for j in map(str,range(33735,33742)):
        f = root/j/"indice.json"
        h = P.sha256_file(f)
        esigi(f.resolve()==f and h==attesi[j]==ref.get(j,h),"origine "+j)
        x = leggi_json(f)
        esigi(x["job"]==j and x["ok"] is True and x["precedenti"]==links and
              x["sha"]=="e35786987599342cd8443b43eefa3883f7b0354d","predecessori")
        links[j] = h
        if j in ("33735","33736","33737"):
            for nome,e in x["files"].items():
                if leggeri and nome.startswith("png/"):
                    continue
                p = root/j/nome
                esigi(p.resolve()==p and p.stat().st_size==e["bytes"] and P.sha256_file(p)==e["sha256"],nome)
    for k,j in (("future","33735"),("batteria","33736")):
        esigi(P.sha256_file(root/j/(k+".json"))==cfg[k],k)
    v = leggi_json(root/"33737/ammissione.json")
    esigi(x["stats"]["ammissione"]==v and v["vincoli"]["indici"]=={k:links[k] for k in ("33735","33736")},
          "origine tecnica")
    used = leggi_json(root/"33735/future.json")
    esigi(len(used)==118072 and used==sorted(set(used)),"esclusioni")
    return set(used)


def testi_scienza(used,split,stat):
    import continuazioni_profondi as prof
    cfg = A.SCI
    quote = [(t,c,cfg["per_caso"][split]) for t,casi in cfg["profondi"].items() for c in casi]
    if split=="train":
        quote.extend((t,None,n) for t,n in cfg["testo_train"].items())
    vietate = {q for _,q,_ in recupero_pannelli.procedure()}
    for t,caso,n in quote:
        s = stat[split+"/"+t+"/"+str(caso)] = Counter()
        for j in range(cfg["tentativi_per_fonte"]):
            if s["ammessi"]==n:
                break
            key = A.seme3("testo",split,t,caso,j)
            rng = synth.rng_for(key)
            s["tentativi"] += 1
            dati = getattr(prof,t)(rng,caso,bool(s["ammessi"]%2)) if caso else problema(t,rng)
            if not dati:
                s["dominio"] += 1
                continue
            q,rag,x = dati
            if str(x) in re.findall(r"\d+",q) or q in vietate:
                s["copia"] += 1
                continue
            r = record(None,"testo","testo/"+t,q,box(x),derivazione=rag,indice=j,chiave=key,split=split)
            if caso:
                f,meta = prof.verifica(r)
                esigi(meta["caso"]==caso and meta["intermedi"]>=3 and meta["catena"]>=2,"dipendenze")
                r["meta"]["analisi"] = meta
            else:
                f,_ = identita(r)
            r.update(famiglia=f,id=A.seme3(split,t,f)[:24])
            m = impronte_testo(r)
            if used&m:
                s["equivalenza"] += 1
                continue
            A.registra(used,m)
            s["ammessi"] += 1
            yield r
        esigi(s["ammessi"]==n,"deficit testo "+t)


def fixture_scienza(used):
    import continuazioni_profondi as prof
    # Tutte le fixture nuove con contenuto matematico valido, comprese le simmetrie.
    for w,h,a,b in [(6,8,(2,4),(3,3)),(5,6,(1,1),(1,4)),(7,8,(2,3),(4,5))]:
        f = C.impronta(["cammini",prof.canonica(w,h,a,b)])
        used.update({"testo/"+f,"cammini/"+f})
    for t,casi in A.SCI["profondi"].items():
        for caso in casi:
            r = esempio_fixture(t,caso)
            used.update(impronte_testo(r))


def esempio_fixture(t,caso):
    import continuazioni_profondi as prof
    for j in range(100):
        z = getattr(prof,t)(synth.rng_for(A.seme3("fixture",t,caso,j)),caso,False)
        if z:
            q,rag,x = z
            if str(x) in re.findall(r"\d+",q):
                continue
            r = record(None,"testo","testo/"+t,q,box(x),derivazione=rag)
            r["famiglia"],r["meta"]["analisi"] = prof.verifica(r)
            return r
    raise ValueError("fixture")


def controllo_ce(testi,controlli):
    def chiave(r):
        return r["compito"],r["meta"]["analisi"]["caso"]
    def ordina(rows):
        return sorted(rows,key=lambda r:A.seme3("diagnostica",r["id"]))
    selezione = []
    nuovi = [r for r in testi if "analisi" in r["meta"]]
    for k in sorted(set(map(chiave,controlli))):
        for split,rows in [("controllo",controlli),("train",nuovi)]:
            campione = ordina([r for r in rows if chiave(r)==k])[:4]
            esigi(len(campione)==4,"gruppi CE")
            selezione.extend(dict(r,split=split) for r in campione)
    esigi(len(selezione)==len({r["famiglia"] for r in selezione})==32,"controlli")
    return selezione


def verifica_scienza(base,old,out):
    cfg = A.SCI
    used = set(leggi_json(old/"future.json"))
    fixture_scienza(used)
    for n in CONGELATI:
        esigi((old/n).read_bytes()==(out/n).read_bytes(),"congelato "+n)
    for f in (old/"png").iterdir():
        esigi(P.sha256_file(out/"png"/f.name)==f.stem,"riuso PNG")
    geo,vis,txt,ctrl = [leggi(out/(k+".jsonl")) for k in ("geometrie","altri-train","testi-train","controlli-ce")]
    for k,v,n in (("geometrie",geo,512),("altri-train",vis,2048),("testi-train",txt,2048)):
        esigi(v[:n]==leggi(old/(k+".jsonl")) and len(v)==2*n,"originali "+k)
    esigi(leggi(out/"ce.jsonl")==controllo_ce(txt,ctrl) and len(ctrl)==16,"campione CE")
    for r in ctrl+txt[2048:]:
        esigi(r["meta"]["split"]==("controllo" if r in ctrl else "train"),"split testo")
        A.registra(used,impronte_testo(r))
    esigi(len({r["id"] for r in ctrl+vis+txt})==8208 and len({r["domanda"] for r in ctrl+txt})==4112,"ID")
    alloc = leggi_json(base/"assegnazione.json")
    freq = dict(zip(A.TIPI,(G.APERTURE,G.PENDENZE)))
    scale = leggi_json(out/"scale.json")
    for r in geo[512:]:
        i, = map(G.da_specifica,r["specifiche"])
        h, = r["png"]
        A.train_ok(i,freq,alloc)
        A.M.gold(i)
        esigi([u for u in A.TIPI if A.valore(i,u) not in freq[u]]==([] if r["tipo"]=="storico" else [r["tipo"]])
              and all(r[u]==A.misure(i,u) and list(A.scala(r[u])) not in scale[u] for u in A.TIPI),"ruoli")
        err,raw = A.disegna([i])
        esigi(not err and sha256(raw[0]).hexdigest()==h==P.sha256_file(out/"png"/(h+".png")),"resa grafico")
        f = C.famiglia([i])
        marks = A.indici(i,h)|{"coppia/"+f}
        esigi(f==r["famiglia"] and sorted(marks)==r["impronte"],"geometria")
        A.registra(used,marks)
    for a,b in zip(vis[2048::2],vis[2049::2],strict=True):
        vs = [r["meta"]["spec"] for r in (a,b)]
        hs = [a["png"],b["png"]]
        fam,marks = marcatori(a["fonte"],vs,hs)
        esigi(a["famiglia"]==b["famiglia"]==fam and hs[0]!=hs[1] and a["domanda"]==b["domanda"]
              and a["risposta"]!=b["risposta"],"coppia")
        A.registra(used,marks)
        for r,v,h in zip((a,b),vs,hs):
            esigi(sha256(resa(r["fonte"],v)).hexdigest()==h==P.sha256_file(out/"png"/(h+".png"))
                  and (v["domanda"],v["gold"],v["compito"])==(r["domanda"],r["risposta"],r["compito"]),"resa")
    esigi(sorted(used)==leggi_json(out/"future.json"),"unione ricalcolata")
    copertura = A.diversita(geo,leggi(out/"famiglie.jsonl"))
    esigi(copertura==leggi_json(out/"diversita.json") and
          all(copertura["aggiunte"][k]>=n for k,n in cfg["minimi"].items()),"diversità")
    esigi(Counter(r["tipo"] for r in geo[512:])==cfg["train"] and
          Counter(r["compito"] for r in vis[2048:])==Counter(leggi_json(old/"controlli.json")["train"])-
          Counter({"testo/"+t:512 for t in cfg["testo_train"]}),"quote visive")
    esigi(Counter(r["compito"].split("/")[1] for r in txt)==
          dict({t:640 for t in cfg["testo_train"]},statistica=768,cammini=768),"quote testi")
    return dict(geometrie=len(geo),visivi=len(vis),testi=len(txt),impronte=len(used),aggiunte=copertura["aggiunte"])


def produci_scienza(root,out,pool):
    import shutil
    used = autentica(root)
    base,iniziali = A.pilota(root)
    old = root/"33735"
    esigi(verifica_v2(base,old,iniziali)==leggi_json(old/"controlli.json"),"riscontro 33735")
    fixture_scienza(used)
    for n in CONGELATI:
        shutil.copyfile(old/n,out/n)
    shutil.copytree(old/"png",out/"png")
    stat = {}
    ctrl = list(testi_scienza(used,"controllo",stat))
    scrivi(out/"controlli-ce.jsonl",ctrl)
    txt = leggi(old/"testi-train.jsonl")+list(testi_scienza(used,"train",stat))
    scrivi(out/"testi-train.jsonl",txt)
    scrivi(out/"ce.jsonl",controllo_ce(txt,ctrl))
    P.write_new_json(out/"scarti-testi.json",stat)
    A.estensione(pool,base,out,used,leggi(old/"geometrie.jsonl"))
    storiche = mm(root,out,used)
    vis = leggi(old/"altri-train.jsonl")+list(visivi(out,used,storiche,"train",estendi=True))
    scrivi(out/"altri-train.jsonl",vis)
    P.write_new_json(out/"future.json",sorted(used))
    stats = verifica_scienza(base,old,out)
    P.write_new_json(out/"controlli.json",stats)
    campione_scienza(out,vis,txt)
    return stats


def campione_scienza(out,vis,txt):
    geo = leggi(out/"geometrie.jsonl")
    foto = []
    for j in (0,1):
        for t in A.SCI["train"]:
            g = [r for r in geo[512*j:512*(j+1)] if r["tipo"]==t]
            for f in (lambda r:-sum(len(x["reasoning_content"]) for x in algebra(r,0,1)),
                      lambda r:min(r[u]["distanza"] for u in A.TIPI)):
                r = min(g,key=lambda r:(f(r),r["famiglia"]))
                foto.append(dict(png=r["png"][0],id=r["famiglia"],tipo=t,nuovo=j))
        v = vis[j*2048:(j+1)*2048]
        for t in sorted({r["compito"] for r in v}):
            k = next(i for i,r in enumerate(v) if r["compito"]==t)
            foto.extend(dict(png=r["png"],id=r["id"],tipo=t,nuovo=j) for r in v[k:k+2])
    scrivi(out/"campione.jsonl",foto)
    scrivi(out/"tracce.jsonl",tracce(txt))


def tracce(txt):
    rows = []
    for t,casi in A.SCI["profondi"].items():
        for caso in casi:
            g = [r for r in txt if r["meta"].get("analisi",{}).get("caso")==caso]
            for f in (lambda r:-len(r["reasoning_content"]),lambda r:Q(r["risposta"][7:-1])):
                rows.append(min(g,key=lambda r:(f(r),r["id"])))
    return rows
