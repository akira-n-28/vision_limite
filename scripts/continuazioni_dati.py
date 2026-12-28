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


def algebra(r,j):
    i = G.da_specifica(r["specifiche"][0])
    base = dict(specifica=r["specifiche"][0],geometria=G.digest_geometria(i),problema=G.digest_problema(i),
                famiglia=r["famiglia"],png=r["png"][0],split="train")
    viste = list(D.viste(base,j,j%2 ^ (j//8)%2))
    D.verifica_viste(viste)
    for n in (0,1,2,7):
        v = viste[n]
        op = v["meta"]["operazione"]
        risposta = v["target"]["VT"]
        rag = ""
        if op:
            vt = E.estendi(i,risposta)
            fatti = G.premesse(i)+"\n" if n==2 else ""
            fine = box(G.gold(i,op))
            righe = [passaggio(i,t) for t in A.TIPI]
            rag = fatti+"\n".join(righe)+"\n"+vt.removeprefix(fatti).removesuffix(" = "+fine)
            risposta = fine
        yield record(r["famiglia"],"algebra",v["compito"],v["domanda"],risposta,base["png"],rag,
                     op=op,ruolo=v["meta"]["ruolo"],sola_y=v["meta"]["sola_y"])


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


def visivi(out,used,storiche):
    scarti = Counter()
    for fonte,quota in CFG["visivi"].items():
        n = 0
        for j in range(CFG["tentativi_per_fonte"]):
            if n==quota:
                break
            key = firma("altro",fonte,j)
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
    P.write_new_json(out/"scarti-visivi.json",scarti)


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
