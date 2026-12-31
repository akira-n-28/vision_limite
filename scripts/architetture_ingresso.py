"""Lettore unico delle viste effettive. Contratto storico v2 intatto."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import math
import re

import calibrazione_ingresso as I
import replay_ingresso as R
import replay_piano as RP
from calibrazione_ingresso import C, K, P, esigi, leggi, leggi_json
from limite_vl import architetture as A
from limite_vl.recupero_c3 import impronta

INDICE = "6efef3e4a432e0be5ff996669536d3b43510aa33cba2030e1078f620d83bf509"
MICRO = [[0,6],[1,7],[2,3],[4,5]]
BREVI = {"algebra/lettura","algebra/estrazione","tabella/cella","spazio/lato","spazio/verticale",
         "formule/dettaglio","formule/trascrizione"}
LUNGHI = {"algebra/figura","algebra/premesse","tabella/calcolo","testo/calcolo"}
MM = {"coord","shapes","polygon","function","grafici","pagine"}


def modalita_v2(t,q):
    """Solo compito e richiesta cieca. Il ramo del serializer viene scelto prima della chiave."""
    if t=="tabella/calcolo":
        esigi(re.fullmatch(r"Compute \(value at row [A-H], column [P-W]\) [+-] "
                           r"\(value at row [A-H], column [P-W]\)\.",q),"calcolo tabella")
        return "testo/calcolo"
    if t=="testo/calcolo":
        esigi(re.fullmatch(r"Compute \d{3} [+-] \d{3}\.",q),"premesse tabella")
    esigi(t in BREVI or t in LUNGHI or t.split("/")[0] in MM or t.startswith("testo/"),"compito "+t)
    return t


def serializza(proc,r,raw,ctx):
    t = modalita_v2(r["compito"],r["domanda"])
    h = r.get("donatore",r["png"])
    esigi((raw is None and h is None) or (raw and sha256(raw).hexdigest()==h),"immagine o donatore")
    im = K.dati.immagine(raw) if raw else None
    vista = dict(r,compito=t,png=h,fonte="vista" if h else "testo")
    e,stat,target = K.verifica_v2(proc,vista,im)
    C.pixel(e,im)
    ids = R.residuo(proc,vista,e)
    if "donatore" in r:
        esigi(r["fonte"]=="testo" and r["png"] is None and not K.breve(t),"replay")
        puro,_,ref = K.verifica_v2(proc,r,None)
        esigi(ids==puro.input_ids.tolist() and target==ref,"testo alterato")
    seg = C.segmenti(proc.tokenizer,vista,target)
    esigi(len(e)<=ctx and sum(seg.values())==stat["utili"],"contesto o segmenti")
    return e,dict(stat,id=r["id"],tipo=r["tipo"],png=h,segmenti=seg,residuo=impronta(ids),
                  target=impronta(target),input=impronta(e.input_ids.tolist()))


def autentica(d,digest,nomi,sha=None):
    f = d/"indice.json"
    esigi(P.sha256_file(f)==digest,"indice "+d.name)
    ix = leggi_json(f)
    esigi(ix["ok"] and ix["job"]==d.name and (sha is None or ix["sha"]==sha),"produttore")
    for n in nomi:
        p = d/n
        esigi(p.resolve()==p.absolute() and P.sha256_file(p)==ix["files"][n]["sha256"],"origine "+n)
    return ix


def catena(cont,rep):
    d,b,v = cont/"33746",cont/"33747",rep/"33918"
    org = RP.STORICO["origini"]
    autentica(d,org[d.name],["future.json","geometrie.jsonl","controlli-ce.jsonl","ce.jsonl"],
              RP.STORICO["training"])
    x = autentica(b,org[b.name],["piano.jsonl","per-id.jsonl","lotti.jsonl","contratto.json",
                  "selezione.json","ingressi.jsonl"],RP.STORICO["training"])
    esigi(x["precedenti"]=={"33746":org["33746"]} and P.sha256_file(b/"piano.jsonl")==A.PIANO_BC,"33747")
    for n,h in leggi_json(b/"contratto.json")["sorgenti"].items():
        esigi(P.sha256_file(Path("src/limite_vl")/n)==h,"contratto "+n)
    nomi = [k+"-"+via+".jsonl" for via in C.VIE for k in ("righe","lotti")]
    autentica(v,INDICE,nomi+["manifesto.json","viste.jsonl","associazioni.jsonl","abbinamenti.jsonl"],
              "eca7e07fc6adae5fbdfc3a04e4062ed9a3037f2b")
    esigi(P.sha256_file(v/"manifesto.json")==A.VISTE and leggi_json(v/"manifesto.json")["firme"]
          ==RP.CFG["firme"],"33918")
    lotti,viste = leggi(b/"piano.jsonl"),leggi(v/"viste.jsonl")
    esigi([r for r in viste if r["donatore"]]==leggi(v/"associazioni.jsonl") and
          len(lotti)==2048 and len(viste)==16384,"associazioni")
    geo = {g["famiglia"]:g["png"][0] for g in leggi(d/"geometrie.jsonl")}
    per_id = leggi(b/"per-id.jsonl")
    forme = {}
    for r in per_id:
        if r["png"]:
            grid, = r["griglie"]
            esigi(forme.setdefault(r["png"],grid)==grid,"forma non univoca")
    for n,lotto in enumerate(lotti):
        for j,r in enumerate(lotto):
            x = viste[n*8+j]
            esigi(all(x[k]==r[k] for k in ("id","origine","contenuto","compito","fonte"))
                  and (x["lotto"],x["pos"])==(n,j) and x["vista"]==impronta([r["domanda"],r["compito"],x["png"]])
                  and (x["png"]==r["png"] if not x["donatore"] else
                       j in (6,7) and x["png"]==geo[x["donatore"]] and x["png"] not in [y["png"] for y in lotto[:6]]),
                  "associazione "+r["id"])
    return lotti,viste,forme,per_id


def griglie(v,forme):
    righe = [(r["pos"],r["id"],r["png"],forme[r["png"]]) for r in v if r["png"]]
    esigi(len(righe)==7 and [x[0] for x in righe[:6]]==list(range(6))
          and righe[6][0] in (6,7) and sum(bool(r["donatore"]) for r in v)==1,"sette immagini")
    esigi(v[righe[-1][0]]["donatore"],"donatore assente")
    return righe


def riscontro(cont,rep,out):
    lotti,viste,forme,per = catena(cont,rep)
    gr = [griglie(viste[8*n:8*n+8],forme) for n in range(2048)]
    C.scrivi(out/"griglie-bc.jsonl",gr)
    risultati = {}
    for via in C.VIE:
        righe = {r["id"]:r for r in leggi(rep/"33918"/f"righe-{via}.jsonl")}
        attesi = leggi(rep/"33918"/f"lotti-{via}.jsonl")
        canonici = {r["id"]:r for r in per if r["via"]==via}
        esigi(len(righe)==len(canonici)==16384 and len(attesi)==2048,"copertura")
        fasi = [Counter(),Counter()]
        for n,b in enumerate(attesi):
            v = viste[8*n:8*n+8]
            rows = [righe[x["id"]] for x in v]
            den = sum(r["utili"] for r in rows)
            s = fasi[n>=256]
            s.update(lotti=1,micro=4,token=den)
            esigi(n==b["lotto"] and [j for j in range(8) if b["zero"][j]!=b["trattato"][j]]
                  ==[gr[n][-1][0]],"firma trattamento")
            for x,r in zip(v,rows,strict=True):
                ca = canonici[x["id"]]
                esigi(all(r[k]==x[k] for k in ("id","lotto","pos","png","condizione")) and
                      r["patch"]==(math.prod(forme[x["png"]]) if x["png"] else 0)
                      and r["target"]==ca["target"] and r["utili"]==ca["utili"],"riga")
                s.update([x["condizione"]])
                s.update(immagini=int(bool(r["png"])),patch=r["patch"],donatori=r["patch"]*bool(x["donatore"]),
                         testuali=r["utili"]*(x["fonte"]=="testo"),tabelle=int(x["compito"]=="tabella/cella"),
                         token_tabelle=r["utili"]*(x["compito"]=="tabella/cella"),spazio=int(x["compito"]=="spazio/lato"))
            for m,g in zip(b["micro"],MICRO,strict=True):
                esigi(m["ids"]==[rows[j]["id"] for j in g] and m["t"]==sum(rows[j]["utili"] for j in g)
                      and m["peso"]==m["t"]/den,"microcoppia")
            if n==256:
                esigi([m["t"] for m in b["micro"]]==[49,161,592,8] and den==810,"lotto 257")
        esigi(fasi[0]["token"]==215512 and fasi[1]==dict(lotti=1792,micro=7168,token=1506222,
            ordinaria=10752,puro=1792,estranea=1792,immagini=12544,patch=14074104,donatori=2358396,
            testuali=332681,tabelle=1106,token_tabelle=4424,spazio=1132),"suffisso")
        risultati[via] = dict(B=fasi[0],C=fasi[1],firme=impronta([b["trattato"] for b in attesi]))
    P.write_new_json(out/"riscontro-bc.json",risultati)
    return risultati


def lotto(proc,records,pngs,ctx,n,*,viste=None,atteso=None):
    """Stesso controllo in ammissione e subito prima dell'uso. Mai griglie canoniche per il donatore."""
    bc = viste is not None
    esigi(len(records)==8 and (not bc or len(viste)==8),"lotto")
    es,rows,firme = [],[],[]
    for j,r in enumerate(records):
        if bc:
            v = viste[j]
            esigi((n,j,r["id"])==(v["lotto"],v["pos"],v["id"]) and
                  v["vista"]==impronta([r["domanda"],r["compito"],v["png"]]),"vista")
            r = dict(r,tipo=v["condizione"],**({"donatore":v["png"]} if v["donatore"] else {}))
            esigi(r.get("donatore",r["png"])==v["png"],"PNG")
        h = r.get("donatore",r["png"])
        e,x = serializza(proc,r,pngs[h] if h else None,ctx)
        sig = impronta([r["id"],h,e.input_ids.tolist(),e.labels.tolist(),e.memory_start,x["griglie"]])
        es.append(e)
        rows.append(dict(x,lotto=n,pos=j,fonte=r["fonte"],compito=r["compito"],firma=sig))
        firme.append(sig)
    if bc:
        esigi(atteso is not None and firme==atteso["trattato"] and sum(bool(e.patches) for e in es)==7,
              "firma trattato")
        micro = C.partizione(es,rows,2,True,canone=MICRO)
        esigi(micro==atteso["micro"],"griglie o denominatori")
    else:
        esigi(all(e.patches for e in es),"otto immagini")
        micro = [dict(t=C.collate(es),peso=1.,ids=[x["id"] for x in rows])]
    for g in MICRO if bc else [range(8)]:
        width = max(len(es[i]) for i in g)
        px = max(rows[i]["patch"] for i in g)
        for i in g:
            x = rows[i]
            x.update(padding=width-x["lunghezza"],padding_patch=px-x["patch"] if x["patch"] else 0,
                     dense=width,accessi=0 if x["banca"] is None else (len(es[i])-x["banca"])*(x["patch"]//4))
    return es,rows,micro


def carichi(rows):
    tokens = sum(x["utili"] for x in rows)
    d = dict(lotto=rows[0]["lotto"],lunghezza=max(x["lunghezza"] for x in rows),
             patch=sum(x["patch"] for x in rows),celle=max(x["patch"] for x in rows)//4,
             dense=sum(x["dense"] for x in rows),token=tokens)
    return dict(d,densita=tokens/d["dense"],coppie=d["dense"]*d["celle"],
                attenzione=d["dense"]*d["lunghezza"])


def estremi(profili):
    return {k:max(profili,key=lambda x:(x[k],-x["lotto"]))["lotto"]
            for k in ("lunghezza","patch","celle","token","densita","coppie","attenzione")}


def contabilita(righe):
    cnt = defaultdict(Counter)
    for n in range(0,len(righe),8):
        blocco = righe[n:n+8]
        den = sum(x["utili"] for x in blocco)
        for r in blocco:
            for k in (r["tipo"],"compito/"+r["compito"],"finestra/"+str(n//2048)+"/"+r["tipo"],"totale"):
                x = cnt[k]
                x.update(usi=1,passi_equivalenti=1/8,quota_loss=r["utili"]/den)
                x.update({i:r[i] for i in ("utili","patch","dense","padding","padding_patch","accessi")})
                x.update({"segmento/"+a:b for a,b in r["segmenti"].items()})
    for s in cnt.values():
        s["frazione_media_lotto"] = s["quota_loss"]/(len(righe)//8)
        s["quota_token"] = s["utili"]/cnt["totale"]["utili"]
        s["quota_passi_equivalenti"] = s["usi"]/len(righe)
    return dict(cnt)


def verifica_completa(procs,lotti,pngs,out,ctx,*,rep=None):
    """Le quattro Memorie condividono il medesimo input. C3 e Diretto usano lo stesso processore."""
    bc = rep is not None
    d = "bc" if bc else "a"
    viste = leggi(rep/"33918/viste.jsonl") if bc else None
    comparatore = None
    riepilogo = {}
    for via in ("c3","memoria"):
        proc = procs[via]
        if bc:
            bb = leggi(rep/"33918"/f"lotti-{via}.jsonl")
            if via=="c3":
                esigi(bb==leggi(rep/"33918/lotti-diretto.jsonl"),"ingressi diretti")
        righe,profili = [],[]
        for n,b in enumerate(lotti):
            if n%256==0:
                print("verifica",d,via,n,flush=True)
            kw = dict(viste=viste[8*n:8*n+8],atteso=bb[n]) if bc else {}
            _,rows,_ = lotto(proc,b,pngs,ctx,n,**kw)
            righe.extend(rows)
            profili.append(carichi(rows))
        key = impronta([[r[k] for k in ("id","residuo","target","utili","png","griglie")] for r in righe])
        esigi(comparatore in (None,key),"divergenza vie")
        comparatore = key
        C.scrivi(out/f"righe-{d}-{via}.jsonl",righe)
        C.scrivi(out/f"profili-{d}-{via}.jsonl",profili)
        riepilogo[via] = dict(totali=contabilita(righe),
                            B=contabilita(righe[:2048]) if bc else None,
                            C=contabilita(righe[2048:]) if bc else None,
                            firma=impronta([x["firma"] for x in righe]),
                            comune=key,estremi=estremi(profili),
                            estremi_C=estremi(profili[256:]) if bc else None)
    P.write_new_json(out/f"profili-{d}.json",riepilogo)
    return riepilogo
