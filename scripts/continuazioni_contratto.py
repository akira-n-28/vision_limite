"""Misure CPU fino a PackedCollator, nessun accesso ai parametri del modello."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import math
import numpy as np

from continuazioni_dati import A, G, P, C, esigi, firma, leggi, scrivi, leggi_json
from limite_vl import caricamento, continuazioni as K, train_utils as U, processing as pr
from limite_vl.collator import PackedCollator

VIE = ("c3","diretto","memoria")
NUMERI = ("prompt","svolgimento","risposta","delimitatori","eos","utili","lunghezza","patch","padding")


def processori(out):
    snap = caricamento.snapshot_violetto()
    idx = leggi_json(Path("docs/contratto/sonda-1.json"))["identita"]
    esigi(snap.resolve()==Path(idx["snapshot"]).resolve(),"snapshot")
    for nome,digest in idx["file_sha256"].items():
        esigi(P.sha256_file(snap/nome)==digest,nome)
    procs = {v:caricamento.processore("siglip2",v=="memoria") for v in VIE}
    template = (snap/"chat_template.jinja").read_text()
    esigi(all(p.tokenizer.chat_template==template and p.patch_order=="rows" for p in procs.values())
          and leggi_json(snap/"generation_config.json")["eos_token_id"]==pr.EOS_ID,"template o stop")
    P.write_new_json(out/"contratto.json",dict(versione=1,snapshot=str(snap),file=idx["file_sha256"],
        template=template,stop=pr.EOS_ID,prefill="",delimitatori=pr.THINK_TOKENS,
        prompt="apply_chat_template(add_generation_prompt=True)",coda="nuova",
        sorgenti={n:P.sha256_file(Path("src/limite_vl")/n) for n in
                  ("processing.py","collator.py","train_utils.py","continuazioni.py")}))
    return procs


def piano(rows):
    """Quattro rotazioni, una vista per tipo nel lotto. Le componenti restano nello stesso split."""
    alg = defaultdict(list)
    altri,testi = [],[]
    for r in rows:
        if r["fonte"]=="algebra":
            alg[r["famiglia"]].append(r)
        else:
            (testi if r["fonte"]=="testo" else altri).append(r)
    for lista in (testi,altri):
        lista.sort(key=lambda r:firma("piano",r["id"]))
    fam = sorted(alg,key=lambda k:firma("rotazione",k))
    n = len(fam)//4
    lotti = []
    for j in range(min(4*n,len(altri)//2,len(testi)//2)):
        giro,k = divmod(j,n)
        a = [alg[fam[4*k+z]][(z+giro)%4] for z in range(4)]
        esigi(len({r["compito"] for r in a})==len({r["famiglia"] for r in a})==4,"rotazione")
        lotto = a+altri[2*j:2*j+2]+testi[2*j:2*j+2]
        lotti.append(sorted(lotto,key=lambda r:firma(j,r["id"])))
    ids = {r["id"] for l in lotti for r in l}
    esigi(len(ids)==len(lotti)*8,"duplicazione")
    return lotti,[r for r in rows if r["id"] not in ids]


def collate(es):
    b = PackedCollator(max(map(len,es)))([[e] for e in es])
    K.controlla_lotto(b,es)
    t = U.token_supervisionati(b["labels"])
    esigi(t==int((b["labels"][:,1:]!=-100).sum())>0,"denominatore")
    return t


def partizione(es,rows,capacita,comune=False):
    if comune:
        v = [j for j,r in enumerate(rows) if r["patch"]]
        t = [j for j,r in enumerate(rows) if not r["patch"]]
        ordine = [v[0],t[0],v[1],t[1],*v[2:]]
        gruppi = [ordine[j:j+capacita] for j in range(0,8,capacita)]
        K.visione_utile(gruppi,rows)
    else:
        gruppi = U.dividi_microbatch(list(map(len,es)),capacita)
    token = [collate([es[j] for j in g]) for g in gruppi]
    tot = sum(r["utili"] for r in rows)
    esigi(sum(token)==tot and sorted(sum(gruppi,[]))==list(range(8)),"partizione")
    risultato = []
    for g,t,w in zip(gruppi,token,U.pesi_accumulo(token)):
        n = max(len(es[j]) for j in g)
        px = [rows[j]["patch"] for j in g if rows[j]["patch"]]
        esigi(t==sum(rows[j]["utili"] for j in g) and w==t/tot,"peso")
        risultato.append(dict(ids=[rows[j]["id"] for j in g],t=t,peso=w,solo_testo=not px,
            padding=sum(n-len(es[j]) for j in g),padding_patch=max(px,default=0)*len(px)-sum(px)))
    return risultato


def pixel(e,im):
    if im is None:
        return
    h,w = e.grids[0]
    px = e.patches[0].reshape(h,w,16,16,3).transpose(0,2,1,3,4).reshape(16*h,16*w,3)
    esigi(np.array_equal(px,np.asarray(im.convert("RGB"))),"ritaglio o scala inattesa")


def serializza(proc,r,im,via,lotto,esempi):
    e,stat,target = K.verifica(proc,r,im)
    pixel(e,im)
    tok = proc.tokenizer
    ids = e.input_ids.tolist()
    p = stat["prompt"]
    extra = {}
    if im is None:
        canon = tok.apply_chat_template(K.messaggi(r),tokenize=False,add_generation_prompt=False)
        prefisso = tok.apply_chat_template(K.messaggi(r)[:1],tokenize=False,add_generation_prompt=True)
        esigi(canon==prefisso+"<think>\n"+r["reasoning_content"]+"\n</think>\n\n"+r["risposta"]+
              "<|im_end|>\n" and tok(prefisso,add_special_tokens=False)["input_ids"]==ids[:p],"canonico")
        c = tok(canon,add_special_tokens=False)["input_ids"]
        diff = next((j for j,(a,b) in enumerate(zip(c,ids)) if a!=b),min(len(c),len(ids)))
        stat.update(canonico=len(c),prima_divergenza=diff)
        extra["canonico"] = canon
    key = via,r["compito"]
    if key not in esempi:
        if im is not None:
            # F1 a contenuto controllato. Anche per la soluzione isola i due tag sul solo visibile.
            st = dict(r,reasoning_content="")
            breve = K.prepara(proc,st,im)
            storico = proc.encode(K.dati.messaggi(r["domanda"],r["risposta"],"f1-prefill-vuoto"),
                                  [im],max_patches=pr.exact_patches(im.height,im.width))
            delta = np.flatnonzero(storico.labels!=breve.labels).tolist()
            esigi(np.array_equal(storico.input_ids,breve.input_ids) and delta==[p,p+1],"prefill storico")
            extra["f1"] = dict(delta_label=delta,input_uguali=True,lunghezza=len(storico),
                utili_storico=int((storico.labels[1:]!=-100).sum()),utili_breve=int((breve.labels[1:]!=-100).sum()),
                confronto="solo risposta visibile",prefill=pr.F1_PREFILL)
        esempi[key] = dict(via=via,id=r["id"],compito=r["compito"],messaggi=K.messaggi(r),ids=ids,
            labels=e.labels.tolist(),decodifica=tok.decode(ids,skip_special_tokens=False,
            clean_up_tokenization_spaces=False),**extra)
    info = {k:r[k] for k in ("id","famiglia","compito","fonte","png")}
    return e,dict(info,via=via,lotto=lotto,modalita="visiva" if im else "pura",target=C.impronta(target),
                  input=C.impronta(ids),**stat)


def riassumi(rows):
    gruppi = defaultdict(list)
    for r in rows:
        for campo in ("via","fonte","compito","modalita","lotto"):
            gruppi[r["via"],campo,r[campo]].append(r)
    for (via,campo,val),g in gruppi.items():
        stats = {}
        for k in NUMERI:
            v = sorted(r[k] for r in g)
            stats[k] = dict(totale=sum(v),mediana=median(v),p95=v[math.ceil(.95*len(v))-1],massimo=v[-1])
        yield dict(via=via,campo=campo,valore=val,esposizioni=len(g),unici=len({r["id"] for r in g}),
                   famiglie=len({r["famiglia"] for r in g}),quota=sum(r["utili"] for r in g)/
                   sum(r["utili"] for r in gruppi[via,"via",via]),griglie=Counter(str(r["griglie"]) for r in g),
                   **stats)


def carica(d,r):
    if r["png"] is None:
        return None
    return K.dati.immagine((d/"png"/(r["png"]+".png")).read_bytes())


def simula(d,out):
    procs = processori(out)
    # Anche i due membri di sviluppo attraversano il preprocessing, senza generazione.
    scale = []
    for r in leggi(d/"visibili.jsonl"):
        im = carica(d,r)
        e = procs["c3"].encode(K.dati.messaggi(r["somma"]),[im],
            max_patches=pr.exact_patches(im.height,im.width),add_generation_prompt=True)
        pixel(e,im)
        scale.append(dict(id=r["id"],larghezza=im.width,altezza=im.height,griglia=e.grids[0],scala=1))
    scrivi(out/"scale.jsonl",scale)
    lotti,resto = piano(leggi(d/"candidato.jsonl"))
    esempi,risultati,piani,extra = {},[],[],[]
    for j,lotto in enumerate(lotti+[[r] for r in resto]):
        ims = [carica(d,r) for r in lotto]
        per_via = {}
        for via,proc in procs.items():
            es,rows = zip(*(serializza(proc,r,im,via,j,esempi) for r,im in zip(lotto,ims)))
            per_via[via] = rows
            if len(lotto)<8:
                collate(es)
                extra.extend(rows)
                continue
            if j==0:
                tv = [next(e for e in es if bool(e.patches)==flag) for flag in (False,True)]
                for ordine in (tv[:1],tv,tv[::-1]):
                    collate(ordine)
            den = sum(r["utili"] for r in rows)
            for e,r in zip(es,rows):
                r.update(padding=max(map(len,es))-len(e),quota_lotto=r["utili"]/den)
            risultati.extend(rows)
            for cap,comune in ((8,False),(4,False),(2,False),(2,True),(4,True)):
                parti = partizione(es,rows,cap,comune)
                piani.append(dict(via=via,lotto=j,T=den,capacita=cap,comune=comune,micro=parti,
                                  solo_testo=sum(x["solo_testo"] for x in parti),
                                  padding=sum(x["padding"] for x in parti)))
        for v in VIE[1:]:
            K.confronta(per_via["c3"],per_via[v])
        esigi([dict(r,via="diretto") for r in per_via["c3"]]==list(per_via["diretto"]),"diretto")
        if j%32==0:
            print("lotto",j,flush=True)
    scrivi(out/"per-id.jsonl",risultati)
    scrivi(out/"fuori-lotto.jsonl",extra)
    scrivi(out/"lotti.jsonl",piani)
    scrivi(out/"aggregati.jsonl",list(riassumi(risultati)))
    scrivi(out/"decodifiche.jsonl",list(esempi.values()))
    return dict(lotti=len(lotti),resto=len(resto),esempi=len(risultati)//3)


def riscontro(d,token,out):
    from continuazioni_dati import verifica
    stats = verifica(d,out)
    lotti,resto = piano(leggi(d/"candidato.jsonl"))
    rows = leggi(token/"per-id.jsonl")
    esigi(len(rows)==24*len(lotti) and len(leggi(token/"fuori-lotto.jsonl"))==len(resto)*3,"copertura")
    esigi(list(riassumi(rows))==leggi(token/"aggregati.jsonl"),"aggregati")
    index = {(r["via"],r["id"]):r for r in rows}
    micro = leggi(token/"lotti.jsonl")
    esigi(len(micro)==len(lotti)*15==len({(r["via"],r["lotto"],r["capacita"],r["comune"]) for r in micro}),
          "partizioni")
    for r in micro:
        via,j = r["via"],r["lotto"]
        ids = [x["id"] for x in lotti[j]]
        esigi(sorted(ids)==sorted(i for m in r["micro"] for i in m["ids"]),"permutazione")
        for m in r["micro"]:
            g = [index[via,i] for i in m["ids"]]
            esigi(m["t"]==sum(x["lunghezza"]-x["prompt"] for x in g)
                  and m["peso"]==m["t"]/r["T"] and (not r["comune"] or any(x["patch"] for x in g)),"micro")
        esigi(r["T"]==sum(index["c3",i]["utili"] for i in ids),"T")
    # Campione a criterio fisso, estremi di lunghezza e denominatori negativi.
    ids = {r["id"] for r in leggi(token/"decodifiche.jsonl")}
    for v in VIE:
        for k in ("lunghezza","patch","utili"):
            g = [r for r in rows if r["via"]==v]
            if g:
                ids.add(max(g,key=lambda r:r[k])["id"])
    geo = leggi(d/"geometrie.jsonl")
    if geo:
        f = max(geo,key=lambda g:(g["pendenza"]["grezzo"]<0,g["apertura"]["mcd"],g["pendenza"]["mcd"]))
        ids.update(r["id"] for r in rows if r["famiglia"]==f["famiglia"])
    sample = [r for r in leggi(d/"candidato.jsonl") if r["id"] in ids]
    hashes = {r["png"] for r in sample if r["png"]}
    for t in A.TIPI:
        fam = [r for r in leggi(d/"famiglie.jsonl") if r["tipo"]==t]
        if fam:
            hashes.update(max(fam,key=lambda r:r["misure"]["ridotto"])["png"])
    scrivi(out/"campione.jsonl",sample)
    (out/"rese").mkdir()
    for h in sorted(hashes):
        nome = h+".png"
        (out/"rese"/nome).write_bytes((d/"png"/nome).read_bytes())
    return stats
