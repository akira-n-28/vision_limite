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


def processori(out,storico=None):
    snap = caricamento.snapshot_violetto()
    idx = leggi_json(Path("docs/contratto/sonda-1.json"))["identita"]
    esigi(snap.resolve()==Path(idx["snapshot"]).resolve(),"snapshot")
    for nome,digest in idx["file_sha256"].items():
        esigi(P.sha256_file(snap/nome)==digest,nome)
    procs = {v:caricamento.processore("siglip2",v=="memoria") for v in VIE}
    template = (snap/"chat_template.jinja").read_text()
    esigi(all(p.tokenizer.chat_template==template and p.patch_order=="rows" for p in procs.values())
          and leggi_json(snap/"generation_config.json")["eos_token_id"]==pr.EOS_ID,"template o stop")
    if storico:
        esigi(all(storico[k]==v for k,v in dict(snapshot=str(snap),file=idx["file_sha256"],
              template=template,stop=151643).items()),"contratto 33653")
    P.write_new_json(out/"contratto.json",dict(versione=2 if storico else 1,snapshot=str(snap),file=idx["file_sha256"],
        template=template,stop=pr.EOS_ID,prefill={"brevi":pr.F1_PREFILL,"soluzioni":""} if storico else "",delimitatori=pr.THINK_TOKENS,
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


def partizione(es,rows,capacita,comune=False,*,canone=None):
    if canone is not None:
        esigi(comune and capacita==2 and [r["fonte"]=="testo" for r in rows]==[False]*6+[True]*2
              and canone==[[0,6],[1,7],[2,3],[4,5]],"ruoli del piano")
        gruppi = canone
        K.visione_utile(gruppi,rows)
    elif comune:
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


def contenuto(r):
    return C.impronta([r[k] for k in ("png","domanda","reasoning_content","risposta")])


def piano_v2(geometrie,visivi,testi):
    import continuazioni_dati as B
    coppie = defaultdict(list)
    for r in visivi:
        coppie[r["famiglia"]].append(r)
    for g in coppie.values():
        esigi(len(g)==2 and g[0]["domanda"]==g[1]["domanda"] and g[0]["png"]!=g[1]["png"]
              and g[0]["risposta"]!=g[1]["risposta"],"coppia incompleta")
    n = min(len(geometrie),len(visivi)//4,len(testi)//4)//4*4
    esigi(n>0,"piano vuoto")
    geo = sorted(geometrie,key=lambda r:A.chiave("train",r["famiglia"]))[:n]
    testi = sorted(testi,key=lambda r:A.chiave("testo",r["id"]))[:4*n]
    visivi = [r for f in sorted(coppie,key=lambda f:A.chiave("visivo",f))[:2*n] for r in coppie[f]]
    lotti = []
    for p in (1,2):
        viste = [list(B.algebra(g,j,p)) for j,g in enumerate(geo)]
        for k in range(n):
            blocco,giro = divmod(k,4)
            lotto = [viste[4*blocco+(z+giro)%4][z] for z in range(4)]
            j = len(lotti)*2
            lotto += visivi[j:j+2]+testi[j:j+2]
            rows = []
            for pos,r in enumerate(lotto):
                h = contenuto(r)
                rows.append(dict(r,versione=2,origine=r.get("origine",r["id"]),contenuto=h,
                                 passaggio=p,id=A.chiave(len(lotti),pos,h)[:24]))
            lotti.append(rows)
    verifica_piano(lotti)
    return lotti


def verifica_piano(lotti,*,scientifico=False):
    indice = A.seme3 if scientifico else A.chiave
    procedure = set(A.V2["testo_train"])
    if scientifico:
        procedure.update(A.SCI["profondi"])
    import continuazioni_dati as B
    copertura = defaultdict(dict)
    origini,fam,frequenze = set(),{},Counter()
    for j,g in enumerate(lotti):
        p = 1+int(j>=len(lotti)//2)
        esigi(len(g)==8 and [r["compito"] for r in g[:4]]==["algebra/"+c for c in B.D.COMPITI]
              and len({r["famiglia"] for r in g[:4]})==4,"rotazione")
        a,b = g[4:6]
        esigi(a["famiglia"]==b["famiglia"] and a["png"]!=b["png"] and a["risposta"]!=b["risposta"]
              and a["domanda"]==b["domanda"] and a["famiglia"] not in fam,"coppia")
        for z,r in enumerate(g):
            f,h = r["famiglia"],contenuto(r)
            esigi(r["passaggio"]==p and r["contenuto"]==h and r["id"]==indice(j,z,h)[:24]
                  and (z>=6)==(r["png"] is None)==(r["fonte"]=="testo") and
                  (z<4)==(r["fonte"]=="algebra") and r["origine"] not in origini,"ordine o modalità")
            origini.add(r["origine"])
            frequenze[h] += 1
            esigi(fam.setdefault(f,r["fonte"])==r["fonte"],"famiglia")
            if z<4:
                esigi((p,z) not in copertura[f],"vista ripetuta")
                copertura[f][p,z] = r
            if z>=6:
                esigi(r["compito"].split("/")[1] in procedure,"procedura")
    esigi(len(copertura)*2==len(lotti) and len(fam)==7*len(copertura),"molteplicità")
    for g in copertura.values():
        esigi(len(g)==8 and len({r["png"] for r in g.values()})==1 and
              g[1,0]["meta"]["ruolo"]!=g[2,0]["meta"]["ruolo"] and
              g[1,1]["contenuto"]==g[2,1]["contenuto"],"viste e punto")
        for p in (1,2):
            a,b = g[p,2],g[p,3]
            esigi({a["meta"]["op"],b["meta"]["op"]}==set(G.ALGEBRICI) and
                  a["meta"]["op"]==g[3-p,3]["meta"]["op"] and
                  "\n" not in a["domanda"] and b["domanda"].startswith(g[p,1]["risposta"]+"\n"),"inversione")
    esigi(Counter(frequenze.values())=={1:14*len(copertura),2:len(copertura)},"ripetizioni nascoste")


def scegli(lotti):
    esigi(len(lotti)>=24 and len(lotti)%2==0,"servono 24 lotti")
    n = len(lotti)//2
    presi = []
    for campo in ("token","patch","padding","lunghezza","area","testo"):
        for p in (0,1):
            presi.append(max((j for j in range(p*n,(p+1)*n) if j not in presi),
                             key=lambda j:lotti[j][campo]))
    inizi = [j for j in range(len(lotti)-11) if not set(range(j,j+12))&set(presi)]
    if not inizi:
        return presi+[j for j in range(len(lotti)) if j not in presi][:12]
    base = min(inizi,key=lambda j:abs(j-n//2))
    return presi+list(range(base,base+12))


def riepilogo_v2(rows):
    gruppi = defaultdict(list)
    for r in rows:
        for p in (0,r["passaggio"]):
            for t in ("tutto",r["compito"],r["fonte"] if r["fonte"] in ("algebra","testo") else "altro"):
                gruppi[r["via"],p,t].append(r)
    for (via,p,t),g in gruppi.items():
        tot = gruppi[via,p,"tutto"]
        utili = sum(r["utili"] for r in g)
        yield dict(via=via,passaggio=p,compito=t,esposizioni=len(g),unici=len({r["contenuto"] for r in g}),
                   famiglie=len({r["famiglia"] for r in g}),utili=utili,quota=utili/sum(r["utili"] for r in tot),
                   media=sum(r["quota_lotto"] for r in g)/(len(tot)//8),griglie=Counter(str(r["griglie"]) for r in g),
                   misure={k:[sum(r[k] for r in g),max(r[k] for r in g)] for k in NUMERI})


def simula_v2(d,out,storico,*,origine=None):
    import continuazioni_dati as B
    import calibrazione_ingresso as I
    procs = processori(out,storico)
    riuso = {}
    if origine:
        import continuazioni_intermedia as V
        esigi(leggi_json(out/"contratto.json")==leggi_json(origine/"contratto.json"),"contratto 33736")
        V.congela(d,origine,out,procs)
        riuso = {(r["via"],r["origine"]):r for r in leggi(origine/"per-id.jsonl")}
    else:
        B.sviluppo_separato(d,out)
    for r in leggi(d/"visibili.jsonl")+leggi(d/"altri-sviluppo.jsonl"):
        im = carica(d,r)
        for proc in procs.values():
            pixel(K.prompt_v2(proc,r.get("somma") or r["domanda"],r.get("compito","algebra/figura"),im),im)
    dati = [leggi(d/(n+".jsonl")) for n in ("geometrie","altri-train","testi-train")]
    if origine:
        base = leggi(origine/"piano.jsonl")
        lotti = piano_scienza(*dati,base)
        scrivi(out/"finestre.jsonl",verifica_scienza(lotti,base))
    else:
        lotti = piano_v2(*dati)
    scrivi(out/"piano.jsonl",lotti)
    rows,parti,schede = [],[],[]
    for j,g in enumerate(lotti):
        ims = [carica(d,r) for r in g]
        valori = {}
        for via,proc in procs.items():
            es,stats = [],[]
            for r,im in zip(g,ims,strict=True):
                e,st,target = K.verifica_v2(proc,r,im)
                pixel(e,im)
                es.append(e)
                info = {k:r[k] for k in ("id","famiglia","compito","fonte","png","passaggio","contenuto","origine")}
                stats.append(dict(info,via=via,lotto=j,target=C.impronta(target),input=C.impronta(e.input_ids.tolist()),**st))
                if origine:
                    seg = segmenti(proc.tokenizer,r,target)
                    stats[-1]["segmenti"] = seg
                    ref = riuso.pop((via,r["origine"]),None)
                    if ref:
                        esigi(all(stats[-1][k]==ref[k] for k in ("input","target","utili","contenuto","griglie","banca")),
                              "token di origine")
            micro = partizione(es,stats,2,True)
            gruppi = I.coppie(stats,micro)
            den = sum(x["t"] for x in micro)
            for gruppo in gruppi:
                for i in gruppo:
                    stats[i].update(padding=max(len(es[k]) for k in gruppo)-len(es[i]),quota_lotto=stats[i]["utili"]/den)
            valori[via] = stats
            K.confronta(valori["c3"],stats)
            rows.extend(stats)
            parti.append(dict(via=via,lotto=j,micro=micro))
        schede.append(dict(token=den,patch=sum(r["patch"] for r in stats),
            padding=max(sum(r["padding"] for r in v) for v in valori.values()),
            lunghezza=max(r["lunghezza"] for r in valori["c3"]),area=max(r["patch"] for r in stats),
            testo=max(r["lunghezza"] for r in stats if not r["png"])))
        if j%100==0:
            print("CPU",j,flush=True)
    scrivi(out/"per-id.jsonl",rows)
    scrivi(out/"lotti.jsonl",parti)
    scrivi(out/"misure.jsonl",list(riepilogo_v2(rows)))
    esigi(not riuso,"copertura token 33736")
    selezione = list(range(2048)) if origine else scegli(schede)
    x = dict(lotti=selezione,schede=schede,totale=len(lotti),piano=P.sha256_file(out/"piano.jsonl"),
             contratto=P.sha256_file(out/"contratto.json"),selezione=C.impronta([lotti[j] for j in selezione]))
    if origine:
        x.update(scientifico=True,origine=P.sha256_file(origine/"contratto.json"))
    P.write_new_json(out/"selezione.json",x)
    # Il lettore del trainer deve poter ricostruire anche la parte fuori calibrazione.
    for via,proc in procs.items():
        prep = I.leggi_v2(via,d,out,completo=True,scientifico=bool(origine))
        for j,ids in enumerate(prep["piano"].lotti):
            I.esempi(proc,prep,j,ids)
    if origine:
        peso = {r["compito"]:r["quota"] for r in riepilogo_v2(rows) if r["via"]=="c3" and not r["passaggio"]}
        esigi(len(rows)==49152 and sum(len(r["micro"]) for r in parti)==24576 and
              .15<=peso["testo"]<=.30 and peso["algebra"]>.5,"quote o copertura")
        return dict(passi=len(lotti),quote=peso,righe=len(rows),micro=24576)
    return dict(passi=len(lotti),selezione=selezione)


def alterna(rows,gruppo,sezione):
    """Fonde code in proporzione alla quota, spareggio per hash."""
    code = defaultdict(list)
    for r in rows:
        code[gruppo(r)].append(r)
    return [r for _,_,r in sorted(((i+.5)/len(g),A.seme3(sezione,k,i),r)
            for k,g in code.items() for i,r in enumerate(sorted(g,key=lambda r:A.seme3(sezione,r["id"]))))]


def piano_scienza(geo,vis,txt,storico):
    import continuazioni_dati as B
    esigi((len(geo),len(vis),len(txt))==(1024,4096,4096),"quote")
    # I turni sono attributi dell'origine, indipendenti dall'ordine di consumo.
    prima = sorted(geo[:512],key=lambda r:A.chiave("train",r["famiglia"]))
    nuove = alterna([dict(g,id=g["famiglia"]) for g in geo[512:]],lambda r:r["tipo"],"geometria")
    coppie = sorted(zip(vis[::2],vis[1::2],strict=True),key=lambda ab:A.seme3("altro",ab[0]["famiglia"]))
    def classe(r):
        return r["compito"],r["meta"].get("analisi",{}).get("caso")
    vecchi = alterna(txt[:2048],classe,"originale")
    nuovi = alterna(txt[2048:],classe,"aggiunta")
    lotti = []
    for p in (1,2):
        viste = [list(B.algebra(g,j,p)) for j,g in enumerate(prima+nuove)]
        for w in range(4):
            for blocco in range(8):
                quartine = []
                for parte in range(2):
                    for j in range(8):
                        u = parte*64+blocco*8+j
                        # Compensa lo spostamento del punto di lettura nel secondo passaggio.
                        offset = u%4+w-(p-1)*(1+u%3)
                        for s in (0,1):
                            start = u*8+4*s
                            g = [viste[start+(z+offset+s)%4][z] for z in range(4)]
                            quartine.append((A.seme3("quartina",p,w,start),g))
                # 32 lotti per blocco, 8 blocchi per finestra.
                for _,g in sorted(quartine):
                    k = len(lotti)
                    g += list(coppie[k])+[vecchi[k],nuovi[k]][::1-2*(k%2)]
                    lotti.append([dict(r,versione=2,origine=r.get("origine",r["id"]),contenuto=h,
                                  passaggio=p,id=A.seme3(k,z,h)[:24])
                                  for z,r in enumerate(g) for h in [contenuto(r)]])
    verifica_scienza(lotti,storico)
    return lotti


def verifica_scienza(lotti,storico):
    verifica_piano(lotti,scientifico=True)
    esigi(len(lotti)==2048,"piano integrale")
    orig = {r["origine"]:r for g in storico for r in g}
    esigi(len(orig)==8192,"origine 33736")
    def ident(r):
        return {k:v for k,v in r.items() if k not in ("id","passaggio")}
    trovati = {r["origine"]:r for g in lotti for r in g if r["origine"] in orig}
    esigi(trovati.keys()==orig.keys() and all(ident(r)==ident(trovati[k]) for k,r in orig.items()),"riuso")
    for j,g in enumerate(lotti):
        esigi([r["origine"] in orig for r in g[6:]]==[j%2==0,j%2==1],"alternanza")
    righe = []
    for passo in (64,256):
        for j in range(0,len(lotti),passo):
            gs = lotti[j:j+passo]
            fam = [r["famiglia"] for g in gs for r in g[:4]]
            sol = [Counter(g[z]["meta"]["op"] for g in gs) for z in (2,3)]
            lett = Counter(g[0]["meta"]["ruolo"] for g in gs)
            y = sum(g[0]["meta"]["sola_y"] for g in gs)
            profondi = Counter(r["meta"]["analisi"]["caso"] for g in gs for r in g[6:] if "analisi" in r["meta"])
            esigi(len(set(fam))==4*passo and all(v=={k:passo//2 for k in G.ALGEBRICI} for v in sol)
                  and lett=={k:passo//4 for k in G.RUOLI} and y==passo//2
                  and sum(profondi.values())==3*passo//4,"bilancio finestre")
            righe.append(dict(inizio=j,passi=passo,soluzioni=sol,letture=lett,ordinate=y,profondi=profondi,
                              storiche=sum(r["origine"] in orig for g in gs for r in g[:4])))
    return righe


def segmenti(tok,r,target):
    """Conta solo segmenti con frontiera verificata nella coda tokenizzata insieme."""
    n = len(target)
    if K.breve(r["compito"]):
        return {"fatti" if r["compito"]=="algebra/estrazione" else "breve":n-1,"eos":1}
    def taglio(s):
        ids = tok(s,add_special_tokens=False)["input_ids"]
        return len(ids) if target[:len(ids)]==ids else None
    fine = taglio("<think>\n"+r["reasoning_content"]+"\n</think>\n\n")
    if fine is None:
        return dict(indiviso=n-1,eos=1)
    f = 0
    if r["compito"]=="algebra/figura":
        f = taglio("<think>\n"+r["reasoning_content"].split("\n")[0]+"\n")
    return dict(**({"fatti":f,"svolgimento":fine-f} if f is not None else {"indiviso":fine}),
                conclusione=n-1-fine,eos=1)
