"""Solo sviluppo algebrico 33485. Chiavi, prompt e continuazioni restano separati."""
from collections import defaultdict
from hashlib import sha256

import torch
import memoria_gpu as G
from limite_vl import prevenzione as V, recupero_c3 as C, processing as PR
from sviluppo_prefisso import A, CELLE, D, P, PREFISSO, PREFIX, SHA, esigi, leggi, leggi_json, prefisso

INDICI = {"33521":"4d52c46122c271949fafd2df0b21e74cf64e2fd89aeb498be99b5a5f8cc79538",
          "33522":"0e0cccd2f475eaa6b7c99c8cddaff8d2c980b2bc8a114a37fce19b470d053aa3"}
ID_TESTO = "2c38c12b98afbc8cfcb1ce1d49034bab0705b029b12ff02ff24244938a70e44c"
LIMITI = {"ordinata":64,"estrazione":128,"bianco":3072,"Violetto_testo":3072}
PURO = "Violetto_testo"


def storico(fin,j,*files):
    d = fin/j
    esigi(P.sha256_file(d/"indice.json")==INDICI[j],"indice "+j)
    idx = leggi_json(d/"indice.json")
    esigi(str(idx["job"])==j and all(P.sha256_file(d/n)==idx["file"][n] for n in files),j)
    return idx


def mappa(rows):
    x = {v["id"]:v for v in rows}
    esigi(len(x)==len(rows),"duplicati")
    return x


def confronto(x,key):
    a,b,c,g = (x[t] for t in (PURO,"bianco","coerente","estrazione"))
    esigi(all(a[k]==b[k]==c[k] for k in ("domanda","prompt")) and b["forma"]==c["forma"]
          and all(c[k]==g[k] for k in ("immagine","sha256","pixel","forma"))
          and b["pixel"]!=c["pixel"] and b["sha256"]!=c["sha256"],"testo o grafico")
    fatti = V.estrai(a["domanda"].split("\n")[0])
    esigi(fatti==V.estrai(key["fatti"]) and V.risolvi(fatti)[key["operazione"]]==key["gold"],"premesse")


def popolazione(pre,fin,esposte,continua=False):
    limiti = dict(LIMITI,coerente=3072) if continua else LIMITI
    tipi = ("pendenza","apertura")
    d = pre/"33485"
    files = ["finale-"+t+".jsonl" for t in tipi]
    idx = D.verifica(pre,33485,"finale.jsonl","chiavi/finale.jsonl","criteri.json",*files)
    train = D.verifica(pre,33486,"geometrie.jsonl")
    esigi(train["riserve"]==D.INDICI[33485],"riserve")
    rows = mappa(leggi(d/"finale.jsonl"))
    keys = mappa(leggi(d/"chiavi/finale.jsonl"))
    tab = [v for n in files for v in leggi(d/n)]
    vis, oro = zip(*V.pannello(tab))
    pubblico = {i:{k:v for k,v in x.items() if k not in ("bianco","irrilevante")} for i,x in rows.items()}
    esigi(len(rows)==len(keys)==128 and mappa(vis)==pubblico and mappa(oro)==keys,"chiavi o input")
    archivio = leggi(pre/"33486/geometrie.jsonl")
    for campo in ("geometria","problema","famiglia","png"):
        esigi(not {x[campo] for x in tab}.intersection(x[campo] for x in archivio), campo)
    esigi(not {x["png"] for x in tab}.intersection(x["png"] for x in leggi(pre/"33487/metadati.jsonl")), "PNG")
    esclusi = set()
    valori = defaultdict(set)
    for x in archivio:
        i = V.G.da_specifica(x["specifica"])
        esclusi.update(C.indici(i))
        if x["geometria"] in esposte:
            for k in ("m","a"):
                valori[k].add(str(getattr(i,k)))
    esigi({x["geometria"] for x in archivio}>=esposte,"prefisso")
    white = sorted(i for i,r in rows.items() if "coerente" in r["casi"])
    esigi(len(white)==16 and sha256(("\n".join(white)+"\n").encode()).hexdigest()==ID_TESTO,"testi")
    gruppi = defaultdict(list)
    for i,k in keys.items():
        gruppi[k["famiglia"]].append(i)
    pairs = []
    geo = {x["png"]:x for x in tab}
    for fam, ids in sorted(gruppi.items()):
        a,b = sorted(ids,key=lambda i:keys[i]["membro"])
        u,v = [rows[i] for i in (a,b)]
        tipo = keys[a]["tipo"]
        coeff = "m" if tipo=="pendenza" else "a"
        esigi([keys[i]["membro"] for i in (a,b)]==[0,1] and u["png"]!=v["png"]
              and u["dimensioni"]==v["dimensioni"] and (a in white)==(b in white)
              and all(u["casi"][c]==v["casi"][c] for c in ("ordinata","estrazione")), "coppia")
        ist = [V.G.da_specifica(geo[x["png"]]["specifica"]) for x in (u,v)]
        C.verifica_coppia(*ist,tipo)
        esigi(all(not C.indici(i)&esclusi for i in ist),"parentela")
        q = V.G.RUOLO_SPOSTATO[tipo]
        lettera = ist[0].lettera(q)
        cf = [str(getattr(i,coeff)) for i in ist]
        pairs.append(dict(famiglia=fam, tipo=tipo, ids=[a,b], lettera=lettera,
                          invarianti=sorted(set(ist[0].lettere)-{lettera}), coefficiente=coeff,
                          valori=cf, nuovi=[v not in valori[coeff] for v in cf], testo=a in white))
    for t,n in zip(tipi,(23,14)):
        gruppo = [p for p in pairs if p["tipo"]==t]
        testi = [p for p in gruppo if p["testo"]]
        esigi(len(gruppo)==32 and sum(p["nuovi"][1] for p in gruppo)==n and len(testi)==4,"gruppi")
        for p in gruppo:
            p["sentinella"] = p in testi[:2]
    h = storico(fin,"33521","prefissi.json","fonti.json","attese.jsonl")
    storico(fin,"33522","avvio.json")
    avvio = leggi_json(fin/"33522/avvio.json")
    fonti = leggi_json(fin/"33521/fonti.json")
    esigi(avvio["pre"]=="33521" and avvio["template"]==h["template"] and
          avvio["checkpoint"]==h["pesi"]["rif"]==avvio["prima"] and
          fonti["criteri"]==leggi_json(d/"criteri.json"),"contratto")
    richieste = {(r["id"],r["condizione"],r["immagine"],r["limite"])
                 for r in leggi(fin/"33521/attese.jsonl") if r["pannello"]=="finale"}
    old = leggi_json(fin/"33521/prefissi.json")
    inputs = {}
    for i in sorted(rows):
        r = rows[i]
        inputs[i] = {}
        for c in limiti if i in white else ("ordinata","estrazione"):
            x = old[i][c]
            nome = None if c==PURO else r["bianco"] if c=="bianco" else "png/"+r["png"]+".png"
            esigi((i,c,nome,limiti[c]) in richieste and x["immagine"]==nome,c)
            ids = x["ids"]
            if nome:
                w,hgt = r["dimensioni"]
                n,j = x["token_visivi"],x["inizio"]
                esigi(fonti["immagini"][nome]==dict(sha256=x["sha256"],dimensioni=[w,hgt],patch=4*n)
                      and x["sha256"]==idx["file"][nome] and x["dimensioni"]==[w,hgt]
                      and n==w*hgt//1024 and ids[j-1:j+n+1]==[PR.VISION_START_ID]+[PR.IMAGE_PAD_ID]*n+
                      [PR.VISION_END_ID], "forma")
                ids = ids[:j-1]+ids[j+n+1:]
            esigi(ids[-2:]==[151665,151666] and not set(ids)&{151652,151653,151655}, "testo")
            inputs[i][c] = dict(domanda=r["casi"][c],prompt=ids,immagine=nome,sha256=x["sha256"],
                                pixel=x.get("pixel"),forma=x.get("dimensioni"))
        if i in white:
            if continua:
                confronto(inputs[i],keys[i])
            for k in ("domanda","prompt"):
                esigi(inputs[i][PURO][k]==inputs[i]["bianco"][k],k)
    for p in pairs:
        a,b = p["ids"]
        esigi(all(inputs[a][c]["prompt"]==inputs[b][c]["prompt"] for c in ("ordinata","estrazione")), "prompt")
    return pairs,inputs,keys,avvio


def programma(pairs,inputs):
    # L'indice porta riferimenti opachi, mai i target. Il turno libero legge solo inputs.
    rows = []
    def add(c,k,t,i,modo,dep,ref):
        x = inputs[i][t]
        rows.append(dict(cella=c,passo=k,compito=t,id=i,famiglia=p["famiglia"],membro=p["ids"].index(i),
                         immagine=x["immagine"],sha256=x["sha256"],prompt=x["prompt"],forma=x["forma"],
                         modo=modo,limite=LIMITI[t],dipendenze=dep,riferimento=ref,sentinella=p["sentinella"]))
    for p in pairs:
        for i in p["ids"]:
            if p["testo"]:
                add("puro",0,PURO,i,"greedy",["33522/avvio"],i)
                add("puro",0,PURO,i,"imposta",["puro/"+i],"puro/"+i)
            for c in ("originale","rms"):
                for t in (["ordinata","bianco"] if p["testo"] else ["ordinata"]):
                    add(c,0,t,i,"zero",["33551",PREFISSO],p["ids"] if t=="ordinata" else "puro/"+i)
            for c in CELLE:
                for k in (256,512,1024):
                    dep = [SHA[c],f"passo-{k:06d}",PREFISSO]
                    add(c,k,"ordinata",i,"imposta",dep,p["ids"])
                    if p["testo"]:
                        add(c,k,"bianco",i,"imposta",dep+["puro/"+i],"puro/"+i)
                    if k>=512:
                        add(c,k,"ordinata",i,"greedy",dep,i)
                    if k==1024:
                        add(c,k,"estrazione",i,"greedy",dep,i)
                        if p["testo"]:
                            add(c,k,"bianco",i,"greedy",dep,i)
    richieste = [r for r in rows if r["modo"]=="greedy"]
    esigi(len(richieste)==1616 and sum(x["limite"] for x in richieste)==376832 and
          len(set(map(identita,rows)))==len(rows),"budget")
    return rows


def identita(r):
    return tuple(r[k] for k in ("cella","passo","compito","id","modo"))


def disegno(mv,pre,fin):
    lotti, esposte = prefisso(mv,pre)
    pairs,inputs,keys,avvio = popolazione(pre,fin,esposte)
    rows = programma(pairs,inputs)
    # La ricetta fissa lo scheduler. Gli LR nativi sono autenticati separatamente,
    # perché cos(pi*x) non è bit-identico tra Darwin ARM e Linux x86.
    piano = [{k:v for k,v in x.items() if k!="lr"} for x in lotti]
    firma = C.impronta([rows,pairs,inputs,keys,avvio,piano])
    return rows,pairs,inputs,keys,avvio,firma


FIRMA = "c1308b034d571c50d5f8530b37b15ea72453433245185fac07f9d123f7729d3c"


FIRMA_4096 = "5621d985cf293e6c4142be04286af323a7dea0eb288ccf0dae34fb3faa991e8d"


def esteso(mv,pre,fin,old):
    storiche,pairs,prima,keys,avvio,firma = disegno(mv,pre,fin)
    esigi(firma==FIRMA and storiche==leggi_json(old/"indice-valutazione.json") and
          pairs==leggi_json(old/"famiglie.json") and prima==leggi_json(old/"ingressi.json"),"storico")
    for k in (2048,4096):
        lotti,viste = prefisso(mv,pre,k)
        fam,inputs,chiavi,v = popolazione(pre,fin,viste,True)
        esigi(fam==pairs and chiavi==keys and v==avvio,"novità o popolazione")
    rows = []
    for r in storiche:
        if r["passo"]!=1024:
            continue
        i,t = r["id"],r["compito"]
        for k in (1024,2048,4096):
            for nome in ([t,"coerente"] if t=="bianco" else [t]):
                if k==1024 and nome!="coerente":
                    continue
                x = inputs[i][nome]
                esigi(x["prompt"]==r["prompt"] and x["forma"]==r["forma"],"ingresso")
                dep = [SHA[r["cella"]],f"passo-{k:06d}",PREFIX[k][0],*r["dipendenze"][3:]]
                rows.append(dict(r,passo=k,compito=nome,immagine=x["immagine"],sha256=x["sha256"],dipendenze=dep))
    esigi(len(set(map(identita,rows)))==len(rows)==3712,"indice")
    for c in CELLE:
        lib = [r for r in rows if r["cella"]==c and r["modo"]=="greedy"]
        imp = [r for r in rows if r["cella"]==c and r["modo"]=="imposta"]
        esigi(len(lib)==592 and sum(r["limite"] for r in lib)==294912 and len(imp)==336
              and sum(r["sentinella"] for r in imp)==56,"budget "+c)
    piano = [{k:v for k,v in x.items() if k!="lr"} for x in lotti]
    firma = C.impronta([FIRMA,rows,pairs,inputs,keys,avvio,piano,leggi_json(old/"continuazioni.json")])
    return rows,pairs,inputs,keys,avvio,firma


FIRMA_8192 = "1f717d4682fc4e8096ea5705684dc8ff6ad43b840d55fd74c2006d847db69a6e"


def scambio(i,j,p,inputs):
    esigi(i!=j and set(p["ids"])=={i,j} and p["testo"],"donatore")
    x,y = inputs[i]["coerente"],inputs[j]["coerente"]
    esigi(x["forma"]==y["forma"] and x["pixel"]!=y["pixel"] and x["sha256"]!=y["sha256"],"grafici")
    return dict(y,domanda=x["domanda"],prompt=x["prompt"],donatore=j,prefill=C.impronta(x["prompt"]))


def verifica_scambio(x,i,j,p,inputs):
    esigi(x==scambio(i,j,p,inputs) and inputs[j]["scambiato"]["donatore"]==i,"scambio reciproco")


def verifica_lotto(x,ricevente,donatore):
    esigi(x.keys()==ricevente.keys()==donatore.keys() and
          all(torch.equal(x[n],ricevente[n]) for n in x if n!="pixel_values") and
          all(torch.equal(x[n],donatore[n]) for n in ("pixel_values","spatial_shapes","pixel_attention_mask"))
          and not torch.equal(x["pixel_values"],ricevente["pixel_values"]),"lotto scambiato")


def completo(mv,pre,fin,old,ct):
    precedenti,pairs,inputs,keys,avvio,firma = esteso(mv,pre,fin,old)
    esigi(firma==FIRMA_4096 and precedenti==leggi_json(ct/"indice-valutazione.json") and
          pairs==leggi_json(ct/"famiglie.json") and inputs==leggi_json(ct/"ingressi.json") and
          leggi_json(ct/"continuazioni.json")==leggi_json(old/"continuazioni.json"),"storico 4096")
    lotti,viste = prefisso(mv,pre,8192)
    esigi(popolazione(pre,fin,viste,True)==(pairs,inputs,keys,avvio),"popolazione finale")
    for p in pairs:
        a,b = p["ids"]
        for t in ("ordinata","estrazione"):
            u,v = inputs[a][t],inputs[b][t]
            esigi(u["forma"]==v["forma"] and u["pixel"]!=v["pixel"],"coppia visiva")
        if p["testo"]:
            esigi(keys[a]["gold"]!=keys[b]["gold"],"conclusioni")
            for i,j in ((a,b),(b,a)):
                inputs[i]["scambiato"] = scambio(i,j,p,inputs)
            for i,j in ((a,b),(b,a)):
                verifica_scambio(inputs[i]["scambiato"],i,j,p,inputs)
    rows = []
    for r in precedenti:
        if r["passo"]!=4096:
            continue
        dep = [SHA[r["cella"]],"passo-008192",PREFIX[8192][0],*r["dipendenze"][3:]]
        nuovo = dict(r,passo=8192,dipendenze=dep)
        rows.append(nuovo)
        if r["compito"]=="coerente":
            x = inputs[r["id"]]["scambiato"]
            for base in (r,nuovo):
                rows.append(dict(base,compito="scambiato",**{k:x[k] for k in
                                 ("immagine","sha256","pixel","donatore","prefill")}))
    storia = leggi_json(old/"indice-valutazione.json")+precedenti
    esigi(len(storia)==7360 and len(rows)==2048 and len(set(map(identita,storia+rows)))==9408,"copertura")
    for c in CELLE:
        lib = [r for r in rows if r["cella"]==c and r["modo"]=="greedy"]
        imp = [r for r in rows if r["cella"]==c and r["modo"]=="imposta"]
        esigi(len(lib)==320 and sum(r["limite"] for r in lib)==221184 and len(imp)==192 and
              sum(r["sentinella"] for r in imp)==40 and sum(1+(r["compito"]=="ordinata") for r in imp)==320,
              "budget "+c)
    piano = [{k:v for k,v in x.items() if k!="lr"} for x in lotti]
    firma = C.impronta([FIRMA_4096,rows,pairs,inputs,keys,avvio,piano,leggi_json(old/"continuazioni.json")])
    return rows,pairs,inputs,keys,avvio,firma


def prepara(root,cpu,crea=False,continua=False):
    from prevenzione_ingressi import immagine, G as base

    dis = completo(root,root,root,root/"33587",root/"33598") if continua else disegno(root,root,root)
    rows,pairs,inputs,keys,avvio,firma = dis
    esigi(firma==(FIRMA_8192 if continua else FIRMA),"firma del disegno Mac")
    proc = A.caricamento.processore("siglip2",list(A.memoria.SITI))
    esigi(base.template(proc)==avvio["template"],"tokenizer")
    ctx = leggi_json(A.caricamento.snapshot_violetto()/"config.json")["max_position_embeddings"]
    batches, targets = {}, {}
    for i,compiti in inputs.items():
        for c,x in compiti.items():
            n = len(x["prompt"])
            esigi(n+LIMITI.get(c,3072)<=ctx,"contesto")
            q = x["domanda"]
            plain = G.pilota.esempio_violetto(proc,q,A.CONTRATTO)
            esigi(plain.input_ids.tolist()==x["prompt"], "prefisso nativo")
            if c==PURO:
                b = G.generation.left_pad([plain])
                esigi(set(b)=={"input_ids","attention_mask"},"puro")
            else:
                raw = (root/"33485"/x["immagine"]).read_bytes()
                info = immagine(x["immagine"],raw,x["forma"])
                esigi(info["sha256"]==x["sha256"], "byte immagine")
                p = A.dati.esempio(proc,raw,q,None,A.CONTRATTO)
                b = G.generation.left_pad([p])
                w,h = x["forma"]
                esigi(p.input_ids.tolist()==x["prompt"] and 0<=p.memory_start<n and
                      b["memory_layout"].tolist()==[[p.memory_start,-1,0]] and
                      b["spatial_shapes"].tolist()==[[h//16,w//16]] and b["pixel_attention_mask"].all()
                      and G.tensore(b["pixel_values"])==x["pixel"], "ingresso Memoria")
                if c=="ordinata":
                    a = A.dati.esempio(proc,raw,q,keys[i]["ordinata"],A.CONTRATTO)
                    ids = a.labels[n:].tolist()
                    esigi(a.input_ids.tolist()==x["prompt"]+ids and (a.labels[:n]==-100).all()
                          and 1<len(ids)<=64 and ids[-1]==PR.EOS_ID and PR.EOS_ID not in ids[:-1],"target")
                    targets[i] = ids
            batches[i,c] = b
        if "coerente" in compiti:
            b,g,e = [batches[i,t] for t in ("bianco","coerente","estrazione")]
            esigi(all(torch.equal(b[k],g[k]) for k in b if k!="pixel_values") and
                  torch.equal(g["pixel_values"],e["pixel_values"]) and
                  not torch.equal(g["pixel_values"],b["pixel_values"]),"maschere e pixel")
    if continua:
        esigi(targets==leggi_json(root/"33587/continuazioni.json"),"target storici")
    for p in pairs:
        a,b = p["ids"]
        if continua and p["testo"]:
            for i,j in ((a,b),(b,a)):
                verifica_lotto(batches[i,"scambiato"],batches[i,"coerente"],batches[j,"coerente"])
        esigi(targets[a]!=targets[b] and len(p["invarianti"])==3,"bivio")
    record = dict(firma=firma,indice=C.impronta(rows),contesto=ctx,
                  massimo=max(len(x["prompt"])+x["limite"] for x in rows),storico=avvio,
                  produttori=INDICI,ricette=SHA,iniziali=A.CPU_OK,prefisso=PREFIX[8192][0] if continua else PREFISSO)
    for name,value in (("indice-valutazione",rows),("famiglie",pairs),("ingressi",inputs),
                       ("continuazioni",targets),("disegno",record)):
        f = cpu/(name+".json")
        if crea:
            P.write_new_json(f,value)
        esigi(leggi_json(f)==value,name)
    return rows,pairs,batches,proc,targets,keys,avvio
