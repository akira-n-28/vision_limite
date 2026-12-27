"""Riserva tecnica chiusa. Il piano si ricalcola dai produttori anche sulle GPU."""
from collections import Counter
from itertools import combinations
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import segnale_memoria as S
from diagnosi_memoria import A, G, P, T, autentica, esigi, leggi_json
from limite_vl.processing import EOS_ID, IMAGE_PAD_ID, VISION_START_ID, VISION_END_ID

SHA = ("f891302101f7f099d4e2b0088c59471cd7a43da6", "f94786e1f80ea6b9b6ec2aab656978fdfc32e667")
INDICI = {
    "33489": A.D.INDICI[33489],
    "33490": "0397d499f86d97037281776844368a5f176b582227d1dcbb3d5a041cf4ea1dee",
    "33492": "259e5c730d9cc2fbb93fa0f1447a6dfec44588a7b3a3ee285a5c43141196f8b5",
    "33569": "5fee0885d9f61b41f3bc682daaf4883b8c95c84b7c2a37b8b02bffd3b35a5203",
    "33570": "140ff7e23d31f64b7e615ab06393d184fc4992d71a41f28014acfec4a9febd06",
}
INGRESSI = "6a2fda8c95e5615986cb2ecdf9b70c9542a351df3839ca092d8068b50fd97541"
SOMME, PRODOTTI = (2,4,6,8,12), (1,3,5,7,15)
RISERVA = {0,10,14,9,11,13}
BIANCHI = (*range(8),12,13,14,15)
Y = ((0,10,"T",-6,3), (0,10,"C",2,6), (10,14,"M",6,4),
     (9,11,"M",4,2), (11,13,"A",6,2), (11,13,"N",-6,5))
TAPPE = (0,16,64,128,256,410,416)
DETTAGLI = (1,2,*TAPPE[1:])
SCALE = {"compatta": ("originale","rms"), "esplicita": ("rms","originale")}
firma = A.C.impronta


def sicuro(folder, name, sha):
    path = folder/name
    esigi(path.resolve() == path and path.is_relative_to(folder) and P.sha256_file(path) == sha, name)
    return path


def indici(pre, diag):
    result = {}
    ledger = [x.split("\t") for x in Path("runs/ledger.tsv").read_text().splitlines()]
    for (j, digest), op in zip(INDICI.items(), ("prev-tecnica","prev-zero","prev-esito",
                                               "mv-ingressi","mv-segnale"), strict=True):
        mv = op.startswith("mv-")
        folder = (diag if mv else pre)/j
        idx = leggi_json(sicuro(folder, "indice.json", digest))
        [row] = [r for r in ledger if r[1] == j]
        esigi(idx["job"] == j and row[3] == "ok" and row[2] == op.replace("prev-", "pv-")
              and SHA[mv] in row[4] and f" {op} " in row[4] and row[4].endswith("(uscita 0)"), j)
        if mv:
            esigi(idx["sha"] == SHA[1] and idx["ok"] is True and idx["op"] == op
                  and idx["storico"] == {k:v[2] for k,v in S.D.CATENA.items()}
                  and idx["precedenti"] == ({} if j=="33569" else {"33569":INDICI["33569"]}), j)
            for name, f in idx["files"].items():
                p = sicuro(folder, name, f["sha256"])
                esigi(p.stat().st_size == f["bytes"] and
                      f["path"] == f"/home/lebone/vision_limite/outputs/recupero-c3/{j}/{name}", name)
        else:
            esigi(idx["codice"]["commit"] == SHA[0] and (j=="33489" or idx["integrita"] is True), j)
        result[j] = idx
    esigi(result["33569"]["files"]["ingressi.json"]["sha256"] == INGRESSI and
          result["33490"]["pre"] == "33489" and result["33490"]["indice"] == INDICI["33489"]
          and all(result["33492"]["job_origini"][j] == INDICI[j] for j in ("33489","33490")), "legami")
    return result


def righe(lotti, tipo):
    return [r for b in lotti[:16] if b["tipo"] == tipo for r in b["righe"]]


def programma(lotti):
    fig = righe(lotti,"figura")
    esclusi = [fig[i] for i in RISERVA]
    esigi(len(fig)==16 and len({r["famiglia"] for r in fig})==16 and
          all(("sum of" if i%2==0 else "product of") in r["domanda"] for i,r in enumerate(fig)), "figure")
    lib = {t:{r["sha256"]:r for r in righe(lotti,t)} for t in A.CICLO[::2]}
    mm = {b["serie"]:b["righe"] for b in lotti if b["tipo"]=="mm"}
    out = []
    for c in range(52):
        order = [i for j,pair in enumerate(zip(SOMME, PRODOTTI)) if j != c%5 for i in pair]
        for k,t in enumerate(A.CICLO):
            if t == "mm":
                rows = mm[(c+k//2)%2]
            else:
                rows = [lib[t][fig[i]["sha256"]] for i in order]
                esigi(all(r["famiglia"] == fig[i]["famiglia"] for i,r in zip(order,rows)), "famiglia")
            esigi(len(rows)==8 and all(r[f]!=x[f] for r in rows for x in esclusi
                                      for f in ("famiglia","sha256","scena")), "riserva reintrodotta")
            out.append(dict(tipo=t, righe=rows))
    counts = Counter(r["scena"] for b in out for r in b["righe"])
    esigi(len(out)==416 and len(counts)==56 and counts.total()==3328 and
          Counter(counts.values())=={41:16,42:24,104:16} and
          all(counts[r["scena"]]==104 for rows in mm.values() for r in rows), "esposizioni")
    return out


def autorizza(permessi, k, lotto):
    esigi(1<=k<=416 and firma(lotto)==permessi[k-1], "passo o lotto estraneo")


def specifiche(root, lotti):
    by_png = {r["png"]:r for t in ("singola","lunga")
              for r in A.leggi(root/"33485"/f"tecnica-{t}.jsonl")}
    fig = righe(lotti,"figura")
    src = [by_png[r["sha256"]] for r in fig]
    esigi(len({r["geometria"] for r in src})==16 and all(
        r["famiglia"]==f["famiglia"] for r,f in zip(src,fig)), "geometrie")
    points = {}
    for i in RISERVA:
        s = src[i]["specifica"]
        points[i] = {v:s["punti"][k][1] for k,v in s["lettere"].items()}
    table = {(i,j,x,points[i][x],points[j][x]) for g in S.TERNE.values()
             for i,j in combinations(g,2) for x in points[i].keys() & points[j].keys()
             if points[i][x]!=points[j][x]}
    esigi(table==set(Y), "ordinate")
    return [r["geometria"] for r in src]


def storie(root, idx, lotti):
    def leggi(j, name):
        return A.leggi(sicuro(root/j, name, idx[j]["file"][name]))
    inputs = leggi("33489","ingressi.jsonl")
    keys = {r["id"]:r for r in leggi("33489","chiavi.jsonl")}
    scores = [r for r in leggi("33492","per_id.jsonl") if r["cella"]=="Violetto_testo"]
    fam = {r["famiglia"] for r in righe(lotti,"figura")}
    esigi(len(inputs)==len(scores)==len(keys)==16 and
          {i for i,r in enumerate(inputs) if keys[r["id"]]["famiglia"] in fam}==set(range(8,12)),
          "disgiunzione testo")
    out = []
    for i in BIANCHI:
        r = inputs[i]
        x = r["id"]
        [s] = [v for v in scores if v["id"]==x]
        [row] = [v for v in leggi("33490",f"misure-{i:02}.jsonl")
                 if v["cella"]=="Violetto_testo" and v["id"]==x]
        g = row["g"]
        ids = g["token_ids"]
        esigi(g.get("id",x)==x and g["eos"] and g["arresto"]=="eos" and ids[-1]==EOS_ID
              and EOS_ID not in ids[:-1] and len(ids)==g["passi"]==s["lunghezza"]+1
              and len(ids)>16 and g["prompt_ids"][-2:]==[151665,151666]
              and s["p_eos"]==g["p_eos"] and all(s[k]==keys[x][k] for k in ("famiglia","tipo","gold"))
              and (s["tipo"] in ("somma","prodotto"))==(i<8), "riferimento testo")
        out.append(dict(i=i,id=x,famiglia=s["famiglia"],tipo=s["tipo"],bianco=r["bianco"],
                        sha=idx["33489"]["file"][r["bianco"]],testo=r["testo"],
                        prompt=g["prompt_ids"],ids=ids,riuso=row["riuso"]))
    esigi(len({r["id"] for r in out})==12 and len({r["famiglia"] for r in out})==10
          and sum(len(r["ids"]) for r in out)==11840, "storie")
    return out


def bianchi(root, proc, rows):
    out = []
    for r in rows:
        raw = sicuro(root/"33489",r["bianco"],r["sha"]).read_bytes()
        with Image.open(BytesIO(raw)) as im:
            esigi(im.format=="PNG" and im.mode=="RGB" and im.getextrema()==((255,255),)*3
                  and r["bianco"]==f"bianco/{im.width}x{im.height}.png", "bianco")
        p = A.dati.esempio(proc,raw,r["testo"],None,A.CONTRATTO)
        plain = G.pilota.esempio_violetto(proc,r["testo"],A.CONTRATTO)
        esigi(p.input_ids.tolist()==plain.input_ids.tolist()==r["prompt"] and
              not set(r["prompt"]) & {VISION_START_ID, VISION_END_ID, IMAGE_PAD_ID}
              and 0<=p.memory_start<len(p) and len(p.patches)==1, "template testo")
        out.append(G.generation.left_pad([p]))
    return out


def ordinate(root, proc, fig, programma):
    pairs, prompts = [], []
    train = {r["scena"]:r for batch in programma for r in batch["righe"]}
    for i,j,x,u,v in Y:
        q = f"What is the y-coordinate of point {x}?"
        batches, targets = [], []
        for k,y in ((i,u),(j,v)):
            sha = fig[k]["sha256"]
            raw = sicuro(root/"33489","png/"+sha+".png",sha).read_bytes()
            p,a = [A.dati.esempio(proc,raw,q,z,A.CONTRATTO) for z in (None,str(y))]
            n = len(p)
            esigi(np.array_equal(a.input_ids[:n],p.input_ids) and a.memory_start==p.memory_start and
                  (a.labels[:n]==-100).all() and np.array_equal(a.labels[n:],a.input_ids[n:]) and
                  a.labels[-1]==EOS_ID, "target ordinata")
            targets.append(a.labels[n:].tolist())
            batches.append(G.generation.left_pad([p]))
        a,b = batches
        esigi(all(torch.equal(a[f],b[f])==(f!="pixel_values") for f in a) and
              a["pixel_attention_mask"].all() and a["attention_mask"].all(), "coppia")
        d = next(k for k,(s,t) in enumerate(zip(*targets)) if s!=t)
        ab = [t[d] for t in targets]
        token = [proc.tokenizer.decode([w]) for w in ab]
        pairs.append(dict(ij=[i,j],lettera=x,domanda=q,valori=[str(u),str(v)],target=targets,
                          n=n,t=n+d,q=n+d-1,ab=ab,token=token,segno="-" in token,
                          prompt=a["input_ids"][0].tolist(),layout=a["memory_layout"].tolist(),
                          sovrapposizioni={k:r["compatta"] for k,r in train.items() if r["domanda"]==q},
                          risposte=[[k for k,r in train.items() if r["compatta"]==str(y)] for y in (u,v)]))
        prompts.append(batches)
    return pairs, prompts


def misura_batch(batch):
    esigi(batch["input_ids"].size(0)==8 and int(batch["num_examples"])==8 and
          (batch["position_ids"]==torch.arange(batch["input_ids"].size(1))).all(), "coda")
    return dict(forma={k:list(v.shape) for k,v in batch.items()}, tensori=G.digest(batch),
                label=G.tensore(batch["labels"]), layout=batch["memory_layout"].tolist(),
                n=G.train_utils.token_supervisionati(batch["labels"]))


def codifica(root, proc, programma):
    esempi, meta, attesi = {}, {}, {}
    for b in programma:
        key = firma(b)
        if key in attesi:
            continue
        attesi[key] = dict(tipo=b["tipo"], ids=[r["scena"] for r in b["righe"]])
        for r in b["righe"]:
            x, sha = r["scena"],r["sha256"]
            if x in meta:
                continue
            raw = sicuro(root/"33489","png/"+sha+".png",sha).read_bytes()
            p = A.dati.esempio(proc,raw,r["domanda"],None,A.CONTRATTO)
            n = len(p)
            meta[x] = dict(sha=sha,famiglia=r["famiglia"],prompt=p.input_ids.tolist(),testo=firma(r["domanda"]))
            for sup in A.SUP:
                e = A.dati.esempio(proc,raw,r["domanda"],r[sup],A.CONTRATTO)
                esigi(np.array_equal(e.input_ids[:n],p.input_ids) and (e.labels[:n]==-100).all()
                      and np.array_equal(e.labels[n:],e.input_ids[n:]) and e.labels[-1]==EOS_ID
                      and p.memory_start==e.memory_start and np.array_equal(p.patches[0],e.patches[0]), "label")
                meta[x][sup] = dict(target=e.labels[n:].tolist(),testo=firma(r[sup]))
                esempi[sup,x] = e
            esigi((meta[x]["compatta"]!=meta[x]["esplicita"])==(b["tipo"] in ("figura","premesse")), "target")
        for sup in A.SUP:
            batch = T.collate([esempi[sup,x] for x in attesi[key]["ids"]], coda=T.CODA_NUOVA)
            attesi[key][sup] = misura_batch(batch)
    return meta, attesi, esempi


def consuma(piano, esempi, sup, modo, k, lotto):
    autorizza(piano["ordine"],k,lotto)
    key = firma(lotto)
    v = piano["lotti"][key]
    ids = [r["scena"] for r in lotto["righe"]]
    esigi(modo in SCALE[sup] and ids==v["ids"] and v["tipo"]==lotto["tipo"] and
          [r["sha256"] for r in lotto["righe"]]==[piano["righe"][x]["sha"] for x in ids], "identità")
    b = T.collate([esempi[sup,x] for x in ids], coda=T.CODA_NUOVA)
    info = misura_batch(b)
    esigi(info==v[sup] and info["n"]>0, "consumo effettivo")
    return b, dict(passo=k, lotto=key, scala=modo, supervisione=sup, tipo=v["tipo"], ids=ids, **info)


def prepara(root, proc):
    idx = indici(root,root)
    links, crit = autentica(root)
    lotti = A.lotti_tecnici(root)
    esigi(list(map(firma,lotti))==crit["origine"]["tecnici"], "lotti 33552")
    piano = programma(lotti)
    esigi(firma(piano)=="db52e629e00d6e4b8dd09468763f7e3f84d32d029149699c8f0656b1f0c632d1", "ordine Mac")
    ordine = list(map(firma,piano))
    for k,b in enumerate(piano,1):
        autorizza(ordine,k,b)
    for k,b in [(1,{}),(1,lotti[0]),(1,piano[1]),(417,piano[0])]:
        A.rifiuta(lambda:autorizza(ordine,k,b))
    geometrie = specifiche(root,lotti)
    storia = storie(root,idx,lotti)
    white = bianchi(root,proc,storia)
    vt, examples = S.contrasti(root,proc,lotti)
    esigi(vt==leggi_json(root/"33569/ingressi.json"), "33569")
    y, prompts = ordinate(root,proc,righe(lotti,"figura"),piano)
    meta, attesi, train = codifica(root,proc,piano)
    plan = dict(ordine=ordine,lotti=attesi,righe=meta,geometrie=geometrie,vt=vt,y=y,testo=storia,
                bianchi=G.digest(white),ordinate=G.digest(prompts),storico={**links,**INDICI},
                tappe=list(TAPPE),dettaglio=list(DETTAGLI),scale={s:list(v) for s,v in SCALE.items()},
                vincoli=dict(contratto=A.CONTRATTO,coda=T.CODA_NUOVA,calendario=8192,passi=416,
                             greedy=24,limite=16,criterio="diversi>0, replica identica, zero nullo, M=dA-dB"))
    return plan, (piano,train,examples,prompts,white)
