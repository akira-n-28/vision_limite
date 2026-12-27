"""Osservazioni prespecificate, nessun intervento di scelta dei pesi."""
from contextlib import contextmanager, ExitStack, nullcontext
import math

import torch

import diagnosi_avvio as Z
from rms_piano import A, G, P, S, T, EOS_ID, esigi, leggi_json
from limite_vl.recupero_valutazione import giudica


def orienta(row, ab):
    a,b = row["pertinenti"]
    u,v = a[0]-a[1], b[0]-b[1]
    esigi(row["M"]==u-v, "polarità")
    return dict(row, dA=u, dB=v, favorevole=u>v, pari=u==v, doppia=u>0>v,
                argmax_doppio=row["argmax_effettivi"]==ab)


def attribuisci(row, zero, ab):
    esigi(row["ij"]==zero["ij"] and row["q"]==zero["q"] and zero["diversi"]==0 and
          len(set(zero["sha"]))==1 and all(r["stato"] and r["sha"][0]==r["sha"][1]
                                         for r in row["repliche"]), "contrasto inattribuibile")
    return dict(orienta(row,ab), segnale=row["diversi"]>0, chiusi=zero["sha"])


def figura(m, plan, examples, reg, trace, storico=None):
    pairs = plan["vt"]["coppie"]
    pos = ("n","t") if storico else ("t",)
    def serie(nome):
        return S.serie(m,examples,pairs,nome,reg,posizioni=pos,
                       traccia=trace and nome=="appresi",locale_fisso=False)
    active = serie("appresi")
    with S.apertura(m,0.):
        zero = serie("zero")
    rows = []
    for row,z,(pair,p) in zip(active,zero,((r,p) for r in pairs for p in pos),strict=True):
        esigi(row["posizione"]==p and row["q"]==pair[p]-1 and row["ij"]==pair["ij"], "query primaria")
        rows.append(attribuisci(row,z,pair["ab"]))
    return rows


@torch.no_grad()
def fisso(root, out, plan, examples, reg):
    for sup in A.SUP:
        start = G.ora()
        with S.D.iniziale(root,"memoria",sup) as (m,_,cfg):
            state, info = S.stream(root,sup,m)
            info["carico_s"] = G.ora()-start
            initial = {k:v.cpu().clone() for k,v in m.adapter_state_dict().items()}
            try:
                m.load_adapter_state(state)
                m.eval()
                with T.prodotti_in_valutazione(m,cfg) as visti:
                    for mode in ("originale","rms"):
                        esigi(G.impronta(m)==info["adapter"], "stream")
                        with A.memoria.calibrazione(m,mode):
                            rows = figura(m,plan,examples,reg,True,sup)
                        esigi(G.impronta(m)==info["adapter"], "uscita stream")
                        if mode=="originale":
                            for nome in ("appresi","zero"):
                                old = leggi_json(root/"33570"/f"{sup}-{nome}.json")["righe"]
                                esigi(all(a["ij"]==b["ij"] and a["q"]==b["q"] and not a["diversi"] and
                                          a["sha"]==a["chiusi"]==b["sha"] for a,b in zip(rows,old,strict=True)),
                                      "riproduzione 33570")
                        P.write_new_json(out/f"{sup}-{mode}.json",dict(stato=info,passo=16,scala=mode,
                                         supervisione=sup,gia_viste=True,righe=rows))
                        print(sup,mode,[r["diversi"] for r in rows],flush=True)
                    esigi(set(visti)=={"fp32"}, "prodotti")
            finally:
                m.load_adapter_state(initial)


def valore(m, batch, ids, n, reg, replica):
    esigi(len(ids)>=2 and ids[-1]==EOS_ID and batch["input_ids"].size(1)==n, "storia y")
    reg.prenota(pieni=1,repliche=int(replica))
    h, proj = Z.stati(m,Z.estendi(batch,ids),True)
    nll,_,_ = Z.allineati(h,n,ids,proj)
    return dict(logp=-math.fsum(nll),nll=nll,stato=G.tensore(h),lunghezza=len(ids))


def numeri(m, r, prompts, reg):
    batches = [G.cuda(b) for b in prompts]
    def run(i, replica=False):
        batch = batches[i]
        n,d = r["n"],r["t"]-r["n"]
        a,b = r["target"]
        esigi(a[:d]==b[:d] and [a[d],b[d]]==r["ab"] and r["q"]==n+d-1, "bivio y")
        reg.prenota(pieni=1,repliche=int(replica))
        h,proj = Z.stati(m,Z.estendi(batch,a[:d]),True)
        esigi(h.size(1)==r["q"]+1, "shift y")
        x = proj(h[:,-1:]).float()
        values = [valore(m,batch,ids,n,reg,replica) for ids in (a,b)]
        return x, dict(stato=G.tensore(h),valori=values)
    (x,u),(y,v) = rows = [run(i) for i in range(2)]
    replicas = []
    for i in (1,0):
        z,w = run(i,True)
        a,b = rows[i]
        esigi(w==b and torch.equal(z,a), "replica y")
        replicas.insert(0,dict(G.confronto(a,z),stato=True))
    with S.apertura(m,0.):
        (xa,ua),(xb,ub) = [run(i) for i in range(2)]
    esigi(ua==ub, "gate y")
    meta = dict(ij=r["ij"],q=r["q"],lettera=r["lettera"],segno=r["segno"])
    row = dict(S.contrasto(x,y,r["ab"]),**meta,repliche=replicas)
    zero = dict(S.contrasto(xa,xb,r["ab"]),**meta)
    result = attribuisci(row,zero,r["ab"])
    da,db = [s["valori"][0]["logp"]-s["valori"][1]["logp"] for s in (u,v)]
    result["interi"] = dict(A=u,B=v,dA=da,dB=db,M=da-db,pari=da==db,favorevole=da>db,
                            doppia=da>0>db,chiusi=ua,replica=True)
    return result


@contextmanager
def banco(m, batch):
    seen = []
    start,end,left = batch["memory_layout"][0].tolist()
    esigi(0<=start<batch["input_ids"].size(1) and (end,left)==(-1,0), "visibilità")
    def check(site, args):
        mask = args[2]
        esigi(m._bank.owner is m and mask.size(2)==int(batch["pixel_attention_mask"].sum())//4
              and not mask[:,:start].any() and mask[:,start:].all(), "banco inattivo")
        seen.append(site)
    with ExitStack() as stack:
        for s,reader in m.readers.items():
            stack.enter_context(reader.register_forward_pre_hook(lambda mod,a,s=s:check(s,a)))
        yield
    esigi(seen==list(m.readers) and m._bank is None, "lettori bianco")


def testo(m, batch, ids, via, reg):
    if via!="bianco":
        batch = {k:batch[k] for k in ("input_ids","attention_mask")}
    b = G.cuda(batch)
    def run(inp):
        reg.prenota(pieni=1)
        with banco(m,inp) if via=="bianco" else nullcontext():
            return Z.stati(m.language_model if via=="puro" else m,inp,via!="puro")
    if ids is None:
        h,proj = run(b)
        x = proj(h[:,-1:])[0,0].float()
        return dict(stato=G.tensore(h),logit=G.tensore(x),**Z.decisione(x))
    h,proj = run(Z.estendi(b,ids))
    nll,_,_ = Z.allineati(h,b["input_ids"].size(1),ids,proj)
    return dict(stato=G.tensore(h),nll=nll,media=math.fsum(nll)/len(ids))


def interferenza(m, plan, white, k, reg, pure):
    rows = []
    for r,b in zip(plan["testo"],white,strict=True):
        row = dict(id=r["id"],famiglia=r["famiglia"])
        for name,ids in [("prompt",None),("avvio",r["ids"][:16]),("intera",r["ids"])]:
            if name=="intera" and k!=416:
                continue
            key = r["id"],name
            if key not in pure:
                pure[key] = testo(m,b,ids,"puro",reg)
            base = pure[key]
            active = testo(m,b,ids,"bianco",reg)
            if k==0:
                esigi(active==base, "zero bianco")
            else:
                esigi(testo(m,b,ids,"bypass",reg)==base, "senza immagine")
            if k==416:
                with S.apertura(m,0.):
                    esigi(testo(m,b,ids,"bianco",reg)==base, "richiusura bianco")
            row[name] = dict(puro=base,bianco=active)
            if ids:
                row[name]["delta"] = active["media"]-base["media"]
        rows.append(row)
    return rows


def greedy(m, proc, batch, reg, key):
    esigi(m._bank is None and not m.training and batch["input_ids"].shape[0]==1
          and batch["input_ids"][0,-2:].tolist()==[151665,151666], "prefill")
    reg.greedy(key)
    first = []
    def check(mod,args,kw):
        if not first:
            cache = kw.get("past_key_values")
            esigi(cache is None or int(cache.get_seq_length())==0, "cache iniziale")
            first.append(True)
    with m.language_model.register_forward_pre_hook(check,with_kwargs=True):
        g = G.pilota.genera(m,G.cuda(batch),True,16,proc.tokenizer)
    ids = g["token_ids"]
    esigi(first and m._bank is None and 0<len(ids)==g["passi"]<=16 and EOS_ID not in ids[:-1]
          and g["eos"]==(ids[-1]==EOS_ID) and (g["eos"] or len(ids)==16), "arresto")
    reg.eseguiti += len(ids)
    return dict(g,prompt=batch["input_ids"][0].tolist(),immediato=ids[0]==EOS_ID,
                entro_quattro=EOS_ID in ids[:4],censurata=not g["eos"])


def genera(m,proc,plan,prompts,white,reg):
    rows = []
    for j,(r,batches) in enumerate(zip(plan["y"],prompts,strict=True)):
        pair = []
        for i,b in enumerate(batches):
            g = greedy(m,proc,b,reg,2*j+i)
            voto = giudica(dict(condizione="ordinata",gold=r["valori"][i]),g["testo"],not g["eos"])
            pair.append(dict(g,voto=voto))
        rows.append(dict(ij=r["ij"],lettera=r["lettera"],risposte=pair,
                         entrambe=all(g["eos"] and g["voto"]["ok"] for g in pair)))
    blank = []
    for i,(r,b) in enumerate(zip(plan["testo"],white,strict=True)):
        g = greedy(m,proc,b,reg,12+i)
        diff = next((k for k,(x,y) in enumerate(zip(g["token_ids"],r["ids"]),1) if x!=y),None)
        blank.append(dict(g,id=r["id"],primo_scarto=diff,storico=r["ids"][:16]))
    return dict(y=rows,bianco=blank)
