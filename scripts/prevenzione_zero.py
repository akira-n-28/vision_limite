"""Interferenza a I. Solo gli ingressi tecnici congelati, greedy con cache nuova."""
from __future__ import annotations

import time
from contextlib import nullcontext
from collections import Counter

import torch
from safetensors.torch import load_file

import diagnosi_nt as N
import diagnosi_avvio as Z
from prevenzione_tecnica import A, C, T, H, STORICO, P, esigi, leggi, scrivi, sigilla, archivio, sorgenti, controlla
from limite_vl.generation import left_pad, decode_until_eos

TESTO = "Violetto_testo"


def inizio(pre):
    esigi(torch.cuda.device_count()==1 and "H100 NVL" in torch.cuda.get_device_name(),"H100 NVL")
    info = controlla(pre)
    esigi(info["codice"]["commit"]==P.code_identity()["commit"] and info["sorgenti"]==sorgenti(pre.parent/info["pac"]),
          "fonti")
    return info


def pesi(model, info):
    attesi = load_file(str(H.I/"vl_adapter.safetensors"))
    eff = model.adapter_state_dict()
    esigi(len(eff)==19 and eff.keys()==attesi.keys() and T.impronta_adapter(model)==info["sorgenti"]["I"]["tensori"],
          "adapter")
    for n,p in eff.items():
        esigi(p.dtype==torch.float32 and torch.equal(p.cpu(),attesi[n]),n)
        if n.startswith("aux_projectors.") and ".fc2." in n:
            esigi(not torch.count_nonzero(p) and not torch.count_nonzero(attesi[n]),n)
    return {n:float(p.norm()) for n,p in eff.items()}


def batch(proc, testo, file=None, device="cuda"):
    return batch_byte(proc, testo, file.read_bytes() if file is not None else None, device)


def batch_byte(proc, testo, raw, device="cpu"):
    ex = T.pilota.esempio_violetto(proc, testo) if raw is None else T.pilota.esempio_c3(proc, raw, testo)
    b = left_pad([ex])
    esigi(b["input_ids"][0,-2:].tolist()==[151665,151666] and b["attention_mask"].all(),"prefill")
    return {k:x.to(device) for k,x in b.items()}


def libero(model, proc, b, vis, budget):
    lm = model.language_model if vis else model
    primo = []
    def vuota(mod,args,kw):
        if not primo:
            cache = kw.get("past_key_values")
            esigi(cache is None or int(cache.get_seq_length())==0,"cache")
    def leggi_logit(mod,args,out):
        if not primo:
            primo.append(Z.decisione(out.logits[0,-1].detach().float()))
    torch.cuda.reset_peak_memory_stats()
    with lm.register_forward_pre_hook(vuota,with_kwargs=True),lm.register_forward_hook(leggi_logit):
        g = T.pilota.genera(model,b,vis,budget,proc.tokenizer)
    esigi(primo[0]["argmax"]==g["token_ids"][0] and (g["eos"] or g["passi"]==budget),"greedy")
    return dict(**g,p_eos=primo[0]["eos"]["p"],rango_eos=primo[0]["eos"]["rango"],
                argmax=primo[0]["argmax"],picco_byte=torch.cuda.max_memory_allocated(),
                prompt_ids=b["input_ids"][0].tolist())


def parita(model, lm, proc, pre, r):
    b = batch(proc,r["testo"],pre/r["bianco"])
    ref, zero, _ = N.collaudo(model,b)
    prove = {}
    emb = model.language_model.get_input_embeddings()
    native = lm.get_input_embeddings().weight
    for t in (N.PAD,N.START,N.END):
        esigi(torch.equal(emb.weight[t],native[t]),"riga nativa")
    for c in ("ordinario","111","101"):
        e = []
        def osserva(mod,args,out):
            e.append(Z.digest(out))
        with (nullcontext({}) if c=="ordinario" else N.intervento(model,c,iniziale=True)) as audit:
            with emb.register_forward_hook(osserva):
                x = N.prefill(model,b)
        esigi(torch.equal(x,ref) and len(e)==1,"logit o embedding")
        with nullcontext() if c=="ordinario" else N.intervento(model,c,iniziale=True):
            g = Z.osserva(model,b,proc.tokenizer,8,8,controlla_cache=True)
        prove[c] = dict(logit=Z.digest(x),embedding=e[0],token=g["token_ids"],audit=audit)
    for k in ("embedding","logit","token"):
        esigi(len({C.impronta(x[k]) for x in prove.values()})==1,k)
    t = batch(proc,r["testo"])
    a,bis = [libero(m,proc,t,False,8) for m in (model.language_model,lm)]
    esigi(a["token_ids"]==bis["token_ids"] and a["p_eos"]==bis["p_eos"],"decoder solo")
    with N.intervento(model,"000",iniziale=True) as a:
        z = N.prefill(model,b)
    with N.intervento(model,"000",iniziale=True) as altro:
        z1 = N.prefill(model,batch(proc,r["testo"],pre/r["grafico"]))
    esigi(torch.equal(z,z1) and torch.equal(z,zero) and a["embedding"]==altro["embedding"] and
          a["ids"]==altro["ids"],"indipendenza dal contenuto")
    return dict(id=r["id"],prove=prove,decoder=bis["token_ids"],ripristino=True,senza_segnale=[a,altro],
                logit_000=Z.digest(z))


def dettagli(g,tok):
    ids = g["token_ids"][:g["token_generati"]]
    prefissi = {}
    for n in (128,512,1024,2048):
        if len(ids)>n:
            prefissi[n] = decode_until_eos(tok,ids[:n])[0]
    grammi = Counter(tuple(ids[i:i+8]) for i in range(len(ids)-7))
    return dict(eos_immediato=g["eos"] and not ids, entro_quattro=g["eos"] and g["passi"]<=4,
                ripetizioni_8grammi=sum(grammi.values())-len(grammi),prefissi=prefissi)


def matrice(model,lm,proc,pre,r,old):
    x = r["id"]
    storia = None
    for cella in [TESTO,"101"] + (["000","001","100"] if r["matrice"] else []) + (
            ["coerente","irrilevante","griglia"] if "grafico" in r else []):
        vis = cella!=TESTO
        campo = dict(coerente="grafico",irrilevante="righe",griglia="griglia").get(cella,"bianco")
        b = batch(proc,r["testo"],pre/r[campo] if vis else None)
        c = dict(coerente="101",irrilevante="101",griglia="000").get(cella,cella)
        riuso = (x,cella) in old
        if riuso:
            g = old[x,cella]
            esigi(g["prompt_ids"]==b["input_ids"][0].tolist(),"archivio")
        else:
            with N.intervento(model,c,iniziale=True) if vis else nullcontext():
                g = libero(model if vis else lm,proc,b,vis,3072)
        if not vis:
            storia = g["token_ids"][:16]
        with (N.intervento(model,c,iniziale=True) if vis else nullcontext({})) as audit:
            nll = Z.condizionata(model if vis else lm,b,dict(ids=storia,segmenti=["comune"]*len(storia)),
                                 vis=vis,verifica=True)
        yield dict(id=x,cella=cella,riuso=riuso,g=g,audit=audit,nll=nll,**dettagli(g,proc.tokenizer))


def percorso(model,lm,proc,pre,r,chiave):
    result = {}
    for campo,q,lim in [("integrata",r["domanda"],3072),("estrazione",A.LETTURA,128),("ordinata",r["ordinata"],64)]:
        with N.intervento(model,"101",iniziale=True):
            result[campo] = libero(model,proc,batch(proc,q,pre/r["grafico"]),True,lim)
    risposte = {}
    for campo in ("estrazione","ordinata"):
        letta = result[campo]["testo"]
        try:
            if campo=="ordinata":
                prompt,sol = A.completa(r["parziale"],letta,r["domanda"])
            else:
                prompt,sol = A.ingresso(letta,r["domanda"])
        except (ValueError,ZeroDivisionError) as err:
            risposte[campo] = dict(astensione=str(err))
            continue
        risposte[campo] = dict(prompt=prompt,implicata=sol,g=libero(lm,proc,batch(proc,prompt),False,3072))
    if "astensione" in risposte["estrazione"]:
        prompt,sol = A.ingresso(chiave["fatti"],r["domanda"])
        risposte["fixture"] = dict(prompt=prompt,implicata=sol,origine="premessa nota tecnica",
                                    g=libero(lm,proc,batch(proc,prompt),False,3072))
    return dict(id=r["id"],spontanee=result,solver=risposte)


@torch.no_grad()
def inferenza(out,pre):
    out.mkdir(parents=True)
    info = inizio(pre)
    t = time.monotonic()
    lm = T.caricamento.carica_violetto("cuda")
    model,proc,ident = T.carica("I",H.I,H.SHA_I,T.R.config_valutazione()[0],"cuda")
    esigi(ident==info["sorgenti"]["I"] and T.pilota.decoder_uguale(model,lm)["uguali"],"decoder")
    esigi(next(lm.parameters()).dtype==torch.bfloat16 and not lm.training,"BF16")
    norme = pesi(model,info)
    tempi = dict(carico=time.monotonic()-t)
    inputs = leggi(pre/"ingressi.jsonl")
    old = archivio(proc)
    prove = [parita(model,lm,proc,pre,r) for r in inputs if "grafico" in r]
    esigi(len(prove)==2,"parità")
    P.write_new_json(out/"parita.json",dict(norme=norme,prove=prove,modello=ident))
    t = time.monotonic()
    totale = 0
    for j,r in enumerate(inputs):
        rows = list(matrice(model,lm,proc,pre,r,old))
        scrivi(out/f"misure-{j:02}.jsonl",rows)
        totale += len(rows)
        print(r["id"],len(rows),sum(m["g"]["passi"] for m in rows if not m["riuso"]),flush=True)
    esigi(totale==62,"celle")
    tempi["matrice"] = time.monotonic()-t
    keys = {k["id"]:k for k in leggi(pre/"chiavi.jsonl")}
    percorsi = [percorso(model,lm,proc,pre,r,keys[r["id"]]) for r in inputs if "grafico" in r]
    scrivi(out/"percorsi.jsonl",percorsi)
    esigi(norme==pesi(model,info) and info["sorgenti"]==sorgenti(pre.parent/info["pac"]),"integrità")
    sigilla(out,pre=pre.name,indice=P.sha256_file(pre/"indice.json"),tempi=tempi,totale=totale,integrita=True)
