"""Forward pieni e greedy separati. Nessun aggiornamento in questo modulo."""
from contextlib import contextmanager, ExitStack, nullcontext
import json
import os
from pathlib import Path
import time

import torch
from safetensors.torch import load_file

import rms_sonde as R
import sviluppo_prefisso as S
from sviluppo_piano import PURO, PR, identita, G, esigi, A, P, leggi, leggi_json
from sviluppo_esiti import arresto, copertura


def registra(f,r):
    f.write(json.dumps(r,allow_nan=False)+"\n")
    f.flush()


class Registro:
    def __init__(self,out,rows,c):
        self.attese = {identita(r):r for r in rows if r["cella"]==c and r["modo"]=="greedy"}
        self.massimo = sum(r["limite"] for r in self.attese.values())
        self.f = (out/"prenotazioni.jsonl").open("x")
        self.lib = (out/"libere.jsonl").open("x")
        self.n = 0

    def prenota(self,r):
        esigi(self.attese.pop(identita(r),None)==r,"richiesta duplicata o estranea")
        self.n += r["limite"]
        registra(self.f,dict(chiave=identita(r),limite=r["limite"],massimo=self.n))
        os.fsync(self.f.fileno())

    def chiudi(self):
        self.f.close()
        self.lib.close()
        esigi(not self.attese and self.n==self.massimo,"greedy mancanti")


def libera(m,proc,batch,r,reg):
    """Il generatore riceve solo il lotto visibile e il limite fissato."""
    vis = r["compito"]!=PURO
    lm = m.language_model if vis else m
    esigi(not m.training and (not vis or m._bank is None) and
          batch["input_ids"].tolist()==[r["prompt"]] and
          ("memory_layout" in batch)==vis and (vis or set(batch)=={"input_ids","attention_mask"}),"prefill")
    first = []
    def hook(mod,args,kw):
        if not first:
            cache = kw.get("past_key_values")
            esigi(cache is None or int(cache.get_seq_length())==0,"cache non vuota")
            first.append(True)
    lettori = []
    def controllo(reader,args):
        if len(lettori)<4:
            mask = args[2]
            j = int(batch["memory_layout"][0,0])
            esigi(m._bank.owner is m and mask.size(2)==int(batch["pixel_attention_mask"].sum())//4
                  and not mask[:,:j].any() and mask[:,j:].all(),"maschera greedy")
        lettori.append(reader)
    with ExitStack() as st:
        st.enter_context(lm.register_forward_pre_hook(hook,with_kwargs=True))
        if vis:
            for reader in m.readers.values():
                st.enter_context(reader.register_forward_pre_hook(controllo))
        t0 = time.monotonic()
        reg.prenota(r)
        prenota_s = time.monotonic()-t0
        g = G.pilota.genera(m,G.cuda(batch),vis,r["limite"],proc.tokenizer)
    arresto(g,r["limite"])
    esigi(first and (not vis or m._bank is None and lettori==list(m.readers.values())*g["passi"]),
          "ciclo di generazione")
    registra(reg.lib,dict(**r,richiesta=r,g=g,prenota_s=prenota_s))
    return g


def pieno(m,b,ids,vis,controllo):
    """Stessa proiezione a blocchi per la storia effettiva, EOS incluso se presente."""
    if not vis:
        b = {k:b[k] for k in ("input_ids","attention_mask")}
    x = R.Z.estendi(G.cuda(b),ids)
    with R.banco(m,x) if vis else nullcontext():
        h,proj = R.Z.stati(m,x,vis)
    logits = []
    def proietta(hh):
        z = proj(hh)
        if controllo:
            esigi(torch.isfinite(z).all(),"logit")
            logits.append(G.tensore(z))
        return z
    nll,_,_ = R.Z.allineati(h,b["input_ids"].size(1),ids,proietta,verifica=controllo)
    return dict(nll=nll,logit=logits,stato=G.tensore(h) if controllo else None)


def impronta(module):
    return S.T.impronta_sintetica(S.T.impronta(module))


def basi(m):
    return dict(language_model=impronta(m.language_model),vision=impronta(m.vision))


def controlla(m,cfg,ck,attese):
    A.memoria.verifica_scala(m,cfg)
    info = A.caricamento.precisione_effettiva(m)
    esigi(not m.training and m._bank is None and info["encoder_pesi"]==["torch.bfloat16"]
          and info["encoder_calcolo"]=="bf16" and info["adapter"]==["torch.float32"]
          and info["prodotti_proiettori"]=="fp32" and set(info["prodotti_strati"].values())=={"fp32"}
          and len(info["prodotti_strati"])==18 and m.language_model.head_precision_mode=="oracle_exact"
          and next(m.language_model.parameters()).dtype==torch.bfloat16,"precisione")
    pesi = load_file(str(ck/S.PESI_FILE))
    caricati = m.adapter_state_dict()
    esigi(len(pesi)==26 and pesi.keys()==caricati.keys() and
          all(torch.equal(w,caricati[n].cpu()) for n,w in pesi.items()),"tensori caricati")
    stato = basi(m)
    esigi(stato==attese,"basi")
    return dict(basi=stato,adapter=G.impronta(m),precisione=info,scala={s:r.scala for s,r in m.readers.items()})


@contextmanager
def modello(c,ck,attese):
    _,cfg,_ = S.T.carica_ricetta(S.file_ricetta(c))
    m,_,_ = A.caricamento.costruisci(cfg,"cuda",adapter=ck)
    try:
        m.eval()
        prima = controlla(m,cfg,ck,attese)
        yield m,prima
        esigi(controlla(m,cfg,ck,attese)==prima,"mutazione")
    finally:
        m.remove_hooks()


def imposte(m,richieste,batches,targets,puro,stream,zero=False,prove=None):
    """Confronto a storia identica. La replica è limitata alle quattro sentinelle."""
    sentinelle = []
    for r in richieste:
        i,t = r["id"],r["compito"]
        b = batches[i,t]
        storie = [targets[j] for j in r["riferimento"]] if t=="ordinata" else [puro[i]]
        esigi(all(ids and ids[-1]==PR.EOS_ID and PR.EOS_ID not in ids[:-1] for ids in storie),"storie")
        controllo = zero or r["sentinella"]
        t0 = G.ora()
        attivi = [pieno(m,b,x,True,controllo) for x in storie]
        durata = G.ora()-t0
        if r["sentinella"]:
            esigi(attivi==[pieno(m,b,x,True,True) for x in storie],"replay")
            sentinelle.append((b,storie,r,attivi,G.ora()-t0-durata))
        if zero:
            esigi(attivi==[pieno(m.language_model,b,x,False,True) for x in storie],"identità allo zero")
        registra(stream,dict(**r,richiesta=r,valori=[a["nll"] for a in attivi],
                              logit=[a["logit"] for a in attivi],replica=r["sentinella"],secondi=durata))
    esigi(len(sentinelle)==sum(r["sentinella"] for r in richieste),"sentinelle")
    if not zero:
        with R.S.apertura(m,0.):
            for b,storie,r,attivi,replica in sentinelle:
                t0 = G.ora()
                chiusi = [pieno(m,b,x,True,True) for x in storie]
                esigi(chiusi==[pieno(m.language_model,b,x,False,True) for x in storie],"gate richiusi")
                if prove is not None:
                    registra(prove,dict(chiave=identita(r),replica_s=replica,controllo_s=G.ora()-t0,
                                        replica=attivi,chiusi_uguali_puro=chiusi))


def riferimento(out,disegno,attese):
    rows,_,batches,proc,targets,_,avvio = disegno
    lm = A.caricamento.carica_violetto("cuda")
    esigi(impronta(lm)==attese["language_model"]==avvio["checkpoint"]["tensori"]
          and not lm.training and next(lm.parameters()).dtype==torch.bfloat16,"Violetto puro")
    reg = Registro(out,rows,"puro")
    puro = {}
    t0 = G.ora()
    for r in list(reg.attese.values()):
        i = r["id"]
        puro[i] = libera(lm,proc,batches[i,PURO],r,reg)["token_ids"]
    reg.chiudi()
    tempi = dict(greedy=G.ora()-t0)
    with (out/"imposte.jsonl").open("x") as f:
        t0 = G.ora()
        for r in rows:
            if r["cella"]=="puro" and r["modo"]=="imposta":
                i = r["id"]
                b = batches[i,PURO]
                x = pieno(lm,b,puro[i],False,True)
                registra(f,dict(**r,richiesta=r,valori=[x["nll"]],logit=[x["logit"]]))
        esigi(impronta(lm)==attese["language_model"],"mutazione puro")
        del lm
        tempi["puro_imposto"] = G.ora()-t0
        for c in ("oc","rc"):
            s = S.scala(c)
            ck = S.ricetta.percorsi(S.ricetta.carica(S.file_ricetta(c)))["adapter_iniziale"]
            t0 = G.ora()
            with modello(c,ck,attese) as (m,info):
                tempi["carico_"+s] = G.ora()-t0
                esigi(all(r.alpha.item()==0 for r in m.readers.values()),"gate")
                t0 = G.ora()
                imposte(m,[r for r in rows if r["cella"]==s],batches,targets,puro,f,True)
                tempi["pieni_"+s] = G.ora()-t0
                P.write_new_json(out/(s+".json"),info)
            del m
    seen = {}
    for r in leggi(out/"imposte.jsonl"):
        k = r["id"] if r["compito"]!="ordinata" else r["famiglia"]
        v = (r["logit"],r["valori"])
        esigi(seen.setdefault(k,v)==v,"PNG, puro o scale divergenti")
    return tempi


def valuta(out,disegno,c,zero,produzione):
    rows,_,batches,proc,targets,_,_ = disegno
    puro = {r["id"]:r["g"]["token_ids"] for r in leggi(zero/"libere.jsonl")}
    selezione = {str(k):produzione["checkpoint"][str(k)] for k in sorted({r["passo"] for r in rows if r["cella"]==c})}
    P.write_new_json(out/"avvio-valutazione.json",selezione)
    reg = Registro(out,rows,c)
    tempi = {}
    with (out/"imposte.jsonl").open("x") as f, (out/"sentinelle.jsonl").open("x") as prove:
        for k in sorted({r["passo"] for r in rows if r["cella"]==c}):
            ck = produzione["checkpoint"][str(k)]
            esigi(ck["cella"]==c and ck["passo"]==k and ck["ricetta"]==S.SHA[c] and
                  ck["scala"]==S.scala(c) and P.file_entry(Path(ck["percorso"])/"identita.json")==ck["identita"],
                  "checkpoint selezionato")
            t0 = G.ora()
            with modello(c,Path(ck["percorso"]),produzione["basi"]) as (m,info):
                esigi(info["adapter"]==ck["adapter"],"impronta checkpoint")
                tempi[f"carico_{k}"] = G.ora()-t0
                P.write_new_json(out/f"carico-{k}.json",info)
                req = [r for r in rows if r["cella"]==c and r["passo"]==k]
                t0 = G.ora()
                imposte(m,[r for r in req if r["modo"]=="imposta"],batches,targets,puro,f,prove=prove)
                esigi(G.impronta(m)==info["adapter"],"ripristino")
                tempi[f"pieni_{k}"] = G.ora()-t0
                t0 = G.ora()
                for r in req:
                    if r["modo"]=="greedy":
                        libera(m,proc,batches[r["id"],r["compito"]],r,reg)
                tempi[f"greedy_{k}"] = G.ora()-t0
            esigi(P.file_entry(Path(ck["percorso"])/"identita.json")==ck["identita"] and
                  all(P.sha256_file(Path(ck["percorso"]).parents[1]/n)==h for n,h in ck["file"].items()),
                  "mutazione checkpoint")
            del m
    reg.chiudi()
    return tempi


@torch.no_grad()
def esegui(out,disegno,c,**kwargs):
    torch.cuda.reset_peak_memory_stats()
    inizio = time.monotonic()
    tempi = riferimento(out,disegno,**kwargs) if c=="puro" else valuta(out,disegno,c,**kwargs)
    attese = [r for r in disegno[0] if r["cella"]==c or c=="puro" and r["modo"]=="zero"]
    lib = leggi(out/"libere.jsonl")
    copertura(attese,lib+leggi(out/"imposte.jsonl"))
    P.write_new_json(out/"profilo.json",dict(tempi=tempi,totale=time.monotonic()-inizio,
                     memoria=G.memoria(),richieste=len(lib),passi=sum(r["g"]["passi"] for r in lib)))
