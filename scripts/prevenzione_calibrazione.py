"""Sonde indipendenti a I. Nessuna chiamata al trainer per avanzare il modello."""
from __future__ import annotations

import gc
import math
import time
from collections import Counter
from copy import deepcopy

import torch

from prevenzione_zero import H, T, P, esigi, inizio, pesi, sigilla, sorgenti, controlla
from limite_vl import train_utils as U


def misura(cfg, passi, params, model, proc, pre, lotto, batch, scenari, *, png=None):
    torch.manual_seed(cfg["seme"])
    model.zero_grad(set_to_none=True)
    esigi(all(p.grad is None for p in model.parameters()),"residui")
    righe = lotto["righe"]
    def immagine(r):
        return (pre/"png"/(r["sha256"]+".png")).read_bytes() if png is None else png[r["scena"]]
    esempi = [H.D.esempio(proc,immagine(r),r["domanda"],
                          r["target"][lotto["v"]],cfg["contratto"]) for r in righe]
    indici = U.dividi_microbatch(list(map(len,esempi)),batch) if batch<8 else [list(range(8))]
    micro = [T.trainer.collate([esempi[j] for j in js],cfg["coda"]) for js in indici]
    den = [U.token_supervisionati(b["labels"]) for b in micro]
    esigi(all((b["labels"][:,0] == -100).all() for b in micro), "prima posizione")
    esigi(sum(den)==lotto["denominatore"]>0 and max(map(len,esempi))==lotto["larghezza"],"forme")
    maschere = Counter()
    def osserva(mod,args,kw):
        m = kw.get("attention_mask",args[4] if len(args)>4 else "assente")
        maschere[("globale/" if mod.is_global else "locale/")+str(tuple(m.shape) if torch.is_tensor(m) else m)] += 1
    hooks = [m.register_forward_pre_hook(osserva,with_kwargs=True) for n,m in model.language_model.named_modules()
             if n.endswith(".self_attn")]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    ce = []
    prodotti = []
    try:
        for b,w in zip(micro,U.pesi_accumulo(den),strict=True):
            with T.trainer.sonda_prodotti(model) as prod:
                loss = model(**{k:t.to("cuda") for k,t in b.items()},loss_fn=U.chunked_ce).loss
            esigi(torch.isfinite(loss).item() and prod=={"bf16":6},"prodotti o CE")
            prodotti.append(prod)
            (loss*w).backward()
            ce.append(float(loss.detach()))
        torch.cuda.synchronize()
    finally:
        for h in hooks:
            h.remove()
    dt = time.perf_counter()-start
    picco = torch.cuda.max_memory_allocated()
    riserva = torch.cuda.max_memory_reserved()
    def norme():
        return {n:None if p.grad is None else float(p.grad.norm()) for n,p in params}
    prima = norme()
    norma = float(torch.nn.utils.clip_grad_norm_([p for _,p in params],cfg["grad_clip"],error_if_nonfinite=True))
    dopo = norme()
    esigi(math.isfinite(norma) and sum(x*x for x in dopo.values() if x is not None)<=1.00001
          and all(p.grad is None for p in model.parameters() if not p.requires_grad),"basi o norma")
    esigi(all(x==0 for n,x in prima.items() if n.startswith("aux_projectors.") and ".fc2." not in n),"a monte")
    variazioni = []
    if None not in dopo.values():
        for mu,adam in scenari:
            copia = deepcopy(cfg)
            copia["lr"] = adam
            copia["ottimizzatore"]["normuon"]["lr"] = mu
            torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            stima = T.stima_copie(copia,params,orizzonte=passi)
            torch.cuda.synchronize()
            variazioni.append(dict(mu=mu,adam=adam,tensori=stima,secondi=time.perf_counter()-t,
                                   picco_byte=torch.cuda.max_memory_allocated()))
            esigi(norme()==dopo,"gradienti alterati")
    model.zero_grad(set_to_none=True)
    return dict(**{k:v for k,v in lotto.items() if k!="righe"}, ids=[r["scena"] for r in righe],
                batch=batch,den=den,ce=ce,forme=[{k:list(t.shape) for k,t in b.items()} for b in micro],
                oltre_1024=lotto["larghezza"]>1024,prodotti=prodotti,maschere=maschere,grad_pre=prima,
                grad_post=dopo,norma=norma,secondi=dt,base_byte=base,picco_byte=picco,
                riservata_byte=riserva,scenari=variazioni)


def calibra(out,pre,zero):
    out.mkdir(parents=True)
    info = inizio(pre)
    z = controlla(zero)
    esigi(z["indice"]==P.sha256_file(pre/"indice.json") and z["totale"]==62 and z["integrita"],"passo zero")
    pac = pre.parent/info["pac"]
    cfg = T.trainer.carica_ricetta(pac/"S.json")[1]
    passi = H.leggi(pac/"indice.json")["piano"]["passi"]
    scenari = info["criteri"]["copie_lr"]
    esigi(scenari==[[.012,.001],[.0012,.0001]] and cfg["warmup_passi"]==math.ceil(.05*passi),"scale")
    t = time.monotonic()
    model,proc,rep = T.trainer.modello_reale(cfg,"cuda",adapter=H.I)
    model.set_trainable("f1")
    model.train()
    model.vision.eval()
    params = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
    esigi({n for n,_ in params}==model.adapter_parameter_names() and len(params)==19,"congelamento")
    prec = T.caricamento.precisione_effettiva(model)
    esigi(prec["adapter"]==["torch.float32"] and prec["encoder_pesi"]==["torch.bfloat16"]
          and rep["precisione"]["decoder"]=="torch.bfloat16","precisioni")
    iniziali = pesi(model,info)
    carico = time.monotonic()-t
    lotti = H.leggi(pre/"lotti.json")["lotti"]
    esigi(len(lotti)==14 and all(len(l["righe"])==8 for l in lotti),"lotti tecnici")
    tentativi = []
    for batch in (8,4):
        try:
            for j,lotto in enumerate(lotti):
                r = misura(cfg,passi,params,model,proc,pre,lotto,batch,scenari)
                esigi(T.impronta_adapter(model)==info["sorgenti"]["I"]["tensori"],"mutazione")
                P.write_new_json(out/f"lotto-{batch}-{j}.json",r)
                print(j,batch,r["tipo"],r["norma"],r["picco_byte"],flush=True)
        except torch.cuda.OutOfMemoryError:
            tentativi.append(dict(oom=True,batch=batch,lotto=j))
            model.zero_grad(set_to_none=True)
            model._clear_staged()
        else:
            break
        gc.collect()
        torch.cuda.empty_cache()
    else:
        raise MemoryError("batch 8 e 4 non fattibili")
    esigi(iniziali==pesi(model,info) and info["sorgenti"]==sorgenti(pac),"integrità finale")
    sigilla(out,pre=pre.name,zero=zero.name,integrita=True,carico=carico,precisioni=prec,
            batch=batch,orizzonte=passi,warmup=cfg["warmup_passi"],tentativi=tentativi,assenti=info["sorgenti"]["assenti"])
