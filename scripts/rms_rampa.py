"""Prime 416 posizioni del calendario comune. Nessuna ripresa o esportazione di adapter."""
from contextlib import contextmanager, nullcontext
import json
import math
import random

import numpy as np
import torch

import rms_sonde as Q
from rms_piano import A, G, P, S, T, SCALE, DETTAGLI, TAPPE, consuma, esigi, firma

PICCHI = dict(normuon=.006,adamw=.0005)


class Registro:
    """Un file esclusivo per job. Scritture prima dei forward, riserva greedy sempre intera."""
    def __init__(self, stream, sup=None):
        self.stream = stream
        self.scale = SCALE[sup] if sup else ()
        self.eseguiti = self.pieni = self.repliche = self.update = self.richieste = 0

    def totali(self):
        return dict(update=self.update,backward=self.update,pieni=self.pieni,repliche=self.repliche,
                    greedy=self.richieste,prenotati=16*self.richieste,decode=self.eseguiti)

    def salva(self):
        print(json.dumps(self.totali()),file=self.stream,flush=True)

    def prenota(self, pieni, repliche=0):
        esigi(pieni==1 and repliche in (0,1), "forward")
        self.pieni += pieni
        self.repliche += repliche
        self.salva()

    def passo(self, modo, k):
        j = self.update//416
        esigi(j<len(self.scale) and modo==self.scale[j] and k==self.update%416+1
              and self.richieste==24*j, "ordine o limite")
        self.update += 1
        self.salva()

    def greedy(self, key):
        j = self.richieste//24
        esigi(j<len(self.scale) and self.update==416*(j+1) and key==self.richieste%24, "limite greedy")
        self.richieste += 1
        self.salva()


def rng():
    return dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state())


def ripristina(s):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["cpu"])
    torch.cuda.set_rng_state(s["cuda"])
    esigi(G.digest(rng())==G.digest(s), "RNG")


def disarmato(m):
    esigi(m._bank is None and m._visible is None and not (m._busy or m._pending_sites or m._armed),
          "richiesta ancora attiva")


def moduli(m):
    disarmato(m)
    esigi(m.training and not m.vision.training and m.projector_matmul=="bf16" and
          all(p.grad is None for p in m.parameters()), "stato training")
    return firma({n:[x.training,list(x._forward_hooks),list(x._forward_pre_hooks)]
                  for n,x in m.named_modules()})


@contextmanager
def valutazione(m,cfg):
    before = moduli(m), G.impronta(m)
    states = rng()
    try:
        m.eval()
        with torch.no_grad(),T.prodotti_in_valutazione(m,cfg) as visti:
            esigi(m.projector_matmul=="fp32" and not m.vision.training, "precisione eval")
            yield
            esigi(set(visti)=={"fp32"}, "prodotti eval")
    finally:
        m.train()
        m.vision.eval()
        ripristina(states)
        esigi(before==(moduli(m),G.impronta(m)), "uscita eval")


def gruppi(m,cfg,params):
    opt,sched,groups = T.costruisci_ottimizzatore(cfg,params,8192,"cuda")
    eff = T.gruppi_effettivi(opt,params,groups)
    esigi(eff["una_volta"] and not any(eff["weight_decay_per_tensore"].values())
          and eff["per_ottimizzatore"]==dict(normuon=18,adamw=8)
          and cfg["ottimizzatore"]["normuon"]["shape_lr_mult"] is False
          and cfg["grad_clip"]==1 and cfg["warmup_passi"]==410 and cfg["schedule"]=="coseno"
          and T.coda_del_collator(cfg)==T.CODA_NUOVA, "gruppi o calendario")
    return opt,sched,groups,dict(effettivi=eff,precisione=G.caricamento.precisione_effettiva(m))


def passo(m, cfg, params, ott, reg, mode, k, batch):
    opt,sched,groups,_ = ott
    ps = [p for _,p in params]
    disarmato(m)
    esigi(m.training and not m.vision.training and m.projector_matmul=="bf16" and
          all(A.memoria.scala_rms(r)==(mode=="rms") for r in m.readers.values()), "modo")
    opt.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    detail = k in DETTAGLI
    factor = T.lr_lambda(cfg,8192)(k-1)
    lr = T.lr_per_tensore(opt,params)
    esigi(all(v==PICCHI[groups[n]]*factor for n,v in lr.items()), "LR applicato")
    reg.passo(mode,k)
    t = G.ora()
    lettori = {}
    with G.sonda(m,lettori) if detail else nullcontext():
        loss = G.backward(m,batch)
    t1 = G.ora()
    disarmato(m)
    esigi(all(p.grad is not None for p in ps), "gradiente assente")
    grads = [p.grad.norm() for p in ps] if detail else []
    before = [p.detach().clone() for p in ps] if detail else []
    if detail:
        for site,r in m.readers.items():
            lettori[site]["grad_alpha"] = float(r.alpha.grad)
    if k==1:
        esigi(all(not r.alpha.item() for r in m.readers.values()) and
              all(not p.grad.count_nonzero() for n,p in params if not n.endswith(".alpha")), "gate al primo passo")
    t2 = G.ora()
    norm = torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True)
    post = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in ps]))
    esigi(float(post)<=1.00001, "post clip")
    opt.step()
    sched.step()
    t3 = G.ora()
    G.finiti(opt,params)
    diag = G.dettagli(params,before,grads,groups) if detail else {}
    if k==1:
        esigi(all(torch.equal(p,x) for (n,p),x in zip(params,before) if not n.endswith(".alpha")), "delta a zero")
    if detail:
        for site in m.readers:
            vec = [diag[n] for n,_ in params if n.startswith(f"readers.{site}.")]
            diag[site] = {k1:math.hypot(*(v[k1] for v in vec)) for k1 in ("grad","delta")}
    opt.zero_grad(set_to_none=True)
    return dict(ce=float(loss),pre=float(norm),post=float(post),clip=min(1.,1/(float(norm)+1e-6)),
                lr={groups[n]:v for n,v in lr.items()},fattore_lr=factor,finiti=True,
                alpha={s:r.alpha.item() for s,r in m.readers.items()},lettori=lettori,dettagli=diag,
                fb=t1-t,update_s=t3-t2,controlli=t2-t1+G.ora()-t3,**G.memoria())


def tappa(m,proc,cfg,plan,assets,reg,k,pure):
    _,_,examples,prompts,white = assets
    start = G.ora()
    with valutazione(m,cfg):
        fig = Q.figura(m,plan,examples,reg,k in (0,16,416))
        y = [Q.numeri(m,row,b,reg) for row,b in zip(plan["y"],prompts,strict=True)]
        text = Q.interferenza(m,plan,white,k,reg,pure)
        mid = G.ora()
        generated = Q.genera(m,proc,plan,prompts,white,reg) if k==416 else None
        end = G.ora()
    return dict(passo=k,figura=fig,y=y,testo=text,greedy=generated,secondi=G.ora()-start,
                greedy_s=end-mid,contatori=reg.totali(),adapter=G.impronta(m),rng=G.digest(rng()))


def coppia(root,out,sup,plan,assets,reg):
    start = G.ora()
    batches,train = assets[:2]
    with S.D.iniziale(root,"memoria",sup) as (m,proc,cfg):
        load = G.ora()-start
        m.train()
        m.vision.eval()
        params = G.parametri(m)
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        ott = gruppi(m,cfg,params)
        opt,sched,_,info = ott
        snap = G.stato(m,opt,sched)
        first = G.digest(snap)
        stable = moduli(m),G.congelate(m)
        info.update(caricamento_s=load,iniziale=G.impronta(m),stato=first,rng=G.digest(rng()),
                    moduli=stable[0],basi=stable[1],piano=firma(plan),supervisione=sup)
        P.write_new_json(out/"iniziale.json",info)
        pure = {}
        for mode in SCALE[sup]:
            esigi(first==G.digest(G.stato(m,opt,sched)) and stable[0]==moduli(m), "partenza")
            try:
                with A.memoria.calibrazione(m,mode), (out/f"passi-{mode}.jsonl").open("x") as log:
                    for k in range(417):
                        if k:
                            t = G.ora()
                            b,consumed = consuma(plan,train,sup,mode,k,batches[k-1])
                            batch = G.cuda(b)
                            dati = G.ora()-t
                            step = passo(m,cfg,params,ott,reg,mode,k,batch)
                            print(json.dumps(dict(**consumed,**step,dati=dati),allow_nan=False),file=log,flush=True)
                            del b,batch
                        if k in TAPPE:
                            result = tappa(m,proc,cfg,plan,assets,reg,k,pure)
                            P.write_new_json(out/f"{mode}-{k}.json",dict(result,scala=mode,supervisione=sup))
                            print(sup,mode,k,reg.totali(),G.ora()-start,flush=True)
            finally:
                opt.zero_grad(set_to_none=True)
                G.ripristina(m,opt,sched,snap)
                esigi(stable==(moduli(m),G.congelate(m)) and not any(
                      A.memoria.scala_rms(r) for r in m.readers.values()), "ripristino cella")
            P.write_new_json(out/f"ripristino-{mode}.json",dict(stato=G.digest(G.stato(m,opt,sched)),
                             rng=G.digest(rng()),moduli=stable[0],basi=stable[1],secondi=G.ora()-start))
    esigi(reg.update==832 and reg.richieste==48 and reg.eseguiti<=768, "consuntivo")
