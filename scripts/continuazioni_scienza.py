"""Politica della sola continuazione scientifica per il trainer comune."""
from collections import Counter
import math
import os
import time

import torch

from backward_lotto import stretta
import calibrazione_trainer as CT
from calibrazione_trainer import D,I,K,P,R,S,ST,esigi,leggi,leggi_json

ROOT = I.O.ROOT.parent/S.SCIENZA
TETTI = dict(aggiornamenti=17664,decode=1024,richieste=256,token=262144,ce=672)


class Spesa:
    """Un solo scrittore sotto esclusiva. Eventi non chiusi restano addebitati per intero."""
    def __init__(self,root=ROOT):
        self.path = root/"operazioni.jsonl"
        self.replay = root.name==S.REPLAY
        self.fisici = Counter()
        self.totali = Counter()
        self.visti = set()
        self.in_corso = {}
        if self.path.exists():
            ST.controlla(self.path)
            for x in leggi(self.path):
                self.conta(x)

    def conta(self,x):
        t,n = x["tipo"],x["n"]
        esigi(type(n)==int and n>0 and x["job"].isdigit(),"consumo")
        k = (x["cella"],t,x.get("passo"))
        if self.replay:
            copia = k[0].startswith("parita-")
            esigi(t in ("aggiornamenti","ce","decode") and
                  k[0] in {f"{p}-{v}-R1" for v in S.ORIGINI for p in ("parita","replay")},"operazione replay")
            if t=="aggiornamenti":
                self.fisici[copia] += n
                esigi(self.fisici[copia]<=(3 if copia else 6144) and x.get("tentativo") and
                      1<=k[2]<=(1 if copia else 2048) and not x["replica"],"passo replay")
            elif t=="ce":
                esigi(not copia and self.totali[t]+n<=384,"CE replay")
            else:
                esigi(self.totali[t]+n<=512,"sonde replay")
        if t=="restituzione":
            key = (k[0],"richieste",k[2])
            esigi(self.in_corso.pop(key)==3072 and n<=3072 and n==x["effettivi"],"saldo")
            self.totali["token"] -= 3072-n
            return
        esigi(t in ("aggiornamenti","richieste","decode","ce") and
              (n<=2 if t=="decode" else n==(32 if t=="ce" else 1) and k not in self.visti),"ripetizione o addebito")
        self.visti.add(k)
        if t=="richieste":
            self.in_corso[k] = 3072
            self.totali["token"] += 3072
        self.totali[t] += n
        esigi(all(v<=TETTI[k] for k,v in self.totali.items()),"tetto cumulativo")

    def prenota(self,tipo,n,**info):
        x = dict(tipo=tipo,n=n,job=os.environ["SLURM_JOB_ID"],**info)
        self.conta(x)
        CT.appendi(self.path,x)

    def verifica(self):
        y = Spesa(self.path.parent)
        esigi((y.totali,y.visti,y.in_corso)==(self.totali,self.visti,self.in_corso),"registro operazioni")
        return dict(self.totali)


def fattore(i,N,W):
    return (i+1)/W if i<W else math.cos(math.pi*(i-W)/(2*(N-W)))**2 if i<N else 0.


def verifica_lr(st,step):
    c = S.calendario(st.cfg)
    for k,opt in st.opt.ottimizzatori.items():
        torre = k=="siglip2"
        j = c["bivio"] if torre else 0
        picco = dict(adamw=5e-5,normuon=6e-4,violetto=1e-5,siglip2=2e-6)[k]
        x = fattore(step-j,c["totale"]-j,c["torre" if torre else "comuni"])
        esigi(st.sch.schedule[k].last_epoch==step-j and all(g["initial_lr"]==picco and
              abs(g["lr"]/picco-x)<1e-15 and (g["lr"]>0 if step<c["totale"] else g["lr"]==0)
              for g in opt.param_groups),"LR effettivo "+k)


@torch.no_grad()
def misura_ce(T,m,es,device):
    """Un forward per esempio, nessun passo di decode. Nessun aggiornamento dello stato."""
    D.pulito(m)
    rng = ST.rng()
    stati = {x:x.training for x in m.modules()}
    grad = [(p,p.grad) for p in m.parameters()]
    esigi(m.training and not D.costanti(m),"cache prima della CE")
    try:
        m.eval()
        out = []
        for e,segmenti in es:
            esigi(not e.patches and not e.grids and e.memory_start is None,"CE non pura")
            b = D.tensori(T.collate([e]),device)
            labels = b.pop("labels")
            esigi(not any(k in b for k in ("memory_layout","pixel_values")),"layout spurio")
            target = labels[:,1:]
            mask = target!=-100
            h = m(**b,use_cache=False).hidden_states[:,:-1][mask]
            logits = m.language_model._softcapped_logits(h.unsqueeze(0))[0].float()
            loss = torch.nn.functional.cross_entropy(logits,target[mask],reduction="none")
            esigi(torch.isfinite(loss).all() and len(loss)==sum(segmenti.values()),"NLL")
            parts = {}
            n = 0
            for k,v in segmenti.items():
                parts[k] = dict(token=v,nll=loss[n:n+v].double().sum().item())
                n += v
            out.append(dict(nll=loss.double().sum().item(),token=n,parti=parts))
            D.pulito(m)
        return out
    finally:
        m.train()
        for x,flag in stati.items():
            x.training = flag
        ST.ripristina(rng)
        D.pulito(m)
        esigi(not D.costanti(m) and all(p.grad is g for p,g in grad),"ripristino CE")


def ce(ctrl,n):
    if not ctrl.gpu:
        return
    root = ctrl.prep["percorsi"]["corpus"]
    dati = leggi(root/"ce.jsonl")
    esigi(len(dati)==32 and n in (0,1024,2048),"campione")
    es = []
    for r in dati:
        e,_,target = K.verifica_v2(ctrl.proc,r,None)
        es.append((e,I.C.segmenti(ctrl.proc.tokenizer,r,target)))
    ctrl.budget("ce",32,passo=n)
    with stretta():
        esiti = misura_ce(ctrl.T,ctrl.stato.model,es,ctrl.device)
    passi = {s["origine"]:s["lotto"]+1 for s in ctrl.prep["stats"].values()}
    rows = [dict(x,id=r["id"],split=r["split"],compito=r["compito"],caso=r["meta"]["analisi"]["caso"],
                 consumo=passi.get(r["id"]),gia_visto=passi.get(r["id"],2049)<=n,
                 input=I.C.C.impronta(e.input_ids.tolist()))
            for r,x,(e,_) in zip(dati,esiti,es,strict=True)]
    esigi(all((x["consumo"] is None)==(x["split"]=="controllo") for x in rows),"CE split")
    if "viste" in ctrl.prep:
        pos = {x["origine"]:x for x in ctrl.prep["viste"].values() if x["fonte"]=="testo"}
        for r in rows:
            x = pos.get(r["id"])
            r.update(assegnazione=x["condizione"] if x else None,consumato=x["condizione"] if r["gia_visto"] else None)
    P.write_new_json(ctrl.run/f"ce-{n}.json",rows)


def distanze(st,base):
    dati = st.master.variazioni(base)
    out = {}
    for k in st.nomi:
        nomi = sum(st.nomi[k],[])
        den,diff,den_cast,diff_cast = [sum(dati[n][i]**2 for n in nomi)**.5 for i in range(4)]
        out[k] = dict(n=sum(base[n].numel() for n in nomi),den=den,den_cast=den_cast,
                      master=diff/den if den else None,cast=diff_cast/den_cast if den_cast else None,
                      delta=diff,delta_cast=diff_cast)
    return out


class Scientifico(CT.Controllo):
    def __init__(self,*args):
        super().__init__(*args)
        self.end = args[6]
        self.replica = False
        self.verifica = False
        self.versione2 = True
        self.fork = S.calendario(self.stato.cfg)["bivio"]
        self.spesa = self.prep.get("spesa")
        self.base = self.prep["base"]
        self.report["campione"] = dict(metodo="primi 2048 a passo max(1,numel//2048) per tensore",
                                       origine=ST.firma(self.base))
        self.ordinari = []

    def budget(self,tipo,n,**info):
        if self.gpu:
            if "viste" in self.prep:
                info["tentativo"] = self.report.get("tentativo")
            self.spesa.prenota(tipo,n,cella=self.run.name,**info)

    def inferenza(self):
        with stretta():
            return super().inferenza()

    def inizio(self,step):
        self.ce,self.forme = [],[]
        self.confronto = (step==0 or step==self.fork and self.fase in ("R1","R2"))
        self.misura = self.confronto or self.salva_al(step+1) or (step+1)%64==0
        if self.gpu:
            self.eventi = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            self.eventi[0].record()
        self.t0 = time.perf_counter()

    def lotto(self,step,examples):
        if "viste" in self.prep:
            from replay_ingresso import firme
            self.ingressi = firme(self.prep,step,examples)
            esigi(self.ingressi==self.prep["attesi"][step],"firme di consumo")
        result = super().lotto(step,examples)
        if self.gpu and step==0 and "viste" in self.prep:
            via = self.prep["ricetta"]["via"]
            old = leggi_json(ROOT/f"scienza-{via}-R1/confronto-1.json")["ingressi"]
            attuali = self.report["quinto"]["ingressi"]
            diff = [i for i,(a,b) in enumerate(zip(old,attuali,strict=True)) if a!=b]
            attesa = [self.prep["viste"][i]["pos"]-6 for i in self.pn.lotti[0]
                      if self.prep["viste"][i]["donatore"] and self.prep["ricetta"]["replay"]["dose"]]
            self.report["micro_diverse"] = diff
            esigi(diff==attesa,"primo lotto, microcoppie diverse "+str(diff))
        return result

    def gradienti(self,step):
        super().gradienti(step)
        esigi(len(self.norme)==len(self.stato.trainable),"gradiente mancante")

    def prenota(self,step):
        verifica_lr(self.stato,step)
        super().prenota(step)

    def riduci(self,step,rec):
        n = step+1
        st = self.stato
        verifica_lr(st,n)
        if "viste" in self.prep:
            rec["ingressi"] = self.ingressi
        if self.confronto:
            x = self.report.pop("apertura_gruppi")
            x.update(ids=rec["ids"],norme=rec["gradienti"])
            P.write_new_json(self.run/f"confronto-{n}.json",x)
            if self.gpu and self.fase=="R2":
                import calibrazione_job as J
                a = leggi_json(ROOT/f"scienza-{st.cfg['via']}-R1/confronto-{n}.json")
                J.comune(a,x,True)
                esigi(x["gruppi"]["siglip2"]["norme"][1]>0,"torre immobile")
        if self.misura:
            rec["dal_genitore"] = distanze(st,self.base)
            if self.fase=="R2":
                rec["torre_dal_bivio"] = rec["dal_genitore"]["siglip2"]
            for k in st.nomi:
                bf = [v for nome,v in rec["variazioni"].items()
                      if st.gruppi[nome]==k and st.master.lavoro[nome].dtype==torch.bfloat16]
                rec["gruppi"][k]["bf16"] = dict(visibili=sum(v[5] for v in bf),persi=sum(v[4] for v in bf))
        for k in ("lr_tensori","gradienti","variazioni"):
            del rec[k]
        if not self.confronto:
            self.ordinari.append(rec["parete"])
        if len(self.ordinari) in (4,32,128) and self.gpu:
            residuo = (self.end-n)*sum(self.ordinari)/len(self.ordinari)
            print("proiezione passi residui cella (s)",n,residuo,rec["memoria"],flush=True)
            esigi(residuo<7200,"durata cella oltre allocazione")
        if "viste" in self.prep and self.gpu and n in (16,64,256,512,1024,1536,1984):
            rimane = int(os.environ["RI_FINE"])-time.time()
            residuo = (self.end-n)*sum(self.ordinari)/len(self.ordinari)
            margine = sum(145 for k in st.cfg["salvataggi"] if k>=n)+300
            rec["previsione"] = dict(residuo=residuo,margine=margine,disponibile=rimane)
            print("previsione",n,rec["previsione"],flush=True)
            esigi(residuo+margine<rimane,"proiezione fuori tetto")

    def confine(self,n,h):
        self.report.setdefault("checkpoint_scientifici",{})[str(n)] = dict(
            manifesto=h,secondi=self.report["secondi_checkpoint"],memoria=self.report["picco_io"])
        if self.gpu:
            self.spesa.verifica()
            CT.dimensione(self.run.parent,limite=142 if "viste" in self.prep else 244)
        if n>self.fork:
            ce(self,n)
        if n<self.end:
            self.report["tentativo"] = R.inizia(self.run,self.report["job"],self.fase,n,h,self.end)
