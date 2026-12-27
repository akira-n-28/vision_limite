"""Solo H100, senza CLI. Estremi senza ottimizzatore e copie tecniche isolate."""
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random
import resource
import time

import numpy as np
import torch
from safetensors.torch import load_file

import algebra_grafico as pilota
import memoria_cpu as A
from memoria_cpu import T, C, P, F, D, autorizza, esigi, dati, ricetta, leggi_json
from limite_vl import generation, processing, train_utils, caricamento


def ora():
    torch.cuda.synchronize()
    return time.perf_counter()


def memoria():
    return dict(allocato=torch.cuda.max_memory_allocated(),riservato=torch.cuda.max_memory_reserved(),
                libero=torch.cuda.mem_get_info()[0],rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def tensore(x):
    return hashlib.sha256(x.detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def impronta(m):
    return C.impronta({n:tensore(w) for n,w in m.adapter_state_dict().items()})


def parametri(m):
    m.set_trainable("f1")
    params = [(n,p) for n,p in m.named_parameters() if p.requires_grad]
    esigi(set(dict(params))==m.adapter_parameter_names() and all(p.dtype==torch.float32 for _,p in params),
          "trainable")
    return params


def inventario(m):
    def conto(pairs):
        unico = {id(p):p for n,p in pairs}
        return dict(parametri=sum(p.numel() for p in unico.values()),tensori=len(unico),
                    byte=sum(p.numel()*p.element_size() for p in unico.values()),
                    tipi=sorted({str(p.dtype) for p in unico.values()}))
    vision = list(m.vision.named_parameters())
    return dict(violetto=conto(m.language_model.named_parameters()),torre=conto(vision),
                usata=conto((n,p) for n,p in vision if not n.startswith(("encoder.layers.25.","encoder.layers.26."))),
                adapter=conto(parametri(m)),forme={n:list(p.shape) for n,p in m.named_parameters()})


def cuda(batch):
    return {k:x.cuda() for k,x in batch.items()}


def prompt(root,proc,lotti):
    x = lotti[0]["righe"][0]
    def image(r):
        raw = (root/"33489/png"/(r["sha256"]+".png")).read_bytes()
        esigi(dati.sha256_bytes(raw)==r["sha256"],"PNG tecnico")
        return raw
    candidates = [r for l in (lotti[0],lotti[8]) for r in l["righe"]]
    for r in candidates:
        for alt in candidates:
            if r["sha256"]!=alt["sha256"] and dati.immagine(image(r)).size==dati.immagine(image(alt)).size:
                pair = [dati.esempio(proc,image(q),x["domanda"],None,A.CONTRATTO) for q in (r,alt)]
                return pair,proc.encode([dict(role="user",content=x["domanda"])],[],
                                        add_generation_prompt=True,prefill=dati.CONTRATTI[A.CONTRATTO])
    raise ValueError("nessuna coppia appaiata")


def logits(m,b):
    return m.logits(m(**b).hidden_states[:,-1:]).float()


def confronto(x,y):
    a,b = x.flatten().topk(2),y.flatten().topk(2)
    d = (x.float()-y.float()).abs()
    esigi(torch.isfinite(d).all(),"logit non finiti")
    return dict(rms=d.square().mean().sqrt().item(),massimo=d.max().item(),
                top=[t.indices.tolist() for t in (a,b)],logit=[t.values.tolist() for t in (a,b)],
                margini=[float(-t.values.diff()) for t in (a,b)],
                divergenza=bool(a.indices[0]!=b.indices[0]),sha=[tensore(x),tensore(y)])


class Contatori:
    def __init__(self,out):
        self.passi = self.decode = self.prefill = 0
        self.out = out

    def prenota(self, passi=0, decode=0, prefill=0):
        self.passi += passi
        self.decode += decode
        self.prefill += prefill
        esigi(self.passi<=64 and self.decode<=512 and decode<=32,"limiti tecnici per job")
        P.replace_json(self.out/"contatori.json",dict(passi=self.passi,decode_massimo=self.decode,
                                                     prefill=self.prefill))


@torch.no_grad()
def cache(m,ex,cont,plain=False):
    """16 token imposti per chiamata, inclusa la proiezione finale a ogni passo."""
    b = cuda(generation.left_pad([ex]))
    ids = b["input_ids"]
    vis = int((ids==processing.IMAGE_PAD_ID).sum())
    if plain:
        b = {}
    out = []
    token = ids.new_tensor([[777]])
    for n in (128,1024,3072):
        width = n+(0 if plain else vis+2*bool(vis))
        esigi(ids.size(1)<=width and width+16<=m.language_model.config.max_position_embeddings,"contesto")
        prefix = torch.cat([ids,token.expand(1,width-ids.size(1))],1)
        for rep in range(2):
            cont.prenota(decode=16,prefill=2)
            b.update(input_ids=prefix,attention_mask=torch.ones_like(prefix))
            t = ora()
            y = m(**b,use_cache=True)
            past = y.past_key_values
            initial = m.logits(y.hidden_states[:,-1:])
            t1 = ora()
            bank = getattr(past,"_limite_bank",None)
            kv = None if bank is None else {s:[str(k.dtype),list(k.shape),k.element_size()*k.numel()*2]
                                            for s,(k,v) in bank.kv.items()}
            for j in range(16):
                y = m(input_ids=token,past_key_values=past,use_cache=True)
                past = y.past_key_values
                last = m.logits(y.hidden_states[:,-1:]).float()
            t2 = ora()
            full = torch.cat([prefix,token.expand(1,16)],1)
            ref = logits(m,dict(b,input_ids=full,attention_mask=torch.ones_like(full)))
            out.append(dict(testo=n,totale=width,rep=rep,kv=kv,prefill=t1-t,decode=(t2-t1)/16,
                            iniziale=tensore(initial),confronto=confronto(ref,last)))
    return out


def valuta_cache(tol, nativo, candidato, controllo):
    """I limiti non cambiano. Un controllo appaiato fuori soglia non è un via libera."""
    limite = max(x["confronto"]["rms"] for x in nativo)
    rms = max(x["confronto"]["rms"] for x in candidato)
    esigi(limite<=tol["nativo"],"controllo testuale fuori soglia")
    stato = dict(testo=limite,candidato=rms,soglia=limite+tol["extra"],
                 criterio_originario=rms<=limite+tol["extra"])
    if controllo is not None:
        # Solo prefissi senza lettori. Bare Violetto ha ricevuto gli stessi
        # embedding con un percorso indipendente nel riscontro autenticato.
        for z in candidato:
            x = controllo[z["testo"]]
            esigi(z["totale"]==x["totale"] and z["confronto"]==x["passi"][-1]
                  and z["iniziale"]==x["prefill"]["sha"][1],"scarto dal nativo appaiato")
        massimo = max(x["passi"][-1]["rms"] for x in controllo.values())
        stato["nativo_appaiato"] = massimo
        if massimo>tol["nativo"]:
            return dict(stato,esito="inconcludente",identita_appaiata=True)
    esigi(stato["criterio_originario"],"cache candidato")
    return dict(stato,esito="conforme")


@torch.no_grad()
def riscontro_cache(m,proc,b,lotti,cont,out):
    """Tutti i 16 logit incrementali e completi devono riprodurre il controllo senza lettori."""
    import memoria_cache as K
    folder = out.parent/A.CACHE_JOB
    guard = leggi_json(folder/"riscontro.json")
    for name,seq in (("costante",[777]),("riserva",K.flusso(proc,lotti))):
        esigi(guard[name]["sha_sequenza"]==C.impronta(seq) and guard[name]["identico"],"riscontro")
        rows = leggi_json(folder/(name+".json"))
        expected = {r["nativo" if m.sites else "appaiato"]["testo"]:
                    r["nativo" if m.sites else "appaiato"] for r in rows}
        if name=="costante":
            matching = expected
        actual = {n:K.traccia(m.language_model,b,n,seq,cont,m) for n in (128,1024,3072)}
        P.write_new_json(out/("riscontro-"+name+".json"),actual)
        esigi(all(K.identici(actual[n],expected[n]) for n in actual),"cache diversa dal decoder appaiato")
    return matching if not m.sites else None


@torch.no_grad()
def identita(m,proc,cfg,via,prep,examples,plain,cont,criteri,out,lotti):
    m.eval()
    b,alt = [cuda(generation.left_pad([x])) for x in examples]
    res = {}
    with T.prodotti_in_valutazione(m,cfg) as visti:
        cont.prenota(prefill=2)
        h = m(**b).hidden_states
        if not m.sites:
            altro = "diretto" if via=="c3" else "c3"
            ric,other,_ = T.carica_ricetta(prep/(altro+"-compatta.json"))
            ref,_,_ = caricamento.costruisci(other,"cuda",ricetta.percorsi(ric)["adapter_iniziale"])
            ref.eval()
            h0 = ref(**b).hidden_states
            ref.remove_hooks()
            del ref
        else:
            h0 = m.language_model.model(input_ids=b["input_ids"],attention_mask=b["attention_mask"],
                                        use_cache=False).last_hidden_state
            res["zero"] = confronto(m.logits(h[:,-1:]),m.logits(h0[:,-1:]))
        esigi(torch.equal(h,h0),"identità iniziale")
        res["identita"] = tensore(h)
        res["logit"] = confronto(m.logits(h[:,-1:]),m.logits(h0[:,-1:]))
        matching = riscontro_cache(m,proc,b,lotti,cont,out)
        base = cache(m,plain,cont,True)
        res["nativo"] = base
        tol = criteri["cache"]
        limit = max(z["confronto"]["rms"] for z in base)
        if limit>tol["nativo"]:
            P.write_new_json(out/"nativo-inconcludente.json",base)
            raise ValueError("controllo cache nativo inconcludente")
        if m.sites:
            for r in m.readers.values():
                r.alpha.fill_(.5)
            cont.prenota(prefill=2)
            res["cambio"] = confronto(logits(m,b),logits(m,alt))
            esigi(res["cambio"]["massimo"]>0,"cambio PNG")
            import memoria_cache as K
            opened = {n:K.traccia(m.language_model,b,n,[777],cont,m) for n in (128,1024,3072)}
            P.write_new_json(out/"traccia-aperta.json",opened)
        res["decode"] = cache(m,examples[0],cont)
        P.write_new_json(out/"confronti.json",res)
        if m.sites:
            esigi(all(z["confronto"]==opened[z["testo"]]["passi"][-1]
                      for z in res["decode"]),"ripetibilità cache aperta")
        res["criterio"] = valuta_cache(tol,base,res["decode"],matching)
        print("criterio cache",res["criterio"],flush=True)
        cont.prenota(decode=4,prefill=1)
        g = generation.generate_batch(m,proc.tokenizer,[examples[0]],4)[0]
        cont.prenota(decode=4,prefill=1)
        y = pilota.genera(m,b,True,4,proc.tokenizer)
        esigi(g["text"]==y["testo"] and g["eos"]==y["eos"],"generazione tecnica")
        res["generazione"] = [g,y]
        print("decode generazione",y["passi"],"uscita",y["arresto"],flush=True)
        for r in m.readers.values():
            r.alpha.zero_()
        res["prodotti"] = visti
    m.train()
    m.vision.eval()
    esigi(m.projector_matmul=="bf16" and set(visti)=={"fp32"},"ripristino")
    P.write_new_json(out/"identita.json",res)


@contextmanager
def sonda(m,record):
    raw = {}
    def osserva(site,r,args,out):
        h,kv,mask = args
        valid = mask.any(-1,keepdim=True)
        a = r.alpha.detach()
        with torch.no_grad():
            x = h.float()*valid
            residual = raw[site].float()*a.tanh()*valid
            if A.memoria.scala_rms(r):
                residual = residual * x.square().mean(-1,keepdim=True).sqrt()
            esigi(torch.equal(out, torch.where(valid, (h.float()+residual).to(h.dtype), h)),
                  "residuo osservato")
            record[site] = {"alpha":float(a),"tanh":float(a.tanh()),"kv":str(kv[0].dtype),
                            "stato":str(h.dtype),"rms_relativo":float(residual.norm()/x.norm()),
                            "cambiati":float(((out!=h)&valid).sum()/(valid.sum()*h.size(-1)))}
    with ExitStack() as stack:
        for site,r in m.readers.items():
            stack.enter_context(r.o.register_forward_hook(lambda mod,args,o,s=site:raw.update({s:o.detach()})))
            stack.enter_context(r.register_forward_hook(lambda r,args,o,s=site:osserva(s,r,args,o)))
        yield


def congelate(m):
    return [C.impronta(T.impronta(module)) for module in (m.language_model,m.vision)]


def stato(m,opt,sched):
    return dict(adapter=deepcopy(m.adapter_state_dict()),opt=deepcopy(opt.state_dict()),
                sched=deepcopy(sched.state_dict()),cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),
                python=random.getstate(),numpy=np.random.get_state())


def digest(data):
    def normal(x):
        if isinstance(x,torch.Tensor):
            return [str(x.dtype),list(x.shape),tensore(x)]
        if isinstance(x,np.ndarray):
            return x.tolist()
        if isinstance(x,(tuple,list)):
            return list(map(normal,x))
        if isinstance(x,dict):
            return {str(k):normal(v) for k,v in x.items()}
        return x
    return C.impronta(normal(data))


def ripristina(m,opt,sched,snap):
    m.load_adapter_state(snap["adapter"])
    opt.load_state_dict(deepcopy(snap["opt"]))
    sched.load_state_dict(deepcopy(snap["sched"]))
    torch.set_rng_state(snap["cpu"])
    torch.cuda.set_rng_state(snap["gpu"])
    random.setstate(snap["python"])
    np.random.set_state(snap["numpy"])
    esigi(digest(stato(m,opt,sched))==digest(snap),"ripristino e RNG")


def dettagli(params,before,grad,groups):
    weights = [x.norm() for x in before]
    moves = [(p.detach()-b).norm() for (_,p),b in zip(params,before)]
    out = {}
    k = len(weights)
    values = torch.stack(weights+moves+grad).tolist()
    for i,(name,_) in enumerate(params):
        w,d,g = values[i],values[k+i],values[2*k+i]
        out[name] = dict(peso=w,delta=d,relativo=d/w if w else None,grad=g,solo_momento=g==0 and d>0)
    for group in set(groups.values()):
        rows = [out[n] for n,g in groups.items() if g==group]
        v = {field:math.sqrt(sum(r[field]**2 for r in rows)) for field in ("peso","grad","delta")}
        out[group] = dict(v,relativo=v["delta"]/v["peso"] if v["peso"] else None)
    return out


def finiti(opt,params):
    ts = [p.detach() for _,p in params]
    for optimizer in opt.ottimizzatori.values():
        for state in optimizer.state.values():
            ts.extend(x for x in state.values() if torch.is_tensor(x))
    gpu = [torch.isfinite(t).all() for t in ts if t.is_cuda]
    esigi(all(t.dtype==torch.float32 for t in ts) and
          (not gpu or torch.stack(gpu).all()) and
          all(torch.isfinite(t).all() for t in ts if not t.is_cuda),"stati degli ottimizzatori")


def backward(m,b):
    visti = {}
    loss = T.forward_backward(m,b,train_utils.chunked_ce,"bf16",visti,"calibrazione")
    esigi(visti=={"bf16":2+2*len(m.aux)+4*len(m.readers)},"prodotti reali")
    esigi(all(p.grad is None for p in (*m.vision.parameters(),*m.language_model.parameters())),"gradiente basi")
    return loss


def estremi(root,prep,cpu,m,proc,via,crit):
    """Solo questa funzione apre le scene del piano. Nessun optimizer o decode."""
    out = []
    orig = impronta(m)
    js = crit["estremi"]["scelti"]
    esigi(len(set(js))==len(js)<=12,"estremi")
    for sup in A.SUP:
        nome = via+"-"+sup
        r = ricetta.carica(prep/(nome+".json"))
        corpus = ricetta.percorsi(r)["corpus"]
        scenes,_ = F.scene_selezione(corpus/"selezione.jsonl")
        pn = A.piano.costruisci(scenes,20261225,1,8)
        esigi(pn.identita()["sha256_piano_tsv"]==D.PIANO,"piano")
        byid = {r["scena"]:r for r in scenes}
        png = dati.carica_png(corpus/D.TAR,scenes)
        prof = A.leggi(cpu/(nome+".jsonl"))
        for j in js:
            info = prof[j]
            if sup==A.SUP[1] and info["tipo"] not in ("figura","premesse"):
                continue
            m.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            t = ora()
            examples = [dati.esempio(proc,png[n],byid[n]["domanda"],byid[n]["risposta"],A.CONTRATTO)
                        for n in pn.lotti[j]]
            b = cuda(T.collate(examples))
            esigi(train_utils.token_supervisionati(b["labels"])==info["denominatore"]
                  and b["input_ids"].size(1)==info["larghezza"],"forma CPU")
            t1 = ora()
            backward(m,b)
            t2 = ora()
            esigi(all(p.grad is not None and torch.isfinite(p.grad).all()
                      for p in m.parameters() if p.requires_grad),"estremo")
            m.zero_grad(set_to_none=True)
            esigi(impronta(m)==orig,"estremo ha modificato i pesi")
            out.append(dict(nome=nome,indice=j,forma=info,dati=t1-t,fb=t2-t1,**memoria()))
            del b
        del png
    return out


def forma_sintetica():
    # Due massimi esclusi di Memoria Compatta: larghezza 290 e 714705 accessi.
    # Stress dichiarato, tutte le 400 celle valide in ciascuna delle otto righe.
    rng = np.random.default_rng(20261225)
    items = []
    for _ in range(8):
        ids = rng.integers(10,10000,size=290,dtype=np.int32)
        ids[-1] = processing.EOS_ID
        labels = ids.copy()
        labels[:90] = processing.IGNORE
        p = rng.integers(0,256,size=(1600,768),dtype=np.uint8)
        items.append(processing.Example(ids,labels,[p],[(40,40)],source="sintetico",memory_start=3))
    return T.collate(items)


def stress_sintetico(m,out):
    esigi(m.sites,"solo Memoria")
    orig = impronta(m)
    m.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    b = cuda(forma_sintetica())
    t = ora()
    backward(m,b)
    fb = ora()-t
    esigi(all(p.grad is not None and torch.isfinite(p.grad).all()
              for p in m.parameters() if p.requires_grad),"stress sintetico")
    m.zero_grad(set_to_none=True)
    esigi(impronta(m)==orig,"stress ha modificato i pesi")
    P.write_new_json(out/"stress-sintetico.json",dict(sintetico=True,update=False,
        larghezza=290,patch=1600,accessi_per_sito=8*287*400,rettangolo_per_sito=8*290*400,
        label=train_utils.token_supervisionati(b["labels"]),fb=fb,**memoria()))


def copia(root,out,m,proc,cfg,sup,lotti,permit,cont,examples):
    params = parametri(m)
    ps = [p for _,p in params]
    opt,sched,groups = T.costruisci_ottimizzatore(cfg,params,8192,"cuda")
    eff = T.gruppi_effettivi(opt,params,groups)
    esigi(eff["una_volta"] and not any(eff["weight_decay_per_tensore"].values()),"decay")
    record = dict(gruppi=eff,precisione=caricamento.precisione_effettiva(m))
    peaks = {"normuon":.006,"adamw":.0005}
    records = []
    def step(j,ramo,update=True):
        l = lotti[j]
        autorizza(l,j,permit)
        opt.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        detail = j in (0,1,7,15,16,23)
        t = ora()
        batch = cuda(A.tecnico_cpu(root,proc,l,sup))
        labels = train_utils.token_supervisionati(batch["labels"])
        esigi(labels>0 and batch["input_ids"].size(0)==8,"batch tecnico")
        t1 = ora()
        lettori = {}
        with sonda(m,lettori) if detail else ExitStack():
            loss = backward(m,batch)
        t2 = ora()
        esigi(all(p.grad is not None for p in ps),"gradiente assente")
        grads = [p.grad.norm() for p in ps] if detail else []
        before = [p.detach().clone() for p in ps] if detail else []
        if ramo=="picco":
            for k,o in opt.ottimizzatori.items():
                for g in o.param_groups:
                    g["lr"] = peaks[k]
        factor = 1 if ramo=="picco" else T.lr_lambda(cfg,8192)(j)
        lr = T.lr_per_tensore(opt,params)
        if update:
            esigi(all(math.isclose(v,peaks[groups[n]]*factor) for n,v in lr.items()),"LR effettivo")
            cont.prenota(passi=1)
        t3 = ora()
        norm = torch.nn.utils.clip_grad_norm_(ps,cfg["grad_clip"],error_if_nonfinite=True)
        post = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in ps]))
        esigi(float(post)<=1.00001,"post clip")
        if update:
            opt.step()
            sched.step()
        t4 = ora()
        finiti(opt,params)
        diag = dettagli(params,before,grads,groups) if detail else {}
        if j==0 and update and m.sites:
            esigi(all(diag[n]["delta"]==0 and diag[n]["grad"]==0 for n,_ in params if not n.endswith("alpha")),
                  "cambiamento a gate nullo")
        if j==0 and update and m.aux:
            esigi(all(diag[n]["grad"]==0 for n,_ in params if n.startswith("aux_projectors.") and ".fc2." not in n),
                  "gradiente a monte in C3")
        s = dict(indice=j,ramo=ramo,update=update,lotto=permit[j],tipo=l["tipo"],serie=l["serie"],
                 larghezza=batch["input_ids"].size(1),patch=batch["pixel_values"].size(1),
                 ce=float(loss),label=labels,lr={groups[n]:v for n,v in lr.items()} if update else {},
                 pre=float(norm),post=float(post),fattore=min(1.,1/(float(norm)+1e-6)),
                 lettori=lettori,dettagli=diag,dati=t1-t,fb=t2-t1,update_s=t4-t3,sonde=t3-t2+ora()-t4,**memoria())
        records.append(s)
        print(sup,ramo,j,update,labels,s["ce"],s["pre"],flush=True)
        with (out/("passi-"+sup+".jsonl")).open("a") as f:
            f.write(json.dumps(s,allow_nan=False)+"\n")
        opt.zero_grad(set_to_none=True)

    for j in range(16):
        step(j,"avvio")
    t = ora()
    snap = stato(m,opt,sched)
    record["copia_ram"] = ora()-t
    record["bivio"] = digest(snap)
    # Stream tecnico senza config, adapter o percorso di ripresa del trainer.
    tmp = out/("tecnico-"+sup+".bin")
    t = ora()
    with tmp.open("xb") as f:
        torch.save({k:v for k,v in snap.items() if k not in ("numpy","python")},f)
    record["salvataggio"] = ora()-t
    t = ora()
    reload = torch.load(tmp,weights_only=True)
    record["ricarica"] = ora()-t
    esigi(digest(dict(reload,numpy=snap["numpy"],python=snap["python"]))==record["bivio"],"ricarica")
    del reload
    for ramo in ("rampa","picco"):
        if ramo=="picco":
            ripristina(m,opt,sched,snap)
        esigi(digest(stato(m,opt,sched))==record["bivio"],"biforcazione")
        for j in range(16,24):
            step(j,ramo)
        step(0,ramo,False)
        if m.sites:
            m.eval()
            with torch.no_grad(),T.prodotti_in_valutazione(m,cfg):
                cont.prenota(prefill=4)
                x,y = [cuda(generation.left_pad([e])) for e in examples]
                record[ramo] = confronto(logits(m,x),logits(m,y))
                ids = x["input_ids"]
                esigi(torch.equal(m(input_ids=ids).hidden_states,
                                  m.language_model.model(input_ids=ids,use_cache=False).last_hidden_state),"bypass")
            m.train()
            m.vision.eval()
    esigi(sum(s["update"] for s in records)==32 and digest(snap)==record["bivio"],"passi e isolamento")
    if m.sites:
        record["apertura"] = {}
        for site in m.readers:
            measured = [s for s in records if s["ramo"]!="picco" and s["lettori"]]
            record["apertura"][site] = dict(
                gate=any(s["lettori"][site]["alpha"]!=0 for s in measured),
                effetto=any(s["lettori"][site]["cambiati"]>0 for s in measured),
                **{k:any(s["dettagli"][f"readers.{site}.{k}.weight"]["grad"]>0 for s in measured) for k in "qkvo"})
    P.write_new_json(out/("esito-"+sup+".json"),record)


def calibra(root,out,prep,cpu,via):
    esigi(torch.cuda.device_count()==1 and "H100 NVL" in torch.cuda.get_device_name(),"H100 NVL")
    A.sorgenti(root)
    crit = leggi_json(cpu/"criteri.json")
    esigi(crit["origine"]==leggi_json(prep/"origine.json") and crit["passi"]==32,"congelamento")
    lotti = A.lotti_tecnici(root)
    permit = crit["origine"]["tecnici"]
    A.guardie(lotti,permit,A.leggi(root/"33487/metadati.jsonl")[0])
    if via=="memoria":
        # Riscontro esplicito sul backend assegnato, senza selezione dei kernel.
        gqa = {}
        for dtype in (torch.float32,torch.bfloat16):
            q,k,v = [torch.randn(1,h,n,128,dtype=dtype,device="cuda") for h,n in ((10,7),(2,9),(2,9))]
            mask = torch.arange(9,device="cuda")[None,:]<torch.arange(1,8,device="cuda")[:,None]
            fn = torch.nn.functional.scaled_dot_product_attention
            ref = fn(q,k.repeat_interleave(5,1),v.repeat_interleave(5,1),attn_mask=mask)
            val = fn(q,k,v,attn_mask=mask,enable_gqa=True)
            gqa[str(dtype)] = float((ref-val).abs().max())
            esigi(gqa[str(dtype)]<=(1e-5 if dtype==torch.float32 else .03125),"GQA")
        P.write_new_json(out/"gqa.json",gqa)
    cont = Contatori(out)
    def carica(sup):
        name = via+"-"+sup
        file = prep/(name+".json")
        esigi(P.file_entry(file)==crit["bozze"][name],"bozza")
        ric,cfg,_ = T.carica_ricetta(file)
        folder = ricetta.percorsi(ric)["adapter_iniziale"]
        T.verifica_inizializzazione(cfg,folder)
        return cfg,folder
    cfg,folder = carica("compatta")
    t = ora()
    m,proc,info = T.modello_reale(cfg,"cuda",adapter=folder)
    info["caricamento"] = ora()-t
    info["contesto"] = m.language_model.config.max_position_embeddings
    parametri(m)
    info["inventario"] = inventario(m)
    esigi(info["inventario"]["adapter"]["parametri"]==A.CONTEGGI[via][0],"numero parametri")
    original = load_file(str(folder/"vl_adapter.safetensors"))
    first = impronta(m)
    esigi(first==C.impronta({n:tensore(t) for n,t in original.items()}),"copia iniziale")
    info.update(adapter=first,basi=congelate(m),gpu=caricamento.gpu())
    P.write_new_json(out/"modello.json",info)
    examples,plain = prompt(root,proc,lotti)
    identita(m,proc,cfg,via,prep,examples,plain,cont,crit,out,lotti)
    if m.sites:
        m.eval()
        with torch.no_grad(), T.prodotti_in_valutazione(m,cfg):
            b = cuda(generation.left_pad([examples[0]]))
            cont.prenota(prefill=2)
            hz = m(**b).hidden_states
            m.remove_hooks()
            hn = m.language_model.model(input_ids=b["input_ids"],attention_mask=b["attention_mask"],
                                        use_cache=False).last_hidden_state
            esigi(torch.equal(hn,hz),"nativo senza hook")
            print("identità senza hook",tensore(hn),flush=True)
        del m
        m,proc,_ = T.modello_reale(cfg,"cuda",adapter=folder)
        parametri(m)
    m.train()
    m.vision.eval()
    esigi(first==impronta(m),"identità prima degli estremi")
    P.write_new_json(out/"estremi.json",estremi(root,prep,cpu,m,proc,via,crit))
    if m.sites:
        stress_sintetico(m,out)
    for sup in A.ORDINE[via]:
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        cfg,src = carica(sup)
        esigi(src==folder,"stesso iniziale")
        m.load_adapter_state(original)
        esigi(first==impronta(m) and not any(v.is_cuda for v in original.values()),"copia")
        copia(root,out,m,proc,cfg,sup,lotti,permit,cont,examples)
        esigi(congelate(m)==info["basi"],"basi")
    esigi(cont.passi==64,"coppia")
    m.remove_hooks()
    A.sorgenti(root)
