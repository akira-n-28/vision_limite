"""Riscontro 33553 su soli prefissi tecnici. Nessun aggiornamento o generazione libera."""
from contextlib import contextmanager
import torch

import memoria_cpu as A
import memoria_gpu as G
from memoria_gpu import P, T, caricamento, esigi, generation, processing, tensore, confronto


def flusso(proc, lotti):
    # Ordine della riserva già fissato. I medesimi ID per i tre percorsi.
    testo = "\n".join(x["domanda"]+"\n"+x["compatta"] for x in lotti[0]["righe"])
    ids = proc.tokenizer(testo, add_special_tokens=False)["input_ids"]
    esigi(len(ids)>16 and not set(ids).intersection((processing.IMAGE_PAD_ID,
          processing.VISION_START_ID,processing.VISION_END_ID)), "testo della riserva")
    return ids


def completa(ids, width, sequenza):
    n = width-ids.size(1)
    esigi(n>=0 and len(sequenza)>0, "prefisso")
    extra = ids.new_tensor(sequenza).repeat((n+16+len(sequenza)-1)//len(sequenza))
    return torch.cat([ids,extra[None,:n]],1),extra[None,n:n+16]


@contextmanager
def ingresso_nativo(lm, features, delimitatori):
    """Decoder separato. Inserimento per intervallo, senza hook sui blocchi."""
    def posizione(ids):
        i = (ids[0]==processing.VISION_START_ID).nonzero().item()
        j = (ids[0]==processing.VISION_END_ID).nonzero().item()
        esigi(len(ids)==1 and j-i-1==len(features) and
              (ids[0,i+1:j]==processing.IMAGE_PAD_ID).all(),"intervallo del banco")
        return i,j

    def ingresso(module,args,out):
        if out.size(1)==1:
            return out
        i,j = posizione(args[0])
        x = out.clone()
        x[0,i] = delimitatori[0].to(out)
        x[0,j] = delimitatori[1].to(out)
        x[0,i+1:j] = features.to(out)
        return x

    def valori(module,args,out):
        if out.size(1)==1:
            return out
        i,j = posizione(args[0])
        x = out.clone()
        x[0,i+1:j] = 0
        return x

    with lm.model.embed_tokens.register_forward_hook(ingresso), \
         lm.model.value_embeds.register_forward_hook(valori):
        yield


@torch.no_grad()
def traccia(lm, b, text, seq, cont, vl=None):
    """Stessi 16 passi forzati, con confronto aggiuntivo dei primi 15."""
    ids = b["input_ids"]
    n = int((ids==processing.IMAGE_PAD_ID).sum())
    width = text+n+2*bool(n)
    prefix,tail = completa(ids,width,seq)
    esigi(width+16<=lm.config.max_position_embeddings,"contesto")
    def run(batch,cache):
        if vl is None:
            v = lm.model(**batch,use_cache=cache)
            return v.last_hidden_state,v.past_key_values
        v = vl(**batch,use_cache=cache)
        return v.hidden_states,v.past_key_values

    def logit(h):
        return lm._softcapped_logits(h[:,-1:]).float()

    cont.prenota(decode=16,prefill=2)
    batch = dict(b) if vl is not None else {}
    h,past = run(dict(batch,input_ids=prefix,attention_mask=torch.ones_like(prefix)),True)
    y0 = logit(h)
    values = []
    for token in tail.split(1,dim=1):
        y,past = run(dict(input_ids=token,past_key_values=past),True)
        values.append(logit(y))
    full = torch.cat([prefix,tail],1)
    z,_ = run(dict(batch,input_ids=full,attention_mask=torch.ones_like(full)),False)
    pairs = [confronto(logit(z[:,:width+i+1]),v) for i,v in enumerate(values)]
    return dict(testo=text,totale=width,prefisso=tensore(prefix),coda=tensore(tail),
                prefill=confronto(logit(z[:,:width]),y0),passi=pairs,
                prima_divergenza=next((i+1 for i,c in enumerate(pairs) if c["divergenza"]),None))


def identici(r,s):
    return r==s and len(r["passi"])==16


@torch.no_grad()
def verifica(root,out,prep,cpu):
    esigi(torch.cuda.device_count()==1 and "H100 NVL" in torch.cuda.get_device_name(),"H100 NVL")
    A.sorgenti(root)
    crit = A.leggi_json(cpu/"criteri.json")
    lotti = A.lotti_tecnici(root)
    A.guardie(lotti,crit["origine"]["tecnici"],A.leggi(root/"33487/metadati.jsonl")[0])
    path = prep/"c3-compatta.json"
    esigi(P.file_entry(path)==crit["bozze"]["c3-compatta"],"bozza")
    ric,cfg,_ = T.carica_ricetta(path)
    m,proc,_ = T.modello_reale(cfg,"cuda",adapter=A.ricetta.percorsi(ric)["adapter_iniziale"])
    m.eval()
    ref = caricamento.carica_violetto("cuda")
    ref.requires_grad_(False)
    original = G.impronta(m),G.congelate(m)
    esigi(original[1][0]==A.C.impronta(T.impronta(ref)),"decoder diverso")
    a,plain = G.prompt(root,proc,lotti)
    b = G.cuda(generation.left_pad(a[:1]))
    p = G.cuda(generation.left_pad([plain]))
    cont = G.Contatori(out)
    results = {}
    with T.prodotti_in_valutazione(m,cfg):
        features = m.encode_images(b["pixel_values"],b["pixel_attention_mask"],b["spatial_shapes"])
        for name,seq in (("costante",[777]),("riserva",flusso(proc,lotti))):
            rows = []
            for n in (128,1024,3072):
                native = traccia(ref,p,n,seq,cont)
                with ingresso_nativo(ref,features,m.vision_token_embeds):
                    same = traccia(ref,b,n,seq,cont)
                actual = traccia(m.language_model,b,n,seq,cont,m)
                esigi(same["coda"]==native["coda"],"coda diversa")
                rows.append(dict(nativo=native,appaiato=same,c3=actual,identico=identici(same,actual)))
                print(name,n,"RMS finali",*[x["passi"][-1]["rms"] for x in (native,same,actual)],
                      "identico",identici(same,actual),flush=True)
            P.write_new_json(out/(name+".json"),rows)
            tol = crit["cache"]
            z = {k:max(r[k]["passi"][-1]["rms"] for r in rows) for k in ("nativo","appaiato","c3")}
            results[name] = dict(rms=z,nativo=z["nativo"]<=tol["nativo"],
                appaiato=z["appaiato"]<=tol["nativo"],originario=z["c3"]<=z["nativo"]+tol["extra"],
                identico=all(r["identico"] for r in rows),sha_sequenza=A.C.impronta(seq))
    m.remove_hooks()
    esigi(original==(G.impronta(m),G.congelate(m)) and original[1][0]==A.C.impronta(T.impronta(ref)),"mutazione")
    esigi(cont.passi==0 and cont.decode==288,"conteggio")
    P.write_new_json(out/"riscontro.json",results)
    A.sorgenti(root)
    esigi(all(x["identico"] for x in results.values()),"scarto non riprodotto dal decoder nativo")


@torch.no_grad()
def percorsi(lm, b, text, seq, punti, cont, storico, vl=None):
    """P prefisso esatto, L lungo, C incrementale. La testa vede sempre una sola query."""
    from sonda_cache import Osservatore, localizza
    ids = b["input_ids"]
    n = int((ids == processing.IMAGE_PAD_ID).sum())
    width = text+n+2*bool(n)
    prefix,tail = completa(ids,width,seq)
    esigi(width+16 <= lm.config.max_position_embeddings and lm.head_precision_mode == "oracle_exact"
          and lm.config._attn_implementation == "sdpa", "contesto o decoder")
    esigi((text,width,tensore(prefix),tensore(tail)) == tuple(storico[k] for k in
          ("testo","totale","prefisso","coda")), "traccia prefisso/coda")
    osserva = Osservatore(lm)

    def run(batch,cache):
        if vl is None:
            v = lm.model(**batch,use_cache=cache)
            return v.last_hidden_state,v.past_key_values
        v = vl(**batch,use_cache=cache)
        return v.hidden_states,v.past_key_values

    def logit(h):
        return lm._softcapped_logits(h[:,-1:]).float()

    def batch(x):
        return dict(b if vl is not None else {}, input_ids=x, attention_mask=torch.ones_like(x))

    def q(t):
        return width-1+t

    full = torch.cat((prefix,tail),1)
    cont.prenota(pieni=1)
    h,_,lungo = osserva.misura("L",run,batch(full),False,[q(t) for t in punti])
    L = [logit(h[:,:width+t]) for t in range(17)]
    # Replica identica senza sonde prima della sostituzione. Anche le posizioni
    # intermedie sono confrontate con la traccia autenticata senza sonde.
    cont.prenota(pieni=1,repliche=1)
    replica = logit(run(batch(full),False)[0][:,:width])
    esigi(torch.equal(replica,L[0]), "replica L")
    futuro = ids.new_tensor([list(range(901,917))])
    esigi((futuro != tail).all(), "suffisso alternativo")
    cont.prenota(pieni=1)
    h,_,alt = osserva.misura("futuro",run,batch(torch.cat((prefix,futuro),1)),False,[q(0)])
    z = logit(h[:,:width])
    causalita = dict(replica=confronto(L[0],replica), alternativa=confronto(L[0],z),
                     id=futuro[0].tolist(), stati=localizza(lungo[q(0)],alt[q(0)],(width,q(0))))
    if not torch.equal(z,L[0]):
        cont.prenota(pieni=1,repliche=1)
        z2 = logit(run(batch(torch.cat((prefix,futuro),1)),False)[0][:,:width])
        causalita["replica_alternativa"] = confronto(z,z2)
    del alt
    cont.prenota(prefill=1,decode=16)
    C, confronti, dettagli = [], [], []
    for t in range(17):
        step = dict(input_ids=tail[:,t-1:t],past_key_values=past) if t else batch(prefix)
        h,past,c = osserva.misura("C",run,step,True,[q(t)],t in punti)
        C.append(logit(h))
        lc = confronto(L[t],C[t])
        confronti.append(lc)
        if t not in punti:
            continue
        if t == 16:
            p,plog = lungo,L[t]
        else:
            cont.prenota(pieni=1)
            hp,_,p = osserva.misura("P",run,batch(full[:,:width+t]),False,[q(t)])
            plog = logit(hp)
            cont.prenota(pieni=1,repliche=1)
            esigi(torch.equal(plog,logit(run(batch(full[:,:width+t]),False)[0])), "sonde P")
        d = dict(t=t, q=q(t), PL=confronto(plog,L[t]), PC=confronto(plog,C[t]), LC=lc.copy())
        for k,a,b2 in (("PL",p,lungo),("PC",p,c),("LC",lungo,c)):
            d[k]["stati"] = localizza(a[q(t)],b2[q(t)],(width,q(t)))
        dettagli.append(d)
    riferimento = [storico["prefill"],*storico["passi"]]
    esigi(confronti == riferimento, "logit L/C o sonde contro storico")
    return dict(prefisso=tensore(prefix), coda=tensore(tail), testo=text, totale=width,
                causalita=causalita, LC=confronti, punti=dettagli, indici=osserva.indici,
                max_intermedio=max(r["rms"] for r in confronti[1:16]),
                primo_top=next((i for i,r in enumerate(confronti) if r["divergenza"]),None))


@torch.no_grad()
def diagnosi(root, out, lotti, cont):
    import diagnosi_memoria as D
    from segnale_memoria import apertura
    ref = caricamento.carica_violetto("cuda")
    ref.requires_grad_(False)
    originale = A.C.impronta(T.impronta(ref))
    esigi(originale == A.leggi_json(root/"33567/modello.json")["basi"][0],"decoder")
    ris = A.leggi_json(root/"33564/riscontro.json")
    tol = A.leggi_json(root/"33552/criteri.json")["cache"]
    esigi((tol["nativo"],tol["extra"]) == (.125,.0625), "criteri")
    const = A.leggi_json(root/"33564/costante.json")[1]
    riserva = A.leggi_json(root/"33564/riserva.json")[2]
    mem0 = A.leggi_json(root/"33567/riscontro-costante.json")["1024"]
    mem5 = A.leggi_json(root/"33567/traccia-aperta.json")["1024"]
    esigi(identici(mem0,const["nativo"]), "Memoria zero")
    tracce = {}

    def caso(nome, lm, batch, seq, punti, storia, vl=None):
        family = "riserva" if nome == "riserva" else "costante"
        esigi(A.C.impronta(seq) == ris[family]["sha_sequenza"], "flusso")
        r = percorsi(lm,batch,storia["testo"],seq,punti,cont,storia,vl)
        tracce[nome] = r["LC"]
        P.write_new_json(out/(nome+".json"),r)
        print(nome,r["totale"],r["LC"][-1]["rms"],r["primo_top"],flush=True)

    with D.iniziale(root,"memoria","compatta") as (m,proc,cfg):
        m.eval()
        ex, plain = G.prompt(root,proc,lotti)
        b = G.cuda(generation.left_pad(ex[:1]))
        p = G.cuda(generation.left_pad([plain]))
        punti = (0,1,2,16)
        with T.prodotti_in_valutazione(m,cfg):
            caso("testo",ref,p,[777],punti,const["nativo"])
            caso("memoria0",m.language_model,b,[777],punti,mem0,m)
            with apertura(m,.5):
                caso("memoria5",m.language_model,b,[777],punti,mem5,m)
    with D.iniziale(root,"c3","compatta") as (m,proc,cfg):
        m.eval()
        ex,_ = G.prompt(root,proc,lotti)
        b = G.cuda(generation.left_pad(ex[:1]))
        with T.prodotti_in_valutazione(m,cfg):
            cont.prenota(encoder=1)
            features = m.encode_images(b["pixel_values"],b["pixel_attention_mask"],b["spatial_shapes"])
            with ingresso_nativo(ref,features,m.vision_token_embeds):
                caso("appaiato",ref,b,[777],(0,1,3,16),const["appaiato"])
                caso("riserva",ref,b,flusso(proc,lotti),(0,16),riserva["appaiato"])
            caso("c3",m.language_model,b,[777],(0,1,3,16),const["c3"],m)
    esigi(tracce["appaiato"] == tracce["c3"] and tracce["testo"] == tracce["memoria0"]
          and cont.n["decode"] == 96 and A.C.impronta(T.impronta(ref)) == originale, "chiusura")
    P.write_new_json(out/"criterio.json",dict(limiti=tol, storico=ris,
                     memoria=A.leggi_json(root/"33567/identita.json")["criterio"]))
