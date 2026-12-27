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
