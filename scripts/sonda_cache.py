"""Osserva il decoder reale soltanto nel comando diagnostico, senza sostituire i calcoli."""
from contextlib import contextmanager, ExitStack
import sys
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache

from memoria_gpu import esigi, tensore


def intervallo(q, globale):
    return (0 if globale else max(0, q-1024)), q


def chiavi(q, globale, offset, offerte, maschera, causale, device):
    """Indipendente dalla finestra serializzata e dai metodi della cache."""
    a,b = intervallo(q, globale)
    k = torch.arange(offset,offset+offerte,device=device)
    if maschera is None:
        consentite = k <= q if causale else torch.ones_like(k,dtype=torch.bool)
    else:
        esigi(not causale and maschera.dtype == torch.bool and maschera.shape[-1] == offerte, "maschera")
        consentite = maschera.reshape(-1,offerte)
    esigi(offset <= a and offset+offerte > b and ((consentite == ((k >= a) & (k <= b))).all()),
          f"chiavi q={q}, attese {a}..{b}")
    return a,b


class Osservatore:
    """I dati temporanei restano sulla GPU. Si esportano solo differenze e intervalli."""
    def __init__(self, lm):
        self.lm = lm
        self.indici = []
        self.precedenti = {}
        self.att = None

    def posizione(self, mod, args, out):
        pos = args[0]
        esigi(torch.equal(pos[0],torch.arange(self.offset,self.fine,device=pos.device)), "ID logici")
        self.pos = True

    def blocco(self, layer, args):
        att = layer.self_attn
        self.att = att
        self.rotazioni = 0
        self.sdpa_vista = False
        self.atteso = None
        self.cache = args[6] if args[7] else None
        esigi(att.window_span == (None if att.is_global else 1025), "finestra decoder")
        for q, record in self.dati.items():
            i = q-self.offset
            record.append(dict(ingresso=args[0][0,i].clone(), normalizzato=args[1][0,i].clone(),
                               base=args[9][0,i].clone()))

    def salva(self, nome, tensor):
        for q, record in self.dati.items():
            record[-1][nome] = tensor[0,q-self.offset].clone()

    def update(self, fn, cache, k, v, j, *args, **kw):
        esigi(j == self.att.layer_idx and cache is self.cache, "blocco cache")
        esigi(cache.get_seq_length(j) == self.offset, "lunghezza assoluta prima")
        result = fn(cache,k,v,j,*args,**kw)
        layer = cache.layers[j]
        size = self.fine if self.att.is_global else min(1024,self.fine)
        esigi(cache.get_seq_length(j) == self.fine, "lunghezza assoluta dopo")
        for n, nuovo, offerto, trattenuto in zip(("K","V"),(k,v),result,(layer.keys,layer.values)):
            prev = self.precedenti.get((j,n)) if self.offset else None
            esigi(torch.equal(offerto[:,:,-nuovo.size(2):],nuovo) and
                  (offerto.size(2) == nuovo.size(2) if prev is None else
                   torch.equal(offerto[:,:,:-nuovo.size(2)],prev)), "accodamento "+n)
            esigi(trattenuto.size(2) == size and torch.equal(trattenuto,offerto[:,:,-size:]), "buffer "+n)
            self.precedenti[j,n] = trattenuto.clone()
        self.atteso = result
        return result

    def sdpa(self, fn, query, key, value, *args, **kw):
        if self.att is None:  # torre o lettori
            return fn(query,key,value,*args,**kw)
        result = fn(query,key,value,*args,**kw)
        att = self.att
        esigi(not self.sdpa_vista and self.rotazioni == 2*att.applies_rope, "RoPE o SDPA")
        self.sdpa_vista = True
        mask = kw.get("attn_mask")
        causal = kw["is_causal"]
        offerte = key.size(2)
        decode = self.offset > 0
        esigi(query.size(2) == self.fine-self.offset and
              (not decode or (query.size(2) == 1 and mask is None and not causal and kw["enable_gqa"]
               and self.cache._limite_unpadded)), "decode SDPA")
        # HF può espandere le teste in presenza di una maschera. Confronta gli stessi gruppi.
        def comprimi(v):
            if v.size(1) == att.num_kv_heads:
                return v
            u = v[:,::att.num_kv_groups]
            esigi(torch.equal(u.repeat_interleave(att.num_kv_groups,1),v), "espansione GQA")
            return u
        k,v = comprimi(key),comprimi(value)
        if self.cache is not None:
            esigi(self.atteso is not None and all(torch.equal(x,y) for x,y in zip((k,v),self.atteso)),
                  "K/V offerte a SDPA")
        offset = self.fine-offerte
        esigi(offset == (intervallo(self.fine-1,att.is_global)[0] if decode else 0), "offset")
        for q in self.punti:
            i = q-self.offset
            a,b = chiavi(q,att.is_global,offset,offerte,None if mask is None else mask[...,i,:],
                         causal,query.device)
            if q in self.dati:
                self.dati[q][-1].update(Q=query[0,:,i].clone(),K=k[0,:,a-offset:b+1-offset],
                    V=v[0,:,a-offset:b+1-offset],SDPA=result[0,:,i].clone())
            tipo = "globale" if att.is_global else "locale"
            info = dict(q=q, logica=q, valide=[a,b], offerte=offerte, offset=offset,
                        query=query.size(2), mask=mask is not None, is_causal=causal,
                        gqa=bool(kw.get("enable_gqa")), assoluta=self.fine, rope=att.applies_rope,
                        buffer=None if self.cache is None else self.cache.layers[att.layer_idx].keys.size(2))
            esigi(self.controlli[q].setdefault(tipo,info) == info, "selezione tra blocchi")
        return result

    def fine_att(self, mod, args, out):
        esigi(self.sdpa_vista, "SDPA non osservata")
        self.salva("proiezione_O",out[0])
        self.att = None

    def residuo(self, layer, args, out):
        self.salva("blocco",out[0])

    @contextmanager
    def attiva(self):
        layers = self.lm.model.layers
        cls = type(layers[0].self_attn)
        module = sys.modules[cls.__module__]
        proj, rot, sdpa, update = cls._project_qkv, module.apply_rotary, F.scaled_dot_product_attention, DynamicCache.update

        def proietta(att, h):
            y = proj(att,h)
            for name,v in zip(("q0","k0","v0"),y):
                self.salva(name,v)
            return y

        def ruota(x, c, s):
            y = rot(x,c,s)
            name = ("Q","K")[self.rotazioni]
            self.salva(name+"_pre_rope",x)
            self.salva(name+"_rope",y)
            self.rotazioni += 1
            return y

        with ExitStack() as st:
            st.enter_context(patch.object(cls,"_project_qkv",proietta))
            st.enter_context(patch.object(module,"apply_rotary",ruota))
            st.enter_context(patch.object(F,"scaled_dot_product_attention",lambda *a,**k:self.sdpa(sdpa,*a,**k)))
            st.enter_context(patch.object(DynamicCache,"update",lambda *a,**k:self.update(update,*a,**k)))
            st.enter_context(self.lm.model.rotary_emb.register_forward_hook(self.posizione))
            for layer in layers:
                st.enter_context(layer.register_forward_pre_hook(self.blocco))
                st.enter_context(layer.self_attn.register_forward_hook(self.fine_att))
                st.enter_context(layer.mlp.register_forward_pre_hook(lambda m,a:self.salva("ingresso_MLP",a[0])))
                st.enter_context(layer.mlp.register_forward_hook(lambda m,a,o:self.salva("MLP",o)))
                st.enter_context(layer.register_forward_hook(self.residuo,prepend=True))
                st.enter_context(layer.register_forward_hook(lambda m,a,o:self.salva("dopo_hook",o[0])))
            yield

    def misura(self, nome, run, batch, cache, punti, registra=True):
        self.offset = batch["past_key_values"].get_seq_length() if "past_key_values" in batch else 0
        self.fine = self.offset+batch["input_ids"].size(1)
        self.punti = punti
        self.pos = False
        self.controlli = {q:{} for q in punti}
        self.dati = {q:[] for q in punti} if registra else {}
        with self.attiva():
            h, past = run(batch,cache)
        esigi(self.pos and all(len(v) == 2 for v in self.controlli.values()), "posizioni o copertura")
        for q, layers in self.dati.items():
            esigi(len(layers) == len(self.lm.model.layers), "blocchi")
            layers[-1]["finale"] = h[0,q-self.offset].clone()
        self.indici.append(dict(via=nome, posizioni=list(self.controlli.values())))
        return h,past,self.dati


def localizza(x,y,confine):
    from segnale_memoria import metriche
    esigi(len(x) == len(y), "strati")
    prima = None
    blocchi = []
    for j,(a,b) in enumerate(zip(x,y)):
        esigi(a.keys() == b.keys(), "operazioni diverse")
        blocchi.append(metriche(a["dopo_hook"].float()-b["dopo_hook"].float()))
        if prima is not None:
            continue
        op = next((k for k in a if not torch.equal(a[k],b[k])),None)
        if op is not None:
            delta = {k:metriche(a[k].float()-b[k].float()) for k in a}
            prima = dict(blocco=j, operazione=op, scarti=delta, sha=[tensore(a[op]),tensore(b[op])])
            for k in ("K","V"):
                diff = (a[k] != b[k]).any(-1).any(0).nonzero().flatten()
                if len(diff):
                    pos = diff+confine[1]+1-a[k].size(1)
                    prima[k] = dict(prima=int(pos[0]), ultima=int(pos[-1]), n=len(pos),
                                    prefill=int((pos < confine[0]).sum()), incrementali=int((pos >= confine[0]).sum()))
    return dict(prima=prima, blocchi=blocchi)
