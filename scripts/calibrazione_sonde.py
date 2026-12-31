"""Diagnostica tecnica deterministica. Nessun campionamento dal vocabolario."""
from contextlib import contextmanager
import resource
import sys
import time

import numpy as np
import torch

from limite_vl import generation, processing, train_utils as U, stato_tecnico as ST
from limite_vl.recupero_c3 import esigi


def memoria():
    host = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)
    if not torch.cuda.is_initialized():
        return dict(rss=host)
    torch.cuda.synchronize()
    return dict(rss=host, allocata=torch.cuda.max_memory_allocated(), riservata=torch.cuda.max_memory_reserved(),
                residente=torch.cuda.memory_allocated(), libera=torch.cuda.mem_get_info()[0])


def tensori(b, device):
    return {k:v.to(device) for k,v in b.items() if torch.is_tensor(v)}


def pulito(m):
    esigi(not m._busy and m._bank is m._visible is m._image_features is m._aux_residuals is None
          and not m._pending_sites and not m._armed, "residui visivi")


def costanti(m):
    return [n for n,_ in m.language_model.named_buffers() if "_inference_" in n]


@contextmanager
def precisioni(model, info):
    def dtype(t):
        if torch.is_tensor(t):
            return str(t.dtype)
        if isinstance(t, (list, tuple)):
            return [dtype(x) for x in t]
        return None

    def osserva(n):
        def hook(module, args, output):
            info[n] = [dtype(args), dtype(output)]
        return hook
    lm = model.language_model
    info.update(testa=lm.head_precision_mode, softcap=[lm.softcap_a,lm.softcap_b,lm.softcap_c],
                teste=lm.config.num_attention_heads, kv=lm.config.num_key_value_heads,
                attenzione=lm.config._attn_implementation)
    esigi(info["testa"] == "oracle_exact" and info["attenzione"] == "sdpa", "testa o attenzione")
    hooks = [module.register_forward_hook(osserva(n)) for n,module in model.named_modules()
             if n.endswith(("rotary_emb","layers.0.self_attn","model.norm","post_layernorm","patch_embedding",
                            "projector.fc1","projector.norm","readers.3.q"))]
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


def logit(m, h):
    y = m.logits(h[:, -1:])
    esigi(y.dtype == torch.float32 and torch.isfinite(y).all(), "logit")
    return ST.firma(y)


@torch.no_grad()
def imposti(m, es, device, budget):
    prima = ST.rng()
    out = {}
    try:
        esigi(m.training and not costanti(m), "cache di partenza")
        m.eval()
        esigi(costanti(m), "cache Violetto assente")
        for e in es:
            n = int(np.flatnonzero(e.labels != -100)[0])
            prompt = processing.Example(e.input_ids[:n], e.labels[:n], e.patches, e.grids, memory_start=e.memory_start)
            b = tensori(generation.left_pad([prompt]), device)
            tokens = e.input_ids[n:n+2].tolist()
            esigi(len(tokens)==2, "token imposti")
            budget("decode", len(tokens))
            v = m(**b, use_cache=True)
            pulito(m)
            esigi(v.past_key_values is not None, "cache nativa")
            ys = [logit(m,v.hidden_states)]
            if not e.patches:
                z = m.language_model.model(**b, use_cache=True)
                esigi(logit(m,z.last_hidden_state)==ys[0], "decoder corrente")
            for token in tokens:
                ids = torch.tensor([[token]], device=device)
                v = m(input_ids=ids, past_key_values=v.past_key_values, use_cache=True)
                pulito(m)
                ys.append(logit(m,v.hidden_states))
            out["visivo" if e.patches else "testo"] = dict(ingresso=ST.firma(b), imposti=tokens, logit=ys)
        try:
            m(input_ids=ids, memory_layout=ids)
        except ValueError:
            pulito(m)
        else:
            raise ValueError("layout senza immagine accettato")
        return out
    finally:
        m.train()
        m.vision.eval()
        esigi(not costanti(m), "cache distaccata residua")
        ST.ripristina(prima)


def rileggi(T, m, cfg, es, device, budget):
    """Due richieste nuove per modo. Identità richiesta solo entro lo stesso modo."""
    esigi(m.projector_matmul == "bf16" and len(es)==2 and bool(es[0].patches)
          and not es[1].patches, "coppia o training")
    strati = {p for x in m.projector_modules().values() for p in (x.fc1, x.fc2)}
    strati.update(getattr(r, n) for r in m.readers.values() for n in r.prodotti)
    nomi = {p:n for n,p in m.named_modules() if p in strati}
    out = {}
    for modo in ("bf16","fp32"):
        visti = {}

        def verifica(p, args, y):
            esigi(p.matmul==modo and p.weight.dtype==args[0].dtype==y.dtype==torch.float32,
                  "proiezione "+nomi[p])
            visti[nomi[p]] = visti.get(nomi[p],0)+1

        def torre(p, args, y):
            esigi(y.last_hidden_state.dtype==torch.bfloat16, "torre")
            visti["torre_bf16"] = visti.get("torre_bf16",0)+1

        hooks = [p.register_forward_hook(verifica) for p in nomi]
        hooks.append(m.vision.register_forward_hook(torre))
        try:
            with (T.sonda_prodotti(m) if modo=="bf16" else T.prodotti_in_valutazione(m,cfg)) as contati:
                y = imposti(m, es, device, budget)
                esigi(set(visti)==set(nomi.values())|{"torre_bf16"} and
                      contati=={modo:sum(visti[n] for n in nomi.values())}, "copertura proiezioni")
                out[modo] = dict(richieste=y, forward=visti)
        finally:
            for h in hooks:
                h.remove()
            pulito(m)
            esigi(m.training and not m.vision.training and not costanti(m) and
                  all(p.matmul=="bf16" for p in strati), "ripristino")
    return out


def contributi(T, stato, es, device):
    m = stato.model
    prima = ST.rng()
    report = {}
    try:
        b = tensori(T.collate(es), device)
        with torch.no_grad():
            a = m(**b).hidden_states
            c = m(**dict(b,pixel_values=255-b["pixel_values"])).hidden_states
            esigi(torch.equal(a[1], c[1]) and not torch.equal(a[0], c[0]), "contaminazione testo")
            pulito(m)
        for e in es:
            m.zero_grad(set_to_none=True)
            x = tensori(T.collate([e]), device)
            y = m(**x)
            n = U.token_supervisionati(x["labels"])
            if y.loss.requires_grad:
                y.loss.backward()
            valori = {k:[] for k in set(stato.gruppi.values())}
            for nome,p in stato.master.lavoro.items():
                if p.grad is not None:
                    valori[stato.gruppi[nome]].append(p.grad.norm(dtype=torch.float))
            norme = {k:float(torch.stack(v).norm()) if v else None for k,v in valori.items()}
            if not e.patches:
                esigi(not any(v for k,v in norme.items() if k != "violetto") and
                      ("violetto" not in norme or norme["violetto"] > 0), "gradiente testuale")
            report["visivo" if e.patches else "testo"] = dict(t=n, somma=float(y.loss.detach())*n, norme=norme)
            pulito(m)
        return report
    finally:
        m.zero_grad(set_to_none=True)
        ST.ripristina(prima)


def lunga(es, lunghezza):
    out = []
    for e in es:
        pref = []
        if e.patches and e.memory_start is None:
            pref = [processing.VISION_START_ID]+[processing.IMAGE_PAD_ID]*(len(e.patches[0])//4)+[processing.VISION_END_ID]
        ids = np.asarray(pref+[42]*lunghezza, np.int32)
        labels = ids.copy()
        labels[:len(pref)+1] = -100
        out.append(processing.Example(ids, labels, e.patches, e.grids,
                                      memory_start=0 if e.memory_start is not None else None))
    return out


def sonde(T, stato, es, device, budget, registra, lunghezze=(1026,2050)):
    m = stato.model
    prima = ST.rng()
    for lunghezza in lunghezze:
        esempi = lunga(es, lunghezza)
        esigi(max(map(len,esempi)) <= m.language_model.config.max_position_embeddings, "contesto")
        b = T.collate(esempi)
        n = U.token_supervisionati(b["labels"])
        esigi(n == 2*(lunghezza-1), "densità")
        info = dict(testo=lunghezza, dimensioni=list(map(len, esempi)), t=n, ingressi=ST.firma(b),
                    **T.conteggi_cpu(esempi,[b]))
        budget("sonde", 1)
        m.zero_grad(set_to_none=True)
        stato.opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        try:
            loss = T.forward_backward(m, tensori(b,device), U.chunked_ce, m.projector_matmul, {}, "lunga")
            stato.master.accumula()
            norme = torch._foreach_norm([p.grad for _,p in stato.trainable if p.grad is not None])
            esigi(torch.isfinite(torch.stack(norme)).all(), "sonda non finita")
            info.update(memoria=memoria(), secondi=time.perf_counter()-t, loss=float(loss), ok=True)
        except torch.cuda.OutOfMemoryError:
            info.update(ok=False, causa="OOM", memoria=memoria())
            registra(info)
            break
        finally:
            m.zero_grad(set_to_none=True)
            stato.opt.zero_grad(set_to_none=True)
            ST.ripristina(prima)
        registra(info)


def ripeti_backward(T, stato, b, peso, *, lotto=None):
    """Due repliche senza step. Per il lotto intero conserva l'accumulo fra coppie."""
    m = stato.model
    prima = ST.rng()
    if lotto is not None:
        prove = []
        try:
            for i in range(2):
                ST.ripristina(prima)
                m.zero_grad(set_to_none=True)
                stato.opt.zero_grad(set_to_none=True)
                esigi(all(p.grad is None for p in (*m.parameters(),*stato.master.pesi.values())), "residui")
                prove.append(lotto(i,b,peso))
            return prove
        finally:
            m.zero_grad(set_to_none=True)
            stato.opt.zero_grad(set_to_none=True)
            ST.ripristina(prima)
    esiti = []
    campioni = []
    torre = stato.cfg["fase"]=="R2"
    pesi = ["vision.embeddings.patch_embedding.weight","vision.embeddings.position_embedding.weight"] if torre else []
    if m.readers:
        pesi += ["projector.norm.weight","projector.norm.bias","readers.39.q.weight"]
    for _ in range(2):
        ST.ripristina(prima)
        m.zero_grad(set_to_none=True)
        stato.opt.zero_grad(set_to_none=True)
        tracce, hooks = {}, []
        def osserva(nome):
            def hook(module, args, output):
                x = output[0] if isinstance(output,tuple) else output
                def grad(g):
                    tracce[nome] = g.detach().flatten()[:4096].clone()
                x.register_hook(grad)
            return hook
        for sito, reader in m.readers.items():
            hooks.append(reader.register_forward_hook(osserva("lettore-"+sito)))
            for nome in ("q","k","v","o"):
                hooks.append(getattr(reader,nome).register_forward_hook(osserva(sito+"-"+nome)))
        for i, layer in enumerate(m.vision.encoder.layers[:25] if torre else []):
            hooks.append(layer.register_forward_hook(osserva(f"uscita-{i}")))
            hooks.append(layer.self_attn.register_forward_hook(osserva(f"attenzione-{i}")))
        try:
            loss = T.forward_backward(m, b, U.chunked_ce, m.projector_matmul, {}, "diagnosi", peso)
            stato.master.accumula()
            g = {n:p.grad for n,p in stato.trainable}
            esiti.append(dict(loss=float(loss), gradienti=ST.firma(g), tracce=ST.firma(tracce)))
            for n in pesi:
                tracce[n] = g[n].detach().clone()
            campioni.append(tracce)
        finally:
            for h in hooks:
                h.remove()
            m.zero_grad(set_to_none=True)
            stato.opt.zero_grad(set_to_none=True)
            ST.ripristina(prima)
    delta = {}
    for n,x in campioni[0].items():
        y = campioni[1][n]
        d = x.float()-y.float()
        esigi(torch.isfinite(d).all(), "replica non finita")
        delta[n] = dict(elementi=d.numel(), diversi=int(d.count_nonzero()), massimo=float(d.abs().max()),
                        norma=float(d.norm()), riferimento=float(x.float().norm()))
    a,bis = esiti
    distinti = [n for n,h in a["gradienti"].items() if h!=bis["gradienti"][n]]
    esigi(a["loss"]==bis["loss"] and all(n in stato.gruppi for n in distinti),
          "diagnosi con loss o gruppi divergenti")
    return dict(esiti=esiti, delta=delta, diversi=distinti)
