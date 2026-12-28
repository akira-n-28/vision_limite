"""Osservazione delle chiamate già in quota. Nessuna chiave di valutazione."""
from contextlib import contextmanager, ExitStack
from io import BytesIO
from pathlib import Path
import math
import weakref

from PIL import Image
import torch
from safetensors.torch import load_file

from batteria_origini import I, ROOT, P, NUMERI, ADAPTER, esigi, loader, leggi_json, leggi

L = I.L
firma = I.C.impronta


def processori():
    return [loader.processore("siglip2"), L.processore()]


def contesto():
    return leggi_json(loader.snapshot_violetto()/"config.json")["max_position_embeddings"]


def ingresso(proc,r,atteso,ctx,panel=ROOT/"33636/pannello"):
    raw = dim = None
    if r["png"]:
        h,w = atteso["griglia"]
        dim = [w*16,h*16]
        if r["compito"] == "bianco":
            buf = BytesIO()
            Image.new("RGB",tuple(dim),"white").save(buf,format="PNG")
            raw = buf.getvalue()
        else:
            raw = (panel/"png"/(r["png"]+".png")).read_bytes()
    b,d = I.prepara(proc,r,raw,dim,ctx)
    esigi(d == atteso, "contratto alterato")
    return b


def impronte(b):
    return {k:[str(x.dtype),list(x.shape),L.G.tensore(x)] for k,x in b.items()}


def statici(procs,ctx):
    d = ROOT/"33637"
    contratti,tab = leggi_json(d/"contratti.json"),{}
    for r in leggi(d/"richieste.jsonl"):
        k = I.contratto(r)
        if r["testo"] and k not in tab:
            b = ingresso(procs[r["modello"]=="memoria"],r,contratti[k],ctx)
            tab[k] = impronte(b)
    esigi(tab.keys() == contratti.keys(), "copertura statica")
    return tab


def verifica_modello(m,proc,x,basi,device):
    lm = m.language_model if x else m
    esigi(not m.training and not lm.training and lm.head_precision_mode == "oracle_exact" and
          lm.config._attn_implementation == "sdpa" and next(lm.parameters()).dtype == torch.bfloat16 and
          all(p.device == torch.device(device) for p in m.parameters()) and
          L.F.G.template(proc) == L.F.TEMPLATE and lm.config.max_position_embeddings == contesto()
          and lm.generation_config.eos_token_id in (151643,[151643]) and lm.generation_config.num_beams in (None,1),
          "decoder, tokenizer o dispositivo")
    info = dict(template=L.F.TEMPLATE, testa=lm.head_precision_mode, attenzione=lm.config._attn_implementation,
                decoder=str(next(lm.parameters()).dtype), generazione=lm.generation_config.to_dict(),
                basi=dict(language_model=L.Z.impronta(lm)), limiti=I.LIMITI)
    esigi(info["basi"]["language_model"] == basi["language_model"] == L.F.DECODER, "decoder mutato")
    if not x:
        esigi(not L.hook(m) and not proc.memory, "hook sul puro")
        return info
    d = Path(x["percorso"])
    via = x["via"]
    loader.controlla_modello(leggi_json(d.parents[1]/"config.json"), m)
    prec = loader.precisione_effettiva(m)
    esigi(prec["encoder_pesi"] == ["torch.bfloat16"] and prec["encoder_calcolo"] == "bf16" and
          prec["adapter"] == ["torch.float32"] and prec["prodotti_proiettori"] == "fp32" and
          set(prec["prodotti_strati"].values()) == {"fp32"} and m.projector_precision == "fp32"
          and len(prec["prodotti_strati"]) == dict(c3=6,diretto=2,memoria=18)[via]
          and tuple(m.sites) == ((3,15,27,39) if via=="memoria" else ()) and
          list(m.aux) == ([(8,0),(16,1)] if via=="c3" else []) and bool(m.sites) == proc.memory,
          "precisione o via")
    w = load_file(str(d/"vl_adapter.safetensors"))
    a = m.adapter_state_dict()
    esigi(P.sha256_file(d/"vl_adapter.safetensors") == x["file"][ADAPTER] and len(w) == NUMERI[via]
          and w.keys() == a.keys() and all(v.dtype == a[k].dtype and torch.equal(v,a[k].cpu())
                                          for k,v in w.items()), "adapter caricato")
    info["basi"]["vision"] = L.Z.impronta(m.vision)
    esigi(info["basi"] == basi, "encoder mutato")
    info.update(adapter=L.G.impronta(m), tensori=impronte(a), precisione=prec, slot=x["slot"],
                gate={"readers."+s+".alpha":float(r.alpha.detach()) for s,r in m.readers.items()},
                scala={s:r.scala for s,r in m.readers.items()})
    if m.sites:
        esigi(info["gate"] == x["gate"] and info["adapter"] == x["adapter"] and
              set(info["scala"].values()) == {"rms"}, "RMS")
    return info


@contextmanager
def modello(x,basi,device):
    if x:
        d = Path(x["percorso"])
        for f in ("vl_config.json","vl_adapter.safetensors"):
            esigi(P.sha256_file(d/f) == x["file"]["checkpoint/passo-008192/"+f], f)
        cfg = leggi_json(d.parents[1]/"config.json")
        esigi(P.sha256_file(d.parents[1]/"config.json") == x["file"]["config.json"], "config")
        m,proc,_ = loader.costruisci(cfg,device,adapter=d)
        m.eval()
    else:
        m,proc = loader.carica_violetto(device),loader.processore("siglip2")
    try:
        info = verifica_modello(m,proc,x,basi,device)
        yield m,proc,info
        if torch.device(device).type == "cuda":
            esigi(verifica_modello(m,proc,x,basi,device) == info, "mutazione durante inferenza")
    finally:
        if x:
            m.remove_hooks()


def vuota(cache):
    esigi(cache is None or (int(cache.get_seq_length()) == 0 and
                            getattr(cache,"_limite_bank",None) is None), "cache non vuota")


def riposo(m):
    esigi(not m._busy and m._bank is m._visible is m._image_features is m._aux_residuals is None
          and not m._pending_sites and not m._armed, "residui VL")


class Osservatore:
    def __init__(self):
        self.precedente = None

    def chiamata(self,m,proc,r,b,sonda):
        via = r["modello"]
        vl = via != "puro"
        lm = m.language_model if vl else m
        if vl:
            riposo(m)
            pos = len(m.reinjection_log)
        else:
            esigi(set(b) == {"input_ids","attention_mask"} and not L.hook(m), "puro")
        hooks = L.hook(m)
        esigi(not lm.training and not m.training and not torch.is_autocast_enabled(), "eval")
        n = b["input_ids"].size(1)
        dati = dict(via=via,sonda=sonda,prefill=n,passi=0,letture=0,prodotti={})
        cache, finiti = [], []

        def prima(mod,args,kw):
            ids = args[0] if args else kw["input_ids"]
            past = kw.get("past_key_values")
            if not dati["passi"]:
                vuota(past)
                esigi(torch.equal(ids,b["input_ids"]) and torch.equal(kw["attention_mask"],b["attention_mask"])
                      and (past is None or self.precedente is None or self.precedente() is not past), "prefill")
                dati.update(cache_iniziale=type(past).__name__,lunghezza=0)
                if vl:
                    esigi((m._bank is not None) == (via=="memoria") and
                          (m._image_features is not None) == (via!="memoria"), "stato visivo")
            else:
                esigi(past is cache[0] and ids.shape == (1,1), "cache di decodifica")
                if sonda:
                    esigi(int(past.get_seq_length()) == n+dati["passi"]-1, "lunghezza cache")

        def dopo(mod,args,y):
            esigi(y.past_key_values is not None, "cache mancante")
            if not dati["passi"]:
                cache.append(y.past_key_values)
                self.precedente = weakref.ref(cache[0])
                dati.update(cache=type(cache[0]).__name__,logit=str(y.logits.dtype),
                            argmax=int(y.logits[0,-1].argmax()))
                if vl:
                    rein = m.reinjection_log[pos:]
                    celle = b["pixel_values"].size(1)//4
                    esigi(rein == ([(0,celle),(1,celle)] if via=="c3" else []), "reiniezioni")
                    dati["reiniezioni"] = rein
            finiti.append(torch.isfinite(y.logits if sonda else y.logits[:,-1]).all())
            dati["passi"] += 1

        def lettore(reader,args):
            j = dati["letture"]
            mask = args[2]
            esigi(m._bank.owner is m and reader is list(m.readers.values())[j%4] and
                  mask.size(2) == b["pixel_values"].size(1)//4, "banca")
            if j < 4:
                start = int(b["memory_layout"][0,0])
                esigi(mask.size(1) == n and not mask[:,:start].any() and mask[:,start:].all(), "visibilità")
                dati["visibile_da"] = start
            else:
                esigi(mask.size(1) == 1 and mask.all(),"visibilità decode")
            dati["letture"] += 1

        def prodotto(nome):
            def check(layer,args,y):
                esigi(args[0].dtype == y.dtype == torch.float32 and layer.matmul == "fp32", "prodotto")
                dati["prodotti"][nome] = str(y.dtype)
            return check

        with ExitStack() as st:
            st.enter_context(lm.register_forward_pre_hook(prima,with_kwargs=True))
            st.enter_context(lm.register_forward_hook(dopo))
            if sonda and vl:
                for s,p in m.projector_modules().items():
                    for k in ("fc1","fc2"):
                        st.enter_context(getattr(p,k).register_forward_hook(prodotto(s+"."+k)))
                for s,p in m.readers.items():
                    st.enter_context(p.register_forward_pre_hook(lettore))
                    for k in "qkvo":
                        st.enter_context(getattr(p,k).register_forward_hook(prodotto(s+"."+k)))
            g = I.inoltra(m,proc,r,b)
        esigi(hooks == L.hook(m) and dati["passi"] == g["passi"] and torch.stack(finiti).all()
              and dati["argmax"] == g["token_ids"][0], "greedy, logit o hook")
        if vl:
            riposo(m)
            esigi(dati["reiniezioni"] == m.reinjection_log[pos:], "reiniezione fuori prefill")
            if sonda:
                esigi(len(dati["prodotti"]) == dict(memoria=18,c3=6,diretto=2)[via] and
                      dati["letture"] == (4*g["passi"] if via=="memoria" else 0), "instradamento")
        return g,dict(dati,finiti=True)


def valida(proc,g,limite,n):
    I.generazione(g,limite)
    L.decodifica(proc,g,limite)
    esigi(g["token_prompt"] == n and math.isfinite(g["tempo_s"]) and 0 <= g["ttft_s"] <= g["tempo_s"],
          "tempi o prompt")


def genera(obs,m,proc,r,b,attese,sonda):
    esigi(impronte(b) == attese, "lotto CPU")
    batch = L.G.cuda(b)
    esigi(impronte(batch) == attese and all(t.device == torch.device("cuda:0") for t in batch.values()),
          "trasferimento")
    torch.cuda.reset_peak_memory_stats()
    g,ris = obs.chiamata(m,proc,r,batch,sonda)
    valida(proc,g,r["limite"],len(b["input_ids"][0]))
    return dict(g=g,controllo=ris,allocati=torch.cuda.max_memory_allocated(),
                riservati=torch.cuda.max_memory_reserved())
