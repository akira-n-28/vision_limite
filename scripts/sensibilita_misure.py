"""Due chiamate separate. Al greedy arrivano esclusivamente il batch visibile e il budget."""
from contextlib import contextmanager, nullcontext
import math
import time

import torch

import diagnosi_avvio as Z
import diagnosi_nt as N
from sensibilita_piano import B, F, G, esigi

EOS = F.TEMPLATE["eos"]


def decisione(z):
    d = Z.decisione(z)
    d.update(logit=float(z[d["argmax"]]), secondo=float(z.topk(2).values[1]),
             logit_eos=float(z[EOS]), logZ=float(z.logsumexp(0)), vocabolario=Z.digest(z))
    return d


def preferenza(z, token, verifica):
    esigi(z.dtype == torch.float32 and len(set(token)) == 2 and EOS not in token, "coppia")
    a,b = token
    lp = z.log_softmax(0)[token]
    d = decisione(z)
    r = dict(decisione=d, token=token, logit=z[token].tolist(), logp=lp.tolist(),
             ranghi=[1+int((z > z[i]).sum()) for i in token],
             pari=[int((z == z[i]).sum())-1 for i in token],
             massa=float(lp.exp().sum()), margine=float(z[a])-float(z[b]), pareggio=bool(z[a]==z[b]))
    if verifica:
        ce = torch.nn.functional.cross_entropy(z.expand(2,-1), z.new_tensor(token,dtype=torch.long), reduction="none")
        torch.testing.assert_close(-lp, ce)
        r["scarto_ce"] = float((ce+lp).abs().max())
    return r


def integro(model):
    esigi(not model.training and not torch.is_grad_enabled(), "eval")
    if hasattr(model, "language_model"):
        esigi(model._image_features is None and model._aux_residuals is None and not model._armed, "residui")


@contextmanager
def assetto(model, modo, iniziale):
    integro(model)
    if modo in ("000","001","111"):
        ctx = N.intervento(model,modo,iniziale=iniziale)
    else:
        esigi(modo in ("testo","completo"), "assetto")
        ctx = nullcontext({})
    try:
        with ctx as audit:
            yield audit
    finally:
        integro(model)


def limite_libero(batch, ids, cache):
    esigi(cache is None or int(cache.get_seq_length()) == 0, "cache residua")
    esigi(torch.equal(ids,batch["input_ids"]) and batch["attention_mask"].all(), "prefill contaminato")


def libera(model, proc, batch, modo, iniziale, limite, verifica):
    vis = modo != "testo"
    lm = model.language_model if vis else model
    campione = []

    def inizio(mod,args,kw):
        if not campione:
            ids = kw.get("input_ids",args[0] if args else None)
            limite_libero(batch, ids, kw.get("past_key_values"))

    def osserva(mod,args,out):
        if len(campione) < (8 if verifica else 1):
            campione.append(out.logits[0,-1].detach().float().clone())

    with assetto(model,modo,iniziale) as audit, lm.register_forward_pre_hook(inizio,with_kwargs=True), \
            lm.register_forward_hook(osserva):
        g = G.genera_una(model if vis else None, lm, proc, batch, vis, limite)
    d = decisione(campione[0])
    esigi([int(z.argmax()) for z in campione] == g["token_ids"][:len(campione)] and
          g["argmax"] == d["argmax"] and g["p_eos"] == d["eos"]["p"], "greedy osservato")
    return dict(g=g, prima=d, audit=audit), campione


def stato(model, batch, vis, storia, shift):
    """L'ultimo stato, indice n-1+len(storia), precede entrambi i token da confrontare."""
    x = Z.estendi(batch, storia)
    n = batch["input_ids"].shape[1]
    esigi(shift == n-1+len(storia) and x["attention_mask"].all() and
          x["input_ids"][0,n:].tolist() == storia, "shift")
    h, proj = Z.stati(model,x,vis)
    esigi(h.shape[:2] == (1,shift+1), "stato")
    return proj(h[:, -1:])[0,0].float()


def sonda(model, batch, modo, iniziale, target, verifica):
    if not target["allineata"]:
        return None
    vis = modo != "testo"
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.monotonic()
    with assetto(model,modo,iniziale) as audit, \
            (F.trainer.sonda_prodotti(model) if vis else nullcontext({})) as prodotti:
        z = stato(model,batch,vis,target["storia"],target["shift"])
    esigi(prodotti == ({"fp32":6} if vis else {}), "proiettori")
    r = preferenza(z, target["token"], verifica)
    torch.cuda.synchronize()
    return dict(r, storia=target["storia"], shift=target["shift"], audit=audit, prodotti=prodotti,
                secondi=time.monotonic()-t, picco_byte=torch.cuda.max_memory_allocated())


def confronto(model, batch, modo, iniziale, campione, ids, target):
    """Il secondo percorso rilegge soltanto prefissi già emessi liberamente, senza cache."""
    res = []
    for j,z in enumerate(campione):
        with assetto(model,modo,iniziale):
            y = stato(model,batch,modo!="testo", ids[:j],batch["input_ids"].shape[1]+j-1)
        d = Z.confronto(z,y)
        d.update(passo=j+1, cache=Z.digest(z), senza_cache=Z.digest(y),
                 inversione=d["argmax"][0] != d["argmax"][1])
        if target["allineata"]:
            a,b = target["token"]
            d["margini_ab"] = [float(t[a])-float(t[b]) for t in (z,y)]
        res.append(d)
    return res


def collaudo(model, batch_a, batch_b, iniziale):
    """Due grafici, medesimo input del decoder in 000. Confronto fra adapter sul job CPU."""
    esigi(all(torch.equal(batch_a[k],batch_b[k]) for k in batch_a if k != "pixel_values")
          and not torch.equal(batch_a["pixel_values"],batch_b["pixel_values"]), "coppia tecnica")
    ref = N.prefill(model,batch_a)
    with assetto(model,"111",iniziale) as audit:
        esigi(torch.equal(ref,N.prefill(model,batch_a)), "111")
    spenti = []
    for batch in (batch_a,batch_b):
        with assetto(model,"000",iniziale):
            spenti.append(N.prefill(model,batch))
    esigi(torch.equal(*spenti), "dipendenza 000 da PNG")

    class Fine(Exception):
        pass

    def interrompi(*args):
        raise Fine

    try:
        with assetto(model,"111",iniziale), model.language_model.model.layers[0].register_forward_hook(interrompi):
            N.prefill(model,batch_a)
    except Fine:
        pass
    else:
        raise ValueError("eccezione non esercitata")
    esigi(torch.equal(ref,N.prefill(model,batch_a)), "ripristino")
    return dict(completo=Z.digest(ref), nativo=Z.digest(spenti[0]), audit=audit,
                input=Z.digest(batch_a["input_ids"]), maschera=Z.digest(batch_a["attention_mask"]),
                ripristino=True)


def valida_decisione(d):
    # Riduzioni FP32 diverse per softmax, log_softmax e logsumexp (fixture CPU quasi uniforme).
    def vicino(p,z):
        return math.isclose(p,math.exp(z-d["logZ"]),rel_tol=1e-3,abs_tol=1e-12)
    esigi(d["logit"] >= max(d["secondo"],d["logit_eos"]) and
          math.isclose(d["distacco"],d["logit"]-d["secondo"],abs_tol=1e-6) and
          (d["pari"] > 0) == (d["distacco"] == 0) and vicino(d["p"],d["logit"]) and
          vicino(d["eos"]["p"],d["logit_eos"]) and d["stop"] == (d["argmax"] == EOS) and
          (d["eos"]["rango"] == 1) == (d["logit_eos"] == d["logit"]), "decisione")


def valida(r, a, x, t, tok):
    g,d,s = r["g"], r["prima"], r["sonda"]
    G.rileggi(dict(g=g, richiesta=a, ingresso=x, **G.dettagli_json(g,tok)),tok)
    valida_decisione(d)
    prodotti = {} if a["blocco"] == "rif" else {"fp32":6}
    esigi(B.finiti(r) and g["prodotti"] == prodotti and g["riservata_byte"] >= g["picco_byte"] > 0
          and g["tempo_s"] >= g["ttft_s"] >= 0 and g["argmax"] == d["argmax"]
          and g["p_eos"] == d["eos"]["p"] and g["rango_eos"] == d["eos"]["rango"], "libera")
    if a["assetto"] in ("000","001"):
        esigi(r["audit"]["patch"] == x["token_visivi"] and
              (a["blocco"] != "I" or r["audit"]["residui_nulli"]), "controllo")
    esigi(t["allineata"] == (s is not None), "allineamento")
    if s is None:
        return
    v = s["decisione"]
    valida_decisione(v)
    u,w = s["logit"]
    if not s["storia"]:
        esigi(s["audit"] == r["audit"], "audit prefisso vuoto")
    esigi(s["storia"] == t["storia"] and s["token"] == t["token"] and s["prodotti"] == prodotti
          and s["shift"] == t["shift"] == len(x["ids"])+len(s["storia"])-1 and
          s["margine"] == u-w and s["pareggio"] == (u==w) and max(u,w) <= v["logit"]
          and math.isclose(s["massa"],sum(map(math.exp,s["logp"])),rel_tol=1e-5)
          and all(abs(z-v["logZ"]-p) < 1e-3 and (rang==1)==(z==v["logit"]) and rang>=1 and ties>=0
                  for z,p,rang,ties in zip(s["logit"],s["logp"],s["ranghi"],s["pari"],strict=True))
          and (s["ranghi"][0] < s["ranghi"][1]) == (u>w)
          and (s["ranghi"][0] == s["ranghi"][1]) == (u==w), "sonda")
