"""Confronti liberi su ingressi congelati. I record storici restano sul lato CPU."""
import os
from pathlib import Path
import sys
import time

import torch

import diagnosi_nt as N
import sensibilita_c3 as R
import valori_piano as V
from sensibilita_c3 import D, F, G, M, OUT, P, S, T, esigi, impronta, leggi, scrivi


def riga(lm):
    w = lm.model.value_embeds.weight[N.PAD].detach().cpu()
    esigi(w.dtype == torch.bfloat16 and torch.isfinite(w).all(), "riga nativa")
    return dict(sha256=D.digest(w), dtype=str(w.dtype), forma=list(w.shape),
                norma=float(w.double().norm()), nulla=not bool(w.count_nonzero()))


def prepara(out):
    proc = T.pilota.processore_cpu()
    scelti,dati,chiavi,rr,pesi,fonti = V.ricostruisci(proc)
    lm = T.caricamento.carica_violetto("cpu")
    F.controlla(lm,None,None,pesi["rif"])
    pad = riga(lm)
    piano = V.matrice(scelti,pesi,rr,pad["nulla"])
    costo = sum(q["limite"] for v in ("I","T","VT") for q in V.esecuzione(piano,v))
    esigi(costo == 209176 - 32*3072*pad["nulla"], "costo")
    print("Riga PAD",pad,"passi massimi",costo)
    for n,x in dict(dati,chiavi=chiavi).items():
        P.write_new_json(out/(n+".json"),x)
    scrivi(out/"piano.jsonl",piano)
    scrivi(out/"storici.jsonl",rr)
    F.sigilla(out,piano=impronta(piano),fonti=fonti,pesi=pesi,template=F.TEMPLATE,riga=pad,
              budget=costo,ordini={v:impronta(V.esecuzione(piano,v)) for v in ("I","T","VT")})


def congelato(pre):
    esigi(pre in os.environ["C3_PRIOR"].split(":")[1:], "predecessore")
    idx = F.indice_job(pre)
    piano = leggi(OUT/pre/"piano.jsonl")
    esigi(idx["codice"]["commit"] == os.environ["C3_SHA"] and idx["template"] == F.TEMPLATE
          and idx["piano"] == impronta(piano) and idx["fonti"]["indici"] == V.INDICI, "piano")
    dati = {n:F.H.leggi(OUT/pre/(n+".json")) for n in ("visibili","immagini","ingressi")}
    return idx,piano,dati


def parita(model, lm, batch):
    """Stessi ID espansi e due DynamicCache nuove, proiezione della sola ultima posizione."""
    ids, mask = batch["input_ids"], batch["attention_mask"]
    pos = mask.long().cumsum(1)-1
    esigi(lm is not model.language_model and not lm.get_input_embeddings()._forward_hooks
          and not lm.model.value_embeds._forward_hooks and mask.all(), "Violetto indipendente")
    kw = dict(position_ids=pos, use_cache=True, past_key_values=None)
    puro = lm.model(input_ids=ids, attention_mask=mask, return_dict=True, **kw)
    z = lm._softcapped_logits(puro.last_hidden_state[:,-1:])

    def misura(politica):
        with N.intervento(model,"000",iniziale=True,valori_patch=politica) as audit:
            y = model(**batch,**kw)
        esigi(y.past_key_values.get_seq_length() == puro.past_key_values.get_seq_length() == ids.shape[1]
              and y.hidden_states.dtype == puro.last_hidden_state.dtype
              and y.hidden_states.shape == puro.last_hidden_state.shape, "cache o forma")
        return model.logits(y.hidden_states[:,-1:]), audit

    zero = misura("zero")
    token,a = misura("token")
    esigi(a["embedding"] == D.digest(lm.get_input_embeddings()(ids)) and
          a["effettivi"] == D.digest(lm.model.value_embeds(ids)) and token.dtype == z.dtype
          and torch.equal(z,token), "parità col puro")

    class Fine(Exception):
        pass

    def interrompi(*args):
        raise Fine

    for errore in (False,True):
        if errore:
            try:
                with model.language_model.model.layers[0].register_forward_hook(interrompi):
                    misura("token")
            except Fine:
                pass
            else:
                raise ValueError("errore non esercitato")
        dopo,b = misura("zero")
        esigi(torch.equal(zero[0],dopo) and zero[1] == b, "ritorno a zero")
    return dict(logit_puro=D.digest(z),logit_token=D.digest(token),logit_zero=D.digest(dopo),
                audit=a,maschera=D.digest(mask),posizioni=D.digest(pos),forma=list(z.shape),
                dtype=str(z.dtype),ripristino=True,eccezione=True)


def valida(r, a, x, tok):
    g = r["g"]
    G.rileggi(dict(g=g,richiesta=a,ingresso=x,**G.dettagli_json(g,tok)),tok)
    M.valida_decisione(r["prima"])
    d = r["prima"]
    esigi(D.B.finiti(r) and g["prodotti"] == ({} if a["blocco"]=="rif" else {"fp32":6})
          and g["tempo_s"] >= g["ttft_s"] >= 0 and g["riservata_byte"] >= g["picco_byte"] > 0
          and g["argmax"] == d["argmax"] and g["p_eos"] == d["eos"]["p"]
          and g["rango_eos"] == d["eos"]["rango"], "greedy")


def audit_valori(a, audit, x):
    n,j = x["token_visivi"],x["inizio"]
    esigi(audit["politica"] == a["politica"] and audit["dtype"] == "torch.bfloat16"
          and audit["residui_nulli"] and audit["rms0"] and audit["rms1"]
          and audit["ids"] == audit["ids_valori"] == x["tensori"]["input_ids"][2]
          and audit["posizioni"] == list(range(j,j+n)) and n == audit["patch"] == audit["value_zero"]
          and audit["sostituzioni"] == (n if a["politica"] == "token" else 0), "audit valori")


def libera(model,proc,b,a):
    if a["blocco"] == "I":
        modo = {"000":"000","completo":"111"}[a["assetto"]]
        with N.intervento(model,modo,iniziale=True,valori_patch=a["politica"]) as audit:
            # L'assetto è già installato. Il percorso completo non sovrappone un secondo intervento.
            r,_ = M.libera(model,proc,b,"completo",True,a["limite"],False)
        r["audit"] = audit
    else:
        esigi(a["politica"] == "zero" and a["assetto"] == "completo", "B ordinario")
        osservato = {}

        def verifica_zero(mod,args,out):
            if not osservato:
                esigi(torch.equal(args[0],b["input_ids"]), "prefill B")
                osservato.update(N.verifica_valori(mod,args[0],out,"zero"))

        with model.language_model.model.value_embeds.register_forward_hook(verifica_zero):
            r,_ = M.libera(model,proc,b,"completo",False,a["limite"],False)
        esigi(osservato.get("politica") == "zero", "valori B")
        r["audit"] = osservato
    r["pad_emessi"] = [j+1 for j,t in enumerate(r["g"]["token_ids"]) if t == N.PAD]
    return r


def genera(out, pre, v):
    start = time.monotonic()
    idx,piano,dati = congelato(pre)
    rows = V.esecuzione(piano,v)
    info,xx = dati["immagini"],dati["ingressi"]
    png = V.immagini(info)
    ck = F.checkpoint(v)
    lm = T.caricamento.carica_violetto("cuda")
    model,proc,rep = T.caricamento.costruisci(G.basi("S" if v=="I" else v),"cuda",adapter=Path(ck["percorso"]))
    model.eval()
    prima = R.verifica_pesi(lm,model,rep,ck)
    esigi(prima == idx["fonti"]["produttori"][v]["pesi"] and ck == idx["pesi"][v]
          and model.config.image_value_embeds == "zero" and G.template(proc) == F.TEMPLATE
          and riga(model.language_model) == riga(lm) == idx["riga"], "pesi storici")
    avvio = R.parametri(pre,v,ck,prima,rows)
    P.write_new_json(out/"avvio.json",avvio)
    carico = time.monotonic()-start
    dest = out/"record"
    dest.mkdir()
    rr,prove = [],{}
    for j,a in enumerate(rows):
        b = R.ingresso(proc,a,dati["visibili"],png,info,xx)
        if v == "I" and a["ordine"] in (214,216) and a["uso"] == "replica" and not idx["riga"]["nulla"]:
            prove[a["contesto"]] = dict(parita(model,lm,b),ordine=a["ordine"])
            P.write_new_json(out/("parita-"+a["contesto"]+".json"),prove[a["contesto"]])
        r = dict(libera(model,proc,b,a),job=out.name,richiesta=a)
        x = xx[a["ingresso"]]
        valida(r,a,x,proc.tokenizer)
        if v == "I":
            audit_valori(a,r["audit"],x)
        F.salva(dest,j,r)
        rr.append(r)
        print(v,j+1,len(rows),a["uso"],a["ordine"],r["g"]["passi"],round(time.monotonic()-start,2),flush=True)
    dopo = R.verifica_pesi(lm,model,rep,ck)
    esigi(prima == dopo and F.checkpoint(v) == ck and model.config.image_value_embeds == "zero", "pesi dopo")
    F.sigilla(out,pre=pre,blocco=v,totale=len(rr),digest=impronta(rr),carico=carico,
              dopo=dopo,parita=prove,secondi=time.monotonic()-start)


def confronta(a, r, storico):
    g,h = r["g"],storico["g"]
    n = min(a["limite"],storico["richiesta"]["limite"])
    lungo = n == 3072
    esigi(r["prima"]["vocabolario"] == storico["prima"]["vocabolario"] and g["prompt_ids"] == h["prompt_ids"]
          and g["token_ids"][:n] == h["token_ids"][:n] and
          (not lungo or all(g[k] == h[k] for k in ("arresto","eos","testo","passi"))), f"scarto {a['ordine']}")
    return dict(ordine=a["ordine"],job=r["job"],produttore=storico["job"],limite_comune=n,
                passi=min(n,h["passi"]),logit=r["prima"]["vocabolario"],identici=True,intera=lungo)


def rileggi(out,pre,*jobs):
    from limite_vl.derivazioni_c3 import tabelle as analisi
    esigi(os.environ["C3_PRIOR"].split(":")[1:] == [pre,*jobs], "catena")
    idx,piano,dati = congelato(pre)
    proc = T.pilota.processore_cpu()
    scelti,rif,k,rr,pesi,fonti = V.ricostruisci(proc)
    nulla = idx["riga"]["nulla"]
    esigi(rif == dati and rr == leggi(OUT/pre/"storici.jsonl") and idx["pesi"] == pesi and idx["fonti"] == fonti
          and k == F.H.leggi(OUT/pre/"chiavi.json") and V.matrice(scelti,pesi,rr,nulla) == piano, "ricostruzione")
    xx = dati["ingressi"]
    vecchi = {a["ordine"]:r for a,r in zip(scelti,rr,strict=True)}
    for r in rr:
        a = r["richiesta"]
        valida(r,a,xx[a["ingresso"]],proc.tokenizer)
    costi,record,confronti = [],[],[]
    for v,job in zip(("I","T","VT"),jobs,strict=True):
        info = F.indice_job(job)
        rows = V.esecuzione(piano,v)
        avvio = F.H.leggi(OUT/job/"avvio.json")
        esigi(info["codice"]["commit"] == os.environ["C3_SHA"] and info["pre"] == pre and info["blocco"] == v
              and info["dopo"] == fonti["produttori"][v]["pesi"] and avvio ==
              R.parametri(pre,v,pesi[v],info["dopo"],rows) and idx["ordini"][v] == impronta(rows), "avvio")
        if v == "I" and not nulla:
            for c in S.QUADRATI:
                p = info["parita"][c]
                esigi(p == F.H.leggi(OUT/job/f"parita-{c}.json") and p["logit_puro"] == p["logit_token"]
                      and p["ripristino"] and p["eccezione"], "parità")
        blocco = F.archivio(OUT/job/"record",len(rows))
        esigi(impronta(blocco) == info["digest"], "digest GPU")
        for a,r in zip(rows,blocco,strict=True):
            x = xx[a["ingresso"]]
            esigi(r["job"] == job and r["richiesta"] == a and V.identita(a,pesi[v]) == a["identita"], "cella")
            valida(r,a,x,proc.tokenizer)
            if v == "I":
                audit_valori(a,r["audit"],x)
            else:
                esigi(r["audit"]["politica"] == "zero" and not r["audit"]["sostituzioni"]
                      and r["audit"]["ids_valori"] == x["tensori"]["input_ids"][2], "prefill B")
            if a["politica"] == "zero":
                confronti.append(confronta(a,r,vecchi[a["ordine"]]))
        record.extend(blocco)
        costi.append(dict(job=job,blocco=v,indice=P.sha256_file(OUT/job/"indice.json"),
                          secondi=info["secondi"],carico=info["carico"],totale=len(blocco),
                          passi=sum(r["g"]["passi"] for r in blocco),
                          libera_s=sum(r["g"]["tempo_s"] for r in blocco),
                          picco_byte=max(r["g"]["picco_byte"] for r in blocco)))
    esigi(len(confronti) == 64, "repliche e prefissi")
    for r in record:
        a = r["richiesta"]
        if a["politica"] == "token":
            z = next(s for s in record if s["richiesta"]["uso"]=="replica"
                     and s["richiesta"]["ordine"]==a["ordine"])
            esigi(all(z["audit"][k] == r["audit"][k] for k in ("ids","embedding","esterni","posizioni","dtype"))
                  and z["audit"]["effettivi"] != r["audit"]["effettivi"], "contrasto isolato")
    for a in piano:
        if a["uso"] in ("riuso","riferimento"):
            r = vecchi[a["ordine"]]
            esigi(impronta(r) == a["storico"] and a["politica"] == ("zero" if a["blocco"]=="I" else "puro"),
                  "riuso")
            record.append(dict(job=r["job"],richiesta=a,g=r["g"],prima=r["prima"],audit=r["audit"],
                               pad_emessi=[j+1 for j,t in enumerate(r["g"]["token_ids"]) if t==N.PAD]))
    scrivi(out/"record.jsonl",record)
    riletti = leggi(out/"record.jsonl")
    esigi(record == riletti and len(record) == len(piano), "registro unificato")
    tabelle = dict(analisi(riletti,dati["visibili"],k),costi=costi,riscontri=confronti)
    for nome,rows in tabelle.items():
        scrivi(out/(nome+".jsonl"),rows)
        esigi(leggi(out/(nome+".jsonl")) == rows,nome)
    F.sigilla(out,pre=pre,jobs=list(jobs),digest=impronta(record),totale=len(record),costi=costi)


@torch.no_grad()
def main(op,destinazione,*args):
    out = Path(destinazione)
    esigi(out == OUT/os.environ["SLURM_JOB_ID"] and P.code_identity()["commit"] == os.environ["C3_SHA"]
          and os.environ["SEED"] == str(S.A.SEME), "job")
    print(sys.executable,sys.version,torch.__version__,torch.version.cuda,sorted(os.sched_getaffinity(0)))
    if op == "pv-valori-gpu":
        esigi(torch.cuda.device_count()==1 and "H100 NVL" in torch.cuda.get_device_name(), "H100 NVL")
        print(torch.cuda.get_device_properties(0))
    out.mkdir(parents=True)
    P.write_new_json(out/"comando.json",dict(argv=sys.argv,eseguibile=sys.executable,prior=os.environ["C3_PRIOR"],
                     seme=S.A.SEME,sha=os.environ["C3_SHA"],torch=torch.__version__,cuda=torch.version.cuda,
                     determinismo=torch.are_deterministic_algorithms_enabled()))
    {"pv-valori-pre":prepara, "pv-valori-gpu":genera, "pv-valori-cpu":rileggi}[op](out,*args)


if __name__ == "__main__":
    main(*sys.argv[1:])
