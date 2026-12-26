"""Solo traiettoria C3. Generazione cieca e rilettura dei token in processi separati."""
import gc
import os
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from PIL import Image

import prevenzione_calibrazione as M
import prevenzione_run as U
import prevenzione_zero as Z
from prevenzione_run import (A, B, H, L, OUT, P, Q, R, T, controlla, esigi, leggi, scrivi,
                             sigilla, trainer, verificato)

FORME = {364: ("figura", 691, 1512), 2630: ("premesse", 691, 1188), 3064: ("mm", 470, 52)}


def indice_job(job):
    esigi(job.isdecimal(), "job")
    idx = controlla(OUT/job)
    esigi(idx["codice"]["commit"] == os.environ["C3_SHA"], "revisione")
    return idx


def basi(v):
    r, cfg, _, _ = U.definitiva(v)
    U.ricetta.controlla_pesi(r, T.caricamento.pesi(cfg))
    return cfg


def memoria(out, pre):
    esigi(len(indice_job(pre)["verifiche"]) == 4, "verifiche")
    cfg = basi("VT")
    U.iniziale()
    ordine = trainer.leggi_consumati(verificato("33488", "VT/piano.tsv"), 8192)
    scene, _ = L.F.scene_selezione(verificato("33487", "VT/selezione.jsonl"))
    nomi = {s for j,s in ordine if j in FORME}
    subset = {r["scena"]: dict(r, target={"VT": r["risposta"]}) for r in scene if r["scena"] in nomi}
    esigi(len(subset) == 24, "ID VT")
    png = H.D.carica_png(verificato("33487", "VT/"+L.TAR), list(subset.values()))
    lotti = U.lotti("VT")
    model, proc, rep = trainer.modello_reale(cfg, "cuda", adapter=H.I)
    model.set_trainable("f1")
    model.train()
    model.vision.eval()
    params = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
    prec = T.caricamento.precisione_effettiva(model)
    esigi({n for n,p in params} == model.adapter_parameter_names() and len(params) == 19
          and prec["adapter"] == ["torch.float32"] and prec["encoder_pesi"] == ["torch.bfloat16"]
          and rep["precisione"]["decoder"] == "torch.bfloat16", "precisione e congelamento")

    def impronte():
        return [trainer.impronta_sintetica(trainer.impronta(m)) for m in (model.vision, model.language_model)]

    prima = impronte()
    for j, (tipo, w, den) in FORME.items():
        rows = [subset[s] for p,s in ordine if p == j]
        l = lotti[j]
        esigi((l["tipo"], l["larghezza"], l["denominatore"], l["patch"]) == (tipo,w,den,1600)
              and len(rows) == 8 and all(L.tipo(r) == tipo for r in rows), "lotto VT")
        esigi(T.impronta_adapter(model) == U.TENSORI_I, "I iniziale")
        info = M.misura(cfg, 8192, params, model, proc, None, dict(l, righe=rows, v="VT"), 8, (), png=png)
        esigi(B.finiti(info) and info["maschere"] == {"locale/None":36, "globale/None":12}
              and info["forme"][0]["pixel_values"] == [8,1600,768] and info["forme"][0]["labels"] == [8,w]
              and not info["scenari"] and all(p.grad is None for p in model.parameters())
              and T.impronta_adapter(model) == U.TENSORI_I, "integrità dopo backward")
        P.write_new_json(out/f"lotto-{j}.json", info)
        print(j, info["ids"], info["picco_byte"], info["riservata_byte"], flush=True)
    esigi(prima == impronte(), "basi mutate")
    sigilla(out, pre=pre, I=U.iniziale(), congelati=prima, prove=list(FORME), precisione=prec)


def ingressi():
    rows = leggi(verificato("33485", "traiettoria.jsonl"))
    for r in rows:
        for nome in ["png/"+r["png"]+".png"] + ([r["bianco"]] if "bianco" in r else []):
            path = verificato("33485", nome)
            with Image.open(path) as im:
                esigi(im.mode == "RGB" and list(im.size) == r["dimensioni"], "griglia")
                if nome == r.get("bianco"):
                    esigi(im.getextrema() == ((255,255),)*3, "bianco")
                else:
                    esigi(P.sha256_file(path) == r["png"], "png")
    return rows


def codifica(proc, r, c, prompt):
    vis = c in Q.VISIVE
    png = (r["bianco"] if c == "bianco" else "png/"+r["png"]+".png") if vis else None
    b = Z.batch(proc, prompt, OUT/"33485"/png if png else None, device="cpu")
    ids = b["input_ids"][0].tolist()
    if vis:
        patch = H.processing.exact_patches(*reversed(r["dimensioni"]))
        esigi(int(b["pixel_attention_mask"].sum()) == patch == 4*ids.count(H.processing.IMAGE_PAD_ID), "patch")
    else:
        esigi(H.processing.IMAGE_PAD_ID not in ids, "testo")
    return b, dict(ids=ids, immagine=png, sha256=P.sha256_file(OUT/"33485"/png) if png else None)


def template(proc):
    return dict(contratto=T.pilota.CONTRATTO, template=Q.impronta(proc.tokenizer.chat_template),
                tokenizer=Q.impronta(proc.tokenizer.get_vocab()), batch=1, greedy=True, cache="nuova",
                eos=H.processing.EOS_ID, decoder="bf16", proiettori="fp32")


def statici(rows, proc):
    return {r["id"]: {c: codifica(proc,r,c,q)[1] for c,q in r["casi"].items() if isinstance(q,str)}
            for r in rows}


def verifica(out, sorgente, *jobs):
    verifiche = U.verifiche(jobs)
    rows = ingressi()
    proc = T.pilota.processore_cpu()
    attese = Q.programma(rows)
    esigi(indice_job(sorgente)["programma"] == Q.impronta(attese) and
          leggi(OUT/sorgente/"attese.jsonl") == attese, "programma")
    P.write_new_json(out/"prefissi.json", statici(rows, proc))
    sigilla(out, sorgente=sorgente, verifiche=verifiche, template=template(proc))


def dettagli_json(g, tok):
    d = Z.dettagli(g, tok)
    d["prefissi"] = {str(n): s for n, s in d["prefissi"].items()}
    return d


def rileggi(r, tok):
    g = r["g"]
    if g is None:
        esigi("astensione" in r["ingresso"] and not r["riuso"], "predizione mancante")
        return
    testo, eos, n = Z.decode_until_eos(tok, g["token_ids"])
    lim = r["richiesta"]["limite"]
    esigi((testo,eos,n) == (g["testo"],g["eos"],g["token_generati"])
          and g["arresto"] == ("eos" if eos else "limite") and g["argmax"] == g["token_ids"][0]
          and n+eos == len(g["token_ids"]) == g["passi"] <= lim and (eos or n == lim)
          and g["prompt_ids"] == r["ingresso"]["ids"] and len(g["prompt_ids"]) == g["token_prompt"]
          and 0 <= g["p_eos"] <= 1 and g["rango_eos"] >= 1 and B.finiti(g)
          and all(r[k] == x for k,x in dettagli_json(g,tok).items()), "token, arresto o prompt")


def tappa(proc, rows, attese, ck, decoder, zero, originali, *, modelli=None, archivio=None, out=None):
    """Stesso percorso per emissione e replay CPU, senza lettura del registro di correzione."""
    if archivio is not None:
        Q.copertura(attese, archivio, ck)
    indice = {r["id"]: r for r in rows}
    comuni = template(proc)
    precedenti, risultati = {}, []
    for j,a in enumerate(attese):
        c, i = a["condizione"], a["id"]
        r = indice[i]
        prec = precedenti.setdefault(i, {})
        x = Q.prepara(r, c, prec)
        vis = c in Q.VISIVE
        record = dict(richiesta=a, checkpoint=ck, ingresso=x, g=None, riuso=None)
        if "prompt" in x:
            b, dettagli = codifica(proc, r, c, x["prompt"])
            x.update(**dettagli, **comuni, decoder_sha=decoder, limite=a["limite"],
                     modello=ck["braccio"] if vis else Q.TESTO)
            if c == Q.TESTO and a["passo"]:
                originale = originali[i]
                record.update(riuso=Q.riutilizza(a,x,originale,zero), g=originale["g"])
            elif archivio is None:
                model, lm = modelli
                b = {k:t.to(next(model.parameters()).device) for k,t in b.items()}
                with trainer.sonda_prodotti(model) as prodotti:
                    g = Z.libero(model if vis else lm, proc, b, vis, a["limite"])
                esigi(prodotti == ({"fp32":6} if vis else {}), "C3 completo o decoder puro")
                g.update(riservata_byte=torch.cuda.max_memory_reserved(), prodotti=prodotti)
                record["g"] = g
            else:
                record["g"] = archivio[j]["g"]
                esigi(record["g"] is not None and record["g"]["prodotti"] == ({"fp32":6} if vis else {}),
                      "generazione")
            record.update(dettagli_json(record["g"],proc.tokenizer))
        rileggi(record, proc.tokenizer)
        if archivio is not None:
            esigi(record == archivio[j], "replay")
        else:
            file = out/f"{j:03}.json"
            P.write_new_json(file, record)
            if not j:
                esigi(H.leggi(file) == record, "primo caso")
            print(ck["braccio"], ck["passo"], j, i, c, "riuso" if record["riuso"] else
                  record["g"]["passi"] if record["g"] else "astensione", flush=True)
        prec[c] = record
        risultati.append(record)
    Q.copertura(attese, risultati, ck)
    return risultati


def richieste(rows, v, p):
    return [a for a in Q.programma(rows) if (a["braccio"],a["passo"]) == (v,p)]


def riferimenti(zero):
    if zero == "0":
        return {}
    idx = indice_job(zero)
    esigi(idx["braccio"] == "I" and idx["totale"] == 52, "origine del testo")
    record = [H.leggi(f) for f in sorted((OUT/zero/"0").glob("*.json"))]
    return {r["richiesta"]["id"]:r for r in record if r["richiesta"]["condizione"] == Q.TESTO}


@torch.no_grad()
def genera(out, pre, mem, v, produttore, zero):
    esigi((v == "I") == (zero == "0") and v in ("I", *A.VARIANTI), "braccio")
    info = indice_job(pre)
    m = indice_job(mem)
    esigi(m["pre"] == pre and m["prove"] == list(FORME), "memoria")
    cfg = basi("S" if v == "I" else v)
    rows = ingressi()
    originali = riferimenti(zero)
    lm = T.caricamento.carica_violetto("cuda")
    esigi(not lm.training and next(lm.parameters()).dtype == torch.bfloat16, "Violetto BF16")
    decoder = trainer.impronta_sintetica(trainer.impronta(lm))
    totale, tappe = 0, {}
    for p in ((0,) if v == "I" else Q.TAPPE):
        t = time.monotonic()
        ck = U.checkpoint(v,p,produttore)
        model, proc, rep = T.caricamento.costruisci(cfg, "cuda", adapter=Path(ck["percorso"]))
        model.eval()
        prec = T.caricamento.precisione_effettiva(model)
        esigi(all(R.controlli_precisione(model,rep,prec).values()) and len(model.adapter_state_dict()) == 19
              and T.impronta_adapter(model) == ck["tensori"] and set(model.projector_modules()) == {"principale","8","16"}
              and T.pilota.decoder_uguale(model,lm)["uguali"], "modello caricato")
        esigi(info["template"] == template(proc) and
              H.leggi(OUT/pre/"prefissi.json") == statici(rows,proc), "processor")
        carico = time.monotonic()-t
        d = out/str(p)
        d.mkdir()
        rr = tappa(proc, rows, richieste(rows,v,p), ck, decoder, zero, originali, modelli=(model,lm), out=d)
        esigi(T.impronta_adapter(model) == ck["tensori"], "mutazione")
        tappe[p] = dict(checkpoint=ck, secondi=time.monotonic()-t, carico=carico,
                        precisione=prec, digest=Q.impronta(rr))
        P.write_new_json(out/f"tappa-{p}.json", tappe[p])
        totale += len(rr)
        model.remove_hooks()
        del model
        gc.collect()
        torch.cuda.empty_cache()
    esigi(totale == (52 if v == "I" else 284), "totale")
    sigilla(out, braccio=v, totale=totale, tappe=tappe, decoder=decoder, pre=pre, produttore=produttore, zero=zero)


def punteggio(out, job):
    # La chiave viene aperta solo qui, in un job CPU successivo alla generazione.
    info = indice_job(job)
    rows = ingressi()
    chiavi = leggi(verificato("33485", "chiavi/traiettoria.jsonl"))
    k = {x["id"]:x for x in chiavi}
    esigi(len(k) == len(chiavi) == 16 and set(k) == {r["id"] for r in rows}, "ID")
    fam = Counter((x["tipo"], x["famiglia"]) for x in chiavi)
    lunghe = Counter((k[r["id"]]["tipo"], k[r["id"]]["famiglia"]) for r in rows if "integrata" in r["casi"])
    for conteggi, n in [(fam,4), (lunghe,1)]:
        esigi(set(conteggi.values()) == {2} and Counter(t for t,f in conteggi) ==
              {"pendenza":n, "apertura":n}, "famiglie")
    for x in chiavi:
        esigi(A.risolvi(A.estrai(x["fatti"]))[x["operazione"]] == x["gold"], "chiave")
    proc = T.pilota.processore_cpu()
    pre = indice_job(info["pre"])
    esigi(template(proc) == pre["template"], "tokenizer")
    v, zero = info["braccio"], info["zero"]
    originali = riferimenti(zero)
    esiti, riepilogo = [], {}
    for p in ((0,) if v == "I" else Q.TAPPE):
        ck = U.checkpoint(v,p,info["produttore"])
        archivio = [H.leggi(f) for f in sorted((OUT/job/str(p)).glob("*.json"))]
        esigi(Q.impronta(archivio) == info["tappe"][str(p)]["digest"], "digest tappa")
        rr = tappa(proc, rows, richieste(rows,v,p), ck, info["decoder"], zero, originali, archivio=archivio)
        voti = [Q.correggi(r, k[r["richiesta"]["id"]]) for r in rr]
        esiti.extend(voti)
        riepilogo[p] = Q.sintesi(voti)
        print(v,p,len(rr),riepilogo[p],flush=True)
    riusi = sum(bool(x["riuso"]) for x in esiti)
    esigi(len(esiti) == info["totale"] and riusi == (0 if v == "I" else 12), "riusi")
    scrivi(out/"esiti.jsonl", esiti)
    sigilla(out, braccio=v, generazione=job, logiche=len(esiti), riusi=riusi, riepilogo=riepilogo, completo=True)


def main(op, destinazione, *args):
    out = Path(destinazione)
    job = os.environ["SLURM_JOB_ID"]
    esigi(out == OUT/job and P.code_identity()["commit"] == os.environ["C3_SHA"], "destinazione o commit")
    if op in ("pv-memoria", "pv-genera"):
        esigi(torch.cuda.device_count() == 1 and "H100 NVL" in torch.cuda.get_device_name(), "H100 NVL")
    out.mkdir(parents=True)
    if op == "produzione":
        U.produzione(out, *args, job)
    else:
        {"pv-fonti":U.fonti, "pv-controllo":verifica, "pv-memoria":memoria,
         "pv-genera":genera, "pv-punteggio":punteggio}[op](out, *args)


if __name__ == "__main__":
    main(*sys.argv[1:])
