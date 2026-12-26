"""Una sola catena. CPU prepara, GPU genera, CPU rilegge senza chiavi e certifica."""
import os
import sys
import time
from pathlib import Path

import torch

import prevenzione_ingressi as I
from prevenzione_ingressi import F, G, esigi, impronta
from prevenzione_run import (B, H, OUT, P, Q, R, T, indice_job, leggi, scrivi, sigilla, trainer)
import prevenzione_run as U

DECODER = "22a99dc31f340d86cbf77a95ed303c714dad4f3d381880bd659602a3f336f84e"
PURO = dict(modello=Q.TESTO, tensori=DECODER)
TEMPLATE = dict(contratto="f1-prefill-vuoto", batch=1, greedy=True, cache="nuova", eos=151643,
                decoder="bf16", proiettori="fp32",
                template="1c8e3e0d97f1eaeab147aa43089126a5af111892fb57d521cc31027cbfb1d228",
                tokenizer="bf26d5d22dc5530b5385dbc2e4f732d2dc097d398fc62bd4252f58fc51ac8c4e")


def checkpoint(v):
    if v == "rif":
        return PURO
    return U.checkpoint(v, 0 if v == "I" else 8192, F.PRODUTTORI[v])


def sorgenti():
    pesi = {"rif": PURO, "I": U.iniziale()}
    base = U.load_file(str(H.I/"vl_adapter.safetensors"))
    esigi(len(base) == 19 and B.finiti(base), "19 tensori I")
    for v in F.A.VARIANTI:
        ck = pesi[v] = checkpoint(v)
        run = Path(ck["percorso"]).parents[1]
        produzione = H.leggi(OUT/ck["job"]/"produzione.json")
        esigi(produzione["commit"] == ck["commit"] == U.PRODUTTORE and produzione["braccio"] == v
              and produzione["job"] == ck["job"] and ck["config"] == R.sha256_config(G.basi(v))
              and trainer.ultimo_checkpoint(run) == Path(ck["percorso"]), "produzione")
        for nome in ("config.json", "ricetta.json"):
            esigi(P.sha256_file(run/nome) == produzione["registri"][nome], nome)
        stato = torch.load(run/"checkpoint/passo-008192/stato.pt", map_location="cpu", weights_only=True, mmap=True)
        w = U.load_file(str(Path(ck["percorso"])/"vl_adapter.safetensors"))
        esigi(stato["passo"] == 8192 and B.finiti(stato) and B.finiti(w) and w.keys() == base.keys()
              and all(t.dtype == torch.float32 and t.shape == base[n].shape for n,t in w.items()), "stato")
        for n, quanti in (("normuon", 6), ("adamw", 13)):
            esigi(stato["schedule"]["composto"][n]["last_epoch"] == 8192
                  and len(stato["ottimizzatore"]["composto"][n]["state"]) == quanti, "passo scheduler")
    return pesi


def controlla(lm, model, rep, ck):
    decoder = trainer.impronta_sintetica(trainer.impronta(lm))
    esigi(not lm.training and next(lm.parameters()).dtype == torch.bfloat16 and decoder == DECODER, "decoder puro")
    if model is None:
        esigi(ck == PURO, "riferimenti")
        return PURO
    prec = T.caricamento.precisione_effettiva(model)
    esigi(not model.training and all(R.controlli_precisione(model, rep, prec).values())
          and len(model.adapter_state_dict()) == 19 and T.impronta_adapter(model) == ck["tensori"]
          and set(model.projector_modules()) == {"principale", "8", "16"}
          and T.pilota.decoder_uguale(model, lm)["uguali"], "modello C3")
    return dict(decoder=decoder, adapter=ck["tensori"], precisione=prec,
                vision=trainer.impronta_sintetica(trainer.impronta(model.vision)))


@torch.no_grad()
def prepara(out):
    rows, piano, png, fonti = I.carica()
    pesi = sorgenti()
    lm = T.caricamento.carica_violetto("cpu")
    model, proc, rep = T.caricamento.costruisci(G.basi("S"), "cpu", adapter=H.I)
    model.eval()
    prova = controlla(lm, model, rep, pesi["I"])
    esigi(G.template(proc) == TEMPLATE, "template storico")
    model.remove_hooks()
    prefissi = I.statici(proc, rows, piano, png, fonti["immagini"])
    scrivi(out/"attese.jsonl", piano)
    P.write_new_json(out/"prefissi.json", prefissi)
    P.write_new_json(out/"fonti.json", fonti)
    esigi(leggi(out/"attese.jsonl") == piano and H.leggi(out/"prefissi.json") == prefissi, "sigillo")
    sigilla(out, programma=I.PROGRAMMA, pesi=pesi, modello_cpu=prova, template=TEMPLATE,
            blocchi=list(F.BLOCCHI), richieste=len(piano), seme=F.A.SEME)


def riuso(a, x, originale):
    """La diversa lettura autorizza una nuova chiamata. Un riferimento incoerente interrompe il blocco."""
    ref = originale["richiesta"]
    esigi(a["condizione"] in (Q.TESTO, *F.DINAMICHE) and a["modello"] == Q.TESTO
          and ref["blocco"] == "rif" and ref["condizione"] == Q.TESTO and originale["checkpoint"] == PURO
          and all(a[n] == ref[n] for n in ("pannello", "id", "modello", "limite", "immagine", "png"))
          and a["immagine"] is None and not originale["riuso"] and originale["g"], "origine riferimento")
    testo = {n: v for n, v in x.items() if n not in ("fonte", "soluzione")}
    y = originale["ingresso"]
    esigi(all(testo[n] == y[n] for n in y if n not in ("prompt", "ids")) and testo.keys() == y.keys()
          and y["decoder_sha"] == DECODER and y["modello"] == Q.TESTO, "contratto riferimento")
    if testo != y:
        esigi(a["condizione"] in F.DINAMICHE, "riferimento fisso")
        return None
    return dict(job=originale["job"], originale=impronta(originale), id=a["id"], condizione=Q.TESTO)


def salva(d, j, record):
    nome = d/f"{j:04}-{impronta(record)}.json"
    P.write_new_json(nome, record)
    esigi(H.leggi(nome) == record, "rilettura immediata")


def archivio(d, n, parziale=False):
    """Il rename atomico completa un record. I .tmp rimangono nel tentativo interrotto."""
    records = []
    for j, file in enumerate(sorted(d.glob("*.json"))):
        r = H.leggi(file)
        esigi(file.name == f"{j:04}-{impronta(r)}.json", "sequenza o impronta")
        records.append(r)
    esigi(len(records) == n or (parziale and len(records) < n), "numero record")
    return records


def esegui(attese, rows, png, immagini, prefissi, proc, ck, originali, job, *,
           modelli=None, destinazione=None, salvati=()):
    """Un'unica ricostruzione per generazione, ripresa e rilettura CPU."""
    esigi(G.template(proc) == TEMPLATE, "processore")
    if modelli is None:
        F.copertura(attese, salvati)
    else:
        F.copertura(attese[:len(salvati)], salvati)
        destinazione.mkdir()
    precedenti, risultati = {}, []
    for j, a in enumerate(attese):
        i, c = a["id"], a["condizione"]
        precedente = precedenti.setdefault(i, {})
        x = Q.prepara(rows[i], c, precedente)
        vis = a["immagine"] is not None
        vecchio = salvati[j] if j < len(salvati) else None
        r = dict(job=vecchio["job"] if vecchio else job, richiesta=a, ingresso=x, g=None, riuso=None,
                 checkpoint=ck if vis else PURO)
        if "prompt" in x:
            b, dettagli = I.codifica(proc, a, x["prompt"], png, immagini)
            if c not in F.DINAMICHE:
                esigi(dettagli == prefissi[i][c], "prefisso CPU")
            x.update(**dettagli, **TEMPLATE, decoder_sha=DECODER, modello=a["modello"], limite=a["limite"])
            if not vis and a["blocco"] != "rif":
                r["riuso"] = riuso(a, x, originali[i])
            if r["riuso"]:
                r["g"] = originali[i]["g"]
            elif vecchio:
                r["g"] = vecchio["g"]
            else:
                model, lm = modelli
                r["g"] = G.genera_una(model, lm, proc, b, vis, a["limite"])
            g = r["g"]
            esigi(g and g["prodotti"] == ({"fp32": 6} if vis else {}) and g["tempo_s"] >= 0
                  and g["picco_byte"] > 0 and g["riservata_byte"] >= g["picco_byte"], "contratto effettivo")
            r.update(G.dettagli_json(g, proc.tokenizer))
        G.rileggi(r, proc.tokenizer)
        if vecchio:
            esigi(r == vecchio, f"rilettura {j} {i} {c}")
        if modelli is not None:
            salva(destinazione, j, r)
            print(j, i, c, "ripresa" if vecchio else "riuso" if r["riuso"] else
                  r["g"]["passi"] if r["g"] else "astensione", flush=True)
        precedente[c] = r
        risultati.append(r)
    F.copertura(attese, risultati)
    return risultati


def contesto(pre, blocco, rif):
    info = indice_job(pre)
    rows, piano, png, fonti = I.carica()
    esigi(blocco in F.BLOCCHI and info["programma"] == I.PROGRAMMA and info["template"] == TEMPLATE
          and piano == leggi(OUT/pre/"attese.jsonl") and H.leggi(OUT/pre/"fonti.json") == fonti, "sigillo CPU")
    ck = checkpoint(blocco)
    esigi(ck == info["pesi"][blocco], "checkpoint")
    originali = {}
    if blocco not in ("I", "rif"):
        cert, rr = certificati(rif, pre, "rif")
        F.copertura([a for a in piano if a["blocco"] == "rif"], rr)
        originali = {r["richiesta"]["id"]:r for r in rr}
        esigi(len(originali) == 96 and cert["fisiche"] == 96, "96 riferimenti fisici")
    else:
        esigi(rif == "0", "nessun riferimento")
    attese = [a for a in piano if a["blocco"] == blocco]
    return (attese, rows, png, fonti["immagini"], H.leggi(OUT/pre/"prefissi.json")), ck, originali, info


def certificati(cpu, pre, blocco):
    cert = indice_job(cpu)
    job = cert["generazione"]
    idx = indice_job(job)
    esigi(cert["pre"] == idx["pre"] == pre and cert["blocco"] == idx["blocco"] == blocco
          and cert["indice"] == P.sha256_file(OUT/job/"indice.json"), "certificazione CPU")
    rr = archivio(OUT/job/"record", idx["totale"])
    esigi(impronta(rr) == cert["digest"] == idx["digest"], "digest archivio")
    return cert, rr


@torch.no_grad()
def genera(out, pre, blocco, rif, ripresa="0"):
    t = time.monotonic()
    dati, ck, originali, info = contesto(pre, blocco, rif)
    lm = T.caricamento.carica_violetto("cuda")
    if blocco == "rif":
        model, rep, proc = None, None, T.pilota.processore_cpu()
    else:
        cfg = G.basi("S" if blocco == "I" else blocco)
        model, proc, rep = T.caricamento.costruisci(cfg, "cuda", adapter=Path(ck["percorso"]))
        model.eval()
    prima = controlla(lm, model, rep, ck)
    if model is not None:
        esigi(prima["vision"] == info["modello_cpu"]["vision"], "encoder")
    parametri = dict(pre=pre, blocco=blocco, rif=rif, checkpoint=ck, sha=os.environ["C3_SHA"],
                     piano=impronta(dati[0]), prima=prima, template=TEMPLATE)
    salvati = []
    if ripresa != "0":
        esigi(ripresa.isdecimal() and not (OUT/ripresa/"indice.json").exists()
              and H.leggi(OUT/ripresa/"avvio.json") == parametri, "tentativo non riprendibile")
        salvati = archivio(OUT/ripresa/"record", len(dati[0]), parziale=True)
        esigi(all(r["job"] == ripresa for r in salvati), "job di origine")
    P.write_new_json(out/"avvio.json", parametri)
    carico = time.monotonic()-t
    rr = esegui(*dati, proc, ck, originali, out.name, modelli=(model, lm), destinazione=out/"record", salvati=salvati)
    dopo = controlla(lm, model, rep, ck)
    esigi(prima == dopo and ck == checkpoint(blocco), "pesi dopo")
    sigilla(out, pre=pre, blocco=blocco, rif=rif, ripresa=ripresa, recuperati=len(salvati), carico=carico,
            dopo=dopo, secondi=time.monotonic()-t, totale=len(rr), digest=impronta(rr))


def rileggi(out, job):
    idx = indice_job(job)
    pre, blocco, rif = (idx[k] for k in ("pre", "blocco", "rif"))
    dati, ck, originali, info = contesto(pre, blocco, rif)
    avvio = H.leggi(OUT/job/"avvio.json")
    esigi(avvio == dict(pre=pre, blocco=blocco, rif=rif, checkpoint=ck, sha=os.environ["C3_SHA"],
                        piano=impronta(dati[0]), prima=idx["dopo"], template=TEMPLATE), "avvio")
    originali_job = archivio(OUT/job/"record", idx["totale"])
    n = idx["recuperati"]
    esigi(all(r["job"] == (idx["ripresa"] if j < n else job) for j,r in enumerate(originali_job)), "origine")
    if n:
        esigi(archivio(OUT/idx["ripresa"]/"record", n) == originali_job[:n], "prefisso recuperato")
    rr = esegui(*dati, T.pilota.processore_cpu(), ck, originali, job, salvati=originali_job)
    esigi(impronta(rr) == idx["digest"], "digest")
    fisiche = sum(r["g"] is not None and not r["riuso"] for r in rr)
    sigilla(out, generazione=job, indice=P.sha256_file(OUT/job/"indice.json"), pre=pre, blocco=blocco, rif=rif,
            fisiche=fisiche, totale=len(rr), digest=impronta(rr))


def punteggio(out, pre, *certificati_cpu):
    """Primo accesso alle chiavi, dopo le sei certificazioni cieche."""
    info = indice_job(pre)
    rows, piano, _, fonti = I.carica()
    esigi(piano == leggi(OUT/pre/"attese.jsonl") and info["programma"] == I.PROGRAMMA, "piano")
    records, origini = [], {}
    for blocco, cpu in zip(F.BLOCCHI, certificati_cpu, strict=True):
        cert, rr = certificati(cpu, pre, blocco)
        esigi(cert["rif"] == ("0" if blocco in ("rif", "I") else certificati_cpu[0]), "riferimento diverso")
        records.extend(rr)
        origini[blocco] = dict(cpu=cpu, generazione=cert["generazione"], digest=cert["digest"])
    F.copertura(piano, records)
    esigi(sum(bool(r["riuso"]) and r["richiesta"]["condizione"] == Q.TESTO for r in records) == 288,
          "rinvii fissi")
    chiavi = {p: leggi(U.verificato("33485", f"chiavi/{p}.jsonl")) for p in F.PANNELLI}
    istanze = leggi(U.verificato("33485", "chiavi/istanze.jsonl"))
    k = F.verifica_chiavi(rows, chiavi, istanze, fonti["immagini"])
    voti, mm = F.correggi(records, chiavi, k)
    scrivi(out/"esiti.jsonl", voti)
    P.write_new_json(out/"mm-sviluppo.json", mm)
    esigi(leggi(out/"esiti.jsonl") == voti, "rilettura voti")
    sigilla(out, pre=pre, origini=origini, completo=True, logiche=len(voti), digest=impronta(voti))


def analisi(out, job):
    from limite_vl import prevenzione_analisi as L, prevenzione_diagnosi as D
    sha = "90db05d54646fc56383e831b9e5025226d592f02bfdfcae747dc4902e9f718fe"
    import json
    idx = json.loads(B.verificati(OUT/"33486/indice.json", sha))
    esigi(idx["job"] == "33486" and idx["riserve"] == U.INDICI["33485"] and idx["piano"] == 4096, "33486")
    geom = OUT/"33486/geometrie.jsonl"
    esigi(P.sha256_file(geom) == idx["file"][geom.name], "geometrie")
    chiavi = leggi(U.verificato("33485", "chiavi/finale.jsonl"))
    lunghi = {r["id"] for r in leggi(U.verificato("33485", "finale.jsonl")) if "integrata" in r["casi"]}
    strati = L.novita(leggi(geom), chiavi, lunghi)
    scrivi(out/"novita.jsonl", strati)
    info = indice_job(job)
    voti = leggi(OUT/job/"esiti.jsonl")
    esigi(info["completo"] and info["digest"] == impronta(voti) and len(voti) == 3680, "esiti CPU")
    pairs = list(L.coppie(voti, {r["famiglia"]:r for r in strati}))
    scrivi(out/"coppie.jsonl", pairs)
    scrivi(out/"confronti.jsonl", L.confronti(voti))
    scrivi(out/"percorsi.jsonl", L.percorsi(voti))
    scrivi(out/"riepilogo.jsonl", L.riepilogo(voti))
    primari = L.primari(voti, pairs)
    P.write_new_json(out/"primari.json", primari)
    esiti = {(r["braccio"],r["id"]):r for r in voti if r["condizione"] == "integrata"}
    k = {r["id"]:r for r in chiavi}
    verifiche = []
    for v in F.A.VARIANTI:
        _, rr = certificati(info["origini"][v]["cpu"], info["pre"], v)
        for r in rr:
            a = r["richiesta"]
            if a["condizione"] == "integrata":
                i = a["id"]
                d = D.analizza(r["g"]["testo"], k[i], esiti[v,i])
                verifiche.append(dict(braccio=v, id=i, job=r["job"], record=impronta(r), **d))
    esigi(len(verifiche) == 256, "diagnosi")
    scrivi(out/"passaggi.jsonl", verifiche)
    sigilla(out, punteggio=job, geometrie=sha, logiche=len(voti), completo=True)


def main(op, destinazione, *args):
    out = Path(destinazione)
    esigi(out == OUT/os.environ["SLURM_JOB_ID"] and P.code_identity()["commit"] == os.environ["C3_SHA"]
          and os.environ["SEED"] == str(F.A.SEME), "job")
    print(sys.executable, sys.version, torch.__version__, torch.version.cuda, "affinità", sorted(os.sched_getaffinity(0)))
    if op == "pv-finale-genera":
        esigi(torch.cuda.device_count() == 1 and "H100 NVL" in torch.cuda.get_device_name(), "H100 NVL")
        print(torch.cuda.get_device_properties(0))
    out.mkdir(parents=True)
    {"pv-finale-pre": prepara, "pv-finale-genera": genera, "pv-finale-rileggi": rileggi,
     "pv-finale-voti": punteggio, "pv-finale-analisi": analisi}[op](out, *args)


if __name__ == "__main__":
    main(*sys.argv[1:])
