"""Ingresso Slurm della diagnosi esplorativa C3. Piano CPU, blocchi GPU, verifica CPU."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch

import diagnosi_avvio as A
import diagnosi_nt as N
import diagnosi_piano as D
from diagnosi_piano import E, EOS, P, S, V, cpu, esigi, impronta, run
from limite_vl.generation import decode_until_eos


def leggi_piano(pre, sha):
    base = run.OUT / pre
    piano = cpu.leggi(base / "diagnosi-piano.json")
    esigi(piano["job_id"] == pre and piano["codice"]["commit"] == sha, "revisione piano")
    dati = {k: json.loads(run.verificati(base / (k+".json"), piano["file"][k])) for k in ("ingressi", "target")}
    dati["ingressi"] = E.indice_esatto(dati["ingressi"], dati["ingressi"])
    return piano, P.sha256_file(base / "diagnosi-piano.json"), dati


def copertura(piano, blocco, rows):
    m = blocco.split("-")[1]
    if blocco.startswith("figure"):
        attesi = [(r["id"], m, None) for r in piano["figure"]]
    else:
        attesi = [(r["id"], m, c) for r in piano["nt"] for c in r["celle"]]
        if blocco == piano["testo"]:
            attesi.extend((r["id"], "Violetto", "T") for r in piano["nt"])
    chiavi = [(r["id"], r["modello"], r.get("cella")) for r in rows]
    esigi(chiavi == attesi and len(set(chiavi)) == len(attesi), "copertura o ordine " + blocco)


@torch.no_grad()
def misura(out, sha, pre, blocco):
    esigi(torch.cuda.device_count() == 1 and "H100 NVL" in torch.cuda.get_device_name(), "GPU")
    piano, digest, dati = leggi_piano(pre, sha)
    esigi(blocco in piano["blocchi"], "blocco")
    m = blocco.split("-")[1]
    esigi(S.caricamento.pesi(run.definitiva("C")[0]["modello"]) == piano["pesi"], "pesi")
    torch.cuda.reset_peak_memory_stats()
    model, proc = D.carica(m, piano)
    prove = []
    if blocco == "figure-R":
        prove = N.pilota(model, proc, piano, dati["ingressi"])
        P.write_new_json(out / "collaudo.json", prove)
        print("Conforme il ripristino e l'identità di 000 su R e C", len(prove))
    f = A.figure if blocco.startswith("figure") else N.neutre
    gruppi = [f(model, proc, piano, **dati, m=m)]
    if blocco == piano["testo"]:
        gruppi.append(N.solo_testo(piano, **dati))
    path = out / "misure.jsonl"
    rows = []
    with path.open("x") as fh:
        for gruppo in gruppi:
            torch.cuda.synchronize()
            t = time.perf_counter()
            for row in gruppo:
                torch.cuda.synchronize()
                row.update(secondi=time.perf_counter()-t, picco=torch.cuda.max_memory_allocated())
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=fh, flush=True)
                rows.append(row)
                print(blocco, row["id"], row.get("cella"), row.get("libera", {}).get("arresto"), row["secondi"])
                t = time.perf_counter()
    copertura(piano, blocco, rows)
    esigi(D.tech.impronta_adapter(model) == piano["modelli"][m]["tensori"], "pesi mutati")
    return dict(pre=pre, piano=digest, blocco=blocco, righe=len(rows), misure=P.sha256_file(path),
                collaudo=prove, picco=torch.cuda.max_memory_allocated(), riservata=torch.cuda.max_memory_reserved())


def verifica_generazione(g, tok, budget, passi, prefisso):
    ids = g["token_ids"]
    testo, eos, n = decode_until_eos(tok, ids)
    stop = "eos" if eos else ("sonda" if budget == passi else "limite")
    esigi(ids and EOS not in ids[:-1] and len(ids) <= budget-len(prefisso)
          and (eos or len(ids) == budget-len(prefisso)) and g["prefisso"] == prefisso
          and (testo, eos, n, stop) == (g["testo"], g["eos"], g["token_generati"], g["arresto"])
          and decode_until_eos(tok, prefisso+ids)[0] == g["ricostruita"]
          and [(d["argmax"], d["stop"]) for d in g["decisioni"]] == [(i, i == EOS) for i in ids[:passi]],
          "testo, decisioni o arresto")


def vota(k, g):
    return E.giudica(k, g["ricostruita"], not g["eos"])["punteggio"]


def contrasti(nt, piano):
    out = []
    for r in piano["nt"]:
        x = r["id"]
        a, b = (nt[x, m, "000"] for m in "RC")
        esigi(a["riferimento"] == b["riferimento"] and
              all(a["libera"][k] == b["libera"][k] for k in ("token_ids", "decisioni", "arresto")), "000 R/C")
        for m in "RC":
            for c in D.CELLE:
                for j, bit in enumerate(c):
                    if bit == "0":
                        continue
                    d = c[:j]+"0"+c[j+1:]
                    attiva, sost = (nt[x, m, i] for i in (c, d))
                    def media(row):
                        return row["riferimento"]["segmenti"]["totale"]["media"]
                    out.append(dict(id=x, modello=m, tipo=r["tipo"], da=c, a=d, componente=piano["bit"][j],
                                    delta_nll=media(sost)-media(attiva),
                                    delta_breve=int(sost["breve"])-int(attiva["breve"])))
    return out


def valida(out, sha, pre, *jobs):
    piano, digest, dati = leggi_piano(pre, sha)
    esigi(D.verifica_modelli() == (piano["modelli"], piano["pesi"]), "provenienza finale")
    keys = E.indice_esatto(json.loads(run.verificati(run.OUT/pre/"chiavi.json", piano["file"]["chiavi"])),
                           list(dati["ingressi"].values()))
    tok = D.pilota.processore_cpu().tokenizer
    fig = {r["id"]: r for r in piano["figure"]}
    nt = {r["id"]: r for r in piano["nt"]}
    esigi(len(fig) == 144 and len(nt) == 32 and len(keys) == 208, "campioni")
    storici = {(m, r["id"]): r for m in "RBC" for r in D.predizioni(m)}
    tabella, punteggi, coppie = {}, [], []
    for blocco, job in zip(piano["blocchi"], jobs, strict=True):
        base = run.OUT / job
        rep = cpu.leggi(base / "diagnosi-gpu.json")
        esigi(rep["job_id"] == job and rep["pre"] == pre and rep["blocco"] == blocco and rep["piano"] == digest
              and rep["codice"]["commit"] == sha and (blocco != "figure-R" or len(rep["collaudo"]) == 4), job)
        rows = S.jsonl(run.verificati(base / "misure.jsonl", rep["misure"]))
        copertura(piano, blocco, rows)
        for row in rows:
            x, m, c = row["id"], row["modello"], row.get("cella")
            tabella[x, m, c] = row
            ref, t = row["riferimento"], dati["target"][x]
            esigi(run.finiti(row) and A.per_segmento(ref["nll"], t["segmenti"]) == ref["segmenti"], "segmenti")
            if c == "T":
                continue
            g = row["libera"]
            if c is None:
                r = fig[x]
                train = r["split"] == "train"
                verifica_generazione(g, tok, 512 if train else 5, 5, [])
                esigi(("imposta" in row) == r["prefisso"] and "f" in g["decisioni"][0]
                      and impronta(t) == r["riferimento"], "figura")
                if not train:
                    p = storici[m, x]
                    A.riscontro(g, p)
                    esigi(impronta(p) == g["archivio"], "libera")
                    g = dict(p, ricostruita=p["testo"])
                k = keys[x, "figura"]
                s = dict(id=x, modello=m, libera=vota(k, g))
                if r["prefisso"]:
                    h = row["imposta"]
                    verifica_generazione(h, tok, 512, 5, piano["prefisso"])
                    s["imposta"] = vota(k, h)
                punteggi.append(s)
            else:
                r = nt[x]
                verifica_generazione(g, tok, 8 if c == "111" else r["limite"], 8, [])
                if c == "111":
                    A.riscontro(g, storici[m, x])
                    esigi(g["eos"], "NT storico")
                row["breve"] = g["eos"] and g["token_generati"] <= 4
                s = dict(id=x, modello=m, cella=c, breve=row["breve"])
                if r["lunga"]:
                    esigi(g["arresto"] != "sonda", "NT lungo")
                    s["libera"] = vota(keys[x, V.NT], g)
                punteggi.append(s)
    for f, r in piano["coppie"].items():
        for m in "RBC":
            s = dict(famiglia=f, modello=m, **r)
            if r["allineata"]:
                a, b = [tabella[x, m, None]["riferimento"]["margine"] for x in r["ids"]]
                s.update(margini=[a, b], variazione=b-a, orientata=a > 0 > b, pari=a == 0 or b == 0)
            coppie.append(s)
    contr = contrasti(tabella, piano)
    esigi((len(tabella), len(punteggi), len(coppie), len(contr)) == (976, 944, 192, 768), "copertura totale")
    files = {}
    for nome, righe in (("punteggi", punteggi), ("coppie", coppie), ("contrasti", contr)):
        file = out / (nome+".jsonl")
        cpu.W.scrivi(file, righe)
        files[nome] = P.sha256_file(file)
    return dict(pre=pre, piano=digest, blocchi=dict(zip(piano["blocchi"], jobs)), file=files,
                figure=len(fig)*3, nt=len(nt)*16, testo=len(nt), contrasti=len(contr))


def main(op, path, *args):
    D.pilota.nel_job(op)
    out = Path(path)
    esigi(out == run.OUT / os.environ["SLURM_JOB_ID"] and all(a.isdecimal() for a in
          (args[:1] if op == "diagnosi-gpu" else args)), "parametri")
    out.mkdir(parents=True)
    gpu = op == "diagnosi-gpu"
    esigi(gpu or not os.environ.get("SLURM_JOB_GPUS"), "solo CPU")
    sha = P.code_identity()["commit"]
    start = time.perf_counter()
    if op == "diagnosi-piano":
        esigi(not args, "argomenti")
        rep = D.piano_cpu(out)
    else:
        rep = {"diagnosi-gpu": misura, "diagnosi-verifica": valida}[op](out, sha, *args)
    esigi(gpu or not torch.cuda.is_initialized(), "CUDA")
    rep.update(cpu.trainer.identita(None, None, con_gpu=gpu), secondi=time.perf_counter()-start)
    esigi(rep["codice"]["commit"] == sha, "SHA mutato")
    P.write_new_json(out / (op+".json"), rep)
    print("Conforme", op, out, rep["secondi"])


if __name__ == "__main__":
    main(*sys.argv[1:])
