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
import diagnosi_rami as B
import diagnosi_piano as D
from diagnosi_piano import E, EOS, P, S, V, cpu, esigi, impronta, run
from limite_vl.generation import decode_until_eos


def leggi_piano(pre, sha):
    base = run.OUT / pre
    piano = cpu.leggi(base / "diagnosi-piano.json")
    if pre == "33455":
        esigi(P.sha256_file(base / "diagnosi-piano.json") == DIGEST, "piano congelato")
        sha = ORIGINALE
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
def misura(out, sha, pre, blocco, *, rami=False):
    esigi(torch.cuda.device_count() == 1 and "H100 NVL" in torch.cuda.get_device_name(), "GPU")
    piano, digest, dati = (B.leggi_piano if rami else leggi_piano)(pre, sha)
    esigi(blocco in piano["blocchi"], "blocco")
    esigi(S.caricamento.pesi(run.definitiva("C")[0]["modello"]) == piano["pesi"], "pesi")
    torch.cuda.reset_peak_memory_stats()
    prove, impronte = [], {}
    if rami:
        ingressi = E.indice_esatto(dati["ingressi"], dati["ingressi"])
        attesi = [r for r in dati["attesi"] if r["blocco"] == blocco]
        if blocco == "collaudo":
            for m in "CR":
                model, proc = D.carica(m, piano)
                impronte[m] = B.impronte(model, piano["modelli"][m])
                prove.extend(B.collaudo(model, proc, piano, ingressi, m))
                esigi(impronte[m] == B.impronte(model, piano["modelli"][m]), "pesi collaudo")
                del model, proc
            return dict(pre=pre, piano=digest, blocco=blocco, collaudo=prove, impronte=impronte,
                        picco=torch.cuda.max_memory_allocated(), riservata=torch.cuda.max_memory_reserved())
    m = blocco.split("-")[1]
    model, proc = D.carica(m, piano)
    if blocco == "figure-R":
        prove = N.pilota(model, proc, piano, dati["ingressi"])
        P.write_new_json(out / "collaudo.json", prove)
        print("Conforme il ripristino e l'identità di 000 su R e C", len(prove))
    if rami:
        impronte[m] = B.impronte(model, piano["modelli"][m])
        esigi(attesi and all(r["modello"] == m for r in attesi), "partizione")
        gruppi = [B.misure(model, proc, piano, ingressi, dati["target"], attesi)]
    else:
        f = A.figure if blocco.startswith("figure") else N.neutre
        gruppi = [f(model, proc, piano, **dati, m=m)]
    if not rami and blocco == piano["testo"]:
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
                print(blocco, row["id"], row.get("assetto", row.get("cella")), row.get("compito"),
                      row.get("valore", row.get("libera", {})).get("arresto"), row["secondi"])
                t = time.perf_counter()
    if rami:
        B.copertura(attesi, rows)
        esigi(impronte[m] == B.impronte(model, piano["modelli"][m]), "pesi mutati")
    else:
        copertura(piano, blocco, rows)
        esigi(D.tech.impronta_adapter(model) == piano["modelli"][m]["tensori"], "pesi mutati")
    return dict(pre=pre, piano=digest, blocco=blocco, righe=len(rows), misure=P.sha256_file(path), impronte=impronte,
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
    recupero = {}
    if pre == "33455":
        esigi(jobs[:3] == ("33456", "33457", "33458") and len(jobs) == 6, "ripresa")
        jobs, aggiunta = jobs[:-1], jobs[-1]
    for blocco, job in zip(piano["blocchi"], jobs, strict=True):
        eseguito = ORIGINALE if pre == "33455" and blocco.startswith("figure-") else sha
        base = run.OUT / job
        rep = cpu.leggi(base / "diagnosi-gpu.json")
        esigi(rep["job_id"] == job and rep["pre"] == pre and rep["blocco"] == blocco and rep["piano"] == digest
              and rep["codice"]["commit"] == eseguito and (blocco != "figure-R" or len(rep["collaudo"]) == 4), job)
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
    if pre == "33455":
        extra, recupero = verifica_segni(sha, pre, aggiunta, tabella)
        for f, info in extra.items():
            piano["coppie"][f].pop("motivo")
            piano["coppie"][f].update(info, recupero=aggiunta)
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
    return dict(pre=pre, piano=digest, blocchi=dict(zip(piano["blocchi"], jobs)), file=files, recupero=recupero,
                figure=len(fig)*3, nt=len(nt)*16, testo=len(nt), contrasti=len(contr))


# Completamento del solo margine BPE escluso dal filtro iniziale. Il piano originale rimane immutato.
ORIGINALE = "31d400c7d3b589fcb9a1d5a0bd27b6ab66fe5034"
DIGEST = "bda8e3df58bacd0782e2332a9bca11d4741f3779c445365300a8ccb6cfd75bef"


def piano_segni(pre):
    piano, digest, dati = leggi_piano(pre, ORIGINALE)
    esigi(pre == "33455" and digest == DIGEST, "piano di origine")
    ist = S.jsonl(run.verificati(Path(run.indice()["origine"]) / "istanze.jsonl", S.ISTANZE))
    fig = {(r["famiglia"], r["membro"]): r for r in ist if r["split"] == "fig"}
    mancanti = {}
    for fam, c in piano["coppie"].items():
        if c["allineata"]:
            continue
        a, b = [D.G.da_specifica(fig[fam, i]["specifica"]) for i in (0, 1)]
        ta, tb = [dati["target"][x] for x in c["ids"]]
        info = D.alternativa(a, b, c["tipo"], ta, tb)
        esigi(info["allineata"] and set(info["token"]) == {220, 481}, "confine del segno")
        mancanti[fam] = dict(info, ids=c["ids"], tipo=c["tipo"])
    esigi(len(mancanti) == 21, "copertura delle sole omissioni")
    return piano, dati, mancanti


def controllo_b(model, proc, piano, dati):
    """Solo il primo bivio dopo il medesimo prefisso spontaneo o imposto. Nessun testo nuovo."""
    base = run.OUT / "33457"
    gpu = cpu.leggi(base / "diagnosi-gpu.json")
    esigi(gpu["piano"] == DIGEST and gpu["codice"]["commit"] == ORIGINALE, "B")
    righe = S.jsonl(run.verificati(base / "misure.jsonl", gpu["misure"]))
    copertura(piano, "figure-B", righe)
    vecchie = {r["id"]: r for r in D.predizioni("B") if r["condizione"] == "figura"}
    pref = piano["prefisso"]
    prove = []
    for r in righe:
        x = r["id"]
        h = r.get("imposta", {})
        if not h.get("stessa_partenza") or h["suffisso_identico"]:
            continue
        a, b = vecchie.get(x, r["libera"])["token_ids"], pref+h["token_ids"]
        j = next(i for i, (l, k) in enumerate(zip(a, b)) if l != k)
        esigi(j >= len(pref), "storia comune B")
        batch = A.lotto(proc, dati["ingressi"][x, "figura"])
        ultimi = []
        def leggi(mod, args, output):
            ultimi[:] = [output.logits[0, -1].float().clone()]
        logits = []
        for f, ids in (([], a), (pref, b)):
            with model.language_model.register_forward_hook(leggi):
                g = D.pilota.genera(model, A.estendi(batch, f), True, j+1-len(f), proc.tokenizer)
            esigi(f+g["token_ids"] == ids[:j+1] and int(ultimi[0].argmax()) == ids[j], "stesso percorso B")
            logits.append(ultimi[0])
        full = N.prefill(model, A.estendi(batch, a[:j]))
        prove.append(dict(id=x, indice=j, prefisso=a[:j], percorsi=A.confronto(*logits),
                          libera=A.confronto(logits[0], full), imposta=A.confronto(logits[1], full)))
    return prove


@torch.no_grad()
def segni(out, pre):
    esigi(torch.cuda.device_count() == 1 and "H100 NVL" in torch.cuda.get_device_name(), "GPU")
    piano, dati, mancanti = piano_segni(pre)
    P.write_new_json(out / "segni.json", mancanti)
    esigi(S.caricamento.pesi(run.definitiva("C")[0]["modello"]) == piano["pesi"], "pesi")
    path = out / "margini.jsonl"
    with path.open("x") as fh:
        for m in "RBC":
            model, proc = D.carica(m, piano)
            for k, (f, info) in enumerate(mancanti.items()):
                j = info["indice"]
                a, b = info["token"]
                for i, x in enumerate(info["ids"]):
                    batch = A.lotto(proc, dati["ingressi"][x, "figura"])
                    ids = dati["target"][x]["ids"]
                    h, proj = A.stati(model, A.estendi(batch, ids), True)
                    # Stessa forma della proiezione originale per confrontare la NLL a parità di kernel.
                    start = (j // 32)*32
                    pos = batch["input_ids"].shape[1]-1+start
                    z = proj(h[:, pos:pos+32])[0, j-start].float().clone()
                    row = dict(id=x, famiglia=f, modello=m, membro=i, logit=z[[a, b]].tolist(),
                               margine=float(z[a]-z[b]), nll=float(-z.log_softmax(-1)[ids[j]]))
                    if k == 0:
                        h, proj = A.stati(model, A.estendi(batch, ids[:j]), True)
                        q = proj(h[:, -1:])[0, 0].float()
                        row.update(troncato=A.confronto(z, q), margine_troncato=float(q[a]-q[b]))
                    print(json.dumps(row, allow_nan=False), file=fh, flush=True)
            esigi(D.tech.impronta_adapter(model) == piano["modelli"][m]["tensori"], "pesi")
            print("Segni", m, len(mancanti))
            if m == "B":
                prove = controllo_b(model, proc, piano, dati)
            del model, proc, proj, h
    return dict(pre=pre, piano=DIGEST, origine=ORIGINALE, controllo_b=prove, misure=P.sha256_file(path),
                selezione=P.sha256_file(out / "segni.json"), picco=torch.cuda.max_memory_allocated(),
                riservata=torch.cuda.max_memory_reserved())


def verifica_segni(sha, pre, job, tabella):
    _, _, mancanti = piano_segni(pre)
    rep = cpu.leggi(run.OUT / job / "diagnosi-gpu.json")
    esigi(rep["job_id"] == job and rep["codice"]["commit"] == sha and rep["piano"] == DIGEST
          and json.loads(run.verificati(run.OUT / job / "segni.json", rep["selezione"])) == mancanti, "origine")
    rows = S.jsonl(run.verificati(run.OUT / job / "margini.jsonl", rep["misure"]))
    attesi = [(m, f, i, x) for m in "RBC" for f, c in mancanti.items() for i, x in enumerate(c["ids"])]
    esigi([(r["modello"], r["famiglia"], r["membro"], r["id"]) for r in rows] == attesi, "copertura")
    discordanti = [x for (x, m, _), r in tabella.items()
                   if m == "B" and r.get("imposta", {}).get("suffisso_identico") is False]
    esigi([r["id"] for r in rep["controllo_b"]] == discordanti, "controprova B")
    scarti = []
    for r in rows:
        ref = tabella[r["id"], r["modello"], None]["riferimento"]
        j = mancanti[r["famiglia"]]["indice"]
        scarti.append(abs(r["nll"]-ref["nll"][j]))
        esigi("margine" not in ref, "margine già presente")
        ref.update(margine=r["margine"], logit=r["logit"])
    esigi(len(scarti) == 126 and max(scarti) < 1e-5, "NLL del token già misurato")
    return mancanti, dict(job=job, scarto_max=max(scarti), controllo_b=len(discordanti))


def main(op, path, *args):
    D.pilota.nel_job(op)
    out = Path(path)
    gpu = op in ("diagnosi-gpu", "rami-gpu")
    esigi(out == run.OUT / os.environ["SLURM_JOB_ID"] and all(a.isdecimal() for a in
          (args[:1] if gpu else args)), "parametri")
    out.mkdir(parents=True)
    esigi(gpu or not os.environ.get("SLURM_JOB_GPUS"), "solo CPU")
    sha = P.code_identity()["commit"]
    start = time.perf_counter()
    if op == "rami-piano":
        esigi(not args, "argomenti")
        rep = B.piano_cpu(out)
    elif op == "rami-gpu":
        rep = misura(out, sha, *args, rami=True)
    elif op == "rami-verifica":
        from diagnosi_esiti import valida as verifica_rami
        rep = verifica_rami(out, sha, *args)
    elif gpu and args == ("33455", "segni"):
        rep = segni(out, args[0])
    elif op == "diagnosi-piano":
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
