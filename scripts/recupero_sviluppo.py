"""Sviluppo C3. Verifica cieca dei prompt, generazione per modello, correzione CPU separata."""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

import torch

import recupero_run as run
import recupero_tecnico as tech
from limite_vl import (caricamento, f1_dati as F, mm_punteggio, pilota1_dati as D, provenance as P,
                       recupero_pannelli as V, recupero_valutazione as E, ricetta, riferimento_c3 as R)
from limite_vl.generation import left_pad
from limite_vl.recupero_c3 import VARIANTI, esigi, impronta

cpu, pilota = tech.cpu, tech.pilota
PAC, OUT = cpu.PAC, run.OUT
ISTANZE = "1e418fca47b6835553ccd4dbba8b684b35ad8aa646a27cff40f413aba5e7bea4"
PROGRAMMA = "968afe03096a9d011a5e1e0b0dc3474ed76173ab3996d645b59d7b030da378ef"
MODELLI = "595b0e4abdd9eb982c5099b816457132d33166650ca4b8b08ed72a01e0067626"
MM = "mm-sviluppo"
NOMI = ("Violetto", "R", *VARIANTI)


def jsonl(raw):
    return [json.loads(line) for line in raw.splitlines()]


def file_pac(idx, nome):
    return run.verificati(PAC / nome, idx["file"][nome])


def storico():
    return json.loads(run.verificati(OUT / "33403/modelli.json", MODELLI))


def ingressi_mm(idx):
    """I 64 ID del 33401 nell'ordine fissato, con domanda e PNG originali."""
    ref = idx["conservazione"]
    mm = Path(ref["originale"])
    man = F.leggi_manifest(mm, ref["manifest"])
    f, tar = F.file_pacchetto(MM)
    byte = {}
    F.verifica_file(mm, [f, tar], man, byte)
    vis = D.ingressi_valutazione(PAC / "sviluppo/mm.jsonl", file_pac(idx, "sviluppo/mm.jsonl"))
    ids = {i["id"] for i in vis}
    esigi(len(ids) == 64 and vis == [i for i in D.ingressi_valutazione(mm / f, byte[f]) if i["id"] in ids],
          "ingressi mm-1")
    png = D.immagini_tar(mm / tar, {i["immagine"] for i in vis}, byte[tar])
    return [dict(id=i["id"], condizione=MM, testo=i["domanda"], immagine=i["immagine"], limite=32)
            for i in vis], png


def ingressi(idx):
    """Non accede a istanze, chiavi o target. Un solo dizionario di byte per tutti i percorsi."""
    rows = jsonl(file_pac(idx, "sviluppo/ingressi.jsonl"))
    esigi(Counter(i["condizione"] for i in rows) == V.CONTEGGI, "condizioni")
    mm, immagini = ingressi_mm(idx)
    rows.extend(mm)
    cal = [i for i in jsonl(file_pac(idx, "tecnico/ingressi.jsonl")) if i["condizione"] == V.NT]
    prog = json.loads(run.verificati(OUT / "33403/programma.json", PROGRAMMA))
    for m in ("I", "R"):
        esigi([[i["id"], i["condizione"], i["limite"]] for i in cal] ==
              [x for x in prog[m] if x[1] == V.NT] and len(cal) == 8, "NT 33403")
    for sub, elenco in (("sviluppo", rows), ("tecnico", cal)):
        for i in elenco:
            esigi(set(i) == {"id", "condizione", "testo", "immagine", "limite"}
                  and i["limite"] == V.LIMITI[i["condizione"]], "schema ingresso")
        for img in {i["immagine"] for i in elenco if i["immagine"] and i["condizione"] != MM}:
            raw = file_pac(idx, sub + "/" + img)
            esigi(immagini.setdefault(img, raw) == raw, "collisione PNG")
    E.indice_esatto(rows + cal, rows + cal)
    return rows, cal, immagini


def casi(rows, cal, nome):
    esigi(nome in NOMI, "modello")
    yield "sviluppo", [i for i in rows if (i["condizione"] == V.T) == (nome == "Violetto")]
    if nome in VARIANTI:
        yield "tecnico", cal


def programma(proc, rows, immagini):
    out = []
    for i in rows:
        img = i["immagine"]
        ex = (pilota.esempio_violetto(proc, i["testo"]) if i["condizione"] == V.T else
              pilota.esempio_c3(proc, immagini[img], i["testo"]))
        ids = left_pad([ex])["input_ids"][0].tolist()
        esigi(ids[-2:] == [151665, 151666], "prefill")
        out.append(dict(id=i["id"], condizione=i["condizione"], limite=i["limite"], ingresso=impronta(i),
                        png=D.sha256_bytes(immagini[img]) if img else None, prompt_ids=ids))
    return out


def valida_chiavi(rows, keys):
    k = E.indice_esatto(keys, rows)
    for i in rows:
        esigi(k[i["id"], i["condizione"]]["ingresso"] == impronta(i), "chiave e ingresso")
    return k


def chiavi(idx, rows, cal, immagini):
    """Riscontro indipendente con le istanze e il pacchetto nativo, solo su CPU."""
    ist = jsonl(run.verificati(Path(idx["origine"]) / "istanze.jsonl", ISTANZE))
    keys = jsonl(file_pac(idx, "chiavi/sviluppo.jsonl"))
    tecniche = jsonl(file_pac(idx, "chiavi/tecnico.jsonl"))
    for sub, elenco in ((False, keys), (True, tecniche)):
        originali = [k for _, k in V.pannelli(ist, sub)]
        esigi(elenco == originali, "famiglia, tipo, membro o gold")
    tecniche = [k for k in tecniche if k["condizione"] == V.NT]
    native = jsonl(file_pac(idx, "chiavi/mm.jsonl"))
    mm = Path(idx["conservazione"]["originale"])
    base = mm.with_name("mm-1-chiave")
    man = F.leggi_manifest(mm, idx["conservazione"]["manifest"])
    raw = {}
    file = MM + "/chiave.jsonl"
    F.sha256_registrati(base, man, [file], "mm-1", raw, campo="file_chiave")
    ids = {k["id"] for k in native}
    esigi(native == [k for k in jsonl(raw[file]) if k["id"] in ids] and
          mm_punteggio.verifica_chiave(native) == dict(righe=64, coppie=31), "chiavi mm-1")
    for i, k in zip([i for i in rows if i["condizione"] == MM], native, strict=True):
        esigi((i["id"], i["testo"], i["immagine"]) == (k["id"], k["domanda"], k["immagine"])
              and k["sha256"] == D.sha256_bytes(immagini[i["immagine"]]), "chiave mm-1")
        keys.append(dict(id=k["id"], condizione=MM, famiglia=k["famiglia"], tipo=k["compito"],
                         membro=k["variante"], ingresso=impronta(i), originale=k))
    keys.extend(tecniche)
    return valida_chiavi(rows + cal, keys), E.piano_analisi(ist, keys)


def pannelli(out):
    idx = run.indice()
    esigi(idx["istanze"] == ISTANZE and idx["limiti"] == V.LIMITI, "indice")
    for f, sha in idx["file"].items():
        esigi(P.sha256_file(PAC / f) == sha, f)
    for v in VARIANTI:
        run.verificati(OUT / f"33402/{v}/piano.tsv", run.PIANO)
    origine = run.riferimento()
    esigi(origine == storico()["modelli"]["R"]["tensori"], "R")
    rows, cal, png = ingressi(idx)
    proc = pilota.processore_cpu()
    prog = programma(proc, rows + cal, png)
    for m in ("I", "R"):
        raw = run.verificati(OUT / f"33403/predizioni-{m}.jsonl", storico()["predizioni"][m])
        nt = [p for p in jsonl(raw) if p["condizione"] == V.NT]
        for p, q in zip(nt, prog[len(rows):], strict=True):
            esigi(all(p[k] == q[k] for k in ("id", "ingresso", "prompt_ids")), "prompt NT tecnico")
    # Esercita anche il decoder del tokenizer e la chiusura del prefill.
    esigi(proc.tokenizer.decode(prog[0]["prompt_ids"][-2:]) == "<think></think>", "tokenizer")
    keys, analisi = chiavi(idx, rows, cal, png)
    esigi(len(keys) == len(prog) == 488, "pannelli")
    P.write_new_json(out / "analisi.json", analisi)
    P.write_new_json(out / "programma.json", prog)
    return dict(indice=cpu.INDICE, istanze=ISTANZE, origine=origine, piano=run.PIANO,
                programma=P.sha256_file(out / "programma.json"), analisi=P.sha256_file(out / "analisi.json"),
                sviluppo=Counter(i["condizione"] for i in rows), tecnici=len(cal))


def preliminari(job):
    root = OUT / job
    rep = cpu.leggi(root / "pannelli.json")
    esigi(rep["job_id"] == job and rep["indice"] == cpu.INDICE and rep["piano"] == run.PIANO, "verifica pannelli")
    return json.loads(run.verificati(root / "programma.json", rep["programma"]))


def identita(nome, job):
    modelli = storico()["modelli"]
    if nome in ("R", "Violetto"):
        esigi(job == "33403", "riferimento storico")
        return modelli[nome]
    prova, _, _ = run.verifica_produzione(nome, job)
    return dict(nome=nome, percorso=prova["checkpoint"], precisioni=modelli["R"]["precisioni"],
                **{k: prova[k] for k in ("job", "ricetta", "adapter", "config", "vl_config", "tensori")})


def inferenza(out, pre, nome, job):
    esigi(torch.cuda.device_count() == 1 and "H100 NVL" in torch.cuda.get_device_name(), "H100 NVL")
    rows, cal, png = ingressi(run.indice())
    attesi = E.indice_esatto(preliminari(pre), rows + cal)
    attesa = identita(nome, job)
    r = run.definitiva("A" if nome in ("R", "Violetto") else nome)[0]
    pesi = caricamento.pesi(r["modello"])
    ricetta.controlla_pesi(r, pesi)
    if nome == "Violetto":
        lm = caricamento.carica_violetto("cuda")
        model, proc = None, pilota.processore_cpu()
        esigi(next(lm.parameters()).dtype == torch.bfloat16, "Violetto")
        ident = dict(nome=nome, pesi=r["modello"]["pesi_sha256"]["violetto"],
                     snapshot=str(caricamento.snapshot_violetto()))
    else:
        cfg = R.config_valutazione()[0] if nome == "R" else ricetta.config_trainer(r)
        model, proc, ident = tech.carica(nome, Path(attesa["percorso"]), attesa["adapter"], cfg, "cuda", job=job)
        lm = model.language_model
    esigi(ident == attesa, "modello caricato")
    files = {}
    for sub, elenco in casi(rows, cal, nome):
        path = out / (sub + ".jsonl")
        with path.open("x") as fh:
            for i in elenco:
                ref = attesi[i["id"], i["condizione"]]
                esigi(programma(proc, [i], png)[0] == ref, "prompt CPU/GPU")
                p = tech.predici(model, lm, proc, ident, i, "cuda", sorgente=png)
                esigi(p["prompt_ids"] == ref["prompt_ids"] and p["argmax"] == p["primo"], "generazione")
                p.update(limite=i["limite"], png=ref["png"], domanda=i["testo"])
                print(json.dumps(p, ensure_ascii=False), file=fh, flush=True)
                print(sub, nome, i["id"], p["arresto"], p["token_generati"], p["tempo_s"])
        files[sub] = P.sha256_file(path)
    esigi(attesa == identita(nome, job) and pesi == caricamento.pesi(r["modello"]), "sorgenti mutate")
    return dict(modello=ident, pre=pre, pesi=pesi, file=files)


def punteggio(out, pre, *jobs):
    rows, cal, png = ingressi(run.indice())
    proc = pilota.processore_cpu()
    prog = programma(proc, rows + cal, png)
    esigi(prog == preliminari(pre), "programma")
    prompts = E.indice_esatto(prog, rows + cal)
    keys, analisi = chiavi(run.indice(), rows, cal, png)
    esigi(analisi == cpu.leggi(OUT / pre / "analisi.json"), "piano di analisi")
    risultati, tecnici, mm = {}, {}, {}
    for nome, job in zip(NOMI, jobs, strict=True):
        root = OUT / job
        rep = cpu.leggi(root / "inferenza.json")
        ident = identita(nome, rep["modello"]["job"] if nome in VARIANTI else "33403")
        esigi(rep["job_id"] == job and rep["pre"] == pre and rep["modello"] == ident
              and rep["codice"]["commit"] == P.code_identity()["commit"], "provenienza inferenza")
        for sub, elenco in casi(rows, cal, nome):
            preds = jsonl(run.verificati(root / (sub + ".jsonl"), rep["file"][sub]))
            dati = E.indice_esatto(preds, elenco)
            esiti = []
            for i in elenco:
                k = i["id"], i["condizione"]
                p = dati[k]
                esigi(p["png"] == prompts[k]["png"] and p["domanda"] == i["testo"] and p["limite"] == i["limite"]
                      and p["solo_decoder"] == (nome == "Violetto") and p["primo"] == p["argmax"] == p["token_ids"][0]
                      and run.finiti(p), "metadati predizione")
                s = E.valida_predizione(p, i, keys[k], ident, prompts[k]["prompt_ids"], proc.tokenizer)
                esiti.append(dict(**s, sha_predizione=impronta(p), modello=nome, **{c: p[c] for c in (
                    "eos", "token_generati", "tempo_s", "ttft_s", "picco_byte", "p_eos", "rango_eos")}))
            if sub == "tecnico":
                tecnici[nome] = esiti
            else:
                risultati[nome] = esiti
                if nome != "Violetto":
                    mm[nome] = [p for p in preds if p["condizione"] == MM]
    esigi(sum(map(len, risultati.values())) == 1824 and sum(map(len, tecnici.values())) == 24, "copertura")
    fam = {n: E.famiglie(risultati[n]) for n in "RABC"}
    native = [k["originale"] for k in keys.values() if k["condizione"] == MM]
    for nome in "RABC":
        P.write_new_json(out / f"mm-{nome}.json", E.esiti_mm(native, mm[nome]))
    nt = {n: E.conservati(risultati["Violetto"], risultati[n]) for n in "RABC"}
    P.write_new_json(out / "tecnici.json", tecnici)
    P.write_new_json(out / "famiglie.json", fam)
    P.write_new_json(out / "confronti.json", {c: E.confronti(fam, c) for c in (
        "figura", "parziale", "invarianza", "ordinata")})
    P.write_new_json(out / "conservati.json", nt)
    cpu.W.scrivi(out / "per_id.jsonl", [s for rows_m in risultati.values() for s in rows_m])
    return dict(primario=E.primario(fam), T_NT={n: E.quota_conservati(rs) for n, rs in nt.items()},
                inferenze=dict(zip(NOMI, jobs)), pre=pre)


def main(op, out, *args):
    pilota.nel_job(op)
    gpu = op == "inferenza"
    if not gpu:
        esigi(not os.environ.get("SLURM_JOB_GPUS"), "solo CPU")
    out = Path(out)
    esigi(out == OUT / os.environ["SLURM_JOB_ID"], "destinazione")
    out.mkdir(parents=True)
    if op == "esito":
        rep = run.controlla_esito(*args)
    elif op == "ricette":
        rep = run.controlla_ricette(args)
    else:
        rep = {"pannelli": pannelli, "inferenza": inferenza, "punteggio": punteggio}[op](out, *args)
    esigi(gpu or not torch.cuda.is_initialized(), "CUDA")
    rep.update(cpu.trainer.identita(None, None, con_gpu=gpu))
    P.write_new_json(out / (op + ".json"), rep)
    print("Conforme", op, out, rep.get("primario", ""))


if __name__ == "__main__":
    main(*sys.argv[1:])
