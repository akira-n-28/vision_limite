"""Vincoli dei tre run di recupero. Nessuna costruzione del modello o scrittura nei run."""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

import recupero_verifica as cpu
from limite_vl import provenance as P, ricetta, riferimento_c3 as R, valutazione_run as VR
from limite_vl.recupero_c3 import VARIANTI, esigi

trainer = cpu.trainer
OUT = R.ROOT / "outputs/recupero-c3"
PIANO = "a94d5b2a122e053eda8bf8ef5d1ba7c6af447539aa1a1e463f8430a48e863c67"
TOKEN = dict(A=13804, B=108012, C=387878)
PASSO = "passo-000256"
STORICO = "e444e9e7fc14a8d3ee0700293aeeaf2016276d9d"
TRAINING = dict(B="33411", C="33413")


def archivio(job, nome):
    """Sottoinsieme di SHA256SUMS del rapporto accettato, fissato nel checkout."""
    key = f"{job}/{nome}"
    return verificati(OUT / key, cpu.leggi(R.ROOT / "config/diagnosi_c3.json")["file"][key])


def revisione(v, job, storica):
    if not storica:
        return P.code_identity()["commit"]
    esigi(v in TRAINING and job == TRAINING[v], "origine storica")
    return STORICO


def verificati(path, sha):
    raw = path.read_bytes()
    esigi(hashlib.sha256(raw).hexdigest() == sha, f"SHA-256 {path}")
    return raw


def indice():
    return json.loads(verificati(cpu.PAC / "indice.json", cpu.INDICE))


def riferimento():
    ck = R.ROOT / R.CHECKPOINT
    esigi(R.controlla_checkpoint(ck)["ok"] and all(R.config_valutazione()[1].values()), "R")
    return trainer.impronta_file_adapter(ck / "vl_adapter.safetensors")


def definitiva(v):
    esigi(v in tuple(VARIANTI), "variante")
    nome = f"recupero-c3-{v.lower()}"
    r, cfg, sha = trainer.carica_ricetta(R.ROOT / f"config/runs/{nome}.json")
    dest = R.ROOT / "outputs/runs" / nome
    paths = ricetta.percorsi(r)
    esigi(r["nome"] == nome and paths["destinazione"] == dest and paths["corpus"] == cpu.PAC / v
          and paths["adapter_iniziale"] == R.ROOT / R.CHECKPOINT
          and cfg["inizializzazione"]["adapter_sha256"] == R.ADAPTER_SHA256
          and r["corpus"]["manifest_sha256"] == indice()["corpus"][v]["manifest_sha256"], "ricetta definitiva")
    return r, cfg, sha, dest


def rapporto(rep, v, job, origine, *, storica=False):
    r, cfg, sha, dest = definitiva(v)
    esigi(rep["job_id"] == job and rep["codice"]["commit"] == revisione(v, job, storica)
          and rep["ricetta"]["contenuto"] == r and rep["ricetta"]["sha256"] == sha
          and rep["config"] == cfg and rep["percorsi"]["destinazione"] == str(dest)
          and rep["dati_f1"] == indice()["corpus"][v] and rep["piano"]["passi"] == 256
          and rep["inizializzazione"]["impronta_tensori"] == origine
          and rep["inizializzazione"]["adapter_sha256"] == R.ADAPTER_SHA256
          and rep["diagnostica_tensori_ogni_passi"] == 1, f"provenienza {v}")
    ricetta.controlla_pesi(r, rep["pesi"])


def controlla_ricette(jobs):
    """Confronto con le bozze solo nella verifica preliminare, prima dei training."""
    idx = indice()
    origine = riferimento()
    w = load_file(str(R.ROOT / R.CHECKPOINT / "vl_adapter.safetensors"))
    piano = verificati(OUT / "33402/A/piano.tsv", PIANO)
    verifiche = {}
    for v, job, bozza in zip(VARIANTI, jobs, cpu.ricette(), strict=True):
        r, cfg, sha, dest = definitiva(v)
        P.refuse_existing(dest)
        draft = json.loads(verificati(bozza, idx["file"][bozza.name]))
        esigi({k for k in r.keys() | draft.keys() if r.get(k) != draft.get(k)} ==
              {"nome", "scopo", "destinazione"} and ricetta.config_trainer(draft) == cfg, "diff bozza")
        cartella = R.ROOT / "outputs/ricette-verifica" / job
        rep = cpu.leggi(cartella / f"verifica-{job}.json")
        rapporto(rep, v, job, origine)
        esigi(rep["esito"] == "conforme" and not rep["cuda_inizializzata"] and rep["uscita"] == 0
              and rep["destinazione"] == dict(stato="nuova", cartella=str(dest))
              and rep["confronto_consumati"]["rispettato"]
              and (cartella / "piano.tsv").read_bytes() == piano, f"verifica CPU {job}")
        params = [(n, torch.nn.Parameter(p)) for n, p in w.items()]
        opt, _, groups = trainer.costruisci_ottimizzatore(cfg, params, 256, "cpu")
        esigi(all(not o.state for o in opt.ottimizzatori.values()), "stati iniziali")
        verifiche[v] = dict(job=job, ricetta=sha, destinazione=str(dest), config=cfg,
                            gruppi=cpu.gruppi(opt, params, groups))
    esigi(verifiche["A"]["config"] == verifiche["B"]["config"] == verifiche["C"]["config"], "config")
    return dict(origine=origine, piano=PIANO, verifiche=verifiche)


def impronte(ck):
    f = ck / "vl_adapter.safetensors"
    return dict(adapter=P.sha256_file(f), tensori=trainer.impronta_file_adapter(f),
                vl_config=P.sha256_file(ck / "vl_config.json"), stato=P.sha256_file(ck / "stato.pt"))


def produzione(v, job, *, storica=False):
    """Legge solo il risultato del job indicato, con configurazione del checkout eseguibile."""
    r, cfg, sha, run = definitiva(v)
    reg = VR.registri(run)
    ok = VR.esito_completato(run, reg)
    esigi(ok["valido"] and ok["scelto"]["job"] == int(job) and ok["scelto"]["passi_totali"] == 256
          and reg["config"] == cfg and reg["ricetta"] == r, "esito o registri")
    e = next(e for f, _, e in reg["esiti"] if f == f"esito-{job}.json")
    a = e["addestramento"]
    origine = riferimento()
    rapporto(reg["manifest"][int(job)], v, job, origine, storica=storica)
    esigi(e["job_id"] == job and e["ricetta"] == r["nome"] and e["destinazione"] == str(run)
          and e["fino_al_passo"] == 256 and a["passo_iniziale"] == 0 and a["inizializzazione_verificata"]
          and a["impronta_addestrabili_iniziale"] == origine and a["piano_registrato"]
          and a["piano"] == reg["piano"] and a["consumati"]["uguali_al_piano"]
          and a["congelati_identici"] == dict(vision=True, language_model=True), "esito del training")
    ck = run / "checkpoint" / PASSO
    esigi(trainer.ultimo_checkpoint(run) == ck and list(ck.parent.glob("passo-*")) == [ck]
          and ck.resolve() == ck and R.architettura(cpu.leggi(ck / "vl_config.json")) == R.ARCHITETTURA, "ULTIMO")
    stato = torch.load(ck / "stato.pt", weights_only=True, map_location="meta", mmap=True)
    esigi(type(stato["passo"]) is int and stato["passo"] == 256, "stato.pt")
    return dict(variante=v, job=job, ricetta=sha, corpus=r["corpus"], config=R.sha256_config(cfg),
                commit=revisione(v, job, storica), checkpoint=str(ck), registri=reg["file"],
                **impronte(ck)), a, reg["passi"]


def verifica_produzione(v, job, *, storica=False):
    if storica:
        commit = revisione(v, job, True)
        prova = json.loads(archivio(job, "produzione.json"))
        esigi((prova["variante"], prova["job"], prova["commit"]) == (v, job, commit), "origine depositata")
        for nome in ("piano.tsv", "consumati.tsv"):
            verificati(definitiva(v)[3] / nome, PIANO)
        attuale, a, passi = produzione(v, job, storica=True)
    else:
        prova = cpu.leggi(OUT / job / "produzione.json")
        attuale, a, passi = produzione(v, job)
    esigi(prova == attuale, "checkpoint o registri diversi dalla produzione")
    return prova, a, passi


def finiti(x):
    if isinstance(x, dict):
        return all(map(finiti, x.values()))
    if isinstance(x, (list, tuple)):
        return all(map(finiti, x))
    if torch.is_tensor(x):
        return bool(torch.isfinite(x).all())
    return not isinstance(x, float) or math.isfinite(x)


def controlla_esito(v, job):
    prova, a, passi = verifica_produzione(v, job)
    _, cfg, _, run = definitiva(v)
    piano = verificati(OUT / "33402/A/piano.tsv", PIANO)
    esigi((run / "piano.tsv").read_bytes() == piano == (run / "consumati.tsv").read_bytes(), "consumi")
    ck = Path(prova["checkpoint"])
    stato = torch.load(ck / "stato.pt", weights_only=True, map_location="cpu", mmap=True)
    pesi = load_file(str(ck / "vl_adapter.safetensors"))
    base = load_file(str(R.ROOT / R.CHECKPOINT / "vl_adapter.safetensors"))
    esigi(finiti(stato) and finiti(pesi) and finiti(passi) and pesi.keys() == base.keys(), "finitezza")
    params = [(n, torch.nn.Parameter(p)) for n, p in base.items()]
    opt, _, nomi = trainer.costruisci_ottimizzatore(cfg, params, 256, "cpu")
    eff = cpu.gruppi(opt, params, nomi)
    esigi({g["tensore"]: g["ottimizzatore"] for g in a["gruppi"]} == nomi
          and a["gruppi_effettivi"] == eff["controlli"] and "microbatch" not in a, "gruppi")
    for g, n in (("normuon", 6), ("adamw", 13)):
        esigi(stato["schedule"]["composto"][g]["last_epoch"] == 256
              and len(stato["ottimizzatore"]["composto"][g]["state"]) == n, "stati finali")
    scala = trainer.lr_lambda(cfg, 256)
    for p in passi:
        esigi(p["esempi"] == 8 and p["prodotti_proiettori"] == {"bf16": 6}
              and all(p[k].keys() == nomi.keys() for k in (*trainer.CHIAVI_DIAGNOSTICA, "lr_tensori"))
              and all(math.isclose(p["lr_tensori"][n], scala(p["passo"]) * (.0012 if g == "normuon" else .0001))
                      for n, g in nomi.items()), f"passo {p['passo']}")
    somme = {k: sum(p[k] for p in passi) for k in ("token_con_label", "token_totali", "token_immagine")}
    esigi(somme["token_con_label"] == TOKEN[v], "token con label")
    variazioni = {}
    for n, w in base.items():
        delta = float((pesi[n] - w).norm())
        variazioni[n] = dict(gruppo=nomi[n], iniziale=float(w.norm()), finale=float(pesi[n].norm()),
                             delta=delta, relativo=delta/float(w.norm()) if w.norm() else None)
    return dict(produzione=prova, piano=PIANO, somme=somme, clip=sum(p["norma_gradiente"] > 1 for p in passi),
                variazioni=variazioni, memoria=max(p["memoria_picco_byte"] for p in passi),
                secondi=a["secondi"], gruppi=nomi)


if __name__ == "__main__":
    job = os.environ["SLURM_JOB_ID"]
    v = Path(sys.argv[1]).stem[-1].upper()
    out = OUT / job
    out.mkdir(parents=True)
    prova, _, _ = produzione(v, job)
    P.write_new_json(out / "produzione.json", prova)
    print("Identità alla produzione", prova)
