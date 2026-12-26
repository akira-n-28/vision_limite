"""Provenienza, controllo delle ricette e certificazione alla produzione."""
import json
import math
import os
from collections import defaultdict

import torch
from safetensors.torch import load_file

import prevenzione_piano as L
import recupero_run as B
from prevenzione_zero import A, H, P, T, esigi, leggi, scrivi, sigilla, controlla
from limite_vl import prevenzione_traiettoria as Q, ricetta, riferimento_c3 as R, valutazione_run as VR

ROOT, OUT, trainer = R.ROOT, B.OUT, T.trainer
INDICI = {
    "33485": "b728e9258f043838a11bccc61478f76bba3daeac0397cb60277d50ed6339a3e6",
    "33487": "197cdc6edfa10dcf591a7ee3d7b0a1721e11b07f0b685a26396110c1ce74b8c2",
    "33488": "a066384e96cfa8052963dee23949a049284281660bbc229c039e844501c3bf6f",
}
CRITERI = "4289b259b6eb270b660dea561aae14bc14be5585976f4a3ec7ceb9da2608ef15"
PIANO = "31978a52c8f4ba35bcca23244022195f8a3ee4c02f9fbdacf1834181166bdfaa"
TRAIETTORIA = "ac6cf14b6c00b04efd2340e8f5e556b7c11d20e0818e543d0cb0ce82980e757d"
TENSORI_I = "fc3f348e3d4cbb134d69e94f6d4d4260b59ba445c68a4471512dbb49a5400e55"
CONFIG_I = "1c5c64e005a401b73f79198c685d26ea23b6c4d2269095e245213cbabf8e2173"
TOKEN = dict(S=1046494, V=2167399, T=2167399, VT=3288304)
SALVATI = (64, 256, 512, *range(1024, 8193, 1024))
LR = dict(normuon=.006, adamw=.0005)

# Materiali già prodotti e riscontrati con stdout prima della correzione del replay.
PRODUTTORE = "37cd47d49a37ffb0cb0d5aa4a0fad15ab3488014"
DEPOSITATI = {
    "33498": "2b7c0b1aca9b67ac82c0d408450769643d8da67038b2b108218c20cf9cf117b0",
    "33499": "6d35eb6271b00272b21a5f4df51297d5e48e842736b39fe58e50f0bd2f9349da",
    "33500": "aee770a4374267cd0c611615c6bc0fd357e569227cd9e114cc577ee23387f6b2",
    "33502": "42f03cf3c06649aec6371ad1e996e537875c1bf2211ec2b27d81d295f24152ee",
    "33503": "84cf709f9238a05d5241d2b48e2e0d65b75dfa3e24f26ef0424fe6460110aa4b",
    "33504": "52bdf24d6d268f04737d8ce8c0d07ce7e36a9d7e6a7f04cf089c540306e1b67b",
    "33505": "f2407118d3e2d6713fa498611070472e90523a961f5650318af4316d5c1e5831",
    "33506": "a8e0f612aa5f5d43a84819458d118f183ad25d156579044733028ad3c2c62bf1",
}


def indice_job(job):
    esigi(job.isdecimal(), "job")
    atteso = os.environ["C3_SHA"]
    if job in DEPOSITATI:
        B.verificati(OUT/job/"indice.json", DEPOSITATI[job])
        atteso = PRODUTTORE
    idx = controlla(OUT/job)
    esigi(idx["codice"]["commit"] == atteso, "revisione produttore")
    return idx


def indice(n):
    idx = json.loads(B.verificati(OUT/n/"indice.json", INDICI[n]))
    esigi(idx["job"] == n and idx["protocollo"] == CRITERI and
          idx["codice"]["commit"] == "f891302101f7f099d4e2b0088c59471cd7a43da6", n)
    return idx["file"]


def verificato(n, nome):
    p = OUT/n/nome
    esigi(P.sha256_file(p) == indice(n)[nome], nome)
    return p


def iniziale():
    f = H.I/"vl_adapter.safetensors"
    esigi(P.sha256_file(f) == H.SHA_I and P.sha256_file(H.I/"vl_config.json") == CONFIG_I and
          trainer.impronta_file_adapter(f) == TENSORI_I, "I")
    return dict(job="32191", passo=0, braccio="I", percorso=str(H.I), adapter=H.SHA_I,
                tensori=TENSORI_I, vl_config=CONFIG_I)


def contratto(v, r, bozza):
    nome = "prevenzione-c3-"+v.lower()
    bozza = dict(bozza, nome=nome, scopo=r["scopo"], destinazione="${OUTPUT_ROOT}/runs/"+nome)
    a = bozza["addestramento"]
    a.update(lr=LR["adamw"], diagnostica_tensori_ogni_passi=16)
    a["ottimizzatore"]["normuon"]["lr"] = LR["normuon"]
    bozza["valutazione"]["valuta_ai_passi"] = list(SALVATI[:3])
    esigi(v in A.VARIANTI and not ricetta.differenze(bozza, r), f"scarto dalla bozza {v}")


def definitiva(v):
    esigi(v in A.VARIANTI, "braccio")
    r, cfg, sha = trainer.carica_ricetta(ROOT/f"config/runs/prevenzione-c3-{v.lower()}.json")
    contratto(v, r, H.leggi(verificato("33487", v+".json")))
    pp = ricetta.percorsi(r)
    dest = ROOT/"outputs/runs"/r["nome"]
    esigi(pp["destinazione"] == dest and pp["adapter_iniziale"] == H.I and pp["corpus"] == OUT/"33487"/v
          and r["corpus"]["manifest_sha256"] == indice("33487")[v+"/manifest.json"], "percorsi")
    return r, cfg, sha, dest


def lotti(v):
    return leggi(verificato("33488", f"lotti-65536-{v}.jsonl"))


def piano(v):
    return B.verificati(verificato("33488", v+"/piano.tsv"), PIANO)


def fonti(out):
    iniziale()
    esigi(P.sha256_file(ROOT/"config/prevenzione_c3.json") == CRITERI == indice("33485")["criteri.json"]
          and indice("33485")["traiettoria.jsonl"] == TRAIETTORIA, "protocollo")
    criteri = H.leggi(verificato("33485", "criteri.json"))
    esigi(criteri["passi"] == [0, *Q.TAPPE] and criteri["lunghe_traiettoria"] == list(Q.LUNGHE), "tappe")
    dati = leggi(verificato("33485", "traiettoria.jsonl"))
    programma = Q.programma(dati)
    esigi(Q.impronta(programma) == "93bdc5608a76ac332013ddfa5fabf38378b1a464f7c217a1514660ab3e2d8016", "programma")
    scrivi(out/"attese.jsonl", programma)
    meta = {r["scena"]: r for r in leggi(verificato("33487", "metadati.jsonl"))}
    ordine = trainer.leggi_consumati(verificato("33488", "S/piano.tsv"), 8192)
    esigi(len(meta) == len(ordine) == len({x for _,x in ordine}) == 65536, "ordine")
    for v in A.VARIANTI:
        for f in ("manifest.json", "selezione.jsonl", L.TAR):
            verificato("33487", v+"/"+f)
        r, cfg, sha, dest = definitiva(v)
        P.refuse_existing(dest)
        piano(v)
        ll = lotti(v)
        esigi(len(ll) == 8192 and sum(x["denominatore"] for x in ll) == TOKEN[v], "totale label")
        for j, (p, x) in enumerate(ordine):
            m = meta[x]
            esigi(j//8 == p == ll[p]["passo"] and m["passaggio"] == 1+int(p >= 4096)
                  and m["compito"] == ll[p]["tipo"], f"compito o passaggio {v}/{p}")
        print(v, sha, dest, TOKEN[v], flush=True)
    # Il 33488 ha verificato labels mascherate su tutto il prefisso ed EOS unico.
    somme = defaultdict(int)
    visti = set()
    with verificato("33488", "per_id.jsonl").open() as f:
        for line in f:
            m = json.loads(line)
            v, p = m["variante"], m["passo"]
            esigi(m["prefisso"] > 0 and m["lunghezza"] == m["prefisso"]+m["token"] and
                  m["segmenti"]["EOS"] == 1 and m["id"] in {x for _,x in ordine[p*8:p*8+8]}, "shift")
            somme[v,p] += m["token"]
            visti.add((v,m["id"]))
    esigi(len(visti) == 262144 and len(somme) == 32768 and all(somme[v,p] == l["denominatore"]
          for v in A.VARIANTI for p,l in enumerate(lotti(v))), "denominatori 33488")
    sigilla(out, indici=INDICI, I=iniziale(), piano=PIANO, token=TOKEN, programma=Q.impronta(programma))


def gruppi(cfg, base):
    params = [(n, torch.nn.Parameter(p)) for n,p in base.items()]
    opt, sched, nomi = trainer.costruisci_ottimizzatore(cfg, params, 8192, "cpu")
    esigi(all(not o.state for o in opt.ottimizzatori.values()) and
          all(s.last_epoch == 0 for s in sched.schedule.values()), "stati iniziali")
    return H.gruppi(opt, params, nomi)


def rapporto(rep, v, job):
    r, cfg, sha, dest = definitiva(v)
    storico = H.leggi(verificato("33488", v+"/verifica-33488.json"))
    esigi(rep["job_id"] == job and rep["codice"]["commit"] == os.environ["C3_SHA"]
          and rep["ricetta"]["contenuto"] == r and rep["ricetta"]["sha256"] == sha and rep["config"] == cfg
          and rep["percorsi"]["destinazione"] == str(dest) and rep["dati_f1"] == storico["dati_f1"]
          and rep["piano"] == storico["piano"] and rep["inizializzazione"]["impronta_tensori"] == TENSORI_I
          and rep["inizializzazione"]["adapter_sha256"] == H.SHA_I and rep["png"]["verificati"] == 65536
          and rep["diagnostica_tensori_ogni_passi"] == 16, "manifest "+job)
    ricetta.controlla_pesi(r, rep["pesi"])


def verifiche(jobs):
    iniziale()
    base = load_file(str(H.I/"vl_adapter.safetensors"))
    esiti = {}
    for v, job in zip(A.VARIANTI, jobs, strict=True):
        r, cfg, sha, dest = definitiva(v)
        P.refuse_existing(dest)
        d = ROOT/"outputs/ricette-verifica"/job
        rep = H.leggi(d/f"verifica-{job}.json")
        rapporto(rep, v, job)
        esigi(rep["esito"] == "conforme" and not rep["cuda_inizializzata"] and rep["uscita"] == 0
              and rep["destinazione"] == dict(stato="nuova", cartella=str(dest))
              and rep["confronto_consumati"]["rispettato"] and (d/"piano.tsv").read_bytes() == piano(v), job)
        esiti[v] = dict(job=job, config=cfg, ricetta=sha, gruppi=gruppi(cfg, base), destinazione=str(dest))
    esigi(len({Q.impronta(x["config"]) for x in esiti.values()}) == 1, "configurazioni")
    return esiti


def passi_validi(v, cfg, nomi, passi, registro):
    scala = trainer.lr_lambda(cfg, 8192)
    esigi(len(passi) == len(registro) == 8192 and B.finiti(passi), "passi o finitezza")
    for j, (p, l) in enumerate(zip(passi, registro, strict=True)):
        esigi(j == p["passo"] == l["passo"] and p["esempi"] == 8 and "microbatch" not in p
              and p["token_con_label"] == l["denominatore"] > 0 and p["token_totali"] == 8*l["larghezza"]
              and p["prodotti_proiettori"] == {"bf16": 6} and p["lr_tensori"].keys() == nomi.keys()
              and math.isclose(p["lr"], LR["adamw"]*scala(j))
              and all(math.isclose(p["lr_tensori"][n], LR[g]*scala(j)) for n,g in nomi.items()), f"passo {j}")
        for campo in trainer.CHIAVI_DIAGNOSTICA:
            esigi((p[campo] is None if (j+1)%16 else p[campo].keys() == nomi.keys()), campo)
    esigi(sum(p["token_con_label"] for p in passi) == TOKEN[v], "totale consumato")


def identifica(v, passo, job, ck, sha, cfg, commit):
    esigi(ck.resolve() == ck and ck.name == f"passo-{passo:06d}" and
          R.architettura(H.leggi(ck/"vl_config.json")) == R.ARCHITETTURA, "checkpoint")
    return dict(braccio=v, passo=passo, job=job, percorso=str(ck), ricetta=sha, config=R.sha256_config(cfg),
                commit=commit, **B.impronte(ck))


def produzione(out, v, job):
    iniziale()
    r, cfg, sha, run = definitiva(v)
    reg = VR.registri(run)
    ok = VR.esito_completato(run, reg)
    esigi(ok["valido"] and ok["scelto"]["job"] == int(job) and ok["scelto"]["passi_totali"] == 8192
          and reg["config"] == cfg and reg["ricetta"] == r and not reg["valutazioni"], "esito")
    rapporto(reg["manifest"][int(job)], v, job)
    e = next(e for f, _, e in reg["esiti"] if f == f"esito-{job}.json")
    a = e["addestramento"]
    esigi(e["job_id"] == job and e["ricetta"] == r["nome"] and e["destinazione"] == str(run)
          and e["fino_al_passo"] == 8192 and a["passo_iniziale"] == 0 and a["inizializzazione_verificata"]
          and a["impronta_addestrabili_iniziale"] == TENSORI_I and a["piano_registrato"]
          and a["piano"] == reg["piano"] and a["consumati"]["uguali_al_piano"]
          and a["congelati_identici"] == dict(vision=True, language_model=True)
          and a["diagnostica_tensori"] == dict(ogni_passi=16, passi_misurati=512), "training")
    esigi((run/"piano.tsv").read_bytes() == (run/"consumati.tsv").read_bytes() == piano(v), "consumi")
    base = load_file(str(H.I/"vl_adapter.safetensors"))
    g = gruppi(cfg, base)
    esigi({x["tensore"]: x["ottimizzatore"] for x in a["gruppi"]} == g["nomi"]
          and a["gruppi_effettivi"] == g["controlli"] and "microbatch" not in a, "gruppi")
    passi_validi(v, cfg, g["nomi"], reg["passi"], lotti(v))
    cartelle = [run/"checkpoint"/f"passo-{p:06d}" for p in SALVATI]
    esigi(sorted((run/"checkpoint").glob("passo-*")) == cartelle and
          trainer.ultimo_checkpoint(run) == cartelle[-1], "calendario/ULTIMO")
    indici, delta = {}, []
    for p, ck in zip(SALVATI, cartelle, strict=True):
        indici[str(p)] = identifica(v, p, job, ck, sha, cfg, os.environ["C3_SHA"])
        stato = torch.load(ck/"stato.pt", weights_only=True, map_location="cpu", mmap=True)
        w = load_file(str(ck/"vl_adapter.safetensors"))
        esigi(type(stato["passo"]) is int and stato["passo"] == p and B.finiti(stato) and B.finiti(w)
              and w.keys() == base.keys() and len(w) == 19, "stato e finitezza")
        for nome, n in (("normuon", 6), ("adamw", 13)):
            esigi(stato["schedule"]["composto"][nome]["last_epoch"] == p and
                  len(stato["ottimizzatore"]["composto"][nome]["state"]) == n, "stati")
        for nome, t in w.items():
            esigi(t.dtype == torch.float32 and t.shape == base[nome].shape, nome)
            norma = float(base[nome].norm())
            d = float((t-base[nome]).norm())
            delta.append(dict(passo=p, tensore=nome, gruppo=g["nomi"][nome], iniziale=norma,
                              finale=float(t.norm()), delta=d, relativo=d/norma if norma else None))
    scrivi(out/"variazioni.jsonl", delta)
    P.write_new_json(out/"produzione.json", dict(braccio=v, job=job, commit=os.environ["C3_SHA"],
                     registri=reg["file"], piano=PIANO, checkpoint=indici))
    sigilla(out, braccio=v, ricetta=sha, aggiornamenti=8192, completo=True)


def checkpoint(v, p, job):
    if v == "I":
        esigi(p == 0 and job == "32191", "passo zero")
        return iniziale()
    esigi(p in Q.TAPPE and job.isdecimal(), "tappa")
    idx = indice_job(job)
    esigi(idx["completo"] and idx["braccio"] == v, "produttore")
    prova = H.leggi(OUT/job/"produzione.json")
    _, cfg, sha, run = definitiva(v)
    eff = identifica(v, p, job, run/"checkpoint"/f"passo-{p:06d}", sha, cfg, idx["codice"]["commit"])
    esigi(prova["checkpoint"][str(p)] == eff, "scambio checkpoint")
    return eff
