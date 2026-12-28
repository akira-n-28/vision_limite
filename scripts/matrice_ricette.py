"""Confronto fra celle a basi congelate, senza caricamento dei modelli."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys

import soluzione_piano as Z
from sviluppo_prefisso import A, D, P, T, esigi, leggi_json, leggi, ricetta

S, U, O = Z.S, Z.U, Z.O
LEDGER = "ddf72e389e27c75add300d31ae563e3cc658d3f0ae01d37911954372e45a7f51"
FINE = "fe2287d0ed6852daf656436b8b9e8139cf17a2641d6fca9350c2fd781eee5c01"
SCOPO = "Matrice di sviluppo a basi congelate, una epoca di 8192 passi"


def confronta(r, attesa):
    esigi(not ricetta.differenze(r, attesa), "ricetta diversa dalla cella")


def comune(cfg):
    d = deepcopy(cfg)
    for k in ("inizializzazione", "memoria", "scala_lettori", "rami_ausiliari", "reiniezione"):
        d.pop(k, None)
    del d["ottimizzatore"]["normuon"]["tensori"]
    return d


def ricette(root, out):
    S.celle(root)
    base, inv = {}, {}
    for via, sup, n in A.celle():
        S.autentica(root, "33551", n+".json", via+"-iniziale.json")
        origine = leggi_json(root/"33551"/(via+"-iniziale.json"))
        esigi(origine["semi"]["seme_principale"] == 0, "seme")
        t = inv[via] = origine["inventario"]
        c = "r"+sup[0]
        attesa = dict(leggi_json(root/"33551"/(n+".json")), scopo=SCOPO)
        storico, eff, h = T.carica_ricetta(S.file_ricetta(c))
        esigi(h == S.SHA[c], c)
        p = Path("config/runs")/("mv-"+n+".json")
        if via == "memoria":
            attesa["modello"].update(scala_lettori="rms", adapter_iniziale=storico["modello"]["adapter_iniziale"])
            confronta(attesa,dict(storico,nome=attesa["nome"],destinazione=attesa["destinazione"],scopo=SCOPO))
            p = out/p.name
            P.write_new_json(p, attesa)
        r, cfg, h = T.carica_ricetta(p)
        confronta(r, attesa)
        esigi(r["nome"] == "mv-"+n and r["destinazione"] == "$"+"{OUTPUT_ROOT}/runs/mv-"+n and
              r["corpus"] == storico["corpus"] and (via != "memoria" or cfg == eff), n)
        nm = cfg["ottimizzatore"]["normuon"]["tensori"]
        _, m, a = A.CONTEGGI[via]
        esigi(len(t) == a+m and len(nm) == m and set(nm) == {k for k in t if t[k]["gruppo"] == "normuon"}
              and all(v["dtype"] == "torch.float32" and v["gruppo"] in ("adamw","normuon")
                      for v in t.values()), "gruppi")
        if not base:
            ref = cfg
        esigi(comune(cfg) == comune(ref), "parametri comuni")
        base[n] = dict(file=p.name, sha256=h, config=cfg, differenze_da_C3_C=ricetta.differenze(ref, cfg))
    for k, v in inv["diretto"].items():
        esigi(inv["c3"][k] == v and (k == "vision_token_embeds" or inv["memoria"][k] == v), k)
    return dict(celle=base, gruppi=inv)


def solo_ledger(lines, m):
    """Riproduce il diff di provenienza con il prefisso presente all'avvio."""
    rev = m["codice"]["commit"]
    old = subprocess.check_output(["git","show",rev+":runs/ledger.tsv"]).splitlines(True)
    n = len(old)
    e = next(i for i, x in enumerate(lines) if x.split(b"\t")[1].decode() == m["job_id"])

    def blob(rows):
        return subprocess.check_output(["git","hash-object","--stdin"], input=b"".join(rows)).decode()[:7]

    esigi(lines[:n] == old and e > n, "prefisso ledger")
    diff = (f"diff --git a/runs/ledger.tsv b/runs/ledger.tsv\nindex {blob(old)}..{blob(lines[:e])} 100644\n"
            f"--- a/runs/ledger.tsv\n+++ b/runs/ledger.tsv\n@@ -{n-2},3 +{n-2},{3+e-n} @@ {old[0].decode()}").encode()
    diff += b"".join(b" "+x for x in old[-3:])+b"".join(b"+"+x for x in lines[n:e])
    esigi(m["codice"] == dict(commit=rev, dirty=True, diff_sha256=sha256(diff).hexdigest(),
                              untracked=[]), "diff non spiegato")


def produzione(c, run, arch, lotti, lines, originale):
    revs = (O.STORICO, O.CONTINUA, Z.REV)
    jobs = (O.PRIMI[c], O.PROD[c], Z.CELLE[c][0])
    x = leggi_json(arch(jobs[-1])/"produzione.json")
    ck = Z.checkpoint(c, x)
    for n, f in x["registri"].items():
        esigi(P.sha256_file(run/n) == f["sha256"] and f["path"] == str(Z.destinazione(c)/n), n)
    eventi = leggi(run/"tentativi.jsonl")
    esigi(len(eventi) == 6, "tentativi")
    r, cfg, _ = T.carica_ricetta(S.file_ricetta(c))
    pn = A.piano.Piano(20261225, 1, 8, 1, tuple(tuple(l["ids"]) for l in lotti))
    esigi(A.piano.confronta_consumati(pn,run/"consumati.tsv","coppie")["rispettato"] and
          leggi_json(run/"config.json") == cfg and leggi_json(run/"ricetta.json") == r, "run")
    tratti = []
    for i, (job, rev) in enumerate(zip(jobs, revs)):
        lo, hi = U.CONFINI[i:i+2]
        prod = leggi_json(arch(job)/"produzione.json")
        m = leggi_json(run/f"manifest-{job}.json")
        e = leggi_json(run/f"esito-{job}.json")
        a = e["addestramento"]
        prima, fine = eventi[2*i:2*i+2]
        solo_ledger(lines, m)
        esigi(m["job_id"] == prod["job"] == e["job_id"] == job and m["codice"]["commit"] == prod["sha"] == rev
              and m["config"] == cfg and m["ricetta"]["contenuto"] == r and m["coda_collator"] == "nuova"
              and m["microbatch"]["esempi_per_microbatch"] is None and m["gpu"]["nome"] == "NVIDIA H100 NVL"
              and m["modello"]["precisione"]["attenzione_decoder"] == "sdpa"
              and m["precisione"]["addestramento"]["adapter"] == ["torch.float32"]
              and m["modello"]["scala_lettori"] == {str(j):"rms" for j in cfg["memoria"]}, job)
        env = {k:m[k] for k in ("versioni","precisione","modello","pesi","inizializzazione","dati_f1","piano")}
        if not i:
            ref = env
        esigi(env == ref and all(x["checkpoint"][k] == v for k,v in prod["checkpoint"].items()), "continuità")
        esigi(a["tentativo"] == prima["tentativo"] == fine["tentativo"] == i and a["passo_iniziale"] == lo
              and a["passo_finale"] == fine["passo_finale"] == hi and a["passi_totali"] == 8192 and a["ok"]
              and e["esito"] == "conforme" and all(a["congelati_identici"].values())
              and a["gruppi"] == prima["gruppi"] and a["gruppi_effettivi"] == eventi[0]["gruppi_effettivi"]
              and all(t["iperparametri"]["lr"] == lotti[lo]["lr"][t["ottimizzatore"]] for t in a["gruppi"])
              and a["gruppi_effettivi"]["una_volta"], job)
        U.consumi(a, hi)
        if i:
            esigi(m["destinazione"] == U.ripresa(Z.destinazione(c),lo)
                  and a["allineamento"] == dict(mantenuti=lo, scartati=0, passi_scartati=[])
                  and a["registro_consumati"] == dict(tenute=8*lo, scartate=0, troncata=False)
                  and a["impronta_addestrabili_iniziale"] == prima["impronta_addestrabili_iniziale"], "ripresa")
        else:
            esigi(a["inizializzazione_verificata"], "iniziale")
        tratti.append(dict(job=job, da=lo, a=hi, codice=m["codice"], gpu=m["gpu"], comando=m["comando"],
                           secondi=a["secondi"], passi=a["secondi_passi"], durata=e["durata_s"]))
    nomi = {t["tensore"]:t["ottimizzatore"] for t in a["gruppi"]}
    tab = U.verifica_passi(leggi(run/"passi.jsonl"), lotti, nomi, c)
    esigi(tab == x["statistiche"], "statistiche")
    if originale:
        O.struttura(run, U.EPOCA)
    for k in (1024,4096,8192):
        d = (run/"checkpoint" if originale else run)/f"passo-{k:06d}"
        cert = x["checkpoint"][str(k)]
        esigi(P.sha256_file(d/"identita.json") == cert["identita"]["sha256"] and
              leggi_json(d/"identita.json")["file"] == cert["file"], "identità")
        for f, h in cert["file"].items():
            if originale or not f.endswith((".pt",".safetensors")):
                esigi(P.sha256_file(run/f if originale else run/f.removeprefix("checkpoint/")) == h, f)
        if originale:
            st = S.torch.load(d/"stato.pt", weights_only=True, map_location="cpu", mmap=True)
            U.verifica_stato(st,k,leggi_json(d/"identita.json")["gruppi"],cfg)
            del st
            if k < 8192:
                esigi(T.impronta_file_adapter(d/S.PESI_FILE) ==
                      eventi[2 if k == 1024 else 4]["impronta_addestrabili_iniziale"], "pesi ripresi")
    return dict(tratti=tratti, finali=ck, statistiche=tab, ambiente=ref, registri=x["registri"])


def origini(arch, out, originale=False):
    lines = Path("runs/ledger.tsv").read_bytes().splitlines(True)[:1918]
    esigi(sha256(b"".join(lines)).hexdigest() == LEDGER, "ledger")
    tech, pre = arch("33551").parent, arch("33486").parent
    O.storico(arch("33587").parent,b"".join(lines[:1902]),arch("33598").parent)
    Z.origini(arch("33618").parent,b"".join(lines[:1912]))
    O.catena(arch("33628").parent,33628,
             ["mv-sol-cpu","mv-sol-rc","mv-sol-re","mv-sol-puro","mv-sol-sonde","mv-sol-fine"],
             "af73670cfb18a0ece7b8afe8cc8323b3ff3b702e", Z.FIRMA, "soluzione-8192", FINE, lines[-6:])
    report = ricette(tech, out)
    lotti, _ = S.prefisso(tech,pre,8192)
    # Il coseno di libm può differire sull'arm64. Confronto esatto dei registri col piano Linux sigillato.
    linux = leggi(arch("33618")/"esteso.jsonl")
    scarti = []
    for a,b in zip(lotti,linux,strict=True):
        esigi(dict(a,lr=b["lr"]) == b, "calendario Linux")
        scarti.append(max(abs(a["lr"][k]-b["lr"][k]) for k in a["lr"]))
    esigi(max(scarti) <= (0 if originale else 1e-18), "coseno")
    report["scarti_libm"] = dict(massimo=max(scarti),passi=sum(bool(s) for s in scarti))
    lotti = linux
    for i in range(0,8192,8):
        esigi(Counter(l["tipo"] for l in lotti[i:i+8]) ==
              dict(mm=4, figura=1, premesse=1, lettura=1, estrazione=1), "ciclo")
    for _, sup, n in A.celle():
        S.autentica(tech,"33552",n+".jsonl")
        prof = leggi(tech/"33552"/(n+".jsonl"))
        esigi(all((x["passo"],x["tipo"],x["denominatore"]) == (l["passo"],l["tipo"],l[sup[0]])
                  for x,l in zip(prof,lotti,strict=True)), n)
    for c in Z.CELLE:
        run = Z.destinazione(c) if originale else arch("33618").parent/"run"/c
        report[c] = produzione(c,run,arch,lotti,lines,originale)
    esigi(report["rc"]["ambiente"]["versioni"] == report["re"]["ambiente"]["versioni"], "versioni")
    if originale:
        A.assenti()
        S.zero(tech)
        A.sorgenti(tech)
        S.autentica(tech,"33551","origine.json","Esplicita/manifest.json","Esplicita/selezione.jsonl","Esplicita/"+D.TAR)
        A.controlla_prep(tech/"33551")
    P.write_new_json(out/"equivalenza.json",report)
    A.scrivi(out/"lotti.jsonl",lotti)
    return report


def verifica_cpu(root, out, precedente, *, prefissi=None):
    rep = leggi_json(precedente/"equivalenza.json")
    celle = A.celle() if prefissi is None else ((*n.split("-"),n) for n in prefissi)
    for via, sup, n in celle:
        p = (precedente if via == "memoria" else Path("config/runs"))/rep["celle"][n]["file"]
        dest = out/n
        ref = Z.destinazione("r"+sup[0])/"consumati.tsv"
        cmd = [sys.executable,"-B","scripts/pilota1_addestramento.py","ricetta",str(p),
               "--verifica","--out",str(dest),"--riferimento-consumati",str(ref),"--criterio","coppie"]
        print(cmd,flush=True)
        subprocess.run(cmd,check=True)
        v = leggi_json(dest/("verifica-"+os.environ["SLURM_JOB_ID"]+".json"))
        esigi(v["esito"] == "conforme" and not v["cuda_inizializzata"] and v["confronto_consumati"]["rispettato"]
              and v["destinazione"] == dict(stato="nuova",cartella=str(root.parent/"runs"/("mv-"+n)))
              and v["codice"]["commit"] == os.environ["C3_SHA"] and v["config"] == rep["celle"][n]["config"]
              and v["ricetta"]["sha256"] == rep["celle"][n]["sha256"] and P.sha256_file(dest/"piano.tsv") == D.PIANO,n)
        A.assenti()
    if prefissi is None:
        campione(root, out, leggi(precedente/"lotti.jsonl"))


def campione(root, out, lotti):
    S.autentica(root,"33552","criteri.json")
    ind = set(map(int,leggi_json(root/"33552/criteri.json")["estremi"]["motivi"]))
    ind.update(j for k in (0,410,*U.EPOCA) for j in (k-1,k) if 0 <= j < 8192)
    ind.update(range(8))
    rows, _ = D.riferimenti(root)
    by_id = {r["scena"]:r for r in rows}
    for sup, d in zip(A.SUP,("33487/VT","33551/Esplicita")):
        scenes,_ = A.F.scene_selezione(root/d/"selezione.jsonl")
        for r,x in zip(rows,scenes,strict=True):
            esigi(x == dict(A.L.scena(r,"VT"),risposta=x["risposta"]), "scene")
            r["target"][sup] = x["risposta"]
    png = A.dati.carica_png(root/"33487/VT"/D.TAR, scenes)
    A.inizializza_worker()
    tab = []
    for j in sorted(ind):
        ids = lotti[j]["ids"]
        res = A.misura((j,[by_id[i] for i in ids],{i:png[i] for i in ids}))
        for (mem,sup),ms in res.items():
            esigi(sum(m["token"] for m in ms) == lotti[j][sup[0]], "label")
            tab.append(dict(passo=j,memoria=bool(mem),colonna=sup,righe=ms))
    A.scrivi(out/"campione.jsonl",tab)
