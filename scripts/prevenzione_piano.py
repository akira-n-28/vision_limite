"""Un corpus a quattro supervisioni con TAR comune. Nessuna destinazione creata."""
from __future__ import annotations

import math
import os
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

import prevenzione_dati as B
from prevenzione_dati import A, C, D, F, G, MM, P, W, configurazione, controlla, esigi, leggi, scrivi, sigilla
from prevenzione_riserve import BASE
from limite_vl import piano, pilota1_dati as dati, ricetta

TAR = "png/addestramento.tar"


def bozza(v, out, digest, passi):
    r = ricetta.carica(D.RIF)
    r["nome"] = "bozza-prevenzione-c3-"+v.lower()
    r["scopo"] = f"Solo verifica CPU {v}, impostazioni ipotetiche, nessun training autorizzato"
    r["destinazione"] = "${OUTPUT_ROOT}/runs/"+r["nome"]
    r["modello"].update(vision_precision="bf16", prodotti_proiettori="bf16")
    r["corpus"] = dict(percorso="${OUTPUT_ROOT}/recupero-c3/"+out.name+"/"+v, manifest_sha256=digest)
    r["piano"].update(seme=A.SEME, esempi_per_passo=8)
    a = r["addestramento"]
    a.update(coda="nuova",lr=.0001,warmup_passi=math.ceil(passi*configurazione()["warmup_frazione"]),
             checkpoint_ogni_passi=1024)
    a["ottimizzatore"]["normuon"]["lr"] = .0012
    r["valutazione"].update(insiemi=None,valuta_ai_passi=[],intermedie=[],finali=[])
    return ricetta.valida_ricetta(r)


def comune(base, n):
    mm = leggi(base/"mm.jsonl")[:8*n]
    for j,r in enumerate(mm):
        target = r.pop("risposta")
        yield dict(r, passaggio=1+j//(4*n), target=dict.fromkeys(A.VARIANTI,target), meta=dict(fonte="mm-1"))
    rows = leggi(base/"geometrie.jsonl")[:n]
    cal = leggi(base/"calendario.jsonl")
    for (r,j,b), c in zip(B.calendario(rows),cal,strict=True):
        esigi(c==dict(g=r["geometria"],turno=j,bit=b),"calendario")
        viste = list(B.viste(r,j,b))
        B.verifica_viste(viste)
        yield from viste


def scena(r,v):
    return {k:r["target"][v] if k=="risposta" else r[k] for k in F.CAMPI_PASSAGGI}


def tipo(r):
    return r["compito"].split("/")[1] if r["origine"]==F.PREVENZIONE else "mm"


def verifica_gruppi(pn, indice):
    esigi(dati.verifica_consumati(pn.flusso(),list(indice.values()),1)["ok"],"consumi")
    conti = Counter()
    for j in range(0,len(pn.lotti),8):
        p = 1+int(j>=len(pn.lotti)//2)
        gruppo = Counter()
        for lotto in pn.lotti[j:j+8]:
            tipi = {(indice[x]["passaggio"],tipo(indice[x])) for x in lotto}
            esigi(len(tipi)==1 and len(lotto)==pn.esempi_per_passo, "lotto misto o resto")
            fase,t = tipi.pop()
            esigi(p==fase, "confine")
            gruppo[t] += 1
            conti[f"{p}/{t}"] += 1
        esigi(gruppo==dict(mm=4,lettura=1,estrazione=1,figura=1,premesse=1), "gruppo")
    return conti


def confine(pn, indice, out):
    conf = len(pn.lotti)//2
    raw = pn.tsv().splitlines(keepends=True)
    verifiche = {}
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        path = Path(tmp)/"sintetico.tsv"
        for j in (conf-1,conf,conf+1):
            path.write_text("".join(raw[:1+j*pn.esempi_per_passo]))
            verifiche[j] = piano.verifica_registro(path,pn,j)
        j = next(i for i in range(conf,conf+8) if tipo(indice[pn.lotti[i][0]])!="mm")
        k = 1+j*pn.esempi_per_passo
        x = indice[pn.lotti[j][0]]
        y = next(r["scena"] for r in indice.values() if r["passaggio"]==1 and
                 r["sha256"]==x["sha256"] and tipo(x)==tipo(r))
        for motivo, sost in [("sostituzione",[f"{j}\t{y}\n"]),("omissione",[]),("ripetizione",[raw[k]]*2)]:
            path.write_text("".join(raw[:k]+sost+raw[k+1:]))
            try:
                piano.verifica_registro(path,pn,j+1)
            except ValueError as err:
                verifiche[motivo] = str(err)
            else:
                raise ValueError(motivo)
    return dict(passaggio=conf, gruppi=verifica_gruppi(pn,indice), registri=verifiche,
                estremi={j:[tipo(indice[b[0]]) for b in pn.lotti[j:j+8]] for j in (0,conf-8,conf,2*conf-8)})


def pacchetti(out, ris, base):
    out.mkdir(parents=True)
    info = controlla(base)
    esigi(info["riserve"]==P.sha256_file(ris/"indice.json"),"collegamento")
    n = info["piano"]
    esigi(1024<=n<=4096,"disponibilità")
    rows = list(comune(base,n))
    indice = {r["scena"]:r for r in rows}
    esigi(len(rows)==len(indice)==16*n,"scene")
    pn = piano.costruisci(rows,A.SEME,1,8)
    P.write_new_json(out/"confine.json",confine(pn,indice,out))
    scrivi(out/"metadati.jsonl",[dict(scena=r["scena"], png=r["sha256"], passaggio=r["passaggio"],
                                      compito=tipo(r), **r["meta"]) for r in rows])
    esempio = next(r for r in leggi(base/"geometrie.jsonl")[:n]
                   if any("/" in s and "-" in s for s in r["gold"].values()))
    scrivi(out/"esempio.jsonl",[r for r in rows if r["sha256"]==esempio["png"]])
    file = out/"S"/TAR
    file.parent.mkdir(parents=True)
    png = dati.carica_png(MM/TAR,rows[:8*n])
    with tarfile.open(file,"x") as tar:
        for r in rows:
            if tipo(r)=="mm":
                raw = png[r["scena"]]
            else:
                path = BASE if r["meta"]["fonte"]=="train" else base
                raw = (path/"png"/(r["sha256"]+".png")).read_bytes()
            esigi(dati.sha256_bytes(raw)==r["sha256"],"immagine")
            P.add_member(tar,r["membro"],raw)
    del png
    with tarfile.open(file) as tar:
        esigi(tar.getnames()==[r["membro"] for r in rows],"TAR")
    sha = P.sha256_file(file)
    for v in A.VARIANTI:
        dest = out/v
        if v!="S":
            (dest/"png").mkdir(parents=True)
            os.link(file,dest/TAR)
        path = dest/"selezione.jsonl"
        scrivi(path,[scena(r,v) for r in rows])
        lette, conti = F.scene_selezione(path)
        esigi(all(a==scena(r,v) for a,r in zip(lette,rows,strict=True)),"rilettura")
        manifest = dict(job_id=os.environ["SLURM_JOB_ID"], esito="conforme",variante=v, origine=str(base),
                        ordine=pn.identita(),conteggi=conti, meta=P.sha256_file(out/"metadati.jsonl"),
                        file=[dict(file=TAR,sha256=sha),dict(file=path.name,sha256=P.sha256_file(path))])
        P.write_new_json(dest/"manifest.json",manifest)
        F.verifica_ordine(dest,lette,pn.identita())
        ric = bozza(v,out,P.sha256_file(dest/"manifest.json"),len(pn.lotti))
        P.refuse_existing(ricetta.percorsi(ric)["destinazione"])
        P.write_new_json(out/(v+".json"),ric)
    sigilla(out, produzione=P.sha256_file(base/"indice.json"), piano=pn.identita(),
            byte_tar=file.stat().st_size, immagini=len({r["sha256"] for r in rows}))
