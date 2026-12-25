"""Contratto tecnico disgiunto. Unici ingressi ammessi dal codice GPU."""
from __future__ import annotations

import io
import os
from collections import Counter
from pathlib import Path

from PIL import Image

import recupero_tecnico as T
import prevenzione_dati as B
from prevenzione_riserve import (A, C, D, F, G, W, P, esigi, leggi, scrivi, sigilla, controlla, sfondo, BASE,
                                 configurazione, leggi_json)
from limite_vl import recupero_pannelli as V

H = T.cpu
STORICO = D.ROOT/"outputs/recupero-c3/33403"
SHA = {"modelli.json":"595b0e4abdd9eb982c5099b816457132d33166650ca4b8b08ed72a01e0067626",
       "programma.json":"968afe03096a9d011a5e1e0b0dc3474ed76173ab3996d645b59d7b030da378ef",
       "predizioni-I.jsonl":"b0d85e4332f4c39d9c1fb4d58c235ac9541f8c643ec38cb0479231770b066f85",
       "predizioni-Violetto.jsonl":"84e3c5b2ec4404fb32ae7f689a6ba56e56974466c708fb0cc1a0df139216f13b"}


def sorgenti(pac):
    rif = T.ricetta.carica(D.RIF)
    pesi = T.caricamento.pesi(rif["modello"])
    T.ricetta.controlla_pesi(rif,pesi)
    for k,sha in SHA.items():
        esigi(P.sha256_file(STORICO/k)==sha,k)
    i = leggi_json(STORICO/"modelli.json")["modelli"]["I"]
    esigi(i["adapter"]==P.sha256_file(H.I/"vl_adapter.safetensors")==H.SHA_I and
          i["vl_config"]==P.sha256_file(H.I/"vl_config.json") and
          i["tensori"]==H.trainer.impronta_file_adapter(H.I/"vl_adapter.safetensors"), "I 32191")
    assenti = []
    for v in A.VARIANTI:
        r = T.ricetta.carica(pac/(v+".json"))
        esigi(r["modello"]["adapter_iniziale"]==rif["modello"]["adapter_iniziale"],"origine I")
        dest = T.ricetta.percorsi(r)["destinazione"]
        P.refuse_existing(dest)
        assenti.append(str(dest))
    return dict(pesi=pesi, storico=SHA, I=i, assenti=assenti, codice={str(f.relative_to(D.ROOT)):P.sha256_file(f)
                for d in ("src/limite_vl","scripts","config","slurm") for f in (D.ROOT/d).rglob("*")
                if f.is_file() and f.suffix in (".py",".json",".sbatch",".sh")})


def archivio(proc):
    esigi(P.sha256_file(H.PAC/"indice.json")==H.INDICE,"33401")
    for f,sha in H.leggi(H.PAC/"indice.json")["file"].items():
        if f.startswith(("tecnico/","chiavi/tecnico.")):
            esigi(P.sha256_file(H.PAC/f)==sha,f)
    keys = {(k["id"],k["condizione"]):k for k in leggi(H.PAC/"chiavi/tecnico.jsonl")}
    mod = H.leggi(STORICO/"modelli.json")["modelli"]
    ingressi = T.programma(leggi(T.TECNICO/"ingressi.jsonl"))
    vecchi = {}
    for m in ("Violetto","I"):
        for r,p in zip(ingressi[m],leggi(STORICO/f"predizioni-{m}.jsonl"),strict=True):
            if m=="I" and r["condizione"]==V.T:
                continue
            x = r["id"]
            k = keys[x,r["condizione"]]
            ex = (T.pilota.esempio_violetto(proc,r["testo"]) if m=="Violetto" else
                  T.pilota.esempio_c3(proc,(T.TECNICO/r["immagine"]).read_bytes(),r["testo"]))
            T.E.valida_predizione(p,r,k,mod[m],ex.input_ids.tolist(),proc.tokenizer)
            vecchi[x,"Violetto_testo" if m=="Violetto" else "101"] = p
    esigi(len(vecchi)==16,"riuso")
    return vecchi


def programma(out, righe, cal):
    # L'ordine di ammissione precede i risultati. Nessuna scelta dai punteggi.
    vecchi = {k["famiglia"]:k for k in leggi(H.PAC/"chiavi/tecnico.jsonl") if k["condizione"]==V.T}
    ingressi = {r["id"]:r for r in leggi(T.TECNICO/"ingressi.jsonl") if r["condizione"]==V.NT}
    for j,r in enumerate(righe[:8]):
        k = vecchi[r["geometria"]]
        raw = ingressi[k["id"]]
        i = G.da_specifica(r["specifica"])
        dims = [i.stile["width"],i.stile["height"]]
        bianco = sfondo(out,dims)
        esigi(P.sha256_file(out/bianco)==P.sha256_file(T.TECNICO/raw["immagine"]), "stesso bianco")
        yield (dict(id=k["id"], testo=raw["testo"], bianco=bianco, matrice=j<4, storico=True),
               dict(id=k["id"],famiglia=r["famiglia"],tipo=k["tipo"],gold=k["gold"]))
    for j,r in enumerate(cal[:4]):
        i = G.da_specifica(r["specifica"])
        op = G.ALGEBRICI[j%2]
        q = G.domanda(i,op)
        f = G.premesse(i)
        dims = [i.stile["width"],i.stile["height"]]
        x = C.impronta([r["png"],op])[:20]
        d = dict(id=x,testo=f+"\n"+q,bianco=sfondo(out,dims),matrice=j<2,storico=False)
        if j<2:
            ruolo = ("retta_2","parabola")[j]
            d.update(grafico="png/"+r["png"]+".png", righe=sfondo(out,dims,True),
                     griglia=sfondo(out,[640,640] if dims!=[640,640] else [512,512]), domanda=q,
                     parziale=V.parziali(i,ruolo), ordinata=f"What is the y-coordinate of point {i.lettera(ruolo)}?")
        yield d,dict(id=x,famiglia=r["famiglia"],tipo=op,gold=r["gold"][op],fatti=f,
                     y=str(i.punti()[("retta_2","parabola")[j%2]][1]))
    for j,k in enumerate((0,2,1,0)):
        tipo,q,gold = list(A.procedure(8+j))[k]
        x = C.impronta(q)[:20]
        i = G.da_specifica(cal[j]["specifica"])
        yield (dict(id=x,testo=q,bianco=sfondo(out,[i.stile["width"],i.stile["height"]]),matrice=j<2,storico=False),
               dict(id=x,famiglia=x,tipo=tipo,gold=gold))


def prepara(out, ris, pac, cpu):
    out.mkdir(parents=True)
    controlla(ris)
    idx = controlla(cpu)
    esigi(idx["pacchetto"]==P.sha256_file(pac/"indice.json"),"verifica CPU")
    fonti = sorgenti(pac)
    proc = D.pilota.processore_cpu()
    old = archivio(proc)
    cal = [r for r in leggi(ris/"chiavi/istanze.jsonl") if r["split"]=="tecnica"]
    hist = [r for r in leggi(BASE/"istanze.jsonl") if r["split"]=="cal"]
    inputs,keys = zip(*programma(out,hist,cal))
    esigi(len({r["id"] for r in inputs})==16 and sum(r["matrice"] for r in inputs)==8 and
          len({r["famiglia"] for r in keys})==14,"campione")
    scrivi(out/"ingressi.jsonl",inputs)
    scrivi(out/"chiavi.jsonl",keys)
    lotti = []
    (out/"png").mkdir()
    for r in cal:
        nome = r["png"]+".png"
        D.pilota.scrivi_byte(out/"png"/nome,(ris/"png"/nome).read_bytes())
    for k in (0,8):
        gruppi = [list(B.viste(r,j,j%2)) for j,r in enumerate(cal[k:k+8])]
        for j,t in enumerate(B.COMPITI):
            righe = [g[j] for g in gruppi]
            for v in (("S","VT") if j>=2 else ("S",)):
                lotti.append(dict(tipo=t,forma=k//8,con_D=v=="VT",v=v,righe=righe))
    mm = []
    for k in leggi(ris/"chiavi/mm-tecnica.jsonl"):
        raw = (ris/"mm-tecnica"/k["immagine"]).read_bytes()
        D.pilota.scrivi_byte(out/"png"/(k["sha256"]+".png"),raw)
        mm.append(dict(scena=k["id"],sha256=k["sha256"],domanda=k["domanda"],target={"S":k["risposta"]},
                       dimensioni=list(Image.open(io.BytesIO(raw)).size)))
    mm.sort(key=lambda r:processing_size(r["dimensioni"]))
    lotti.extend(dict(tipo="mm",forma=j//8,con_D=False,v="S",righe=mm[j:j+8]) for j in (0,8))
    for j,l in enumerate(lotti):
        rr = l["righe"]
        png = {r["scena"]:(out/"png"/(r["sha256"]+".png")).read_bytes() for r in rr}
        esigi(all(W.dati.sha256_bytes(png[r["scena"]])==r["sha256"] for r in rr),"byte tecnici")
        ms = H.controlla_lotto(proc,rr,png,j,[l["v"]])
        l.update(denominatore=sum(m["token"] for m in ms),larghezza=ms[0]["larghezza"],
                 patch=max(m["patch"] for m in ms))
    P.write_new_json(out/"lotti.json",dict(lotti=lotti))
    sigilla(out, sorgenti=fonti, pac=pac.name, cpu=cpu.name, riserve=ris.name, riusi=len(old),
            criteri=configurazione(),conteggi=dict(storici=16,nuovi=16,celle=24,contenuto=4,griglia=2))


def processing_size(dims):
    return H.processing.exact_patches(*reversed(dims))
