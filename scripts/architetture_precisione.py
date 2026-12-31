"""Vincolo fra misura H100, ottimizzatore seriale e prime due osservazioni reali di Mxy."""
import json
from pathlib import Path
from unittest.mock import patch

import torch

import normuon_confronto as C
from limite_vl import architetture as A, provenance as P, stato_tecnico as ST
from limite_vl.recupero_c3 import esigi


SCELTA = Path("config/normuon_scelta.json")


def certificato(root, digest):
    scelta = C.autenticato(SCELTA.resolve(),digest)
    d = root/scelta["job"]
    ix = C.autenticato(d/"indice.json",scelta["indice"])
    esigi(ix["ok"] and ix["confronto_valido"] and ix["origine"]==C.COD["arresto"]
          and all(ix[k]==scelta[k] for k in ("job","sha","albero"))
          and ix["stats"]==scelta["confronto"] and ix["stats"]["riduzioni"]["idoneo"]
          and ix["stats"]["storico"]["storico_riprodotto"] and scelta["politica"]==A.RIDUZIONI_FP32
          and ix["files"].keys()==scelta["firme"].keys(), "scelta non autenticata")
    for k,h in scelta["firme"].items():
        C.originale(d,ix["files"],k)
        esigi(ix["files"][k]["sha256"]==h, "impronta "+k)
    return scelta


def preventivo(root, out, digest, cfg):
    scelta = certificato(root,digest)
    prima = C.condizioni()
    d = root/scelta["job"]
    esigi(C.ambiente()==json.loads((d/"ambiente.json").read_bytes())["matmul"],"contesto H100")
    riferimento = json.loads((d/"riduzioni.json").read_bytes())
    dati = C.catture(root,"cuda")
    opzioni = dict(politica=A.politica(cfg))
    esigi(opzioni["politica"]==scelta["politica"],"politica del lettore")
    vecchi = C.fissi(dati,"storico")
    esigi(all(x["uguale_34007"] and x["errore"]>1e-3 for x in vecchi) and
          sum(x["incompatibili"] for x in vecchi)==499,"storico negativo")
    with C.M.riduzioni_fp32():
        corretti = C.fissi(dati,"riduzioni")
    ST.confronto(riferimento["quadrati"],corretti,"quadrati e controprova 34008")
    try:
        with patch.object(C.M,"polar_express",side_effect=ArithmeticError):
            C.passo(dati[0],opzioni)
    except ArithmeticError:
        esigi(prima==C.condizioni(),"isolamento su eccezione")
    else:
        raise ValueError("controprova non eseguita")
    esiti = []
    for z,ref in zip(dati,riferimento["ricorsioni"],strict=True):
        q = C.controlla_passo(z,"riduzioni",opzioni)
        p,y,c = C.passo(z,opzioni)
        # Gli estremi del percorso integrato diventano il riscontro puntuale nel trainer.
        esiti.append(dict(sito=z["sito"], passo=y["step"], confronto=q,
                          firme=ST.firma(dict(fattore=c["U"], direzione=c["delta"], nu=y["nu"],
                                              master=p, incremento=p-z["master_prima"]))))
        if q!=ref:
            P.write_new_json(out/"divergenza.json",esiti[-1])
        ST.confronto(ref,q,"ricorsione integrata 34008")
        esigi(q["ok"] and prima==C.condizioni(),"politica o isolamento")
    P.write_new_json(out/"preventivo.json",dict(ok=True, scelta=digest, esiti=esiti, backend=prima,
                     storico=499, incompatibili=0, controprova=corretti[5]["controprova"], eccezione=True))


def verifica_mxy(root, out, passo, cartella):
    from architetture_dati import leggi_json
    attesi = leggi_json(out/"preventivo.json")["esiti"]
    prova = leggi_json(cartella/"verifica.json")
    esigi(not prova["assenti"] and len(prova["siti"])==4 and not prova["primo_errore"], "tracce Mxy")
    dati = C.catture(root,"cpu")
    confronto = {}
    for z in dati:
        if z["dopo"]["step"]!=passo:
            continue
        i = z["sito"]
        r, = [r for r in prova["siti"] if r["sito"]==i]
        f = cartella/f"sito-{i}.pt"
        esigi(P.file_entry(f)==r["file"] and r["associata"] and r["storico"], "cattura Mxy")
        t = torch.load(f,map_location="cpu",weights_only=True)
        c = t["polare"]
        esigi(t["nome"]==z["nome"] and t["gruppo"]==dict(z["gruppo"],polar_express=A.RIDUZIONI_FP32)
              and t["gradiente"].equal(z["gradiente"]) and c["G_tilde"].equal(z["polare"]["G_tilde"])
              and t["master_prima"].equal(z["master_prima"]) and t["dopo"]["step"]==passo,
              "ingresso diverso dal 34007 "+str(i))
        a, = [x for x in attesi if x["passo"]==passo and x["sito"]==i]
        ST.confronto(a["firme"], ST.firma(dict(fattore=c["U"],direzione=c["delta"],nu=t["dopo"]["nu"],
                                               master=t["master_dopo"],incremento=t["incremento"])), "uscite Mxy")
        confronto[i] = dict(gradiente=ST.firma(t["gradiente"]), ingresso=ST.firma(c["G_tilde"]),
                             firme=a["firme"], scarto_fattore_34007=C.N.errore_relativo(c["U"],z["polare"]["U"]))
    esigi(set(confronto)==set(C.SITI),"quattro siti")
    P.write_new_json(out/f"Mxy-riscontro-{passo}.json",confronto)
