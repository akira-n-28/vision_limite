"""Vincolo fra i tre indici indipendenti, i sei slot logici e i prodotti fisici."""
from collections import Counter
import os
from pathlib import Path

import torch
from safetensors.torch import load_file

import matrice_ingressi as I
import matrice_pannello as M
import matrice_training as T
from matrice_training import ROOT, P, esigi, leggi_json, leggi
from limite_vl import caricamento as loader

INDICI = {
    "33636": "6dce180ef64185091843b14c797ede9d174e7168ab213228b3d810a9e6f128d3",
    "33637": "c6f422b2309e9d97733a82b8cb59a3cd764d8d32664ae8010ad74c0b7750a245",
    "33643": "b9e7512aa59a3dc863d23e42842f7d4c37e67734f2bc3d9c655d12f5e43d0b1c",
}
PANNELLO = "f425418ba888e483a4f883188b462f172d11ed86"
TRAIN = "e962510186c35093795ff58dfb9c3b8dad593fff"
ORDINE = {
    "c3-compatta": "33639", "diretto-esplicita": "33640", "memoria-compatta": "33620",
    "c3-esplicita": "33641", "diretto-compatta": "33642", "memoria-esplicita": "33621",
}
NUMERI = dict(c3=19, diretto=7, memoria=26)
FINALE = "checkpoint/passo-008192"
ADAPTER = FINALE + "/vl_adapter.safetensors"


def origini(p=ROOT, t=ROOT):
    """Le radici alternative leggono le copie leggere sul Mac. Nessuna riscrittura dei path."""
    ix = {}
    for j, digest in INDICI.items():
        d = (t if j == "33643" else p)/j
        f = d/"indice.json"
        esigi(f.resolve() == f and P.sha256_file(f) == digest, "indice "+j)
        x = ix[j] = leggi_json(f)
        esigi(x["ok"] is True and x["job"] == j and x["sha"] == (TRAIN if j == "33643" else PANNELLO), j)
        for n, ref in x["files"].items():
            f = d/n
            esigi(f.resolve() == f and dict(P.file_entry(f), path=str(ROOT/j/n)) == ref, n)
    esigi(ix["33637"]["precedenti"] == {"33636": INDICI["33636"]} and
          ix["33637"]["files"]["richieste.jsonl"]["sha256"] ==
          "c2d7a57e498c000a77eaaeb5b1bf40593a9f3b3f9d09e271d9f975f19bdbc47f" and
          ix["33643"]["files"]["matrice.json"]["sha256"] ==
          "33ae5fca415ea8bc70e86b67fd2f3ac2212d25f6c82b9709947df14969c0ca5d", "origini")
    return ix["33643"]


def piano(p=ROOT):
    panel, d = p/"33636/pannello", p/"33637"
    fam, vis = leggi(panel/"famiglie.jsonl"), M.mappa(panel, "visibili")
    ist = {i: I.G.da_specifica(s["specifica"]) for i,s in M.mappa(panel, "specifiche").items()}
    esigi(len(vis) == len(ist) == 128 and set(vis) == set(ist), "ID")
    for flag, n in [(None,32), ("ridotto",16), ("testo",4)]:
        esigi(Counter(f["tipo"] for f in fam if not flag or f[flag]) == dict.fromkeys(M.TIPI,n), "quote")
    for f in fam:
        i,j = f["ids"]
        esigi(vis[i]["png"] != vis[j]["png"] and all(vis[i][k] == vis[j][k]
              for k in ("ordinata","estrazione",*I.G.ALGEBRICI)) and
              {o: I.G.gold(ist[i],o) != I.G.gold(ist[j],o) for o in I.G.ALGEBRICI}
              == M.SENSIBILE[f["tipo"]], "coppia")
    ck = {c: c+"/passo-008192" for c in ORDINE}
    attese = list(I.richieste(fam, vis, {i:I.G.premesse(x) for i,x in ist.items()}, ck))
    rows = leggi(d/"richieste.jsonl")
    I.copertura(attese, rows)
    conti = I.conteggi(fam, rows)
    esigi(rows == attese and list(I.dipendenze(fam,rows)) == leggi(d/"dipendenze.jsonl") and
          all(leggi_json(d/"ingressi.json")[k] == v for k,v in conti.items()) and
          [conti[k] for k in ("logiche","statiche","distinte","dinamiche","fisiche_puro_comune")]
          == [4992,4224,1856,768,4352], "piano")
    I.rinvii(rows,leggi(d/"rinvii.jsonl"),leggi_json(d/"contratti.json"))
    return conti


def associa(t=ROOT, *, esplicita=False):
    tab, slots = leggi_json(t/"33643/matrice.json"), {}
    for c,job in ORDINE.items():
        via,sup = c.split("-")
        if esplicita and sup != "esplicita":
            continue
        rms = via == "memoria"
        nome = "r"+sup[0] if rms else c
        run = T.Z.destinazione(nome) if rms else T.run(c)
        r,cfg,h = T.T.carica_ricetta(T.S.file_ricetta(nome) if rms else T.percorso(c))
        x = tab[run.name]
        esigi(x["job"] == job and x["cella"] == nome and x["via"] == via and x["supervisione"] == sup
              and x["sha"] == (T.Z.REV if rms else TRAIN) and x["passo"] == 8192
              and x["percorso"] == str(run/FINALE) and x["identita"]["path"] == str(run/FINALE/"identita.json")
              and r["nome"] == run.name and h == x["ricetta"] == x["file"]["ricetta.json"]
              and x["iniziale"] == cfg["inizializzazione"]["adapter_sha256"]
              and cfg["contratto"] == I.L.A.CONTRATTO == "f1-prefill-vuoto"
              and {b["modello"]:b["sha256"] for b in x["basi"] if b["ok"]} == r["modello"]["pesi_sha256"],
              "associazione "+c)
        if rms:
            esigi(x["scala"] == "rms" and x["file"][ADAPTER] == T.Z.CELLE[nome][2], "RMS")
        else:
            f = t/job/"produzione.json"
            esigi(dict(P.file_entry(f),path=str(ROOT/job/f.name)) == x["certificato"] and
                  all(x[k] == v for k,v in leggi_json(f)["checkpoint"]["8192"].items()), "certificato")
        slots[c] = dict(x, run=run.name, slot=c+"/passo-008192")
    esigi(len(tab) == 6 and len(slots) == len({x["file"][ADAPTER] for x in slots.values()}) == (3 if esplicita else 6), "sei finali")
    return slots


def controlla_slot(c, x, r):
    esigi(r["cella"] == c and r["checkpoint"] == x["slot"] == c+"/passo-008192"
          and x["job"] == ORDINE[c] and r["modello"] == x["via"] == c.split("-")[0]
          and x["supervisione"] == c.split("-")[1], "pesi o slot")


def archivio(slots, *, solo_finale=False):
    """Inventario anche delle directory di predizione. Per le tappe fuori piano solo stat."""
    res = {}
    for sup in ("compatta","esplicita"):
        esigi(not os.path.lexists(T.run("memoria-"+sup)), "copia Memoria")
    for c,x in slots.items():
        d = Path(x["percorso"]).parents[1]
        files = res[c] = {}
        if solo_finale:
            paths = [d/n for n in (*x["file"], FINALE+"/identita.json", "consumati.tsv",
                                    "checkpoint/ULTIMO", "manifest-"+x["job"]+".json")]
            esigi(all(f.is_file() and f.stat().st_nlink == 1 for f in paths), "alias genitore")
            esigi(P.sha256_file(d/"consumati.tsv") == x["file"]["piano.tsv"], "consumi")
        else:
            paths = [d,*d.rglob("*")]
        for f in sorted(paths):
            esigi(f.resolve() == f, "alias "+str(f))
            n = str(f.relative_to(d))
            s = f.stat()
            files[n] = [s.st_size,s.st_mtime_ns,s.st_mode]
            if f.is_file() and (not n.startswith("checkpoint/passo-") or n.startswith(FINALE+"/")):
                files[n].append(P.sha256_file(f))
        ident = d/FINALE/"identita.json"
        a = leggi_json(ident)
        esigi(P.file_entry(ident) == x["identita"] and a["file"] == x["file"] and
              all(files[n][-1] == h for n,h in x["file"].items()) and
              (d/"checkpoint/ULTIMO").read_bytes() == b"passo-008192\n", "checkpoint "+c)
        rms = x["via"] == "memoria"
        path = T.S.file_ricetta(x["cella"]) if rms else T.percorso(c)
        r,cfg,_ = T.T.carica_ricetta(path)
        manifest = leggi_json(d/("manifest-"+x["job"]+".json"))
        esigi(r == leggi_json(d/"ricetta.json") and cfg == leggi_json(d/"config.json") == manifest["config"]
              and manifest["codice"]["commit"] == x["sha"] and manifest["job_id"] == x["job"], "run")
        w = load_file(str(d/ADAPTER))
        nomi = sum(a["gruppi"],[])
        esigi(len(nomi) == len(w) == NUMERI[x["via"]] and set(nomi) == set(w) and
              all(t.dtype == torch.float32 and torch.isfinite(t).all() for t in w.values()), "inventario")
        if rms:
            esigi(a["scala_lettori"] == {str(j):"rms" for j in (3,15,27,39)} and
                  {k:float(v) for k,v in w.items() if k.endswith(".alpha")} == x["gate"] and
                  I.C.impronta({n:I.L.G.tensore(t) for n,t in w.items()}) == x["adapter"], "lettori")
        else:
            esigi(a["gruppi"] == x["gruppi"], "gruppi")
    return res


def snapshot(slots):
    basi = loader.pesi({"encoder":"siglip2"})
    esigi(all(b["ok"] for b in basi) and all(x["basi"] == basi for x in slots.values()), "snapshot")
    extra = {}
    for d in (loader.snapshot_violetto(),loader.snapshot_encoder("siglip2")):
        for f in d.iterdir():
            if f.is_file():
                esigi(f.resolve().is_relative_to(ROOT.parents[1]/"hf"), "snapshot fuori progetto")
                if f.name != "model.safetensors":
                    extra[str(f)] = P.sha256_file(f)
    return dict(basi=basi, file=extra)
