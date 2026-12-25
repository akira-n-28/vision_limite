"""Solo CPU. Materializza e sigilla tutte le esclusioni prima dell'ampliamento."""
from __future__ import annotations

import io
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path

from PIL import Image, ImageDraw

import recupero_pacchetti as W
from recupero_pacchetti import D, G, P, C, F, dati, esigi, scrivi, leggi
from limite_vl import prevenzione as A

ROOT = D.ROOT
BASE = ROOT / "data/recupero-c3/33400"
MM = ROOT / "data/f1/mm-1"
CONFIG = ROOT / "config/prevenzione_c3.json"
ORIGINE = {"protocollo.json": "56d56816c3c7e30c6f4ae3c87ce859622b8dbbb4b30a4fbb0cb68e0388d2f72e",
           "esito.json": "3ab8bf689ec4abd19479ff91e0158602a54452b428c42f1987546dc6c7200888",
           "istanze.jsonl": "1e418fca47b6835553ccd4dbba8b684b35ad8aa646a27cff40f413aba5e7bea4"}


def leggi_json(p):
    return json.loads(p.read_bytes())


def configurazione():
    cfg = leggi_json(CONFIG)
    esigi(cfg["seme"] == A.SEME, "seme")
    return cfg


def sigilla(out, **info):
    files = {str(f.relative_to(out)): P.sha256_file(f) for f in sorted(out.rglob("*")) if f.is_file()}
    P.write_new_json(out/"indice.json", dict(job=os.environ["SLURM_JOB_ID"], codice=P.code_identity(),
                     protocollo=P.sha256_file(CONFIG), file=files, **info))
    print("indice", out, P.sha256_file(out/"indice.json"), flush=True)


def controlla(out):
    idx = leggi_json(out/"indice.json")
    esigi(idx["job"] == out.name and idx["protocollo"] == P.sha256_file(CONFIG), "indice o protocollo")
    for f, sha in idx["file"].items():
        esigi(P.sha256_file(out/f) == sha, f)
    return idx


def storiche():
    for k, sha in ORIGINE.items():
        esigi(P.sha256_file(BASE/k) == sha, k)
    rows = W.verifica_sorgente(BASE)
    used, idx = D.esclusioni()
    for _, gruppo in groupby(rows, lambda r: r["famiglia"]):
        C.verifica_famiglia(list(gruppo), used)
    train = [r for r in rows if r["split"] == "train"]
    esigi(len(train) == 1024 and len(rows) == 1184, "33400")
    return train, used, idx


def sviluppo(out):
    nome = "mm-sviluppo"
    key = MM.with_name("mm-1-chiave")
    man = F.leggi_manifest(MM, W.ricetta.carica(D.RIF)["corpus"]["manifest_sha256"])
    F.verifica_chiavi(MM, key, [nome])
    f, tar = F.file_pacchetto(nome)
    F.verifica_file(MM, [f, tar], man)
    originali = leggi(key/nome/"chiave.jsonl")
    W.V.mm_punteggio.verifica_chiave(originali)
    vis = {r["id"]: r for r in dati.ingressi_valutazione(MM/f)}
    gruppi = defaultdict(list)
    for k in originali:
        gruppi[k["famiglia"], k["coppia"]].append(k)
    usate = set()
    for split, quote in [("mm", (44, 42, 42)), ("mm-tecnica", (4, 6, 6))]:
        keys = []
        for fam, n in zip(("formule", "grafici", "pagine"), quote, strict=True):
            for g in sorted(gruppi, key=lambda g: (-len(gruppi[g]), C.impronta([A.SEME, g]))):
                if g[0] == fam and g not in usate and len(gruppi[g]) <= n:
                    keys.extend(gruppi[g])
                    usate.add(g)
                    n -= len(gruppi[g])
            esigi(n == 0, "quota sviluppo")
        W.V.mm_punteggio.verifica_chiave(keys)
        png = dati.immagini_tar(MM/tar, {k["immagine"] for k in keys})
        for k in keys:
            raw = png[k["immagine"]]
            esigi(all(vis[k["id"]][c] == k[c] for c in W.cieco.VISIBLE_FIELDS)
                  and dati.sha256_bytes(raw) == k["sha256"], "mm-sviluppo")
            if split == "mm-tecnica":
                D.pilota.scrivi_byte(out/split/k["immagine"], raw)
        scrivi(out/"chiavi"/(split+".jsonl"), keys)
        scrivi(out/(split+".jsonl"), [vis[k["id"]] for k in keys])


def sfondo(out, dims, righe=False):
    w, h = dims
    p = out/("righe" if righe else "bianco")/f"{w}x{h}.png"
    if not p.exists():
        p.parent.mkdir(exist_ok=True)
        im = Image.new("RGB", tuple(dims), "white")
        if righe:
            pen = ImageDraw.Draw(im)
            for x in range(12, w, 24):
                pen.line(((x, 0), (x, h-1)), fill=(128, 128, 128), width=2)
        im.save(p)
        with Image.open(p) as check:
            esigi(check.mode == "RGB" and check.size == (w, h) and
                  (righe or check.getextrema() == ((255,255),)*3), "controllo neutro")
    return str(p.relative_to(out))


def riserve(out):
    out.mkdir(parents=True)
    (out/"png").mkdir()
    cfg = configurazione()
    P.write_new_json(out/"criteri.json", cfg)
    _, usati, idx = storiche()
    storico = usati.copy()
    rows = []
    with ProcessPoolExecutor(max_workers=int(os.environ["SLURM_CPUS_PER_TASK"])) as pool:
        for quota in cfg["riserve"]:
            rr, _ = D.genera(out, pool, quota, storico, usati, idx, seme=A.SEME)
            rows.extend(rr)
    scrivi(out/"chiavi/istanze.jsonl", rows)
    sviluppo(out)
    conteggi = {}
    for split in ("traiettoria", "finale"):
        pairs = list(A.pannello([r for r in rows if r["split"] == split], split == "traiettoria"))
        inputs, keys = zip(*sorted(pairs, key=lambda p: p[0]["id"]))
        for i in inputs:
            if "bianco" in i["casi"]:
                i["bianco"] = sfondo(out, i["dimensioni"])
            if "irrilevante" in i["casi"]:
                i["irrilevante"] = sfondo(out, i["dimensioni"], True)
        scrivi(out/(split+".jsonl"), inputs)
        scrivi(out/"chiavi"/(split+".jsonl"), keys)
        conteggi[split] = Counter(c for i in inputs for c in i["casi"])
        n, m = (16, 4) if split == "traiettoria" else (128, 64)
        attesi = dict(ordinata=n, estrazione=n, integrata=m, Violetto_testo=m, bianco=m, estratta=m, parziale=m)
        if split == "finale":
            attesi.update(invarianza=32, coerente=16, irrilevante=16)
        esigi(conteggi[split] == attesi, split)
    testi, chiavi = [], []
    for j in range(8):
        dims = [512+32*(j%4)]*2
        for tipo, q, gold in A.procedure(j):
            ident = C.impronta([A.SEME, q])[:24]
            testi.append(dict(id=ident, testo=q, bianco=sfondo(out, dims)))
            chiavi.append(dict(id=ident, tipo=tipo, gold=gold, trattenuto=tipo=="combinatoria"))
    esigi(len({t["testo"] for t in testi} - {q for _, q, _ in W.V.procedure()}) == 32, "riciclo")
    scrivi(out/"trasferimento.jsonl", testi)
    scrivi(out/"chiavi/trasferimento.jsonl", chiavi)
    for r in rows:
        esigi(P.sha256_file(out/"png"/(r["png"]+".png")) == r["png"], "png")
    sigilla(out, conteggi=conteggi, origine=ORIGINE, esclusioni=C.impronta(sorted(usati)),
            mm=128, trasferimento=32, tecnico=16)
    controlla(out)
