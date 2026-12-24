"""Materializza il corpus e le chiavi di sviluppo. Nessun caricamento del modello."""
from __future__ import annotations

import json
import os
import sys
import tarfile
from collections import Counter
from itertools import groupby
from pathlib import Path

from PIL import Image

import recupero_dati as D
from limite_vl import (algebra_grafico as G, cieco, f1_dati as F, piano, pilota1_dati as dati,
                       provenance as P, recupero_c3 as C, recupero_pannelli as V, ricetta, riferimento_c3 as R)
from limite_vl.recupero_c3 import esigi

scrivi = D.pilota.scrivi_jsonl
leggi = D.pilota.leggi_jsonl


def verifica_sorgente(base):
    esito = json.loads((base / "esito.json").read_text())
    prot = json.loads((base / "protocollo.json").read_text())
    esigi(esito["istanze"] == P.sha256_file(base / "istanze.jsonl") and prot["seme"] == C.SEME, "origine")
    righe = leggi(base / "istanze.jsonl")
    used, _ = D.esclusioni()
    esigi(C.impronta(sorted(used)) == prot["esclusioni"], "indici cambiati")
    attese = [(split, tipo, j) for split, tipo, n, _ in C.QUOTE for j in range(n)]
    gruppi = []
    for _, gruppo in groupby(righe, lambda r: r["famiglia"]):
        rows = list(gruppo)
        ist = C.verifica_famiglia(rows, used)
        r = rows[0]
        gruppi.append((r["split"], r["tipo"], r["indice"]))
        esigi(ist[0] == G.campiona(r["chiave"], True if r["tipo"] == "pendenza" else None), "chiave")
        for r, i in zip(rows, ist):
            png = base / "png" / (r["png"] + ".png")
            esigi(P.sha256_file(png) == r["png"], "PNG")
            with Image.open(png) as img:
                esigi(img.mode == "RGB" and img.size == (i.stile["width"], i.stile["height"]), "dimensioni")
            for op in G.ALGEBRICI:
                C.verifica_risposte(i, op, C.risposte(i, op))
    esigi(gruppi == attese, "quote o indici")
    return righe


def bozza(var, cartella, digest):
    r = ricetta.carica(D.RIF)
    r["nome"] = "bozza-recupero-c3-" + var.lower()
    r["scopo"] = f"Bozza {var} per sola verifica. LR provvisori. Nessun training autorizzato."
    r["destinazione"] = "${OUTPUT_ROOT}/runs/" + r["nome"]
    r["corpus"] = dict(percorso=cartella, manifest_sha256=digest)
    r["modello"].update(vision_precision="bf16", prodotti_proiettori="bf16",
                        adapter_iniziale=dict(percorso="${OUTPUT_ROOT}/" + R.CHECKPOINT.split("/", 1)[1],
                                              sha256=R.ADAPTER_SHA256, origine="R 32194 passo 3605, soli pesi"))
    r["piano"].update(seme=C.SEME, esempi_per_passo=8)
    a = r["addestramento"]
    a.update(coda="nuova", lr=0.0001, warmup_passi=13, checkpoint_ogni_passi=256)
    a["ottimizzatore"]["normuon"]["lr"] = 0.0012
    r["valutazione"].update(insiemi=None, valuta_ai_passi=[], intermedie=[], finali=[])
    return ricetta.valida_ricetta(r)


def selezioni(rows, cal=False):
    for j, r in enumerate(rows):
        i = G.da_specifica(r["specifica"])
        for op in ([G.compito_base(j)] if cal else G.ALGEBRICI):
            nome = ("cal-" if cal else "rc-") + C.impronta([r["famiglia"], r["membro"], op])[:20]
            yield dict(scena=nome, origine=F.ALGEBRA, coppia=None, variante=None, famiglia=G.FAMIGLIA,
                       compito="algebra/" + op, capacita="algebra dal grafico", domanda=G.domanda(i, op),
                       opzioni=None, membro=nome+".png", sha256=r["png"],
                       dimensioni=[i.stile["width"], i.stile["height"]]), C.risposte(i, op)


def corpus(base, out, rows):
    items = list(selezioni(rows))
    ordine = piano.costruisci([i for i, _ in items], C.SEME, 1, 8).identita()
    esigi(ordine["passi"] == 256, "piano")
    tar = "png/addestramento.tar"
    file = out / "A" / tar
    file.parent.mkdir(parents=True)
    with tarfile.open(file, "x") as archive:
        for i, _ in items:
            P.add_member(archive, i["membro"], (base / "png" / (i["sha256"]+".png")).read_bytes())
    with tarfile.open(file) as archive:
        esigi(archive.getnames() == [i["membro"] for i, _ in items], "membri TAR")
    dati.carica_png(file, [i for i, _ in items])
    manifests = {}
    for var in C.VARIANTI:
        dest = out / var
        if var != "A":
            (dest / "png").mkdir(parents=True)
            os.link(file, dest / tar)
        scenes = [dict(i, risposta=t[var]) for i, t in items]
        scrivi(dest / "selezione.jsonl", scenes)
        lette, conti = F.scene_selezione(dest / "selezione.jsonl")
        esigi(lette == scenes and conti["immagini_distinte"] == 1024, "selezione")
        manifest = dict(job_id=os.environ["SLURM_JOB_ID"], esito="conforme", variante=var,
                        origine=str(base), ordine=ordine, conteggi=conti,
                        selezione_senza_target=C.impronta([i for i, _ in items]),
                        file=[dict(file=f, sha256=P.sha256_file(dest / f)) for f in ("selezione.jsonl", tar)])
        P.write_new_json(dest / "manifest.json", manifest)
        F.verifica_ordine(dest, scenes, ordine)
        info = F.verifica_file(dest, ["selezione.jsonl", tar])
        manifests[var] = info
        r = bozza(var, "${DATA_ROOT}/recupero-c3/" + out.name + "/" + var, info["manifest_sha256"])
        P.refuse_existing(ricetta.percorsi(r)["destinazione"])
        P.write_new_json(out / (r["nome"]+".json"), r)
    esigi(len({m["file"][tar] for m in manifests.values()}) == 1 and
          len({m["file"]["selezione.jsonl"] for m in manifests.values()}) == 3, "identità TAR/selezioni")
    return manifests


def conserva(out):
    pac = "mm-sviluppo"
    mm = Path(os.environ["DATA_ROOT"]) / "f1/mm-1"
    key = mm.with_name("mm-1-chiave")
    man = F.leggi_manifest(mm, ricetta.carica(D.RIF)["corpus"]["manifest_sha256"])
    F.verifica_chiavi(mm, key, [pac])
    ingressi, tar = F.file_pacchetto(pac)
    F.verifica_file(mm, [ingressi, tar], man)
    originali = leggi(key / pac / "chiave.jsonl")
    ids = V.conservazione(originali)
    visible = [i for i in dati.ingressi_valutazione(mm / ingressi) if i["id"] in ids]
    answers = {k["id"]: k for k in originali if k["id"] in ids}
    png = dati.immagini_tar(mm / tar, {i["immagine"] for i in visible})
    esigi(len(visible) == 64, "ID di conservazione")
    for i in visible:
        k = answers[i["id"]]
        esigi(all(i[c] == k[c] for c in cieco.VISIBLE_FIELDS) and
              dati.sha256_bytes(png[i["immagine"]]) == k["sha256"], "mm-sviluppo")
    scrivi(out / "sviluppo" / "mm.jsonl", visible)
    scrivi(out / "chiavi" / "mm.jsonl", [answers[i["id"]] for i in visible])
    return dict(pacchetto=pac, originale=str(mm), manifest=man[1],
                famiglie=Counter(k["famiglia"] for k in answers.values()),
                coppie=V.mm_punteggio.verifica_chiave(list(answers.values())))


def immagini(base, root, inputs):
    for file in sorted({i["immagine"] for i in inputs if i["immagine"]}):
        path = root / file
        if file.startswith("bianco-"):
            dims = tuple(map(int, path.stem.split("-")[1].split("x")))
            Image.new("RGB", dims, "white").save(path)
            with Image.open(path) as im:
                esigi(im.mode == "RGB" and im.size == dims and im.getextrema() == ((255, 255),)*3, "bianco")
        else:
            os.link(base / "png" / file, path)
        esigi(not set(cieco.png_chunks(path.read_bytes())) & cieco.TEXT_CHUNKS, "metadati PNG")


def main(base, out):
    D.pilota.nel_job("pacchetti")
    out.mkdir(parents=True)
    rows = verifica_sorgente(base)
    c = corpus(base, out, [r for r in rows if r["split"] == "train"])
    for tecnico, sub in [(False, "sviluppo"), (True, "tecnico")]:
        inputs, keys = map(list, zip(*V.pannelli(rows, tecnico)))
        root = out / sub
        scrivi(root / "ingressi.jsonl", inputs)
        scrivi(out / "chiavi" / (sub + ".jsonl"), keys)
        immagini(base, root, inputs)
        esigi(leggi(root / "ingressi.jsonl") == inputs and leggi(out / "chiavi" / (sub + ".jsonl")) == keys,
              "pannello")
    tecnici = list(selezioni([r for r in rows if r["split"] == "cal"], True))
    scrivi(out / "tecnico" / "lotti.jsonl", [dict(i, target=t) for i, t in tecnici])
    for i, _ in tecnici:
        nome = i["sha256"]+".png"
        if not (out / "tecnico" / nome).exists():
            os.link(base / "png" / nome, out / "tecnico" / nome)
    mm = conserva(out)
    info = dict(corpus=c, conservazione=mm, codice=P.code_identity(), origine=str(base),
                istanze=P.sha256_file(base / "istanze.jsonl"), limiti=V.LIMITI,
                primario="C-A, entrambe corrette per famiglia, stratificare per pendenza/apertura",
                file={str(f.relative_to(out)): P.sha256_file(f) for f in sorted(out.rglob("*")) if f.is_file()})
    P.write_new_json(out / "indice.json", info)
    print(c, mm, "indice", P.sha256_file(out / "indice.json"))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
