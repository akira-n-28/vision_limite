"""Fonti cieche e prefissi della batteria finale. Niente metadati con risposte."""
import io
import json

from PIL import Image

import prevenzione_traiettoria as G
import prevenzione_riserve as R
from prevenzione_run import B, CRITERI, OUT, P, ROOT, esigi, indice
from limite_vl import prevenzione_finale as F, processing as PR
from limite_vl.recupero_c3 import impronta

PROGRAMMA = "f177542c50f907ba874627d66ab29e7ec23a2bc874a803d9c2cdb22faffd6ae4"


def mm_sviluppo(sub):
    f, tar = R.F.file_pacchetto("mm-sviluppo")
    man = R.F.leggi_manifest(R.MM, R.W.ricetta.carica(R.D.RIF)["corpus"]["manifest_sha256"])
    raw = {}
    ident = R.F.verifica_file(R.MM, [f, tar], man, raw)
    originali = {r["id"]: r for r in R.dati.ingressi_valutazione(R.MM/f, raw[f])}
    esigi(all(originali[r["id"]] == r for r in sub), "mm-sviluppo")
    return R.dati.immagini_tar(R.MM/tar, {i["immagine"] for i in sub}, raw[tar]), ident


def immagine(nome, raw, dimensioni=None):
    with Image.open(io.BytesIO(raw)) as im:
        im.load()
        w, h = im.size
        esigi(im.format == "PNG" and im.mode == "RGB" and dimensioni in (None, [w, h]), "RGB e geometria")
        if nome.startswith(("bianco/", "righe/")):
            esigi(nome.endswith(f"/{w}x{h}.png"), "percorso sfondo")
            bianco = nome.startswith("bianco/")
            linea = b"".join(bytes([128 if not bianco and x % 24 in (12, 13) else 255])*3 for x in range(w))
            esigi(im.tobytes() == linea*h, "sfondo")
    return dict(sha256=R.dati.sha256_bytes(raw), dimensioni=[w, h], patch=PR.exact_patches(h, w))


def carica():
    idx = indice("33485")
    esigi(P.sha256_file(ROOT/"config/prevenzione_c3.json") == CRITERI == idx["criteri.json"], "criteri")

    def leggi(nome):
        return B.verificati(OUT/"33485"/nome, idx[nome])

    criteri = json.loads(leggi("criteri.json"))
    vis = {p: [json.loads(l) for l in leggi(p+".jsonl").splitlines()] for p in F.PANNELLI}
    rows = F.ingressi(vis)
    piano = F.programma(rows)
    esigi(impronta(piano) == PROGRAMMA and criteri["seme"] == F.A.SEME and
          all(a["limite"] == criteri["limiti"].get(a["condizione"], 3072) for a in piano), "piano finale")
    png, ident = mm_sviluppo(vis["mm"])
    immagini = {}
    for a in piano:
        nome = a["immagine"]
        if not nome:
            continue
        if nome not in immagini:
            if a["pannello"] != "mm":
                png[nome] = leggi(nome)
            immagini[nome] = immagine(nome, png[nome])
        info = immagini[nome]
        r = rows[a["id"]]
        esigi(r.get("dimensioni", info["dimensioni"]) == info["dimensioni"], "dimensioni")
        if nome.startswith("png/"):
            esigi(info["sha256"] == r["png"], "grafico")
    return rows, piano, png, dict(mm=ident, immagini=immagini, programma=PROGRAMMA, criteri=criteri)


def codifica(proc, a, prompt, png, immagini):
    nome = a["immagine"]
    raw = png[nome] if nome else None
    b = G.Z.batch_byte(proc, prompt, raw)
    ids = b["input_ids"][0].tolist()
    d = dict(ids=ids, immagine=nome, sha256=None)
    if nome:
        info = immagini[nome]
        w, h = info["dimensioni"]
        n = info["patch"]//4
        j = ids.index(PR.VISION_START_ID)
        sha = R.dati.sha256_bytes(raw)
        esigi(sha == info["sha256"] and ids.count(PR.VISION_START_ID) == ids.count(PR.VISION_END_ID) == 1
              and ids[j+1:j+n+2] == [PR.IMAGE_PAD_ID]*n + [PR.VISION_END_ID] and ids.count(PR.IMAGE_PAD_ID) == n
              and b["spatial_shapes"].tolist() == [[h//16, w//16]]
              and int(b["pixel_attention_mask"].sum()) == info["patch"], "byte PNG o token visivi")
        d.update(sha256=sha, inizio=j+1, token_visivi=n, dimensioni=[w, h],
                 pixel=R.dati.sha256_bytes(b["pixel_values"].numpy().tobytes()))
    else:
        esigi(not {PR.IMAGE_PAD_ID, PR.VISION_START_ID, PR.VISION_END_ID}.intersection(ids), "testo puro")
    return b, d


def statici(proc, rows, piano, png, immagini):
    prefissi = {}
    for a in piano:
        i, c = a["id"], a["condizione"]
        if c in F.DINAMICHE or c in prefissi.setdefault(i, {}):
            continue
        prefissi[i][c] = codifica(proc, a, rows[i]["casi"][c], png, immagini)[1]
    for v in prefissi.values():
        if "coerente" in v:
            gruppi = [v[c] for c in ("bianco", "coerente", "irrilevante")]
            esigi(len({tuple(d["ids"]) for d in gruppi}) == 1 and len({d["sha256"] for d in gruppi}) ==
                  len({d["pixel"] for d in gruppi}) == 3, "contesti")
    return prefissi
