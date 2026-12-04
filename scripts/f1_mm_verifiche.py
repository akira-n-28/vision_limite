#!/usr/bin/env python3
"""Due verifiche CPU sul mix F1 multimodale congelato (data/f1/mm-1, job 32093; incarico di Davide del 2026-12-03,
docs/SCHEDA_PILOTA_1.md §18.4). Si leggono i file del mix, con gli sha256 del manifest della preparazione prima e dopo,
e si scrive solo in --out: il mix resta intatto.

1. pHash contro pannello-v3. Il 32093 ha registrato 278 evidenze sui candidati esaminati, al più tre vicini per
   immagine (campione_mm.Decontaminazione.dopo, `query(...)[:3]`), e nel manifest le prime 200 di quelle che cadono
   negli esempi scelti. Qui, sui soli esempi scelti, tutte le corrispondenze entro distanza 4, senza tagli:
   - esempi delle famiglie nuove e del campione 32078 (esempi-mm.jsonl.gz): training dal tar, sviluppo dai pacchetti
     mm-sviluppo e mm-sviluppo-stile-nuovo (stessi byte, ritrovati per sha256);
   - per completezza, la geometria del training e il supplemento 32090, riportati a parte (il 32093 non li ha passati
     al pannello: la geometria viene da zero-1, il supplemento era stato controllato nel 32090);
   - stesso indice e stessa convenzione del 32093 (HashIndex a raggio 4 sulle voci con pHash, rgb-su-bianco/1);
   - controlli: sha256 dei pixel ricalcolati uguali a quelli registrati negli esempi; il taglio a tre vicini riprodotto
     sugli esempi nuovi contiene le 200 righe del manifest, che hanno 135 PNG distinti;
   - immagini uniche e corrispondenze per split, famiglia e benchmark, distribuzione delle distanze; F11 conserva l'esito
     noto (somiglianza accidentale con dynamath/sample9-00000-of-00009:285, job 32081);
   - da guardare: le corrispondenze più vicine e un campione stratificato (split × benchmark × famiglia) delle altre,
     più F11 come termine di confronto, in fogli PNG con l'immagine del mix accanto a quella del benchmark. Le voci si
     ritrovano coi lettori di scripts/panel_index.py (resolve_entries, che controllano pHash e pixel dell'indice); nei
     fogli e nei file ci sono solo immagini e identità delle voci, mai domande o soluzioni dei benchmark.
2. Campione storico. I 186 esempi di f1-addestramento-campione (copia di zero-1 nel mix) incrociati col training nuovo
   (selezione.jsonl): stessa immagine e stessa domanda, immagine presente solo con altre domande, immagine assente
   (per sha256 del PNG; per le assenti anche i pixel). I tre conteggi sommano a 186. Il riservato del pilota non si
   legge.

    srun $RUN_PYTHON -u -B scripts/f1_mm_verifiche.py --dati data/f1/mm-1 --pannello data/decontam/pannello-v3 --out DIR

Solo in un job SLURM CPU (slurm/f1_mm_verifiche_cpu.sbatch).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import random
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from limite_vl import provenance  # noqa: E402

RAGGIO = 4
TAGLIO_32093 = 3  # vicini per immagine tenuti da campione_mm.Decontaminazione.dopo
RIGHE_MANIFEST = 200
PNG_DISTINTI_MANIFEST = 135
EVIDENZE_32093 = 278
CAMPIONE_STORICO = "f1-addestramento-campione"
RIGHE_CAMPIONE = 186
F11 = {"scena": "campione-mm-32078-F11", "voce": "dynamath/sample9-00000-of-00009:285", "distanza": 4,
       "esito": "somiglianza accidentale, non un duplicato (job 32081, rapporti/verifica-f11-e-supplemento-32090)"}
PACCHETTI_MM = {"sviluppo-stili-noti": "mm-sviluppo", "sviluppo-stile-nuovo": "mm-sviluppo-stile-nuovo"}
ORIGINI_MM = ("mm-1", "mm-coppie-1", "campione-mm-32078", "campione-mm-32078-coppie")
FILE_MIX = ("selezione.jsonl", "ordine.tsv", "png/addestramento.tar", "esempi-mm.jsonl.gz",
            "valutazione/mm-sviluppo/ingressi.jsonl", "valutazione/mm-sviluppo/immagini.tar",
            "valutazione/mm-sviluppo-stile-nuovo/ingressi.jsonl", "valutazione/mm-sviluppo-stile-nuovo/immagini.tar",
            "valutazione/supplemento-32090/ingressi.jsonl", "valutazione/supplemento-32090/immagini.tar",
            f"valutazione/{CAMPIONE_STORICO}/ingressi.jsonl", f"valutazione/{CAMPIONE_STORICO}/immagini.tar")
VICINI_DA_GUARDARE = 12
STRATI_DA_GUARDARE = 24
SEME_STRATI = 20261204
COPPIE_PER_FOGLIO = 6
LATO = (420, 260)  # riquadro di ciascuna immagine nei fogli


# ---------------------------------------------------------------- lettura

def leggi_jsonl(path: Path) -> list[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def membri_tar(path: Path, voluti=None) -> dict[str, bytes]:
    out = {}
    with tarfile.open(path) as tar:
        for m in tar:
            if m.isfile() and (voluti is None or m.name in voluti):
                out[m.name] = tar.extractfile(m).read()
    return out


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_immagine(data: bytes) -> tuple[int | None, str | None, list[int] | None]:
    """(pHash, sha256 dei pixel, dimensioni) nella convenzione del pannello (decontam.hash_image_bytes)."""
    from limite_vl import decontam as D

    ph, pix, size = D.hash_image_bytes(data, D.IMAGE_CONVENTION)
    return (None if ph is None else int(ph, 16) if isinstance(ph, str) else int(ph)), pix, size


def _hash_membro(arg):
    name, data = arg
    return name, sha256(data), hash_immagine(data)


def hash_tar(path: Path, workers: int = 1, voluti=None) -> dict[str, tuple[str, int | None, str | None, list | None]]:
    """membro -> (sha256 dei byte, pHash, sha256 dei pixel, dimensioni), leggendo il tar una volta (in parallelo)."""
    from multiprocessing import Pool

    def items():
        with tarfile.open(path) as tar:
            for m in tar:
                if m.isfile() and (voluti is None or m.name in voluti):
                    yield m.name, tar.extractfile(m).read()

    out = {}
    if workers <= 1:
        for name, s, (h, pix, size) in map(_hash_membro, items()):
            out[name] = (s, h, pix, size)
        return out
    with Pool(workers) as pool:
        for name, s, (h, pix, size) in pool.imap_unordered(_hash_membro, items(), chunksize=64):
            out[name] = (s, h, pix, size)
    return out


# ---------------------------------------------------------------- pHash: corrispondenze (funzioni pure, provate su CPU)

class Pannello:
    """Voci di pannello-v3 con pHash, nello stesso ordine e con lo stesso HashIndex di campione_mm.Decontaminazione."""

    def __init__(self, items: list[dict], raggio: int = RAGGIO):
        from limite_vl import decontam as D

        self.items = items
        con_hash = [(i, int(it["phash"], 16)) for i, it in enumerate(items) if it.get("phash")]
        self.hash_idx = [i for i, _ in con_hash]
        self.hidx = D.HashIndex([h for _, h in con_hash], radius=raggio)

    def voce(self, j: int) -> str:
        it = self.items[j]
        return f"{it['benchmark']}/{it['item']}"

    def vicini(self, ph: int) -> list[tuple[int, int]]:
        """(posizione della voce nell'indice, distanza) di tutte le voci entro il raggio, nell'ordine di HashIndex.query
        (per distanza; a pari distanza quello di scoperta), lo stesso su cui il 32093 tagliava i primi tre."""
        return [(self.hash_idx[k], d) for k, d in self.hidx.query(ph)]


def voce_elemento(it: dict) -> tuple:
    """Elemento del benchmark di una voce (benchmark, file, elemento): le sue posizioni sono le immagini dell'elemento."""
    return it["benchmark"], it.get("file"), it["item"]


def corrispondenze(immagini: list[dict], pannello: Pannello) -> list[dict]:
    """immagini: {sha256, phash, ...campi descrittivi}; una riga per (immagine, voce) entro il raggio, con il rango nella
    lista di HashIndex.query (0 = primo) per riprodurre il taglio del 32093."""
    out = []
    for im in immagini:
        if im.get("phash") is None:
            continue
        for rango, (j, d) in enumerate(pannello.vicini(im["phash"])):
            it = pannello.items[j]
            out.append({**{k: v for k, v in im.items() if k != "phash"}, "phash": f"{im['phash']:016x}",
                        "voce": pannello.voce(j), "benchmark": it["benchmark"], "posizione_voce": it.get("pos"),
                        "indice_voce": j, "distanza": d, "rango": rango})
    return out


def riepilogo(righe: list[dict], immagini: list[dict], chiave: str) -> dict:
    """Immagini controllate, immagini uniche con almeno una corrispondenza e corrispondenze per valore di `chiave`."""
    ctrl = Counter(im[chiave] for im in immagini)
    uniche = defaultdict(set)
    corr = Counter()
    for r in righe:
        uniche[r[chiave]].add(r["sha256"])
        corr[r[chiave]] += 1
    return {k: {"immagini_controllate": ctrl.get(k, 0), "immagini_con_corrispondenze": len(uniche.get(k, ())),
                "corrispondenze": corr.get(k, 0)} for k in sorted(set(ctrl) | set(corr))}


def per_benchmark(righe: list[dict], chiave: str | None = None) -> dict:
    """Corrispondenze e immagini uniche per benchmark (e per valore di `chiave`, se data)."""
    def conta(rs):
        uniche, corr, voci = defaultdict(set), Counter(), defaultdict(set)
        for r in rs:
            uniche[r["benchmark"]].add(r["sha256"])
            voci[r["benchmark"]].add(r["voce"])
            corr[r["benchmark"]] += 1
        return {b: {"corrispondenze": corr[b], "immagini_uniche": len(uniche[b]), "voci_uniche": len(voci[b])}
                for b in sorted(corr)}

    if chiave is None:
        return conta(righe)
    groups = defaultdict(list)
    for r in righe:
        groups[r[chiave]].append(r)
    return {k: conta(v) for k, v in sorted(groups.items())}


def taglio_32093(righe: list[dict], k: int = TAGLIO_32093) -> set[tuple[str, str, int]]:
    """(sha256 del PNG, voce, distanza) delle corrispondenze coi primi k ranghi di ogni immagine: le evidenze che
    campione_mm.Decontaminazione.dopo avrebbe registrato."""
    return {(r["sha256"], r["voce"], r["distanza"]) for r in righe if r["rango"] < k}


def confronta_manifest(righe_nuove: list[dict], manifest_rows: list[dict]) -> dict:
    """Le righe del manifest (evidenze_phash_negli_esempi) dentro il taglio riprodotto sugli esempi nuovi."""
    tagliate = taglio_32093(righe_nuove)
    man = {(e["sha256_png"], e["voce"], e["distanza"]) for e in manifest_rows}
    return {"righe_manifest": len(manifest_rows), "righe_manifest_distinte": len(man),
            "png_distinti_manifest": len({e["sha256_png"] for e in manifest_rows}),
            "taglio_riprodotto": len(tagliate), "png_nel_taglio": len({s for s, _, _ in tagliate}),
            "manifest_nel_taglio": len(man & tagliate), "manifest_fuori_dal_taglio": sorted(man - tagliate)[:20],
            "manifest_contenuto": man <= tagliate,
            "corrispondenze_senza_taglio": len(righe_nuove),
            "png_senza_taglio": len({r["sha256"] for r in righe_nuove}),
            "oltre_il_terzo_vicino": sum(1 for r in righe_nuove if r["rango"] >= TAGLIO_32093)}


def istogramma(righe: list[dict]) -> dict[str, int]:
    return {str(d): n for d, n in sorted(Counter(r["distanza"] for r in righe).items())}


def scegli_da_guardare(righe: list[dict], vicini: int = VICINI_DA_GUARDARE, strati: int = STRATI_DA_GUARDARE,
                       seme: int = SEME_STRATI, sempre=()) -> list[dict]:
    """Corrispondenze da guardare: tutte quelle alla distanza minima se non sono più di 2·vicini, altrimenti le prime
    `vicini` (per distanza, poi benchmark, voce e sha256); poi una per strato (split, benchmark, famiglia) fra le altre,
    estratta col seme, fino a `strati` (strati più numerosi prima); più quelle indicate in `sempre` (scena, voce)."""
    if not righe:
        return []
    key = lambda r: (r["distanza"], r["benchmark"], r["voce"], r["sha256"])  # noqa: E731
    ordinate = sorted(righe, key=key)
    dmin = ordinate[0]["distanza"]
    minime = [r for r in ordinate if r["distanza"] == dmin]
    scelte = minime if len(minime) <= 2 * vicini else ordinate[:vicini]
    for r in scelte:
        r["motivo"] = "più vicina"
    presi = {id(r) for r in scelte}
    gruppi = defaultdict(list)
    for r in ordinate:
        if id(r) not in presi:
            gruppi[(r["split"], r["benchmark"], r["famiglia"])].append(r)
    rng = random.Random(seme)
    for g in sorted(gruppi, key=lambda g: (-len(gruppi[g]), g))[:strati]:
        r = rng.choice(gruppi[g])
        r["motivo"] = f"strato {g[0]} · {g[1]} · {g[2]} ({len(gruppi[g])} corrispondenze)"
        scelte.append(r)
        presi.add(id(r))
    for scena, voce in sempre:
        for r in ordinate:
            if r.get("scena") == scena and r["voce"] == voce and id(r) not in presi:
                r["motivo"] = "termine di confronto (esito noto)"
                scelte.append(r)
                presi.add(id(r))
    return scelte


# ---------------------------------------------------------------- campione storico

CLASSI = ("stessa immagine e stessa domanda", "immagine presente solo con altre domande", "immagine assente")


def classifica_campione(righe: list[dict], immagini: dict[str, bytes], training: list[dict]) -> tuple[list[dict], dict]:
    """Per ogni riga del pacchetto (id, immagine, domanda) una delle CLASSI. La stessa immagine è un PNG con gli stessi
    byte (sha256) o, se i byte differiscono, con gli stessi pixel (pixel_sha256 delle righe del training, se c'è);
    la domanda si confronta come stringa con quelle di tutte le righe del training con quell'immagine."""
    per_sha, per_pix = defaultdict(list), defaultdict(list)
    for t in training:
        per_sha[t["sha256"]].append(t)
        if t.get("pixel_sha256"):
            per_pix[t["pixel_sha256"]].append(t)
    out, conti = [], Counter({c: 0 for c in CLASSI})
    for r in righe:
        data = immagini[r["immagine"]]
        s = sha256(data)
        stesse = per_sha.get(s, [])
        solo_pixel = False
        if not stesse and per_pix:
            _, pix, _ = hash_immagine(data)
            stesse = per_pix.get(pix, [])
            solo_pixel = bool(stesse)
        if any(t["domanda"] == r["domanda"] for t in stesse):
            classe = CLASSI[0]
        elif stesse:
            classe = CLASSI[1]
        else:
            classe = CLASSI[2]
        out.append({"id": r["id"], "sha256": s, "classe": classe, "solo_pixel": solo_pixel,
                    "righe_training_con_l_immagine": len(stesse), "origini": sorted({t["origine"] for t in stesse}),
                    "compiti": sorted({t["compito"] for t in stesse})})
        conti[classe] += 1
    return out, dict(conti)


# ---------------------------------------------------------------- fogli da guardare

def rgb_su_bianco(data: bytes):
    from PIL import Image

    from limite_vl import decontam as D

    with Image.open(io.BytesIO(data)) as im:
        im.load()
        return D.normalize_image(im, D.IMAGE_CONVENTION).copy()


def riquadro(img, lato=LATO):
    from PIL import Image

    w, h = img.size
    s = min(lato[0] / w, lato[1] / h)
    small = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    box = Image.new("RGB", lato, "white")
    box.paste(small, ((lato[0] - small.size[0]) // 2, (lato[1] - small.size[1]) // 2))
    return box


def foglio(coppie: list[tuple[bytes, bytes, str]], path: Path) -> None:
    """Righe [immagine del mix | immagine del benchmark] con una didascalia di sole identità."""
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.load_default(size=14)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    pad, cap = 8, 22
    W = 2 * LATO[0] + 3 * pad
    H = len(coppie) * (LATO[1] + cap + pad) + pad
    sheet = Image.new("RGB", (W, H), (235, 235, 235))
    draw = ImageDraw.Draw(sheet)
    y = pad
    for nostra, voce, testo in coppie:
        sheet.paste(riquadro(rgb_su_bianco(nostra)), (pad, y))
        sheet.paste(riquadro(rgb_su_bianco(voce)), (2 * pad + LATO[0], y))
        draw.text((pad, y + LATO[1] + 3), testo, fill="black", font=font)
        y += LATO[1] + cap + pad
    sheet.save(path, optimize=True)


# ---------------------------------------------------------------- job

def verifica_mix(dati: Path) -> dict:
    from limite_vl import f1_dati

    return f1_dati.verifica_file(dati, FILE_MIX)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dati", type=Path, required=True, help="data/f1/mm-1")
    ap.add_argument("--pannello", type=Path, required=True, help="data/decontam/pannello-v3")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    ap.add_argument("--extra-da", type=Path, help="phash/corrispondenze.tsv di un job di verifica: solo i fogli dei --caso")
    ap.add_argument("--caso", nargs=3, action="append", metavar=("SCENA", "VOCE", "POSIZIONE"),
                    help="corrispondenza di training da guardare, presa da --extra-da (ripetibile)")
    args = ap.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID") and argv is None:
        sys.exit("f1_mm_verifiche.py va eseguito in un job SLURM")
    if args.extra_da is not None or args.caso:
        if args.extra_da is None or not args.caso:
            ap.error("--extra-da e --caso vanno insieme")
        return esegui_extra(args)
    return esegui(args)


def esegui_extra(args, risolvi=None) -> int:
    """Fogli per corrispondenze di training scelte dopo un job di verifica, prese dal suo corrispondenze.tsv: stessi
    lettori, stessa resa e nessuna nuova ricerca. Ricalcola pHash e distanza dalle due immagini e il confronto dei pixel.
    Uscite: foglio-extra.png e extra.json in --out."""
    import csv

    import panel_decontam as P
    from limite_vl import decontam as D

    t0 = time.time()
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    controlli: dict[str, bool] = {}
    prima = verifica_mix(args.dati)
    with open(args.extra_da, encoding="utf-8") as fh:
        righe = list(csv.DictReader(fh, delimiter="\t"))
    index, index_sha = P.read_index(args.pannello)
    convenzione = D.index_convention(index, D.IMAGE_CONVENTION)
    items = index["items"]
    per_voce = {(f"{it['benchmark']}/{it['item']}", it.get("pos")): j for j, it in enumerate(items)}
    casi = []
    for scena, voce, pos in args.caso:
        trovate = [r for r in righe if (r["scena"], r["voce"], r["posizione_voce"]) == (scena, voce, pos)]
        casi.append({"scena": scena, "voce": voce, "posizione_voce": int(pos), "righe": trovate,
                     "indice_voce": per_voce.get((voce, int(pos)))})
    controlli["casi_trovati_una_volta_nelle_corrispondenze"] = all(
        len(c["righe"]) == 1 and c["righe"][0]["split"] == "addestramento" and c["indice_voce"] is not None for c in casi)
    if not controlli["casi_trovati_una_volta_nelle_corrispondenze"]:
        raise ValueError(f"casi non trovati una volta fra le corrispondenze di training: {casi}")
    elementi = {voce_elemento(items[c["indice_voce"]]) for c in casi}
    voci = sorted(j for j, it in enumerate(items) if it.get("pos") is not None and voce_elemento(it) in elementi)
    if risolvi is None:
        import panel_index as PI

        def risolvi(chieste):
            return PI.resolve_entries(chieste, convenzione)
    byte_voci, errori = risolvi([items[j] for j in voci])
    by_voce = dict(zip(voci, byte_voci))
    train = membri_tar(args.dati / "png/addestramento.tar", {f"{c['scena']}.png" for c in casi})
    visti, coppie = [], []
    for n, c in enumerate(casi, 1):
        r = c["righe"][0]
        nostra, voce = train.get(f"{c['scena']}.png"), by_voce.get(c["indice_voce"])
        if nostra is None or voce is None:
            visti.append({"caso": n, "scena": c["scena"], "voce": c["voce"], "ritrovata": False})
            continue
        ph_n, pix_n, size_n = hash_immagine(nostra)
        ph_v, pix_v, size_v = hash_immagine(voce)
        visti.append({"caso": n, **{k: r[k] for k in ("gruppo", "split", "famiglia", "origine", "scena", "sha256", "phash",
                                                      "voce", "posizione_voce")},
                      "distanza_registrata": int(r["distanza"]), "ritrovata": True,
                      "sha256_uguale": sha256(nostra) == r["sha256"], "phash_ricalcolato": f"{ph_n:016x}",
                      "phash_voce": f"{ph_v:016x}", "phash_voce_nell_indice": items[c["indice_voce"]].get("phash"),
                      "distanza_ricalcolata": bin(ph_n ^ ph_v).count("1"), "pixel_identici": pix_n == pix_v,
                      "dimensioni_mix": size_n, "dimensioni_voce": size_v})
        coppie.append((nostra, voce, f"E{n}. {r['split']} · {r['famiglia']} · {r['scena']}  |  {r['voce']}"
                                     f" (pos {r['posizione_voce']}) · d = {r['distanza']}"))
    controlli["immagini_ritrovate_e_verificate"] = not errori and all(v["ritrovata"] for v in visti)
    controlli["sha256_del_mix_uguale_a_quello_registrato"] = all(v.get("sha256_uguale") for v in visti)
    controlli["phash_ricalcolati_uguali_a_quelli_registrati"] = all(
        v.get("ritrovata") and int(v["phash_ricalcolato"], 16) == int(v["phash"], 16)
        and v.get("phash_voce_nell_indice") is not None and int(v["phash_voce"], 16) == int(v["phash_voce_nell_indice"], 16)
        for v in visti)
    controlli["distanza_ricalcolata_uguale"] = all(v.get("distanza_ricalcolata") == v.get("distanza_registrata")
                                                   for v in visti)
    if coppie:
        foglio(coppie, args.out / "foglio-extra.png")
    dopo = verifica_mix(args.dati)
    controlli["mix_intatto"] = dopo["file"] == prima["file"] and dopo["manifest_sha256"] == prima["manifest_sha256"]
    res = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT),
           "corrispondenze": {"path": str(args.extra_da), "sha256": provenance.sha256_file(args.extra_da)},
           "pannello": {"index_sha256": index_sha, "convenzione": convenzione}, "casi": visti,
           "errori": errori[:20], "controlli": controlli, "durata_s": round(time.time() - t0, 1)}
    res["esito"] = "conforme" if all(controlli.values()) else "non conforme"
    provenance.write_new_json(args.out / "extra.json", res)
    print(json.dumps({"controlli": controlli, "casi": visti}, ensure_ascii=False, indent=1))
    print(f"ESITO: {res['esito']} ({res['durata_s']} s) -> {args.out}", flush=True)
    return 0 if res["esito"] == "conforme" else 1


def esegui(args, risolvi=None) -> int:
    """risolvi(voci) -> (byte, errori): resolve_entries di panel_index; un altro lettore solo nei test CPU."""
    import panel_decontam as P
    from limite_vl import decontam as D

    t0 = time.time()
    provenance.refuse_existing(args.out)
    (args.out / "phash" / "fogli").mkdir(parents=True)
    (args.out / "campione").mkdir(parents=True)
    controlli: dict[str, bool] = {}
    res: dict = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT),
                 "incarico": "verifiche CPU del 2026-12-03 (scheda §18.4): pHash completo e campione storico"}
    prima = verifica_mix(args.dati)
    manifest = json.loads((args.dati / "manifest.json").read_text(encoding="utf-8"))
    res["mix"] = {"cartella": str(args.dati), "manifest_sha256": prima["manifest_sha256"],
                  "job_preparazione": prima["job_preparazione"], "file": prima["file"]}

    # ---- immagini degli esempi
    esempi = leggi_jsonl(args.dati / "esempi-mm.jsonl.gz")
    selezione = leggi_jsonl(args.dati / "selezione.jsonl")
    hashes_train = hash_tar(args.dati / "png/addestramento.tar", args.workers)
    scena_train = {name[:-4]: v for name, v in hashes_train.items()}
    controlli["tar_di_training_con_una_immagine_per_scena"] = (
        len(scena_train) == len(selezione) and set(scena_train) == {r["scena"] for r in selezione}
        and all(scena_train[r["scena"]][0] == r["sha256"] for r in selezione))
    dev = {}
    for cond, nome in PACCHETTI_MM.items():
        for name, data in membri_tar(args.dati / f"valutazione/{nome}/immagini.tar").items():
            dev[sha256(data)] = (nome, data)
    sup = membri_tar(args.dati / "valutazione/supplemento-32090/immagini.tar")
    immagini, mancanti, pixel_diversi = [], [], 0
    fam_sel = {r["scena"]: r for r in selezione}
    for e in esempi:
        split = "addestramento" if e["split"] == "addestramento" else PACCHETTI_MM.get(e["condizione"], e["condizione"])
        if e["split"] == "addestramento":
            v = scena_train.get(e["scena"])
            if v is None or v[0] != e["sha256"]:
                mancanti.append(e["scena"])
                continue
            s, h, pix, size = v
        else:
            if e["sha256"] not in dev or dev[e["sha256"]][0] != split:
                mancanti.append(e["scena"])
                continue
            s = e["sha256"]
            h, pix, size = hash_immagine(dev[s][1])
        pixel_diversi += pix != e["pixel_sha256"]
        immagini.append({"gruppo": "esempi mm e campione 32078", "split": split, "famiglia": e["famiglia"],
                         "origine": e["origine"], "scena": e["scena"], "sha256": s, "phash": h,
                         "nuovo": e["origine"] in ("mm-1", "mm-coppie-1")})
    controlli["esempi_mm_ritrovati_tutti"] = not mancanti
    controlli["pixel_ricalcolati_uguali_a_quelli_registrati"] = pixel_diversi == 0
    mm_scene = {e["scena"] for e in esempi}
    geo_per_sha: dict[str, dict] = {}
    for r in selezione:  # una voce per immagine distinta: le geometrie ripetute contano una volta
        if r["scena"] in mm_scene:
            continue
        s, h, _, _ = scena_train[r["scena"]]
        if s in geo_per_sha:
            geo_per_sha[s]["esposizioni"] += 1
            continue
        geo_per_sha[s] = {"gruppo": "geometria del training", "split": "addestramento", "famiglia": "geometria",
                          "origine": r["origine"], "scena": r["scena"], "sha256": s, "phash": h, "nuovo": False,
                          "esposizioni": 1}
    geo = list(geo_per_sha.values())
    controlli["geometria_esposizioni_contate"] = sum(g["esposizioni"] for g in geo) == len(selezione) - sum(
        1 for r in selezione if r["scena"] in mm_scene)
    sup_imgs = []
    for name, data in sorted(sup.items()):
        h, _, _ = hash_immagine(data)
        sup_imgs.append({"gruppo": "supplemento 32090", "split": "supplemento-32090", "famiglia": "supplemento",
                         "origine": "supplemento-32090", "scena": name, "sha256": sha256(data), "phash": h, "nuovo": False})
    controlli["phash_calcolato_per_ogni_immagine"] = all(im["phash"] is not None for im in immagini + geo + sup_imgs)

    # ---- pannello e corrispondenze, senza tagli
    index, index_sha = P.read_index(args.pannello)
    convenzione = D.index_convention(index, D.IMAGE_CONVENTION)
    pannello = Pannello(index["items"])
    res["pannello"] = {"cartella": str(args.pannello), "index_sha256": index_sha, "convenzione": convenzione,
                       "voci": len(pannello.items), "con_phash": len(pannello.hash_idx), "raggio": RAGGIO}
    controlli["stesso_pannello_del_32093"] = index_sha == (manifest.get("ingressi", {}).get("pannello", {}) or {}).get("index_sha256")
    # immagini distinte per gruppo (una geometria ripetuta conta una volta come immagine, ma ogni scena è un'esposizione)
    righe_mm = corrispondenze(immagini, pannello)
    righe_geo = corrispondenze(geo, pannello)
    righe_sup = corrispondenze(sup_imgs, pannello)
    tutte = righe_mm + righe_geo + righe_sup
    campi = ("gruppo", "split", "famiglia", "origine", "scena", "sha256", "phash", "voce", "benchmark", "posizione_voce",
             "distanza", "rango")
    with open(args.out / "phash" / "corrispondenze.tsv", "w", encoding="utf-8") as fh:
        fh.write("\t".join(campi) + "\n")
        for r in sorted(tutte, key=lambda r: (r["gruppo"], r["split"], r["distanza"], r["scena"], r["voce"])):
            fh.write("\t".join("" if r[c] is None else str(r[c]) for c in campi) + "\n")
    nuove = [r for r in righe_mm if r["nuovo"]]
    confronto = confronta_manifest(nuove, manifest["decontaminazione"]["evidenze_phash_negli_esempi"])
    controlli["righe_del_manifest_200_su_135_png"] = (confronto["righe_manifest"] == RIGHE_MANIFEST
                                                      and confronto["png_distinti_manifest"] == PNG_DISTINTI_MANIFEST)
    controlli["righe_del_manifest_dentro_il_taglio_riprodotto"] = confronto["manifest_contenuto"]
    controlli["taglio_riprodotto_entro_le_278_evidenze"] = confronto["taglio_riprodotto"] <= EVIDENZE_32093
    f11 = [r for r in righe_mm if r["scena"] == F11["scena"]]
    controlli["F11_ritrovata_con_la_voce_nota"] = any(r["voce"] == F11["voce"] and r["distanza"] == F11["distanza"] for r in f11)

    def sezione(righe, imgs):
        uniche_per_sha = {}
        for im in imgs:
            uniche_per_sha.setdefault(im["sha256"], im)
        return {"immagini_controllate": len(imgs), "immagini_distinte_controllate": len(uniche_per_sha),
                "immagini_con_corrispondenze": len({r["sha256"] for r in righe}), "corrispondenze": len(righe),
                "voci_uniche": len({r["voce"] for r in righe}), "distanze": istogramma(righe),
                "per_split": riepilogo(righe, imgs, "split"), "per_famiglia": riepilogo(righe, imgs, "famiglia"),
                "per_benchmark": per_benchmark(righe), "per_split_e_benchmark": per_benchmark(righe, "split"),
                "per_famiglia_e_benchmark": per_benchmark(righe, "famiglia")}

    res["phash"] = {
        "regola": "tutte le voci di pannello-v3 entro distanza 4 (HashIndex.query senza taglio) per ogni immagine",
        "esempi_mm_e_campione_32078": sezione(righe_mm, immagini),
        "di_cui_istanze_nuove": sezione(nuove, [im for im in immagini if im["nuovo"]]),
        "geometria_del_training": sezione(righe_geo, geo),
        "supplemento_32090": sezione(righe_sup, sup_imgs),
        "confronto_col_32093": {**confronto, "evidenze_32093_sui_candidati_esaminati": EVIDENZE_32093,
                                "nota": "le 278 evidenze del 32093 contano i candidati esaminati (anche non scelti), al più "
                                        "tre vicini per immagine; il manifest ne riporta le prime 200 negli esempi scelti"},
        "F11": {**F11, "corrispondenze_ricalcolate": [{k: r[k] for k in ("voce", "distanza", "posizione_voce")} for r in f11]},
    }

    # ---- da guardare: fogli con l'immagine del mix e quella del benchmark
    da_guardare = scegli_da_guardare(righe_mm + righe_geo + righe_sup, sempre=[(F11["scena"], F11["voce"])])
    # tutte le posizioni di ogni elemento richiesto: resolve_file controlla che un elemento con più immagini le abbia
    # tutte fra le voci chieste (MuirBench, MV-MATH); nei fogli entra solo la posizione della corrispondenza
    elementi = {voce_elemento(pannello.items[r["indice_voce"]]) for r in da_guardare}
    voci = sorted(j for j, it in enumerate(pannello.items) if it.get("pos") is not None and voce_elemento(it) in elementi)
    if risolvi is None:
        import panel_index as PI

        def risolvi(items):
            return PI.resolve_entries(items, convenzione)
    byte_voci, errori = risolvi([pannello.items[j] for j in voci])
    by_voce = dict(zip(voci, byte_voci))
    controlli["immagini_dei_benchmark_ritrovate_e_verificate"] = not errori and all(
        by_voce.get(r["indice_voce"]) is not None for r in da_guardare)
    dev_by_sha = {s: d for s, (_, d) in dev.items()}
    sup_by_sha = {sha256(d): d for d in sup.values()}
    train_needed = {f"{r['scena']}.png" for r in da_guardare if r["split"] == "addestramento"}
    train_bytes = membri_tar(args.dati / "png/addestramento.tar", train_needed)
    visti, coppie, fogli = [], [], []
    for n, r in enumerate(da_guardare):
        nostra = (train_bytes.get(f"{r['scena']}.png") if r["split"] == "addestramento"
                  else dev_by_sha.get(r["sha256"]) or sup_by_sha.get(r["sha256"]))
        voce = by_voce.get(r["indice_voce"])
        if nostra is None or voce is None:
            continue
        ph_v, pix_v, size_v = hash_immagine(voce)
        _, pix_n, size_n = hash_immagine(nostra)
        visti.append({"caso": n + 1, **{k: r[k] for k in ("motivo", "gruppo", "split", "famiglia", "origine", "scena",
                                                          "sha256", "phash", "voce", "posizione_voce", "distanza")},
                      "pixel_identici": pix_n == pix_v, "dimensioni_mix": size_n, "dimensioni_voce": size_v,
                      "phash_voce": None if ph_v is None else f"{ph_v:016x}"})
        coppie.append((nostra, voce, f"{n + 1}. {r['split']} · {r['famiglia']} · {r['scena']}  |  {r['voce']}"
                                     f" (pos {r['posizione_voce']}) · d = {r['distanza']}"))
    for k in range(0, len(coppie), COPPIE_PER_FOGLIO):
        path = args.out / "phash" / "fogli" / f"foglio-{k // COPPIE_PER_FOGLIO + 1:02d}.png"
        foglio(coppie[k:k + COPPIE_PER_FOGLIO], path)
        fogli.append(path.name)
    for i, v in enumerate(visti):
        v["foglio"] = fogli[i // COPPIE_PER_FOGLIO]
    res["phash"]["da_guardare"] = {"casi": len(visti), "fogli": fogli, "elementi": len(elementi),
                                   "voci_chieste": len(voci), "voci_dei_casi": len({r["indice_voce"] for r in da_guardare}),
                                   "errori": errori[:20],
                                   "regola": f"distanza minima (o le prime {VICINI_DA_GUARDARE}), poi una per strato "
                                             f"split × benchmark × famiglia (al più {STRATI_DA_GUARDARE}, seme "
                                             f"{SEME_STRATI}), più F11", "pixel_identici": sum(v["pixel_identici"] for v in visti)}
    provenance.write_new_json(args.out / "phash" / "da_guardare.json", {"casi": visti})

    # ---- campione storico
    righe_c = leggi_jsonl(args.dati / f"valutazione/{CAMPIONE_STORICO}/ingressi.jsonl")
    imgs_c = membri_tar(args.dati / f"valutazione/{CAMPIONE_STORICO}/immagini.tar")
    training_pix = [{**r, "pixel_sha256": scena_train[r["scena"]][2]} for r in selezione]
    classi, conti = classifica_campione(righe_c, imgs_c, training_pix)
    with open(args.out / "campione" / "campione.tsv", "w", encoding="utf-8") as fh:
        fh.write("id\tsha256\tclasse\tsolo_pixel\trighe_training_con_l_immagine\torigini\tcompiti\n")
        for c in classi:
            fh.write(f"{c['id']}\t{c['sha256']}\t{c['classe']}\t{c['solo_pixel']}\t{c['righe_training_con_l_immagine']}\t"
                     f"{','.join(c['origini'])}\t{','.join(c['compiti'])}\n")
    totale = sum(conti.values())
    res["campione_storico"] = {
        "pacchetto": CAMPIONE_STORICO, "righe": len(righe_c), "conteggi": conti, "totale": totale,
        "immagini_distinte": len({c["sha256"] for c in classi}),
        "presenti_solo_per_i_pixel": [c["id"] for c in classi if c["solo_pixel"]],
        "per_origine_delle_presenti": dict(Counter(o for c in classi for o in c["origini"])),
        "per_classe_e_origine": {k: dict(Counter(o for c in classi if c["classe"] == k for o in c["origini"]))
                                 for k in CLASSI},
        "regola": "PNG del pacchetto contro selezione.jsonl del training nuovo, per sha256 dei byte o dei pixel; "
                  "domanda uguale come stringa"}
    controlli["campione_storico_186_righe_e_somma_186"] = len(righe_c) == RIGHE_CAMPIONE and totale == RIGHE_CAMPIONE

    dopo = verifica_mix(args.dati)
    controlli["mix_intatto"] = dopo["file"] == prima["file"] and dopo["manifest_sha256"] == prima["manifest_sha256"]
    res["controlli"] = controlli
    res["durata_s"] = round(time.time() - t0, 1)
    res["esito"] = "conforme" if all(controlli.values()) else "non conforme"
    provenance.write_new_json(args.out / "verifiche.json", res)
    print(json.dumps({"controlli": controlli, "campione_storico": conti,
                      "phash_esempi_mm": {k: res["phash"]["esempi_mm_e_campione_32078"][k]
                                          for k in ("immagini_con_corrispondenze", "corrispondenze", "distanze")},
                      "confronto_col_32093": {k: v for k, v in confronto.items() if k != "manifest_fuori_dal_taglio"}},
                     ensure_ascii=False, indent=1))
    print(f"ESITO: {res['esito']} ({res['durata_s']} s) -> {args.out}", flush=True)
    return 0 if res["esito"] == "conforme" else 1


if __name__ == "__main__":
    sys.exit(main())
