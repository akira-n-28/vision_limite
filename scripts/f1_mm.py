#!/usr/bin/env python3
"""Mix F1 multimodale per il confronto delle sei architetture (docs/SCHEDA_PILOTA_1.md §17; piano in
limite_vl.mm_mix). Un job CPU, una volta: seme, esempi e ordine valgono per tutte e sei le varianti.

1. **Ingressi verificati:** mix del confronto fra livelli (`data/f1/zero-1`, conforme, con i suoi pacchetti), campione
   32078 (manifest, assegnazione e immagini con gli sha256), supplemento 32090 (manifest e immagini locali con gli
   sha256 della verifica).
2. **Geometria:** 34.606 esposizioni da zero-1 (mm_mix.sottocampione_geometria), con gli stessi PNG.
3. **Famiglie nuove:** assegnazione delle istanze agli split prima della resa (mm_campione.flussi col piano del mix,
   chiavi del campione 32078 escluse), scritta in `assegnazione.json.gz` col suo sha256; poi resa, controlli del
   campione (gold accettato dalla regola, leggibilità, layout, coerenza dei record, coppie, risposta entro 32 token),
   decontaminazione contro pannello-v3 (formule di UniMER-Test e OCRBench, 10-gram, pixel; pHash come evidenza) e
   formule diverse da quelle UniMER del supplemento. Le pagine hanno la posizione della risposta bilanciata per
   quadrante. Gli esempi di addestramento del campione 32078 entrano col loro split.
4. **Processor e collator F1** su tutti gli esempi delle famiglie nuove (codifica di addestramento e di valutazione,
   griglia, token visivi, ricostruzione dei pixel, lotti da 16), a blocchi per non tenere in memoria le patch.
5. **Pacchetti di sviluppo** con ID opachi e chiavi in una cartella separata: `mm-sviluppo` (stili
   dell'addestramento), `mm-sviluppo-stile-nuovo` (stile riservato allo sviluppo), `supplemento-32090` (64 PlotQA e 60
   UniMER, solo sviluppo), più la copia byte per byte dei pacchetti di zero-1.
6. **Separazione:** immagini (sha256 dei byte e dei pixel) e istanze del training disgiunte da ogni insieme di sviluppo
   (sintetico, campione, supplemento, pacchetti di zero-1, insiemi del pilota compreso il riservato, letti solo nelle
   impronte); formule del training diverse da quelle del supplemento; pHash fra training e sviluppo come evidenza.
7. **Ordine:** flusso del trainer (seme 0, una epoca, 16 per passo) registrato in manifest.json (`ordine`), più
   `ordine.tsv` con passo, posizione, scena e sha256 del PNG di ogni esposizione.

Uscite: --out (selezione.jsonl, png/addestramento.tar, ordine.tsv, assegnazione.json.gz, esempi-mm.jsonl.gz,
scartati.jsonl, valutazione/<pacchetto>/, manifest.json) e --chiave (chiavi dei pacchetti). Con --prova (sviluppo sul
Mac) il piano è ridotto, senza geometria, pannello e processor, e l'esito è «prova».
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import secrets
import shutil
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import campione_mm as CM  # noqa: E402
from limite_vl import cieco, f1_dati, f1_mix, mm_correttore, mm_formule, mm_pagine, mm_punteggio, provenance  # noqa: E402
from limite_vl import mm_campione as M  # noqa: E402
from limite_vl import mm_mix as X  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402

ORDINE = {"seme": 0, "epoche": 1, "esempi_per_passo": 16}
PACCHETTI_ZERO1 = ("f1-addestramento-campione", "f1-sviluppo-campione", "f1-sviluppo", "pilota-sviluppo-scambiate",
                   "lettere-sviluppo", "elenco-sviluppo")
PACCHETTO_DI = {"sviluppo-stili-noti": "mm-sviluppo", "sviluppo-stile-nuovo": "mm-sviluppo-stile-nuovo"}
TAR_MTIME = 1700000000
BLOCCO_PROCESSOR = 48


def log(msg: str, t0=[time.time()]) -> None:  # noqa: B006 - orologio del job
    print(f"[{time.time() - t0[0]:7.0f} s] {msg}", flush=True)


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def tar_add(tar, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size, info.mtime, info.mode, info.uid, info.gid, info.uname, info.gname = len(payload), TAR_MTIME, 0o644, 0, 0, "", ""
    tar.addfile(info, io.BytesIO(payload))


def leggi(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def pixel_sha(png: bytes) -> str:
    """sha256 dei pixel nella convenzione dell'indice del pannello (rgb-su-bianco/1)."""
    from limite_vl import decontam as D

    return D.hash_image_bytes(png, D.IMAGE_CONVENTION)[1]


def phash(png: bytes) -> int | None:
    from limite_vl import decontam as D

    ph = D.hash_image_bytes(png, D.IMAGE_CONVENTION)[0]  # già un intero, come in campione_mm.Decontaminazione.dopo
    return None if ph is None else (int(ph, 16) if isinstance(ph, str) else int(ph))


# ---------------------------------------------------------------- piano ridotto per la prova sul Mac

def piano_prova(fattore: int) -> tuple[M.Cella, ...]:
    return tuple(M.Cella(c.famiglia, c.genere, c.nome, tuple(math.ceil(q / fattore) if q else 0 for q in c.quote), c.strati)
                 for c in X.PIANO_MIX)


# ---------------------------------------------------------------- ingressi

def campione_32078(cartella: Path) -> tuple[list[dict], dict[str, bytes], set[str], dict]:
    """(righe del manifest, PNG per ID con gli sha256 del manifest, chiavi di tutti i candidati, identità)."""
    man = json.loads((cartella / "manifest.json").read_text(encoding="utf-8"))
    if man.get("esito") != "conforme":
        raise ValueError(f"campione 32078: esito {man.get('esito')!r}")
    righe = leggi(cartella / "manifest.jsonl")
    ass_testo = (cartella / "assegnazione.json").read_text(encoding="utf-8")
    if M.sha256_testo(ass_testo) != man["assegnazione"]["sha256"]:
        raise ValueError("campione 32078: assegnazione diversa da quella registrata")
    chiavi = {k for c in json.loads(ass_testo)["candidati"] for k in c["chiavi"]}
    pngs = {}
    for r in righe:
        b = (cartella / "galleria" / r["immagine"]).read_bytes()
        if sha(b) != r["sha256"]:
            raise ValueError(f"campione 32078: immagine {r['id']} diversa dal manifest")
        pngs[r["id"]] = b
    ident = {"manifest_json_sha256": provenance.sha256_file(cartella / "manifest.json"),
             "manifest_jsonl_sha256": provenance.sha256_file(cartella / "manifest.jsonl"),
             "assegnazione_sha256": man["assegnazione"]["sha256"], "esempi": len(righe), "chiavi_candidati": len(chiavi)}
    return righe, pngs, chiavi, ident


def supplemento(manifest: Path, immagini: Path) -> tuple[list[dict], dict[str, bytes], dict]:
    righe = leggi(manifest)
    pngs = {}
    for r in righe:
        b = (immagini / f"{r['id']}.png").read_bytes()
        if sha(b) != r["immagine"]["sha256"]:
            raise ValueError(f"supplemento: immagine {r['sigla']} diversa dal manifest 32090")
        pngs[r["id"]] = b
    meta = json.loads((manifest.parent / "manifest.json").read_text(encoding="utf-8"))
    if meta.get("esito") != "conforme":
        raise ValueError(f"supplemento: esito {meta.get('esito')!r}")
    return righe, pngs, {"manifest_jsonl_sha256": provenance.sha256_file(manifest), "job": meta.get("job_id"),
                         "esempi": len(righe), "per_sorgente": dict(Counter(r["sorgente"] for r in righe))}


def quadranti_presenti(righe32: list[dict]) -> dict[tuple, Counter]:
    """(cella, condizione) -> quadranti della risposta delle pagine del campione 32078 (variante a per le coppie)."""
    out: dict[tuple, Counter] = defaultdict(Counter)
    for r in righe32:
        if r["famiglia"] == "pagine" and r["variante"] in (None, "a") and r.get("posizione_risposta"):
            out[(r["cella"], r["condizione"])][X.quadrante(*r["posizione_risposta"])] += 1
    return out


# ---------------------------------------------------------------- righe

def riga_selezione(scena: str, origine: str, coppia, variante, famiglia, compito, domanda, risposta, opzioni, png: bytes,
                   dims) -> dict:
    return {"scena": scena, "origine": origine, "coppia": coppia, "variante": variante, "famiglia": famiglia,
            "compito": compito, "capacita": f1_mix.CAPACITA_DI[compito], "domanda": domanda, "risposta": risposta,
            "opzioni": opzioni, "membro": f"{scena}.png", "sha256": sha(png), "dimensioni": list(dims)}


def esempio_leggero(cand: dict | None, v: dict, variante, png: bytes, layout: dict | None, info: dict, origine: str,
                    scena: str | None, **extra) -> dict:
    W, H = (layout["larghezza"], layout["altezza"]) if layout else extra.pop("dimensioni")
    out = {"scena": scena, "origine": origine, "istanza": cand["istanza"] if cand else extra.pop("istanza"),
           "famiglia": cand["famiglia"] if cand else extra.pop("famiglia"), "cella": cand["cella"] if cand else extra.pop("cella"),
           "condizione": cand["condizione"] if cand else extra.pop("condizione"),
           "split": cand["split"] if cand else extra.pop("split"),
           "stile": cand["stile"]["id"] if cand else extra.pop("stile"), "compito": v["compito"],
           "variante": variante, "domanda": v["domanda"], "gold": v["gold"],
           "tipo_risposta": M.tipo_risposta(cand["famiglia"], v) if cand else extra.pop("tipo_risposta"),
           "opzioni": v.get("opzioni"), "contesto": M.contesto(v) if cand else extra.pop("contesto"),
           "sha256": sha(png), "pixel_sha256": pixel_sha(png), "dimensioni": [W, H], "token_visivi": (H // 32) * (W // 32),
           **info, **extra}
    if cand is not None:
        out["chiavi"] = cand["chiavi"]
        out["modifica"] = cand.get("modifica")
        out["record"] = v["record"]
    return out


# ---------------------------------------------------------------- processor a blocchi

class Processore:
    """verifica_processor del campione 32078 a blocchi: tiene solo le statistiche, non le patch."""

    def __init__(self, processor):
        self.processor = processor
        self.buf: list[dict] = []
        self.righe: list[dict] = []
        self.lotti = Counter()
        self.lotti_non_conformi: list[dict] = []

    def aggiungi(self, eid: str, png: bytes, domanda: str, gold: str, famiglia: str, split: str) -> None:
        if self.processor is None:
            return
        self.buf.append({"id": eid, "png": png, "v": {"domanda": domanda, "gold": gold},
                         "cand": {"famiglia": famiglia, "split": split}})
        if len(self.buf) >= BLOCCO_PROCESSOR:
            self.svuota()

    def svuota(self) -> None:
        if not self.buf:
            return
        righe, lotti = CM.verifica_processor(self.buf, self.processor)
        self.righe += [{k: r[k] for k in ("id", "griglia", "token_visivi", "lunghezza_addestramento",
                                          "token_risposta_con_eos", "lunghezza_prompt_valutazione", "ok")} for r in righe]
        for l in lotti:
            self.lotti["conformi" if l["ok"] else "non_conformi"] += 1
            if not l["ok"]:
                self.lotti_non_conformi.append(l)
        self.buf = []


# ---------------------------------------------------------------- pacchetti

def scrivi_pacchetto(nome: str, items: list[dict], out: Path, keydir: Path) -> tuple[dict, list[str]]:
    """Pacchetto con ID opachi (cieco.blind, varianti di una coppia non adiacenti), immagini senza metadati, chiave
    separata con i campi di mm_punteggio. `items`: scena, coppia, compito, variante, risposta, domanda, sha256, _png,
    _extra (campi della chiave)."""
    seed = secrets.randbits(64)
    visible, key = cieco.blind([{**{k: v for k, v in it.items() if not k.startswith("_")}, "sorgente": it["scena"]}
                                for it in items], seed, min_gap=1)
    by_scene = {it["scena"]: it for it in items}
    root, kroot = out / "valutazione" / nome, keydir / nome
    root.mkdir(parents=True)
    kroot.mkdir(parents=True)
    cieco.write_model_inputs(root, visible)
    with tarfile.open(root / "immagini.tar", "w") as tar:
        for k in key:
            tar_add(tar, k["immagine"], by_scene[k["scena"]]["_png"])
    righe_chiave = [{**k, **by_scene[k["scena"]]["_extra"]} for k in key]
    with open(kroot / "chiave.jsonl", "x", encoding="utf-8") as fh:
        for k in righe_chiave:
            fh.write(json.dumps(k, ensure_ascii=False) + "\n")
    provenance.write_new_json(kroot / "seme.json", {"pacchetto": nome, "seme": seed, "min_gap": 1,
                                                    "regola": "limite_vl.cieco.blind"})
    problems = []
    vis = leggi(root / "ingressi.jsonl")
    text = (root / "ingressi.jsonl").read_text(encoding="utf-8")
    hidden = {it["scena"] for it in items} | {it["coppia"] for it in items}
    if any(set(v) != set(cieco.VISIBLE_FIELDS) for v in vis) or any(s in text for s in hidden):
        problems.append(f"{nome}: campi o identificativi della chiave negli ingressi")
    with tarfile.open(root / "immagini.tar") as tar:
        members = {m.name: tar.extractfile(m).read() for m in tar.getmembers()}
    for v, k in zip(vis, key):
        data = members.get(v["immagine"])
        if data is None or sha(data) != k["sha256"] or set(cieco.png_chunks(data)) & cieco.TEXT_CHUNKS:
            problems.append(f"{nome}: immagine {v['id']} diversa o con metadati")
            break
    try:
        mm_punteggio.verifica_chiave(righe_chiave)
    except ValueError as e:
        problems.append(f"{nome}: chiave non valida ({e})")
    if kroot.resolve().is_relative_to(out.resolve()):
        problems.append(f"{nome}: chiave dentro la cartella degli ingressi")
    return {"immagini": len(key), "coppie": sum(1 for k in righe_chiave if k.get("variante") == "a"),
            "controlli": problems or "superati"}, problems


def item_mm(e: dict, png: bytes) -> dict:
    """Voce di pacchetto da un esempio leggero delle famiglie nuove o del campione 32078."""
    coppia = e["istanza"]
    return {"scena": e["scena"], "coppia": coppia, "compito": e["compito"], "variante": e["variante"],
            "risposta": e["gold"], "domanda": e["domanda"], "sha256": e["sha256"], "_png": png,
            "_extra": {"famiglia": e["famiglia"], "tipo_risposta": e["tipo_risposta"], "opzioni": e["opzioni"],
                       "contesto": e["contesto"], "tolleranza_relativa": None, "istanza": e["istanza"],
                       "condizione": e["condizione"], "stile": e["stile"], "origine": e["origine"],
                       "cella": e["cella"]}}


def item_supplemento(r: dict, png: bytes) -> dict:
    return {"scena": f"supplemento-32090-{r['sigla']}", "coppia": f"supplemento-32090-{r['sigla']}", "compito": r["compito"],
            "variante": None, "risposta": r["gold"], "domanda": r["domanda"], "sha256": r["immagine"]["sha256"], "_png": png,
            "_extra": {"sorgente": r["sorgente"], "sigla": r["sigla"], "id_sorgente": r["id"],
                       "tipo_risposta": r["tipo_risposta"], "opzioni": r["opzioni"], "contesto": r["contesto"],
                       "tolleranza_relativa": r.get("tolleranza_relativa"), "strato": r.get("strato")}}


def copia_pacchetti_zero1(zero1: Path, zero1_key: Path, out: Path, keydir: Path) -> tuple[dict, list[str], dict]:
    """Copia byte per byte dei pacchetti di zero-1 e delle loro chiavi; restituisce anche gli sha256 delle immagini
    delle chiavi (per la separazione)."""
    names = [f for p in PACCHETTI_ZERO1 for f in f1_dati.file_pacchetto(p)]
    src = f1_dati.verifica_file(zero1, names)
    problems, info, shas = [], {}, {}
    for n in names:
        dest = out / n
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(zero1 / n, dest)
        if provenance.sha256_file(dest) != src["file"][n]:
            problems.append(f"copia di {n} diversa dall'originale")
    for p in PACCHETTI_ZERO1:
        for fname in ("chiave.jsonl", "seme.json", "coppie.jsonl"):
            s = zero1_key / p / fname
            if not s.is_file():
                continue
            d = keydir / p / fname
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(s, d)
            same = provenance.sha256_file(d) == provenance.sha256_file(s)
            info[f"{p}/{fname}"] = {"sha256": provenance.sha256_file(d), "uguale_alla_sorgente": same}
            if not same:
                problems.append(f"copia della chiave {p}/{fname} diversa")
        shas[p] = {k.get("sha256_mostrata") or k["sha256"] for k in leggi(zero1_key / p / "chiave.jsonl")}
    return {"sorgente": src, "chiavi": info, "pacchetti": list(PACCHETTI_ZERO1)}, problems, shas


def impronte_pilota(insiemi: Path) -> dict[str, set[str]]:
    """sha256 dei PNG degli insiemi del job 31880 per insieme, dai soli campi insieme e varianti[*].png.sha256."""
    out: dict[str, set[str]] = defaultdict(set)
    with open(insiemi / "coppie.jsonl", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                for v in row["varianti"]:
                    out[row["insieme"]].add(v["png"]["sha256"])
    return dict(out)


# ---------------------------------------------------------------- conteggi

def istanze_geometria(rows: list[dict]) -> int:
    """Istanze della geometria: immagini unite se sono le due varianti di una coppia (union-find su sha256 e coppia)."""
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in rows:
        a = find("img:" + r["sha256"])
        if r["coppia"]:
            b = find("coppia:" + r["coppia"])
            parent[a] = b
    return len({find("img:" + r["sha256"]) for r in rows})


def statistiche(vals: list[float]) -> dict:
    if not vals:
        return {}
    v = sorted(vals)
    return {"min": v[0], "mediana": v[len(v) // 2], "media": round(sum(v) / len(v), 2), "max": v[-1], "totale": sum(v)}


# ---------------------------------------------------------------- preparazione

def cmd_prepara(args) -> int:
    t0 = time.time()
    provenance.refuse_existing(args.out, args.chiave)
    if args.chiave.resolve().is_relative_to(args.out.resolve()):
        sys.exit("--chiave deve stare fuori da --out")
    problems: list[str] = []
    piano = piano_prova(args.prova) if args.prova else X.PIANO_MIX
    piano_ok = X.verifica_piano()
    if not piano_ok["ok"]:
        problems.append(f"piano: {piano_ok}")
    commit = provenance.code_identity(ROOT)
    log(f"commit {commit['commit'][:12]} (modifiche locali: {commit['dirty']}); piano {'di prova /' + str(args.prova) if args.prova else 'del mix'}")

    # 1. ingressi
    righe32, png32, chiavi32, ident32 = campione_32078(args.campione)
    sup, png_sup, ident_sup = supplemento(args.supplemento, args.supplemento_immagini)
    unimer_canon = {mm_formule.canonica(r["gold"]) for r in sup if r["sorgente"] == "unimer"}
    sup_pixel = {r["immagine"]["pixel_sha256"] for r in sup}
    ingressi = {"campione_32078": ident32, "supplemento_32090": ident_sup}
    log(f"campione 32078: {len(righe32)} esempi, {len(chiavi32)} chiavi escluse; supplemento: {len(sup)} esempi")

    # 2. geometria
    geo: list[dict] = []
    png_geo: dict[str, bytes] = {}
    if not args.prova:
        ingressi["zero1"] = f1_dati.verifica_file(args.zero1, ["selezione.jsonl", "png/addestramento.tar"])
        rows_z, counts_z = f1_dati.scene_selezione(args.zero1 / "selezione.jsonl")
        geo, ginfo = X.sottocampione_geometria(rows_z)
        png_geo = dati.carica_png(args.zero1 / "png/addestramento.tar", geo)
        if len(geo) != X.QUOTE_FAMIGLIE["geometria"] or not ginfo["coppie_intere"] or ginfo["compiti_dopo"] != ginfo["compiti_prima"]:
            problems.append(f"geometria: {ginfo}")
        log(f"geometria: {len(geo)} esposizioni da {len(rows_z)}, {ginfo['compiti_dopo']} compiti")
    else:
        ginfo = {"prova": "senza geometria"}

    # 3. pannello e processor
    deco = processor = None
    if not args.prova:
        deco = CM.Decontaminazione(args.pannello, args.ocrbench)
        ingressi["pannello"] = {"cartella": str(args.pannello), **deco.descrizione()}
        processor, percorso = CM.processor_violetto(args.violetto)
        ingressi["tokenizer"] = percorso
        log(f"pannello-v3: {deco.descrizione()['voci']} voci; tokenizer {percorso}")
    conta = (lambda s: len(processor.tokenizer(s, add_special_tokens=False)["input_ids"])) if processor else None
    proc = Processore(processor)

    # 4. assegnazione prima della resa
    candidati, conti_flussi = M.flussi(X.SEME_MIX, max_tentativi=400000, piano=piano, riserva=X.RISERVA_MIX,
                                       prefisso=X.PREFISSO, cifre=X.CIFRE, chiavi_escluse=chiavi32)
    testo = M.assegnazione_json(candidati)
    args.out.mkdir(parents=True)
    args.chiave.mkdir(parents=True)
    (args.out / "png").mkdir()
    with open(args.out / "assegnazione.json.gz", "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        gz.write(testo.encode("utf-8"))
    assegnazione = {"sha256_testo": M.sha256_testo(testo), "candidati": len(candidati), "flussi": conti_flussi,
                    "seme": X.SEME_MIX, "riserva": X.RISERVA_MIX, "prefisso": X.PREFISSO}
    log(f"assegnazione congelata prima della resa: {len(candidati)} candidati, sha256 {assegnazione['sha256_testo'][:16]}")

    # 5. resa e selezione: training in streaming nel tar, sviluppo in memoria
    sel_mm: list[dict] = []
    esempi: list[dict] = []
    png_dev: dict[str, bytes] = {}
    tar = tarfile.open(args.out / "png" / "addestramento.tar", "w")

    def consegna(cand, esito, info):
        coppia = cand["genere"] == "coppia"
        for j, (v, (png, layout)) in enumerate(zip(cand["varianti"], esito["rese"])):
            variante = "ab"[j] if coppia else None
            scena = cand["istanza"] + (f"-{variante}" if coppia else "")
            inf = info if j == 0 else {k: x for k, x in info.items() if k == "fuori_quota_quadrante"}
            if cand["famiglia"] == "pagine" and j == 1:
                pos = X.posizione_risposta(v, layout)
                inf = {**inf, "posizione_risposta": pos, "quadrante": X.quadrante(*pos) if pos else None}
            e = esempio_leggero(cand, v, variante, png, layout, inf, X.ORIGINE_MM_COPPIE if coppia else X.ORIGINE_MM, scena)
            esempi.append(e)
            proc.aggiungi(scena, png, v["domanda"], v["gold"], cand["famiglia"], cand["split"])
            if cand["split"] == "addestramento":
                tar_add(tar, f"{scena}.png", png)
                sel_mm.append(riga_selezione(scena, e["origine"], cand["istanza"] if coppia else None, variante,
                                             cand["famiglia"], v["compito"], v["domanda"], v["gold"], v.get("opzioni"), png,
                                             e["dimensioni"]))
            else:
                png_dev[scena] = png

    def extra(cand, esito):
        out = []
        if cand["famiglia"] == "formule":
            for v in cand["varianti"]:
                if mm_formule.canonica(v["gold"]) in unimer_canon:
                    out.append("formula uguale a una UniMER del supplemento 32090")
        return out

    conti_sel, scarti = X.seleziona_mix(candidati, conta, deco, quadranti_presenti(righe32), extra, consegna,
                                        registro=None, piano=piano)
    log(f"famiglie nuove: {len(esempi)} esempi ({len(sel_mm)} di addestramento), {len(scarti)} candidati scartati")

    # 6. campione 32078
    sel_32: list[dict] = []
    for r in righe32:
        scena = f"campione-mm-32078-{r['id']}"
        coppia = r["coppia"]
        e = esempio_leggero(None, {"compito": r["compito"], "domanda": r["domanda"], "gold": r["gold"],
                                   "opzioni": r["opzioni"]}, r["variante"], png32[r["id"]], None,
                            {"posizione_risposta": r.get("posizione_risposta"),
                             "quadrante": X.quadrante(*r["posizione_risposta"]) if r.get("posizione_risposta") else None},
                            X.ORIGINE_CAMPIONE_COPPIE if coppia else X.ORIGINE_CAMPIONE, scena,
                            dimensioni=r["dimensioni"], istanza=f"campione-mm-32078-{r['istanza']}", famiglia=r["famiglia"],
                            cella=r["cella"], condizione=r["condizione"], split=r["split"], stile=r["stile"],
                            tipo_risposta=r["tipo_risposta"], contesto=r["contesto"], id_campione=r["id"])
        esempi.append(e)
        proc.aggiungi(scena, png32[r["id"]], r["domanda"], r["gold"], r["famiglia"], r["split"])
        if r["split"] == "addestramento":
            tar_add(tar, f"{scena}.png", png32[r["id"]])
            sel_32.append(riga_selezione(scena, e["origine"], e["istanza"] if coppia else None, r["variante"], r["famiglia"],
                                         r["compito"], r["domanda"], r["gold"], r["opzioni"], png32[r["id"]], r["dimensioni"]))
        else:
            png_dev[scena] = png32[r["id"]]
    for r in geo:
        tar_add(tar, r["membro"], png_geo[r["scena"]])
    tar.close()
    proc.svuota()
    log(f"campione 32078: {len(sel_32)} di addestramento; processor: {sum(p['ok'] for p in proc.righe)}/{len(proc.righe)}")

    # 7. selezione e ordine
    rows = sorted(geo + sel_mm + sel_32, key=lambda r: r["scena"])
    with open(args.out / "selezione.jsonl", "x", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({k: r[k] for k in f1_dati.CAMPI_SELEZIONE_2}, ensure_ascii=False) + "\n")
    reread, reread_counts = f1_dati.scene_selezione(args.out / "selezione.jsonl")
    flusso = dati.ordine(reread, ORDINE["seme"], ORDINE["epoche"])
    batches = dati.lotti(flusso, ORDINE["esempi_per_passo"])
    sha_of = {r["scena"]: r["sha256"] for r in rows}
    with open(args.out / "ordine.tsv", "x", encoding="utf-8") as fh:
        fh.write("passo\tposizione\tscena\tsha256_png\n")
        for i, b in enumerate(batches):
            for j, s in enumerate(b):
                fh.write(f"{i}\t{j}\t{s}\t{sha_of[s]}\n")
    origin_of = {r["scena"]: r["origine"] for r in rows}
    fam_of = {r["scena"]: (r["famiglia"] if r["origine"] in (X.ORIGINE_MM, X.ORIGINE_MM_COPPIE, X.ORIGINE_CAMPIONE,
                                                             X.ORIGINE_CAMPIONE_COPPIE) else "geometria") for r in rows}
    ordine = {**ORDINE, "passi": len(batches), "esempi": len(rows),
              "sha256_flusso": f1_dati.flusso_sha256(reread, ORDINE["seme"], ORDINE["epoche"]),
              "sha256_flusso_alla_preparazione": dati.sha256_bytes("\n".join(flusso).encode()),
              "sha256_flusso_con_immagini": dati.sha256_bytes("\n".join(f"{s}\t{sha_of[s]}" for s in flusso).encode()),
              "ordine_tsv_sha256": provenance.sha256_file(args.out / "ordine.tsv"),
              "per_passo_famiglie": {f: statistiche([sum(fam_of[s] == f for s in b) for b in batches])
                                     for f in sorted(set(fam_of.values()))}}
    if ordine["sha256_flusso"] != ordine["sha256_flusso_alla_preparazione"]:
        problems.append("ordine della selezione riletta diverso da quello della preparazione")
    if not args.prova and (len(rows) != X.ESPOSIZIONI or len(batches) != -(-X.ESPOSIZIONI // 16)):
        problems.append(f"esposizioni {len(rows)}, passi {len(batches)}")

    # 8. pacchetti
    args_out_val = args.out / "valutazione"
    args_out_val.mkdir()
    packs, pp = {}, []
    dev_mm = [e for e in esempi if e["split"] == "sviluppo"]
    for cond, nome in PACCHETTO_DI.items():
        items = [item_mm(e, png_dev[e["scena"]]) for e in dev_mm if e["condizione"] == cond]
        packs[nome], p = scrivi_pacchetto(nome, items, args.out, args.chiave)
        packs[nome]["per_famiglia"] = dict(Counter(it["_extra"]["famiglia"] for it in items))
        pp += p
    items = [item_supplemento(r, png_sup[r["id"]]) for r in sup]
    packs["supplemento-32090"], p = scrivi_pacchetto("supplemento-32090", items, args.out, args.chiave)
    packs["supplemento-32090"]["per_sorgente"] = dict(Counter(r["sorgente"] for r in sup))
    pp += p
    shas_zero1: dict[str, set[str]] = {}
    if not args.prova:
        packs["copie_zero1"], p, shas_zero1 = copia_pacchetti_zero1(args.zero1, args.zero1_chiave, args.out, args.chiave)
        pp += p
    problems += pp
    log("pacchetti: " + ", ".join(f"{k} {v.get('immagini', '')}" for k, v in packs.items()))

    # 9. separazione
    train_mm = [e for e in esempi if e["split"] == "addestramento"]
    train_sha = {r["sha256"] for r in rows}
    train_pix = {e["pixel_sha256"] for e in train_mm}
    dev_sha = {"sviluppo sintetico e campione 32078": {e["sha256"] for e in dev_mm},
               "supplemento 32090": {r["immagine"]["sha256"] for r in sup},
               # f1-addestramento-campione è per costruzione un campione del training (diagnostica), fuori da questo controllo
               **{f"zero-1 {p}": s for p, s in shas_zero1.items() if p != "f1-addestramento-campione"}}
    if not args.prova:
        for ins, s in impronte_pilota(args.insiemi).items():
            if ins != "addestramento":
                dev_sha[f"pilota {ins}"] = s
    sep = {f"training ∩ {k} (sha256 PNG)": len(train_sha & v) for k, v in dev_sha.items()}
    sep["training mm ∩ sviluppo mm (pixel)"] = len(train_pix & {e["pixel_sha256"] for e in dev_mm})
    sep["training mm ∩ supplemento (pixel)"] = len(train_pix & sup_pixel)
    ist_tr, ist_dev = {e["istanza"] for e in train_mm}, {e["istanza"] for e in dev_mm}
    sep["istanze training ∩ sviluppo"] = len(ist_tr & ist_dev)
    ch_tr = {k for e in train_mm for k in e.get("chiavi", [])}
    ch_dev = {k for e in dev_mm for k in e.get("chiavi", [])}
    sep["chiavi delle istanze nuove: training ∩ sviluppo"] = len(ch_tr & ch_dev)
    sep["chiavi nuove ∩ candidati del campione 32078"] = len((ch_tr | ch_dev) & chiavi32)
    canon_tr = {mm_formule.canonica(e["gold"]) for e in train_mm if e["famiglia"] == "formule" and e["compito"] == "formule/trascrizione"}
    canon_dev = {mm_formule.canonica(e["gold"]) for e in dev_mm if e["famiglia"] == "formule" and e["compito"] == "formule/trascrizione"}
    sep["trascrizioni training ∩ sviluppo (scrittura canonica)"] = len(canon_tr & canon_dev)
    sep["trascrizioni training ∩ UniMER del supplemento"] = len(canon_tr & unimer_canon)
    split_coppie = defaultdict(set)
    for e in esempi:
        split_coppie[e["istanza"]].add(e["split"])
    sep["istanze in due split"] = sum(len(v) > 1 for v in split_coppie.values())
    if any(sep.values()):
        problems.append(f"separazione: { {k: v for k, v in sep.items() if v} }")
    # pHash fra training e sviluppo, solo evidenza
    evid_phash = {}
    if True:  # anche nella prova sul Mac
        from limite_vl import decontam as D

        gruppi_dev = {"sviluppo sintetico": [png_dev[e["scena"]] for e in dev_mm],
                      "supplemento 32090": [png_sup[r["id"]] for r in sup]}
        indici = {}
        for g, lista in gruppi_dev.items():
            hs = [h for h in (phash(b) for b in lista) if h is not None]
            indici[g] = D.HashIndex(hs, radius=4)
        vicini = Counter()
        mm_scene = {e["scena"]: e["famiglia"] for e in train_mm}
        with tarfile.open(args.out / "png" / "addestramento.tar") as tf:
            for m in tf:
                f = mm_scene.get(m.name[:-4])
                if f is None:
                    continue
                h = phash(tf.extractfile(m).read())
                for g, idx in indici.items():
                    if h is not None and idx.query(h):
                        vicini[f"{f} → {g}"] += 1
        evid_phash = {"raggio": 4, "esempi_training_mm_con_un_vicino": dict(sorted(vicini.items())),
                      "nota": "evidenza, non scarto: stessi generatori e stili fra training e sviluppo sintetico"}
    log(f"separazione: {sep}")

    # 10. conteggi per famiglia
    tok = (lambda s: len(processor.tokenizer(s, add_special_tokens=False)["input_ids"]) + 1) if processor else (lambda s: None)
    fam_rows = defaultdict(list)
    for r in rows:
        fam_rows[fam_of[r["scena"]]].append(r)
    conteggi = {}
    for f, rs in sorted(fam_rows.items()):
        imgs = Counter(r["sha256"] for r in rs)
        if f == "geometria":
            istanze = istanze_geometria(rs)
        else:
            istanze = len({e["istanza"] for e in train_mm if e["famiglia"] == f})
        vis = [(r["dimensioni"][0] // 32) * (r["dimensioni"][1] // 32) for r in rs]
        risp = [tok(r["risposta"]) for r in rs] if processor else []
        conteggi[f] = {"esposizioni": len(rs), "quota": round(len(rs) / len(rows), 4), "immagini_distinte": len(imgs),
                       "istanze": istanze, "esposizioni_oltre_la_prima": len(rs) - len(imgs),
                       "massimo_esposizioni_per_immagine": max(imgs.values()),
                       "esempi_in_coppia": sum(1 for r in rs if r["coppia"]),
                       "per_origine": dict(Counter(r["origine"] for r in rs)),
                       "per_compito": dict(sorted(Counter(r["compito"] for r in rs).items())),
                       "token_visivi": statistiche(vis), "token_risposta_con_eos": statistiche(risp)}
    tot_vis = sum(c["token_visivi"].get("totale", 0) for c in conteggi.values())
    for c in conteggi.values():
        c["quota_token_visivi"] = round(c["token_visivi"].get("totale", 0) / tot_vis, 4) if tot_vis else None
    sviluppo = {}
    for nome, cond in (("mm-sviluppo", "sviluppo-stili-noti"), ("mm-sviluppo-stile-nuovo", "sviluppo-stile-nuovo")):
        es = [e for e in dev_mm if e["condizione"] == cond]
        sviluppo[nome] = {f: {"esempi": sum(e["famiglia"] == f for e in es),
                              "di_cui_campione_32078": sum(e["famiglia"] == f and e["origine"].startswith("campione") for e in es),
                              "coppie": sum(e["famiglia"] == f and e["variante"] == "a" for e in es),
                              "stili": sorted({e["stile"] for e in es if e["famiglia"] == f})} for f in M.MODULI}
    stili_tr = {(e["famiglia"], e["stile"]) for e in train_mm}
    stile_nuovo_assente = all((e["famiglia"], e["stile"]) not in stili_tr for e in dev_mm if e["condizione"] == "sviluppo-stile-nuovo")
    if not stile_nuovo_assente:
        problems.append("stile riservato allo sviluppo presente nel training")
    pagine_q = {}
    for e in esempi:
        if e["famiglia"] == "pagine" and e["variante"] in (None, "a"):
            pagine_q.setdefault(f"{e['cella']}|{e['condizione']}", Counter())[e.get("quadrante")] += 1

    # 11. processor
    proc_ok = None
    if processor is not None:
        bad = [p["id"] for p in proc.righe if not p["ok"]]
        proc_ok = not bad and not proc.lotti_non_conformi and len(proc.righe) == len(esempi)
        if not proc_ok:
            problems.append(f"processor: {len(bad)} esempi e {len(proc.lotti_non_conformi)} lotti non conformi")
    casi = all(mm_correttore.valuta(t, r, g, o, c)["esito"] == e for t, r, g, o, c, e in mm_correttore.CASI_CONDIVISI)
    if not casi:
        problems.append("casi condivisi del correttore")

    # 12. uscite leggere
    with gzip.open(args.out / "esempi-mm.jsonl.gz", "wt", encoding="utf-8") as fh:
        for e in esempi:
            fh.write(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n")
    with open(args.out / "scartati.jsonl", "x", encoding="utf-8") as fh:
        for s in scarti:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    with open(args.out / "processor.jsonl", "x", encoding="utf-8") as fh:
        for p in proc.righe:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    files = sorted(p for p in args.out.rglob("*") if p.is_file())
    key_files = sorted(p for p in args.chiave.rglob("*") if p.is_file())
    code = ("scripts/f1_mm.py", "scripts/campione_mm.py", "src/limite_vl/mm_mix.py", "src/limite_vl/mm_campione.py",
            "src/limite_vl/mm_grafici.py", "src/limite_vl/mm_formule.py", "src/limite_vl/mm_pagine.py",
            "src/limite_vl/mm_correttore.py", "src/limite_vl/mm_punteggio.py", "src/limite_vl/f1_dati.py",
            "src/limite_vl/f1_mix.py", "src/limite_vl/cieco.py")
    esito = "prova" if args.prova else ("conforme" if not problems else "non conforme")
    manifest = {
        "nome": args.out.name, "job_id": os.environ.get("SLURM_JOB_ID"),
        "scopo": "mix F1 multimodale del confronto delle sei architetture (blocco 24 o 26; da solo, fusione all'ingresso "
                 "o DeepStack): 57.676 esposizioni, una epoca a batch 16, e pacchetti di sviluppo",
        "decisione": "Davide, 2026-12-03: 34.606 geometria, 8.651 grafici, 8.651 formule, 5.768 tabelle e pagine; seme, "
                     "manifest e ordine fissati una volta per le sei varianti (scheda §17)",
        "codice": {**commit, "sha256": {n: provenance.sha256_file(ROOT / n) for n in code}},
        "versioni": CM.versioni(), "ingressi": ingressi, "piano": {"celle": [c.__dict__ for c in piano],
                                                                  "verifica": piano_ok, "quote": X.QUOTE_FAMIGLIE},
        "assegnazione": assegnazione, "selezione": {"flussi": conti_sel, "scarti": len(scarti),
                                                    "scarti_per_motivo": dict(Counter(CM.chiave_motivo(m) for s in scarti
                                                                                      for m in s["motivi"]))},
        "geometria": ginfo, "conteggi": conteggi, "sviluppo": sviluppo, "quadranti_pagine": {k: dict(v) for k, v in sorted(pagine_q.items())},
        "selezione_riletta": reread_counts, "ordine": ordine, "pacchetti": packs, "separazione": sep,
        "evidenze_phash_training_sviluppo": evid_phash,
        "decontaminazione": ({"conti": dict(deco.conti), "evidenze_phash": len(deco.evidenze),
                              "evidenze_phash_negli_esempi": [e for e in deco.evidenze
                                                              if e["sha256_png"] in {x["sha256"] for x in esempi}][:200]}
                             if deco else None),
        "processor": {"esempi": len(proc.righe), "conformi": sum(p["ok"] for p in proc.righe), "lotti": dict(proc.lotti),
                      "lotti_non_conformi": proc.lotti_non_conformi[:20], "ok": proc_ok},
        "controlli": {"piano": piano_ok["ok"], "stile_nuovo_assente_dall_addestramento": stile_nuovo_assente,
                      "casi_correttore": casi, "processor": proc_ok},
        "file": [{"file": str(p.relative_to(args.out)), "sha256": provenance.sha256_file(p), "byte": p.stat().st_size}
                 for p in files],
        "file_chiave": [{"file": str(p.relative_to(args.chiave)), "sha256": provenance.sha256_file(p)} for p in key_files],
        "esito": esito, "problemi": problems[:50], "durata_s": round(time.time() - t0, 1)}
    provenance.write_new_json(args.out / "manifest.json", manifest)
    print(json.dumps({"conteggi": {f: {k: c[k] for k in ("esposizioni", "immagini_distinte", "istanze")}
                                   for f, c in conteggi.items()}, "separazione": sep,
                      "ordine": {k: ordine[k] for k in ("passi", "esempi", "sha256_flusso")}}, ensure_ascii=False), flush=True)
    print(f"ESITO: {esito}; problemi {problems[:5] or 'nessuno'} ({manifest['durata_s']} s) -> {args.out}", flush=True)
    return 0 if esito in ("conforme", "prova") else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepara")
    p.add_argument("--zero1", type=Path)
    p.add_argument("--zero1-chiave", type=Path)
    p.add_argument("--campione", type=Path, required=True, help="outputs/campione-mm/32078")
    p.add_argument("--supplemento", type=Path, required=True, help="manifest.jsonl della verifica 32090")
    p.add_argument("--supplemento-immagini", type=Path, required=True)
    p.add_argument("--insiemi", type=Path)
    p.add_argument("--pannello", type=Path)
    p.add_argument("--ocrbench", type=Path)
    p.add_argument("--violetto")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chiave", type=Path, required=True)
    p.add_argument("--prova", type=int, default=0, help="fattore di riduzione del piano (sviluppo sul Mac)")
    args = ap.parse_args(argv)
    if not args.prova and None in (args.zero1, args.zero1_chiave, args.insiemi, args.pannello, args.ocrbench):
        ap.error("servono --zero1, --zero1-chiave, --insiemi, --pannello e --ocrbench (o --prova)")
    return cmd_prepara(args)


if __name__ == "__main__":
    sys.exit(main())
