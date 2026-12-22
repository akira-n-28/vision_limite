#!/usr/bin/env python3
"""Supplemento di sviluppo con immagini di provenienza indipendente: PlotQA (validazione) e UniMER-1M (sviluppo del
manifest unimer-candidato-2). Regole in src/limite_vl/supplemento.py. Tre fasi:

1. `seleziona`, sul Mac (dove stanno le copie di PlotQA e di UniMER-1M): sha256 delle sorgenti, concordanza fra le
   risposte di PlotQA e quelle ricalcolate dalle annotazioni (tutte le domande dei modelli usati), candidati per
   strato nell'ordine del seme con le riserve, controlli fra annotazione e pixel, immagini date al modello.
   -> DIR nuova: candidati.jsonl, scartati.jsonl, riepilogo.json, immagini/ e originali/ (copie locali, non nel
   repository).
2. `verifica`, in un job CPU su Lagrange (pannello e tokenizer): decontaminazione contro pannello-v3 (formule di
   UniMER-Test e delle risposte HME di OCRBench, 10-gram, pixel identici; pHash entro 4 esclude in attesa di un
   esame), sovrapposizioni coi dati del pilota (sintetici v4 di train e dev, insiemi del pilota di addestramento e di
   sviluppo, campione 32078: pixel e pHash; formule del campione), processor e collator F1, verifica a vista registrata
   sul Mac; scelta finale nell'ordine del seme.
   -> DIR nuova: manifest.jsonl, manifest.json, scartati.jsonl, processor.jsonl, SHA256SUMS. Nessuna immagine.
3. `recupera`, sul Mac di chi ha le sorgenti: ricostruisce le immagini del manifest dalle copie locali, controlla gli
   sha256 delle sorgenti e dei pixel e scrive una pagina HTML statica per guardarle.

    python scripts/supplemento_indipendente.py seleziona --plotqa DIR --unimer-zip ZIP --unimer-manifest DIR --uscita DIR
    srun $RUN_PYTHON -u -B scripts/supplemento_indipendente.py verifica --candidati DIR --revisione JSON --uscita DIR
    python scripts/supplemento_indipendente.py recupera --manifest manifest.jsonl --plotqa DIR --unimer-zip ZIP --uscita DIR
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import html
import io
import json
import os
import platform
import sys
import tarfile
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from limite_vl import supplemento as S  # noqa: E402

PLOTQA_FILE = {"annotazioni": "annotations-val.json", "domande": "qa-val.json", "immagini": "images-val.png.tar.gz"}
UNIMER_RIGHE = "UniMER-1M/train.txt"
POOL_EXTRA = 6  # candidati in più per strato da leggere, per gli scarti dei controlli sui pixel


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blocco in iter(lambda: f.read(1 << 22), b""):
            h.update(blocco)
    return h.hexdigest()


def scrivi_jsonl(path: Path, righe: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in righe), encoding="utf-8")


def versioni() -> dict:
    import numpy
    import PIL

    return {"python": platform.python_version(), "numpy": numpy.__version__, "pillow": PIL.__version__}


# ------------------------------------------------------------------------------------------------------ seleziona

def seleziona_plotqa(cartella: Path, seme: int, uscita: Path) -> tuple[list[dict], list[dict], dict]:
    from PIL import Image

    from limite_vl.processing import to_rgb

    log("PlotQA: annotazioni e domande di validazione")
    ann = json.loads((cartella / PLOTQA_FILE["annotazioni"]).read_text(encoding="utf-8"))
    qa = json.loads((cartella / PLOTQA_FILE["domande"]).read_text(encoding="utf-8"))["qa_pairs"]
    per_img = {a["image_index"]: a for a in ann}
    if len(per_img) != len(ann):
        raise SystemExit("image_index ripetuti nelle annotazioni")
    tabelle, scarti_grafici = {}, Counter()
    for idx, a in per_img.items():
        try:
            tabelle[idx] = S.tabella(a)
        except S.Scarto as e:
            scarti_grafici[str(e)] += 1
    concordanza = defaultdict(Counter)
    esempi_discordanti = []
    per_strato = defaultdict(dict)  # (compito, tipo) -> {image_index: (rango della domanda, candidato)}
    esclusi = Counter()
    for q in qa:
        qid = q["qid"]
        compito = S.COMPITO_DI.get(qid)
        if compito is None:
            continue
        tab = tabelle.get(q["image_index"])
        if tab is None:
            concordanza[qid]["grafico non letto"] += 1
            continue
        try:
            ric = S.ricalcola(qid, q["question_string"], tab)
        except S.Scarto as e:
            concordanza[qid][f"non interpretata: {e}"] += 1
            continue
        if not S.concorda(ric["gold"], q["answer"]):
            concordanza[qid]["discordante"] += 1
            if len(esempi_discordanti) < 20:
                esempi_discordanti.append({"image_index": q["image_index"], "question_id": q["question_id"],
                                           "qid": qid, "ricalcolata": ric["gold"], "plotqa": q["answer"]})
            continue
        concordanza[qid]["concordante"] += 1
        if tab["tipo"] not in S.PIANO_PLOTQA[compito]:
            continue
        fig = tab["figura"]
        scala = S.dimensioni_preparate(round(fig["w"]), round(fig["h"]))[0]
        try:
            m = S.margini(ric, tab, scala)
        except S.Scarto as e:
            esclusi[f"{compito}: {e}"] += 1
            continue
        if not S.margine_sufficiente(ric, m):
            esclusi[f"{compito}: margine sotto {S.MARGINE_PX} px"] += 1
            continue
        viol, alt = S.controlli_testo(tab, per_img[q["image_index"]], scala)
        if viol:
            esclusi[f"{compito}: testi ({viol[0].split(' ')[0]})"] += 1
            continue
        r = S.rango(seme, "plotqa-domanda", compito, q["question_id"])
        cand = {"q": q, "ric": ric, "margini": m, "altezza_testo_px": alt, "scala": scala}
        old = per_strato[(compito, tab["tipo"])].get(q["image_index"])
        if old is None or r < old[0]:
            per_strato[(compito, tab["tipo"])][q["image_index"]] = (r, cand)
    # pool per strato nell'ordine del seme, poi immagini e controlli sui pixel
    pool = {}
    for (compito, tipo), figure in per_strato.items():
        ordine = sorted(figure, key=lambda idx: S.rango(seme, "plotqa", compito, tipo, idx))
        quota = S.PIANO_PLOTQA[compito][tipo] + S.RISERVA["plotqa"]
        pool[(compito, tipo)] = ordine[: quota * 4 + POOL_EXTRA]
    servono = {idx for v in pool.values() for idx in v}
    log(f"PlotQA: lettura di {len(servono)} immagini dall'archivio")
    originali = {}
    with tarfile.open(cartella / PLOTQA_FILE["immagini"], "r:gz") as tf:
        for membro in tf:
            nome = membro.name.rsplit("/", 1)[-1]
            if membro.isfile() and nome.endswith(".png") and nome[:-4].isdigit() and int(nome[:-4]) in servono:
                originali[int(nome[:-4])] = (membro.name, tf.extractfile(membro).read())
    usate, scelti, scartati = set(), [], []
    for compito in S.PIANO_PLOTQA:
        for tipo, quota in S.PIANO_PLOTQA[compito].items():
            presi = 0
            for posizione, idx in enumerate(pool[(compito, tipo)]):
                if presi == quota + S.RISERVA["plotqa"]:
                    break
                if idx in usate:
                    continue
                cand = per_strato[(compito, tipo)][idx][1]
                q, ric = cand["q"], cand["ric"]
                cid = f"plotqa-val-{idx}"
                if idx not in originali:
                    scartati.append({"id": cid, "strato": f"{compito}/{tipo}", "motivi": ["immagine assente nell'archivio"]})
                    continue
                nome_arch, data = originali[idx]
                img = to_rgb(Image.open(io.BytesIO(data)))
                viol = S.controlli_pixel(img, ric, tabelle[idx])
                if viol:
                    scartati.append({"id": cid, "strato": f"{compito}/{tipo}", "motivi": viol})
                    continue
                usate.add(idx)
                prep, info = S.prepara(data)
                (uscita / "originali" / f"{cid}.png").write_bytes(data)
                (uscita / "immagini" / f"{cid}.png").write_bytes(prep)
                tab = tabelle[idx]
                numero = isinstance(ric["gold"], float)
                scelti.append({
                    "id": cid, "sorgente": "plotqa", "compito": compito, "strato": f"{compito}/{tipo}",
                    "tipo_grafico": tipo, "rango": S.rango(seme, "plotqa", compito, tipo, idx), "ordine": presi,
                    "ruolo": "principale" if presi < quota else "riserva",
                    "domanda": q["question_string"].strip(),
                    "gold": S.scrivi_numero(ric["gold"]) if numero else ric["gold"],
                    "tipo_risposta": "numero" if numero else "nome",
                    "tolleranza_relativa": S.TOLLERANZA if numero else None,
                    "opzioni": ["Yes", "No"] if compito == "confronto" else None,
                    "contesto": [s["nome"] for s in tab["serie"]] if compito == "serie" else
                                (tab["categorie"] if compito == "massimo" else []),
                    "provenienza": {"raccolta": "PlotQA", "split": "validation", "versione_domande": "qa_pairs_v1",
                                    "image_index": idx, "file": nome_arch, "question_id": q["question_id"],
                                    "qid": q["qid"], "template": q["template"], "tipo_plotqa": q["type"],
                                    "risposta_plotqa": q["answer"]},
                    "gold_origine": "ricalcolato dalla tabella annotata (annotations-val.json), uguale alla risposta di PlotQA",
                    "ricalcolo": {"serie": ric["serie"], "categorie": ric["categorie"],
                                  "valori": [S.scrivi_numero(v) for v in ric["valori"]],
                                  "valore_annotato": ric["valori"][0] if numero else None},
                    "assi": {"valori": tab["nome_asse_valori"], "categorie": tab["nome_asse_categorie"]},
                    "titolo": tab["titolo"], "testi_visibili": S.testi_visibili(tab),
                    "margini_px": {k: round(v, 2) for k, v in cand["margini"].items()},
                    "altezza_testo_min_px": round(cand["altezza_testo_px"], 2),
                    "originale": {"sha256": hashlib.sha256(data).hexdigest(), "byte": len(data),
                                  "pixel_sha256": S.pixel_sha(img), "dimensioni": [img.width, img.height]},
                    "immagine": {"file": f"immagini/{cid}.png", "sha256": hashlib.sha256(prep).hexdigest(), **info},
                    "controlli_selezione": ["risposta ricalcolata uguale a PlotQA", "margine a vista",
                                            "testi dentro la figura e alti abbastanza", "annotazione confermata dai pixel"],
                })
                presi += 1
            if presi < quota + S.RISERVA["plotqa"]:
                raise SystemExit(f"PlotQA {compito}/{tipo}: {presi} candidati, pool troppo piccolo")
    riepilogo = {"grafici": len(ann), "grafici_letti": len(tabelle), "grafici_scartati": dict(scarti_grafici),
                 "domande_validazione": len(qa),
                 "concordanza": {k: dict(v) for k, v in sorted(concordanza.items())},
                 "esempi_discordanti": esempi_discordanti, "esclusi_prima_dei_pixel": dict(esclusi),
                 "candidati_per_strato": {f"{c}/{t}": len(v) for (c, t), v in sorted(per_strato.items())}}
    return scelti, scartati, riepilogo


def record_unimer(cartella: Path):
    with gzip.open(cartella / "records.jsonl.gz", "rt", encoding="utf-8") as f:
        for riga in f:
            yield json.loads(riga)


ESITI_PULITI = {"unimer_check_run4": "nessuna_segnalazione", "unimer_overlap_run2": "nessuna_corrispondenza",
                "decontaminazione_pannello": "nessuna_corrispondenza"}


def seleziona_unimer(zip_path: Path, manifest_dir: Path, seme: int, uscita: Path) -> tuple[list[dict], list[dict], dict]:
    from limite_vl import latex

    log("UniMER-1M: righe e manifest")
    conti = Counter()
    with zipfile.ZipFile(zip_path) as zf:
        righe = zf.read(UNIMER_RIGHE).decode("utf-8").split("\n")
        per_tipo = defaultdict(list)
        for r in record_unimer(manifest_dir):
            if r["split"] != "dev":
                continue
            conti["dev"] += 1
            if r["stato"] != "ammesso" or r["trasformazione"] is not None or r["genitori"]:
                conti["escluso: trasformato, rietichettato o non ammesso"] += 1
                continue
            esiti = {(e.get("lista") or e.get("controllo")): e.get("esito") for e in r["evidenze"]}
            if esiti != ESITI_PULITI:
                conti["escluso: segnalazioni nel manifest"] += 1
                continue
            i = int(r["record"].split("-")[1])
            gold = latex.despace(righe[i])
            if hashlib.sha256(gold.encode()).hexdigest() != r["etichetta_sha256"]:
                conti["escluso: etichetta diversa dal manifest"] += 1
                continue
            motivo = S.filtra_formula(gold, r.get("token_visibili"))
            if motivo:
                conti[f"escluso: {motivo}"] += 1
                continue
            tipo = S.tipo_formula(gold)
            conti[f"ammissibile: {tipo}"] += 1
            per_tipo[tipo].append((S.rango(seme, "unimer", tipo, r["record"]), r, i, righe[i], gold))
        scelti, scartati = [], []
        for tipo in S.TIPI_FORMULA:
            quota = S.PIANO_UNIMER[tipo]
            presi = 0
            for rg, r, i, riga, gold in sorted(per_tipo[tipo], key=lambda x: x[0]):
                if presi == quota + S.RISERVA["unimer"]:
                    break
                cid = f"unimer-{r['record']}"
                nome = f"UniMER-1M/images/{i:07d}.png"
                data = zf.read(nome)
                from PIL import Image

                with Image.open(io.BytesIO(data)) as im:
                    w, h = im.size
                motivi = []
                if w % 32 or h % 32:
                    motivi.append("lati non multipli di 32 (possibile manoscritta)")
                elif (w // 32) * (h // 32) > S.BUDGET_TOKEN:
                    motivi.append("più di 768 token")
                ink_h, ink_w = S.altezza_inchiostro(data)
                if ink_h < S.ALTEZZA_INCHIOSTRO_MIN:
                    motivi.append(f"inchiostro alto {ink_h} px")
                if motivi:
                    scartati.append({"id": cid, "strato": f"formule/{tipo}", "motivi": motivi})
                    continue
                prep, info = S.prepara(data)
                if info["scala"] != 1.0 or info["data"] != [w, h]:
                    raise SystemExit(f"{cid}: preparazione inattesa {info}")
                (uscita / "originali" / f"{cid}.png").write_bytes(data)
                (uscita / "immagini" / f"{cid}.png").write_bytes(prep)
                scelti.append({
                    "id": cid, "sorgente": "unimer", "compito": "trascrizione", "strato": f"formule/{tipo}",
                    "tipo_formula": tipo, "rango": rg, "ordine": presi,
                    "ruolo": "principale" if presi < quota else "riserva",
                    "domanda": S.DOMANDA_FORMULA, "gold": gold, "tipo_risposta": "formula", "tolleranza_relativa": None,
                    "opzioni": None, "contesto": [],
                    "provenienza": {"raccolta": "UniMER-1M", "revisione": r["revisione"], "split_progetto": "dev",
                                    "manifest": "unimer-candidato-2", "record": r["record"], "record_id": r["record_id"],
                                    "gruppo": r["gruppo"], "file": nome, "riga": i, "etichetta_sha256": r["etichetta_sha256"]},
                    "riga_originale": riga,
                    "gold_origine": "riga di train.txt dello stesso indice senza gli spazi im2latex (latex.despace)",
                    "token_visibili": r.get("token_visibili"),
                    "inchiostro_px": [ink_w, ink_h],
                    "originale": {"sha256": hashlib.sha256(data).hexdigest(), "byte": len(data), "dimensioni": [w, h],
                                  "pixel_sha256": info["pixel_sha256"]},
                    "immagine": {"file": f"immagini/{cid}.png", "sha256": hashlib.sha256(prep).hexdigest(), **info},
                    "controlli_selezione": ["record di sviluppo ammesso, senza trasformazioni né segnalazioni",
                                            "etichetta uguale al manifest", "una riga, analizzabile dalla regola",
                                            "lati multipli di 32", f"inchiostro alto almeno {S.ALTEZZA_INCHIOSTRO_MIN} px"],
                })
                presi += 1
            if presi < quota + S.RISERVA["unimer"]:
                raise SystemExit(f"UniMER {tipo}: {presi} candidati")
    return scelti, scartati, {"conti": dict(sorted(conti.items()))}


def cmd_seleziona(args) -> None:
    out = args.uscita
    out.mkdir(parents=True, exist_ok=False)
    (out / "immagini").mkdir()
    (out / "originali").mkdir()
    log("sha256 delle sorgenti")
    sorgenti = {"plotqa": {k: {"file": v, "byte": (args.plotqa / v).stat().st_size, "sha256": sha256_file(args.plotqa / v)}
                           for k, v in PLOTQA_FILE.items()},
                "unimer": {"zip": {"file": args.unimer_zip.name, "byte": args.unimer_zip.stat().st_size,
                                   "sha256": sha256_file(args.unimer_zip)},
                           "manifest": {"file": "unimer-candidato-2/manifest.json",
                                        "sha256": sha256_file(args.unimer_manifest / "manifest.json")},
                           "records": {"file": "unimer-candidato-2/records.jsonl.gz",
                                       "sha256": sha256_file(args.unimer_manifest / "records.jsonl.gz")}}}
    from limite_vl.processing import RGB_CONVENTION  # to_rgb, prepara e altezza_inchiostro col default corrente

    p_scelti, p_scartati, p_rie = seleziona_plotqa(args.plotqa, args.seme, out)
    u_scelti, u_scartati, u_rie = seleziona_unimer(args.unimer_zip, args.unimer_manifest, args.seme, out)
    from limite_vl.provenance import code_identity

    scrivi_jsonl(out / "candidati.jsonl", p_scelti + u_scelti)
    scrivi_jsonl(out / "scartati.jsonl", p_scartati + u_scartati)
    riepilogo = {"schema": "supplemento-selezione/1", "seme": args.seme, "codice": code_identity(), "versioni": versioni(),
                 "sorgenti": sorgenti, "piano": {"plotqa": S.PIANO_PLOTQA, "unimer": S.PIANO_UNIMER, "riserva": S.RISERVA},
                 "regole": {"budget_token": S.BUDGET_TOKEN, "margine_px": S.MARGINE_PX, "tolleranza": S.TOLLERANZA,
                            "altezza_testo_min_px": S.ALTEZZA_TESTO_MIN, "altezza_inchiostro_min_px": S.ALTEZZA_INCHIOSTRO_MIN,
                            "convenzione_rgb": RGB_CONVENTION},
                 "plotqa": p_rie, "unimer": u_rie, "candidati": {"plotqa": len(p_scelti), "unimer": len(u_scelti)},
                 "scartati_ai_controlli": {"plotqa": len(p_scartati), "unimer": len(u_scartati)}}
    (out / "riepilogo.json").write_text(json.dumps(riepilogo, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    log(f"candidati: PlotQA {len(p_scelti)}, UniMER {len(u_scelti)} -> {out}")


# -------------------------------------------------------------------------------------------------------- verifica

def hash_pilota(pilota: Path, synth_scan: Path, campione: Path) -> tuple[list[tuple[str, int]], dict, dict]:
    """(pHash con l'origine, pixel_sha256 -> origini, conti) delle immagini dei dati del pilota: sintetici v4 di train e
    dev (scansione del pannello: chiavi synth-<numero> delle 60.000 scene degli shard di train, da cui il manifest
    ricava train e dev; synth-test-* e synth-pair-* sono riservati e restano fuori), insiemi del pilota di addestramento
    e di sviluppo (il riservato non si apre), immagini del campione 32078."""
    from limite_vl.decontam import IMAGE_CONVENTION, hash_image_bytes

    hashes, pixel, conti = [], defaultdict(list), Counter()
    with gzip.open(synth_scan, "rt", encoding="utf-8") as f:
        for riga in f:
            r = json.loads(riga)
            parti = r["key"].split("-")
            gruppo = "scene" if parti[1].isdigit() else parti[1]
            conti[f"synth-v4 {gruppo}"] += 1
            if gruppo != "scene":
                continue
            if r.get("phash"):
                hashes.append((f"synth-v4/{r['key']}", int(r["phash"], 16)))
            if r.get("pixel_sha256"):
                pixel[r["pixel_sha256"]].append(f"synth-v4/{r['key']}")
    if conti.get("synth-v4 scene") != 60000 or set(conti) - {"synth-v4 scene", "synth-v4 test", "synth-v4 pair"}:
        raise SystemExit(f"scansione dei sintetici diversa dall'attesa (60.000 scene, test, pair): {dict(conti)}")
    for insieme in ("addestramento", "sviluppo"):
        with tarfile.open(pilota / "png" / f"{insieme}.tar") as tf:
            for m in tf:
                if not (m.isfile() and m.name.endswith(".png")):
                    continue
                ph, px, _ = hash_image_bytes(tf.extractfile(m).read(), IMAGE_CONVENTION)
                conti[f"pilota {insieme}"] += 1
                hashes.append((f"pilota-{insieme}/{m.name}", ph))
                pixel[px].append(f"pilota-{insieme}/{m.name}")
    for p in sorted((campione / "galleria" / "immagini").glob("*.png")):
        if p.name.startswith("diff-"):
            continue
        ph, px, _ = hash_image_bytes(p.read_bytes(), IMAGE_CONVENTION)
        conti["campione 32078"] += 1
        hashes.append((f"campione-32078/{p.name}", ph))
        pixel[px].append(f"campione-32078/{p.name}")
    return hashes, pixel, dict(conti)


def cmd_verifica(args) -> None:
    import campione_mm as CM
    from limite_vl import mm_formule
    from limite_vl.decontam import IMAGE_CONVENTION, HashIndex, hash_image_bytes
    from limite_vl.provenance import code_identity

    out = args.uscita
    out.mkdir(parents=True, exist_ok=False)
    cand = [json.loads(x) for x in (args.candidati / "candidati.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    revisione = json.loads(args.revisione.read_text(encoding="utf-8"))
    motivi = defaultdict(list)
    evidenze = defaultdict(list)
    # integrità del trasferimento
    for c in cand:
        for chiave, rel in (("immagine", c["immagine"]["file"]), ("originale", f"originali/{c['id']}.png")):
            data = (args.candidati / rel).read_bytes()
            if hashlib.sha256(data).hexdigest() != c[chiave]["sha256"]:
                motivi[c["id"]].append(f"{chiave}: sha256 diverso dalla selezione")
    # verifica a vista (sul Mac, prima del job)
    for c in cand:
        esito = revisione.get(c["id"])
        if esito is None:
            motivi[c["id"]].append("verifica a vista mancante")
        elif esito != "ok":
            motivi[c["id"]].append(f"verifica a vista: {esito}")
    # pannello
    pannello = args.pannello or Path(os.environ["DATA_ROOT"]) / "decontam" / "pannello-v3"
    ocrbench = args.ocrbench or Path(os.environ["PROJECT_ROOT"]) / CM.OCRBENCH_REL
    deco = CM.Decontaminazione(pannello, ocrbench)
    log(f"pannello-v3: {len(deco.items)} voci, {len(deco.formule)} formule distinte")
    from limite_vl.latex import formula_string

    conti_deco = Counter()
    for c in cand:
        if c["sorgente"] == "unimer":
            conti_deco["formule"] += 1
            vis = formula_string(c["riga_originale"])
            if vis in deco.formule:
                motivi[c["id"]].append("formula uguale a " + ", ".join(deco._voce(j) for j, _ in deco.formule[vis][:2]))
            testo = c["gold"]
        else:
            testo = c["domanda"] + " " + c["testi_visibili"]
        conti_deco["testi"] += 1
        for j in deco.tidx.query(testo)[:2]:
            motivi[c["id"]].append(f"10-gram in comune con {deco._voce(j)}")
        for chiave, rel in (("originale", f"originali/{c['id']}.png"), ("immagine", c["immagine"]["file"])):
            data = (args.candidati / rel).read_bytes()
            conti_deco["immagini"] += 1
            prima = len(deco.evidenze)
            motivi[c["id"]] += [f"{chiave}: {m}" for m in deco.dopo(data)]
            for e in deco.evidenze[prima:]:
                evidenze[c["id"]].append({"immagine": chiave, "voce": e["voce"], "distanza": e["distanza"]})
                motivi[c["id"]].append(f"{chiave}: pHash a {e['distanza']} da {e['voce']} (non esaminata)")
    # dati del pilota
    pilota = args.pilota or Path(os.environ["DATA_ROOT"]) / "pilota-1" / "insiemi-1"
    synth_scan = args.synth_scan or Path(os.environ["DATA_ROOT"]) / "decontam" / "pannello-v3" / "synth-v4" / "records.jsonl.gz"
    campione = args.campione or Path(os.environ["OUTPUT_ROOT"]) / "campione-mm" / "32078"
    hashes, pixel, conti_pilota = hash_pilota(pilota, synth_scan, campione)
    hidx = HashIndex([h for _, h in hashes], radius=4)
    log(f"dati del pilota: {conti_pilota}")
    formule_campione = [json.loads(x) for x in (campione / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
                        if x.strip()]
    formule_campione = [m["gold"] for m in formule_campione if m["famiglia"] == "formule"]
    for c in cand:
        for chiave, rel in (("originale", f"originali/{c['id']}.png"), ("immagine", c["immagine"]["file"])):
            ph, px, _ = hash_image_bytes((args.candidati / rel).read_bytes(), IMAGE_CONVENTION)
            for o in pixel.get(px, [])[:2]:
                motivi[c["id"]].append(f"{chiave}: pixel identici a {o}")
            for k, d in hidx.query(ph)[:2]:
                evidenze[c["id"]].append({"immagine": chiave, "voce": hashes[k][0], "distanza": d})
                motivi[c["id"]].append(f"{chiave}: pHash a {d} da {hashes[k][0]} (non esaminata)")
        if c["sorgente"] == "unimer":
            for g in formule_campione:
                if mm_formule.stessa_scrittura(c["gold"], g):
                    motivi[c["id"]].append("stessa scrittura di una formula del campione 32078")
    # processor e collator F1
    processor, percorso = CM.processor_violetto(args.violetto)
    esempi = [{"id": c["id"], "png": (args.candidati / c["immagine"]["file"]).read_bytes(),
               "v": {"domanda": c["domanda"], "gold": c["gold"]},
               "cand": {"famiglia": c["sorgente"], "split": "sviluppo"}} for c in cand]
    righe_proc, lotti = CM.verifica_processor(esempi, processor)
    per_id_proc = {r["id"]: r for r in righe_proc}
    for c in cand:
        if not per_id_proc[c["id"]]["ok"]:
            motivi[c["id"]].append("processor: limiti o ricostruzione non conformi")
    # scelta finale nell'ordine del seme
    per_strato = defaultdict(list)
    for c in cand:
        per_strato[c["strato"]].append(c)
    finali, scartati = [], []
    piano = {f"{k}/{t}": q for k, v in S.PIANO_PLOTQA.items() for t, q in v.items()}
    piano.update({f"formule/{t}": q for t, q in S.PIANO_UNIMER.items()})
    mancanti = {}
    for strato, quota in piano.items():
        presi = 0
        for c in sorted(per_strato[strato], key=lambda x: x["ordine"]):
            if motivi[c["id"]]:
                scartati.append({"id": c["id"], "strato": strato, "ruolo": c["ruolo"], "motivi": motivi[c["id"]]})
                continue
            if presi < quota:
                finali.append({**c, "processor": per_id_proc[c["id"]], "evidenze_phash": evidenze[c["id"]],
                               "controlli_verifica": ["sha256 del trasferimento", "verifica a vista", "pannello-v3",
                                                      "dati del pilota", "processor e collator F1"]})
                presi += 1
        if presi < quota:
            mancanti[strato] = quota - presi
    ids = {}
    for pref, src in (("P", "plotqa"), ("U", "unimer")):
        for k, c in enumerate([c for c in finali if c["sorgente"] == src], 1):
            ids[c["id"]] = f"{pref}{k:02d}"
    for c in finali:
        c["sigla"] = ids[c["id"]]
    scrivi_jsonl(out / "manifest.jsonl", finali)
    scrivi_jsonl(out / "scartati.jsonl", scartati)
    scrivi_jsonl(out / "processor.jsonl", righe_proc + [{"lotto": x} for x in lotti])
    sel = json.loads((args.candidati / "riepilogo.json").read_text(encoding="utf-8"))
    tok = defaultdict(list)
    for c in finali:
        tok[c["sorgente"]].append(c["processor"]["token_visivi"])
    manifest = {
        "schema": "supplemento-indipendente/1", "job_id": os.environ.get("SLURM_JOB_ID"), "codice": code_identity(),
        "versioni": versioni(), "selezione": {"codice": sel["codice"], "seme": sel["seme"], "sorgenti": sel["sorgenti"],
                                             "versioni": sel["versioni"], "piano": sel["piano"], "regole": sel["regole"]},
        "esito": "conforme" if not mancanti and all(x["ok"] for x in lotti) else "non conforme",
        "strati_incompleti": mancanti,
        "esempi": {"plotqa": sum(c["sorgente"] == "plotqa" for c in finali),
                   "unimer": sum(c["sorgente"] == "unimer" for c in finali)},
        "per_strato": dict(Counter(c["strato"] for c in finali)),
        "candidati": len(cand), "scartati": len(scartati),
        "motivi_di_scarto": dict(Counter(CM.chiave_motivo(m) for s in scartati for m in s["motivi"])),
        "pannello": {"pannello": str(pannello), **deco.descrizione(), "conti": dict(conti_deco)},
        "pilota": {"conti": conti_pilota, "pilota": str(pilota), "synth_scan": str(synth_scan), "campione": str(campione),
                   "formule_campione": len(formule_campione)},
        "processor": {"violetto": percorso, "esempi_ok": sum(r["ok"] for r in righe_proc), "esempi": len(righe_proc),
                      "lotti_ok": sum(x["ok"] for x in lotti), "lotti": len(lotti),
                      "token_visivi": {k: {"min": min(v), "max": max(v), "media": round(sum(v) / len(v), 1)}
                                       for k, v in tok.items()}},
        "revisione_a_vista": {"esaminati": len(revisione), "esiti": dict(Counter(revisione.values()))},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    with open(out / "SHA256SUMS", "w", encoding="utf-8") as f:
        for p in sorted(out.iterdir()):
            if p.name != "SHA256SUMS":
                f.write(f"{sha256_file(p)}  {p.name}\n")
    log(f"esito {manifest['esito']}: {manifest['esempi']} -> {out}")
    if manifest["esito"] != "conforme":
        raise SystemExit(1)


# -------------------------------------------------------------------------------------------------------- recupera

def cmd_recupera(args) -> None:
    from PIL import Image

    from limite_vl.processing import RGB_CONVENTION_V1, rgb_conversion

    righe = [json.loads(x) for x in args.manifest.read_text(encoding="utf-8").splitlines() if x.strip()]
    meta = json.loads((args.manifest.parent / "manifest.json").read_text(encoding="utf-8"))
    # conversione con cui il manifest è stato fatto: senza il campo è la /1 (supplemento del 32090)
    convenzione = meta["selezione"].get("regole", {}).get("convenzione_rgb", RGB_CONVENTION_V1)
    out = args.uscita
    out.mkdir(parents=True, exist_ok=False)
    errori = []
    attese = meta["selezione"]["sorgenti"]
    if args.plotqa:
        for k in ("annotazioni", "domande", "immagini"):
            p = args.plotqa / attese["plotqa"][k]["file"]
            if sha256_file(p) != attese["plotqa"][k]["sha256"]:
                errori.append(f"PlotQA {p.name}: sha256 diverso da quello della selezione")
    if args.unimer_zip and sha256_file(args.unimer_zip) != attese["unimer"]["zip"]["sha256"]:
        errori.append(f"{args.unimer_zip.name}: sha256 diverso da quello della selezione")
    if errori:
        raise SystemExit("\n".join(errori))
    dati = {}
    p_rows = [r for r in righe if r["sorgente"] == "plotqa"]
    if p_rows and args.plotqa:
        servono = {r["provenienza"]["file"]: r for r in p_rows}
        with tarfile.open(args.plotqa / attese["plotqa"]["immagini"]["file"], "r:gz") as tf:
            for m in tf:
                if m.name in servono:
                    dati[servono[m.name]["id"]] = tf.extractfile(m).read()
    u_rows = [r for r in righe if r["sorgente"] == "unimer"]
    if u_rows and args.unimer_zip:
        with zipfile.ZipFile(args.unimer_zip) as zf:
            nomi = set(zf.namelist())
            for r in u_rows:
                if r["provenienza"]["file"] in nomi:
                    dati[r["id"]] = zf.read(r["provenienza"]["file"])
    richieste = {"plotqa": bool(args.plotqa), "unimer": bool(args.unimer_zip)}
    mancanti = [r["sigla"] for r in righe if richieste.get(r["sorgente"]) and r["id"] not in dati]
    if mancanti:  # una fonte richiesta deve dare tutte le sue immagini
        errori.append(f"immagini attese mancanti nelle copie locali: {len(mancanti)} ({', '.join(mancanti[:10])})")
    voci = []
    for r in righe:
        if r["id"] not in dati:
            continue
        orig = dati[r["id"]]
        if hashlib.sha256(orig).hexdigest() != r["originale"]["sha256"]:
            errori.append(f"{r['sigla']}: originale diverso")
            continue
        prep, info = S.prepara(orig, convenzione=convenzione)
        rgb = rgb_conversion(convenzione)(Image.open(io.BytesIO(prep)))
        if S.pixel_sha(rgb) != r["immagine"]["pixel_sha256"]:
            errori.append(f"{r['sigla']}: pixel preparati diversi dal manifest")
            continue
        (out / f"{r['sigla']}.png").write_bytes(prep)
        voci.append(r)
    pagina = ["<!DOCTYPE html><html lang='it'><meta charset='utf-8'><title>Supplemento indipendente</title>",
              "<style>body{font-family:sans-serif;max-width:1300px;margin:auto}figure{border-top:1px solid #ccc;"
              "padding:12px 0}img{max-width:100%;border:1px solid #ddd}</style>",
              "<h1>Supplemento di sviluppo indipendente</h1><p>Immagini ricostruite dalle copie locali; il gold si apre "
              "con «gold».</p>"]
    for r in voci:
        pagina.append(f"<figure><h3>{r['sigla']} · {html.escape(r['strato'])}</h3><img src='{r['sigla']}.png'>"
                      f"<p>{html.escape(r['domanda'])}</p><details><summary>gold</summary><code>"
                      f"{html.escape(str(r['gold']))}</code>"
                      + (f" (entro il {round(r['tolleranza_relativa'] * 100)}%)" if r.get("tolleranza_relativa") else "")
                      + f"<br><small>{html.escape(r['id'])}</small></details></figure>")
    (out / "index.html").write_text("\n".join(pagina) + "\n", encoding="utf-8")
    print(f"{len(voci)} immagini ricostruite in {out}; errori: {len(errori)}")
    if errori:
        raise SystemExit("\n".join(errori))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("seleziona")
    a.add_argument("--plotqa", type=Path, required=True)
    a.add_argument("--unimer-zip", type=Path, required=True)
    a.add_argument("--unimer-manifest", type=Path, required=True, help="cartella con manifest.json e records.jsonl.gz")
    a.add_argument("--seme", type=int, default=S.SEME)
    a.add_argument("--uscita", type=Path, required=True)
    b = sub.add_parser("verifica")
    b.add_argument("--candidati", type=Path, required=True)
    b.add_argument("--revisione", type=Path, required=True, help="JSON {id: 'ok' | motivo} della verifica a vista")
    b.add_argument("--pannello", type=Path)
    b.add_argument("--ocrbench", type=Path)
    b.add_argument("--violetto")
    b.add_argument("--pilota", type=Path)
    b.add_argument("--synth-scan", type=Path)
    b.add_argument("--campione", type=Path)
    b.add_argument("--uscita", type=Path, required=True)
    c = sub.add_parser("recupera")
    c.add_argument("--manifest", type=Path, required=True)
    c.add_argument("--plotqa", type=Path)
    c.add_argument("--unimer-zip", type=Path)
    c.add_argument("--uscita", type=Path, required=True)
    args = ap.parse_args()
    {"seleziona": cmd_seleziona, "verifica": cmd_verifica, "recupera": cmd_recupera}[args.cmd](args)


if __name__ == "__main__":
    main()
