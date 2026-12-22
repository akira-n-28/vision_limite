#!/usr/bin/env python3
"""Campione multimodale di revisione (scheda §16; src/limite_vl/mm_campione.py): flussi di candidati assegnati agli
split prima della resa, resa con i controlli, decontaminazione contro pannello-v3, verifica col processor e il collator
F1 su CPU, galleria HTML offline per la revisione di Davide.

    python scripts/campione_mm.py --uscita DIR --seme 20261203 [--pannello DIR] [--violetto DIR]
    python scripts/campione_mm.py --uscita DIR --seme 20261203 --prova   # sul Mac: senza pannello né tokenizer

Scrive in DIR (che non deve esistere): assegnazione.json (prima di ogni immagine), manifest.jsonl e manifest.json,
scartati.jsonl, processor.jsonl, riepilogo.json, galleria/ (index.html, immagini, dati), SHA256SUMS.
Con --prova l'esito è «prova» e i controlli del pannello e del processor risultano non eseguiti.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from limite_vl import mm_campione as M  # noqa: E402
from limite_vl import mm_correttore, mm_formule, mm_pagine  # noqa: E402
from limite_vl import provenance  # noqa: E402

WEB = ROOT / "scripts" / "campione_mm_web"
FILE_WEB = ("index.html", "app.js", "logica.js", "stile.css", "test.js", "LEGGIMI.md")
OCRBENCH_REL = "hf/hub/datasets--echo840--OCRBench/snapshots/92a54bd1384387c178d5a07140a2d85e0a3d12e1/data/test-00000-of-00001.parquet"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def versioni() -> dict:
    import matplotlib
    import numpy
    import PIL
    from PIL import features

    from limite_vl.mm_comune import LAYOUT_PIL

    return {"python": platform.python_version(), "matplotlib": matplotlib.__version__, "numpy": numpy.__version__,
            "pillow": PIL.__version__, "freetype": features.version("freetype2"), "pillow_layout": LAYOUT_PIL,
            "raqm_disponibile": bool(features.check("raqm"))}


def testo_visibile(cand: dict, v: dict) -> str:
    rec = v["record"]
    parti = [v["domanda"]]
    if cand["famiglia"] == "grafici":
        parti += [rec["titolo"], rec["asse_y"]] + rec["categorie"] + [s["nome"] for s in rec["serie"]]
    elif cand["famiglia"] == "pagine":
        parti.append(mm_pagine.chiave(rec))
    return " ".join(parti)


class Decontaminazione:
    """Controlli contro pannello-v3: formula visibile uguale a una di UniMER-Test o delle risposte HME di OCRBench,
    10-gram in comune coi testi del pannello, pixel identici (scarti); pHash entro raggio 4 (evidenze registrate)."""

    def __init__(self, cartella: Path, ocrbench: Path):
        import panel_decontam as P
        from limite_vl import decontam as D

        self.P, self.D = P, D
        index, self.index_sha = P.read_index(cartella)
        self.items = index["items"]
        self.convenzione = D.index_convention(index, D.IMAGE_CONVENTION)  # errore se l'indice ne dichiara un'altra
        ocr, self.cop_ocr = P.ocrbench_formulas(ocrbench, self.items)
        self.formule, self.cop_formule = P.benchmark_formulas(self.items, ocr)
        con_hash = [(i, int(it["phash"], 16)) for i, it in enumerate(self.items) if it.get("phash")]
        self.hash_idx = [i for i, _ in con_hash]
        self.hidx = D.HashIndex([h for _, h in con_hash], radius=4)
        self.pixel: dict[str, list[int]] = defaultdict(list)
        for i, it in enumerate(self.items):
            if it.get("pixel_sha256"):
                self.pixel[it["pixel_sha256"]].append(i)
        self.tidx = D.TextIndex.build([it["text"] for it in self.items], n=10, max_df=25)
        self.evidenze: list[dict] = []
        self.conti = Counter()

    def descrizione(self) -> dict:
        return {"index_sha256": self.index_sha, "convenzione": self.convenzione, "voci": len(self.items),
                "con_phash": len(self.hash_idx),
                "con_pixel_sha256": sum(map(len, self.pixel.values())), "formule_distinte": len(self.formule),
                "copertura_formule": self.cop_formule, "ocrbench": self.cop_ocr, "raggio_phash": 4,
                "ngram": 10, "max_df": 25, "ngram_tenuti": len(self.tidx.grams), "ngram_esclusi": self.tidx.dropped}

    def _voce(self, j: int) -> str:
        it = self.items[j]
        return f"{it['benchmark']}/{it['item']}"

    def prima(self, cand: dict, v: dict) -> list[str]:
        out = []
        self.conti["testi_controllati"] += 1
        if cand["famiglia"] == "formule":
            self.conti["formule_controllate"] += 1
            vis = self.P.formula_string(v["record"]["latex"])
            if vis in self.formule:
                out.append(f"formula uguale a {', '.join(self._voce(j) for j, _ in self.formule[vis][:2])}")
        for j in self.tidx.query(testo_visibile(cand, v))[:2]:
            out.append(f"10-gram in comune con {self._voce(j)}")
        return out

    def dopo(self, png_bytes: bytes, etichetta: str = "") -> list[str]:
        ph, pix, _ = self.D.hash_image_bytes(png_bytes, self.D.IMAGE_CONVENTION)
        self.conti["immagini_controllate"] += 1
        out = [f"pixel identici a {self._voce(j)}" for j in self.pixel.get(pix, [])[:2]]
        if ph is not None:
            for k, d in self.hidx.query(ph)[:3]:
                self.evidenze.append({"sha256_png": hashlib.sha256(png_bytes).hexdigest(), "voce": self._voce(self.hash_idx[k]),
                                      "distanza": d})
        return out


def chiave_motivo(motivo: str) -> str:
    """Motivo di scarto senza gli identificativi (voci del pannello, istanze), per contarli."""
    for sep in (" uguale a ", " in comune con ", " identici a ", "immagine identica a "):
        if sep in motivo:
            return motivo.split(sep)[0] + sep.rstrip()
    return motivo


def processor_violetto(percorso: str | None):
    from limite_vl.processing import LimiteVLProcessor

    if percorso is None:
        from limite_vl.caricamento import snapshot_violetto

        percorso = str(snapshot_violetto())
    return LimiteVLProcessor.from_pretrained(percorso), percorso


def verifica_processor(esempi: list[dict], processor) -> tuple[list[dict], list[dict]]:
    """Per ogni esempio: codifica F1 di addestramento e di valutazione, griglia, token visivi, token della risposta,
    ricostruzione esatta dei pixel dalle patch; poi i lotti da 16 col collator del trainer."""
    import numpy as np
    from PIL import Image

    from limite_vl import pilota1_dati
    from limite_vl.collator import PackedCollator
    from limite_vl.processing import EOS_ID, IGNORE, PATCH_SIZE, exact_patches, image_to_patches, image_tokens

    righe, controlli = [], []
    codificati = []
    for r in esempi:
        png_bytes = r["png"]
        img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        n = exact_patches(img.height, img.width)
        patches, grid = image_to_patches(img, max_patches=n)
        rows, cols = grid
        ric = patches.reshape(rows, cols, PATCH_SIZE, PATCH_SIZE, 3).transpose(0, 2, 1, 3, 4).reshape(
            rows * PATCH_SIZE, cols * PATCH_SIZE, 3)
        identica = bool(np.array_equal(ric, np.asarray(img)))
        ex = pilota1_dati.esempio(processor, png_bytes, r["v"]["domanda"], r["v"]["gold"], "f1-prefill-vuoto")
        pr = pilota1_dati.esempio(processor, png_bytes, r["v"]["domanda"], None, "f1-prefill-vuoto")
        etichette = [int(t) for t, l in zip(ex.input_ids, ex.labels) if l != IGNORE]
        g = tuple(int(x) for x in ex.grids[0])
        riga = {"id": r["id"], "griglia": list(g), "token_visivi": image_tokens(g), "lunghezza_addestramento": len(ex),
                "token_risposta_con_eos": len(etichette), "fine_eos": bool(etichette and etichette[-1] == EOS_ID),
                "lunghezza_prompt_valutazione": len(pr), "patch_senza_ridimensionamento": g == (rows, cols)
                and (rows * PATCH_SIZE, cols * PATCH_SIZE) == (img.height, img.width), "pixel_ricostruiti": identica}
        riga["ok"] = (riga["patch_senza_ridimensionamento"] and identica and riga["fine_eos"]
                      and riga["token_visivi"] <= 768 and riga["token_risposta_con_eos"] <= M.MAX_TOKEN_RISPOSTA
                      and riga["lunghezza_addestramento"] <= M.FINESTRA_LOCALE
                      and riga["lunghezza_prompt_valutazione"] + M.MAX_TOKEN_RISPOSTA <= M.FINESTRA_LOCALE
                      and riga["token_visivi"] == (img.height // 32) * (img.width // 32))
        righe.append(riga)
        codificati.append((r, ex))
    # lotti da 16 per famiglia e split, come collate() del trainer: PackedCollator(max(len)) con un esempio per riga
    per_gruppo = defaultdict(list)
    for r, ex in codificati:
        per_gruppo[(r["cand"]["famiglia"], r["cand"]["split"])].append((r, ex))
    for (fam, split), gruppo in sorted(per_gruppo.items()):
        for k in range(0, len(gruppo), 16):
            lotto = [ex for _, ex in gruppo[k:k + 16]]
            b = PackedCollator(max(len(e) for e in lotto))([[e] for e in lotto])
            attese = [tuple(int(x) for x in e.grids[0]) for e in lotto]
            spaziali = [tuple(int(x) for x in s) for s in b["spatial_shapes"].tolist()]
            npatch = [int(m.sum()) for m in b["pixel_attention_mask"]]
            ok = (spaziali == attese and npatch == [a * c for a, c in attese]
                  and int((b["labels"] != IGNORE).sum()) == sum(int((e.labels != IGNORE).sum()) for e in lotto)
                  and tuple(b["pixel_values"].shape[1:]) == (max(npatch), 768))
            controlli.append({"gruppo": f"{fam}/{split}", "lotto": k // 16, "esempi": len(lotto), "ok": bool(ok),
                              "input_ids": list(b["input_ids"].shape), "pixel_values": list(b["pixel_values"].shape)})
    return righe, controlli


def scrivi_galleria(uscita: Path, esempi: list[dict], manifest: list[dict], intestazione: dict) -> None:
    g = uscita / "galleria"
    (g / "immagini").mkdir(parents=True)
    (g / "dati").mkdir()
    for f in FILE_WEB:
        shutil.copyfile(WEB / f, g / f)
    pacchetto, soluzioni = [], {}
    per_id = {r["id"]: r for r in esempi}
    for m in manifest:
        r = per_id[m["id"]]
        (g / m["immagine"]).write_bytes(r["png"])
        pacchetto.append({"id": m["id"], "famiglia": m["famiglia"], "immagine": m["immagine"], "domanda": m["domanda"],
                          "larghezza": m["dimensioni"][0], "altezza": m["dimensioni"][1]})
        sol = {k: m[k] for k in ("gold", "tipo_risposta", "opzioni", "contesto", "split", "condizione", "stile",
                                 "stile_nuovo", "compito", "strato", "istanza", "coppia", "variante", "compagno",
                                 "modifica", "token_visivi", "min_cifre_maiuscole_px")}
        if m["famiglia"] == "formule":
            sol["sorgente"] = m["record"]["sorgente_mathtext"]
        if m["coppia"] and m["variante"] == "a":
            from limite_vl import mm_comune as C

            nome = f"immagini/diff-{m['id']}-{m['compagno']}.png"
            (g / nome).write_bytes(C.immagine_differenza(r["png"], per_id[m["compagno"]]["png"]))
            sol["differenza"] = nome
        elif m["coppia"]:
            sol["differenza"] = f"immagini/diff-{m['compagno']}-{m['id']}.png"
        soluzioni[m["id"]] = sol
    casi = [{"tipo": t, "risposta": r, "gold": g_, "opzioni": o, "contesto": c, "atteso": e}
            for t, r, g_, o, c, e in mm_correttore.CASI_CONDIVISI]
    meta = {"pacchetto": intestazione["pacchetto"], "job": intestazione.get("job_id"),
            "commit": intestazione["commit"]["commit"][:7] + ("+modifiche" if intestazione["commit"]["dirty"] else ""),
            "esito": intestazione["esito"], "esempi": len(manifest)}
    (g / "dati" / "pacchetto.js").write_text("window.CAMPIONE = " + json.dumps(
        {"meta": meta, "esempi": pacchetto}, ensure_ascii=False, indent=1) + ";\n", encoding="utf-8")
    (g / "dati" / "soluzioni.js").write_text("window.SOLUZIONI = " + json.dumps(
        soluzioni, ensure_ascii=False, indent=1) + ";\n", encoding="utf-8")
    (g / "dati" / "casi_correttore.js").write_text("window.CASI_CORRETTORE = " + json.dumps(
        casi, ensure_ascii=False, indent=1) + ";\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--uscita", type=Path, required=True)
    ap.add_argument("--seme", type=int, required=True)
    ap.add_argument("--pannello", type=Path, help="cartella di pannello-v3 (index.json)")
    ap.add_argument("--ocrbench", type=Path, help="parquet di OCRBench della revisione del pannello")
    ap.add_argument("--violetto", help="snapshot di Violetto per il tokenizer (predefinito: snapshot locale del progetto)")
    ap.add_argument("--prova", action="store_true", help="senza pannello e senza processor (sviluppo sul Mac)")
    args = ap.parse_args()
    provenance.refuse_existing(args.uscita)
    args.uscita.mkdir(parents=True)
    t0 = time.time()
    commit = provenance.code_identity(ROOT)
    intest = {"formato": M.FORMATO, "pacchetto": "campione-mm-1", "seme": args.seme, "job_id": os.environ.get("SLURM_JOB_ID"),
              "commit": commit, "versioni": versioni(), "piano": [c.__dict__ for c in M.PIANO],
              "esempi_previsti": {f: M.esempi_previsti(f) for f in M.MODULI}, "riserva": M.RISERVA,
              "prova": args.prova}
    log(f"commit {commit['commit'][:12]} (modifiche locali: {commit['dirty']}), seme {args.seme}, versioni {intest['versioni']}")

    # 1. assegnazione agli split prima della resa
    candidati, conti = M.flussi(args.seme)
    testo = M.assegnazione_json(candidati)
    (args.uscita / "assegnazione.json").write_text(testo, encoding="utf-8")
    intest["assegnazione"] = {"sha256": M.sha256_testo(testo), "candidati": len(candidati), "flussi": conti}
    log(f"assegnazione congelata prima della resa: {len(candidati)} candidati, sha256 {intest['assegnazione']['sha256']}")

    # 2. decontaminazione e tokenizer
    deco = processor = None
    if not args.prova:
        pannello = args.pannello or Path(os.environ["DATA_ROOT"]) / "decontam" / "pannello-v3"
        ocrbench = args.ocrbench or Path(os.environ["PROJECT_ROOT"]) / OCRBENCH_REL
        deco = Decontaminazione(pannello, ocrbench)
        intest["decontaminazione"] = {"pannello": str(pannello), **deco.descrizione()}
        log(f"pannello-v3: {intest['decontaminazione']['voci']} voci, {len(deco.formule)} formule distinte")
        processor, percorso = processor_violetto(args.violetto)
        intest["tokenizer"] = percorso
    conta = (lambda s: len(processor.tokenizer(s, add_special_tokens=False)["input_ids"])) if processor else None

    # 3. resa, controlli, selezione nell'ordine dei flussi
    scelti, scarti = M.seleziona(candidati, conta, deco, registro=log)
    esempi = M.ordina_e_numera(scelti, args.seme)
    log(f"scelti {len(scelti)} istanze, {len(esempi)} esempi; scartati {len(scarti)} candidati")
    # i scelti sono i primi validi di ogni flusso congelato
    congelati = {c["istanza"] for c in candidati}
    assert all(s["istanza"] in congelati for s in scelti)

    manifest = [M.riga_manifest(r) for r in esempi]
    if deco is not None:
        per_sha = {m["sha256"]: m["id"] for m in manifest}
        evid = [{**e, "id": per_sha[e["sha256_png"]]} for e in deco.evidenze if e["sha256_png"] in per_sha]
        intest["decontaminazione"]["evidenze_phash_negli_esempi"] = evid
        intest["decontaminazione"]["conti"] = dict(deco.conti)

    # 4. processor e collator F1
    proc_righe, lotti = [], []
    if processor is not None:
        proc_righe, lotti = verifica_processor(esempi, processor)
        per_id = {p["id"]: p for p in proc_righe}
        for m in manifest:
            p = per_id[m["id"]]
            m.update({"token_risposta_con_eos": p["token_risposta_con_eos"],
                      "lunghezza_addestramento": p["lunghezza_addestramento"],
                      "lunghezza_prompt_valutazione": p["lunghezza_prompt_valutazione"]})
        log(f"processor: {sum(p['ok'] for p in proc_righe)}/{len(proc_righe)} esempi conformi, "
            f"{sum(l['ok'] for l in lotti)}/{len(lotti)} lotti del collator conformi")

    # 5. riepilogo
    nonsup = [m["id"] for m in manifest if m["controlli_non_superati"]]
    conteggi = Counter((m["famiglia"], m["split"], m["condizione"]) for m in manifest)
    previsti_ok = all(conteggi[(f, M.SPLIT_DI[c], c)] == n for f in M.MODULI for c, n in M.esempi_previsti(f).items())
    disgiunti = not ({m["istanza"] for m in manifest if m["split"] == "addestramento"}
                     & {m["istanza"] for m in manifest if m["split"] == "sviluppo"})
    coppie_unite = all(m["compagno"] is None or next(x for x in manifest if x["id"] == m["compagno"])["split"] == m["split"]
                       for m in manifest)
    stili_tr = {m["stile"] for m in manifest if m["split"] == "addestramento"}
    stile_nuovo_assente = all(m["stile"] not in stili_tr for m in manifest if m["stile_nuovo"])
    controlli = {"conteggi_previsti": previsti_ok, "split_disgiunti_per_istanza": disgiunti,
                 "coppie_nello_stesso_split": coppie_unite, "stile_nuovo_assente_dall_addestramento": stile_nuovo_assente,
                 "esempi_con_controlli_non_superati": nonsup,
                 "processor": (all(p["ok"] for p in proc_righe) and all(l["ok"] for l in lotti)) if processor else None,
                 "decontaminazione_eseguita": deco is not None,
                 "casi_correttore": all(mm_correttore.valuta(t, r, g, o, c)["esito"] == e
                                        for t, r, g, o, c, e in mm_correttore.CASI_CONDIVISI)}
    conforme = (previsti_ok and disgiunti and coppie_unite and stile_nuovo_assente and not nonsup
                and controlli["casi_correttore"] and (args.prova or controlli["processor"]))
    intest["esito"] = "prova" if args.prova else ("conforme" if conforme else "non conforme")
    intest["controlli"] = controlli
    intest["conteggi"] = {f"{f}|{s}|{c}": n for (f, s, c), n in sorted(conteggi.items())}
    intest["scarti_per_motivo"] = dict(Counter(chiave_motivo(m) for s in scarti for m in s["motivi"]))
    intest["durata_s"] = round(time.time() - t0, 1)
    with open(args.uscita / "manifest.jsonl", "w", encoding="utf-8") as fh:
        for m in manifest:
            fh.write(json.dumps(m, ensure_ascii=False, sort_keys=True) + "\n")
    with open(args.uscita / "scartati.jsonl", "w", encoding="utf-8") as fh:
        for s in scarti:
            fh.write(json.dumps(s, ensure_ascii=False, sort_keys=True) + "\n")
    with open(args.uscita / "processor.jsonl", "w", encoding="utf-8") as fh:
        for p in proc_righe:
            fh.write(json.dumps(p, sort_keys=True) + "\n")
        for l in lotti:
            fh.write(json.dumps({"lotto": l}, sort_keys=True) + "\n")
    scrivi_galleria(args.uscita, esempi, manifest, intest)
    (args.uscita / "manifest.json").write_text(json.dumps(intest, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                                               encoding="utf-8")
    righe = []
    for p in sorted(args.uscita.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            righe.append(f"{provenance.sha256_file(p)}  {p.relative_to(args.uscita)}")
    (args.uscita / "SHA256SUMS").write_text("\n".join(righe) + "\n", encoding="utf-8")
    log(f"esito {intest['esito']}: {json.dumps(controlli, ensure_ascii=False)[:600]}")
    return 0 if intest["esito"] in ("conforme", "prova") else 1


if __name__ == "__main__":
    sys.exit(main())
