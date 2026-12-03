#!/usr/bin/env python3
"""Collaudo su CPU del mix F1 multimodale (docs/SCHEDA_PILOTA_1.md §17), sui dati di scripts/f1_mm.py prepara e con la
config di collaudo delle sei architetture. Nessuna GPU; il riservato non si apre.

1. **File e conteggi.** Preparazione conforme, sha256 di selezione, PNG e pacchetti uguali al suo manifest; 57.676
   esposizioni con le quote per famiglia (34.606, 8.651, 8.651, 5.768).
2. **Ordine.** Il flusso che il trainer costruisce dalla config (seme 0, una epoca, 16 per passo) uguale a quello
   registrato: sha256 del flusso, del flusso con gli sha256 dei PNG e di ordine.tsv. Ogni variante che usa questa
   cartella e questa config riceve gli stessi esempi nello stesso ordine.
3. **Percorso dei dati del trainer** (funzioni di scripts/f1_percorso_cpu.py): tutti i PNG con gli sha256, esempi col
   processore reale su un campione per compito (griglia, token immagine, label = risposta + <|endoftext|>, prefill
   senza label, domanda nel prompt), pacchetti con ID, domande e immagini uguali alle chiavi.
4. **Training finto col trainer vero** (decoder ed encoder finti, processor e collator reali): checkpoint e valutazione
   con predizioni su tutti gli ID dei pacchetti intermedi, interruzione e ripresa, scene consumate uguali ai lotti.
5. **Correttore, dallo stesso ingresso delle predizioni del modello** (scripts/f1_mm_punteggio.valuta_file su file
   scritti con pilota1_dati.scrivi_predizioni):
   - predizioni uguali ai gold: 100% su ogni pacchetto, 124/124 sul supplemento (PlotQA e UniMER separati);
   - «serie» e «massimo» PlotQA: il gold accettato dal contesto, ogni altro nome del grafico respinto, due nomi
     contraddittori (P01: `2000` accettato);
   - «valore»: estremi del 5% accettati, appena fuori respinti; gold zero solo zero; confronto esatto nei pacchetti
     sintetici;
   - formule UniMER: una cifra o lettera cambiata respinta, una scrittura LaTeX equivalente accettata;
   - ID mancante, duplicato, inatteso o campo non ammesso: nessun punteggio valido.
6. **Un passo col modello reale** (con --passo-reale): SigLIP2 al blocco della config e Violetto veri su CPU.

Scrive --out/collaudo.json (cartella nuova) ed esce con 1 se un controllo fallisce. Solo in un job CPU.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import f1_mm_punteggio as FMP  # noqa: E402
import f1_percorso_cpu as FP  # noqa: E402
import pilota1_addestramento as trainer  # noqa: E402
import pilota1_minibatch as mb  # noqa: E402
from limite_vl import f1_dati, mm_formule, mm_punteggio, provenance  # noqa: E402
from limite_vl import mm_mix as X  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402
from limite_vl.processing import LimiteVLProcessor  # noqa: E402

FAMIGLIA_DI_ORIGINE = {X.ORIGINE_MM: None, X.ORIGINE_MM_COPPIE: None, X.ORIGINE_CAMPIONE: None,
                       X.ORIGINE_CAMPIONE_COPPIE: None}


def famiglia(s: dict) -> str:
    return s["famiglia"] if s["origine"] in FAMIGLIA_DI_ORIGINE else "geometria"


def scrivi_e_valuta(work: Path, nome: str, pacchetto: str, chiave: Path, preds: list[dict]) -> dict:
    """Scrive le predizioni col writer del trainer quando sono ben formate (altrimenti riga per riga) e le valuta
    dall'ingresso unico."""
    path = work / f"{nome}.jsonl"
    try:
        dati.scrivi_predizioni(path, preds)
    except ValueError:
        path.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in preds), encoding="utf-8")
    return FMP.valuta_file(pacchetto, chiave, path)


def pred(k: dict, testo: str) -> dict:
    return {"id": k["id"], "testo": testo, "eos": True, "token_generati": 1}


def num(d: Decimal) -> str:
    s = format(d, "f")
    return s.rstrip("0").rstrip(".") if "." in s else s


def formula_diversa(gold: str) -> str | None:
    """Una cifra cambiata, o se non ci sono cifre la prima lettera fuori dai nomi dei comandi LaTeX: una scrittura
    visibilmente diversa."""
    for i, ch in enumerate(gold):
        if ch.isdigit():
            return gold[:i] + str((int(ch) + 1) % 10) + gold[i + 1:]
    i = 0
    while i < len(gold):
        if gold[i] == "\\":
            i += 1
            while i < len(gold) and gold[i].isalpha():
                i += 1
            if i < len(gold) and not gold[i - 1].isalpha():
                i += 1
            continue
        if gold[i].isalpha():
            return gold[:i] + ("q" if gold[i] != "q" else "r") + gold[i + 1:]
        i += 1
    return None


def correttore(chiave: Path, work: Path, check) -> dict:
    out = {}
    for p in f1_dati.PACCHETTI_MM:
        key = dati.leggi_jsonl(chiave / p / "chiave.jsonl")
        res = scrivi_e_valuta(work, f"{p}-oro", p, chiave, [pred(k, k["risposta"]) for k in key])
        g = "per_sorgente" if p == "supplemento-32090" else "per_famiglia"
        tutti = res["valido"] and all(m["corretti"] == m["n"] for m in res[g].values())
        coppie_ok = all(m["coppie"]["corretti"] == m["coppie"]["n"] for m in res[g].values() if "coppie" in m)
        check(f"{p}: predizioni uguali ai gold dallo stesso ingresso del modello → tutte corrette",
              tutti and coppie_ok and res["completezza"]["completa"],
              {a: f"{m['corretti']}/{m['n']}" for a, m in res.get(g, {}).items()})
        out[p] = {a: {"corretti": m["corretti"], "n": m["n"], **({"coppie": m["coppie"]} if "coppie" in m else {})}
                  for a, m in res.get(g, {}).items()}
        # completezza
        good = [pred(k, k["risposta"]) for k in key]
        casi = {"un ID mancante": good[1:], "un ID duplicato": good + good[:1],
                "un ID inatteso": good + [pred({"id": "ZZZZZ"}, "1")],
                "un campo non ammesso": [{**good[0], "risposta": "x"}] + good[1:]}
        esiti = {n: scrivi_e_valuta(work, f"{p}-{i}", p, chiave, c)["valido"] for i, (n, c) in enumerate(casi.items())}
        check(f"{p}: ID mancante, duplicato, inatteso o campo non ammesso → nessun punteggio valido",
              not any(esiti.values()), esiti)
        if p == "mm-sviluppo":
            nums = [k for k in key if k["tipo_risposta"] == "numero"]
            res = scrivi_e_valuta(work, f"{p}-esatto", p, chiave,
                                  [pred(k, num(Decimal(k["risposta"]) * Decimal("1.01")) if k in nums else k["risposta"])
                                   for k in key])
            errati = sum(x["esito"] == "errato" for x in res["per_id"] if x["id"] in {k["id"] for k in nums})
            check("mm-sviluppo: numeri sintetici a confronto esatto (gold × 1,01 respinto)",
                  res["valido"] and errati == sum(Decimal(k["risposta"]) != 0 for k in nums), {"numeri": len(nums), "errati": errati})
    # supplemento: casi mirati
    p = "supplemento-32090"
    key = dati.leggi_jsonl(chiave / p / "chiave.jsonl")
    sigla = {k["sigla"]: k for k in key}
    p01 = sigla["P01"]
    altri = [n for n in p01["contesto"] if n != p01["risposta"]]
    giudizi = {t: mm_punteggio.giudica(p01, t)["esito"] for t in (p01["risposta"], altri[0], f"{altri[0]} or {p01['risposta']}")}
    check(f"P01: «{p01['risposta']}» accettato, «{altri[0]}» (altra serie del grafico) respinto, due nomi contraddittori",
          list(giudizi.values()) == ["corretto", "errato", "contraddittoria"] and p01["opzioni"] is None, giudizi)
    nomi = [k for k in key if k["compito"] in ("serie", "massimo")]
    respinti = sum(mm_punteggio.giudica(k, n)["esito"] == "errato" for k in nomi for n in k["contesto"] if n != k["risposta"])
    attesi = sum(len(k["contesto"]) - 1 for k in nomi)
    check(f"serie e massimo ({len(nomi)} quesiti): gold accettato dal contesto, ogni altro nome respinto",
          len(nomi) == 32 and all(mm_punteggio.giudica(k, k["risposta"])["esito"] == "corretto" for k in nomi)
          and respinti == attesi, {"altri_nomi": attesi, "respinti": respinti})
    val = [k for k in key if k["compito"] == "valore"]
    tab = Counter()
    for k in val:
        g, t = Decimal(k["risposta"]), Decimal(str(k["tolleranza_relativa"]))
        for nome, f, atteso in (("estremo superiore", 1 + t, "corretto"), ("estremo inferiore", 1 - t, "corretto"),
                                ("appena dentro", 1 + t - Decimal("1e-6"), "corretto"),
                                ("appena fuori sopra", 1 + t + Decimal("1e-6"), "errato"),
                                ("appena fuori sotto", 1 - t - Decimal("1e-6"), "errato")):
            tab[(nome, mm_punteggio.giudica(k, num(g * f))["esito"] == atteso)] += 1
    check(f"valore ({len(val)} quesiti, tolleranza {val[0]['tolleranza_relativa']}): estremi e appena dentro accettati, "
          "appena fuori respinti", len(val) == 16 and all(ok for (_, ok) in tab) and sum(tab.values()) == 5 * len(val),
          {f"{n}: {'ok' if ok else 'NO'}": c for (n, ok), c in sorted(tab.items())})
    zero = {**val[0], "risposta": "0"}
    gz = {t: mm_punteggio.giudica(zero, t)["esito"] for t in ("0", "0.0", "0.001", "-0.001")}
    check("gold zero: solo lo zero è corretto anche con la tolleranza",
          gz == {"0": "corretto", "0.0": "corretto", "0.001": "errato", "-0.001": "errato"}, gz)
    unimer = [k for k in key if k["sorgente"] == "unimer"]
    diverse, eq = Counter(), Counter()
    for k in unimer:
        spaziata = k["risposta"].replace("+", " + ").replace("=", " = ")
        eq[mm_punteggio.giudica(k, f"\\boxed{{ {spaziata} }}")["esito"]] += 1
        d = formula_diversa(k["risposta"])
        if d is None or mm_formule.prova_analisi(d) is None:
            diverse["senza variante analizzabile"] += 1
            continue
        diverse[mm_punteggio.giudica(k, d)["esito"]] += 1
    check(f"formule UniMER ({len(unimer)}): una cifra o lettera cambiata respinta",
          len(unimer) == 60 and diverse.get("errato", 0) == len(unimer), dict(diverse))
    check("formule UniMER: la stessa scrittura con spazi, dentro \\boxed{}, accettata", eq.get("corretto", 0) == len(unimer), dict(eq))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dati", type=Path, required=True)
    ap.add_argument("--chiave", type=Path, required=True)
    ap.add_argument("--insiemi", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--passo-reale", action="store_true")
    args = ap.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("f1_mm_collaudo.py va eseguito in un job SLURM")
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    t0 = time.time()
    check = FP.Esiti()
    report: dict = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT)}
    try:
        cfg = trainer.carica_config(args.config)
        report["config"] = {"file": str(args.config), "sha256": provenance.sha256_file(args.config), "valori": cfg}
        check("config nel formato F1/3 col blocco 24", cfg["formato"] == trainer.FORMATO_F1_3 and cfg["vision_feature_block"] == 24)
        prep = json.loads((args.dati / "manifest.json").read_text())
        packs = sorted({p for p in cfg["valutazioni_intermedie"] + cfg["valutazioni_finali"] if p in f1_dati.PACCHETTI_F1})
        check("pacchetti multimodali nelle valutazioni della config",
              set(f1_dati.PACCHETTI_MM) <= set(cfg["valutazioni_intermedie"]) and set(f1_dati.PACCHETTI_MM) <= set(cfg["valutazioni_finali"]))
        names = ["selezione.jsonl", "png/addestramento.tar", "ordine.tsv"] + [f for p in packs for f in f1_dati.file_pacchetto(p)]
        report["dati_f1"] = f1_dati.verifica_file(args.dati, names)
        check("preparazione conforme e file uguali al suo manifest", True, {"job": prep.get("job_id")})
        scenes, counts = f1_dati.scene_selezione(args.dati / "selezione.jsonl")
        report["selezione"] = counts
        per_fam = Counter(famiglia(s) for s in scenes)
        check("57.676 esposizioni con le quote per famiglia", len(scenes) == X.ESPOSIZIONI and per_fam == Counter(X.QUOTE_FAMIGLIE),
              dict(per_fam))
        ordine = f1_dati.verifica_ordine(args.dati, scenes, cfg)
        flow = dati.ordine(scenes, cfg["seme"], cfg["epoche"])
        sha_of = {s["scena"]: s["sha256"] for s in scenes}
        con_img = dati.sha256_bytes("\n".join(f"{s}\t{sha_of[s]}" for s in flow).encode())
        batches = dati.lotti(flow, cfg["esempi_per_passo"])
        tsv = (args.dati / "ordine.tsv").read_text(encoding="utf-8").splitlines()[1:]
        tsv_ok = tsv == [f"{i}\t{j}\t{s}\t{sha_of[s]}" for i, b in enumerate(batches) for j, s in enumerate(b)]
        check("ordine del trainer uguale a quello registrato (flusso, flusso con le immagini, ordine.tsv)",
              ordine["verificato"] and con_img == prep["ordine"]["sha256_flusso_con_immagini"] and tsv_ok
              and len(batches) == 3605 and len(batches[-1]) == X.ESPOSIZIONI - 16 * 3604,
              {"passi": len(batches), "sha256_flusso": ordine["sha256_flusso"][:16], "con_immagini": con_img[:16]})
        report["ordine"] = {**ordine, "sha256_flusso_con_immagini": con_img}
        pngs = dati.carica_png(args.dati / "png/addestramento.tar", scenes)
        check("PNG di training con gli sha256 della selezione, tutti", len(pngs) == len(scenes), {"png": len(pngs)})
        proc = LimiteVLProcessor.from_pretrained(str(mb.VIOLETTO), patch_order="rows")
        report["esempi"] = FP.esempi(proc, scenes, pngs, cfg, check)
        report["pacchetti"] = FP.pacchetti(args.dati, args.chiave, args.insiemi, cfg, check)
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
            work = Path(tmp)
            report["training_finto"] = FP.training_finto(scenes, pngs, proc, cfg, args.dati, args.insiemi, work, check)
            (work / "corr").mkdir()
            report["correttore"] = correttore(args.chiave, work / "corr", check)
            if args.passo_reale:
                report["passo_reale"] = FP.passo_reale(scenes, pngs, cfg, work, check)
    except Exception as exc:
        import traceback

        traceback.print_exc()
        check("nessun errore", False, f"{type(exc).__name__}: {exc}")
    report["controlli"] = check.items
    report["esito"] = "conforme" if check.items and all(c["ok"] for c in check.items) else "non conforme"
    report["durata_s"] = round(time.time() - t0, 1)
    provenance.write_new_json(args.out / "collaudo.json", report)
    n_ok = sum(c["ok"] for c in check.items)
    print(f"ESITO: {report['esito']} ({n_ok}/{len(check.items)} controlli, {report['durata_s']} s) -> {args.out}", flush=True)
    return 0 if report["esito"] == "conforme" else 1


if __name__ == "__main__":
    sys.exit(main())
