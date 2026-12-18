#!/usr/bin/env python3
"""Reiniezione riscalata nelle varianti C e F (docs/SCHEDA_PILOTA_1.md §21; incarico di Davide del 2026-12-04): a
parità di pesi iniziali e minibatch, la somma h + rms(h).detach() · r nei punti di reiniezione (VLConfig.aux_reinjection
"rms") migliora la probabilità che Violetto assegna alle risposte di riferimento al passo 12, rispetto alla somma
diretta h + r del collaudo 32113?

Le condizioni della serie f1-architetture-2 restano quelle del 32113: pesi iniziali del 32112, principale 24 con gli
ausiliari 8 e 16 dopo i blocchi 0 e 1 del decoder (C), principale 26 con 8, 16 e 24 dopo i blocchi 0, 1 e 2 (F), stessi
12 minibatch (192 esempi nello stesso ordine), schedule sui 3.605 passi, NorMuon sulle matrici e AdamW su bias,
delimitatori, γ e β, LayerNorm affini per patch prima del 2×2, SigLIP2 e proiettori in FP32, Violetto in BF16, encoder e
decoder congelati, MUDD e xSA nativi. Cambia soltanto la somma nei punti di reiniezione; i riferimenti a somma diretta
sono i checkpoint e le misure del 32113 e della diagnosi 32131.

Sottocomandi:
- `configura --configs config/runs --out config/runs` (Mac): config/runs/f1-architetture-2-rms-{C,F}.json, formato
  limite-vl-f1/5, uguali alla serie 2 salvo `formato` e `reiniezione: "rms"` (stessi pesi iniziali e stesso sha256).
- `confronto --diretta DIAG32131 --rms DIAG --collaudo COLLAUDO32145 --campione FILE --out DIR` (CPU, dopo la diagnosi
  di scripts/f1_architetture_diagnosi.py sulla serie f1-architetture-2-rms): la regola registrata nella scheda §21
  prima dei job; COLLAUDO32145 è la cartella del collaudo RMS registrato, di cui si leggono gli esiti per variante.
  Per C e F separatamente, per esempio d = NLL_diretta − NLL_RMS con tutti i rami accesi (NLL media sui token
  della risposta, EOS incluso; NLL_diretta = condizioni.ripetizione.loss_rif del 32131), abbinati per variante,
  pacchetto e ID; media, mediana, conteggi per segno e intervallo bootstrap appaiato al 95% della media, ricampionando
  gli esempi entro gli strati del campione (SEME_BOOTSTRAP, RICAMPIONAMENTI). Decisione: intervallo tutto sopra zero e
  controlli tecnici superati -> RMS; tutto sotto zero -> somma diretta; zero dentro -> inconcludente.
  -> DIR/confronto.json, DIR/d_per_esempio.tsv.

Solo in job SLURM, salvo `configura`; le funzioni, con modelli piccoli, si provano su CPU in
tests/test_f1_reiniezione_rms.py. Il collaudo GPU di 12 passi (`collaudo`, job 32145) e i launcher
slurm/f1_reiniezione_rms_*.sbatch sono ritirati: si leggono alla revisione 3a7b6b1, per esempio con
`git show 3a7b6b1:scripts/f1_reiniezione_rms.py`; il collaudo finto su CPU, con diagnosi e confronto, alla revisione
5410c38.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from limite_vl import provenance  # noqa: E402

import f1_architetture as FA  # noqa: E402

SERIE_RMS = "f1-architetture-2-rms"
SERIE_DIRETTA = FA.NOME_LN  # f1-architetture-2
VARIANTI_RMS = ("C", "F")
MODO = "rms"
JOB_PESI_INIZIALI, JOB_DIRETTO, JOB_DIAGNOSI_DIRETTA = 32112, 32113, 32131
# regola registrata (scheda §21): bootstrap appaiato stratificato della media di d
SEME_BOOTSTRAP = 20261205
RICAMPIONAMENTI = 100_000
LIVELLO = 0.95
TOLLERANZA_RIPRODUZIONE = 1e-3  # |Δ NLL| massima fra la NLL diretta riottenuta e quella del 32131 (stesso codice)


def nome_config(x: str, serie: str = SERIE_RMS) -> str:
    return f"{serie}-{x}.json"


def config_rms(cfg_diretta: dict) -> dict:
    """Config limite-vl-f1/5 con la reiniezione riscalata dalla config della serie 2 (limite-vl-f1/4): stesse chiavi e
    stessi valori, compresi i pesi iniziali, più `reiniezione: "rms"`."""
    import pilota1_addestramento as trainer

    if cfg_diretta["formato"] != trainer.FORMATO_F1_4:
        raise ValueError(f"config della serie 2 attesa in {trainer.FORMATO_F1_4}, trovata {cfg_diretta['formato']}")
    return trainer.valida_config({**cfg_diretta, "formato": trainer.FORMATO_F1_5, "reiniezione": MODO})


def cmd_configura(args) -> int:
    import f1_livello as FL
    import pilota1_addestramento as trainer

    paths = {x: args.out / nome_config(x) for x in VARIANTI_RMS}
    provenance.refuse_existing(*paths.values())
    for x, path in paths.items():
        prec = trainer.carica_config(args.configs / FA.nome_config(x, SERIE_DIRETTA))
        cfg = config_rms(prec)
        diverse = FL.chiavi_diverse({"diretta": prec, "rms": cfg})
        if diverse != ["formato", "reiniezione"]:
            raise ValueError(f"{x}: la config RMS differisce dalla serie 2 in {diverse}")
        path.write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{path}: sha256 {provenance.sha256_file(path)}")
    return 0


# ---------------------------------------------------------------- prove sul modello vero (provate su CPU)

def verifica_formula(model, batch: dict) -> dict:
    """Un forward senza gradiente in eval() con i residui armati dal modello (catturati dopo l'hook degli embedding) e
    l'uscita di ogni blocco di reiniezione prima e dopo l'hook del modello. Per blocco: stato scritto nelle posizioni
    immagine uguale bit per bit a bf16(h + rms(h) · r) (modalità rms) o bf16(h + r) (diretta), calcolati qui in modo
    indipendente; posizioni fuori dalle immagini invariate; misure di RMS e di elementi cambiati, anche per la somma
    diretta degli stessi residui (ipotetica)."""
    import torch

    from limite_vl.processing import IMAGE_PAD_ID

    cat: dict = {"armati": None, "prima": {}, "dopo": {}}
    hooks = [model.language_model.get_input_embeddings().register_forward_hook(
        lambda m, a, o: cat.__setitem__("armati", {k: ((w[0].clone(), w[1].clone()), r.detach().clone())
                                                   for k, (w, r) in model._armed.items()}))]
    layers = model.language_model.model.layers
    rein = sorted(d for _, d in model.aux if d != "ingresso")
    for d in rein:
        hooks.append(layers[d].register_forward_hook(
            lambda m, a, o, d=d: cat["prima"].__setitem__(d, o[0].detach().clone()), prepend=True))
        hooks.append(layers[d].register_forward_hook(lambda m, a, o, d=d: cat["dopo"].__setitem__(d, o[0].detach().clone())))
    try:
        if any(m.training for m in model.modules()):
            model.eval()
        with torch.no_grad():
            model(**{k: v for k, v in batch.items() if k != "labels"})
    finally:
        for h in hooks:
            h.remove()
    img = batch["input_ids"] == IMAGE_PAD_ID
    where = img.nonzero(as_tuple=True)
    modo = model.config.aux_reinjection
    out = {"modalita": modo, "blocchi": {}}
    ok = cat["armati"] is not None and sorted(cat["armati"]) == rein
    for d in rein:
        (rows, cols), r = cat["armati"][d]
        prima, dopo = cat["prima"][d], cat["dopo"][d]
        h = prima[rows, cols]
        h32, r32 = h.float(), r.float()
        scala = h32.pow(2).mean(dim=-1, keepdim=True).sqrt()
        agg = scala * r32 if modo == "rms" else r32
        attesa = (h32 + agg).to(h.dtype)
        diretta = (h32 + r32).to(h.dtype)
        scritto = dopo[rows, cols]
        fuori = ~img
        cambiati = scritto != h
        rms = lambda t: float(t.float().pow(2).mean().sqrt()) if t.numel() else 0.0  # noqa: E731
        blocco = {"posizioni": int(rows.numel()), "posizioni_come_la_maschera": bool(torch.equal(rows, where[0])
                                                                                    and torch.equal(cols, where[1])),
                  "stato_scritto_uguale_alla_formula": bool(torch.equal(scritto, attesa)),
                  "fuori_dalle_immagini_invariato": bool(torch.equal(dopo[fuori], prima[fuori])),
                  "rms_stato": rms(h32), "rms_ramo": rms(r32), "rms_aggiornamento": rms(agg),
                  "scala_mediana": float(scala.median()), "scala_min": float(scala.min()), "scala_max": float(scala.max()),
                  "frazione_elementi_cambiati": int(cambiati.sum()) / cambiati.numel(),
                  "rms_scritta": rms(scritto.float() - h32),
                  "frazione_elementi_cambiati_somma_diretta": int((diretta != h).sum()) / cambiati.numel(),
                  "diverso_dalla_somma_diretta": not bool(torch.equal(scritto, diretta))}
        blocco["quota_scritta"] = blocco["rms_scritta"] / blocco["rms_aggiornamento"] if blocco["rms_aggiornamento"] else None
        ok = ok and blocco["posizioni_come_la_maschera"] and blocco["stato_scritto_uguale_alla_formula"] \
            and blocco["fuori_dalle_immagini_invariato"]
        out["blocchi"][str(d)] = blocco
    out["ok"] = bool(ok)
    return out


# ---------------------------------------------------------------- regola registrata (scheda §21)

def bootstrap_stratificato(d: list[float], strati: list[str], seme: int = SEME_BOOTSTRAP,
                           ricampionamenti: int = RICAMPIONAMENTI, livello: float = LIVELLO) -> dict:
    """Intervallo percentile della media di d: in ogni ricampionamento, per ogni strato, tanti esempi quanti ne ha,
    estratti con reimmissione fra i suoi; la media è su tutti gli esempi (peso uguale). numpy.random.default_rng(seme),
    un generatore nuovo per ogni chiamata."""
    import numpy as np

    v = np.asarray(d, dtype=np.float64)
    gruppi = {}
    for i, s in enumerate(strati):
        gruppi.setdefault(s, []).append(i)
    rng = np.random.default_rng(seme)
    somme = np.zeros(ricampionamenti, dtype=np.float64)
    for s in sorted(gruppi):
        idx = np.asarray(gruppi[s])
        scelte = rng.integers(0, len(idx), size=(ricampionamenti, len(idx)))
        somme += v[idx][scelte].sum(axis=1)
    medie = somme / len(v)
    a = (1 - livello) / 2
    lo, hi = np.quantile(medie, [a, 1 - a])
    return {"basso": float(lo), "alto": float(hi), "livello": livello, "ricampionamenti": ricampionamenti, "seme": seme,
            "strati": {s: len(g) for s, g in sorted(gruppi.items())}, "metodo": "percentile, stratificato per strato"}


def decisione(intervallo: dict, controlli_ok: bool) -> str:
    """La regola registrata: tutto sopra zero e controlli superati -> rms; tutto sotto zero -> diretta; zero dentro ->
    inconcludente. Un intervallo tutto sopra zero con controlli falliti non è valutabile."""
    if intervallo["basso"] > 0:
        return "rms" if controlli_ok else "non valutabile: controlli tecnici falliti"
    if intervallo["alto"] < 0:
        return "diretta"
    return "inconcludente"


def segno(x: float) -> str:
    return "positivo" if x > 0 else "negativo" if x < 0 else "zero"


def confronta_variante(diretti: list[dict], rms: list[dict], campione: list[dict]) -> dict:
    """Abbinamento per pacchetto e ID (stessa variante), stesso strato e stessi token; d = NLL_diretta − NLL_RMS con
    tutti i rami accesi (condizioni.ripetizione.loss_rif di ciascuna diagnosi)."""
    chiave = lambda r: (r["pacchetto"], r["id"])  # noqa: E731
    attese = [(e["pacchetto"], e["id"]) for e in campione]
    di, ri = {chiave(r): r for r in diretti}, {chiave(r): r for r in rms}
    abbinamento = {"esempi_campione": len(attese), "diretti": len(diretti), "rms": len(rms),
                   "stessi_id_del_campione": sorted(di) == sorted(ri) == sorted(attese)
                   and len(di) == len(diretti) and len(ri) == len(rms),
                   "stessi_strati_e_token": all(k in di and k in ri and di[k]["strato"] == ri[k]["strato"]
                                                and di[k]["token"] == ri[k]["token"]
                                                and di[k]["token_risposta"] == ri[k]["token_risposta"]
                                                and di[k]["token_immagine"] == ri[k]["token_immagine"] for k in attese)}
    abbinamento["ok"] = abbinamento["stessi_id_del_campione"] and abbinamento["stessi_strati_e_token"]
    righe = []
    if abbinamento["ok"]:
        for e in campione:
            k = (e["pacchetto"], e["id"])
            nd = di[k]["condizioni"]["ripetizione"]["loss_rif"]
            nr = ri[k]["condizioni"]["ripetizione"]["loss_rif"]
            righe.append({"pacchetto": k[0], "id": k[1], "strato": e["strato"], "nll_diretta": nd, "nll_rms": nr,
                          "d": nd - nr, "token_risposta": ri[k]["token_risposta"],
                          "nll_diretta_riprodotta": ri[k].get("riproduzione_diretta", {}).get("loss")})
    return {"abbinamento": abbinamento, "righe": righe}


def controlli_della_variante(x: str, controlli: dict, collaudo: dict) -> bool:
    """Controlli tecnici per la decisione della variante: collaudo RMS della variante conforme (anche nei controlli
    comuni), controlli del confronto della variante e comuni (diagnosi conformi, stesso campione)."""
    propri = [v for k, v in controlli.items() if k.startswith(f"{x}_")]
    comuni = [v for k, v in controlli.items() if not any(k.startswith(f"{y}_") for y in VARIANTI_RMS)]
    return (bool(collaudo.get("per_variante", {}).get(x, {}).get("conforme")) and bool(propri) and all(propri)
            and all(comuni))


def riassumi_d(righe: list[dict]) -> dict:
    import numpy as np

    d = [r["d"] for r in righe]
    n = len(d)
    q25, q75 = (float(v) for v in np.percentile(np.asarray(d, dtype=np.float64), [25, 75]))
    tot = sum(abs(x) for x in d)
    dom = max(righe, key=lambda r: abs(r["d"]))
    return {"esempi": n, "media": statistics.fmean(d), "mediana": statistics.median(d), "q25": q25, "q75": q75,
            "min": min(d), "max": max(d), "positivi": sum(x > 0 for x in d), "negativi": sum(x < 0 for x in d),
            "zero": sum(x == 0 for x in d),
            "nll_diretta_media": statistics.fmean(r["nll_diretta"] for r in righe),
            "nll_rms_media": statistics.fmean(r["nll_rms"] for r in righe),
            "esempio_dominante": {"id": dom["id"], "strato": dom["strato"], "d": dom["d"],
                                  "quota_della_somma_dei_moduli": abs(dom["d"]) / tot if tot else None},
            "media_senza_dominante": (sum(d) - dom["d"]) / (n - 1) if n > 1 else None}


def per_strato(righe: list[dict]) -> dict:
    out = {}
    for r in righe:
        out.setdefault(r["strato"], []).append(r["d"])
    return {s: {"esempi": len(v), "media": statistics.fmean(v), "positivi": sum(x > 0 for x in v),
                "negativi": sum(x < 0 for x in v)} for s, v in sorted(out.items())}


def cmd_confronto(args) -> int:
    from limite_vl import pilota1_dati as D

    t0 = time.time()
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    res: dict = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT),
                 "regola": {"d": "NLL_diretta − NLL_RMS per esempio, tutti i rami accesi, NLL media sui token della "
                                 "risposta con EOS; > 0 favorisce il riscalamento",
                            "nll_diretta": f"condizioni.ripetizione.loss_rif della diagnosi {JOB_DIAGNOSI_DIRETTA}",
                            "nll_rms": "condizioni.ripetizione.loss_rif della diagnosi sui checkpoint RMS",
                            "peso": "uguale per i 40 esempi", "seme_bootstrap": SEME_BOOTSTRAP,
                            "ricampionamenti": RICAMPIONAMENTI, "livello": LIVELLO,
                            "decisione": "intervallo tutto > 0 e controlli tecnici superati: rms; tutto < 0: diretta; "
                                         "zero dentro: inconcludente",
                            "portata": "checkpoint del passo 12, un seme di training; l'intervallo descrive la "
                                       "variabilità fra esempi"}}
    controlli: dict[str, bool] = {}
    try:
        campione = json.loads(args.campione.read_text(encoding="utf-8"))
        diag_d = json.loads((args.diretta / "diagnosi.json").read_text(encoding="utf-8"))
        diag_r = json.loads((args.rms / "diagnosi.json").read_text(encoding="utf-8"))
        coll = json.loads((args.collaudo / "collaudo.json").read_text(encoding="utf-8"))
        rec_d = D.leggi_jsonl(args.diretta / "esempi.jsonl")
        rec_r = D.leggi_jsonl(args.rms / "esempi.jsonl")
        sha_camp = provenance.sha256_file(args.campione)
        res["ingressi"] = {
            "campione": {"file": str(args.campione), "sha256": sha_camp, "job": campione.get("job_id")},
            "diagnosi_diretta": {"cartella": str(args.diretta), "job": diag_d.get("job_id"), "esito": diag_d.get("esito"),
                                 "esempi_sha256": provenance.sha256_file(args.diretta / "esempi.jsonl")},
            "diagnosi_rms": {"cartella": str(args.rms), "job": diag_r.get("job_id"), "esito": diag_r.get("esito"),
                             "esempi_sha256": provenance.sha256_file(args.rms / "esempi.jsonl")},
            "collaudo_rms": {"cartella": str(args.collaudo), "job": coll.get("job_id"), "esito": coll.get("esito")}}
        controlli["stesso_campione_nelle_due_diagnosi"] = (diag_d["campione"]["sha256"] == diag_r["campione"]["sha256"] == sha_camp)
        controlli["diagnosi_diretta_conforme"] = diag_d.get("esito") == "conforme"
        controlli["diagnosi_rms_conforme_e_della_serie_rms"] = diag_r.get("esito") == "conforme" and diag_r.get("serie") == SERIE_RMS
        res["varianti"] = {}
        righe_tsv = []
        for x in VARIANTI_RMS:
            dx = [r for r in rec_d if r["variante"] == x]
            rx = [r for r in rec_r if r["variante"] == x]
            c = confronta_variante(dx, rx, campione["elenco"])
            v: dict = {"abbinamento": c["abbinamento"]}
            controlli[f"{x}_abbinamento_per_variante_pacchetto_e_id"] = c["abbinamento"]["ok"]
            ck_r = diag_r.get("checkpoint", {}).get(x, {})
            ck_c = (coll.get("per_variante", {}).get(x, {}).get("checkpoint") or {})
            controlli[f"{x}_diagnosi_sul_checkpoint_del_collaudo"] = (
                bool(ck_r) and ck_r.get("vl_adapter_sha256") == ck_c.get("vl_adapter_sha256")
                and ck_r.get("vl_config_reiniezione") == MODO)
            if c["righe"]:
                righe = c["righe"]
                ripr = [r["nll_diretta_riprodotta"] for r in righe]
                scarti = [abs(a - r["nll_diretta"]) for a, r in zip(ripr, righe) if a is not None]
                v["riproduzione_diretta"] = {"esempi": len(scarti), "scarto_max": max(scarti) if scarti else None,
                                             "identici": sum(s == 0 for s in scarti), "tolleranza": TOLLERANZA_RIPRODUZIONE}
                controlli[f"{x}_nll_diretta_riprodotta_entro_la_tolleranza"] = (
                    len(scarti) == len(righe) and max(scarti) <= TOLLERANZA_RIPRODUZIONE)
                v["d"] = riassumi_d(righe)
                v["per_strato"] = per_strato(righe)
                v["intervallo"] = bootstrap_stratificato([r["d"] for r in righe], [r["strato"] for r in righe])
                v["intervallo_include_zero"] = v["intervallo"]["basso"] <= 0 <= v["intervallo"]["alto"]
                # robustezza, fuori dalla regola: d con la NLL diretta riottenuta nello stesso job
                if all(a is not None for a in ripr):
                    d2 = [a - r["nll_rms"] for a, r in zip(ripr, righe)]
                    v["robustezza_stesso_job"] = {"media": statistics.fmean(d2), "positivi": sum(t > 0 for t in d2),
                                                  "negativi": sum(t < 0 for t in d2)}
                righe_tsv += [{"variante": x, **r} for r in righe]
            res["varianti"][x] = v
        controlli_tecnici = {x: controlli_della_variante(x, controlli, coll) for x in VARIANTI_RMS}
        for x in VARIANTI_RMS:
            v = res["varianti"][x]
            v["controlli_tecnici_superati"] = controlli_tecnici[x]
            if "intervallo" in v:
                v["decisione"] = decisione(v["intervallo"], controlli_tecnici[x])
                v["riga"] = (f"{x}: d medio {v['d']['media']:+.4f} (mediana {v['d']['mediana']:+.4f}; {v['d']['positivi']} "
                             f"positivi, {v['d']['negativi']} negativi), IC95 [{v['intervallo']['basso']:+.4f}; "
                             f"{v['intervallo']['alto']:+.4f}] -> {v['decisione']}")
                print(v["riga"], flush=True)
        with open(args.out / "d_per_esempio.tsv", "w", encoding="utf-8") as fh:
            campi = ("variante", "strato", "pacchetto", "id", "token_risposta", "nll_diretta", "nll_rms", "d",
                     "nll_diretta_riprodotta")
            fh.write("\t".join(campi) + "\n")
            for r in righe_tsv:
                fh.write("\t".join("" if r.get(c) is None else repr(r[c]) if isinstance(r[c], float) else str(r[c])
                                   for c in campi) + "\n")
    except Exception as exc:  # noqa: BLE001 - l'errore va nel record
        res["errore"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    res["controlli"] = controlli
    res["durata_s"] = round(time.time() - t0, 1)
    res["esito"] = "conforme" if controlli and all(controlli.values()) and "errore" not in res else "non conforme"
    provenance.write_new_json(args.out / "confronto.json", res)
    print(f"ESITO: {res['esito']} ({res['durata_s']} s) -> {args.out / 'confronto.json'}", flush=True)
    if res["esito"] != "conforme":
        print("controlli falliti:", [k for k, v in controlli.items() if not v], flush=True)
    return 0 if res["esito"] == "conforme" else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("configura", help="config RMS di C e F dalla serie 2 (Mac)")
    q.add_argument("--configs", type=Path, required=True, help="config/runs (serie f1-architetture-2)")
    q.add_argument("--out", type=Path, required=True)
    f = sub.add_parser("confronto", help="regola registrata: d = NLL_diretta − NLL_RMS (CPU)")
    f.add_argument("--diretta", type=Path, required=True, help="diagnosi 32131")
    f.add_argument("--rms", type=Path, required=True, help="diagnosi sui checkpoint RMS")
    f.add_argument("--collaudo", type=Path, required=True, help="cartella del collaudo RMS registrato (job 32145)")
    f.add_argument("--campione", type=Path, required=True, help="config/diagnosi/f1-architetture-2-rami-campione.json")
    f.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    return {"configura": cmd_configura, "confronto": cmd_confronto}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
