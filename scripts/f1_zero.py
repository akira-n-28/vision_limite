#!/usr/bin/env python3
"""Preparazione CPU del confronto F1 da zero, AdamW contro NorMuon (docs/SCHEDA_PILOTA_1.md §14; via libera di Davide del
2026-12-02 sul piano della scheda §13.2, con le due correzioni: coppie intere idonee per l'elenco e quota completata
con scene idonee del mix ampio; lettere riconosciute e sequenza esatta misurate entrambe).

`prepara --insiemi D --chiave-pilota K --f1 F1 --f1-chiave F1K --continuazione C --continuazione-chiave CK --out Z
--chiave ZK`:
1. **Mix** (una epoca, seme 0, 16 esempi per passo; un solo manifest e lo stesso ordine per i due rami):
   - tutte le 49.276 scene della selezione F1 (job 31948), con la loro domanda (origine f1-proiettore-1);
   - le 3.600 immagini delle 1.800 coppie di addestramento del job 31880 (pilota1-31880);
   - le 1.200 immagini delle 600 coppie con le lettere scambiate del job 31978 (lettere-1), con le domande originali;
   - QUOTA_ELENCO esempi della domanda dell'elenco (limite_vl.elenco) su immagini già nel mix, con una scena propria
     (<scena>-elenco) e gli stessi byte del PNG: prima le coppie con le lettere intere e idonee (entrambe le varianti;
     elenco-lettere-1, coppia <coppia>-elenco), poi scene coord idonee del mix ampio in ordine di
     sha256(SEME_ELENCO/scena) fino alla quota (elenco-ampio-1).
2. **Verifica sulle scene reali**, per ogni immagine dell'elenco: specifica (dal file delle coppie, o dalla chiave della
   scena con synth.make_spec(scena, "coord", 4) e la famiglia coord dell'indice), idoneità (ascisse distanti almeno 2),
   disegno uguale all'immagine del mix (stessi byte, oppure stessi pixel RGB), e sul disegno elenco.da_pixel: ordine dei
   marcatori uguale al gold, distanza minima in pixel, legame lettera-marcatore, ordine dei testi. Una scena che non
   passa si scarta col motivo; una coppia vale solo se passano entrambe le varianti. Si riportano anche le idonee sulle
   specifiche fra tutte le scene coord del mix ampio.
3. **Sviluppo dell'elenco** (valutazione/elenco-sviluppo, ID opachi): le coppie di sviluppo delle lettere intere e
   idonee (job 31978) e fino a SVILUPPO_AMPIO scene coord idonee dello sviluppo F1 (v4 dev), con le stesse verifiche;
   chiave a parte, con origine, coppia, numero di punti e istanza. Si escludono le scene e le coppie con l'istanza (R e
   coordinate, senza lettere) di una scena di training: le coord del mix ampio, le coppie con le lettere e il pilota.
4. **Pacchetti copiati** byte per byte con le chiavi: f1-addestramento-campione, f1-sviluppo, f1-sviluppo-campione,
   pilota-sviluppo-scambiate (job 31948) e lettere-sviluppo (job 31978).
5. **Separazione:** nessun PNG del mix nello sviluppo e nel riservato del pilota, nello sviluppo delle lettere, nello
   sviluppo F1 e nello sviluppo dell'elenco; nessuna istanza di training nello sviluppo dell'elenco.
Uscite in Z (selezione.jsonl nel formato 2 di limite_vl.f1_dati, png/addestramento.tar, valutazione/, manifest.json con
ordine, conteggi, verifiche e sha256) e in ZK (chiavi). Esce con 1 se un controllo bloccante fallisce.

`inizializza --config C --out DIR`: proiettore 2×2 + MLP e delimitatori come nel trainer (modello_reale col seme della
config, senza adapter: nn.Linear di torch e righe di <|vision_start|> e <|vision_end|> di Violetto), salvati una volta
in DIR (vl_adapter.safetensors e vl_config.json, in sola lettura), con sha256 del file, impronta dei tensori (quella che
il trainer confronta al passo 0 con --parti-da), forme, norme e la verifica che i delimitatori siano le righe di
Violetto e che il file ricaricato dia la stessa impronta.

Solo in un job CPU (slurm/f1_zero_prep_cpu.sbatch).
"""
from __future__ import annotations

import argparse
import io
import json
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
import f1_continuazione as fc  # noqa: E402  (righe del pilota e delle lettere, copie dei pacchetti, manifest)
import pilota1_sviluppo as base  # noqa: E402  (disegno e ambiente)
from limite_vl import cieco, elenco, f1_dati, f1_mix, pilota1, provenance, synth  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402

VERSIONE = 4
SEME_ELENCO = "f1-zero-1/elenco"
SEME_ELENCO_SVILUPPO = "f1-zero-1/elenco-sviluppo"
QUOTA_ELENCO = 3600
SVILUPPO_AMPIO = 150
ORDINE = {"seme": 0, "epoche": 1, "esempi_per_passo": 16}
ATTESI = {"f1-proiettore-1": 49276, "pilota1-31880": 3600, "lettere-1": 1200}
ORIGINI_ELENCO = ("elenco-lettere-1", "elenco-ampio-1")
PACCHETTI_F1_COPIATI = fc.PACCHETTI_F1_COPIATI  # dal job 31948
FILE_LETTERE_SVILUPPO = ("chiave.jsonl", "coppie.jsonl", "seme.json")


def leggi(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


# ---------------------------------------------------------------- verifica di una scena per l'elenco

def pixel_uguali(a: bytes, b: bytes) -> bool:
    from PIL import Image

    ia, ib = Image.open(io.BytesIO(a)).convert("RGB"), Image.open(io.BytesIO(b)).convert("RGB")
    return ia.size == ib.size and ia.tobytes() == ib.tobytes()


def verifica_scena(spec: dict, png: bytes, draw=None) -> tuple[dict | None, str]:
    """(verifica, "") se la scena è idonea e il disegno della specifica è l'immagine data, con l'ordine dai pixel uguale
    al gold; altrimenti (None, motivo)."""
    if not elenco.idonea(spec):
        return None, "non idonea"
    drawn, layout, _, _ = (draw or base.draw)(spec)
    if drawn == png:
        how = "byte"
    elif pixel_uguali(drawn, png):
        how = "pixel"
    else:
        return None, "disegno diverso dall'immagine"
    pix = elenco.da_pixel(layout)
    if pix["sequenza"] != elenco.sequenza(spec):
        return None, "ordine dei marcatori diverso dal gold"
    if not pix["ok_legame"]:
        return None, "legame lettera-marcatore ambiguo"
    if not pix["ordine_testi_uguale"]:
        return None, "ordine dei testi diverso da quello dei marcatori"
    if not pix["ok"]:
        return None, "distanza in pixel sotto la soglia"
    return {"confronto": how, "pixel": pix, "punti": len(spec["points"]), "gold": elenco.gold(spec),
            "istanza_sha256": pilota1.instance_digest(spec)}, ""


def spec_da_chiave(scena: str) -> dict | None:
    """Specifica di una scena coord del corpus v4 dalla sua chiave synth-<indice>; None se l'indice non è di una coord."""
    try:
        i = int(scena.rsplit("-", 1)[1])
    except (IndexError, ValueError):
        return None
    if not scena.startswith("synth-") or synth.FAMILIES[i % len(synth.FAMILIES)] != "coord":
        return None
    return synth.make_spec(scena, "coord", VERSIONE)


def riga_elenco(r: dict, origine: str, gold: str, coppia: str | None, variante: str | None) -> dict:
    scena = f"{r['scena']}-elenco"
    return {"scena": scena, "origine": origine, "coppia": coppia, "variante": variante, "famiglia": "coord",
            "compito": elenco.COMPITO, "capacita": f1_mix.CAPACITA_DI[elenco.COMPITO], "domanda": elenco.DOMANDA,
            "risposta": gold, "opzioni": [], "membro": f"{scena}.png", "sha256": r["sha256"], "dimensioni": r["dimensioni"]}


def elenco_lettere(records: list[dict], rows_by_scene: dict[str, dict], pngs: dict[str, bytes], draw=None) -> tuple[list[dict], dict, list[dict]]:
    """Righe dell'elenco sulle coppie con le lettere intere e idonee; (righe, statistiche, verifiche per scena)."""
    rows, why, checks = [], Counter(), []
    for p in sorted(records, key=lambda p: p["coppia"]):
        got = []
        for v in p["varianti"]:
            res, reason = verifica_scena(v["spec"], pngs[v["scena"]], draw)
            if res is None:
                why[reason] += 1
                break
            got.append((v, res))
        if len(got) != 2:
            continue
        if got[0][1]["gold"] == got[1][1]["gold"]:
            why["stessa sequenza nelle due varianti"] += 1
            continue
        for v, res in got:
            rows.append(riga_elenco(rows_by_scene[v["scena"]], "elenco-lettere-1", res["gold"], f"{p['coppia']}-elenco",
                                    v["variante"]))
            checks.append({"scena": v["scena"], "coppia": p["coppia"], **res})
    stats = {"coppie_esaminate": len(records), "coppie_idonee_verificate": len(rows) // 2, "immagini": len(rows),
             "coppie_scartate_per_motivo": dict(why),
             "per_compito_lettere": dict(Counter(p["compito"] for p in records
                                                 if f"{p['coppia']}-elenco" in {r['coppia'] for r in rows}))}
    return rows, stats, checks


def elenco_ampio(scenes: list[dict], pngs: dict[str, bytes], quota: int, draw=None) -> tuple[list[dict], dict, list[dict]]:
    """Righe dell'elenco su scene coord del mix ampio in ordine di sha256(SEME_ELENCO/scena), fino alla quota."""
    coord = sorted((s for s in scenes if s["famiglia"] == "coord"), key=lambda s: fc.sha(f"{SEME_ELENCO}/{s['scena']}".encode()))
    rows, why, checks, examined = [], Counter(), [], 0
    for s in coord:
        if len(rows) >= quota:
            break
        examined += 1
        spec = spec_da_chiave(s["scena"])
        if spec is None:
            why["chiave non di una scena coord"] += 1
            continue
        res, reason = verifica_scena(spec, pngs[s["scena"]], draw)
        if res is None:
            why[reason] += 1
            continue
        rows.append(riga_elenco(s, "elenco-ampio-1", res["gold"], None, None))
        checks.append({"scena": s["scena"], **res})
    stats = {"scene_coord_nel_mix": len(coord), "esaminate": examined, "accettate": len(rows), "quota": quota,
             "scartate_per_motivo": dict(why)}
    return rows, stats, checks


def idonee_sulle_specifiche(scenes: list[dict]) -> tuple[dict, set[str]]:
    """(idonee sulle specifiche ricostruite dalle chiavi fra tutte le scene coord del mix ampio, per numero di punti;
    istanze di quelle scene)."""
    tot, ok, inst = Counter(), Counter(), set()
    for s in scenes:
        if s["famiglia"] != "coord":
            continue
        spec = spec_da_chiave(s["scena"])
        if spec is None:
            tot["chiave non coord"] += 1
            continue
        inst.add(pilota1.instance_digest(spec))
        n = str(len(spec["points"]))
        tot[n] += 1
        ok[n] += elenco.idonea(spec)
    return ({"per_punti": {n: {"idonee": ok[n], "di": tot[n]} for n in sorted(tot)},
             "idonee": sum(ok.values()), "di": sum(v for k, v in tot.items() if k != "chiave non coord")}, inst)


# ---------------------------------------------------------------- sviluppo dell'elenco

def sviluppo_elenco(let_records: list[dict], let_key: list[dict], let_imgs: dict[str, bytes], f1_key: list[dict],
                    f1_imgs: dict[str, bytes], n_ampio: int, train_inst: set[str], draw=None) -> tuple[list[dict], dict]:
    """Voci per cieco.blind (con i campi extra della chiave) e statistiche. Una scena o coppia con l'istanza (R e
    coordinate, senza lettere) di una scena di training (`train_inst`) si esclude: geometrie assenti dal training."""
    by_scene = {k["scena"]: k for k in let_key}
    items, why_l, why_f = [], Counter(), Counter()
    for p in sorted(let_records, key=lambda p: p["coppia"]):
        got = []
        if p["istanza_sha256"] in train_inst:
            why_l["istanza presente nel training"] += 1
            continue
        for v in p["varianti"]:
            k = by_scene[v["scena"]]
            res, reason = verifica_scena(v["spec"], let_imgs[k["immagine"]], draw)
            if res is None:
                why_l[reason] += 1
                break
            got.append((v, k, res))
        if len(got) != 2 or got[0][2]["gold"] == got[1][2]["gold"]:
            continue
        for v, k, res in got:
            items.append({"scena": f"{v['scena']}-elenco", "coppia": f"{p['coppia']}-elenco", "compito": elenco.COMPITO,
                          "variante": v["variante"], "risposta": res["gold"], "domanda": elenco.DOMANDA,
                          "sorgente": f"lettere-sviluppo:{k['immagine']}", "sha256": k["sha256"], "_png": let_imgs[k["immagine"]],
                          "_extra": {"origine": "lettere-sviluppo", "coppia_lettere": p["coppia"], "compito_lettere": p["compito"],
                                     "punti": res["punti"], "istanza_sha256": res["istanza_sha256"],
                                     "confronto": res["confronto"], "scarto_min_unita": res["pixel"]["scarto_min_unita"]}})
    n_let = len(items)
    coord = sorted((k for k in f1_key if k["compito"].startswith("coord/")),
                   key=lambda k: fc.sha(f"{SEME_ELENCO_SVILUPPO}/{k['scena']}".encode()))
    taken, examined = 0, 0
    for k in coord:
        if taken >= n_ampio:
            break
        examined += 1
        spec = spec_da_chiave(k["scena"])
        if spec is None:
            why_f["chiave non di una scena coord"] += 1
            continue
        if pilota1.instance_digest(spec) in train_inst:
            why_f["istanza presente nel training"] += 1
            continue
        res, reason = verifica_scena(spec, f1_imgs[k["immagine"]], draw)
        if res is None:
            why_f[reason] += 1
            continue
        taken += 1
        items.append({"scena": f"{k['scena']}-elenco", "coppia": f"{k['scena']}-elenco", "compito": elenco.COMPITO,
                      "variante": "a", "risposta": res["gold"], "domanda": elenco.DOMANDA,
                      "sorgente": f"f1-sviluppo:{k['immagine']}", "sha256": k["sha256"], "_png": f1_imgs[k["immagine"]],
                      "_extra": {"origine": "f1-sviluppo", "coppia_lettere": None, "compito_lettere": None,
                                 "punti": res["punti"], "istanza_sha256": res["istanza_sha256"],
                                 "confronto": res["confronto"], "scarto_min_unita": res["pixel"]["scarto_min_unita"]}})
    stats = {"lettere_sviluppo": {"coppie_esaminate": len(let_records), "coppie_idonee_verificate": n_let // 2,
                                  "immagini": n_let, "scartate_per_motivo": dict(why_l)},
             "f1_sviluppo": {"scene_coord": len(coord), "esaminate": examined, "accettate": taken, "richieste": n_ampio,
                             "scartate_per_motivo": dict(why_f)},
             "immagini": len(items), "punti": dict(sorted(Counter(str(it["_extra"]["punti"]) for it in items).items()))}
    return items, stats


def pacchetto_elenco(items: list[dict], out: Path, keydir: Path) -> tuple[dict, list[str]]:
    seed = secrets.randbits(64)
    visible, key = cieco.blind([{k: v for k, v in it.items() if not k.startswith("_")} for it in items], seed, min_gap=1)
    by_scene = {it["scena"]: it for it in items}
    root, kroot = out / "valutazione" / "elenco-sviluppo", keydir / "elenco-sviluppo"
    root.mkdir(parents=True)
    kroot.mkdir(parents=True)
    cieco.write_model_inputs(root, visible)
    with tarfile.open(root / "immagini.tar", "w") as tar:
        for k in key:
            fc.tar_add(tar, k["immagine"], by_scene[k["scena"]]["_png"])
    with open(kroot / "chiave.jsonl", "x", encoding="utf-8") as fh:
        for k in key:
            fh.write(json.dumps({**k, "opzioni": [], **by_scene[k["scena"]]["_extra"]}, ensure_ascii=False) + "\n")
    provenance.write_new_json(kroot / "seme.json", {"pacchetto": "elenco-sviluppo", "seme": seed, "min_gap": 1,
                                                    "regola": "limite_vl.cieco.blind"})
    problems = []
    vis = leggi(root / "ingressi.jsonl")
    text = (root / "ingressi.jsonl").read_text(encoding="utf-8")
    hidden = {it["scena"] for it in items} | {it["coppia"] for it in items} | {it["_extra"]["coppia_lettere"] for it in items
                                                                              if it["_extra"]["coppia_lettere"]}
    if any(set(v) != set(cieco.VISIBLE_FIELDS) for v in vis) or any(s in text for s in hidden) \
            or any(w in text.lower() for w in cieco.FORBIDDEN_WORDS):
        problems.append("elenco-sviluppo: campi o identificativi della chiave negli ingressi")
    with tarfile.open(root / "immagini.tar") as tar:
        members = {m.name: tar.extractfile(m).read() for m in tar.getmembers()}
    for v, k in zip(vis, key):
        data = members.get(v["immagine"])
        if data is None or fc.sha(data) != k["sha256"] or set(cieco.png_chunks(data)) & cieco.TEXT_CHUNKS:
            problems.append(f"elenco-sviluppo: immagine {v['id']} diversa o con metadati")
            break
    pairs = Counter(k["coppia"] for k in key)
    from_let = {it["coppia"] for it in items if it["_extra"]["origine"] == "lettere-sviluppo"}
    if any(pairs[c] != 2 for c in from_let) or any(pairs[it["coppia"]] != 1 for it in items if it["coppia"] not in from_let):
        problems.append("elenco-sviluppo: coppie delle lettere senza entrambe le varianti")
    if kroot.resolve().is_relative_to(out.resolve()):
        problems.append("elenco-sviluppo: chiave dentro la cartella degli ingressi")
    return {"immagini": len(key), "per_origine": dict(Counter(by_scene[k["scena"]]["_extra"]["origine"] for k in key)),
            "controlli": problems or "superati"}, problems


def copia_lettere_sviluppo(cont: Path, cont_key: Path, out: Path, keydir: Path) -> tuple[dict, list[str]]:
    names = list(f1_dati.file_pacchetto("lettere-sviluppo"))
    src = f1_dati.verifica_file(cont, names)
    problems, keys = [], {}
    for n in names:
        (out / n).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cont / n, out / n)
        if provenance.sha256_file(out / n) != src["file"][n]:
            problems.append(f"copia di {n} diversa")
    for f in FILE_LETTERE_SVILUPPO:
        d = keydir / "lettere-sviluppo" / f
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cont_key / "lettere-sviluppo" / f, d)
        keys[f] = provenance.sha256_file(d)
        if keys[f] != provenance.sha256_file(cont_key / "lettere-sviluppo" / f):
            problems.append(f"copia della chiave lettere-sviluppo/{f} diversa")
    return {"sorgente": src, "chiavi": keys}, problems


# ---------------------------------------------------------------- mix

def righe_ampie_tutte(f1: Path) -> tuple[list[dict], dict[str, bytes], dict]:
    scenes, counts = f1_dati.scene_selezione(f1 / "selezione.jsonl")
    pngs = dati.carica_png(f1 / "png/addestramento.tar", scenes)
    rows = [{"scena": s["scena"], "origine": "f1-proiettore-1", "coppia": None, "variante": None, "famiglia": s["famiglia"],
             "compito": s["compito"], "capacita": s["capacita"], "domanda": s["domanda"], "risposta": s["risposta"],
             "opzioni": list(s["opzioni"]), "membro": s["membro"], "sha256": s["sha256"], "dimensioni": s["dimensioni"]}
            for s in scenes]
    return rows, pngs, counts


def controlli_mix(rows: list[dict], pngs: dict[str, bytes]) -> dict:
    by_origin = Counter(r["origine"] for r in rows)
    base_sha = {r["sha256"] for r in rows if r["compito"] != elenco.COMPITO}
    origin_sha = {o: {r["sha256"] for r in rows if r["origine"] == o} for o in ("f1-proiettore-1", "lettere-1")}
    el = [r for r in rows if r["compito"] == elenco.COMPITO]
    return {
        "esposizioni_per_origine": all(by_origin.get(o) == n for o, n in ATTESI.items())
                                   and sum(by_origin.get(o, 0) for o in ORIGINI_ELENCO) == QUOTA_ELENCO,
        "scene_distinte": len({r["scena"] for r in rows}) == len(rows),
        "membri_distinti": len({r["membro"] for r in rows}) == len(rows),
        "immagine_e_domanda_distinte": len({(r["sha256"], r["domanda"]) for r in rows}) == len(rows),
        "immagini_originali_distinte": len(base_sha) == sum(r["compito"] != elenco.COMPITO for r in rows),
        "elenco_su_immagini_del_mix": all(r["sha256"] in origin_sha["lettere-1" if r["origine"] == "elenco-lettere-1"
                                                                    else "f1-proiettore-1"] for r in el),
        "elenco_domanda_e_gold": all(r["domanda"] == elenco.DOMANDA and elenco.atteso(r["risposta"]) for r in el),
        "png_uguali_agli_sha256": all(fc.sha(pngs[r["scena"]]) == r["sha256"] for r in rows),
        "coppie_complete": all(n == 2 for n in Counter(r["coppia"] for r in rows if r["coppia"]).values()),
        "compiti_ampi": len({r["compito"] for r in rows if r["origine"] == "f1-proiettore-1"}) == 31,
    }


def composizione_lotti(batches: list[list[str]], origin_of: dict[str, str]) -> dict:
    origins = sorted(set(origin_of.values()))
    per = {o: [sum(origin_of[s] == o for s in b) for b in batches] for o in origins}
    return {"passi": len(batches), "esempi_per_passo": sorted(set(len(b) for b in batches)),
            "ultimo_passo": len(batches[-1]),
            "per_origine": {o: {"media": round(sum(v) / len(v), 3), "min": min(v), "max": max(v)} for o, v in per.items()}}


def cmd_prepara(args) -> int:
    t0 = time.time()
    provenance.refuse_existing(args.out, args.chiave)
    if args.chiave.resolve().is_relative_to(args.out.resolve()):
        sys.exit("--chiave deve stare fuori da --out")
    problems: list[str] = []
    log = lambda s: print(f"[{time.time() - t0:.0f} s] {s}", flush=True)  # noqa: E731
    ingressi = {"insiemi": fc.verifica_manifest_file(args.insiemi, ["coppie.jsonl", "png/addestramento.tar"]),
                "f1": f1_dati.verifica_file(args.f1, ["selezione.jsonl", "png/addestramento.tar",
                                                      *f1_dati.file_pacchetto("f1-sviluppo")]),
                "continuazione": f1_dati.verifica_file(args.continuazione, ["lettere-addestramento.jsonl",
                                                                            "png/addestramento.tar",
                                                                            *f1_dati.file_pacchetto("lettere-sviluppo")]),
                "chiave_pilota_sviluppo_sha256": provenance.sha256_file(args.chiave_pilota / "sviluppo" / "chiave.jsonl"),
                "chiave_f1_sviluppo_sha256": provenance.sha256_file(args.f1_chiave / "f1-sviluppo" / "chiave.jsonl"),
                "chiavi_lettere_sviluppo_sha256": {f: provenance.sha256_file(args.continuazione_chiave / "lettere-sviluppo" / f)
                                                   for f in FILE_LETTERE_SVILUPPO}}
    # righe con le domande originali
    rows_f, pngs_f, counts_f = righe_ampie_tutte(args.f1)
    rows_p, pngs_p, counts_p = fc.righe_pilota(args.insiemi)
    let_records = leggi(args.continuazione / "lettere-addestramento.jsonl")
    if len(let_records) != 600 or any(p["insieme"] != "addestramento" for p in let_records):
        problems.append("lettere-addestramento.jsonl: attese 600 coppie di addestramento")
    rows_l = fc.righe_lettere(let_records)
    pngs_l = dati.carica_png(args.continuazione / "png/addestramento.tar", rows_l)
    log(f"righe: ampio {len(rows_f)}, pilota {len(rows_p)}, lettere {len(rows_l)}")
    # elenco
    el_l, st_l, ck_l = elenco_lettere(let_records, {r["scena"]: r for r in rows_l}, pngs_l)
    el_a, st_a, ck_a = elenco_ampio(rows_f, pngs_f, QUOTA_ELENCO - len(el_l))
    if len(el_l) + len(el_a) != QUOTA_ELENCO:
        problems.append(f"elenco: {len(el_l) + len(el_a)} esempi invece di {QUOTA_ELENCO}")
    spec_stats, inst_ampio = idonee_sulle_specifiche(rows_f)
    ins_inst, ins_png = fc.impronte_insiemi(args.insiemi)
    train_inst = inst_ampio | {p["istanza_sha256"] for p in let_records} | ins_inst.get("addestramento", set())
    log(f"elenco: lettere {len(el_l)} ({st_l['coppie_idonee_verificate']} coppie), ampio {len(el_a)} su "
        f"{st_a['esaminate']} esaminate; scarti {st_l['coppie_scartate_per_motivo']} {st_a['scartate_per_motivo']}")
    # sviluppo dell'elenco
    let_dev = leggi(args.continuazione_chiave / "lettere-sviluppo" / "coppie.jsonl")
    let_dev_key = leggi(args.continuazione_chiave / "lettere-sviluppo" / "chiave.jsonl")
    let_dev_imgs = dati.immagini_tar(args.continuazione / "valutazione/lettere-sviluppo/immagini.tar",
                                     {k["immagine"] for k in let_dev_key})
    f1_dev_key = leggi(args.f1_chiave / "f1-sviluppo" / "chiave.jsonl")
    f1_dev_imgs = dati.immagini_tar(args.f1 / "valutazione/f1-sviluppo/immagini.tar",
                                    {k["immagine"] for k in f1_dev_key if k["compito"].startswith("coord/")})
    dev_items, dev_stats = sviluppo_elenco(let_dev, let_dev_key, let_dev_imgs, f1_dev_key, f1_dev_imgs, SVILUPPO_AMPIO,
                                           train_inst)
    log(f"sviluppo dell'elenco: {dev_stats['immagini']} immagini, {dev_stats['lettere_sviluppo']['coppie_idonee_verificate']} "
        f"coppie delle lettere, {dev_stats['f1_sviluppo']['accettate']} scene v4")
    # mix
    rows = sorted(rows_f + rows_p + rows_l + el_l + el_a, key=lambda r: r["scena"])
    by_sha = {**{r["sha256"]: pngs_f[r["scena"]] for r in rows_f}, **{r["sha256"]: pngs_p[r["scena"]] for r in rows_p},
              **{r["sha256"]: pngs_l[r["scena"]] for r in rows_l}}
    all_png = {r["scena"]: by_sha[r["sha256"]] for r in rows}
    mix_checks = controlli_mix(rows, all_png)
    if not all(mix_checks.values()):
        problems.append(f"mix: {mix_checks}")
    # separazione
    train_png = {r["sha256"] for r in rows}
    dev_png = {it["sha256"] for it in dev_items}
    sep = {"mix ∩ sviluppo del pilota": len(train_png & ins_png.get("sviluppo", set())),
           "mix ∩ riservato del pilota": len(train_png & ins_png.get("riservato", set())),
           "mix ∩ sviluppo delle lettere": len(train_png & {k["sha256"] for k in let_dev_key}),
           "mix ∩ sviluppo F1 (v4 dev)": len(train_png & {k["sha256"] for k in f1_dev_key}),
           "mix ∩ sviluppo dell'elenco": len(train_png & dev_png),
           "istanze delle scene di training (coord del mix, lettere, pilota) ∩ sviluppo dell'elenco": len(
               train_inst & {it["_extra"]["istanza_sha256"] for it in dev_items})}
    if any(sep.values()):
        problems.append(f"separazione: {sep}")
    # ordine
    flusso = dati.ordine(rows, ORDINE["seme"], ORDINE["epoche"])
    batches = dati.lotti(flusso, ORDINE["esempi_per_passo"])
    want_steps = -(-len(rows) // ORDINE["esempi_per_passo"])
    if len(batches) != want_steps or any(len(b) != 16 for b in batches[:-1]):
        problems.append(f"lotti: {len(batches)} passi invece di {want_steps}")
    origin_of = {r["scena"]: r["origine"] for r in rows}
    # uscite
    args.out.mkdir(parents=True)
    args.chiave.mkdir(parents=True)
    (args.out / "png").mkdir()
    with open(args.out / "selezione.jsonl", "x", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({k: r[k] for k in f1_dati.CAMPI_SELEZIONE_2}, ensure_ascii=False) + "\n")
    with tarfile.open(args.out / "png" / "addestramento.tar", "w") as tar:
        for r in rows:
            fc.tar_add(tar, r["membro"], all_png[r["scena"]])
    with open(args.out / "elenco-verifiche.jsonl", "x", encoding="utf-8") as fh:
        for c in ck_l + ck_a:
            fh.write(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n")
    packs, pp = {}, []
    packs["elenco-sviluppo"], p1 = pacchetto_elenco(dev_items, args.out, args.chiave)
    packs["copie_f1"], p2 = fc.copia_pacchetti_f1(args.f1, args.f1_chiave, args.out, args.chiave)
    packs["lettere-sviluppo"], p3 = copia_lettere_sviluppo(args.continuazione, args.continuazione_chiave, args.out, args.chiave)
    problems += p1 + p2 + p3
    reread, reread_counts = f1_dati.scene_selezione(args.out / "selezione.jsonl")
    ordine = {**ORDINE, "passi": len(batches), "esempi": len(rows),
              "sha256_flusso": f1_dati.flusso_sha256(reread, ORDINE["seme"], ORDINE["epoche"]),
              "sha256_flusso_alla_preparazione": dati.sha256_bytes("\n".join(flusso).encode()),
              "composizione_lotti": composizione_lotti(batches, origin_of)}
    if ordine["sha256_flusso"] != ordine["sha256_flusso_alla_preparazione"]:
        problems.append("ordine della selezione riletta diverso da quello della preparazione")
    checks_all = ck_l + ck_a
    el_rows = el_l + el_a
    counts = {"esposizioni": len(rows), "passi": len(batches), "per_origine": dict(sorted(Counter(origin_of.values()).items())),
              "immagini_distinte": len(train_png), "immagini_viste_due_volte": len(el_rows),
              "per_compito": dict(sorted(Counter(r["compito"] for r in rows).items())),
              "per_capacita": dict(sorted(Counter(r["capacita"] for r in rows).items())),
              "quote": {o: round(n / len(rows), 4) for o, n in sorted(Counter(origin_of.values()).items())},
              "elenco": {"lettere": st_l, "ampio": st_a, "idonee_sulle_specifiche_del_mix_ampio": spec_stats,
                         "punti": dict(sorted(Counter(str(c["punti"]) for c in checks_all).items())),
                         "confronto_col_disegno": dict(Counter(c["confronto"] for c in checks_all)),
                         "scarto_min_unita": {"min": min(c["pixel"]["scarto_min_unita"] for c in checks_all)},
                         "lettere_nei_gold": dict(sorted(Counter(x for r in el_rows for x in elenco.atteso(r["risposta"])).items())),
                         "prima_lettera_del_gold": dict(sorted(Counter(elenco.atteso(r["risposta"])[0] for r in el_rows).items()))},
              "ampio": counts_f, "pilota": counts_p, "selezione_riletta": reread_counts}
    files = sorted(p for p in args.out.rglob("*") if p.is_file())
    key_files = sorted(p for p in args.chiave.rglob("*") if p.is_file())
    code = ("scripts/f1_zero.py", "scripts/f1_continuazione.py", "src/limite_vl/elenco.py", "src/limite_vl/f1_dati.py",
            "src/limite_vl/f1_mix.py", "src/limite_vl/f1_correttore.py", "src/limite_vl/pilota1.py", "src/limite_vl/synth.py",
            "src/limite_vl/cieco.py", "scripts/pilota1_sviluppo.py")
    manifest = {
        "nome": args.out.name, "job_id": os.environ.get("SLURM_JOB_ID"),
        "scopo": "mix del confronto F1 da zero (AdamW contro NorMuon), una epoca a batch 16, e sviluppo dell'elenco",
        "decisione": "Davide, 2026-12-02: piano della scheda §13.2 (7d0fc4a) con coppie intere idonee per l'elenco, quota "
                     "completata con scene idonee del mix ampio, lettere riconosciute e sequenza esatta misurate",
        "codice": {**provenance.code_identity(ROOT), "sha256": {n: provenance.sha256_file(ROOT / n) for n in code}},
        "ingressi": ingressi, "ambiente": base.environment(),
        "elenco": {"domanda": elenco.DOMANDA, "compito": elenco.COMPITO, "min_scarto_x": elenco.MIN_SCARTO_X,
                   "tolleranza_pixel": elenco.TOLLERANZA_PIXEL, "seme": SEME_ELENCO, "quota": QUOTA_ELENCO,
                   "sviluppo": {**dev_stats, "seme": SEME_ELENCO_SVILUPPO}},
        "mix": {"conteggi": counts, "controlli": mix_checks, "separazione": sep},
        "ordine": ordine, "pacchetti": packs,
        "file": [{"file": str(p.relative_to(args.out)), "sha256": provenance.sha256_file(p), "byte": p.stat().st_size}
                 for p in files],
        "file_chiave": [{"file": str(p.relative_to(args.chiave)), "sha256": provenance.sha256_file(p)} for p in key_files],
        "esito": "conforme" if not problems else "non conforme", "problemi": problems[:50],
        "durata_s": round(time.time() - t0, 1)}
    provenance.write_new_json(args.out / "manifest.json", manifest)
    print(json.dumps({"conteggi": {k: counts[k] for k in ("esposizioni", "passi", "per_origine", "immagini_distinte")},
                      "elenco": counts["elenco"], "sviluppo": dev_stats, "separazione": sep}, ensure_ascii=False), flush=True)
    print(f"ESITO: {manifest['esito']}; problemi {problems[:5] or 'nessuno'} ({manifest['durata_s']} s) -> {args.out}", flush=True)
    return 0 if not problems else 1


# ---------------------------------------------------------------- pesi iniziali

def cmd_inizializza(args) -> int:
    import hashlib

    import torch

    import pilota1_addestramento as trainer
    from limite_vl.modeling import ADAPTER_CONFIG, ADAPTER_WEIGHTS, VISION_END_ID, VISION_START_ID

    t0 = time.time()
    provenance.refuse_existing(args.out)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    model, _, info = trainer.modello_reale(cfg, torch.device("cpu"))
    model.save_adapter(str(args.out))
    path = args.out / ADAPTER_WEIGHTS
    model.set_trainable("f1")
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    imp_model = trainer.impronta_sintetica({n: hashlib.sha256(p.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
                                                              .numpy().tobytes()).hexdigest() for n, p in trainable})
    imp_file = trainer.impronta_file_adapter(path)
    rows = model.language_model.get_input_embeddings().weight.detach()[[VISION_START_ID, VISION_END_ID]].float()
    delim_ok = bool(torch.equal(model.vision_token_embeds.detach().float(), rows))
    for f in (path, args.out / ADAPTER_CONFIG):
        os.chmod(f, 0o444)
    res = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT),
           "config": {"file": str(args.config), "sha256": provenance.sha256_file(args.config),
                      **{k: cfg[k] for k in ("seme", "encoder", "vision_precision", "projector_input_norm")}},
           "modello": info, "adapter_sha256": provenance.sha256_file(path), "vl_config_sha256": provenance.sha256_file(args.out / ADAPTER_CONFIG),
           "impronta_tensori": imp_file, "impronta_modello": imp_model,
           "tensori": [{"nome": n, "forma": list(p.shape), "dtype": str(p.dtype), "norma_fro": float(p.detach().float().norm())}
                       for n, p in trainable],
           "controlli": {"impronta_file_uguale_al_modello": imp_file == imp_model, "delimitatori_uguali_alle_righe_di_violetto": delim_ok,
                         "tensori_attesi": sorted(n for n, _ in trainable) == sorted(
                             ["projector.fc1.weight", "projector.fc1.bias", "projector.fc2.weight", "projector.fc2.bias",
                              "vision_token_embeds"])},
           "durata_s": round(time.time() - t0, 1)}
    res["esito"] = "conforme" if all(res["controlli"].values()) else "non conforme"
    provenance.write_new_json(args.out.parent / f"{args.out.name}.json", res)
    print(json.dumps({k: res[k] for k in ("adapter_sha256", "impronta_tensori", "tensori", "controlli")}, ensure_ascii=False))
    print(f"ESITO: {res['esito']} ({res['durata_s']} s) -> {args.out}", flush=True)
    return 0 if res["esito"] == "conforme" else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepara")
    a.add_argument("--insiemi", type=Path, required=True, help="insiemi del pilota (job 31880)")
    a.add_argument("--chiave-pilota", type=Path, required=True, help="chiavi degli insiemi (si registra solo lo sviluppo)")
    a.add_argument("--f1", type=Path, required=True, help="dati del primo run F1 (job 31948)")
    a.add_argument("--f1-chiave", type=Path, required=True)
    a.add_argument("--continuazione", type=Path, required=True, help="dati della continuazione (job 31978)")
    a.add_argument("--continuazione-chiave", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--chiave", type=Path, required=True)
    a.add_argument("--senza-slurm", action="store_true", help="solo per i test")
    i = sub.add_parser("inizializza")
    i.add_argument("--config", type=Path, required=True, help="config con seme, encoder, precisione e norm del proiettore")
    i.add_argument("--out", type=Path, required=True)
    i.add_argument("--senza-slurm", action="store_true", help="solo per i test")
    args = ap.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID") and not args.senza_slurm:
        sys.exit("f1_zero.py va eseguito in un job SLURM")
    return cmd_prepara(args) if args.cmd == "prepara" else cmd_inizializza(args)


if __name__ == "__main__":
    sys.exit(main())
