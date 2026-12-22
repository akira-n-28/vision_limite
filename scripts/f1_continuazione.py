#!/usr/bin/env python3
"""Preparazione CPU della continuazione F1 (docs/SCHEDA_PILOTA_1.md §12; decisione di Davide del 2026-12-01): coppie con
le lettere scambiate e mix dei due run da 500 passi (AdamW e NorMuon), con un solo manifest e lo stesso ordine.

`prepara --insiemi D --chiave-pilota K --f1 F1 --f1-chiave F1K --out C --chiave CK`

1. **Coppie con le lettere scambiate** (limite_vl.lettere): prima 90 di sviluppo (30 per compito), poi 600 di
   addestramento (200 per compito: quadrant, pair_lr, pair_ud), col generatore v4 e chiavi lettere1-<insieme>-<compito>-.
   - Separazione per geometria con pilota1.instance_digest, uguale nelle due varianti per costruzione: un solo insieme
     di istanze usate per tutti gli insiemi e i compiti; escluse le istanze del corpus v4 (ricostruite dalle chiavi),
     del dev di synth-v4-candidato-3, delle 30 coppie del job 31850 e di tutti gli insiemi del job 31880. Del job
     31880 si leggono solo insieme, sha256 delle istanze e dei PNG: le domande e le risposte del riservato non si
     aprono.
   - Controlli per coppia: variante a riprodotta dalla chiave, PNG uguale a un secondo disegno, checker sul layout per
     entrambe le varianti, risposta dai centri in pixel dei marcatori e legame di ogni lettera col proprio marcatore
     (lettere.da_pixel), contratto (lettere.contratto), gold letto dal correttore F1 e risposta dell'altra variante
     giudicata errata.
   - Bilanciamento: le celle di lettere.CELLS a rotazione (12 transizioni per quadrant, risposta della variante a per
     pair_lr e pair_ud).
2. **Mix** (8.000 esposizioni, 500 passi da 16, una epoca): 3.600 immagini delle 1.800 coppie di addestramento del job
   31880, 1.200 delle 600 coppie nuove, 3.200 esempi distinti della selezione F1 (job 31948), allocati ai 31 compiti in
   proporzione alla selezione (resti maggiori) e scelti in ordine di sha256("f1-continuazione-1/ampio/" + scena).
3. **Uscite** in C (cartella nuova): selezione.jsonl (formato 2 di limite_vl.f1_dati), png/addestramento.tar,
   lettere-addestramento.jsonl (coppie di addestramento con specifiche e controlli), valutazione/lettere-sviluppo/ (ID
   opachi, limite_vl.cieco), copie byte per byte dei pacchetti F1 (f1-addestramento-campione, f1-sviluppo,
   f1-sviluppo-campione, pilota-sviluppo-scambiate), manifest.json con l'ordine dei lotti (seme 0, una epoca, 16 esempi
   per passo), conteggi, controlli e sha256. Le chiavi in CK (cartella nuova): lettere-sviluppo/ (chiave e coppie
   complete) e le copie delle chiavi F1.

Esce con 1 se un controllo bloccante fallisce. Solo in un job CPU (slurm/f1_mix_cpu.sbatch continuazione-1).
"""
from __future__ import annotations

import argparse
import hashlib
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
import pilota1_insiemi as insiemi_job  # noqa: E402  (esclusioni del job 31880)
import pilota1_sviluppo as base  # noqa: E402  (disegno, misure, corpus, ambiente del job 31850)
from limite_vl import cieco, f1_correttore, f1_dati, f1_mix, lettere, pilota1, provenance, synth, synth_check  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402

SPLITS = ("sviluppo", "addestramento")  # ordine di generazione: prima la valutazione
TAG = {"sviluppo": "sviluppo", "addestramento": "addestramento"}
BASE = "lettere1"
TAR_MTIME = 1764460800
SEME_AMPIO = "f1-continuazione-1/ampio"
PACCHETTI_F1_COPIATI = ("f1-addestramento-campione", "f1-sviluppo", "f1-sviluppo-campione", "pilota-sviluppo-scambiate")
FILE_PACCHETTI_F1 = tuple(f for p in PACCHETTI_F1_COPIATI for f in f1_dati.file_pacchetto(p))
ORDINE = {"seme": 0, "epoche": 1, "esempi_per_passo": 16}
ATTESI = {"pilota1-31880": 3600, "lettere-1": 1200, "f1-proiettore-1": 3200}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------- esclusioni

def impronte_insiemi(insiemi: Path) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """(istanze per insieme, PNG per insieme) del job 31880, dai soli campi insieme, varianti[*].istanza_sha256 e
    varianti[*].png.sha256."""
    inst: dict[str, set[str]] = defaultdict(set)
    pngs: dict[str, set[str]] = defaultdict(set)
    with open(insiemi / "coppie.jsonl", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            for v in row["varianti"]:
                inst[row["insieme"]].add(v["istanza_sha256"])
                pngs[row["insieme"]].add(v["png"]["sha256"])
    return dict(inst), dict(pngs)


def verifica_insiemi(insiemi: Path, chiave: Path) -> dict:
    """Gli insiemi del pilota richiedono gli sha256 registrati, senza vincoli sull'esito."""
    man = f1_dati.leggi_manifest(insiemi)
    f1_dati.sha256_registrati(chiave, man, ["sviluppo/chiave.jsonl"], "del pilota", campo="file_chiave")
    files = f1_dati.sha256_registrati(insiemi, man, ["coppie.jsonl", "png/addestramento.tar"], "degli insiemi")
    return {"manifest_sha256": man[1], "job": man[0].get("job_id"), "file": files}


def verifica_proiettore(f1: Path, chiave: Path) -> dict:
    """Verifica insieme la selezione e tutti i pacchetti da copiare, prima di preparare il nuovo corpus."""
    f1_dati.verifica_chiavi(f1, chiave, PACCHETTI_F1_COPIATI, proiettore=True)
    return f1_dati.verifica_file(f1, ["selezione.jsonl", "png/addestramento.tar", *FILE_PACCHETTI_F1])


# ---------------------------------------------------------------- coppie con le lettere

def verifica_coppia(task: str, key: str, cand: dict, version: int) -> tuple[dict | None, str]:
    a, b = cand["a"], cand["b"]
    again = synth.make_spec(key, "coord", version)
    again["line"] = None
    if again != a:
        return None, "variante a non riprodotta dalla chiave"
    if pilota1.instance_digest(a) != pilota1.instance_digest(b):
        return None, "istanza diversa fra a e b"
    L, M = cand["lettere"]
    out = {}
    for name, spec, answer in (("a", a, cand["answer_a"]), ("b", b, cand["answer_b"])):
        qa = {"type": task, "q": cand["q"], "answer": answer}
        png, layout, fonts, _ = base.draw(spec)
        if base.draw(spec)[0] != png:
            return None, "PNG non riprodotto da un secondo disegno"
        sample = synth_check.check_sample({"spec": spec, "pair": qa}, layout)
        if not sample["verified"]:
            q = sample["questions"][0]
            kinds = sorted({v["kind"] for v in sample["violations"]})
            return None, f"checker: {q['status']}" + (f", violazioni {kinds}" if kinds else "")
        pix = lettere.da_pixel(task, layout, L, M)
        if pix["risposta"] != answer:
            return None, "risposta dai pixel discorde"
        if not pix["ok_legame"]:
            return None, "legame lettera-marcatore ambiguo"
        out[name] = {"spec": spec, "qa": qa, "png": png, "layout": layout, "fonts": fonts, "sample": sample, "pixel": pix}
    problems = lettere.contratto(task, a, b, cand["q"], cand["answer_a"], cand["answer_b"], out["a"]["png"], out["b"]["png"])
    if problems:
        return None, "contratto: " + "; ".join(problems)
    comp, opts = lettere.COMPITO_F1[task], lettere.OPZIONI[task]
    for v, o in (("a", "b"), ("b", "a")):
        mine, other = out[v]["qa"]["answer"], out[o]["qa"]["answer"]
        if f1_correttore.valuta(comp, mine, mine, opts)["esito"] != "corretto":
            return None, "gold non letto dal correttore"
        if f1_correttore.valuta(comp, other, mine, opts)["esito"] != "errato":
            return None, "risposta dell'altra variante non giudicata errata"
    return out, ""


def genera(args, excluded: dict[str, set[str]], log=print) -> tuple[list[dict], dict[str, bytes], dict, set[str]]:
    targets = {"sviluppo": args.coppie_sviluppo, "addestramento": args.coppie_addestramento}
    used: dict[str, str] = {}
    records, pngs, fonts_used = [], {}, set()
    tried, discards, shortfalls = defaultdict(dict), defaultdict(lambda: defaultdict(Counter)), defaultdict(lambda: defaultdict(list))
    for split in SPLITS:
        for task in lettere.TASKS:
            cells, k, t0 = lettere.CELLS[task], 0, time.time()
            exhausted = set()
            for j in range(targets[split]):
                want = cells[j % len(cells)]
                if want in exhausted:
                    shortfalls[split][task].append({"coppia": j, "cella": list(want), "motivo": "cella esaurita"})
                    continue
                found, start = None, k
                while found is None and k - start < args.max_chiavi:
                    key = f"{BASE}-{TAG[split]}-{task}-{k:06d}"
                    k += 1
                    seen = False
                    for cand in lettere.candidates(task, key, args.versione):
                        if cand["cell"] != want:
                            continue
                        seen = True
                        d = pilota1.instance_digest(cand["a"])
                        why = next((f"istanza in {n}" for n, s in excluded.items() if d in s), "")
                        if not why and d in used:
                            why = f"istanza già usata ({used[d].split('/')[0]})"
                        if why:
                            discards[split][task][why] += 1
                            break  # stessa scena: le altre candidate hanno la stessa istanza
                        res, why = verifica_coppia(task, key, cand, args.versione)
                        if res is None:
                            discards[split][task][why] += 1
                            continue
                        found = (key, cand, res, d)
                        break
                    if not seen:
                        discards[split][task]["nessuna candidata nella cella"] += 1
                if found is None:
                    exhausted.add(want)
                    shortfalls[split][task].append({"coppia": j, "cella": list(want),
                                                    "motivo": f"nessuna coppia valida in {args.max_chiavi} chiavi"})
                    continue
                key, cand, res, d = found
                pair_id = f"{BASE}-{TAG[split]}-{task}-{j:04d}"
                rec = {"coppia": pair_id, "insieme": split, "compito": task, "compito_f1": lettere.COMPITO_F1[task],
                       "chiave": key, "cella": list(want), "R": cand["R"], "lettere": cand["lettere"], "punti": cand["punti"],
                       "domanda": cand["q"], "transizione": f"{cand['answer_a']} -> {cand['answer_b']}",
                       "opzioni": lettere.OPZIONI[task], "istanza_sha256": d, "varianti": []}
                for name in "ab":
                    v = res[name]
                    scene = f"{pair_id}-{name}"
                    pngs[scene] = v["png"]
                    primary = sorted({paths[0] for paths in v["fonts"]})
                    fonts_used.update(primary)
                    q = v["sample"]["questions"][0]
                    rec["varianti"].append({
                        "variante": name, "scena": scene, "spec": v["spec"], "domanda": cand["q"], "risposta": v["qa"]["answer"],
                        "png": {"membro": f"{scene}.png", "sha256": sha(v["png"]), "byte": len(v["png"]),
                                "dimensioni": v["layout"]["size"]},
                        "istanza_sha256": d, "checker": {"stato": q["status"], "verificato": v["sample"]["verified"],
                                                         "violazioni": len(v["sample"]["violations"])},
                        "pixel": v["pixel"], "misure_layout": base.layout_facts(v["layout"], v["qa"]),
                        "font_family": v["spec"]["font_family"], "font": primary})
                used[d] = f"{split}/{task}/{pair_id}"
                records.append(rec)
            tried[split][task] = k
            n = sum(1 for p in records if p["insieme"] == split and p["compito"] == task)
            log(f"{split} {task}: {n}/{targets[split]} coppie, {k} chiavi, scarti {dict(discards[split][task])}, "
                f"carenze {len(shortfalls[split][task])} ({time.time() - t0:.0f} s)")
    stats = {"richieste": targets, "chiavi_provate": tried, "scarti": {s: {t: dict(c) for t, c in v.items()} for s, v in discards.items()},
             "carenze": {s: dict(v) for s, v in shortfalls.items()}}
    return records, pngs, stats, fonts_used


def controlli_coppie(records: list[dict]) -> dict:
    bad: dict[str, list[str]] = defaultdict(list)
    for p in records:
        a, b = p["varianti"]
        if not (a["domanda"] == b["domanda"] == p["domanda"]):
            bad["domanda diversa"].append(p["coppia"])
        if a["png"]["sha256"] == b["png"]["sha256"]:
            bad["immagini uguali"].append(p["coppia"])
        if a["risposta"] == b["risposta"]:
            bad["risposte uguali"].append(p["coppia"])
        if not (a["checker"]["verificato"] and b["checker"]["verificato"]):
            bad["checker"].append(p["coppia"])
        if not (a["pixel"]["ok_legame"] and b["pixel"]["ok_legame"]) or a["pixel"]["risposta"] != a["risposta"] \
                or b["pixel"]["risposta"] != b["risposta"]:
            bad["pixel"].append(p["coppia"])
        if lettere.contratto(p["compito"], a["spec"], b["spec"], p["domanda"], a["risposta"], b["risposta"], b"x", b"y"):
            bad["contratto"].append(p["coppia"])
        if not (pilota1.instance_digest(a["spec"]) == pilota1.instance_digest(b["spec"]) == p["istanza_sha256"]):
            bad["istanza"].append(p["coppia"])
    return {"coppie": len(records), "problemi": {k: v[:10] for k, v in bad.items()}, "ok": not bad}


def bilanciamento(records: list[dict]) -> dict:
    out = {}
    for split in SPLITS:
        for task in lettere.TASKS:
            ps = [p for p in records if p["insieme"] == split and p["compito"] == task]
            out[f"{split}/{task}"] = {
                "coppie": len(ps), "celle": dict(sorted(Counter("/".join(p["cella"]) for p in ps).items())),
                "risposte_a": dict(sorted(Counter(p["varianti"][0]["risposta"] for p in ps).items())),
                "risposte_b": dict(sorted(Counter(p["varianti"][1]["risposta"] for p in ps).items())),
                "R": dict(sorted(Counter(str(p["R"]) for p in ps).items())),
                "stili": dict(sorted(Counter(v["font_family"] for p in ps for v in p["varianti"]).items())),
                "lettere_chieste_distinte": len({p["lettere"][0] for p in ps})}
    return out


def regole_banali(records: list[dict]) -> dict:
    """Informativo: accuratezza sullo sviluppo delle lettere di due regole senza immagine apprese dall'addestramento
    delle lettere, per compito. La risposta più frequente per lettera chiesta vede solo il testo: in ogni coppia la
    stessa domanda ha le due risposte, quindi non risolve nessuna coppia. La più frequente per variante (a o b) usa
    un'informazione che il modello non ha (ID opachi, ordine mescolato) e dice solo se l'ordine delle varianti predice
    il gold: con le celle bilanciate resta al livello del caso."""
    out = {}
    for task in lettere.TASKS:
        train = [(p["lettere"][0], v["variante"], v["risposta"]) for p in records if p["insieme"] == "addestramento"
                 and p["compito"] == task for v in p["varianti"]]
        dev = [(p["coppia"], p["lettere"][0], v["variante"], v["risposta"]) for p in records if p["insieme"] == "sviluppo"
               and p["compito"] == task for v in p["varianti"]]
        overall = Counter(r for _, _, r in train).most_common(1)[0][0] if train else None
        by_letter = defaultdict(Counter)
        by_variant = defaultdict(Counter)
        for letter, var, r in train:
            by_letter[letter][r] += 1
            by_variant[var][r] += 1
        res = {}
        for name, rule in (("per_lettera", lambda c, l, v: by_letter[l].most_common(1)[0][0] if by_letter[l] else overall),
                           ("per_variante", lambda c, l, v: by_variant[v].most_common(1)[0][0] if by_variant[v] else overall)):
            ok = [(c, rule(c, l, v) == r) for c, l, v, r in dev]
            pairs = defaultdict(list)
            for c, x in ok:
                pairs[c].append(x)
            res[name] = {"immagini": sum(x for _, x in ok), "di": len(ok), "coppie": sum(all(v) for v in pairs.values()),
                         "coppie_di": len(pairs)}
        out[task] = res
    return out


# ---------------------------------------------------------------- mix

def allocazione(conteggi: Counter, totale: int) -> dict[str, int]:
    """Quote intere proporzionali ai conteggi con il metodo dei resti maggiori (a parità, ordine alfabetico)."""
    n = sum(conteggi.values())
    quote = {t: totale * c / n for t, c in conteggi.items()}
    base_ = {t: math.floor(q) for t, q in quote.items()}
    resto = totale - sum(base_.values())
    for t in sorted(quote, key=lambda t: (-(quote[t] - base_[t]), t))[:resto]:
        base_[t] += 1
    return dict(sorted(base_.items()))


def righe_pilota(insiemi: Path) -> tuple[list[dict], dict[str, bytes], dict]:
    scenes, counts = dati.scene_addestramento(insiemi / "coppie.jsonl")
    pngs = dati.carica_png(insiemi / "png/addestramento.tar", scenes)
    rows = []
    for s in scenes:
        comp = f1_mix.COMPITI_PILOTA[s["compito"]]
        if s["membro"] != f"{s['scena']}.png":
            raise ValueError(f"{s['scena']}: membro {s['membro']}")
        rows.append({"scena": s["scena"], "origine": "pilota1-31880", "coppia": s["coppia"], "variante": s["variante"],
                     "famiglia": pilota1.FAMILY[s["compito"]], "compito": comp, "capacita": f1_mix.CAPACITA_DI[comp],
                     "domanda": s["domanda"], "risposta": s["risposta"], "opzioni": [], "membro": s["membro"],
                     "sha256": s["sha256"], "dimensioni": s["dimensioni"]})
    return rows, pngs, counts


def righe_lettere(records: list[dict]) -> list[dict]:
    rows = []
    for p in records:
        if p["insieme"] != "addestramento":
            continue
        for v in p["varianti"]:
            rows.append({"scena": v["scena"], "origine": "lettere-1", "coppia": p["coppia"], "variante": v["variante"],
                         "famiglia": "coord", "compito": p["compito_f1"], "capacita": f1_mix.CAPACITA_DI[p["compito_f1"]],
                         "domanda": v["domanda"], "risposta": v["risposta"], "opzioni": list(p["opzioni"]),
                         "membro": v["png"]["membro"], "sha256": v["png"]["sha256"], "dimensioni": v["png"]["dimensioni"]})
    return rows


def righe_ampie(f1: Path, totale: int) -> tuple[list[dict], dict[str, bytes], dict]:
    scenes, counts = f1_dati.scene_selezione(f1 / "selezione.jsonl")
    alloc = allocazione(Counter(s["compito"] for s in scenes), totale)
    chosen = []
    for task, n in alloc.items():
        pool = sorted((s for s in scenes if s["compito"] == task), key=lambda s: sha(f"{SEME_AMPIO}/{s['scena']}".encode()))
        chosen += pool[:n]
    pngs = dati.carica_png(f1 / "png/addestramento.tar", chosen)
    rows = [{"scena": s["scena"], "origine": "f1-proiettore-1", "coppia": None, "variante": None, "famiglia": s["famiglia"],
             "compito": s["compito"], "capacita": s["capacita"], "domanda": s["domanda"], "risposta": s["risposta"],
             "opzioni": list(s["opzioni"]), "membro": s["membro"], "sha256": s["sha256"], "dimensioni": s["dimensioni"]}
            for s in chosen]
    return rows, pngs, {"selezione_f1": counts, "allocazione": alloc,
                        "quote_selezione": {t: c / counts["scene"] for t, c in counts["per_compito"].items()}}


def pacchetto_lettere(records: list[dict], pngs: dict[str, bytes], out: Path, keydir: Path) -> dict:
    """valutazione/lettere-sviluppo con ID opachi (cieco.blind, varianti separate da almeno un'altra immagine); chiave e
    coppie complete in keydir/lettere-sviluppo."""
    recs = [p for p in records if p["insieme"] == "sviluppo"]
    items, extra = [], {}
    for p in recs:
        for v in p["varianti"]:
            items.append({"scena": v["scena"], "coppia": p["coppia"], "compito": p["compito_f1"], "variante": v["variante"],
                          "risposta": v["risposta"], "domanda": v["domanda"], "sorgente": f"lettere:{v['png']['membro']}",
                          "sha256": v["png"]["sha256"]})
            extra[v["scena"]] = {"opzioni": list(p["opzioni"]), "compito_lettere": p["compito"], "lettere": p["lettere"],
                                 "cella": p["cella"], "istanza_sha256": p["istanza_sha256"]}
    seed = secrets.randbits(64)
    visible, key = cieco.blind(items, seed, min_gap=1)
    root, kroot = out / "valutazione" / "lettere-sviluppo", keydir / "lettere-sviluppo"
    root.mkdir(parents=True)
    kroot.mkdir(parents=True)
    cieco.write_model_inputs(root, visible)
    with tarfile.open(root / "immagini.tar", "w") as tar:
        for k in key:
            provenance.add_member(tar, k["immagine"], pngs[k["scena"]], mtime=TAR_MTIME)
    with open(kroot / "chiave.jsonl", "x", encoding="utf-8") as fh:
        for k in key:
            fh.write(json.dumps({**k, **extra[k["scena"]]}, ensure_ascii=False) + "\n")
    with open(kroot / "coppie.jsonl", "x", encoding="utf-8") as fh:
        for p in recs:
            fh.write(json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n")
    provenance.write_new_json(kroot / "seme.json", {"pacchetto": "lettere-sviluppo", "seme": seed, "min_gap": 1,
                                                    "regola": "limite_vl.cieco.blind"})
    problems = []
    vis = [json.loads(x) for x in (root / "ingressi.jsonl").read_text(encoding="utf-8").splitlines()]
    text = (root / "ingressi.jsonl").read_text(encoding="utf-8")
    secrets_ = {p["coppia"] for p in recs} | {v["scena"] for p in recs for v in p["varianti"]} | {p["chiave"] for p in recs}
    if any(set(v) != set(cieco.VISIBLE_FIELDS) for v in vis) or any(s in text for s in secrets_) \
            or any(w in text.lower() for w in cieco.FORBIDDEN_WORDS):
        problems.append("lettere-sviluppo: campi o identificativi della chiave negli ingressi")
    with tarfile.open(root / "immagini.tar") as tar:
        members = {m.name: tar.extractfile(m).read() for m in tar.getmembers()}
    for v, k in zip(vis, key):
        data = members.get(v["immagine"])
        if data is None or sha(data) != k["sha256"] or set(cieco.png_chunks(data)) & cieco.TEXT_CHUNKS:
            problems.append(f"lettere-sviluppo: immagine {v['id']} diversa o con metadati")
            break
    if len(vis) != 2 * len(recs) or any(n != 2 for n in Counter(k["coppia"] for k in key).values()):
        problems.append("lettere-sviluppo: coppie senza entrambe le varianti")
    if kroot.resolve().is_relative_to(out.resolve()):
        problems.append("lettere-sviluppo: chiave dentro la cartella degli ingressi")
    return {"immagini": len(key), "coppie": len(recs), "per_compito": dict(sorted(Counter(k["compito"] for k in key).items())),
            "controlli": problems or "superati"}, problems


def copia_pacchetti_f1(f1: Path, f1key: Path, out: Path, keydir: Path, verificati: dict) -> tuple[dict, list[str]]:
    """Copia byte per byte dei pacchetti F1 e delle loro chiavi, con gli sha256 del manifest F1 prima e dopo."""
    src = {"manifest_sha256": verificati["manifest_sha256"], "job": verificati["job_preparazione"],
           "file": {n: verificati["file"][n] for n in FILE_PACCHETTI_F1}}
    problems, out_info = [], {}
    for n in FILE_PACCHETTI_F1:
        dest = out / n
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f1 / n, dest)
        if provenance.sha256_file(dest) != src["file"][n]:
            problems.append(f"copia di {n} diversa dall'originale")
    for p in PACCHETTI_F1_COPIATI:
        for fname in ("chiave.jsonl", "seme.json"):
            s = f1key / p / fname
            if not s.is_file():
                continue
            d = keydir / p / fname
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(s, d)
            digest = provenance.sha256_file(d)
            out_info[f"{p}/{fname}"] = {"sha256": digest, "uguale_alla_sorgente": digest == provenance.sha256_file(s)}
            if not out_info[f"{p}/{fname}"]["uguale_alla_sorgente"]:
                problems.append(f"copia della chiave {p}/{fname} diversa")
    return {"sorgente": src, "chiavi": out_info, "pacchetti": list(PACCHETTI_F1_COPIATI)}, problems


def composizione_lotti(batches: list[list[str]], origin_of: dict[str, str]) -> dict:
    mirati = [sum(origin_of[s] != "f1-proiettore-1" for s in b) for b in batches]
    per_origine = {o: [sum(origin_of[s] == o for s in b) for b in batches] for o in ATTESI}
    return {"passi": len(batches), "esempi_per_passo": sorted(set(len(b) for b in batches)),
            "mirati_per_passo": {"media": sum(mirati) / len(mirati), "min": min(mirati), "max": max(mirati)},
            "per_origine": {o: {"media": sum(v) / len(v), "min": min(v), "max": max(v)} for o, v in per_origine.items()}}


def cmd_prepara(args) -> int:
    t0 = time.time()
    provenance.refuse_existing(args.out, args.chiave)
    if args.chiave.resolve().is_relative_to(args.out.resolve()):
        sys.exit("--chiave deve stare fuori da --out")
    problems: list[str] = []
    f1 = verifica_proiettore(args.f1, args.f1_chiave)
    ingressi = {"insiemi": verifica_insiemi(args.insiemi, args.chiave_pilota),
                "f1": {"manifest_sha256": f1["manifest_sha256"], "job": f1["job_preparazione"],
                       "file": {n: f1["file"][n] for n in ("selezione.jsonl", "png/addestramento.tar")}},
                "chiave_pilota_sviluppo_sha256": provenance.sha256_file(args.chiave_pilota / "sviluppo" / "chiave.jsonl")}
    # esclusioni
    corpus, corpus_info = base.corpus_instances(args.corpus)
    sample = base.shard_sample(args.corpus, corpus_info["versione"], args.campione_shard) if args.campione_shard else None
    if sample is not None and (sample["diverse"] or not sample["confrontate"]):
        problems.append(f"specifiche del corpus non riprodotte dalle chiavi: {sample['diverse']}")
    dev, dev_info = insiemi_job.dev_candidate_instances(args.dev_candidato, corpus_info["versione"])
    s31850, info_31850 = insiemi_job.manifest_instances(args.sviluppo_31850)
    if info_31850["uguali_a_quelle_registrate"] is False:
        problems.append("job 31850: istanze ricalcolate diverse da quelle registrate")
    ins_inst, ins_png = impronte_insiemi(args.insiemi)
    excluded = {f"insieme {s} del job 31880": d for s, d in sorted(ins_inst.items())}
    excluded.update({"sviluppo del job 31850": s31850, "dev di candidato-3": dev, "corpus v4": corpus})
    print(f"esclusioni: {', '.join(f'{k} {len(v)}' for k, v in excluded.items())} ({time.time() - t0:.0f} s)", flush=True)
    # coppie con le lettere
    records, let_pngs, stats, fonts = genera(args, excluded, log=lambda s: print(s, flush=True))
    checks = controlli_coppie(records)
    if not checks["ok"]:
        problems.append(f"controlli delle coppie: {checks['problemi']}")
    short = {s: {t: len(v) for t, v in d.items() if v} for s, d in stats["carenze"].items()}
    if any(short.values()):
        problems.append(f"coppie mancanti: {short}")
    by_split = {s: {p["istanza_sha256"] for p in records if p["insieme"] == s} for s in SPLITS}
    sep = {"addestramento ∩ sviluppo": len(by_split["addestramento"] & by_split["sviluppo"]),
           "istanze ripetute": len(records) - len({p["istanza_sha256"] for p in records})}
    for s in SPLITS:
        for name, digests in excluded.items():
            sep[f"{s} ∩ {name}"] = len(by_split[s] & digests)
    if any(sep.values()):
        problems.append(f"separazione delle lettere: {sep}")
    # mix
    rows_p, pngs_p, counts_p = righe_pilota(args.insiemi)
    rows_l = righe_lettere(records)
    rows_f, pngs_f, info_f = righe_ampie(args.f1, ATTESI["f1-proiettore-1"])
    rows = sorted(rows_p + rows_l + rows_f, key=lambda r: r["scena"])
    all_png = {**pngs_p, **{r["scena"]: let_pngs[r["scena"]] for r in rows_l}, **pngs_f}
    by_origin = Counter(r["origine"] for r in rows)
    mix_checks = {
        "esposizioni_per_origine": dict(by_origin) == ATTESI,
        "scene_distinte": len({r["scena"] for r in rows}) == len(rows),
        "immagini_distinte": len({r["sha256"] for r in rows}) == len(rows),
        "png_uguali_agli_sha256": all(sha(all_png[r["scena"]]) == r["sha256"] for r in rows),
        "coppie_complete": all(n == 2 for n in Counter(r["coppia"] for r in rows if r["coppia"]).values()),
        "compiti_ampi": len(info_f["allocazione"]) == 31 and all(n > 0 for n in info_f["allocazione"].values()),
    }
    let_dev_png = {v["png"]["sha256"] for p in records if p["insieme"] == "sviluppo" for v in p["varianti"]}
    f1_dev_png = {json.loads(x)["sha256"] for x in (args.f1_chiave / "f1-sviluppo" / "chiave.jsonl").read_text(
        encoding="utf-8").splitlines() if x.strip()}
    train_png = {r["sha256"] for r in rows}
    sep_png = {"mix ∩ sviluppo del pilota": len(train_png & ins_png.get("sviluppo", set())),
               "mix ∩ riservato del pilota": len(train_png & ins_png.get("riservato", set())),
               "mix ∩ sviluppo delle lettere": len(train_png & let_dev_png),
               "mix ∩ sviluppo F1 (v4 dev)": len(train_png & f1_dev_png)}
    if not all(mix_checks.values()):
        problems.append(f"mix: {mix_checks}")
    if any(sep_png.values()):
        problems.append(f"separazione dei PNG: {sep_png}")
    flusso = dati.ordine(rows, ORDINE["seme"], ORDINE["epoche"])
    batches = dati.lotti(flusso, ORDINE["esempi_per_passo"])
    if len(batches) != 500 or any(len(b) != 16 for b in batches):
        problems.append(f"lotti: {len(batches)} passi, dimensioni {sorted(set(len(b) for b in batches))}")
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
            provenance.add_member(tar, r["membro"], all_png[r["scena"]], mtime=TAR_MTIME)
    with open(args.out / "lettere-addestramento.jsonl", "x", encoding="utf-8") as fh:
        for p in records:
            if p["insieme"] == "addestramento":
                fh.write(json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n")
    packs, pack_problems = {}, []
    packs["lettere-sviluppo"], pp = pacchetto_lettere(records, let_pngs, args.out, args.chiave)
    pack_problems += pp
    packs["copie_f1"], pp = copia_pacchetti_f1(args.f1, args.f1_chiave, args.out, args.chiave, f1)
    pack_problems += pp
    problems += pack_problems
    reread, reread_counts = f1_dati.scene_selezione(args.out / "selezione.jsonl")
    ordine = {**ORDINE, "passi": len(batches), "sha256_flusso": f1_dati.flusso_sha256(reread, ORDINE["seme"], ORDINE["epoche"]),
              "sha256_flusso_alla_preparazione": dati.sha256_bytes("\n".join(flusso).encode()),
              "composizione_lotti": composizione_lotti(batches, origin_of)}
    if ordine["sha256_flusso"] != ordine["sha256_flusso_alla_preparazione"]:
        problems.append("ordine della selezione riletta diverso da quello della preparazione")
    patches = [(w // 16) * (h // 16) for w, h in (r["dimensioni"] for r in rows)]
    counts = {"esposizioni": len(rows), "per_origine": dict(by_origin),
              "coppie": dict(Counter(r["origine"] for r in rows if r["variante"] == "a")),
              "immagini_distinte": len(train_png), "per_compito": dict(sorted(Counter(r["compito"] for r in rows).items())),
              "per_compito_e_origine": {o: dict(sorted(Counter(r["compito"] for r in rows if r["origine"] == o).items()))
                                        for o in ATTESI},
              "per_capacita": dict(sorted(Counter(r["capacita"] for r in rows).items())),
              "patch_medie": sum(patches) / len(patches), "patch_min_max": [min(patches), max(patches)],
              "pilota": counts_p, "ampio": info_f, "selezione_riletta": reread_counts}
    files = sorted(p for p in args.out.rglob("*") if p.is_file())
    key_files = sorted(p for p in args.chiave.rglob("*") if p.is_file())
    code = ("src/limite_vl/provenance.py",
            "scripts/f1_continuazione.py", "src/limite_vl/lettere.py", "src/limite_vl/f1_dati.py", "src/limite_vl/f1_mix.py",
            "src/limite_vl/pilota1.py", "src/limite_vl/synth.py", "src/limite_vl/synth_check.py", "src/limite_vl/cieco.py",
            "src/limite_vl/f1_correttore.py", "scripts/pilota1_sviluppo.py", "scripts/pilota1_insiemi.py")
    manifest = {
        "nome": args.out.name, "job_id": os.environ.get("SLURM_JOB_ID"),
        "scopo": "mix della continuazione F1 (500 passi a batch 16, AdamW e NorMuon) e coppie con le lettere scambiate",
        "decisione": "Davide, 2026-12-01: 3.600 immagini del 31880, 1.200 delle coppie con le lettere, 3.200 del mix F1",
        "codice": {**provenance.code_identity(ROOT), "sha256": {n: provenance.sha256_file(ROOT / n) for n in code}},
        "generatore": {"modulo": "limite_vl.synth", "versione": args.versione, "default": synth.GENERATOR_VERSION},
        "ingressi": ingressi, "ambiente": base.environment(), "font": base.font_records(fonts),
        "lettere": {"regole": {"compiti": list(lettere.TASKS), "celle": {t: ["/".join(c) for c in lettere.CELLS[t]]
                                                                         for t in lettere.TASKS},
                               "prefissi": {s: f"{BASE}-{TAG[s]}-" for s in SPLITS}, "max_chiavi": args.max_chiavi},
                    "generazione": stats, "controlli": checks, "bilanciamento": bilanciamento(records),
                    "regole_senza_immagine_sullo_sviluppo": regole_banali(records),
                    "separazione": {"esclusioni": {"corpus v4": {**corpus_info, "campione_shard": sample},
                                                   "dev di candidato-3": dev_info, "sviluppo del job 31850": info_31850,
                                                   **{f"insieme {s} del job 31880": {"istanze": len(d)}
                                                      for s, d in sorted(ins_inst.items())}},
                                    "controllo": sep}},
        "mix": {"conteggi": counts, "controlli": mix_checks, "separazione_png": sep_png,
                "regola_ampio": {"seme": SEME_AMPIO, "allocazione": "proporzionale ai compiti della selezione F1, resti maggiori"}},
        "ordine": ordine, "pacchetti": packs,
        "file": [{"file": str(p.relative_to(args.out)), "sha256": provenance.sha256_file(p), "byte": p.stat().st_size}
                 for p in files],
        "file_chiave": [{"file": str(p.relative_to(args.chiave)), "sha256": provenance.sha256_file(p)} for p in key_files],
        "esito": "conforme" if not problems else "non conforme", "problemi": problems[:50],
        "durata_s": round(time.time() - t0, 1)}
    provenance.write_new_json(args.out / "manifest.json", manifest)
    print(json.dumps({"lettere": bilanciamento(records), "regole_senza_immagine": regole_banali(records)}, ensure_ascii=False))
    print(f"mix: {dict(by_origin)}, immagini distinte {len(train_png)}, passi {len(batches)}; separazione {sep}, png {sep_png}",
          flush=True)
    print(f"ESITO: {manifest['esito']}; problemi {problems[:5] or 'nessuno'} ({manifest['durata_s']} s) -> {args.out}", flush=True)
    return 0 if not problems else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepara")
    a.add_argument("--insiemi", type=Path, required=True, help="insiemi del pilota (job 31880)")
    a.add_argument("--chiave-pilota", type=Path, required=True, help="chiavi degli insiemi (si legge solo lo sviluppo)")
    a.add_argument("--f1", type=Path, required=True, help="dati del primo run F1 (job 31948)")
    a.add_argument("--f1-chiave", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--chiave", type=Path, required=True)
    a.add_argument("--coppie-sviluppo", type=int, default=30, help="coppie di sviluppo per compito")
    a.add_argument("--coppie-addestramento", type=int, default=200, help="coppie di addestramento per compito")
    a.add_argument("--versione", type=int, default=synth.GENERATOR_VERSION, choices=synth.VERSIONS)
    a.add_argument("--max-chiavi", type=int, default=20000)
    a.add_argument("--corpus", type=Path, default=ROOT / "data/shards/synth/v4")
    a.add_argument("--dev-candidato", type=Path, default=ROOT / "data/manifests/synth-v4-candidato-3/keys/dev.txt")
    a.add_argument("--sviluppo-31850", type=Path, default=ROOT / "data/pilota-1/sviluppo-1/manifest.json")
    a.add_argument("--campione-shard", type=int, default=200)
    a.add_argument("--senza-slurm", action="store_true", help="solo per i test")
    args = ap.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID") and not args.senza_slurm:
        sys.exit("f1_continuazione.py va eseguito in un job SLURM")
    return cmd_prepara(args)


if __name__ == "__main__":
    sys.exit(main())
