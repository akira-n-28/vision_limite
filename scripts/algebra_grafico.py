#!/usr/bin/env python3
"""Primo pilota di algebra dal grafico (docs/SCHEDA_PILOTA_1.md §28): pacchetto di sviluppo, verifica, prova tecnica del
budget, inferenza di C3 e di Violetto nelle tre condizioni, punteggio. Il riservato resta chiuso.

Sottocomandi (tutti in un job SLURM):
- `prepara --out P` (CPU). Indici delle geometrie già viste (scene function del corpus synth v4 dalle specifiche negli
  shard; selezione di addestramento di C3 in data/f1/mm-1; coppie del pilota, di cui per sviluppo e riservato si leggono
  solo gli sha256 delle istanze); lotto e prova tecnica con algebra_grafico.componi, escluse le geometrie viste o
  riservate (il controllo noto entra comunque e si segnala); figure; verifica indipendente di ogni figura
  (`verifica_figura`); preprocessing del processore (patch alla risoluzione nativa) e griglia dell'immagine neutra;
  ingressi del modello separati da chiave, istanze e layout; manifest con lo sha256 di ogni file e il digest del lotto.
- `verifica --pacchetto P` (CPU): rilegge il pacchetto dai file e ripete i controlli (sha256, gold dallo stato del
  generatore e dal layout, pixel dei marcatori, ingressi senza gold, tre condizioni per ID, griglie uguali).
- `prova --pacchetto P --out O --max-nuovi N` (GPU): le istanze della prova tecnica, esterne al lotto, nelle tre
  condizioni con un limite largo, per scegliere il budget con la regola BUDGET.
- `inferenza --config K --out O` (GPU): il lotto nelle tre condizioni col budget registrato in K.
- `punteggio --config K --inferenza O --out R` (CPU): correttore registrato, conteggi, numero principale, coppie,
  costo, tavola di esempi e rapporto.

**Condizioni** (stessi ID, stesse domande, stesso contratto `f1-prefill-vuoto` col system prompt di Violetto, stesso
budget per compito, greedy, batch 1, arresto solo su EOS o al limite):
- figura: C3 al passo 3.605 (encoder SigLIP2 BF16, proiettori FP32) con la figura e la domanda;
- neutra: C3 con l'immagine bianca della stessa dimensione (stessa griglia di patch) e la domanda;
- trascritta: Violetto congelato (lo snapshot del decoder di C3, senza encoder) con le premesse leggibili dalla figura e
  la domanda, «<premesse>\\n\\n<domanda>», senza immagine.
Per ogni generazione: testo grezzo e token, EOS o limite, token del prompt e generati, tempo totale e tempo al primo
token (sincronizzazione CUDA a ogni passo, misurata nella stessa generazione).

**Regola del budget** (BUDGET, fissata prima della prova): per gruppo di compiti (lettura; somma e prodotto insieme) M è
il massimo dei token generati con arresto su EOS nella prova, sulle tre condizioni; il budget è il primo valore di
BUDGET["scala"] non minore di BUDGET["fattore"]·M e del minimo del gruppo. Le uscite al limite della prova si riportano.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import platform
import random
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from limite_vl import algebra_grafico as G  # noqa: E402
from limite_vl import algebra_grafico_correttore as C  # noqa: E402
from limite_vl import algebra_grafico_verifica as VF  # noqa: E402
from limite_vl import cieco, pilota1, provenance, synth, synth_check  # noqa: E402

CONDIZIONI = ("figura", "neutra", "trascritta")
CONTRATTO = "f1-prefill-vuoto"
PACCHETTO = "data/algebra-grafico/sviluppo-1"
CORPUS_V4 = "data/shards/synth/v4"
SELEZIONE_C3 = "data/f1/mm-1/selezione.jsonl"  # addestramento di C3 (run 32194): una epoca di questa selezione
COPPIE_PILOTA = "data/pilota-1/insiemi-1/coppie.jsonl"
SEME_ID = "algebra-grafico/sviluppo-1/id"
MIN_DISTANZA_COPPIA = 2  # posizioni fra le due varianti di una coppia negli ingressi
BUDGET = {"scala": (64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096), "fattore": 1.5,
          "minimo": {"lettura": 64, "algebra": 256}}
CORRETTORI = ("src/limite_vl/algebra_grafico_correttore.py", "src/limite_vl/pilota1_correttore.py")
SUFFISSO_ELENCO = "-elenco"


def nel_job(nome: str) -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit(f"algebra_grafico.py {nome} va eseguito in un job SLURM")


def seme(text: str) -> random.Random:
    return random.Random(int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little"))


def leggi_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def scrivi_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def scrivi_byte(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as fh:
        fh.write(data)


def sha_byte(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_file(root: Path, rel: list[str]) -> str:
    return G.sha256_testo(G.canonico({r: provenance.sha256_file(root / r) for r in sorted(rel)}))


def correttori() -> dict[str, str]:
    return {f: provenance.sha256_file(ROOT / f) for f in CORRETTORI}


# ---------------------------------------------------------------- indici delle geometrie viste

def formula_testo(c: dict) -> str:
    f = ["line", c["a"], c["b"]] if c["kind"] == "line" else ["parabola", c["a"], c["h"], c["k"]]
    return G.canonico(f)


def indice_corpus(corpus: Path) -> tuple[dict[str, dict], dict]:
    """chiave -> {split, digest, formule} per le scene function del corpus synth, dalle specifiche salvate negli shard."""
    from limite_vl import data

    man = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    out, counts = {}, Counter()
    for split in ("train", "test", "pairs"):
        tars = sorted((corpus / split).glob("*.tar"))
        if not tars:
            raise SystemExit(f"nessuno shard in {corpus / split}")
        for tar in tars:
            for key, files in data.iter_shard(tar):
                meta = json.loads(files["json"])
                counts[f"{split}/{meta['family']}"] += 1
                if meta["family"] != "function":
                    continue
                spec = meta["spec"]
                out[key] = {"split": split, "digest": pilota1.instance_digest(spec),
                            "formule": sorted(formula_testo(c) for c in spec["curves"])}
    return out, {"cartella": str(corpus), "versione_generatore": man.get("generator_version"),
                 "scene_per_split_e_famiglia": dict(sorted(counts.items())), "scene_function": len(out),
                 "geometrie_function_distinte": len({v["digest"] for v in out.values()})}


def impronte_pilota(coppie: Path) -> tuple[dict[str, dict], dict[str, set[str]], dict]:
    """(scena di addestramento -> {digest, formule o None}, insieme -> sha256 delle istanze per sviluppo e riservato,
    conteggi). Si legge prima `insieme`; di sviluppo e riservato solo istanza_sha256 delle varianti."""
    add, others, counts = {}, {"sviluppo": set(), "riservato": set()}, Counter()
    with open(coppie, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            ins = row["insieme"]
            counts[ins] += 1
            if ins in others:
                for v in row["varianti"]:
                    others[ins].add(v["istanza_sha256"])
                continue
            if ins != "addestramento":
                raise SystemExit(f"insieme inatteso nelle coppie del pilota: {ins!r}")
            for v in row["varianti"]:
                spec = v.get("spec")
                formule = (sorted(formula_testo(c) for c in spec["curves"])
                           if isinstance(spec, dict) and spec.get("family") == "function" else None)
                add[v["scena"]] = {"digest": v["istanza_sha256"], "formule": formule}
    return add, others, {"coppie_per_insieme": dict(sorted(counts.items())),
                         "scene_addestramento": len(add),
                         "istanze_sviluppo": len(others["sviluppo"]), "istanze_riservato": len(others["riservato"])}


def esposizione_c3(selezione: Path, corpus: dict[str, dict], pilota: dict[str, dict]) -> tuple[set[str], set[str], dict]:
    """(digest delle geometrie function viste da C3, formule dei singoli grafici visti, conteggi) dalla selezione di
    addestramento: scene del corpus (anche come elenco, scena «<chiave>-elenco») e coppie del pilota."""
    digests, formule, counts, missing = set(), set(), Counter(), Counter()
    with open(selezione, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            scena, origine, famiglia = row["scena"], row["origine"], row.get("famiglia")
            base = scena[: -len(SUFFISSO_ELENCO)] if scena.endswith(SUFFISSO_ELENCO) else scena
            if base in corpus:
                digests.add(corpus[base]["digest"])
                formule.update(corpus[base]["formule"])
                counts[f"{origine} (corpus v4, function)"] += 1
            elif base in pilota and famiglia == "function":
                digests.add(pilota[base]["digest"])
                if pilota[base]["formule"]:
                    formule.update(pilota[base]["formule"])
                else:
                    counts["coppie del pilota senza specifica (formule singole non controllate)"] += 1
                counts[f"{origine} (pilota, function)"] += 1
            elif famiglia == "function":
                missing[origine] += 1
            else:
                counts[f"{origine} ({famiglia})"] += 1
    if missing:
        raise SystemExit(f"scene function della selezione di C3 non ritrovate negli indici: {dict(missing)}")
    return digests, formule, {"righe_per_origine": dict(sorted(counts.items())),
                              "geometrie_function_viste": len(digests), "formule_singole_viste": len(formule)}


def indici(args) -> dict:
    corpus, info_corpus = indice_corpus(ROOT / args.corpus)
    pilota, others, info_pilota = impronte_pilota(ROOT / args.insiemi)
    viste, formule, info_c3 = esposizione_c3(ROOT / args.selezione, corpus, pilota)
    per_split = defaultdict(set)
    for v in corpus.values():
        per_split[v["split"]].add(v["digest"])
    pil_add = {v["digest"] for v in pilota.values()}
    escluse = set().union(*per_split.values(), pil_add, others["sviluppo"], others["riservato"])
    return {"viste_c3": viste, "formule_c3": formule, "corpus": dict(per_split), "pilota_addestramento": pil_add,
            "pilota_sviluppo": others["sviluppo"], "pilota_riservato": others["riservato"], "escluse": escluse,
            "info": {"corpus_v4": info_corpus, "pilota": info_pilota, "addestramento_c3": info_c3,
                     "escluse": len(escluse)}}


def esposizione_istanza(ist: G.Istanza, idx: dict | None) -> dict:
    if idx is None:
        return {"controllata": False}
    d = G.digest_geometria(ist)
    par = G.canonico(["parabola", G.numero_synth(ist.a), ist.h, ist.k])
    ret = G.canonico(["line", G.numero_synth(ist.m), G.numero_synth(ist.c)])
    return {"controllata": True, "vista_da_c3": d in idx["viste_c3"],
            "corpus_v4": sorted(s for s, ds in idx["corpus"].items() if d in ds),
            "pilota_addestramento": d in idx["pilota_addestramento"], "pilota_sviluppo": d in idx["pilota_sviluppo"],
            "pilota_riservato": d in idx["pilota_riservato"],
            "parabola_vista_da_c3": par in idx["formule_c3"], "retta_vista_da_c3": ret in idx["formule_c3"]}


# ---------------------------------------------------------------- verifica di una figura

def attese(ist: G.Istanza) -> dict:
    return {"vertice": (ist.lettera("vertice"), ist.V), "parabola": (ist.lettera("parabola"), ist.P),
            "retta": [(ist.lettera("retta_1"), ist.A), (ist.lettera("retta_2"), ist.B)],
            "nome_parabola": ist.nome_parabola, "nome_retta": ist.nome_retta}


def verifica_figura(ist: G.Istanza, pixels, layout: dict) -> tuple[list[str], dict]:
    """(problemi, dettagli): violazioni del renderer, premesse ricostruite dal solo layout contro quelle del generatore,
    gold ricalcolati dalle premesse ricostruite contro quelli del generatore, numeri della soluzione, leggibilità,
    marcatori visibili nei pixel."""
    out, det = [], {}
    viol = synth_check.renderer_violations({"family": "function"}, layout)
    out += [f"renderer: {v['kind']} {v['gids']}" for v in viol]
    try:
        pr = VF.ricostruisci(layout)
    except VF.NonRicostruibile as e:
        return out + [f"ricostruzione: {e}"], det
    out += [f"premesse: {p}" for p in VF.confronta(pr, attese(ist))]
    g = VF.gold_da_premesse(pr)
    det = {"premesse_ricostruite": {"vertice": [pr.punti["vertice"][0], list(pr.punti["vertice"][1])],
                                    "parabola": [pr.punti["parabola"][0], list(pr.punti["parabola"][1])],
                                    "retta": [[l, list(xy)] for l, xy in pr.punti["retta"]],
                                    "nome_parabola": pr.nome_parabola, "nome_retta": pr.nome_retta},
           "gold_dal_disegno": {"somma": G.frazione_testo(g["somma"]), "prodotto": G.frazione_testo(g["prodotto"])},
           "gold_dal_generatore": {"somma": G.frazione_testo(ist.somma()), "prodotto": G.frazione_testo(ist.prodotto())}}
    if g["somma"] != ist.somma() or g["prodotto"] != ist.prodotto():
        out.append("gold discordi fra generatore e disegno")
    for r in G.RUOLI:
        if tuple(g["coordinate"].get(ist.lettera(r), ())) != ist.punti()[r]:
            out.append(f"coordinate di {ist.lettera(r)} discordi")
    out += [f"soluzione: {p}" for p in VF.verifica_soluzione(G.soluzione(ist)["valori"], pr)]
    out += [f"leggibilità: {p}" for p in VF.leggibilita(layout, pr)]
    out += [f"pixel: {p}" for p in VF.raster(pixels, layout)]
    return out, det


class Rese:
    """Figure già disegnate e verificate, per specifica: componi e la scrittura del pacchetto non ridisegnano."""

    def __init__(self):
        self.cache: dict[str, tuple] = {}

    def get(self, ist: G.Istanza):
        import numpy as np

        k = G.canonico(G.specifica(ist))
        if k not in self.cache:
            try:
                image, layout = G.rendi(ist)
            except ValueError as e:
                self.cache[k] = (None, None, [f"resa: {e}"], {})
            else:
                problems, det = verifica_figura(ist, np.asarray(image), layout)
                self.cache[k] = (image, layout, problems, det)
        return self.cache[k]

    def valida(self, ist: G.Istanza) -> list[str]:
        return self.get(ist)[2]


# ---------------------------------------------------------------- pacchetto

def righe_istanze(lotto: dict, prefisso: str, prova: bool) -> list[dict]:
    """Istanze (base e varianti) con compiti, punto letto e legame con l'origine."""
    rows = []
    if prova:
        for i, ist in enumerate(lotto["prova"]):
            rows.append({"istanza": f"{prefisso}-{i:02d}", "ruolo_istanza": "base", "origine": None, "tipo_controfattuale": None,
                         "ist": ist, "compiti": list(G.COMPITI), "ruolo_letto": G.RUOLI[i % 4], "indice_base": i})
        return rows
    for i, ist in enumerate(lotto["basi"]):
        tipo = lotto["varianti"].get(i, (None, None))[0]
        bid = f"{prefisso}-{i:02d}"
        common = {"compiti": ["lettura", G.compito_base(i)], "ruolo_letto": G.ruolo_letto(i, tipo), "indice_base": i,
                  "tipo_controfattuale": tipo}
        rows.append({"istanza": bid, "ruolo_istanza": "base", "origine": None, "ist": ist, **common})
        if tipo:
            rows.append({"istanza": f"{bid}v", "ruolo_istanza": "variante", "origine": bid, "ist": lotto["varianti"][i][1],
                         **common})
    return rows


def scrivi_insieme(root: Path, rows: list[dict], rese: Rese, idx: dict | None, seed_text: str, chiavi: dict) -> dict:
    """Scrive figure, neutre, layout, istanze, chiave e ingressi di un insieme (lotto o prova) in root."""
    import numpy as np
    from PIL import Image

    from limite_vl import pilota1_correttore as P1
    from limite_vl import processing

    items = []
    for r in rows:
        ist = r["ist"]
        for compito in r["compiti"]:
            ruolo = r["ruolo_letto"] if compito == "lettura" else None
            pair = None
            if r["tipo_controfattuale"]:
                base = r["istanza"] if r["ruolo_istanza"] == "base" else r["origine"]
                pair = f"{base}-{compito}"
            items.append({"istanza": r["istanza"], "compito": compito, "ruolo_letto": ruolo,
                          "domanda": G.domanda(ist, compito, ruolo), "risposta": G.gold(ist, compito, ruolo),
                          "coppia": pair, "variante": None if pair is None else ("a" if r["ruolo_istanza"] == "base" else "b")})
    rng = seme(seed_text)
    ids = cieco.opaque_ids(len(items) + len(rows), rng)
    item_ids, image_ids = ids[: len(items)], ids[len(items):]
    order = cieco.shuffled_order([it["coppia"] or f"{it['istanza']}/{it['compito']}" for it in items], rng,
                                 MIN_DISTANZA_COPPIA)
    image_of = {r["istanza"]: f"png/{image_ids[j]}.png" for j, r in enumerate(rows)}
    istanze, verifiche, preprocessing, neutre = [], [], [], {}
    for r in rows:
        ist = r["ist"]
        image, layout, problems, det = rese.get(ist)
        if problems:
            raise SystemExit(f"{r['istanza']}: figura non valida dopo la composizione: {problems}")
        png = synth.png_bytes(image)
        scrivi_byte(root / image_of[r["istanza"]], png)
        w, h = image.size
        neutral = f"neutre/bianca-{w}x{h}.png"
        if neutral not in neutre:
            data = synth.png_bytes(P1.immagine_neutra(w, h))
            scrivi_byte(root / neutral, data)
            neutre[neutral] = sha_byte(data)
        lay_rel = f"layout/{r['istanza']}.json"
        scrivi_byte(root / lay_rel, (json.dumps(layout, ensure_ascii=False, sort_keys=True) + "\n").encode())
        # preprocessing del processore: patch alla risoluzione nativa, immagine ricomposta uguale all'originale
        reread = Image.open(io.BytesIO(png))
        reread.load()
        n = processing.exact_patches(reread.height, reread.width)
        patches, grid = processing.image_to_patches(reread, n, order="rows")
        rows_, cols_ = grid
        rec = patches.reshape(rows_, cols_, processing.PATCH_SIZE, processing.PATCH_SIZE, 3).transpose(0, 2, 1, 3, 4)
        rec = rec.reshape(rows_ * processing.PATCH_SIZE, cols_ * processing.PATCH_SIZE, 3)
        same = bool(np.array_equal(rec, np.asarray(processing.to_rgb(reread))))
        _, grid_n = processing.image_to_patches(P1.immagine_neutra(w, h), processing.exact_patches(h, w), order="rows")
        preprocessing.append({"istanza": r["istanza"], "dimensioni": [w, h], "griglia_patch": list(grid),
                              "token_visivi": processing.image_tokens(grid), "ricomposta_uguale": same,
                              "griglia_neutra_uguale": list(grid_n) == list(grid)})
        if not same or list(grid_n) != list(grid):
            raise SystemExit(f"{r['istanza']}: preprocessing diverso dall'originale o griglia neutra diversa")
        sol = G.soluzione(ist)
        istanze.append({
            "istanza": r["istanza"], "ruolo_istanza": r["ruolo_istanza"], "origine": r["origine"],
            "tipo_controfattuale": r["tipo_controfattuale"],
            "fatti_cambiati": (G.fatti_cambiati(next(x["ist"] for x in rows if x["istanza"] == r["origine"]), ist)
                               if r["origine"] else []),
            "compiti": r["compiti"], "ruolo_letto": r["ruolo_letto"], "chiave_generatore": chiavi.get(r["istanza"]),
            "specifica": G.specifica(ist), "geometria": G.geometria(ist), "digest_geometria": G.digest_geometria(ist),
            "digest_problema": G.digest_problema(ist), "premesse": G.premesse(ist),
            "gold": {"somma": G.gold(ist, "somma"), "prodotto": G.gold(ist, "prodotto"),
                     "letture": {ist.lettera(x): G.gold(ist, "lettura", x) for x in G.RUOLI}},
            "soluzione": sol, "discriminante": G.frazione_testo(ist.discriminante()),
            "intersezioni": [{"x": round(p["x"], 6), "y": round(p["y"], 6), "nella_figura": p["nella_figura"]}
                             for p in ist.intersezioni()],
            "finestra": G.finestra(ist), "immagine": image_of[r["istanza"]], "sha256_png": sha_byte(png),
            "immagine_neutra": neutral, "dimensioni": [w, h], "token_visivi": processing.image_tokens(grid),
            "layout": lay_rel, "esposizione": esposizione_istanza(ist, idx)})
        verifiche.append({"istanza": r["istanza"], "problemi": problems, **det})
    by_inst = {x["istanza"]: x for x in istanze}
    key, inputs = [], []
    for pos, i in enumerate(order, start=1):
        it, oid = items[i], item_ids[pos - 1]
        inst = by_inst[it["istanza"]]
        key.append({"id": oid, "posizione": pos, **it, "immagine": inst["immagine"],
                    "immagine_neutra": inst["immagine_neutra"], "ruolo_istanza": inst["ruolo_istanza"],
                    "origine": inst["origine"], "tipo_controfattuale": inst["tipo_controfattuale"],
                    "digest_geometria": inst["digest_geometria"], "finestra": inst["finestra"]})
        inputs += [{"id": oid, "condizione": "figura", "immagine": inst["immagine"], "testo": it["domanda"]},
                   {"id": oid, "condizione": "neutra", "immagine": inst["immagine_neutra"], "testo": it["domanda"]},
                   {"id": oid, "condizione": "trascritta", "immagine": None,
                    "testo": f"{inst['premesse']}\n\n{it['domanda']}"}]
    scrivi_jsonl(root / "istanze.jsonl", istanze)
    scrivi_jsonl(root / "chiave.jsonl", key)
    scrivi_jsonl(root / "ingressi.jsonl", inputs)
    provenance.write_new_json(root / "verifica.json", {"figure": verifiche, "preprocessing": preprocessing})
    counts = Counter(it["compito"] for it in items)
    return {"istanze": len(istanze), "basi": sum(x["ruolo_istanza"] == "base" for x in istanze),
            "varianti": sum(x["ruolo_istanza"] == "variante" for x in istanze),
            "coppie": len({it["coppia"] for it in items if it["coppia"]}),
            "coppie_per_compito": dict(Counter(it["compito"] for it in items if it["variante"] == "a")),
            "rese": len(rows), "domande": len(items), "domande_per_compito": dict(sorted(counts.items())),
            "ingressi": len(inputs), "immagini_neutre": len(neutre)}


def file_insieme(root: Path, sub: str = "") -> list[str]:
    base = root / sub if sub else root
    out = []
    for p in sorted(base.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(root))
            if rel != "manifest.json" and (sub or not rel.startswith("prova/")):
                out.append(rel)
    return out


def cmd_prepara(args) -> int:
    nel_job("prepara")
    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    provenance.refuse_existing(out)
    t0 = time.time()
    if args.senza_indici:
        idx, escluse = None, set()
        print("ATTENZIONE: indici non letti (solo prova locale): esposizione non controllata", flush=True)
    else:
        idx = indici(args)
        escluse = idx["escluse"]
        print(f"indici: {json.dumps(idx['info'], ensure_ascii=False)}", flush=True)
    t_idx = time.time() - t0
    rese = Rese()
    log: list[str] = []
    lotto = G.componi(rese.valida, escluse=escluse, registro=log.append)
    for line in log:
        print(line, flush=True)
    print(f"lotto: {len(lotto['basi'])} basi, {len(lotto['varianti'])} varianti, prova {len(lotto['prova'])}; "
          f"scarti {sum(lotto['scarti'].values())}", flush=True)
    final, out = out, out.with_name(f"{out.name}.parziale-{os.environ.get('SLURM_JOB_ID')}")
    provenance.refuse_existing(out)  # si scrive qui e si rinomina alla fine: niente pacchetti a metà col nome finale
    out.mkdir(parents=True)
    keys = {}
    for line in log:
        m = re.match(r"base (\d+): chiave (base-\d+)", line)
        if m:
            keys[f"ag1-{int(m.group(1)):02d}"] = m.group(2)
    keys["ag1-00"] = "controllo"
    lot_rows = righe_istanze(lotto, "ag1", prova=False)
    for r in lot_rows:
        if r["ruolo_istanza"] == "variante":
            keys[r["istanza"]] = f"{keys.get(r['origine'])}/{r['tipo_controfattuale']}"
    counts = scrivi_insieme(out, lot_rows, rese, idx, SEME_ID, keys)
    prova_rows = righe_istanze(lotto, "ag1-prova", prova=True)
    counts_prova = scrivi_insieme(out / "prova", prova_rows, rese, idx, SEME_ID + "/prova",
                                  {r["istanza"]: f"prova-{i}" for i, r in enumerate(prova_rows)})
    lot_files, prova_files = file_insieme(out), file_insieme(out, "prova")
    esposti = [x for x in leggi_jsonl(out / "istanze.jsonl") if x["esposizione"].get("vista_da_c3")
               or x["esposizione"].get("corpus_v4") or x["esposizione"].get("pilota_addestramento")
               or x["esposizione"].get("pilota_sviluppo") or x["esposizione"].get("pilota_riservato")]
    manifest = {
        "famiglia": G.FAMIGLIA, "versione": G.VERSIONE, "job_id": os.environ.get("SLURM_JOB_ID"), "nodo": platform.node(),
        "codice": provenance.code_identity(ROOT), "comando": sys.argv,
        "versioni": {"python": platform.python_version(), **versioni_librerie()},
        "conteggi": {"lotto": counts, "prova": counts_prova, "condizioni": list(CONDIZIONI),
                     "generazioni_lotto": counts["domande"] * len(CONDIZIONI)},
        "piano": {"basi": G.Piano().basi, "controfattuali": [list(x) for x in G.Piano().controfattuali],
                  "finestre": G.Piano().finestre, "max_gold_non_interi": G.Piano().max_meta, "prova": G.Piano().prova,
                  "controllo": {k: (list(v) if isinstance(v, tuple) else v) for k, v in G.CONTROLLO.items()}},
        "composizione": {"tentativi_basi": lotto["tentativi_basi"], "tentativi_prova": lotto["tentativi_prova"],
                         "finestre": lotto["finestre"], "gold_non_interi": lotto["gold_non_interi"],
                         "scarti": lotto["scarti"]},
        "domande": {"lettura": G.DOMANDA_LETTURA, "algebrica": G.DOMANDA_ALGEBRICA, "operazioni": G.OPERAZIONE,
                    "trascritta": "<premesse>\\n\\n<domanda>"},
        "contratto": CONTRATTO, "correttori": correttori(),
        "esposizione": {"controllata": idx is not None, **(idx["info"] if idx else {}),
                        "istanze_del_lotto_con_geometria_gia_vista_o_riservata": [x["istanza"] for x in esposti],
                        "parabole_viste_da_c3": sum(bool(x["esposizione"].get("parabola_vista_da_c3"))
                                                    for x in leggi_jsonl(out / "istanze.jsonl")),
                        "rette_viste_da_c3": sum(bool(x["esposizione"].get("retta_vista_da_c3"))
                                                 for x in leggi_jsonl(out / "istanze.jsonl"))},
        "tempi_s": {"indici": round(t_idx, 1), "totale": round(time.time() - t0, 1)},
        "file": {r: provenance.sha256_file(out / r) for r in lot_files + prova_files},
        "digest_lotto": digest_file(out, lot_files), "digest_prova": digest_file(out, prova_files)}
    provenance.write_new_json(out / "manifest.json", manifest)
    os.rename(out, final)
    out = final
    print(f"pacchetto -> {out}\n  digest_lotto {manifest['digest_lotto']}\n  digest_prova {manifest['digest_prova']}\n"
          f"  conteggi {json.dumps(counts, ensure_ascii=False)}\n  esposte {manifest['esposizione']['istanze_del_lotto_con_geometria_gia_vista_o_riservata']}",
          flush=True)
    return 0


def versioni_librerie() -> dict:
    out = {}
    for name in ("matplotlib", "numpy", "PIL"):
        try:
            out[name] = __import__(name).__version__
        except Exception:  # noqa: BLE001
            out[name] = None
    return out


# ---------------------------------------------------------------- verifica dai file

def verifica_insieme(root: Path, nome: str) -> dict[str, bool | str]:
    import numpy as np
    from PIL import Image

    from limite_vl import processing

    res: dict[str, object] = {}
    istanze = leggi_jsonl(root / "istanze.jsonl")
    key = leggi_jsonl(root / "chiave.jsonl")
    inputs = leggi_jsonl(root / "ingressi.jsonl")
    by_inst = {x["istanza"]: x for x in istanze}
    bad = []
    for x in istanze:
        ist = G.da_specifica(x["specifica"])  # stato del generatore
        layout = json.loads((root / x["layout"]).read_text(encoding="utf-8"))
        png = (root / x["immagine"]).read_bytes()
        if sha_byte(png) != x["sha256_png"]:
            bad.append(f"{x['istanza']}: sha256 del PNG")
        im = Image.open(io.BytesIO(png))
        im.load()
        problems, det = verifica_figura(ist, np.asarray(processing.to_rgb(im)), layout)
        if problems:
            bad.append(f"{x['istanza']}: {problems}")
        if det.get("gold_dal_disegno") != {"somma": x["gold"]["somma"], "prodotto": x["gold"]["prodotto"]}:
            bad.append(f"{x['istanza']}: gold dal disegno {det.get('gold_dal_disegno')} diversi dalla chiave")
        if {"somma": G.gold(ist, "somma"), "prodotto": G.gold(ist, "prodotto")} != {k: x["gold"][k] for k in ("somma", "prodotto")}:
            bad.append(f"{x['istanza']}: gold dello stato del generatore diversi dalla chiave")
        if x["premesse"] != G.premesse(ist):
            bad.append(f"{x['istanza']}: premesse")
        neutral = Image.open(root / x["immagine_neutra"])
        if neutral.size != im.size or np.asarray(neutral.convert("RGB")).min() != 255:
            bad.append(f"{x['istanza']}: immagine neutra")
        if x["origine"]:
            changed = G.fatti_cambiati(G.da_specifica(by_inst[x["origine"]]["specifica"]), ist)
            if len(changed) != 1 or changed != x["fatti_cambiati"]:
                bad.append(f"{x['istanza']}: fatti cambiati {changed}")
    res["figure_e_gold"] = not bad
    res["dettagli_figure"] = bad[:20]
    # chiave e ingressi
    ids = [k["id"] for k in key]
    res["id_unici"] = len(set(ids)) == len(ids)
    per_id = defaultdict(set)
    fields_ok = True
    for r in inputs:
        per_id[r["id"]].add(r["condizione"])
        fields_ok &= set(r) == {"id", "condizione", "immagine", "testo"}
    res["tre_condizioni_per_id"] = set(per_id) == set(ids) and all(v == set(CONDIZIONI) for v in per_id.values())
    res["ingressi_solo_id_condizione_immagine_testo"] = bool(fields_ok)
    kid = {k["id"]: k for k in key}
    golds_in_text, eq_in_premises, same_q = [], [], True
    for r in inputs:
        k = kid[r["id"]]
        q = k["domanda"]
        if r["condizione"] == "trascritta":
            prem, _, tail = r["testo"].partition("\n\n")
            same_q &= tail == q
            if re.search(r"=|\^|\\|\by\s*=|boxed|sum of the roots|product of the roots|discriminant", prem):
                eq_in_premises.append(r["id"])
            if k["compito"] != "lettura" and re.search(rf"(?<![\d/.-]){re.escape(k['risposta'])}(?![\d/.])", prem):
                golds_in_text.append(r["id"])  # solo informativo: un intero del gold può comparire fra le coordinate
        else:
            same_q &= r["testo"] == q
            want = k["immagine"] if r["condizione"] == "figura" else k["immagine_neutra"]
            same_q &= r["immagine"] == want
    res["stessa_domanda_nelle_tre_condizioni"] = bool(same_q)
    res["premesse_senza_equazioni_metodo_risposta"] = not eq_in_premises
    res["gold_algebrici_che_compaiono_come_numeri_nelle_premesse"] = len(golds_in_text)
    pairs = defaultdict(list)
    for k in key:
        if k["coppia"]:
            pairs[k["coppia"]].append(k)
    res["coppie_stessa_domanda_gold_diverso"] = all(len(v) == 2 and v[0]["domanda"] == v[1]["domanda"]
                                                    and v[0]["risposta"] != v[1]["risposta"]
                                                    and {x["variante"] for x in v} == {"a", "b"} for v in pairs.values())
    res["coppie"] = len(pairs)
    print(f"{nome}: {json.dumps(res, ensure_ascii=False)}", flush=True)
    return res


def cmd_verifica(args) -> int:
    nel_job("verifica")
    root = ROOT / args.pacchetto if not Path(args.pacchetto).is_absolute() else Path(args.pacchetto)
    man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    files_ok = all(provenance.sha256_file(root / r) == s for r, s in man["file"].items())
    listed_ok = sorted(man["file"]) == sorted(file_insieme(root) + file_insieme(root, "prova"))
    digests_ok = (man["digest_lotto"] == digest_file(root, file_insieme(root))
                  and man["digest_prova"] == digest_file(root, file_insieme(root, "prova")))
    res = {"sha256_dei_file": files_ok, "file_elencati": listed_ok, "digest": digests_ok,
           "esposizione_controllata": man["esposizione"]["controllata"],
           "lotto": verifica_insieme(root, "lotto"), "prova": verifica_insieme(root / "prova", "prova")}
    blocking = [files_ok, listed_ok, digests_ok, man["esposizione"]["controllata"]]
    for part in ("lotto", "prova"):
        r = res[part]
        blocking += [r["figure_e_gold"], r["id_unici"], r["tre_condizioni_per_id"],
                     r["ingressi_solo_id_condizione_immagine_testo"], r["stessa_domanda_nelle_tre_condizioni"],
                     r["premesse_senza_equazioni_metodo_risposta"], r["coppie_stessa_domanda_gold_diverso"]]
    res["esito"] = "conforme" if all(blocking) else "non conforme"
    out = Path(args.out) if args.out else None
    if out:
        provenance.write_new_json(out, {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT),
                                        "pacchetto": str(root), "digest_lotto": man["digest_lotto"], **res})
    print(f"verifica: {res['esito']}", flush=True)
    return 0 if res["esito"] == "conforme" else 1


# ---------------------------------------------------------------- modelli e generazione (GPU)

def controlla_checkpoint(ck: Path) -> dict:
    from limite_vl import f1_encoder_bf16 as E

    vl = json.loads((ck / "vl_config.json").read_text(encoding="utf-8"))
    rami = tuple((int(r["blocco_vit"]), r["inserimento"]) for r in (vl.get("vision_aux") or []))
    arch = (vl.get("vision_feature_block"), rami, vl.get("aux_reinjection", "diretta"), vl.get("aux_norm_order", "pre-shuffle"))
    path = ck / "vl_adapter.safetensors"
    st = path.stat()
    sha = provenance.sha256_file(path)
    return {"cartella": str(ck), "adapter_sha256": sha, "architettura": list(arch), "mtime_ns": st.st_mtime_ns,
            "byte": st.st_size, "ok": sha == E.ADAPTER_SHA256 and arch == E.ARCHITETTURA and ck.name == f"passo-{E.PASSO:06d}"}


def carica_modelli(device) -> dict:
    """C3 al passo 3.605 con l'encoder BF16 e i proiettori FP32 (config della condizione BF16 del §24, sha256
    registrato nel §25) e Violetto congelato per la condizione trascritta."""
    import torch

    import pilota1_addestramento as trainer
    import pilota1_minibatch as mb
    from limite_vl import f1_efficienza as F
    from limite_vl import f1_encoder_bf16 as E
    from limite_vl import limite_code

    ck = ROOT / E.CHECKPOINT
    ck_info = controlla_checkpoint(ck)
    if not ck_info["ok"]:
        raise SystemExit(f"checkpoint C3 non conforme: {ck_info}")
    base = trainer.carica_config(ROOT / E.CONFIG)
    cfg = trainer.valida_config(E.config_condizione(base, "BF16"))
    checks = {"config_C3_registrata": provenance.sha256_file(ROOT / E.CONFIG) == E.CONFIG_SHA256,
              "config_condizione_bf16_registrata": E.sha256_config(cfg) == F.CONFIG_P_SHA256,
              "diversa_solo_per_vision_precision": E.differenze_config(cfg, base) == ["vision_precision"]
              and cfg["vision_precision"] == "bf16"}
    t0 = time.time()
    model, processor, info = trainer.modello_reale(cfg, device, adapter=ck)
    model.eval()
    proj = sorted({str(p.dtype) for m in model.projector_modules().values() for p in m.parameters()})
    checks.update({"encoder_bf16": info["precisione"]["encoder_pesi"] == "torch.bfloat16",
                   "proiettori_fp32": proj == ["torch.float32"] and model.projector_precision == "fp32",
                   "decoder_bf16": info["precisione"]["decoder"] == "torch.bfloat16"})
    modeling = limite_code.load()
    violetto = modeling.LimiteForCausalLM.from_pretrained(str(mb.VIOLETTO), local_files_only=True, dtype=torch.bfloat16,
                                                          attn_implementation="sdpa").to(device).eval()
    load_s = time.time() - t0
    if not all(checks.values()):
        raise SystemExit(f"controlli del modello non superati: {checks}")
    return {"c3": model, "violetto": violetto, "processor": processor, "info": info, "cfg": cfg, "controlli": checks,
            "checkpoint": ck_info, "decoder_uguale": decoder_uguale(model, violetto), "caricamento_s": round(load_s, 1),
            "violetto_snapshot": str(mb.VIOLETTO), "cartella_checkpoint": ck}


def decoder_uguale(model, violetto) -> dict:
    """Il decoder di C3 coincide tensore per tensore con Violetto caricato a parte (informativo)."""
    import torch

    a = dict(model.language_model.named_parameters())
    b = dict(violetto.named_parameters())
    if sorted(a) != sorted(b):
        return {"confrontabile": False, "solo_c3": len(set(a) - set(b)), "solo_violetto": len(set(b) - set(a))}
    diff = [n for n in sorted(a) if a[n].shape != b[n].shape or not torch.equal(a[n], b[n])]
    return {"confrontabile": True, "tensori": len(a), "diversi": diff[:10], "uguali": not diff}


def prompt_testo(tokenizer, ids: list[int]) -> str:
    from limite_vl.processing import IMAGE_PAD

    text = tokenizer.decode(ids, skip_special_tokens=False)
    return re.sub(f"(?:{re.escape(IMAGE_PAD)})+", lambda m: f"{IMAGE_PAD}×{m.group(0).count(IMAGE_PAD)}", text)


def lotto_modello(models: dict, root: Path, row: dict, device) -> tuple:
    """(modello, batch sul device, chiavi immagine) per un ingresso."""
    from limite_vl import pilota1_dati as D
    from limite_vl.generation import left_pad

    proc = models["processor"]
    if row["condizione"] == "trascritta":
        ex = proc.encode([{"role": "user", "content": [{"type": "text", "text": row["testo"]}]}], [],
                         add_generation_prompt=True, prefill=D.CONTRATTI[CONTRATTO])
        return models["violetto"], {k: t.to(device) for k, t in left_pad([ex]).items()}, False
    ex = D.esempio(proc, (root / row["immagine"]).read_bytes(), row["testo"], None, CONTRATTO)
    return models["c3"], {k: t.to(device) for k, t in left_pad([ex]).items()}, True


def genera(model, batch: dict, con_immagine: bool, max_new: int, tokenizer) -> dict:
    """Greedy, batch 1: token fino a EOS, arresto, token del prompt e generati, tempo totale e al primo token."""
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    from limite_vl.processing import EOS_ID

    stamps: list[float] = []

    class Cronometro(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            torch.cuda.synchronize()
            stamps.append(time.perf_counter())
            return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)

    extra = {}
    if con_immagine:
        extra = {k: batch.get(k) for k in ("pixel_values", "pixel_attention_mask", "spatial_shapes")}
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(batch["input_ids"], attention_mask=batch["attention_mask"], max_new_tokens=max_new,
                             do_sample=False, use_cache=True, pad_token_id=EOS_ID,
                             stopping_criteria=StoppingCriteriaList([Cronometro()]), **extra)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    row = out[0, batch["input_ids"].shape[1]:].tolist()
    eos = EOS_ID in row
    toks = row[: row.index(EOS_ID)] if eos else row
    return {"testo": tokenizer.decode(toks, skip_special_tokens=False), "token_ids": row, "eos": eos,
            "arresto": "eos" if eos else "limite", "token_generati": len(toks), "token_prompt": int(batch["input_ids"].shape[1]),
            "tempo_s": round(t1 - t0, 4), "ttft_s": round(stamps[0] - t0, 4) if stamps else None, "passi": len(stamps)}


def esegui(models: dict, root: Path, rows: list[dict], budget, device, log_every: int = 10) -> tuple[list[dict], dict]:
    """Generazioni per gli ingressi `rows` (con compito), alternando le condizioni; prompt effettivi registrati."""
    tok = models["processor"].tokenizer
    by_id = defaultdict(dict)
    for r in rows:
        by_id[r["id"]][r["condizione"]] = r
    ids = list(dict.fromkeys(r["id"] for r in rows))
    preds, prompts = [], {}
    t0 = time.time()
    for k, i in enumerate(ids):
        order = list(CONDIZIONI[k % 3:]) + list(CONDIZIONI[: k % 3])
        for cond in order:
            r = by_id[i][cond]
            model, batch, img = lotto_modello(models, root, r, device)
            max_new = budget(r)
            res = genera(model, batch, img, max_new, tok)
            key = f"{cond}/{r['compito']}"
            if key not in prompts:
                text = prompt_testo(tok, batch["input_ids"][0].tolist())
                prompts[key] = {"id": i, "prompt": text, "finisce_col_prefill": text.endswith("<think></think>")}
            preds.append({"id": i, "condizione": cond, "max_nuovi_token": max_new, **res})
        if (k + 1) % log_every == 0:
            print(f"  {k + 1}/{len(ids)} ID, {time.time() - t0:.0f} s", flush=True)
    return preds, prompts


def riscalda(models: dict, root: Path, rows: list[dict], device) -> None:
    """Una generazione breve per condizione prima delle misure (non registrata)."""
    seen = set()
    for r in rows:
        if r["condizione"] in seen:
            continue
        seen.add(r["condizione"])
        model, batch, img = lotto_modello(models, root, r, device)
        genera(model, batch, img, 8, models["processor"].tokenizer)


def identita_job() -> dict:
    import torch
    import transformers

    import pilota1_addestramento as trainer

    return {"job_id": os.environ.get("SLURM_JOB_ID"), "nodo": platform.node(), "codice": provenance.code_identity(ROOT),
            "comando": sys.argv, "gpu": trainer.gpu(),
            "versioni": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                         "transformers": transformers.__version__},
            "tf32_globale": {"matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32}}


def ingressi_con_compito(root: Path) -> list[dict]:
    key = {k["id"]: k for k in leggi_jsonl(root / "chiave.jsonl")}
    rows = leggi_jsonl(root / "ingressi.jsonl")
    pos = {k["id"]: k["posizione"] for k in key.values()}
    rows.sort(key=lambda r: (pos[r["id"]], CONDIZIONI.index(r["condizione"])))
    return [{**r, "compito": key[r["id"]]["compito"]} for r in rows]


def gruppo(compito: str) -> str:
    return "lettura" if compito == "lettura" else "algebra"


def budget_proposto(preds: list[dict], compiti: dict[str, str], limite: int) -> dict:
    out = {}
    for grp in ("lettura", "algebra"):
        rows = [p for p in preds if gruppo(compiti[p["id"]]) == grp]
        eos = [p["token_generati"] for p in rows if p["eos"]]
        m = max(eos) if eos else None
        need = max(BUDGET["minimo"][grp], math.ceil(BUDGET["fattore"] * m)) if m is not None else None
        choice = next((b for b in BUDGET["scala"] if need is not None and b >= need), None)
        out[grp] = {"generazioni": len(rows), "con_eos": len(eos), "al_limite": len(rows) - len(eos),
                    "max_token_con_eos": m, "fattore": BUDGET["fattore"], "minimo": BUDGET["minimo"][grp],
                    "budget": choice, "limite_della_prova": limite,
                    "per_condizione": {c: {"max_con_eos": max([p["token_generati"] for p in rows if p["condizione"] == c
                                                               and p["eos"]] or [0]),
                                           "al_limite": sum(1 for p in rows if p["condizione"] == c and not p["eos"])}
                                       for c in CONDIZIONI}}
    return out


def cmd_prova(args) -> int:
    nel_job("prova")
    import torch

    if not torch.cuda.is_available():
        sys.exit("CUDA non disponibile")
    device = torch.device("cuda", 0)
    pac = ROOT / args.pacchetto if not Path(args.pacchetto).is_absolute() else Path(args.pacchetto)
    out = Path(args.out)
    provenance.refuse_existing(out)
    man = json.loads((pac / "manifest.json").read_text(encoding="utf-8"))
    root = pac / "prova"
    if digest_file(pac, file_insieme(pac, "prova")) != man["digest_prova"]:
        raise SystemExit("prova: digest diverso dal manifest")
    rows = ingressi_con_compito(root)
    models = carica_modelli(device)
    riscalda(models, root, rows, device)
    t0 = time.time()
    preds, prompts = esegui(models, root, rows, lambda r: args.max_nuovi, device, log_every=6)
    gen_s = time.time() - t0
    ck_end = controlla_checkpoint(models["cartella_checkpoint"])
    out.mkdir(parents=True)
    scrivi_jsonl(out / "predizioni.jsonl", preds)
    key = {k["id"]: k for k in leggi_jsonl(root / "chiave.jsonl")}
    esiti = [{"id": p["id"], "condizione": p["condizione"], "compito": key[p["id"]]["compito"],
              **C.valuta(key[p["id"]]["compito"], p["testo"], key[p["id"]]["risposta"]),
              "arresto": p["arresto"], "token_generati": p["token_generati"]} for p in preds]
    scrivi_jsonl(out / "esiti.jsonl", esiti)
    compiti = {i: k["compito"] for i, k in key.items()}
    res = {**identita_job(), "pacchetto": str(pac), "digest_prova": man["digest_prova"], "contratto": CONTRATTO,
           "max_nuovi_token": args.max_nuovi, "batch": 1, "greedy": True, "condizioni": list(CONDIZIONI),
           "modelli": {k: models[k] for k in ("controlli", "checkpoint", "decoder_uguale", "caricamento_s", "violetto_snapshot")},
           "checkpoint_fine": ck_end, "checkpoint_invariato": ck_end["adapter_sha256"] == models["checkpoint"]["adapter_sha256"]
           and ck_end["mtime_ns"] == models["checkpoint"]["mtime_ns"],
           "prompt_effettivi": prompts, "generazione_s": round(gen_s, 1),
           "budget_regola": BUDGET, "budget_proposto": budget_proposto(preds, compiti, args.max_nuovi),
           "esiti": {f"{c}/{t}": dict(Counter(e["esito"] for e in esiti if e["condizione"] == c and e["compito"] == t))
                     for c in CONDIZIONI for t in G.COMPITI}}
    provenance.write_new_json(out / "prova.json", res)
    print(json.dumps({"budget_proposto": res["budget_proposto"], "esiti": res["esiti"],
                      "prompt_col_prefill": {k: v["finisce_col_prefill"] for k, v in prompts.items()},
                      "decoder_uguale": res["modelli"]["decoder_uguale"]}, ensure_ascii=False, indent=1), flush=True)
    ok = res["checkpoint_invariato"] and all(v["finisce_col_prefill"] for v in prompts.values())
    return 0 if ok else 1


def carica_config(path: Path) -> dict:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    need = {"pacchetto", "digest_lotto", "contratto", "max_nuovi_token", "correttori", "condizioni"}
    if not need <= set(cfg):
        raise SystemExit(f"config {path}: mancano {sorted(need - set(cfg))}")
    if cfg["contratto"] != CONTRATTO or tuple(cfg["condizioni"]) != CONDIZIONI:
        raise SystemExit(f"config {path}: contratto o condizioni diversi da quelli del codice")
    if set(cfg["max_nuovi_token"]) != set(G.COMPITI) or cfg["max_nuovi_token"]["somma"] != cfg["max_nuovi_token"]["prodotto"]:
        raise SystemExit(f"config {path}: budget per compito {cfg['max_nuovi_token']}")
    return cfg


def cmd_inferenza(args) -> int:
    nel_job("inferenza")
    import torch

    if not torch.cuda.is_available():
        sys.exit("CUDA non disponibile")
    device = torch.device("cuda", 0)
    cfg_path = ROOT / args.config
    cfg = carica_config(cfg_path)
    pac = ROOT / cfg["pacchetto"]
    out = Path(args.out)
    provenance.refuse_existing(out)
    man = json.loads((pac / "manifest.json").read_text(encoding="utf-8"))
    lot_files = file_insieme(pac)
    if man["digest_lotto"] != cfg["digest_lotto"] or digest_file(pac, lot_files) != cfg["digest_lotto"]:
        raise SystemExit("lotto: digest diverso da quello registrato nella config")
    if correttori() != cfg["correttori"]:
        raise SystemExit("correttori diversi da quelli registrati nella config")
    rows = ingressi_con_compito(pac)
    models = carica_modelli(device)
    riscalda(models, pac / "prova", ingressi_con_compito(pac / "prova"), device)
    t_start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    t0 = time.time()
    preds, prompts = esegui(models, pac, rows, lambda r: cfg["max_nuovi_token"][r["compito"]], device)
    gen_s = time.time() - t0
    peak = torch.cuda.max_memory_allocated(device)
    ck_end = controlla_checkpoint(models["cartella_checkpoint"])
    out.mkdir(parents=True)
    scrivi_jsonl(out / "predizioni.jsonl", preds)
    res = {**identita_job(), "config": {"file": str(args.config), "sha256": provenance.sha256_file(cfg_path), **cfg},
           "pacchetto": str(pac), "digest_lotto_verificato": True, "correttori_verificati": True,
           "batch": 1, "greedy": True, "inizio": t_start, "generazione_s": round(gen_s, 1),
           "memoria_picco_allocata_byte": int(peak),
           "modelli": {k: models[k] for k in ("controlli", "checkpoint", "decoder_uguale", "caricamento_s", "violetto_snapshot")},
           "precisione": models["info"]["precisione"], "checkpoint_fine": ck_end,
           "checkpoint_invariato": ck_end["adapter_sha256"] == models["checkpoint"]["adapter_sha256"]
           and ck_end["mtime_ns"] == models["checkpoint"]["mtime_ns"],
           "prompt_effettivi": prompts, "generazioni": len(preds),
           "al_limite": dict(Counter(f"{p['condizione']}" for p in preds if not p["eos"]))}
    provenance.write_new_json(out / "inferenza.json", res)
    print(f"inferenza: {len(preds)} generazioni in {gen_s:.0f} s; al limite {res['al_limite']}; "
          f"checkpoint invariato {res['checkpoint_invariato']} -> {out}", flush=True)
    ok = res["checkpoint_invariato"] and all(v["finisce_col_prefill"] for v in prompts.values())
    return 0 if ok else 1


# ---------------------------------------------------------------- punteggio (CPU)

def frazione(n: int, d: int) -> str:
    return f"{n}/{d}"


def statistiche(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0}
    return {"n": len(vals), "media": round(statistics.mean(vals), 4), "mediana": round(statistics.median(vals), 4),
            "min": round(min(vals), 4), "max": round(max(vals), 4), "somma": round(sum(vals), 4)}


def cmd_punteggio(args) -> int:
    nel_job("punteggio")
    cfg_path = ROOT / args.config
    cfg = carica_config(cfg_path)
    pac = ROOT / cfg["pacchetto"]
    inf_dir = Path(args.inferenza)
    out = Path(args.out)
    provenance.refuse_existing(out)
    if digest_file(pac, file_insieme(pac)) != cfg["digest_lotto"]:
        raise SystemExit("lotto: digest diverso da quello registrato")
    if correttori() != cfg["correttori"]:
        raise SystemExit("correttori diversi da quelli registrati")
    inf = json.loads((inf_dir / "inferenza.json").read_text(encoding="utf-8"))
    key = {k["id"]: k for k in leggi_jsonl(pac / "chiave.jsonl")}
    istanze = {x["istanza"]: x for x in leggi_jsonl(pac / "istanze.jsonl")}
    preds = leggi_jsonl(inf_dir / "predizioni.jsonl")
    seen = Counter((p["id"], p["condizione"]) for p in preds)
    expected = {(i, c) for i in key for c in CONDIZIONI}
    if set(seen) != expected or any(v != 1 for v in seen.values()):
        raise SystemExit(f"predizioni: {len(set(seen) - expected)} inattese, {len(expected - set(seen))} mancanti, "
                         f"{sum(v > 1 for v in seen.values())} duplicate")
    per_id = []
    for p in sorted(preds, key=lambda p: (key[p["id"]]["posizione"], CONDIZIONI.index(p["condizione"]))):
        k = key[p["id"]]
        e = C.valuta(k["compito"], p["testo"], k["risposta"])
        per_id.append({"id": p["id"], "condizione": p["condizione"], "istanza": k["istanza"], "compito": k["compito"],
                       "coppia": k["coppia"], "variante": k["variante"], "domanda": k["domanda"], "risposta": k["risposta"],
                       "esito": e["esito"], "motivo": e["motivo"], "estratta": e["estratta"], "valore": e["valore"],
                       "arresto": p["arresto"], "token_generati": p["token_generati"], "token_prompt": p["token_prompt"],
                       "tempo_s": p["tempo_s"], "ttft_s": p["ttft_s"], "testo": p["testo"]})
    ok = {(r["id"], r["condizione"]): r["esito"] == "corretto" for r in per_id}
    tabella = {}
    for t in G.COMPITI:
        for c in CONDIZIONI:
            rs = [r for r in per_id if r["compito"] == t and r["condizione"] == c]
            tabella[f"{t}/{c}"] = {"corretti": sum(r["esito"] == "corretto" for r in rs), "totale": len(rs),
                                   "esiti": dict(Counter(r["esito"] for r in rs)),
                                   "motivi_non_interpretabili": dict(Counter(r["motivo"].split(" (")[0] for r in rs
                                                                             if r["esito"] == "non interpretabile")),
                                   "al_limite": sum(r["arresto"] == "limite" for r in rs)}
    def principale(compiti: tuple[str, ...]) -> dict:
        ids = [i for i, k in key.items() if k["compito"] in compiti]
        T = {i for i in ids if ok[(i, "trascritta")]}
        F_ = {i for i in ids if ok[(i, "figura")]}
        N = {i for i in ids if ok[(i, "neutra")]}
        return {"totale": len(ids), "trascritta": len(T), "figura": len(F_), "neutra": len(N),
                "figura_fra_risolti_trascritta": frazione(len(T & F_), len(T)),
                "trascritta_fra_risolti_figura": frazione(len(F_ & T), len(F_)),
                "solo_figura": len(F_ - T), "solo_trascritta": len(T - F_), "entrambe": len(T & F_),
                "nessuna": len(set(ids) - T - F_), "neutra_fra_risolti_figura": frazione(len(N & F_), len(F_)),
                "id_entrambe": sorted(T & F_), "id_solo_figura": sorted(F_ - T)}
    main = {"algebra": principale(("somma", "prodotto")), "somma": principale(("somma",)),
            "prodotto": principale(("prodotto",)), "lettura": principale(("lettura",))}
    pairs = defaultdict(dict)
    for i, k in key.items():
        if k["coppia"]:
            pairs[k["coppia"]][k["variante"]] = i
    value = {(r["id"], r["condizione"]): r["valore"] for r in per_id}
    coppie = {}
    for grp, comp in (("algebra", ("somma", "prodotto")), ("lettura", ("lettura",))):
        ps = {c: v for c, v in pairs.items() if key[v["a"]]["compito"] in comp}
        coppie[grp] = {"coppie": len(ps)}
        for c in CONDIZIONI:
            both = [p for p, v in ps.items() if ok[(v["a"], c)] and ok[(v["b"], c)]]
            changed = [p for p, v in ps.items() if value[(v["a"], c)] is not None and value[(v["b"], c)] is not None
                       and value[(v["a"], c)] != value[(v["b"], c)]]
            coppie[grp][c] = {"entrambe_corrette": frazione(len(both), len(ps)), "coppie_entrambe": sorted(both),
                              "risposta_cambiata": frazione(len(changed), len(ps))}
    costo = {}
    for c in CONDIZIONI:
        for grp in ("lettura", "algebra"):
            rs = [r for r in per_id if r["condizione"] == c and gruppo(r["compito"]) == grp]
            dec = [(r["token_generati"] / (r["tempo_s"] - r["ttft_s"])) for r in rs
                   if r["ttft_s"] is not None and r["tempo_s"] > r["ttft_s"] and r["token_generati"] > 1]
            costo[f"{c}/{grp}"] = {"token_prompt": statistiche([r["token_prompt"] for r in rs]),
                                   "token_generati": statistiche([r["token_generati"] for r in rs]),
                                   "tempo_s": statistiche([r["tempo_s"] for r in rs]),
                                   "ttft_s": statistiche([r["ttft_s"] for r in rs if r["ttft_s"] is not None]),
                                   "token_al_secondo_dopo_il_primo": statistiche(dec)}
    esposte = sorted(x["istanza"] for x in istanze.values() if x["esposizione"].get("vista_da_c3"))
    res = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT),
           "config": {"file": str(args.config), "sha256": provenance.sha256_file(cfg_path)},
           "inferenza": {"cartella": str(inf_dir), "job_id": inf.get("job_id"), "codice": inf.get("codice"),
                         "gpu": inf.get("gpu"), "generazione_s": inf.get("generazione_s"),
                         "checkpoint_invariato": inf.get("checkpoint_invariato"),
                         "predizioni_sha256": provenance.sha256_file(inf_dir / "predizioni.jsonl")},
           "digest_lotto": cfg["digest_lotto"], "max_nuovi_token": cfg["max_nuovi_token"],
           "tabella": tabella, "principale": main, "coppie": coppie, "costo": costo,
           "istanze_con_geometria_vista_da_c3": esposte}
    out.mkdir(parents=True)
    scrivi_jsonl(out / "per_id.jsonl", per_id)
    provenance.write_new_json(out / "punteggio.json", res)
    (out / "tabelle.md").write_text(tabelle_md(res, per_id, key), encoding="utf-8")
    tavola(pac, per_id, key, istanze, out / "tavola.png")
    print(tabelle_md(res, per_id, key), flush=True)
    return 0


def tabelle_md(res: dict, per_id: list[dict], key: dict) -> str:
    L = ["| compito | figura | neutra | trascritta |", "|---|---|---|---|"]
    for t in G.COMPITI:
        cells = []
        for c in CONDIZIONI:
            x = res["tabella"][f"{t}/{c}"]
            extra = []
            ni = x["esiti"].get("non interpretabile", 0)
            if ni:
                extra.append(f"{ni} non interpr.")
            if x["al_limite"]:
                extra.append(f"{x['al_limite']} al limite")
            cells.append(f"{x['corretti']}/{x['totale']}" + (f" ({', '.join(extra)})" if extra else ""))
        L.append(f"| {t} | " + " | ".join(cells) + " |")
    L += ["", "| insieme | risolti con le premesse | anche con la figura | risolti con la figura | anche con le premesse | solo figura | neutra fra i risolti con la figura |",
          "|---|---|---|---|---|---|---|"]
    for g in ("algebra", "somma", "prodotto", "lettura"):
        m = res["principale"][g]
        L.append(f"| {g} | {m['trascritta']}/{m['totale']} | {m['figura_fra_risolti_trascritta']} | {m['figura']}/{m['totale']} "
                 f"| {m['trascritta_fra_risolti_figura']} | {m['solo_figura']} | {m['neutra_fra_risolti_figura']} |")
    L += ["", "| coppie | figura: entrambe | neutra: entrambe | trascritta: entrambe | figura: risposta cambiata |",
          "|---|---|---|---|---|"]
    for g in ("algebra", "lettura"):
        x = res["coppie"][g]
        L.append(f"| {g} ({x['coppie']}) | {x['figura']['entrambe_corrette']} | {x['neutra']['entrambe_corrette']} "
                 f"| {x['trascritta']['entrambe_corrette']} | {x['figura']['risposta_cambiata']} |")
    L += ["", "| condizione/compiti | token prompt (media) | token generati (media; max) | tempo s (media; totale) | primo token s (media) | token/s dopo il primo (mediana) |",
          "|---|---|---|---|---|---|"]
    for k, x in res["costo"].items():
        if not x["token_prompt"].get("n"):
            continue
        L.append(f"| {k} | {x['token_prompt']['media']:.0f} | {x['token_generati']['media']:.1f}; {x['token_generati']['max']:.0f} "
                 f"| {x['tempo_s']['media']:.2f}; {x['tempo_s']['somma']:.1f} | {x['ttft_s'].get('media', 0):.3f} "
                 f"| {x['token_al_secondo_dopo_il_primo'].get('mediana', 0):.1f} |")
    return "\n".join(L) + "\n"


def tavola(pac: Path, per_id: list[dict], key: dict, istanze: dict, path: Path) -> None:
    """Tavola delle coppie controfattuali algebriche: le due figure e, per condizione, la risposta estratta."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    pairs = defaultdict(dict)
    for k in key.values():
        if k["coppia"] and k["compito"] != "lettura":
            pairs[k["coppia"]][k["variante"]] = k
    names = sorted(pairs)
    if not names:
        return
    by = {(r["id"], r["condizione"]): r for r in per_id}
    fig, axes = plt.subplots(len(names), 3, figsize=(15, 4.2 * len(names)), gridspec_kw={"width_ratios": [1, 1, 1.6]})
    for row, name in zip(axes, names):
        for ax, var in zip(row[:2], ("a", "b")):
            k = pairs[name][var]
            ax.imshow(Image.open(pac / k["immagine"]))
            ax.set_title(f"{k['istanza']} ({var}) gold {k['risposta']}", fontsize=10)
            ax.axis("off")
        a, b = pairs[name]["a"], pairs[name]["b"]
        lines = [f"{name}: {a['compito']}, tipo {a['tipo_controfattuale']}", ""]
        for c in CONDIZIONI:
            ra, rb = by[(a["id"], c)], by[(b["id"], c)]
            fmt = lambda r: f"{r['estratta']!s:.18}{' ✓' if r['esito'] == 'corretto' else ' ✗'}{' [lim]' if r['arresto'] == 'limite' else ''}"
            lines.append(f"{c:10} a: {fmt(ra)}   b: {fmt(rb)}")
        row[2].text(0.0, 0.9, "\n".join(lines), family="monospace", fontsize=9, va="top")
        row[2].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=60)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepara")
    p.add_argument("--out", default=PACCHETTO)
    p.add_argument("--corpus", default=CORPUS_V4)
    p.add_argument("--selezione", default=SELEZIONE_C3)
    p.add_argument("--insiemi", default=COPPIE_PILOTA)
    p.add_argument("--senza-indici", action="store_true", help="solo per una prova locale: esposizione non controllata")
    p.set_defaults(func=cmd_prepara)
    p = sub.add_parser("verifica")
    p.add_argument("--pacchetto", default=PACCHETTO)
    p.add_argument("--out")
    p.set_defaults(func=cmd_verifica)
    p = sub.add_parser("prova")
    p.add_argument("--pacchetto", default=PACCHETTO)
    p.add_argument("--out", required=True)
    p.add_argument("--max-nuovi", type=int, default=2048)
    p.set_defaults(func=cmd_prova)
    p = sub.add_parser("inferenza")
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_inferenza)
    p = sub.add_parser("punteggio")
    p.add_argument("--config", required=True)
    p.add_argument("--inferenza", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_punteggio)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
