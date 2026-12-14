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
  costo, tavola di esempi e rapporto. Prima di scrivere controlla la corrispondenza fra la config richiesta, il manifest
  dell'inferenza e le predizioni effettive (`corrispondenza_inferenza`): digest della config e del lotto, correttori,
  condizioni, ID e budget di ogni riga; altrimenti rifiuta.
- `chiavi --out J` (CPU): chiavi effettive della prova tecnica del pacchetto storico, che registrava la posizione al
  posto della chiave (scheda §28.10); il pacchetto si legge soltanto.
- `nt-ingressi`, `nt-inferenza`, `nt-punteggio` (CPU, GPU, CPU): la condizione neutra_trascritta, cioè C3 con la bianca
  della condizione neutra e il testo integrale della trascritta, sulle 32 domande algebriche registrate in CONFIG_NT;
  figura, neutra e trascritta dai grezzi archiviati del job 32730. Con `--config CONFIG_THINK` la stessa condizione
  col `<think>` aperto (neutra_trascritta_think, scheda §28.11): stessi ingressi e stesso prompt del job 32771 tranne il
  prefill, `<think>` invece di `<think></think>`; nel punteggio anche neutra_trascritta dai grezzi del job 32771. Con
  `--config CONFIG_TT` Violetto congelato sulla trascritta col `<think>` aperto (trascritta_think, scheda §28.12): solo
  il testo della trascritta, senza immagine, e il prompt della trascritta del job 32730 col prefill `<think>`; nel
  punteggio anche neutra_trascritta e neutra_trascritta_think dai grezzi dei job 32771 e 32774, col quadro 2×2 prompt
  (chiuso o aperto) × percorso visivo (Violetto o C3 con la neutra).
- `collaudo-caricamento --out J` (GPU): collaudo del percorso comune con C3 caricato da solo. Controlla impronta,
  config e precisioni, poi genera CVYDP/figura a batch 1 e confronta i token, EOS compreso, col job 32730; il prompt
  di Violetto di QJY3U col `<think>` aperto si confronta col job 32777 (COLLAUDO).

**Caricamento.** C3 di riferimento con limite_vl.riferimento_c3.carica: checkpoint 32194/3.605, config e precisioni
della valutazione scientifica, costruito col percorso del trainer, limite_vl.caricamento.costruisci. Violetto si carica
con caricamento.carica_violetto e il processore con caricamento.processore. carica_modelli carica entrambi i modelli
salvo richiesta diversa, e i risultati registrano i residenti (`modelli.residenti`) con cui vale il picco di memoria.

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
from limite_vl import algebra_grafico as G  # noqa: E402
from limite_vl import algebra_grafico_correttore as C  # noqa: E402
from limite_vl import algebra_grafico_verifica as VF  # noqa: E402
from limite_vl import caricamento, cieco, pilota1, provenance, synth, synth_check  # noqa: E402
from limite_vl import riferimento_c3 as R  # noqa: E402

CONDIZIONI = ("figura", "neutra", "trascritta")
CONTRATTO = "f1-prefill-vuoto"
CONTRATTO_THINK = "f1-think-aperto"  # solo inferenza (§28.11): il prompt apre il ragionamento, il modello lo chiude
# Prefill dopo il prompt di generazione: ragionamento vuoto e chiuso (pilota1_dati.CONTRATTI) oppure aperto, nel formato
# di Violetto senza a capo.
PREFILL = {CONTRATTO: "<think></think>", CONTRATTO_THINK: "<think>"}
# Testo del turno dell'assistente che precede la generazione, dato al correttore davanti al testo generato. Col prefill
# vuoto il ragionamento è già chiuso e si valuta il testo generato, come nei job 32731 e 32772. Col <think> aperto si
# valuta «<think>» + testo: conta solo il testo dopo l'ultimo </think>, e un ragionamento mai chiuso resta senza risposta
# finale (regola del §7.4).
PREFISSO_CORRETTORE = {CONTRATTO: "", CONTRATTO_THINK: "<think>"}
FINE_PROMPT = "<|im_start|>assistant\n"  # il prefill segue subito il prompt di generazione del template
CONDIZIONI_VIOLETTO = ("trascritta", "trascritta_think")  # solo testo: Violetto congelato, senza encoder
THINK_END_ID = 151666  # </think>, token aggiunto non speciale di Violetto (processing.THINK_TOKENS)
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
    """Istanze (base e varianti) con compiti, punto letto, legame con l'origine e chiave del generatore: quella
    conservata da componi all'accettazione (chiavi_prova, chiavi_basi), non la posizione nell'insieme. Una variante ha la
    chiave della sua base col tipo di controfattuale."""
    rows = []
    if prova:
        for i, ist in enumerate(lotto["prova"]):
            rows.append({"istanza": f"{prefisso}-{i:02d}", "ruolo_istanza": "base", "origine": None, "tipo_controfattuale": None,
                         "ist": ist, "compiti": list(G.COMPITI), "ruolo_letto": G.RUOLI[i % 4], "indice_base": i,
                         "chiave_generatore": lotto["chiavi_prova"][i]})
        return rows
    for i, ist in enumerate(lotto["basi"]):
        tipo = lotto["varianti"].get(i, (None, None))[0]
        bid = f"{prefisso}-{i:02d}"
        common = {"compiti": ["lettura", G.compito_base(i)], "ruolo_letto": G.ruolo_letto(i, tipo), "indice_base": i,
                  "tipo_controfattuale": tipo}
        key = lotto["chiavi_basi"][i]
        rows.append({"istanza": bid, "ruolo_istanza": "base", "origine": None, "ist": ist, "chiave_generatore": key, **common})
        if tipo:
            rows.append({"istanza": f"{bid}v", "ruolo_istanza": "variante", "origine": bid, "ist": lotto["varianti"][i][1],
                         "chiave_generatore": f"{key}/{tipo}", **common})
    return rows


def scrivi_insieme(root: Path, rows: list[dict], rese: Rese, idx: dict | None, seed_text: str) -> dict:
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
            "compiti": r["compiti"], "ruolo_letto": r["ruolo_letto"], "chiave_generatore": r["chiave_generatore"],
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
    counts = scrivi_insieme(out, righe_istanze(lotto, "ag1", prova=False), rese, idx, SEME_ID)
    counts_prova = scrivi_insieme(out / "prova", righe_istanze(lotto, "ag1-prova", prova=True), rese, idx,
                                  SEME_ID + "/prova")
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
                         "scarti": lotto["scarti"], "chiave_stile_controllo": lotto["chiave_stile_controllo"]},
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


# ---------------------------------------------------------------- chiavi effettive del pacchetto storico (CPU)

def integrita_pacchetto(pac: Path, man: dict) -> dict:
    """sha256 di ogni file del manifest, elenco completo e digest del lotto e della prova ricalcolati dai file."""
    digests = {"digest_lotto": digest_file(pac, file_insieme(pac)), "digest_prova": digest_file(pac, file_insieme(pac, "prova"))}
    return {"sha256_dei_file": all(provenance.sha256_file(pac / r) == s for r, s in man["file"].items()),
            "file_elencati": sorted(man["file"]) == sorted(file_insieme(pac) + file_insieme(pac, "prova")),
            "digest_ricalcolati": digests, "digest_uguali_al_manifest": digests == {k: man[k] for k in digests}}


def campi_specifica(a: dict, b: dict) -> dict[str, bool]:
    """Confronto per parti di due specifiche: punti per ruolo, lettere per ruolo, nomi, coefficienti, stile."""
    return {"punti_per_ruolo": a["punti"] == b["punti"], "lettere_per_ruolo": a["lettere"] == b["lettere"],
            "nomi": (a["nome_parabola"], a["nome_retta"]) == (b["nome_parabola"], b["nome_retta"]),
            "coefficienti": a["coefficienti"] == b["coefficienti"], "stile": a["stile"] == b["stile"],
            "specifica_intera": a == b}


def cmd_chiavi(args) -> int:
    """Chiavi effettive delle istanze della prova tecnica del pacchetto storico (job 32727, usate dal job 32728), che
    registrava la posizione («prova-<i>») invece della chiave. Il pacchetto si legge soltanto: integrità e digest si
    controllano all'inizio e alla fine. La composizione si rifà col codice corrente (stessi indici e stessa validazione
    di `prepara`), che conserva la chiave all'accettazione; ogni chiave deve rigenerare la specifica archiviata (punti,
    ruoli, lettere, nomi, coefficienti e stile). Controllo indipendente da componi: fra tutte le chiavi tentate
    («prova-00000» … tentativi_prova − 1) una sola rigenera ciascuna specifica. Si confrontano anche le figure ridisegnate
    (informativo) e, per il lotto, istanze e chiavi esportate, che non devono cambiare."""
    nel_job("chiavi")
    pac = ROOT / args.pacchetto if not Path(args.pacchetto).is_absolute() else Path(args.pacchetto)
    out = Path(args.out)
    provenance.refuse_existing(out)
    cfg = carica_config(ROOT / args.config)
    man = json.loads((pac / "manifest.json").read_text(encoding="utf-8"))
    registrati = {"digest_lotto": cfg["digest_lotto"], "digest_prova": cfg["provenienza"]["digest_prova"]}
    inizio = integrita_pacchetto(pac, man)
    t0 = time.time()
    idx = indici(args)
    rese = Rese()
    lotto = G.componi(rese.valida, escluse=idx["escluse"])
    t_comp = time.time() - t0
    arch_lot = {x["istanza"]: x for x in leggi_jsonl(pac / "istanze.jsonl")}
    arch_prova = {x["istanza"]: x for x in leggi_jsonl(pac / "prova" / "istanze.jsonl")}
    rows_lot = righe_istanze(lotto, "ag1", prova=False)
    rows_prova = righe_istanze(lotto, "ag1-prova", prova=True)
    lotto_res = {
        "istanze": len(rows_lot), "stesse_istanze": sorted(r["istanza"] for r in rows_lot) == sorted(arch_lot),
        "specifiche_uguali": all(r["istanza"] in arch_lot and G.specifica(r["ist"]) == arch_lot[r["istanza"]]["specifica"]
                                 for r in rows_lot),
        "chiavi_esportate_uguali": all(r["istanza"] in arch_lot
                                       and r["chiave_generatore"] == arch_lot[r["istanza"]]["chiave_generatore"]
                                       for r in rows_lot)}
    regen_basi = []
    for r in rows_lot:
        if r["ruolo_istanza"] != "base":
            continue
        if r["chiave_generatore"] == "controllo":
            st = G.stile(synth.rng_for(f"{G.FAMIGLIA}/{lotto['chiave_stile_controllo']}"))
            ok = st == arch_lot[r["istanza"]]["specifica"]["stile"]
        else:
            ist = G.campiona(r["chiave_generatore"], asse_y=True if r["tipo_controfattuale"] == "pendenza" else None)
            ok = ist is not None and G.specifica(ist) == arch_lot[r["istanza"]]["specifica"]
        regen_basi.append(ok)
    lotto_res["basi_rigenerate_dalla_chiave"] = frazione(sum(regen_basi), len(regen_basi))
    lotto_res["chiave_stile_controllo"] = lotto["chiave_stile_controllo"]
    tentate = {}
    for j in range(lotto["tentativi_prova"]):
        ist = G.campiona(f"prova-{j:05d}")
        if ist is not None:
            tentate[f"prova-{j:05d}"] = G.specifica(ist)
    corr = []
    for r in rows_prova:
        a = arch_prova.get(r["istanza"])
        if a is None:
            corr.append({"istanza": r["istanza"], "archiviata": False})
            continue
        regen = G.campiona(r["chiave_generatore"])
        spec = G.specifica(regen) if regen is not None else None
        png_ok = None
        if regen is not None:
            image, _ = G.rendi(regen)
            png_ok = sha_byte(synth.png_bytes(image)) == a["sha256_png"]
        corr.append({"istanza": r["istanza"], "chiave_archiviata": a["chiave_generatore"],
                     "chiave_effettiva": r["chiave_generatore"],
                     "composta_uguale_all_archiviata": G.specifica(r["ist"]) == a["specifica"],
                     "rigenerata_dalla_chiave": campi_specifica(spec, a["specifica"]) if spec else None,
                     "digest_geometria_uguale": regen is not None and G.digest_geometria(regen) == a["digest_geometria"],
                     "chiavi_tentate_che_rigenerano": [k for k, s in tentate.items() if s == a["specifica"]],
                     "png_ridisegnato_uguale": png_ok})
    fine = integrita_pacchetto(pac, man)
    ok_prova = (len(corr) == len(arch_prova) == G.Piano().prova
                and all(c.get("composta_uguale_all_archiviata") and c["rigenerata_dalla_chiave"]
                        and all(c["rigenerata_dalla_chiave"].values()) and c["digest_geometria_uguale"]
                        and c["chiavi_tentate_che_rigenerano"] == [c["chiave_effettiva"]] for c in corr))
    ok_pac = all(x["sha256_dei_file"] and x["file_elencati"] and x["digest_uguali_al_manifest"]
                 and x["digest_ricalcolati"] == registrati for x in (inizio, fine))
    ok_lot = (lotto_res["stesse_istanze"] and lotto_res["specifiche_uguali"] and lotto_res["chiavi_esportate_uguali"]
              and all(regen_basi))
    res = {"job_id": os.environ.get("SLURM_JOB_ID"), "nodo": platform.node(), "codice": provenance.code_identity(ROOT),
           "comando": sys.argv, "versioni": {"python": platform.python_version(), **versioni_librerie()},
           "pacchetto": str(pac), "digest_registrati": registrati, "integrita_inizio": inizio, "integrita_fine": fine,
           "composizione_s": round(t_comp, 1), "tentativi_prova": lotto["tentativi_prova"],
           "tentativi_basi": lotto["tentativi_basi"], "lotto": lotto_res, "prova": corr,
           "esito": "conforme" if ok_prova and ok_pac and ok_lot else "non conforme",
           "esiti_parziali": {"pacchetto_invariato": ok_pac, "lotto_invariato": ok_lot, "chiavi_della_prova": ok_prova}}
    provenance.write_new_json(out, res)
    print(f"pacchetto invariato {ok_pac} (digest {registrati}); lotto invariato {ok_lot} {json.dumps(lotto_res)}", flush=True)
    for c in corr:
        print(f"  {c['istanza']}: archiviata {c.get('chiave_archiviata')} -> effettiva {c.get('chiave_effettiva')}; "
              f"rigenerata {c.get('rigenerata_dalla_chiave')}; png uguale {c.get('png_ridisegnato_uguale')}; "
              f"chiavi che la rigenerano {c.get('chiavi_tentate_che_rigenerano')}", flush=True)
    print(f"chiavi: {res['esito']} -> {out}", flush=True)
    return 0 if res["esito"] == "conforme" else 1


# ---------------------------------------------------------------- modelli e generazione (GPU)

MODELLI = ("c3", "violetto")  # residenti in tutti i job registrati del pilota (32728-32777)


def carica_modelli(device, modelli: tuple[str, ...] = MODELLI) -> dict:
    """I modelli richiesti, residenti insieme sul dispositivo:
    - "c3": C3 di riferimento al passo 3.605 con l'encoder BF16 e i proiettori FP32 (riferimento_c3.carica: sha256
      dell'adapter, architettura, config registrata, config della condizione BF16 del §24 col sha256 registrato nel §25,
      precisioni effettive), col percorso comune di caricamento.costruisci;
    - "violetto": Violetto congelato per le condizioni di solo testo (caricamento.carica_violetto, lo snapshot del decoder
      di C3).
    Il processore viene sempre dal percorso comune (con C3 quello di costruisci, senza caricamento.processore). Il
    default carica entrambi, come tutti i job registrati, i cui picchi di memoria valgono con entrambi i modelli
    residenti. `residenti` registra i modelli caricati e va nei risultati (registro_modelli); il confronto fra i due
    decoder (decoder_uguale) si fa solo con entrambi residenti, altrimenti è None."""
    if not modelli or set(modelli) - set(MODELLI) or len(set(modelli)) != len(modelli):
        raise ValueError(f"modelli {modelli!r}, ammessi {MODELLI}")
    out = {"residenti": [m for m in MODELLI if m in modelli], "violetto_snapshot": str(caricamento.snapshot_violetto())}
    load_s = 0.0  # costruzione dei modelli, senza i controlli di checkpoint e config che la precedono
    if "c3" in modelli:
        ref = R.carica(device)
        out.update(c3=ref["modello"], processor=ref["processore"], info=ref["info"], cfg=ref["cfg"],
                   controlli=ref["controlli"], checkpoint=ref["checkpoint"], cartella_checkpoint=ref["cartella"],
                   precisione_effettiva=ref["precisione_effettiva"])
        load_s += ref["costruzione_s"]
    else:
        out["processor"] = caricamento.processore("siglip2")
    if "violetto" in modelli:
        t1 = time.time()
        out["violetto"] = caricamento.carica_violetto(device)
        load_s += time.time() - t1
    out["decoder_uguale"] = decoder_uguale(out["c3"], out["violetto"]) if len(out["residenti"]) == 2 else None
    out["caricamento_s"] = round(load_s, 1)
    return out


def registro_modelli(models: dict) -> dict:
    """Sezione `modelli` dei risultati: controlli, checkpoint, confronto dei decoder, caricamento, snapshot di Violetto e
    modelli residenti durante la misura (il picco di memoria vale con quelli)."""
    return {k: models.get(k) for k in ("controlli", "checkpoint", "decoder_uguale", "caricamento_s", "violetto_snapshot",
                                       "residenti")}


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


def esempio_c3(proc, data: bytes, testo: str, contratto: str = CONTRATTO):
    """Prompt di generazione di C3 (immagine alla risoluzione nativa e testo) col prefill del contratto. Col prefill vuoto
    è pilota1_dati.esempio; col <think> aperto cambia solo il prefill in coda (stessi messaggi, immagine e patch)."""
    from limite_vl import pilota1_dati as D
    from limite_vl.processing import exact_patches

    if contratto == CONTRATTO:
        return D.esempio(proc, data, testo, None, CONTRATTO)
    image = D.immagine(data)
    return proc.encode(D.messaggi(testo, None, contratto), [image], max_patches=exact_patches(image.height, image.width),
                       add_generation_prompt=True, prefill=PREFILL[contratto])


def esempio_violetto(proc, testo: str, contratto: str = CONTRATTO):
    """Prompt di generazione di Violetto (solo testo, senza immagine) col prefill del contratto."""
    return proc.encode([{"role": "user", "content": [{"type": "text", "text": testo}]}], [],
                       add_generation_prompt=True, prefill=PREFILL[contratto])


def lotto_modello(models: dict, root: Path, row: dict, device, contratto: str = CONTRATTO) -> tuple:
    """(modello, batch sul device, chiavi immagine) per un ingresso, col prefill del contratto: Violetto per le
    condizioni di solo testo (CONDIZIONI_VIOLETTO), C3 per quelle con l'immagine."""
    if row["condizione"] in CONDIZIONI_VIOLETTO and row.get("immagine") is not None:
        raise ValueError(f"{row['id']}/{row['condizione']}: condizione di solo testo con un'immagine")
    serve = "violetto" if row["condizione"] in CONDIZIONI_VIOLETTO else "c3"
    if models.get(serve) is None:
        raise ValueError(f"{row['id']}/{row['condizione']}: serve {serve}, residenti {models.get('residenti')}")
    from limite_vl.generation import left_pad

    proc = models["processor"]
    if row["condizione"] in CONDIZIONI_VIOLETTO:
        ex = esempio_violetto(proc, row["testo"], contratto)
        return models["violetto"], {k: t.to(device) for k, t in left_pad([ex]).items()}, False
    ex = esempio_c3(proc, (root / row["immagine"]).read_bytes(), row["testo"], contratto)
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


def esegui(models: dict, root: Path, rows: list[dict], budget, device, log_every: int = 10,
           condizioni: tuple[str, ...] = CONDIZIONI, contratto: str = CONTRATTO) -> tuple[list[dict], dict]:
    """Generazioni per gli ingressi `rows` (con compito), alternando le condizioni, col prefill del contratto; prompt
    effettivi registrati."""
    tok = models["processor"].tokenizer
    by_id = defaultdict(dict)
    for r in rows:
        by_id[r["id"]][r["condizione"]] = r
    ids = list(dict.fromkeys(r["id"] for r in rows))
    preds, prompts = [], {}
    t0 = time.time()
    n = len(condizioni)
    for k, i in enumerate(ids):
        order = list(condizioni[k % n:]) + list(condizioni[: k % n])
        for cond in order:
            r = by_id[i][cond]
            model, batch, img = lotto_modello(models, root, r, device, contratto)
            max_new = budget(r)
            res = genera(model, batch, img, max_new, tok)
            key = f"{cond}/{r['compito']}"
            if key not in prompts:
                text = prompt_testo(tok, batch["input_ids"][0].tolist())
                prompts[key] = {"id": i, "prompt": text, "finisce_col_prefill": text.endswith(FINE_PROMPT + PREFILL[contratto])}
            preds.append({"id": i, "condizione": cond, "max_nuovi_token": max_new, **res})
        if (k + 1) % log_every == 0:
            print(f"  {k + 1}/{len(ids)} ID, {time.time() - t0:.0f} s", flush=True)
    return preds, prompts


def riscalda(models: dict, root: Path, rows: list[dict], device, contratto: str = CONTRATTO) -> None:
    """Una generazione breve per condizione prima delle misure (non registrata)."""
    seen = set()
    for r in rows:
        if r["condizione"] in seen:
            continue
        seen.add(r["condizione"])
        model, batch, img = lotto_modello(models, root, r, device, contratto)
        genera(model, batch, img, 8, models["processor"].tokenizer)


def identita_job() -> dict:
    import torch
    import transformers

    return {"job_id": os.environ.get("SLURM_JOB_ID"), "nodo": platform.node(), "codice": provenance.code_identity(ROOT),
            "comando": sys.argv, "gpu": caricamento.gpu(),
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
    ck_end = R.controlla_checkpoint(models["cartella_checkpoint"])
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
           "modelli": registro_modelli(models),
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
    ck_end = R.controlla_checkpoint(models["cartella_checkpoint"])
    out.mkdir(parents=True)
    scrivi_jsonl(out / "predizioni.jsonl", preds)
    res = {**identita_job(), "config": {"file": str(args.config), "sha256": provenance.sha256_file(cfg_path), **cfg},
           "pacchetto": str(pac), "digest_lotto_verificato": True, "correttori_verificati": True,
           "batch": 1, "greedy": True, "inizio": t_start, "generazione_s": round(gen_s, 1),
           "memoria_picco_allocata_byte": int(peak),
           "modelli": registro_modelli(models),
           "precisione": models["info"]["precisione"], "checkpoint_fine": ck_end,
           "checkpoint_invariato": ck_end["adapter_sha256"] == models["checkpoint"]["adapter_sha256"]
           and ck_end["mtime_ns"] == models["checkpoint"]["mtime_ns"],
           "prompt_effettivi": prompts, "generazioni": len(preds),
           "predizioni_sha256": provenance.sha256_file(out / "predizioni.jsonl"),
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


def corrispondenza_inferenza(cfg: dict, cfg_sha: str, inf: dict, preds: list[dict], attese: dict[tuple[str, str], int],
                             preds_sha: str) -> tuple[list[str], dict]:
    """(problemi, riepilogo) fra la config richiesta, il manifest dell'inferenza e le predizioni effettive, prima di
    attribuire un punteggio alla config. `attese`: (ID, condizione) -> budget della config per il compito dell'ID.
    Nessun problema solo se:
    - digest della config: lo sha256 del file richiesto è quello registrato dall'inferenza, e il contenuto è uguale;
    - lotto: digest della config uguale a quello del manifest, verificato dall'inferenza;
    - correttori, contratto e budget per compito del manifest uguali a quelli della config;
    - condizioni: quelle della config, nel manifest e nelle predizioni;
    - ID: una sola predizione per ogni (ID, condizione) atteso, nessuna in più; generazioni del manifest = righe;
    - budget per riga: max_nuovi_token della riga uguale al budget atteso, e generazione effettiva coerente con quel
      budget (arresto su EOS con l'EOS in coda e al più max_nuovi_token token, oppure al limite con esattamente
      max_nuovi_token token);
    - prompt registrati chiusi dal prefill del contratto della config (testo e indicatore dell'inferenza) e checkpoint
      invariato durante l'inferenza;
    - sha256 delle predizioni uguale a quello del manifest, se registrato (inferenze successive al job 32730)."""
    from limite_vl.processing import EOS_ID

    bad: list[str] = []
    rec = inf.get("config") or {}
    if rec.get("sha256") != cfg_sha:
        bad.append(f"digest della configurazione: richiesta {cfg_sha}, inferenza {rec.get('sha256')}")
    content = {k: v for k, v in rec.items() if k not in ("file", "sha256")}
    if content != cfg:
        diff = sorted(k for k in set(content) | set(cfg) if content.get(k) != cfg.get(k))
        bad.append(f"contenuto della configurazione diverso da quello registrato dall'inferenza: {diff}")
    if rec.get("digest_lotto") != cfg["digest_lotto"] or inf.get("digest_lotto_verificato") is not True:
        bad.append(f"digest del lotto: config {cfg['digest_lotto']}, inferenza {rec.get('digest_lotto')} "
                   f"(verificato {inf.get('digest_lotto_verificato')})")
    for k in ("correttori", "contratto", "max_nuovi_token", "condizioni"):
        if rec.get(k) != cfg.get(k):
            bad.append(f"{k}: config {cfg.get(k)}, inferenza {rec.get(k)}")
    conds = sorted({c for _, c in attese})
    if sorted(cfg["condizioni"]) != conds:
        bad.append(f"condizioni attese {conds} diverse da quelle della config {cfg['condizioni']}")
    got = sorted({p.get("condizione") for p in preds}, key=str)
    if got != conds:
        bad.append(f"condizioni nelle predizioni {got}, attese {conds}")
    seen = Counter((p.get("id"), p.get("condizione")) for p in preds)
    extra, missing = set(seen) - set(attese), set(attese) - set(seen)
    dup = [k for k, v in seen.items() if v > 1]
    if extra or missing or dup:
        bad.append(f"ID: {len(extra)} inattesi, {len(missing)} mancanti, {len(dup)} duplicati "
                   f"(esempi {sorted(extra)[:3]} {sorted(missing)[:3]} {dup[:3]})")
    if inf.get("generazioni") != len(preds):
        bad.append(f"generazioni: manifest {inf.get('generazioni')}, predizioni {len(preds)}")
    budget_bad, gen_bad = [], []
    for p in preds:
        k = (p.get("id"), p.get("condizione"))
        if k not in attese:
            continue
        mx, ids, n = p.get("max_nuovi_token"), p.get("token_ids") or [], p.get("token_generati")
        if mx != attese[k]:
            budget_bad.append(f"{k[0]}/{k[1]}: max_nuovi_token {mx}, atteso {attese[k]}")
            continue
        eos = EOS_ID in ids
        coherent = (eos == bool(p.get("eos")) and len(ids) <= mx
                    and ((eos and p.get("arresto") == "eos" and ids.index(EOS_ID) == n == len(ids) - 1)
                         or (not eos and p.get("arresto") == "limite" and n == len(ids) == mx)))
        if not coherent:
            gen_bad.append(f"{k[0]}/{k[1]}: arresto {p.get('arresto')}, {len(ids)} token, token_generati {n}, "
                           f"max_nuovi_token {mx}")
    if budget_bad:
        bad.append(f"budget per riga diverso dalla config in {len(budget_bad)} righe: {budget_bad[:3]}")
    if gen_bad:
        bad.append(f"generazione effettiva incoerente col budget della riga in {len(gen_bad)} righe: {gen_bad[:3]}")
    prompts = inf.get("prompt_effettivi") or {}
    fine = FINE_PROMPT + PREFILL[cfg["contratto"]] if cfg.get("contratto") in PREFILL else None
    if not prompts or fine is None or not all(v.get("finisce_col_prefill") and str(v.get("prompt", "")).endswith(fine)
                                              for v in prompts.values()):
        bad.append("prompt effettivi assenti o non chiusi dal prefill del contratto")
    if inf.get("checkpoint_invariato") is not True:
        bad.append(f"checkpoint invariato durante l'inferenza: {inf.get('checkpoint_invariato')}")
    rec_sha = inf.get("predizioni_sha256")
    if rec_sha is not None and rec_sha != preds_sha:
        bad.append(f"sha256 delle predizioni {preds_sha}, nel manifest {rec_sha}")
    summary = {"config_sha256": cfg_sha, "digest_lotto": cfg["digest_lotto"], "condizioni": conds,
               "righe": len(preds), "righe_attese": len(attese),
               "budget_per_riga": dict(sorted(Counter(f"{c}/{b}" for (_, c), b in attese.items()).items())),
               "predizioni_sha256": preds_sha,
               "predizioni_sha256_nel_manifest": rec_sha if rec_sha is not None else "non registrato",
               "problemi": len(bad)}
    return bad, summary


def leggi_inferenza(cfg_path: Path, cfg: dict, inf_dir: Path, attese: dict[tuple[str, str], int]) -> tuple[dict, list[dict], dict]:
    """Manifest e predizioni di un'inferenza, dopo la corrispondenza con la config richiesta: SystemExit con l'elenco
    dei problemi se non corrispondono (prima di scrivere qualunque punteggio)."""
    inf = json.loads((inf_dir / "inferenza.json").read_text(encoding="utf-8"))
    preds = leggi_jsonl(inf_dir / "predizioni.jsonl")
    bad, summary = corrispondenza_inferenza(cfg, provenance.sha256_file(cfg_path), inf, preds, attese,
                                            provenance.sha256_file(inf_dir / "predizioni.jsonl"))
    if bad:
        raise SystemExit(f"punteggio rifiutato: l'inferenza {inf_dir} non corrisponde alla config {cfg_path}:\n- "
                         + "\n- ".join(bad))
    return inf, preds, summary


def riga_punteggio(p: dict, k: dict, prefisso: str = "") -> dict:
    """Esito di una predizione col correttore registrato, con arresto, token e tempi della generazione. `prefisso`: il
    testo del turno che precede la generazione (PREFISSO_CORRETTORE del contratto), valutato davanti al testo generato;
    la riga conserva il solo testo generato."""
    e = C.valuta(k["compito"], prefisso + p["testo"], k["risposta"])
    return {"id": p["id"], "condizione": p["condizione"], "istanza": k["istanza"], "compito": k["compito"],
            "coppia": k["coppia"], "variante": k["variante"], "domanda": k["domanda"], "risposta": k["risposta"],
            "esito": e["esito"], "motivo": e["motivo"], "estratta": e["estratta"], "valore": e["valore"],
            "arresto": p["arresto"], "token_generati": p["token_generati"], "token_prompt": p["token_prompt"],
            "tempo_s": p["tempo_s"], "ttft_s": p["ttft_s"], "testo": p["testo"]}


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
    key = {k["id"]: k for k in leggi_jsonl(pac / "chiave.jsonl")}
    istanze = {x["istanza"]: x for x in leggi_jsonl(pac / "istanze.jsonl")}
    attese = {(i, c): cfg["max_nuovi_token"][k["compito"]] for i, k in key.items() for c in cfg["condizioni"]}
    inf, preds, corrispondenza = leggi_inferenza(cfg_path, cfg, inf_dir, attese)
    per_id = [riga_punteggio(p, key[p["id"]])
              for p in sorted(preds, key=lambda p: (key[p["id"]]["posizione"], CONDIZIONI.index(p["condizione"])))]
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
           "corrispondenza": corrispondenza,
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


# ---------------------------------------------------------------- C3 con immagine neutra e premesse trascritte

CONDIZIONE_NT = "neutra_trascritta"  # C3 con la bianca della neutra e il testo integrale della trascritta
CONFIG_NT = "config/algebra_grafico/sviluppo-1-neutra-trascritta.json"
TUTTE_NT = (CONDIZIONE_NT,) + CONDIZIONI  # la nuova e le tre del job 32730, dai grezzi archiviati
CONDIZIONE_THINK = "neutra_trascritta_think"  # come neutra_trascritta, col <think> aperto (§28.11)
CONFIG_THINK = "config/algebra_grafico/sviluppo-1-neutra-trascritta-think.json"
CONDIZIONE_TT = "trascritta_think"  # Violetto sulla trascritta col <think> aperto, senza immagine (§28.12)
CONFIG_TT = "config/algebra_grafico/sviluppo-1-trascritta-think.json"
MISURE_NT = {CONDIZIONE_NT: CONTRATTO, CONDIZIONE_THINK: CONTRATTO_THINK, CONDIZIONE_TT: CONTRATTO_THINK}  # -> contratto
# Misure precedenti che la config di ciascuna misura registra (sha256 dei file) e rilegge nel punteggio.
PRECEDENTI_NT = {CONDIZIONE_NT: (), CONDIZIONE_THINK: (CONDIZIONE_NT,), CONDIZIONE_TT: (CONDIZIONE_NT, CONDIZIONE_THINK)}
CAMPI_PRECEDENTE = {"config", "config_sha256", "inferenza", "inferenza_sha256", "predizioni_sha256", "ingressi_sha256",
                    "punteggio", "per_id_sha256"}
ETICHETTE = {CONDIZIONE_TT: "trascritta_think (Violetto)", CONDIZIONE_THINK: "neutra_trascritta_think (C3)",
             CONDIZIONE_NT: "neutra_trascritta (C3)", "neutra": "neutra (C3)", "trascritta": "trascritta (Violetto)",
             "figura": "figura (C3)"}


def condizioni_nt(cond: str) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """(condizioni nell'ordine delle righe, ordine delle tabelle, condizioni del confronto appaiato) per la misura."""
    if cond == CONDIZIONE_NT:
        return TUTTE_NT, (CONDIZIONE_NT, "neutra", "trascritta", "figura"), ("neutra", "trascritta")
    if cond == CONDIZIONE_THINK:
        return ((cond, CONDIZIONE_NT) + CONDIZIONI, (cond, CONDIZIONE_NT, "neutra", "trascritta", "figura"),
                (CONDIZIONE_NT, "trascritta"))
    return ((cond, CONDIZIONE_THINK, CONDIZIONE_NT) + CONDIZIONI,
            (cond, "trascritta", CONDIZIONE_THINK, CONDIZIONE_NT, "neutra", "figura"), ("trascritta", CONDIZIONE_THINK))


def carica_config_nt(path: Path) -> dict:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    need = {"misura", "pacchetto", "digest_lotto", "contratto", "max_nuovi_token", "correttori", "condizioni",
            "ingressi", "riferimento"}
    if not need <= set(cfg):
        raise SystemExit(f"config {path}: mancano {sorted(need - set(cfg))}")
    if (cfg["misura"] not in MISURE_NT or cfg["contratto"] != MISURE_NT[cfg["misura"]]
            or cfg["condizioni"] != [cfg["misura"]]):
        raise SystemExit(f"config {path}: contratto, misura o condizioni diversi da quelli del codice")
    if cfg["contratto"] == CONTRATTO_THINK and (cfg.get("prefill") != PREFILL[CONTRATTO_THINK]
                                                or cfg.get("prefisso_correttore") != PREFISSO_CORRETTORE[CONTRATTO_THINK]):
        raise SystemExit(f"config {path}: prefill o prefisso del correttore diversi da quelli del contratto")
    mancanti = [m for m in PRECEDENTI_NT[cfg["misura"]] if not CAMPI_PRECEDENTE <= set(cfg["riferimento"].get(m) or {})]
    if mancanti:
        raise SystemExit(f"config {path}: riferimento delle misure precedenti {mancanti} assente o incompleto")
    mx = cfg["max_nuovi_token"]
    if set(mx) != set(G.ALGEBRICI) or mx["somma"] != mx["prodotto"]:
        raise SystemExit(f"config {path}: budget per compito {mx}")
    ing = cfg["ingressi"]
    ids = [i for t in G.ALGEBRICI for i in ing.get("id", {}).get(t, [])]
    immagine = None if cfg["misura"] in CONDIZIONI_VIOLETTO else "neutra"  # solo testo per Violetto
    if (ing.get("testo") != "trascritta" or "immagine" not in ing or ing["immagine"] != immagine
            or set(ing.get("id", {})) != set(G.ALGEBRICI) or len(set(ids)) != len(ids)):
        raise SystemExit(f"config {path}: regola degli ingressi o ID non validi")
    return cfg


def ids_nt(cfg: dict) -> dict[str, str]:
    """ID registrati nella config della misura -> compito."""
    return {i: t for t in G.ALGEBRICI for i in cfg["ingressi"]["id"][t]}


def ingressi_nt(root: Path, ids: list[str], cond: str = CONDIZIONE_NT) -> list[dict]:
    """Ingressi della condizione neutra_trascritta presi direttamente da ingressi.jsonl: per ogni ID il testo integrale
    della riga trascritta (premesse, domanda e formattazione) e l'immagine della riga neutra dello stesso ID, cioè la
    bianca della dimensione della figura. Nell'ordine delle posizioni della chiave, col compito; `cond` è il nome della
    condizione nelle righe (neutra_trascritta o neutra_trascritta_think, stessi ingressi). Per trascritta_think, di solo
    testo, lo stesso testo senza immagine."""
    key = {k["id"]: k for k in leggi_jsonl(root / "chiave.jsonl")}
    by = defaultdict(lambda: defaultdict(list))
    for r in leggi_jsonl(root / "ingressi.jsonl"):
        by[r["id"]][r["condizione"]].append(r)
    rows = []
    for i in sorted(ids, key=lambda i: key[i]["posizione"]):
        tr, ne = by[i]["trascritta"], by[i]["neutra"]
        if len(tr) != 1 or len(ne) != 1 or tr[0]["immagine"] is not None or ne[0]["immagine"] is None:
            raise SystemExit(f"{i}: righe trascritta {len(tr)} e neutra {len(ne)} in {root / 'ingressi.jsonl'}")
        rows.append({"id": i, "condizione": cond, "immagine": None if cond in CONDIZIONI_VIOLETTO else ne[0]["immagine"],
                     "testo": tr[0]["testo"], "compito": key[i]["compito"]})
    return rows


def digest_ingressi_nt(root: Path, rows: list[dict]) -> str:
    """sha256 delle righe d'ingresso (id, condizione, immagine, testo) e degli sha256 delle immagini usate (nessuna per
    le condizioni di solo testo)."""
    righe = [{k: r[k] for k in ("id", "condizione", "immagine", "testo")} for r in rows]
    imgs = {p: provenance.sha256_file(root / p) for p in sorted({r["immagine"] for r in rows if r["immagine"] is not None})}
    return G.sha256_testo(G.canonico({"righe": righe, "immagini": imgs}))


def abbinamenti_nt(root: Path, rows: list[dict], cfg: dict) -> tuple[list[str], list[dict]]:
    """Per ogni ID: testo uguale a quello della riga trascritta, cioè premesse dell'istanza e domanda della chiave;
    immagine uguale a quella della riga neutra e della chiave, bianca, della dimensione della figura, con la stessa
    griglia di patch e gli stessi token visivi della figura. Per le condizioni di solo testo (trascritta_think) nessuna
    immagine, né nella riga né nella riga trascritta di origine. Gli ID sono quelli registrati nella config: 16 somme e
    16 prodotti, cioè tutte le domande algebriche del lotto."""
    import numpy as np
    from PIL import Image

    from limite_vl import processing

    def griglia(path: Path) -> tuple[list[int], list[int], bool]:
        im = Image.open(path)
        im.load()
        _, grid = processing.image_to_patches(processing.to_rgb(im), processing.exact_patches(im.height, im.width),
                                              order="rows")
        return list(im.size), list(grid), bool(np.asarray(im.convert("RGB")).min() == 255)

    key = {k["id"]: k for k in leggi_jsonl(root / "chiave.jsonl")}
    istanze = {x["istanza"]: x for x in leggi_jsonl(root / "istanze.jsonl")}
    src = {(r["id"], r["condizione"]): r for r in leggi_jsonl(root / "ingressi.jsonl")}
    want = ids_nt(cfg)
    bad, det = [], []
    algebrici = {i for i, k in key.items() if k["compito"] in G.ALGEBRICI}
    if set(want) != algebrici or sorted(r["id"] for r in rows) != sorted(want):
        bad.append(f"ID registrati {len(want)}, domande algebriche del lotto {len(algebrici)}, righe {len(rows)}")
    if Counter(want.values()) != Counter({"somma": 16, "prodotto": 16}):
        bad.append(f"compiti registrati {dict(Counter(want.values()))}")
    for r in rows:
        i = r["id"]
        k = key[i]
        inst = istanze[k["istanza"]]
        tr, ne, fi = src[(i, "trascritta")], src[(i, "neutra")], src[(i, "figura")]
        d = {"id": i, "istanza": k["istanza"], "compito": k["compito"], "coppia": k["coppia"], "variante": k["variante"],
             "compito_registrato": want.get(i) == k["compito"] == r["compito"],
             "testo_uguale_alla_trascritta": r["testo"] == tr["testo"],
             "testo_premesse_e_domanda": r["testo"] == f"{inst['premesse']}\n\n{k['domanda']}",
             "domanda_uguale_alla_neutra": ne["testo"] == k["domanda"] and r["testo"].endswith("\n\n" + ne["testo"])}
        if r["condizione"] in CONDIZIONI_VIOLETTO:
            d["senza_immagine"] = r["immagine"] is None and tr["immagine"] is None
        else:
            size_n, grid_n, white = griglia(root / r["immagine"])
            size_f, grid_f, _ = griglia(root / fi["immagine"])
            n_tok = processing.image_tokens(grid_n)
            d.update({"immagine_uguale_alla_neutra": r["immagine"] == ne["immagine"] == k["immagine_neutra"]
                      == inst["immagine_neutra"],
                      "immagine_diversa_dalla_figura": r["immagine"] != fi["immagine"],
                      "bianca": white, "stessa_dimensione_della_figura": size_n == size_f == inst["dimensioni"],
                      "stessa_griglia_della_figura": grid_n == grid_f, "stessi_token_visivi": n_tok == inst["token_visivi"],
                      "immagine": r["immagine"], "dimensioni": size_n, "griglia": grid_n, "token_visivi": n_tok})
        d["ok"] = all(v for v in d.values() if isinstance(v, bool))
        if not d["ok"]:
            bad.append(f"{i}: abbinamento non conforme {d}")
        det.append(d)
    return bad, det


def col_prefill(prompt: str | None, contratto: str) -> str | None:
    """Un prompt archiviato, chiuso dal prefill vuoto, col prefill del contratto al suo posto (None se non è chiuso così)."""
    vuoto = FINE_PROMPT + PREFILL[CONTRATTO]
    if prompt is None or not prompt.endswith(vuoto):
        return None
    return prompt[: -len(PREFILL[CONTRATTO])] + PREFILL[contratto]


def controlla_prompt_nt(proc, root: Path, rows: list[dict], archiviati: dict, token_trascritta: dict[str, int],
                        contratto: str = CONTRATTO, chiuso: dict | None = None) -> tuple[list[str], dict]:
    """Prompt effettivo di ogni ingresso col processore di C3: una sola serie di <|image_pad|>, lunga quanto i token
    della griglia, poi il testo integrale della trascritta e la chiusura del turno, e il prefill del contratto in coda.
    In token è il prompt della trascritta dello stesso ID nel job 32730 (`token_trascritta`) più i token visivi e i due
    delimitatori dell'immagine, più la differenza fra i token del prefill e quelli del prefill vuoto. Per gli ID di cui
    il job 32730 ha salvato i prompt (uno per condizione e compito), il nuovo deve essere quello della neutra con la
    domanda sostituita dal testo integrale e quello della trascritta con l'immagine inserita, col prefill del contratto
    al posto di quello vuoto. Col <think> aperto (`chiuso`: prompt e token del prompt della misura neutra_trascritta del
    job 32771) il prompt di ogni ID è quello del 32771 con `<think>` al posto di `<think></think>`: un token in meno,
    e uguale al testo per gli ID di cui il 32771 ha salvato il prompt."""
    from limite_vl import processing

    tok = proc.tokenizer
    prefill = PREFILL[contratto]
    delta = (len(tok(prefill, add_special_tokens=False)["input_ids"])
             - len(tok(PREFILL[CONTRATTO], add_special_tokens=False)["input_ids"]))
    arch = {(v["id"], k.split("/")[0]): v["prompt"] for k, v in archiviati.items()}
    arch_chiuso = {v["id"]: v["prompt"] for v in (chiuso or {}).get("prompt_effettivi", {}).values()}
    bad, det, esempi = [], [], {}
    for r in rows:
        ex = esempio_c3(proc, (root / r["immagine"]).read_bytes(), r["testo"], contratto)
        runs = processing.image_pad_runs(ex.input_ids)
        want_n = processing.image_tokens(ex.grids[0]) if len(ex.grids) == 1 else None
        text = prompt_testo(tok, [int(x) for x in ex.input_ids])
        block = f"{processing.VISION_START}{processing.IMAGE_PAD}×{runs[0] if runs else 0}{processing.VISION_END}"
        d = {"id": r["id"], "compito": r["compito"], "token_prompt": len(ex.input_ids), "serie_image_pad": runs,
             "token_visivi_della_griglia": want_n,
             "una_immagine_coi_suoi_token": len(runs) == 1 and len(ex.grids) == 1 and runs[0] == want_n,
             "immagine_poi_testo_integrale": f"<|im_start|>user\n{block}{r['testo']}<|im_end|>" in text,
             "testo_una_volta": text.count(r["testo"]) == 1,
             "finisce_col_prefill": text.endswith(FINE_PROMPT + prefill),
             "token_prompt_trascritta_32730": token_trascritta.get(r["id"]),
             "token_trascritta_piu_immagine": want_n is not None
             and len(ex.input_ids) == (token_trascritta.get(r["id"]) or -10 ** 6) + want_n + 2 + delta}
        q = r["testo"].rsplit("\n\n", 1)[-1]
        neu, tra = col_prefill(arch.get((r["id"], "neutra")), contratto), col_prefill(arch.get((r["id"], "trascritta")), contratto)
        if neu is not None:
            d["uguale_alla_neutra_32730_col_testo_integrale"] = text == neu.replace(
                f"{processing.VISION_END}{q}<|im_end|>", f"{processing.VISION_END}{r['testo']}<|im_end|>", 1)
        if tra is not None:
            d["uguale_alla_trascritta_32730_con_l_immagine"] = text == tra.replace(
                "<|im_start|>user\n", f"<|im_start|>user\n{block}", 1)
        if chiuso is not None:
            n_chiuso = chiuso["token_prompt"].get(r["id"])
            d["token_prompt_32771"] = n_chiuso
            d["token_32771_col_prefill"] = n_chiuso is not None and len(ex.input_ids) == n_chiuso + delta
            if r["id"] in arch_chiuso:
                d["uguale_alla_neutra_trascritta_32771_col_prefill"] = text == col_prefill(arch_chiuso[r["id"]], contratto)
        d["ok"] = all(v for v in d.values() if isinstance(v, bool))
        if not d["ok"]:
            bad.append(f"{r['id']}: prompt non conforme {d}")
        esempi.setdefault(r["compito"], {"id": r["id"], "prompt": text})
        det.append(d)
    confrontati = sum(("uguale_alla_neutra_32730_col_testo_integrale" in d) + ("uguale_alla_trascritta_32730_con_l_immagine" in d)
                      for d in det)
    res = {"per_id": det, "esempi": esempi, "confronti_coi_prompt_del_32730": confrontati}
    if chiuso is not None:
        res.update(prefill=prefill, differenza_token_del_prefill=delta,
                   confronti_coi_prompt_del_32771=sum("uguale_alla_neutra_trascritta_32771_col_prefill" in d for d in det))
    return bad, res


def prompt_conformi(bad: list[str], prompts: dict, chiuso: dict | None) -> bool:
    """Nessun problema, i quattro confronti testuali coi prompt del 32730 e, col <think> aperto, i due col 32771."""
    return (not bad and prompts["confronti_coi_prompt_del_32730"] >= 4
            and (chiuso is None or prompts.get("confronti_coi_prompt_del_32771", 0) >= 2))


def controlla_prompt_testo(proc, rows: list[dict], archiviati: dict, token_trascritta: dict[str, int],
                           contratto: str) -> tuple[list[str], dict]:
    """Prompt effettivo di Violetto per ogni ingresso di solo testo (esempio_violetto, lo stesso di lotto_modello):
    nessun token d'immagine, il testo integrale della trascritta una sola volta nel turno dell'utente e il prefill del
    contratto in coda. In token è il prompt della trascritta dello stesso ID nel job 32730 più la differenza fra i token
    del prefill e quelli del prefill vuoto; per gli ID di cui il 32730 ha salvato il prompt della trascritta (uno per
    compito) è quel testo col prefill del contratto al posto di quello vuoto."""
    from limite_vl import processing

    tok = proc.tokenizer
    prefill = PREFILL[contratto]
    delta = (len(tok(prefill, add_special_tokens=False)["input_ids"])
             - len(tok(PREFILL[CONTRATTO], add_special_tokens=False)["input_ids"]))
    arch = {v["id"]: v["prompt"] for k, v in archiviati.items() if k.split("/")[0] == "trascritta"}
    bad, det, esempi = [], [], {}
    for r in rows:
        ex = esempio_violetto(proc, r["testo"], contratto)
        ids = [int(x) for x in ex.input_ids]
        text = prompt_testo(tok, ids)
        n = token_trascritta.get(r["id"])
        d = {"id": r["id"], "compito": r["compito"], "token_prompt": len(ids),
             "senza_immagine": not ex.grids and processing.IMAGE_PAD_ID not in ids and processing.VISION_START_ID not in ids,
             "testo_integrale_nel_turno": f"<|im_start|>user\n{r['testo']}<|im_end|>" in text,
             "testo_una_volta": text.count(r["testo"]) == 1,
             "finisce_col_prefill": text.endswith(FINE_PROMPT + prefill),
             "token_prompt_trascritta_32730": n, "token_32730_col_prefill": n is not None and len(ids) == n + delta}
        if r["id"] in arch:
            d["uguale_alla_trascritta_32730_col_prefill"] = text == col_prefill(arch[r["id"]], contratto)
        d["ok"] = all(v for v in d.values() if isinstance(v, bool))
        if not d["ok"]:
            bad.append(f"{r['id']}: prompt non conforme {d}")
        esempi.setdefault(r["compito"], {"id": r["id"], "prompt": text})
        det.append(d)
    return bad, {"per_id": det, "esempi": esempi, "prefill": prefill, "differenza_token_del_prefill": delta,
                 "confronti_coi_prompt_del_32730": sum("uguale_alla_trascritta_32730_col_prefill" in d for d in det)}


def verifica_prompt(proc, pac: Path, rows: list[dict], cfg: dict, ref: dict) -> tuple[list[str], dict, bool]:
    """(problemi, dettaglio, conforme) dei prompt effettivi della misura: col processore di C3 per le condizioni con
    l'immagine (controlla_prompt_nt; col <think> aperto anche contro il 32771), di Violetto per quelle di solo testo
    (controlla_prompt_testo, almeno i due confronti testuali col 32730)."""
    cond, contratto = cfg["misura"], cfg["contratto"]
    arch, tok_tr = ref["inf"]["prompt_effettivi"], ref["token_trascritta"]
    if cond in CONDIZIONI_VIOLETTO:
        bad, prompts = controlla_prompt_testo(proc, rows, arch, tok_tr, contratto)
        return bad, prompts, not bad and prompts["confronti_coi_prompt_del_32730"] >= 2
    chiuso = ref["precedenti"].get(CONDIZIONE_NT) if cond == CONDIZIONE_THINK else None
    bad, prompts = controlla_prompt_nt(proc, pac, rows, arch, tok_tr, contratto, chiuso)
    return bad, prompts, prompt_conformi(bad, prompts, chiuso)


def riferimento_nt(cfg: dict) -> dict:
    """Config del lotto e inferenza archiviata del job 32730 registrate nella config della misura, controllate coi loro
    sha256, e le misure precedenti che la config registra (PRECEDENTI_NT: neutra_trascritta del 32771 col punteggio
    del 32772, neutra_trascritta_think del 32774 col punteggio del 32775), con la loro config, inferenza, ingressi e
    righe del punteggio; SystemExit se un file è cambiato o se una misura precedente usa lotto, ID, testi, budget o
    correttori diversi."""
    ref = cfg["riferimento"]
    paths = {"config": ROOT / ref["config"], "inferenza.json": ROOT / ref["inferenza"] / "inferenza.json",
             "predizioni.jsonl": ROOT / ref["inferenza"] / "predizioni.jsonl",
             "per_id.jsonl": ROOT / ref["punteggio"] / "per_id.jsonl"}
    want = {"config": ref["config_sha256"], "inferenza.json": ref["inferenza_sha256"],
            "predizioni.jsonl": ref["predizioni_sha256"], "per_id.jsonl": ref["per_id_sha256"]}
    bad = [f"{k}: {paths[k]}" for k in paths if provenance.sha256_file(paths[k]) != want[k]]
    if bad:
        raise SystemExit(f"riferimento del job 32730 diverso da quello registrato: {bad}")
    out = {"config_path": paths["config"], "cfg": carica_config(paths["config"]), "inferenza": ROOT / ref["inferenza"],
           "inf": json.loads(paths["inferenza.json"].read_text(encoding="utf-8")),
           "token_trascritta": {p["id"]: p["token_prompt"] for p in leggi_jsonl(paths["predizioni.jsonl"])
                                if p["condizione"] == "trascritta"},
           "per_id_32731": leggi_jsonl(paths["per_id.jsonl"]), "precedenti": {}}
    for m in MISURE_NT:
        if m not in ref:
            continue
        r = ref[m]
        p = {"config": ROOT / r["config"], "inferenza.json": ROOT / r["inferenza"] / "inferenza.json",
             "predizioni.jsonl": ROOT / r["inferenza"] / "predizioni.jsonl",
             "ingressi.jsonl": ROOT / r["inferenza"] / "ingressi.jsonl", "per_id.jsonl": ROOT / r["punteggio"] / "per_id.jsonl"}
        w = {"config": r["config_sha256"], "inferenza.json": r["inferenza_sha256"], "predizioni.jsonl": r["predizioni_sha256"],
             "ingressi.jsonl": r["ingressi_sha256"], "per_id.jsonl": r["per_id_sha256"]}
        bad = [f"{k}: {p[k]}" for k in p if provenance.sha256_file(p[k]) != w[k]]
        if bad:
            raise SystemExit(f"riferimento della misura {m} diverso da quello registrato: {bad}")
        cfg_p = carica_config_nt(p["config"])
        if cfg_p["misura"] != m:
            raise SystemExit(f"riferimento della misura {m}: la config registra la misura {cfg_p['misura']}")
        if (any(cfg_p[k] != cfg[k] for k in ("pacchetto", "digest_lotto", "max_nuovi_token", "correttori"))
                or {k: cfg_p["ingressi"][k] for k in ("testo", "id")} != {k: cfg["ingressi"][k] for k in ("testo", "id")}):
            raise SystemExit(f"riferimento della misura {m}: lotto, regola del testo, ID, budget o correttori diversi da "
                             "quelli della config della misura")
        inf_p = json.loads(p["inferenza.json"].read_text(encoding="utf-8"))
        job = re.search(r"(\d+)$", r["punteggio"].rstrip("/"))
        out["precedenti"][m] = {"config_path": p["config"], "cfg": cfg_p, "inferenza": ROOT / r["inferenza"], "inf": inf_p,
                                "prompt_effettivi": inf_p["prompt_effettivi"],
                                "token_prompt": {x["id"]: x["token_prompt"] for x in leggi_jsonl(p["predizioni.jsonl"])},
                                "ingressi": leggi_jsonl(p["ingressi.jsonl"]), "per_id": leggi_jsonl(p["per_id.jsonl"]),
                                "job_punteggio": job.group(1) if job else r["punteggio"]}
    return out


def ingressi_come_precedenti(rows: list[dict], ref: dict) -> dict[str, list[str]]:
    """Per ogni misura precedente registrata nella config: stessi ID e stessi testi nello stesso ordine, e la stessa
    immagine quando entrambe le misure ne hanno una (neutra_trascritta col <think> aperto contro il 32771). Misura ->
    problemi."""
    out = {}
    for m, p in ref["precedenti"].items():
        img = all(r["immagine"] is not None for r in rows) and all(r["immagine"] is not None for r in p["ingressi"])
        campi = ("id", "immagine", "testo") if img else ("id", "testo")
        old = [tuple(r[c] for c in campi) for r in p["ingressi"]]
        new = [tuple(r[c] for c in campi) for r in rows]
        diff = [n for n, (a, b) in enumerate(zip(old, new)) if a != b]
        out[m] = [] if old == new else [f"ingressi diversi da quelli della misura {m} ({', '.join(campi)}): {len(old)} "
                                        f"righe archiviate, {len(new)} nuove, posizioni {diff[:5]}"]
    return out


def processore_cpu():
    """Il processore di C3 senza il modello (tokenizer di Violetto, patch riga per riga come SigLIP2), per controllare i
    prompt in un job CPU: lo stesso percorso del job GPU (caricamento.processore)."""
    return caricamento.processore("siglip2")


def prepara_nt(cfg: dict) -> tuple[Path, list[dict], dict]:
    """Pacchetto verificato (digest del lotto e correttori registrati), ingressi composti e abbinamenti controllati per
    tutti gli ID, digest degli ingressi uguale a quello registrato; SystemExit altrimenti."""
    pac = ROOT / cfg["pacchetto"]
    man = json.loads((pac / "manifest.json").read_text(encoding="utf-8"))
    if man["digest_lotto"] != cfg["digest_lotto"] or digest_file(pac, file_insieme(pac)) != cfg["digest_lotto"]:
        raise SystemExit("lotto: digest diverso da quello registrato nella config della misura")
    if correttori() != cfg["correttori"]:
        raise SystemExit("correttori diversi da quelli registrati nella config della misura")
    rows = ingressi_nt(pac, list(ids_nt(cfg)), cfg["misura"])
    bad, det = abbinamenti_nt(pac, rows, cfg)
    if bad:
        raise SystemExit("abbinamenti non conformi:\n- " + "\n- ".join(bad[:10]))
    digest = digest_ingressi_nt(pac, rows)
    if digest != cfg["ingressi"]["digest"]:
        raise SystemExit(f"ingressi: digest {digest}, registrato {cfg['ingressi']['digest']}")
    return pac, rows, {"digest": digest, "righe": len(rows), "per_compito": dict(Counter(r["compito"] for r in rows)),
                       "abbinamenti": det}


def cmd_nt_ingressi(args) -> int:
    """Prima del job GPU: ingressi della misura composti da ingressi.jsonl e controllati per tutti gli ID registrati,
    digest degli ingressi, riferimento del job 32730 e prompt effettivi (verifica_prompt). Con misure precedenti
    registrate anche ingressi uguali ai loro (stessi ID e testi; stessa immagine fra le due misure di C3)."""
    nel_job("nt-ingressi")
    cfg_path = ROOT / args.config
    cfg = carica_config_nt(cfg_path)
    out = Path(args.out)
    provenance.refuse_existing(out)
    pac, rows, ing = prepara_nt(cfg)
    ref = riferimento_nt(cfg)
    uguali = ingressi_come_precedenti(rows, ref)
    bad_i = [x for v in uguali.values() for x in v]
    bad, prompts, conformi = verifica_prompt(processore_cpu(), pac, rows, cfg, ref)
    bad = bad_i + bad
    res = {"job_id": os.environ.get("SLURM_JOB_ID"), "nodo": platform.node(), "codice": provenance.code_identity(ROOT),
           "comando": sys.argv, "config": {"file": str(args.config), "sha256": provenance.sha256_file(cfg_path)},
           "pacchetto": str(pac), "digest_lotto": cfg["digest_lotto"], "ingressi": ing, "prompt": prompts,
           "problemi_dei_prompt": bad, "esito": "conforme" if conformi and not bad_i else "non conforme"}
    if uguali:
        res["ingressi_uguali_ai_precedenti"] = {m: not v for m, v in uguali.items()}
    provenance.write_new_json(out, res)
    for t, e in prompts["esempi"].items():
        print(f"prompt effettivo ({t}, {e['id']}):\n{e['prompt']}\n", flush=True)
    print(f"ingressi {ing['righe']} {ing['per_compito']}, digest {ing['digest']}; abbinamenti conformi "
          f"{sum(d['ok'] for d in ing['abbinamenti'])}/{len(ing['abbinamenti'])}; prompt conformi "
          f"{sum(d['ok'] for d in prompts['per_id'])}/{len(prompts['per_id'])}, confronti col 32730 "
          f"{prompts['confronti_coi_prompt_del_32730']}"
          + (f", col 32771 {prompts['confronti_coi_prompt_del_32771']}" if "confronti_coi_prompt_del_32771" in prompts else "")
          + (f", ingressi uguali ai precedenti {res['ingressi_uguali_ai_precedenti']}" if uguali else "")
          + f"; {res['esito']} -> {out}", flush=True)
    return 0 if res["esito"] == "conforme" else 1


def cmd_nt_inferenza(args) -> int:
    """Le 32 domande algebriche registrate nella misura della config, greedy, batch 1, contratto della config
    (f1-prefill-vuoto, o f1-think-aperto per le misure *_think), budget della config, arresto su EOS o al limite: C3 al
    passo 3.605 con la bianca della neutra e il testo integrale della trascritta (neutra_trascritta, _think), oppure
    Violetto congelato col solo testo (trascritta_think)."""
    nel_job("nt-inferenza")
    import torch

    if not torch.cuda.is_available():
        sys.exit("CUDA non disponibile")
    device = torch.device("cuda", 0)
    cfg_path = ROOT / args.config
    cfg = carica_config_nt(cfg_path)
    cond, contratto = cfg["misura"], cfg["contratto"]
    out = Path(args.out)
    provenance.refuse_existing(out)
    pac, rows, ing = prepara_nt(cfg)
    ref = riferimento_nt(cfg)
    uguali = ingressi_come_precedenti(rows, ref)
    bad_i = [x for v in uguali.values() for x in v]
    if bad_i:
        raise SystemExit("ingressi non conformi:\n- " + "\n- ".join(bad_i))
    models = carica_modelli(device)
    bad, prompts, conformi = verifica_prompt(models["processor"], pac, rows, cfg, ref)
    if not conformi:
        raise SystemExit("prompt non conformi:\n- " + "\n- ".join(bad[:10]))
    prova = pac / "prova"
    prova_ids = [k["id"] for k in leggi_jsonl(prova / "chiave.jsonl") if k["compito"] in G.ALGEBRICI]
    riscalda(models, prova, ingressi_nt(prova, prova_ids, cond)[:1], device, contratto)
    t_start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    t0 = time.time()
    preds, eff = esegui(models, pac, rows, lambda r: cfg["max_nuovi_token"][r["compito"]], device, log_every=4,
                        condizioni=(cond,), contratto=contratto)
    gen_s = time.time() - t0
    peak = torch.cuda.max_memory_allocated(device)
    ck_end = R.controlla_checkpoint(models["cartella_checkpoint"])
    out.mkdir(parents=True)
    scrivi_jsonl(out / "ingressi.jsonl", [{k: r[k] for k in ("id", "condizione", "immagine", "testo")} for r in rows])
    scrivi_jsonl(out / "predizioni.jsonl", preds)
    res = {**identita_job(), "config": {"file": str(args.config), "sha256": provenance.sha256_file(cfg_path), **cfg},
           "pacchetto": str(pac), "digest_lotto_verificato": True, "correttori_verificati": True,
           "ingressi": {k: ing[k] for k in ("digest", "righe", "per_compito")}, "abbinamenti_verificati": True,
           "controllo_prompt": prompts, "riferimento_verificato": True,
           **({"ingressi_uguali_ai_precedenti": {m: True for m in uguali}} if uguali else {}),
           "batch": 1, "greedy": True, "inizio": t_start, "generazione_s": round(gen_s, 1),
           "memoria_picco_allocata_byte": int(peak),
           "modelli": registro_modelli(models),
           "precisione": models["info"]["precisione"], "checkpoint_fine": ck_end,
           "checkpoint_invariato": ck_end["adapter_sha256"] == models["checkpoint"]["adapter_sha256"]
           and ck_end["mtime_ns"] == models["checkpoint"]["mtime_ns"],
           "prompt_effettivi": eff, "generazioni": len(preds),
           "predizioni_sha256": provenance.sha256_file(out / "predizioni.jsonl"),
           "al_limite": dict(Counter(p["condizione"] for p in preds if not p["eos"]))}
    provenance.write_new_json(out / "inferenza.json", res)
    print(f"inferenza {cond}: {len(preds)} generazioni in {gen_s:.0f} s; al limite {res['al_limite']}; "
          f"checkpoint invariato {res['checkpoint_invariato']} -> {out}", flush=True)
    ok = res["checkpoint_invariato"] and all(v["finisce_col_prefill"] for v in eff.values())
    return 0 if ok else 1


def appaiati(ok: dict, ids: list[str], a: str, b: str) -> dict:
    """Confronto per ID fra due condizioni sugli stessi ID: entrambe corrette, solo a, solo b, nessuna."""
    A = {i for i in ids if ok[(i, a)]}
    B = {i for i in ids if ok[(i, b)]}
    return {"totale": len(ids), a: len(A), b: len(B), "entrambe": len(A & B), f"solo_{a}": len(A - B),
            f"solo_{b}": len(B - A), "nessuna": len(set(ids) - A - B), f"id_solo_{a}": sorted(A - B),
            f"id_solo_{b}": sorted(B - A)}


def diagnosi_think(preds: list[dict], key: dict) -> dict:
    """Lettura secondaria col <think> aperto, fissata prima della misura e separata dal punteggio (§28.11): quante
    generazioni chiudono il ragionamento (</think> nel testo generato), con quanti token prima della prima chiusura e
    dopo l'ultima, e le chiusure multiple; per i ragionamenti non chiusi, quante risposte sarebbero corrette leggendo
    come risposta il testo generato (correttore senza prefisso)."""
    per_id = []
    for p in preds:
        k = key[p["id"]]
        ids = p["token_ids"][: p["token_generati"]]
        pos = [n for n, t in enumerate(ids) if t == THINK_END_ID]
        d = {"id": p["id"], "compito": k["compito"], "arresto": p["arresto"], "token_generati": p["token_generati"],
             "chiusure": p["testo"].count("</think>"), "token_prima_della_chiusura": pos[0] if pos else None,
             "token_dopo_l_ultima_chiusura": len(ids) - 1 - pos[-1] if pos else None}
        if not d["chiusure"]:
            e = C.valuta(k["compito"], p["testo"], k["risposta"])
            d.update(esito_senza_prefisso=e["esito"], estratta_senza_prefisso=e["estratta"])
        per_id.append(d)
    chiusi = [d for d in per_id if d["chiusure"]]
    aperti = [d for d in per_id if not d["chiusure"]]
    corretti = sorted(d["id"] for d in aperti if d["esito_senza_prefisso"] == "corretto")
    return {"ragionamento_chiuso": frazione(len(chiusi), len(per_id)),
            "non_chiusi_per_arresto": dict(sorted(Counter(d["arresto"] for d in aperti).items())),
            "chiusure_multiple": sum(d["chiusure"] > 1 for d in per_id),
            "chiusure_col_token": sum(d["token_prima_della_chiusura"] is not None for d in chiusi),
            "token_prima_della_chiusura": statistiche([d["token_prima_della_chiusura"] for d in chiusi
                                                       if d["token_prima_della_chiusura"] is not None]),
            "token_dopo_l_ultima_chiusura": statistiche([d["token_dopo_l_ultima_chiusura"] for d in chiusi
                                                         if d["token_dopo_l_ultima_chiusura"] is not None]),
            "token_generati_non_chiusi": statistiche([d["token_generati"] for d in aperti]),
            "lettura_secondaria": {"non_chiusi": len(aperti), "corretti_leggendo_il_testo_non_chiuso": len(corretti),
                                   "id": corretti},
            "per_id": per_id}


def cmd_nt_punteggio(args) -> int:
    """Punteggio della condizione neutra_trascritta col correttore registrato, dopo la corrispondenza fra la config
    della misura, il manifest e le predizioni; figura, neutra e trascritta dai grezzi archiviati del job 32730, dopo la
    stessa corrispondenza con la config del lotto. Conteggi, confronti appaiati per ID, coppie, arresti e costo. Le
    misure precedenti registrate nella config (neutra_trascritta del 32771 per neutra_trascritta_think; anche
    neutra_trascritta_think del 32774 per trascritta_think) si rileggono dai loro grezzi, dopo la stessa corrispondenza
    con la loro config, e i loro esiti si confrontano con quelli del loro punteggio. Col <think> aperto il correttore
    valuta «<think>» + testo generato e si aggiunge la lettura secondaria del ragionamento (diagnosi_think); per
    trascritta_think le tabelle mostrano anche il quadro 2×2 prompt × percorso visivo."""
    nel_job("nt-punteggio")
    cfg_path = ROOT / args.config
    cfg = carica_config_nt(cfg_path)
    cond, contratto = cfg["misura"], cfg["contratto"]
    tutte, _, altre = condizioni_nt(cond)
    pac = ROOT / cfg["pacchetto"]
    inf_dir = Path(args.inferenza)
    out = Path(args.out)
    provenance.refuse_existing(out)
    if digest_file(pac, file_insieme(pac)) != cfg["digest_lotto"]:
        raise SystemExit("lotto: digest diverso da quello registrato")
    if correttori() != cfg["correttori"]:
        raise SystemExit("correttori diversi da quelli registrati")
    key = {k["id"]: k for k in leggi_jsonl(pac / "chiave.jsonl")}
    want = ids_nt(cfg)
    inf, preds, corr = leggi_inferenza(cfg_path, cfg, inf_dir, {(i, cond): cfg["max_nuovi_token"][t]
                                                                for i, t in want.items()})
    if (inf.get("ingressi") or {}).get("digest") != cfg["ingressi"]["digest"]:
        raise SystemExit("punteggio rifiutato: ingressi dell'inferenza diversi da quelli registrati")
    ref = riferimento_nt(cfg)
    cref = ref["cfg"]
    inf_ref, preds_ref, corr_ref = leggi_inferenza(
        ref["config_path"], cref, ref["inferenza"],
        {(i, c): cref["max_nuovi_token"][k["compito"]] for i, k in key.items() for c in cref["condizioni"]})
    rows = [riga_punteggio(p, key[p["id"]], PREFISSO_CORRETTORE[contratto]) for p in preds]
    rows += [riga_punteggio(p, key[p["id"]]) for p in preds_ref if p["id"] in want]
    prec = {}
    for m, pr in ref["precedenti"].items():
        cpr = pr["cfg"]
        inf_p, preds_p, corr_p = leggi_inferenza(pr["config_path"], cpr, pr["inferenza"],
                                                 {(i, m): cpr["max_nuovi_token"][t] for i, t in want.items()})
        if (inf_p.get("ingressi") or {}).get("digest") != cpr["ingressi"]["digest"]:
            raise SystemExit(f"punteggio rifiutato: ingressi della misura {m} (job {inf_p.get('job_id')}) diversi da "
                             "quelli registrati")
        rows += [riga_punteggio(p, key[p["id"]], PREFISSO_CORRETTORE[cpr["contratto"]]) for p in preds_p]
        prec[m] = (pr, inf_p, corr_p)
    rows.sort(key=lambda r: (key[r["id"]]["posizione"], tutte.index(r["condizione"])))

    def uguali(old_rows: list[dict], scelte: list[dict]) -> int:
        old = {(r["id"], r["condizione"]): r for r in old_rows}
        return sum(old[(r["id"], r["condizione"])]["esito"] == r["esito"]
                   and old[(r["id"], r["condizione"])]["estratta"] == r["estratta"] for r in scelte)

    arch = [r for r in rows if r["condizione"] in CONDIZIONI]
    ok = {(r["id"], r["condizione"]): r["esito"] == "corretto" for r in rows}
    gruppi = {"somma": ("somma",), "prodotto": ("prodotto",), "algebra": G.ALGEBRICI}
    tabella, confronti, arresti = {}, {}, {}
    for g, comp in gruppi.items():
        ids = [i for i, t in want.items() if t in comp]
        for c in tutte:
            rs = [r for r in rows if r["condizione"] == c and r["id"] in ids]
            tabella[f"{g}/{c}"] = {"corretti": sum(r["esito"] == "corretto" for r in rs), "totale": len(rs),
                                   "esiti": dict(Counter(r["esito"] for r in rs)),
                                   "motivi_non_interpretabili": dict(Counter(r["motivo"].split(" (")[0] for r in rs
                                                                             if r["esito"] == "non interpretabile")),
                                   "al_limite": sum(r["arresto"] == "limite" for r in rs)}
        confronti[g] = {f"{cond}_contro_{o}": appaiati(ok, ids, cond, o) for o in altre}
    for c in tutte:
        rs = [r for r in rows if r["condizione"] == c]
        arresti[c] = {"esito_e_arresto": dict(Counter(f"{r['esito']}/{r['arresto']}" for r in rs)),
                      "token_generati": {e: statistiche([r["token_generati"] for r in rs if r["esito"] == e])
                                         for e in sorted({r["esito"] for r in rs})},
                      "tempo_s": statistiche([r["tempo_s"] for r in rs])}
    pairs = defaultdict(dict)
    for i in want:
        if key[i]["coppia"]:
            pairs[key[i]["coppia"]][key[i]["variante"]] = i
    value = {(r["id"], r["condizione"]): r["valore"] for r in rows}
    coppie = {"coppie": len(pairs)}
    for c in tutte:
        both = sorted(p for p, v in pairs.items() if ok[(v["a"], c)] and ok[(v["b"], c)])
        changed = [p for p, v in pairs.items() if value[(v["a"], c)] is not None and value[(v["b"], c)] is not None
                   and value[(v["a"], c)] != value[(v["b"], c)]]
        coppie[c] = {"entrambe_corrette": frazione(len(both), len(pairs)), "coppie_entrambe": both,
                     "risposta_cambiata": frazione(len(changed), len(pairs))}
    costo = {}
    for c in tutte:
        rs = [r for r in rows if r["condizione"] == c]
        dec = [(r["token_generati"] / (r["tempo_s"] - r["ttft_s"])) for r in rs
               if r["ttft_s"] is not None and r["tempo_s"] > r["ttft_s"] and r["token_generati"] > 1]
        costo[c] = {"token_prompt": statistiche([r["token_prompt"] for r in rs]),
                    "token_generati": statistiche([r["token_generati"] for r in rs]),
                    "tempo_s": statistiche([r["tempo_s"] for r in rs]),
                    "ttft_s": statistiche([r["ttft_s"] for r in rs if r["ttft_s"] is not None]),
                    "token_al_secondo_dopo_il_primo": statistiche(dec)}
    res = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT),
           "config": {"file": str(args.config), "sha256": provenance.sha256_file(cfg_path)},
           "inferenza": {"cartella": str(inf_dir), "job_id": inf.get("job_id"), "codice": inf.get("codice"),
                         "gpu": inf.get("gpu"), "generazione_s": inf.get("generazione_s"),
                         "memoria_picco_allocata_byte": inf.get("memoria_picco_allocata_byte"),
                         "caricamento_s": (inf.get("modelli") or {}).get("caricamento_s")},
           "corrispondenza": corr, "riferimento": {"cartella": str(ref["inferenza"]), "job_id": inf_ref.get("job_id"),
                                                    "corrispondenza": corr_ref,
                                                    "esiti_uguali_al_32731": frazione(uguali(ref["per_id_32731"], arch),
                                                                                      len(arch))},
           "digest_lotto": cfg["digest_lotto"], "digest_ingressi": cfg["ingressi"]["digest"],
           "max_nuovi_token": cfg["max_nuovi_token"], "tabella": tabella, "confronti": confronti, "coppie": coppie,
           "arresti": arresti, "costo": costo}
    for m, (pr, inf_p, corr_p) in prec.items():
        conds_p = {r["condizione"] for r in pr["per_id"]}
        rifatte = [r for r in rows if r["condizione"] in conds_p]
        res[f"riferimento_{inf_p.get('job_id')}"] = {
            "cartella": str(pr["inferenza"]), "job_id": inf_p.get("job_id"), "corrispondenza": corr_p,
            f"esiti_uguali_al_{pr['job_punteggio']}": frazione(uguali(pr["per_id"], rifatte), len(rifatte))}
    diag = None
    if contratto == CONTRATTO_THINK:
        diag = diagnosi_think(preds, key)
        res["prefisso_correttore"] = {c: PREFISSO_CORRETTORE[MISURE_NT.get(c, CONTRATTO)] for c in tutte}
        res["ragionamento"] = diag
    out.mkdir(parents=True)
    scrivi_jsonl(out / "per_id.jsonl", rows)
    provenance.write_new_json(out / "punteggio.json", res)
    by = {(r["id"], r["condizione"]): r for r in rows}
    dg = {d["id"]: d for d in diag["per_id"]} if diag else {}
    head = ["id", "istanza", "compito", "coppia", "variante", "gold"]
    for c in tutte:
        head += [f"{c}_estratta", f"{c}_esito", f"{c}_arresto", f"{c}_token", f"{c}_tempo_s"]
    if diag:
        head += [f"{cond}_chiusure", f"{cond}_token_prima_della_chiusura", f"{cond}_esito_senza_prefisso"]
    lines = ["\t".join(head)]
    for i in sorted(want, key=lambda i: key[i]["posizione"]):
        k = key[i]
        cells = [i, k["istanza"], k["compito"], k["coppia"] or "", k["variante"] or "", k["risposta"]]
        for c in tutte:
            r = by[(i, c)]
            cells += [str(r["estratta"]).replace("\t", " ").replace("\n", " "), r["esito"], r["arresto"],
                      str(r["token_generati"]), f"{r['tempo_s']:.2f}"]
        if diag:
            d = dg[i]
            cells += [str(d["chiusure"]), "" if d["token_prima_della_chiusura"] is None else str(d["token_prima_della_chiusura"]),
                      d.get("esito_senza_prefisso", "")]
        lines.append("\t".join(cells))
    (out / "predizioni_per_id.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    md = tabelle_nt(res)
    (out / "tabelle.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    return 0


def tabelle_nt(res: dict) -> str:
    cond = next(k.split("/", 1)[1] for k in res["tabella"] if k.startswith("somma/"))
    _, ordine, altre = condizioni_nt(cond)
    sep = "|" + "---|" * (len(ordine) + 1)
    L = ["| compito | " + " | ".join(ETICHETTE[c] for c in ordine) + " |", sep]
    for g in ("somma", "prodotto", "algebra"):
        cells = []
        for c in ordine:
            x = res["tabella"][f"{g}/{c}"]
            extra = []
            ni = x["esiti"].get("non interpretabile", 0)
            if ni:
                extra.append(f"{ni} non interpr.")
            if x["al_limite"]:
                extra.append(f"{x['al_limite']} al limite")
            cells.append(f"{x['corretti']}/{x['totale']}" + (f" ({', '.join(extra)})" if extra else ""))
        L.append(f"| {g} | " + " | ".join(cells) + " |")
    if cond == CONDIZIONE_TT:
        L += ["", "| quadro 2×2 (corretti/totale) | Violetto, prompt chiuso | Violetto, <think> aperto "
              "| C3 neutra, prompt chiuso | C3 neutra, <think> aperto |", "|---|---|---|---|---|"]
        for g in ("somma", "prodotto", "algebra"):
            L.append(f"| {g} | " + " | ".join(f"{res['tabella'][f'{g}/{c}']['corretti']}/{res['tabella'][f'{g}/{c}']['totale']}"
                                               for c in ("trascritta", CONDIZIONE_TT, CONDIZIONE_NT, CONDIZIONE_THINK)) + " |")
    L += ["", f"| confronto appaiato | gruppo | entrambe | solo {cond} | solo l'altra | nessuna |",
          "|---|---|---|---|---|---|"]
    for other in altre:
        for g in ("somma", "prodotto", "algebra"):
            x = res["confronti"][g][f"{cond}_contro_{other}"]
            L.append(f"| contro {other} | {g} | {x['entrambe']} | {x[f'solo_{cond}']} | {x[f'solo_{other}']} "
                     f"| {x['nessuna']} |")
    L += ["", "| coppie algebriche | " + " | ".join(ordine) + " |", sep]
    L.append("| entrambe corrette | " + " | ".join(res["coppie"][c]["entrambe_corrette"] for c in ordine) + " |")
    L.append("| risposta cambiata | " + " | ".join(res["coppie"][c]["risposta_cambiata"] for c in ordine) + " |")
    L += ["", "| condizione | esito/arresto | token prompt (media) | token generati (media; max) | tempo s (media; totale) "
          "| token/s dopo il primo (mediana) |", "|---|---|---|---|---|---|"]
    for c in ordine:
        x, a = res["costo"][c], res["arresti"][c]
        ea = ", ".join(f"{k} {v}" for k, v in sorted(a["esito_e_arresto"].items()))
        L.append(f"| {c} | {ea} | {x['token_prompt']['media']:.0f} | {x['token_generati']['media']:.1f}; "
                 f"{x['token_generati']['max']:.0f} | {x['tempo_s']['media']:.2f}; {x['tempo_s']['somma']:.1f} "
                 f"| {x['token_al_secondo_dopo_il_primo'].get('mediana', 0):.1f} |")
    if "ragionamento" in res:
        r = res["ragionamento"]

        def st(s: dict) -> str:
            return "—" if not s["n"] else f"{s['media']:.0f}; {s['mediana']:.0f}; {s['max']:.0f} (n {s['n']})"

        aperti = ", ".join(f"{k} {v}" for k, v in r["non_chiusi_per_arresto"].items()) or "nessuno"
        ls = r["lettura_secondaria"]
        L += ["", f"| {cond}: ragionamento (lettura secondaria) | valore |", "|---|---|",
              f"| chiuso da </think> | {r['ragionamento_chiuso']} |", f"| non chiuso, per arresto | {aperti} |",
              f"| chiusure multiple | {r['chiusure_multiple']} |",
              f"| token prima della chiusura (media; mediana; max) | {st(r['token_prima_della_chiusura'])} |",
              f"| token dopo l'ultima chiusura (media; mediana; max) | {st(r['token_dopo_l_ultima_chiusura'])} |",
              f"| token generati senza chiusura (media; mediana; max) | {st(r['token_generati_non_chiusi'])} |",
              f"| corretti leggendo il testo non chiuso | {ls['corretti_leggendo_il_testo_non_chiuso']}/{ls['non_chiusi']} |"]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- main

# ---------------------------------------------------------------- collaudo del caricamento comune (GPU)

# Riproduzioni del collaudo del percorso comune (consolidamento del 2026-12-14): archivi del cluster con gli sha256 delle
# copie sul Mac (rapporti/*/SHA256SUMS); per il 32730 sono anche quelli registrati nelle config delle misure successive.
COLLAUDO = {
    "c3": {"config": "config/algebra_grafico/sviluppo-1.json", "inferenza": "outputs/algebra-grafico/inferenza-32730",
           "sha256": {"inferenza.json": "4eb6ffbcf77c48e5e1a15bdcfe7d83fa73f5e0871033c59f16a007ccae78fa92",
                      "predizioni.jsonl": "7158a935d901c15fe2e7f5718d1b9995d429d8fc7a0f3e1dd223309285dfaa82"},
           "id": "CVYDP", "condizione": "figura"},
    "violetto": {"config": CONFIG_TT, "inferenza": "outputs/algebra-grafico/trascritta-think-32777",
                 "sha256": {"inferenza.json": "3033dbf6200a92d203efe852b2b6ececcbc0a01e96a1b17f1b426828f170125e",
                            "ingressi.jsonl": "6b7beefc433be6848699015e840bff3de12d8cd7a5313d16b9812fb248ea427a",
                            "predizioni.jsonl": "803e1da8df10edce25ebe04e0f99f3ea9cb796ed88ed8afc6b87d600c33f0d4d"},
                 "id": "QJY3U"}}


CAMPI_CHECKPOINT = ("cartella", "adapter_sha256", "architettura", "byte", "mtime_ns", "ok")


def archivio_collaudo(voce: dict) -> dict[str, Path]:
    """File dell'inferenza archiviata della voce, con lo sha256 registrato; SystemExit se uno è diverso."""
    files = {n: ROOT / voce["inferenza"] / n for n in voce["sha256"]}
    bad = [str(p) for n, p in files.items() if provenance.sha256_file(p) != voce["sha256"][n]]
    if bad:
        raise SystemExit(f"archivio diverso da quello registrato: {bad}")
    return files


def configurazione_checkpoint(model, ck: Path) -> dict:
    """Config del modello costruito contro il vl_config.json del checkpoint: chiavi diverse (attesa solo
    vision_precision: il run addestrava con l'encoder FP32, la valutazione lo usa BF16)."""
    from dataclasses import asdict

    from limite_vl.modeling import aux_json

    vl = json.loads((ck / "vl_config.json").read_text(encoding="utf-8"))
    mod = {**asdict(model.config), "vision_aux": aux_json(model.aux)}
    diverse = sorted(k for k in set(vl) | set(mod) if vl.get(k) != mod.get(k))
    return {"diverse": diverse, "vision_precision": {"checkpoint": vl.get("vision_precision"),
                                                     "modello": mod["vision_precision"]},
            "ok": diverse == ["vision_precision"] and mod["vision_precision"] == R.PRECISIONE_ENCODER}


def prompt_violetto_collaudo(proc) -> dict:
    """Prompt di Violetto per l'ID della voce "violetto" (trascritta_think, <think> aperto) col processore del percorso
    comune, contro l'inferenza archiviata del 32777: testo uguale all'ingresso archiviato, prompt uguale all'esempio
    archiviato dello stesso ID, stessa lunghezza in token, nessun token d'immagine, prefill <think> in coda."""
    from limite_vl import processing
    from limite_vl.generation import left_pad

    voce = COLLAUDO["violetto"]
    files = archivio_collaudo(voce)
    cfg = carica_config_nt(ROOT / voce["config"])
    pac = ROOT / cfg["pacchetto"]
    if digest_file(pac, file_insieme(pac)) != cfg["digest_lotto"]:
        raise SystemExit(f"lotto di {voce['config']}: digest diverso da quello registrato")
    inf = json.loads(files["inferenza.json"].read_text(encoding="utf-8"))
    esempi = [v for v in inf["prompt_effettivi"].values() if v["id"] == voce["id"]]
    ing = [r for r in leggi_jsonl(files["ingressi.jsonl"]) if r["id"] == voce["id"]]
    tok_arch = [p["token_prompt"] for p in leggi_jsonl(files["predizioni.jsonl"]) if p["id"] == voce["id"]]
    if len(esempi) != 1 or len(ing) != 1 or len(tok_arch) != 1:
        raise SystemExit(f"{voce['id']}: esempi {len(esempi)}, ingressi {len(ing)}, predizioni {len(tok_arch)} nel 32777")
    row = ingressi_nt(pac, [voce["id"]], cfg["misura"])[0]
    ex = esempio_violetto(proc, row["testo"], cfg["contratto"])
    ids = [int(x) for x in ex.input_ids]
    text = prompt_testo(proc.tokenizer, ids)
    immagine = {processing.IMAGE_PAD_ID, processing.VISION_START_ID, processing.VISION_END_ID}
    d = {"id": voce["id"], "condizione": cfg["misura"], "contratto": cfg["contratto"], "token_prompt": len(ids),
         "token_prompt_32777": tok_arch[0], "prompt": text,
         "testo_uguale_all_ingresso_32777": row["testo"] == ing[0]["testo"] and ing[0]["immagine"] is None
         and row["immagine"] is None,
         "prompt_uguale_all_esempio_32777": text == esempi[0]["prompt"],
         "stessa_lunghezza_in_token": len(ids) == tok_arch[0],
         "senza_token_immagine": not ex.grids and not immagine & set(ids),
         "finisce_col_think_aperto": text.endswith(FINE_PROMPT + PREFILL[cfg["contratto"]]),
         "lotto_uguale_al_prompt": left_pad([ex])["input_ids"][0].tolist() == ids}
    d["ok"] = all(v for v in d.values() if isinstance(v, bool))
    return d


def cmd_collaudo_caricamento(args) -> int:
    """Collaudo del percorso comune (GPU): C3 di riferimento caricato da solo (residenti ["c3"]) con
    riferimento_c3.carica, controlli di impronta dell'adapter, architettura, config e precisioni effettive, confronti
    con quanto registrato dal job 32730 (checkpoint, precisione, snapshot di Violetto); generazione greedy a batch 1
    della voce "c3" di COLLAUDO col budget della config del 32730, dopo il riscaldamento come nel 32730, e confronto
    dell'intera sequenza di token, EOS compreso, con la predizione archiviata; prompt di Violetto della voce "violetto"
    contro il 32777 (prompt_violetto_collaudo), senza caricare Violetto. Il picco di memoria vale col solo C3."""
    nel_job("collaudo-caricamento")
    import torch

    if not torch.cuda.is_available():
        sys.exit("CUDA non disponibile")
    return collaudo_caricamento(torch.device("cuda", 0), Path(args.out))


def collaudo_caricamento(device, out: Path) -> int:
    """Corpo di cmd_collaudo_caricamento sul dispositivo dato; 0 se tutti i controlli sono superati."""
    import torch

    from limite_vl.processing import EOS_ID

    provenance.refuse_existing(out)
    voce = COLLAUDO["c3"]
    files = archivio_collaudo(voce)
    cfg_path = ROOT / voce["config"]
    cfg = carica_config(cfg_path)
    pac = ROOT / cfg["pacchetto"]
    man = json.loads((pac / "manifest.json").read_text(encoding="utf-8"))
    if man["digest_lotto"] != cfg["digest_lotto"] or digest_file(pac, file_insieme(pac)) != cfg["digest_lotto"]:
        raise SystemExit("lotto: digest diverso da quello registrato nella config")
    rows = [r for r in ingressi_con_compito(pac) if r["id"] == voce["id"] and r["condizione"] == voce["condizione"]]
    arch = [p for p in leggi_jsonl(files["predizioni.jsonl"]) if p["id"] == voce["id"]
            and p["condizione"] == voce["condizione"]]
    if len(rows) != 1 or len(arch) != 1:
        raise SystemExit(f"{voce['id']}/{voce['condizione']}: {len(rows)} ingressi e {len(arch)} predizioni archiviate")
    inf = json.loads(files["inferenza.json"].read_text(encoding="utf-8"))
    models = carica_modelli(device, ("c3",))  # picco dall'avvio del processo, come negli altri sottocomandi
    mem_caricati = torch.cuda.memory_allocated(device)
    ck = models["checkpoint"]
    controlli = {
        "solo_c3_residente": models["residenti"] == ["c3"] and models.get("violetto") is None,
        "impronta_adapter_32194_3605": ck["ok"] and ck["adapter_sha256"] == R.ADAPTER_SHA256
        == inf["modelli"]["checkpoint"]["adapter_sha256"],
        "checkpoint_come_32730": json.loads(json.dumps({k: ck[k] for k in CAMPI_CHECKPOINT}))  # architettura: tuple
        == {k: inf["modelli"]["checkpoint"][k] for k in CAMPI_CHECKPOINT},
        "config_C3_e_di_valutazione": all(models["controlli"][k] for k in (
            "config_C3_registrata", "config_condizione_bf16_registrata", "diversa_solo_per_vision_precision")),
        "precisioni_effettive": all(models["controlli"][k] for k in ("encoder_bf16", "proiettori_fp32", "decoder_bf16")),
        "precisione_come_32730": models["info"]["precisione"] == inf["precisione"],
        "snapshot_di_violetto_come_32730": models["violetto_snapshot"] == inf["modelli"]["violetto_snapshot"]}
    conf = configurazione_checkpoint(models["c3"], models["cartella_checkpoint"])
    controlli["configurazione_del_checkpoint"] = conf["ok"]
    violetto = prompt_violetto_collaudo(models["processor"])
    controlli["prompt_di_violetto_come_32777"] = violetto["ok"]
    prova = pac / "prova"
    riscalda(models, prova, [r for r in ingressi_con_compito(prova) if r["condizione"] == voce["condizione"]][:1], device)
    row = rows[0]
    model, batch, img = lotto_modello(models, pac, row, device)
    res = genera(model, batch, img, cfg["max_nuovi_token"][row["compito"]], models["processor"].tokenizer)
    peak = torch.cuda.max_memory_allocated(device)
    a = arch[0]
    gen = {"token_ids": res["token_ids"], "token_ids_32730": a["token_ids"],
           "sequenza_uguale": res["token_ids"] == a["token_ids"],
           "finisce_con_eos": res["token_ids"][-1:] == [EOS_ID] and res["eos"],
           "testo": res["testo"], "testo_32730": a["testo"],
           "stessi_testo_eos_token_e_prompt": (res["testo"], res["eos"], res["arresto"], res["token_generati"],
                                               res["token_prompt"], cfg["max_nuovi_token"][row["compito"]])
           == (a["testo"], a["eos"], a["arresto"], a["token_generati"], a["token_prompt"], a["max_nuovi_token"]),
           "max_nuovi_token": cfg["max_nuovi_token"][row["compito"]], "tempo_s": res["tempo_s"], "ttft_s": res["ttft_s"]}
    controlli["sequenza_di_token_come_32730"] = gen["sequenza_uguale"] and gen["finisce_con_eos"]
    controlli["testo_eos_e_lunghezze_come_32730"] = gen["stessi_testo_eos_token_e_prompt"]
    ck_end = R.controlla_checkpoint(models["cartella_checkpoint"])
    controlli["checkpoint_invariato"] = (ck_end["adapter_sha256"] == ck["adapter_sha256"]
                                         and ck_end["mtime_ns"] == ck["mtime_ns"])
    res_json = {**identita_job(), "config": {"file": voce["config"], "sha256": provenance.sha256_file(cfg_path)},
                "pacchetto": str(pac), "archivi": {k: {"inferenza": v["inferenza"], "sha256": v["sha256"]}
                                                   for k, v in COLLAUDO.items()},
                "modelli": registro_modelli(models), "precisione": models["info"]["precisione"],
                "precisione_effettiva": models["precisione_effettiva"], "configurazione_del_checkpoint": conf,
                "riferimento": {"run": R.RUN, "job": R.JOB_RUN, "passo": R.PASSO, "config": R.CONFIG,
                                "config_valutazione_sha256": R.CONFIG_VALUTAZIONE_SHA256},
                "info_modello": models["info"], "generazione": {"id": row["id"], "condizione": row["condizione"],
                                                                "compito": row["compito"], "batch": 1, "greedy": True,
                                                                **gen},
                "prompt_violetto": violetto, "checkpoint_fine": ck_end,
                "memoria": {"residenti": models["residenti"], "allocata_dopo_il_caricamento_byte": int(mem_caricati),
                            "picco_allocato_byte": int(peak),
                            "nota": "solo C3 residente: i job del pilota avevano C3 e Violetto residenti insieme"},
                "controlli": controlli}
    res_json["esito"] = "conforme" if all(controlli.values()) else "non conforme"
    provenance.write_new_json(out, res_json)
    breve = len(gen["token_ids"]) <= 32  # nel log la sequenza intera solo se breve; nel JSON sempre
    print(json.dumps({"controlli": controlli, "token_ids": gen["token_ids"] if breve else len(gen["token_ids"]),
                      "token_ids_32730": gen["token_ids_32730"], "testo": gen["testo"] if breve else gen["testo"][:200],
                      "prompt_violetto": {k: v for k, v in violetto.items() if k != "prompt"}},
                     ensure_ascii=False), flush=True)
    print(f"collaudo del caricamento: {res_json['esito']} -> {out}", flush=True)
    return 0 if res_json["esito"] == "conforme" else 1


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
    p = sub.add_parser("chiavi")
    p.add_argument("--pacchetto", default=PACCHETTO)
    p.add_argument("--config", default="config/algebra_grafico/sviluppo-1.json")
    p.add_argument("--corpus", default=CORPUS_V4)
    p.add_argument("--selezione", default=SELEZIONE_C3)
    p.add_argument("--insiemi", default=COPPIE_PILOTA)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_chiavi)
    p = sub.add_parser("nt-ingressi")
    p.add_argument("--config", default=CONFIG_NT)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_nt_ingressi)
    p = sub.add_parser("nt-inferenza")
    p.add_argument("--config", default=CONFIG_NT)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_nt_inferenza)
    p = sub.add_parser("nt-punteggio")
    p.add_argument("--config", default=CONFIG_NT)
    p.add_argument("--inferenza", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_nt_punteggio)
    p = sub.add_parser("collaudo-caricamento")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_collaudo_caricamento)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
