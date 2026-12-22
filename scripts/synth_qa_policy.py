#!/usr/bin/env python3
"""Scorciatoia testuale di function/exists nei sintetici v4 e politica delle domande (S2 §2.14). Solo in un job SLURM
CPU; manifest, shard, revisione e campione in sola lettura; scrive solo nelle cartelle e nei file nuovi indicati.

Il problema: in v3 e v4 (synth._function_qa) i grafici presenti si chiamano sempre f e, se c'è, g; la domanda exists
positiva sceglie fra i presenti e quella negativa fra h, p, q. Le risposte sono vere, ma il nome chiesto le dà senza
guardare l'immagine (f, g -> yes; h, p, q -> no). Il checker approva risposte vere e non vede la distribuzione delle
domande; la revisione visiva non prova l'assenza di scorciatoie.


- deriva: synth-v4-candidato-3 da candidato-2 (immutato): stati e motivi dalla proposta della revisione (riammissioni,
  riesame tecnico se le sue evidenze sono confermate, irrisolto e contaminazioni invariati), evidenza per record, e i
  compiti per famiglia e tipo con function/exists escluso (politica_domande). Record, gruppi, split, immagini, JSON e QA
  invariati.

Funzioni pure usate anche da scripts/manifest_check.py: policy_checks, review_checks, expected_review_change.


    srun $RUN_PYTHON -u -B scripts/synth_qa_policy.py deriva --parent DIR SHA256 --proposta TSV --riesame TSV SHA256 \
        --integrazione REPORT [--accetta-riesame] --out DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from limite_vl import manifest as mf  # noqa: E402
from limite_vl.data import synth_task  # noqa: E402
from limite_vl.provenance import code_identity, file_entry, sha256_file, write_new_json  # noqa: E402


POLICY_VERSION = "synth-domande/1"
BLOCKED = {"function/exists": "scorciatoia testuale: in v3 e v4 i grafici presenti si chiamano f o g e gli assenti h, p "
                              "o q, quindi il nome chiesto dà la risposta (f, g -> yes; h, p, q -> no) senza guardare "
                              "l'immagine. Le risposte sono vere: si escludono entrambe le polarità (S2 §2.14)"}
REVIEW = "revisione_synth_v4_campione_2"
REVIEW_VERSION = "synth-revisione/1"
REVIEW_FIELD = "revisione_umana"  # blocco della derivazione dalla revisione nel meta ("revisione" è la revisione della sorgente)
TECH_STATUS = "risolvibile_col_riesame_tecnico"
READMIT = "riammissione_proposta"
READMIT_TECH = "riammissione_dopo_riesame_tecnico"
PROPOSAL_COLUMNS = ("record", "record_id", "insieme", "split", "gruppo", "famiglia", "coppia", "stato_attuale",
                    "esito_proprio_decontaminazione", "esito_umano", "riesame_tecnico", "caso_quarantena",
                    "stato_proposto", "stato_dopo_riesame_tecnico", "categoria", "motivi", "motivi_rimovibili",
                    "blocchi_rimanenti")
SEVERITY = {"ammesso": 0, "quarantena": 1, "escluso": 2}


ASKED = {"exists": re.compile(r"labeled (\w+)\?$"), "has_type": re.compile(r"^Is there an? (\w+) in the figure\?$")}


V4_PRESENT = ("f", "g")  # v3, v4: i nomi dei grafici presenti; gli assenti sono h, p, q


# ---------------------------------------------------------------- utilità pure (collaudate in tests/test_synth_policy.py)

def asked_label(q: dict) -> str | None:
    """Etichetta (exists) o tipo di figura (has_type) chiesti da una domanda di presenza."""
    m = ASKED.get(q["type"]) and ASKED[q["type"]].search(q["q"])
    return m.group(1) if m else None


def text_rule(label: str) -> str:
    """La regola testuale di v3 e v4 per function/exists: f o g -> yes, altrimenti no."""
    return "yes" if label in V4_PRESENT else "no"


def compiti_of(record: dict, blocked: dict = BLOCKED) -> list[dict]:
    """Compiti di un record per la politica: uno per famiglia e tipo delle sue QA (registrate in r["qa"]), con il numero
    di domande; escluso se il compito è fra i bloccati, altrimenti ammesso (lo stato del record resta a parte)."""
    n = Counter(synth_task(record["famiglia"], q["tipo"]) for q in record["qa"])
    return [{"compito": t, "stato": "escluso" if t in blocked else "ammesso", "domande": n[t],
             **({"motivo": "scorciatoia_testuale"} if t in blocked else {})} for t in sorted(n)]


def parse_motivi(cell: str) -> dict[str, str]:
    return dict(x.split("=", 1) for x in cell.split("; ") if x) if cell else {}


def unescape(cell: str) -> str:
    out, i = [], 0
    while i < len(cell):
        if cell[i] == "\\" and i + 1 < len(cell):
            out.append({"n": "\n", "t": "\t", "\\": "\\"}.get(cell[i + 1], cell[i + 1]))
            i += 2
        else:
            out.append(cell[i])
            i += 1
    return "".join(out)


def read_tsv(text: str, columns: tuple[str, ...] | None = None) -> list[dict]:
    lines = text.split("\n")
    head = lines[0].split("\t")
    if columns is not None and tuple(head) != columns:
        raise ValueError(f"intestazione {head[:4]}... diversa da quella attesa")
    rows = []
    for line in lines[1:]:
        if line:
            cells = line.split("\t")
            if len(cells) != len(head):
                raise ValueError(f"riga con {len(cells)} campi invece di {len(head)}")
            rows.append({k: unescape(v) for k, v in zip(head, cells)})
    return rows


def expected_review_change(parent: dict, row: dict | None, accepted: bool) -> tuple[str, dict, dict]:
    """(stato, motivo, motivi risolti) di un record di candidato-3 dalla riga della proposta (S2 §2.13). Si tolgono i
    motivi rimovibili della riga e, se il riesame tecnico è accettato, quelli risolvibili col riesame; lo stato diventa
    ammesso solo per le riammissioni (quelle dopo il riesame solo se accettato) e solo senza altri motivi. Senza riga il
    record non cambia."""
    motivo = dict(parent.get("motivo") or {})
    if row is None:
        return parent["stato"], motivo, {}
    removable = {x for x in row["motivi_rimovibili"].split(",") if x}
    if accepted:
        removable |= {k for k, s in parse_motivi(row["motivi"]).items() if s == TECH_STATUS}
    solved = {k: v for k, v in motivo.items() if k in removable}
    left = {k: v for k, v in motivo.items() if k not in removable}
    readmit = row["categoria"] == READMIT or (row["categoria"] == READMIT_TECH and accepted)
    state = "ammesso" if readmit and not left else parent["stato"]
    return state, left, solved


# ---------------------------------------------------------------- verifiche pure per manifest_check.py

def policy_checks(meta: dict, records: list[dict], check) -> None:
    """Politica delle domande di un manifest dei sintetici: versione, compiti bloccati e compiti di ogni record."""
    pol = meta.get(mf.POLICY_FIELD) or {}
    check("politica delle domande: versione e compiti bloccati dichiarati (function/exists, escluso)",
          pol.get("versione") == POLICY_VERSION and sorted(pol.get("compiti_bloccati", {})) == sorted(BLOCKED),
          {"versione": pol.get("versione"), "bloccati": sorted(pol.get("compiti_bloccati", {}))})
    bad = [r["record"] for r in records if r.get("compiti") != compiti_of(r)]
    check("politica delle domande: ogni record ha un compito per famiglia e tipo delle sue QA, col numero di domande; "
          "escluso solo function/exists", not bad, {"casi": len(bad), "esempi": bad[:3]})
    empty = [r["record"] for r in records if r["stato"] == "ammesso"
             and not any(c["stato"] == "ammesso" and c["domande"] for c in r.get("compiti") or [])]
    check("politica delle domande: record ammessi senza domande di compiti ammessi (il reader li salta col motivo "
          "nessun_compito_ammesso)", True, len(empty))


def read_proposal(path: Path) -> dict[str, dict]:
    rows = read_tsv(path.read_text(encoding="utf-8"), PROPOSAL_COLUMNS)
    out = {r["record"]: r for r in rows}
    if len(out) != len(rows):
        raise mf.ManifestError(f"{path}: record ripetuti nella proposta")
    return out


def review_checks(meta: dict, records: list[dict], parent_records: list[dict], check) -> None:
    """Derivazione dalla revisione (meta[REVIEW_FIELD]) rispetto al genitore immediato: proposta e riesame con gli sha256
    registrati; ogni record della proposta col genitore e l'identità della riga; stato e motivi del record come dice la
    regola (e come dicono le colonne della proposta); evidenze del genitore conservate e una sola evidenza nuova, della
    revisione, per i record della proposta; gli altri record senza cambi; le riammissioni sono esattamente quelle
    previste; QA e immagini invariate."""
    rev = meta[REVIEW_FIELD]
    paths = {k: ROOT / rev[k]["percorso"] for k in ("proposta", "riesame_tecnico")}
    same = {k: p.is_file() and sha256_file(p) == rev[k]["sha256"] for k, p in paths.items()}
    check("revisione: proposta e riesame tecnico registrati presenti con gli sha256 del manifest", all(same.values()),
          same)
    if not all(same.values()):
        return
    rows = read_proposal(paths["proposta"])
    accepted = bool(rev["riesame_tecnico"].get("accettato"))
    old = {r["record"]: r for r in parent_records}
    issues: dict[str, list] = defaultdict(list)
    improved, expected_up = [], []
    for r in records:
        p = old.get(r["record"])
        if p is None:
            issues["record senza genitore"].append(r["record"])
            continue
        row = rows.get(r["record"])
        ev, pev = r.get("evidenze") or [], p.get("evidenze") or []
        if ev[:len(pev)] != pev:
            issues["evidenze del genitore non conservate"].append(r["record"])
        new = ev[len(pev):]
        if any(r[f] != p[f] for f in ("qa", "immagini", "json_sha256", "stato_scena_sha256", "coppia")):
            issues["QA, immagini o JSON cambiati"].append(r["record"])
        if SEVERITY[r["stato"]] < SEVERITY[p["stato"]]:
            improved.append(r["record"])
        if row is None:
            if new or r["stato"] != p["stato"] or (r.get("motivo") or {}) != (p.get("motivo") or {}):
                issues["cambi senza riga della proposta"].append(r["record"])
            continue
        if any(row[f] != str(p[f] or "") for f in ("record_id", "insieme", "split", "gruppo", "famiglia")) \
                or row["stato_attuale"] != p["stato"]:
            issues["riga della proposta diversa dal genitore"].append(r["record"])
        state, left, solved = expected_review_change(p, row, accepted)
        if state != p["stato"] and SEVERITY[state] < SEVERITY[p["stato"]]:
            expected_up.append(r["record"])
        column = row["stato_dopo_riesame_tecnico"] if accepted else row["stato_proposto"]
        if r["stato"] != state or r["stato"] != column:
            issues["stato diverso dalla regola o dalla colonna della proposta"].append(r["record"])
        if (r.get("motivo") or {}) != left:
            issues["motivi diversi da quelli del genitore meno i risolti"].append(r["record"])
        if (r["stato"] == "ammesso") == bool(left):
            issues["stato ammesso con motivi, o non ammesso senza motivi"].append(r["record"])
        if len(new) != 1 or new[0].get("controllo") != REVIEW or new[0].get("categoria") != row["categoria"] \
                or new[0].get("motivi_risolti") != solved or new[0].get("stato") != r["stato"] \
                or new[0].get("stato_genitore") != p["stato"]:
            issues["evidenza della revisione mancante o diversa"].append(r["record"])
    missing = sorted(set(rows) - set(old))
    check("revisione: ogni riga della proposta è un record del genitore", not missing, missing[:3])
    for name in ("record senza genitore", "evidenze del genitore non conservate", "QA, immagini o JSON cambiati",
                 "cambi senza riga della proposta", "riga della proposta diversa dal genitore",
                 "stato diverso dalla regola o dalla colonna della proposta",
                 "motivi diversi da quelli del genitore meno i risolti",
                 "stato ammesso con motivi, o non ammesso senza motivi", "evidenza della revisione mancante o diversa"):
        check(f"revisione: {name}", not issues[name], {"casi": len(issues[name]), "esempi": issues[name][:3]})
    check("revisione: i record che passano a uno stato meno grave sono esattamente le riammissioni previste",
          sorted(improved) == sorted(expected_up), {"migliorati": len(improved), "previsti": len(expected_up)})


def cmd_deriva(args) -> int:
    from synth_manifest import gzip_lines

    t0 = time.time()
    if args.out.exists():
        sys.exit(f"{args.out} esiste già: una versione del manifest si scrive una volta sola")
    parent_dir, parent_sha = Path(args.parent[0]), args.parent[1]
    m = mf.load(parent_dir)
    if m.manifest_sha256 != parent_sha:
        sys.exit(f"{parent_dir}: manifest.json con sha256 {m.manifest_sha256}, atteso {parent_sha}")
    if mf.POLICY_FIELD in m.meta or m.meta.get(REVIEW_FIELD):
        sys.exit("il genitore ha già una politica delle domande o una revisione: derivazione non prevista")
    integ = json.loads(args.integrazione.read_text(encoding="utf-8"))
    tech_path, tech_sha = Path(args.riesame[0]), args.riesame[1]
    if sha256_file(tech_path) != tech_sha:
        sys.exit(f"{tech_path}: sha256 diverso da quello atteso")
    prop_entry = file_entry(args.proposta)
    confronto = integ.get("confronto_col_precedente") or {}
    if integ.get("falliti") or integ["ingressi"]["manifest"]["manifest_sha256"] != m.manifest_sha256 \
            or confronto.get("proposta_docs", {}).get("sha256") != prop_entry["sha256"] \
            or not confronto.get("proposta_docs", {}).get("uguale") \
            or (integ["ingressi"].get("riesame_tecnico") or {}).get("sha256") != tech_sha:
        sys.exit("l'integrazione indicata non conferma questa proposta, questo riesame o questo manifest")
    provenance_ok = [c for c in integ["controlli"] if c["controllo"].startswith("riesame: ingresso")]
    material_ok = [c for c in integ["controlli"] if c["controllo"].startswith("riesame: materiale uguale")]
    confirmed = bool(provenance_ok) and all(c["esito"] for c in provenance_ok) and bool(material_ok) \
        and all(c["esito"] for c in material_ok)
    if args.accetta_riesame and not confirmed:
        sys.exit("riesame tecnico non accettabile: ingressi o materiale non confermati dall'integrazione")
    accepted = bool(args.accetta_riesame and confirmed)
    rows = read_proposal(args.proposta)
    records = [r for shard in m.by_shard.values() for r in shard.values()]
    by_key = {r["record"]: r for r in records}
    missing = sorted(set(rows) - set(by_key))
    if missing:
        sys.exit(f"righe della proposta senza record: {missing[:3]}")
    job = os.environ.get("SLURM_JOB_ID")
    new, changes = [], Counter()
    for r in records:
        row = rows.get(r["record"])
        if row is not None and (any(row[f] != str(r[f] or "") for f in ("record_id", "insieme", "split", "gruppo",
                                                                         "famiglia")) or row["stato_attuale"] != r["stato"]):
            sys.exit(f"{r['record']}: riga della proposta diversa dal record del genitore")
        state, left, solved = expected_review_change(r, row, accepted)
        rec = dict(r)
        rec["compiti"] = compiti_of(r)
        if row is not None:
            column = row["stato_dopo_riesame_tecnico"] if accepted else row["stato_proposto"]
            if state != column:
                sys.exit(f"{r['record']}: stato {state} dalla regola, la proposta dice {column}")
            rec["stato"], rec["motivo"] = state, left
            rec["evidenze"] = list(r["evidenze"] or []) + [{
                "controllo": REVIEW, "versione": REVIEW_VERSION, "categoria": row["categoria"],
                "esito_umano": row["esito_umano"] or None, "riesame_tecnico": row["riesame_tecnico"] or None,
                "caso_quarantena": row["caso_quarantena"] or None, "motivi_risolti": solved,
                "stato_genitore": r["stato"], "stato": state, "job": job,
                "riga_proposta_sha256": mf.sha256_text(mf.canonical(row))}]
            changes[f"{r['insieme']}/{r['split']}: {r['stato']} -> {state}"] += 1
        new.append(rec)
    lines = [json.dumps(x, sort_keys=True, ensure_ascii=False) for x in new]
    args.out.mkdir(parents=True)
    data = gzip_lines(lines)
    (args.out / "records.jsonl.gz").write_bytes(data)
    keys = {"train": [x["record"] for x in new if x["split"] == "train" and x["stato"] == "ammesso"],
            "dev": [x["record"] for x in new if x["split"] == "dev" and x["stato"] == "ammesso"],
            "test": [x["record"] for x in new if x["insieme"] == "test" and x["stato"] == "ammesso"],
            "coppie": [x["record"] for x in new if x["insieme"] == "coppie" and x["stato"] == "ammesso"],
            "non_ammessi": [x["record"] for x in new if x["stato"] != "ammesso"]}
    (args.out / "keys").mkdir()
    derived = {}
    for name, ks in keys.items():
        path = args.out / "keys" / f"{name}.txt"
        text = "".join(k + "\n" for k in sorted(ks))
        path.write_text(text, encoding="utf-8")
        derived[f"keys/{name}.txt"] = {**file_entry(path, mf.sha256_text(text)), "righe": len(ks),
                                       "contenuto": "chiavi ammesse" if name != "non_ammessi" else "quarantena ed esclusi"}
    counts = {k: Counter() for k in ("per_insieme_split_stato", "per_split_famiglia_stato", "qa_per_split_famiglia_tipo",
                                     "qa_ammesse_per_split_famiglia_tipo", "compiti_per_split_stato_del_compito",
                                     "gruppi_per_split")}
    split_of = {}
    for x in new:
        counts["per_insieme_split_stato"][f"{x['insieme']}/{x['split']}/{x['stato']}"] += 1
        counts["per_split_famiglia_stato"][f"{x['split']}/{x['famiglia']}/{x['stato']}"] += 1
        split_of[x["gruppo"]] = x["split"]
        if x["stato"] == "ammesso":
            states = {c["compito"]: c["stato"] for c in x["compiti"]}
            for q in x["qa"]:
                counts["qa_per_split_famiglia_tipo"][f"{x['split']}/{x['famiglia']}/{q['tipo']}"] += 1
                if states[synth_task(x["famiglia"], q["tipo"])] == "ammesso":
                    counts["qa_ammesse_per_split_famiglia_tipo"][f"{x['split']}/{x['famiglia']}/{q['tipo']}"] += 1
            for c in x["compiti"]:
                counts["compiti_per_split_stato_del_compito"][f"{x['split']}/{c['stato']}/{c['compito']}"] += c["domande"]
    for s in split_of.values():
        counts["gruppi_per_split"][s] += 1
    dev_now = Counter(x["famiglia"] for x in new if x["split"] == "dev" and x["stato"] == "ammesso")
    meta0 = m.meta
    rel = lambda p: str(Path(p).resolve().relative_to(ROOT))  # noqa: E731
    meta = {k: v for k, v in meta0.items() if k != "decontaminazione"}  # la decontaminazione è della versione 2
    meta.update({
        "versione": args.version, "job_id": job, "codice": code_identity(),
        "precedente": {"percorso": rel(parent_dir), "versione": meta0["versione"], "manifest_sha256": m.manifest_sha256,
                       "records_sha256": meta0["records"]["sha256"]},
        "split": {**meta0["split"],
                  "ereditato_da": {"percorso": rel(parent_dir), "versione": meta0["versione"],
                                   "manifest_sha256": m.manifest_sha256},
                  "regola_versione": "split e gruppi della versione precedente, invariati: la revisione cambia solo "
                                     "stati, motivi ed evidenze dei record della proposta; la politica delle domande "
                                     "aggiunge i compiti",
                  "dev_ammessi_per_famiglia": dict(sorted(dev_now.items()))},
        "stati": {"ammesso": "record ammesso nel manifest candidato, non certificato: le sue domande si costruiscono solo "
                             "dai compiti ammessi (politica_domande)",
                  "quarantena": "testi sovrapposti o gruppo con un candidato di decontaminazione non risolto: da "
                                "rivedere",
                  "escluso": "contaminazione con la valutazione dei sintetici (S2 §2.6), oppure gruppo con pixel "
                             "identici a un'immagine del pannello"},
        mf.POLICY_FIELD: {
            "versione": POLICY_VERSION,
            "unita": "compito = famiglia/tipo di domanda (data.synth_task); ogni record registra i compiti delle sue QA "
                     "con stato e numero di domande. Ammissione del record e ammissione delle domande sono separate: un "
                     "record riammesso non riabilita un compito escluso",
            "compiti_bloccati": {t: {"stato": "escluso", "motivo": "scorciatoia_testuale", "dettaglio": d}
                                 for t, d in BLOCKED.items()},
            "applicazione": "manifest.TASKED_BY_POLICY: il tipo synth_qa legge train, test e coppie come sorgente per "
                            "compito; data.synth_qa_sample lega il pool al digest qa_sha256 e toglie le domande dei "
                            "compiti non ammessi prima di pick_synth_questions; un record senza domande ammesse si salta "
                            "(nessun_compito_ammesso), senza ripiegare su quelle bloccate",
            "effetto_sulla_scelta": "il pool più corto cambia numero e scelta delle altre domande dei record function: "
                                    "la revisione umana dei prompt storici non copre i prompt nuovi",
            "evidenze": {"impatto": {**file_entry(args.impatto), "percorso": rel(args.impatto)} if args.impatto else None}},
        REVIEW_FIELD: {
            "controllo": REVIEW, "versione": REVIEW_VERSION, "pacchetto": "revisioni/synth-v4-campione-2",
            "risultati": integ["ingressi"]["risultati"],
            "integrazione": {"rapporto": {**file_entry(args.integrazione), "percorso": rel(args.integrazione)},
                             "job": integ.get("job_id"), "codice": integ.get("codice")},
            "proposta": {"percorso": rel(args.proposta), "sha256": prop_entry["sha256"], "bytes": prop_entry["bytes"],
                         "righe": len(rows)},
            "riesame_tecnico": {"percorso": rel(tech_path), "sha256": tech_sha, "accettato": accepted,
                                "ingressi_confermati": confirmed,
                                "regola": "i motivi risolvibili col riesame tecnico si tolgono solo se accettato e se "
                                          "l'integrazione conferma ingressi e materiale del riesame"},
            "regole": {"motivi": "si tolgono i motivi rimovibili della riga della proposta e, col riesame accettato, "
                                 "quelli risolvibili col riesame; gli altri restano",
                       "stato": "ammesso solo per riammissione_proposta e, col riesame accettato, "
                                "riammissione_dopo_riesame_tecnico, senza altri motivi; gli altri record restano nello "
                                "stato del genitore",
                       "evidenza": "una per record della proposta (motivi risolti con i dettagli del genitore, categoria, "
                                   "esito umano, riesame, sha256 della riga)",
                       "invarianti": "record, gruppi, split, insiemi, immagini, JSON e QA del genitore"},
            "cambi_di_stato": dict(sorted(changes.items()))},
        "conteggi": {k: dict(sorted(v.items())) for k, v in counts.items()},
        "records": {"file": "records.jsonl.gz", "sha256": hashlib.sha256(data).hexdigest(), "righe": len(lines)},
        "derivati": derived,
        "fuori_dal_sottoinsieme": [
            x for x in meta0["fuori_dal_sottoinsieme"] if not x.startswith("ammissione della singola QA")] + [
            "ammissione per domanda: per compito (famiglia/tipo), non per singola QA; le QA di un compito escluso non si "
            "costruiscono"],
        "seconds": round(time.time() - t0, 1)})
    write_new_json(args.out / "manifest.json", meta)
    loaded = mf.load(args.out)
    for split in ("train", "dev", "test"):
        shards = [str(mf.shard_path(s["percorso"])) for s in meta["shards"]
                  if (s["insieme"] == "train") == (split != "test")]
        loaded.admission(shards, split, kind="synth_qa")
    print(json.dumps({"record": len(lines), "cambi_di_stato": meta[REVIEW_FIELD]["cambi_di_stato"],
                      "riesame_accettato": accepted, "seconds": meta["seconds"]}, ensure_ascii=False), flush=True)
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)


    v = sub.add_parser("deriva")
    v.add_argument("--parent", nargs=2, required=True, metavar=("DIR", "SHA256"))
    v.add_argument("--proposta", type=Path, required=True)
    v.add_argument("--riesame", nargs=2, required=True, metavar=("TSV", "SHA256"))
    v.add_argument("--integrazione", type=Path, required=True)
    v.add_argument("--impatto", type=Path)
    v.add_argument("--accetta-riesame", action="store_true")
    v.add_argument("--version", default="3")
    v.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("synth_qa_policy.py va eseguito in un job SLURM")
    sys.exit(cmd_deriva(args))


if __name__ == "__main__":
    main()
