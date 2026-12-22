#!/usr/bin/env python3
"""Verifica identità degli shard, record, derivazioni, gruppi e split dei manifest sintetici.
In un job CPU usare --manifest DIR --out DIR. I percorsi degli shard vengono dal manifest.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from limite_vl import manifest as mf  # noqa: E402
from limite_vl.provenance import code_identity, sha256_file, write_new_json  # noqa: E402

RESULTS: list[dict] = []
SEVERITY = {"ammesso": 0, "quarantena": 1, "escluso": 2}
IDENTITY = ("record_id", "gruppo", "split", "insieme", "shard", "indice", "json_sha256")
RULE_FIELDS = ("valori", "quota_dev", "seme", "dev_per_famiglia")  # la regola degli split, ereditata invariata
MAX_CHAIN = 64


def check(name: str, ok: bool, detail=None) -> bool:
    RESULTS.append({"controllo": name, "esito": bool(ok), "dettaglio": detail})
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail is not None else ""), flush=True)
    return ok


# ---------------------------------------------------------------- versioni derivate e split (pure, collaudate in tests/)

def all_records(m: mf.Manifest) -> list[dict]:
    return [r for shard in m.by_shard.values() for r in shard.values()]


def chain_of(m: mf.Manifest) -> list[mf.Manifest]:
    """[m, genitore, ..., origine]: segue split.ereditato_da fino alla versione che assegnò gli split, la prima senza
    ereditato_da. Ogni anello è letto con manifest.load (sha256 e righe dei record, record_id, un solo split per
    gruppo); lo sha256 del suo manifest.json deve essere quello registrato dal figlio in ereditato_da e, se c'è, in
    precedente, con lo sha256 dei record. Un anello mancante o alterato, un ciclo o una catena più lunga di MAX_CHAIN
    sono un ManifestError."""
    chain, seen = [m], {m.manifest_sha256}
    while True:
        child = chain[-1]
        ref = (child.meta.get("split") or {}).get("ereditato_da")
        if not ref:
            return chain
        if len(chain) > MAX_CHAIN:
            raise mf.ManifestError(f"catena delle versioni più lunga di {MAX_CHAIN}")
        parent = mf.load(mf.ROOT / ref["percorso"])
        where = f"{child.folder} -> {ref['percorso']}"
        if parent.manifest_sha256 != ref.get("manifest_sha256"):
            raise mf.ManifestError(f"{where}: manifest.json con sha256 {parent.manifest_sha256[:12]}, il figlio registra "
                                   f"{str(ref.get('manifest_sha256'))[:12]}")
        prev = child.meta.get("precedente")
        if prev is not None and (prev.get("percorso") != ref["percorso"]
                                 or prev.get("manifest_sha256") != parent.manifest_sha256
                                 or prev.get("records_sha256") != parent.meta["records"]["sha256"]):
            raise mf.ManifestError(f"{where}: precedente ed ereditato_da non indicano la stessa versione")
        if parent.manifest_sha256 in seen:
            raise mf.ManifestError(f"{where}: ciclo nella catena delle versioni")
        seen.add(parent.manifest_sha256)
        chain.append(parent)


def _same_identity(records: list[dict], other: list[dict]) -> bool:
    old = {r["record"]: r for r in other}
    return len(old) == len(records) == len(other) and all(
        r["record"] in old and all(r[f] == old[r["record"]][f] for f in IDENTITY) for r in records)


REVIEW_FIELD = "revisione_umana"  # synth_qa_policy.REVIEW_FIELD; "revisione" del meta è la revisione della sorgente


def justified(meta: dict, r: dict) -> bool:
    """Un record che passa a uno stato meno grave in una versione derivata dalla revisione (meta[REVIEW_FIELD]): la sua
    ultima evidenza è quella della revisione dichiarata, con lo stato nuovo (S2 §2.14)."""
    rev = meta.get(REVIEW_FIELD)
    last = (r.get("evidenze") or [{}])[-1]
    return isinstance(rev, dict) and last.get("controllo") == rev.get("controllo") and last.get("stato") == r["stato"]


def parent_checks(meta: dict, records: list[dict], parent_records: list[dict], check=check) -> None:
    """Verifiche rispetto al genitore immediato di una versione derivata. Una versione dalla revisione (meta[REVIEW_FIELD],
    synth-v4-candidato-3) può riammettere solo i record della proposta, con la sua evidenza (synth_qa_policy.review_checks);
    le altre non migliorano nessuno stato."""
    old = {r["record"]: r for r in parent_records}
    check("genitore immediato: stessi record, gruppi, insiemi, split e posizioni", _same_identity(records, parent_records))
    better = [r["record"] for r in records if r["record"] in old
              and SEVERITY[r["stato"]] < SEVERITY[old[r["record"]]["stato"]]]
    if isinstance(meta.get(REVIEW_FIELD), dict):
        import synth_qa_policy as sqp

        sqp.review_checks(meta, records, parent_records, check)
    else:
        check("genitore immediato: nessun record torna ammesso o passa a uno stato meno grave", not better,
              {"casi": len(better), "esempi": better[:3]})
    if meta.get(mf.POLICY_FIELD):
        import synth_qa_policy as sqp

        sqp.policy_checks(meta, records, check)
    if not meta.get("decontaminazione"):
        return
    import synth_decontam as sd

    name = meta["decontaminazione"]["controllo"]
    kept, one_new, kept_reasons, unexplained, wrong_state = [], [], [], [], []
    group_outcome: dict[str, set] = defaultdict(set)
    for r in records:
        p = old.get(r["record"])
        if p is None:
            continue
        ev, pev = r["evidenze"] or [], p["evidenze"] or []
        if ev[:len(pev)] != pev:
            kept.append(r["record"])
        new = ev[len(pev):]
        if len(new) != 1 or new[0].get("controllo") != name:
            one_new.append(r["record"])
            continue
        motivo, pmotivo = r["motivo"] or {}, p["motivo"] or {}
        if any((motivo.get(k) or [])[:len(v or [])] != (v or []) for k, v in pmotivo.items()):
            kept_reasons.append(r["record"])
        if r["stato"] != p["stato"] and len(motivo.get(name) or []) <= len(pmotivo.get(name) or []):
            unexplained.append(r["record"])
        outcome = new[0].get("esito_gruppo")
        group_outcome[r["gruppo"]].add(outcome)
        target = sd.GROUP_STATE.get(outcome)
        expected = p["stato"] if target is None or SEVERITY[target] <= SEVERITY[p["stato"]] else target
        if outcome not in sd.OUTCOMES or r["stato"] != expected:
            wrong_state.append(r["record"])
    mixed = [g for g, o in group_outcome.items() if len(o) > 1]
    check(f"{name}: evidenze del genitore conservate", not kept, len(kept))
    check(f"{name}: una e una sola evidenza nuova per record", not one_new, len(one_new))
    check(f"{name}: motivi del genitore conservati", not kept_reasons, len(kept_reasons))
    check(f"{name}: ogni cambio di stato ha il suo motivo nuovo", not unexplained, len(unexplained))
    check(f"{name}: stato = il più grave fra quello del genitore e quello dell'esito del gruppo (nessuna riammissione)",
          not wrong_state, {"casi": len(wrong_state), "esempi": wrong_state[:3]})
    check(f"{name}: un solo esito per gruppo", not mixed, len(mixed))


def verify_splits(m: mf.Manifest, records: list[dict], check=check) -> dict:
    """Split di un manifest (sezione 2 della docstring). Restituisce catena, origine e dev per famiglia."""
    meta, rule = m.meta, m.meta["split"]
    inherited = rule.get("ereditato_da")
    by_group: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_group[r["gruppo"]].append(r)
    chain, chain_error = [m], None
    if inherited:
        try:
            chain = chain_of(m)
        except mf.ManifestError as exc:
            chain_error = str(exc)
        check("catena delle versioni: ogni anello letto e verificato, con lo sha256 di manifest.json registrato dal "
              "figlio, fino alla versione che assegnò gli split", chain_error is None,
              chain_error or [f"{c.meta.get('versione')}: {c.manifest_sha256[:12]}" for c in chain])
        if chain_error is None:
            parent_checks(meta, records, all_records(chain[1]), check)
    origin = chain[-1]
    lineage = {"catena": [{"percorso": str(c.folder), "versione": c.meta.get("versione"),
                           "manifest_sha256": c.manifest_sha256} for c in chain],
               "origine": {"percorso": str(origin.folder), "versione": origin.meta.get("versione"),
                           "manifest_sha256": origin.manifest_sha256}}
    if chain_error is not None:
        check("split ricalcolato sulla versione che li assegnò", False, "catena non verificabile")
        return {**lineage, "dev": {}}
    base = all_records(origin)
    if len(chain) > 1:
        rules = [{k: c.meta["split"].get(k) for k in RULE_FIELDS} for c in chain]
        check("regola degli split (valori, quota, seme, dev per famiglia) uguale lungo la catena",
              all(x == rules[-1] for x in rules))
        check("assegnazione originale: stessi record, gruppi, insiemi, split e posizioni in ogni versione della catena",
              all(_same_identity(records, all_records(c)) for c in chain[1:]))
        worse, allowed = 0, 0
        for child, parent in zip(chain, chain[1:]):
            old = {r["record"]: r["stato"] for r in all_records(parent)}
            for r in all_records(child):
                if r["record"] in old and SEVERITY[r["stato"]] < SEVERITY[old[r["record"]]]:
                    if justified(child.meta, r):
                        allowed += 1
                    else:
                        worse += 1
        if any(isinstance(c.meta.get(REVIEW_FIELD), dict) for c in chain):
            check("catena: nessuna versione migliora lo stato di un record della precedente, salvo le riammissioni con "
                  "l'evidenza della revisione dichiarata dalla versione", worse == 0,
                  {"non_giustificati": worse, "riammissioni_della_revisione": allowed})
        else:
            check("catena: nessuna versione migliora lo stato di un record della precedente", worse == 0, worse)
    base_group: dict[str, list[dict]] = defaultdict(list)
    for r in base:
        base_group[r["gruppo"]].append(r)
    info = {g: {"famiglia": rs[0]["famiglia"], "valutazione": any(r["insieme"] != "train" for r in rs),
                "ammessi": sum(r["stato"] == "ammesso" for r in rs)} for g, rs in base_group.items()}
    again = [mf.assign_splits(info, rule["quota_dev"], rule["seme"]) for _ in range(2)]
    written = {g: rs[0]["split"] for g, rs in base_group.items()}
    current = {g: rs[0]["split"] for g, rs in by_group.items()}
    check("split ricalcolato due volte con quota e seme del manifest" + (
        f" sulla versione {origin.meta.get('versione')} che li assegnò" if len(chain) > 1 else "")
          + ": identico a quello scritto", again[0] == again[1] == written == current,
          sum(again[0].get(g) != current.get(g) for g in current))
    other = mf.assign_splits(info, rule["quota_dev"], rule["seme"] + 1)
    moved = sum(other[g] != written[g] for g in written)
    check("con un altro seme lo split di dev cambia (la scelta dipende dal seme)", moved > 0, moved)
    dev_info = {}
    for fam, d in rule["dev_per_famiglia"].items():
        biggest = max((i["ammessi"] for g, i in info.items() if i["famiglia"] == fam and written[g] == "dev"),
                      default=0)
        dev_info[fam] = {**d, "gruppo_dev_piu_grande": biggest,
                         "entro_la_quota": d["obiettivo"] <= d["dev"] < d["obiettivo"] + max(biggest, 1)}
    check("dev per famiglia (alla versione che assegnò gli split): almeno l'obiettivo, superato al più dall'ultimo "
          "gruppo", all(v["entro_la_quota"] for v in dev_info.values()), dev_info)
    return {**lineage, "dev": dev_info}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=Path)


    ap.add_argument("--out", required=True, type=Path)


    args = ap.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("manifest_check.py va eseguito in un job SLURM")
    if args.out.exists() and any(args.out.iterdir()):
        sys.exit(f"{args.out} non è vuota: scegliere un'altra cartella")
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ---- 1. integrità
    m = mf.load(args.manifest)
    meta = m.meta
    records = [r for shard in m.by_shard.values() for r in shard.values()]
    check("manifest letto e verificato (sha256 dei record, record_id, un solo split per gruppo, conteggi per shard)",
          len(records) == meta["records"]["righe"], len(records))
    disk = [(s["nome"], sha256_file(mf.shard_path(s["percorso"])) == s["sha256"]) for s in meta["shards"]]
    check("shard su disco con gli sha256 del manifest", all(ok for _, ok in disk), [n for n, ok in disk if not ok])
    expected_keys = {
        "train": sorted(r["record"] for r in records if r["split"] == "train" and r["stato"] == "ammesso"),
        "dev": sorted(r["record"] for r in records if r["split"] == "dev" and r["stato"] == "ammesso"),
        "test": sorted(r["record"] for r in records if r["insieme"] == "test" and r["stato"] == "ammesso"),
        "coppie": sorted(r["record"] for r in records if r["insieme"] == "coppie" and r["stato"] == "ammesso"),
        "non_ammessi": sorted(r["record"] for r in records if r["stato"] != "ammesso")}


    derived_ok = []
    for name, ks in expected_keys.items():
        entry = meta["derivati"][f"keys/{name}.txt"]
        path = args.manifest / "keys" / f"{name}.txt"
        derived_ok.append(path.read_text().splitlines() == ks and sha256_file(path) == entry["sha256"]
                          and entry["righe"] == len(ks))
    check("file derivati (keys/) uguali alle chiavi del manifest e ai loro sha256", all(derived_ok), derived_ok)

    # ---- 2. split e gruppi
    by_group: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_group[r["gruppo"]].append(r)
    inherited = meta["split"].get("ereditato_da")
    lineage = verify_splits(m, records)
    dev_info = lineage["dev"]
    check("ogni gruppo ha una sola famiglia", all(len({r["famiglia"] for r in rs}) == 1 for rs in by_group.values()))
    parent: dict[str, str] = {r["record"]: r["record"] for r in records}

    def find(k: str) -> str:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    first: dict[tuple, str] = {}
    for r in records:
        for link in (("pixel", r["immagini"][0]["pixel_sha256"]), ("stato", r["stato_scena_sha256"]),
                     ("coppia", r["coppia"])):
            if link[1] is None:
                continue
            if link in first:
                a, b = find(first[link]), find(r["record"])
                if a != b:
                    parent[max(a, b)] = min(a, b)
            else:
                first[link] = r["record"]
    ours = defaultdict(set)
    for r in records:
        ours[find(r["record"])].add(r["record"])
    check("legami esatti ricalcolati dagli hash del manifest: stessi gruppi",
          sorted(map(sorted, ours.values())) == sorted(sorted(r["record"] for r in rs) for rs in by_group.values()),
          len(ours))
    crossing = [g for g, rs in by_group.items() if len({r["split"] for r in rs}) > 1]
    check("nessun gruppo in due split (train, dev, test)", not crossing, len(crossing))
    eval_train = [r["record"] for r in records if r["split"] in ("train", "dev")
                  and any(x["insieme"] != "train" for x in by_group[r["gruppo"]])]
    check("nessun gruppo legato a test o coppie in train o dev", not eval_train, len(eval_train))


    failed = [r["controllo"] for r in RESULTS if not r["esito"]]
    coverage = {}
    for key, n in meta["conteggi"]["qa_per_split_famiglia_tipo"].items():
        split, fam, qtype = key.split("/")
        coverage.setdefault(f"{fam}/{qtype}", {})[split] = n
    report = {"schema": "manifest-check/3", "job_id": os.environ.get("SLURM_JOB_ID"), "code": code_identity(),
              "args": {k: str(v) for k, v in vars(args).items()},
              "manifest": {"path": str(args.manifest), "manifest_sha256": m.manifest_sha256,
                           "records_sha256": meta["records"]["sha256"], "split_ereditato_da": inherited,
                           "catena": lineage["catena"], "split_assegnati_da": lineage["origine"]},
              "controlli": RESULTS, "falliti": failed, "dev": dev_info, "qa_ammesse_per_compito_e_split": coverage,
              "conteggi_manifest": meta["conteggi"], "seconds": round(time.time() - t0, 1)}
    write_new_json(args.out / "report.json", report)
    print(f"{len(RESULTS) - len(failed)} controlli superati su {len(RESULTS)} ({report['seconds']} s)")
    if failed:
        sys.exit("controlli falliti: " + "; ".join(failed))


if __name__ == "__main__":
    main()
