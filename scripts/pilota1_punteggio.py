#!/usr/bin/env python3
"""Punteggio di un'esecuzione del pilota 1 (docs/SCHEDA_PILOTA_1.md §7.4), dopo l'inferenza: unisce le predizioni con
l'ID opaco (scripts/pilota1_addestramento.py predici) alla chiave del pacchetto di valutazione e calcola la metrica per
coppie di limite_vl.pilota1_correttore.metriche_esecuzione.

- La chiave (`insiemi-1-chiave/<insieme>/chiave.jsonl`) dà l'elenco degli ID attesi per insieme e compito: 150 coppie
  per compito sullo sviluppo, 300 sul riservato.
- Predizioni duplicate, ID inattesi o campi diversi da id, testo, eos e token_generati fanno fallire il punteggio.
- Le predizioni mancanti restano nel denominatore e rendono l'esecuzione «incompleta» (uscita 2).
- Il riservato si apre solo con --conferma-riservato: una valutazione per run, annotata nel ledger.
- Per compito riporta anche le uscite vuote (testo vuoto), senza risposta finale (estrazione vuota o ragionamento non
  chiuso), troncate (senza EOS entro il limite di token, se la predizione lo registra) e non interpretabili.
- Con --coppie (coppie.jsonl degli insiemi) la metrica si riporta anche sulle coppie segnalate per incroci stretti o
  quasi contatti (pilota1_dati.coppie_segnalate, 5 sullo sviluppo e 8 sul riservato nel job 31880), col loro
  denominatore; le coppie segnalate restano nel punteggio primario (decisione di Davide del 2026-12-01).

Scrive --out (JSON nuovo) con metrica per compito, esiti per ID e sha256 di chiave e predizioni. Solo libreria standard;
in un job CPU sul cluster.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from limite_vl import pilota1_correttore as corr  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402
from limite_vl import provenance  # noqa: E402


def qualita_uscite(result: dict, preds: list[dict]) -> dict:
    """Per compito: uscite vuote, senza risposta finale, troncate (eos falso) e non interpretabili."""
    by_id = {p["id"]: p for p in preds}
    out = {}
    for task in corr.TASKS:
        items = [it for it in result["per_id"] if it["compito"] == task and it["id"] in by_id]
        texts = {it["id"]: by_id[it["id"]]["testo"] for it in items}
        out[task] = {"predizioni": len(items), "vuote": sum(1 for t in texts.values() if not t.strip()),
                     "senza_risposta_finale": sum(1 for t in texts.values() if not corr.estrai(t)),
                     "troncate": sum(1 for it in items if by_id[it["id"]].get("eos") is False),
                     "eos_registrato": sum(1 for it in items if "eos" in by_id[it["id"]]),
                     "non_interpretabili": sum(1 for it in items if it["esito"] == "non interpretabile")}
    return out


def punteggio(chiave: Path, predizioni: Path, insieme: str, coppie: Path | None = None) -> dict:
    righe_chiave = dati.leggi_jsonl(chiave)
    attesi = corr.attesi_da_chiave(righe_chiave, insieme)
    escluse = corr.escluse_da_chiave(righe_chiave, insieme)
    groups = None
    if coppie is not None:
        flagged = dati.coppie_segnalate(coppie, insieme)
        groups = {"segnalate": flagged}
    preds_tutte = dati.leggi_jsonl(predizioni)
    preds = [p for p in preds_tutte if p.get("id") not in escluse]  # coppie escluse: fuori dal punteggio cieco
    result = corr.metriche_esecuzione(attesi, preds, insieme, sottogruppi=groups)
    result["escluse"] = {"coppie": sorted(set(escluse.values())), "id": len(escluse),
                         "predizioni_tolte": len(preds_tutte) - len(preds)}
    result["qualita_uscite"] = qualita_uscite(result, preds)
    if coppie is not None:
        result["segnalate"] = {"coppie": sorted(flagged), "numero": len(flagged),
                               "attese_dal_job_31880": dati.SEGNALATE_ATTESE.get(insieme),
                               "regola": f"angolo < {dati.SOGLIA_GRADI}° o distanza < {dati.SOGLIA_PX} px in una variante",
                               "coppie_jsonl_sha256": provenance.sha256_file(coppie)}
    result["file"] = {"chiave": {"percorso": str(chiave), "sha256": provenance.sha256_file(chiave)},
                      "predizioni": {"percorso": str(predizioni), "sha256": provenance.sha256_file(predizioni)}}
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chiave", type=Path, required=True)
    ap.add_argument("--predizioni", type=Path, required=True)
    ap.add_argument("--insieme", choices=sorted(corr.COPPIE_ATTESE), required=True)
    ap.add_argument("--conferma-riservato", action="store_true")
    ap.add_argument("--coppie", type=Path, help="coppie.jsonl degli insiemi: metrica anche sulle coppie segnalate")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.insieme == "riservato" and not args.conferma_riservato:
        sys.exit("il riservato si apre una volta per run: serve --conferma-riservato")
    provenance.refuse_existing(args.out)
    result = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT),
              **punteggio(args.chiave, args.predizioni, args.insieme, args.coppie)}
    provenance.write_new_json(args.out, result)
    for task, m in result["per_compito"].items():
        print(f"{task}: {m['coppie_corrette']}/{m['coppie_attese']} coppie, IC95 [{m['ic95'][0]:.3f}, {m['ic95'][1]:.3f}], "
              f"esiti {m['esiti']}")
    for name, per_task in result.get("sottogruppi", {}).items():
        for task, m in per_task.items():
            print(f"{name}, {task}: {m['coppie_corrette']}/{m['coppie']} coppie, IC95 [{m['ic95'][0]:.3f}, {m['ic95'][1]:.3f}]")
    print(f"ESECUZIONE: {result['esecuzione']} ({result['predizioni']} predizioni, {result['mancanti']} mancanti) -> {args.out}")
    return 0 if result["completa"] else 2


if __name__ == "__main__":
    sys.exit(main())
