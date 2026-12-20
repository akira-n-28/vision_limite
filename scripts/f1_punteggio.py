#!/usr/bin/env python3
"""Valutazione di un run del trainer, dopo il training, in un job CPU (slurm/evaluate.sbatch): punteggi di tutti i
passi di valutazione previsti dalla config del run, con le chiavi aperte solo qui (limite_vl.valutazione_run). Vale per
ogni run di scripts/pilota1_addestramento.py nei formati F1, dalla ricetta o storico (per esempio C3/mm-1, job 32194):
non servono altre architetture, sigle, un passo finale fissato, misure di latenza o risultati di confronti storici.

    f1_punteggio.py --run RUN --chiave CHIAVI [--chiave-pilota CHIAVE_PILOTA] [--out DIR]
                    [--corpus DIR] [--insiemi DIR]

- `--chiave`: chiavi dei pacchetti del corpus (per mm-1 `$DATA_ROOT/f1/mm-1-chiave`), verificate col campo
  file_chiave del manifest del corpus registrato dal run;
- `--chiave-pilota`: chiave degli insiemi del pilota (`$DATA_ROOT/pilota-1/insiemi-1-chiave`), solo se il run valuta
  lo sviluppo del pilota o le immagini neutre; se ne apre solo sviluppo/chiave.jsonl;
- `--corpus`, `--insiemi`: solo se le cartelle dei dati non sono più quelle registrate dal run (lo sha256 dei manifest
  resta quello registrato);
- `--out`: cartella nuova, fuori dal run; predefinita `$OUTPUT_ROOT/valutazioni/<nome del run>-<job>`.

Uscite: `valutazione.json` (identità del run e dei dati, completamento e tentativi, chiavi, controlli, mancanze, per
passo completezza, uscite senza EOS, punteggi dei pacchetti, primario se applicabile, supplemento e informazione
visiva, costi) e `per_id.jsonl` (una riga per passo, pacchetto e ID: esito 0/1 e campi della chiave, per i confronti
appaiati). Uscita 0 se la valutazione è completa, 3 se i risultati scritti sono parziali (run incompleto, passi o
pacchetti mancanti, nessuna valutazione prevista, discordanze nei registri, chiavi o dati non verificati, file non
previsti), 1 per gli errori.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from limite_vl import provenance  # noqa: E402
from limite_vl import valutazione_run as R  # noqa: E402

PARZIALE = 3


def destinazione(args) -> Path:
    if args.out is not None:
        return args.out
    root = os.environ.get("OUTPUT_ROOT")
    if not root:
        sys.exit("--out assente e OUTPUT_ROOT non definita (caricare config/paths.env)")
    return Path(root) / "valutazioni" / f"{args.run.resolve().name}-{os.environ['SLURM_JOB_ID']}"


def dentro(a: Path, b: Path) -> bool:
    a, b = a.resolve(), b.resolve()
    return a == b or b in a.parents


def tabella(res: dict) -> str:
    pct = lambda x: "–" if x is None else f"{100 * x:.2f}"  # noqa: E731
    lines = [f"# Valutazione di {res['identita']['nome']}: {res['stato']}", "",
             f"Controlli: {', '.join(k for k, v in res['controlli'].items() if not v) or 'tutti superati'} "
             f"{'non superati' if not res['completa'] else ''}".rstrip(), "",
             "| Passo | Pacchetti incompleti | Primario | Geometria | Grafici | Formule | Pagine | PlotQA | UniMER |",
             "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for step, p in res["passi"].items():
        pr = p["primario"]
        if pr.get("disponibile"):
            v = pr["punteggi"]
            cells = [pct(v[k]) for k in ("primario", "geometria", "grafici", "formule", "pagine", "plotqa", "unimer")]
        else:
            cells = ["non applicabile" if not pr["applicabile"] else "non disponibile"] + ["–"] * 6
        lines.append(f"| {step} | {', '.join(p['incompleti']) or '–'} | " + " | ".join(cells) + " |")
    if not res["valutazioni_previste"]:
        lines += ["", "Nessun pacchetto di valutazione previsto."]
    if res["mancanze"]:
        voci = (f"passo {m['passo']} {m.get('pacchetto', '')} {m['motivo']}".replace("  ", " ")
                for m in res["mancanze"][:10])
        lines += ["", "Mancanze: " + "; ".join(voci)]
    c = res["costi"]
    lines += ["", f"Costi: {c['passi']} passi nelle mediane, {c['tentativi']} tentativi con esito, secondi per passo "
              f"{c['secondi_mediana']}, ottimizzatore {c['secondi_ottimizzatore_mediana']}, memoria "
              f"{c['memoria_picco_gib']} GiB, ore dei job {c['ore_gpu']}, ore delle valutazioni {c['ore_valutazioni']}"]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="cartella del run (config.json, predizioni/, registri)")
    ap.add_argument("--chiave", type=Path, help="chiavi dei pacchetti del corpus")
    ap.add_argument("--chiave-pilota", type=Path, help="chiave degli insiemi del pilota (si apre solo sviluppo/)")
    ap.add_argument("--corpus", type=Path, help="cartella del corpus, se diversa da quella registrata")
    ap.add_argument("--insiemi", type=Path, help="cartella degli insiemi del pilota, se diversa da quella registrata")
    ap.add_argument("--out", type=Path, help="cartella nuova dei risultati, fuori dal run")
    args = ap.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("f1_punteggio.py va eseguito in un job SLURM (slurm/evaluate.sbatch)")
    if args.chiave_pilota is not None and "riservato" in args.chiave_pilota.parts:
        sys.exit("solo sviluppo: la chiave del riservato non si apre")
    if not (args.run / "config.json").is_file():
        sys.exit(f"{args.run}: config.json assente, non è la cartella di un run del trainer")
    out = destinazione(args)
    for nome, d in (("run", args.run), ("chiave", args.chiave), ("chiave-pilota", args.chiave_pilota)):
        if d is not None and dentro(out, d):
            sys.exit(f"--out {out} dentro --{nome} {d}: i risultati vanno in una cartella separata")
    provenance.refuse_existing(out)
    out.mkdir(parents=True)
    with provenance.HashingTextWriter(out / "per_id.jsonl") as w:  # sha256 durante la scrittura, senza rilettura
        res = R.valuta(args.run, args.chiave, args.chiave_pilota, lambda righe: [w.write_json_line(r) for r in righe],
                       cartelle={"corpus": args.corpus, "insiemi": args.insiemi}, env=os.environ)
        per_id = w.close()
    res = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT),
           "comando": {"run": str(args.run), "chiave": None if args.chiave is None else str(args.chiave),
                       "chiave_pilota": None if args.chiave_pilota is None else str(args.chiave_pilota),
                       "corpus": None if args.corpus is None else str(args.corpus),
                       "insiemi": None if args.insiemi is None else str(args.insiemi), "out": str(out)},
           **res, "per_id": {"file": "per_id.jsonl", "sha256": per_id["sha256"], "righe": per_id["lines"]}}
    provenance.write_new_json(out / "valutazione.json", res)
    print(tabella(res), flush=True)
    print(f"ESITO: valutazione {res['stato']} -> {out}", flush=True)
    return 0 if res["completa"] else PARZIALE


if __name__ == "__main__":
    sys.exit(main())
