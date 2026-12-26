"""Barriera nei job Slurm. Il checkout può differire solo per il ledger dei predecessori."""
import json
import os
from pathlib import Path
import subprocess
import sys


def git(*args):
    return subprocess.check_output(["git", *args])


def esigi(ok, motivo):
    if not ok:
        raise ValueError(motivo)


def verifica(sha, lavori):
    esigi(git("rev-parse","HEAD").decode().strip() == sha and
          git("branch","--show-current").strip() == b"tesi/c3-essenziale", "commit o ramo")
    esigi(not git("ls-files","--others","--exclude-standard") and
          not git("diff","HEAD","--",".",":(exclude)runs/ledger.tsv"), "sorgenti")
    base = git("show","HEAD:runs/ledger.tsv")
    attuale = Path("runs/ledger.tsv").read_bytes()
    esigi(attuale.startswith(base), "prefisso ledger")
    righe = [l.split("\t",4) for l in attuale[len(base):].decode().splitlines()]
    esigi([r[1] for r in righe] == lavori and all(len(r) == 5 and r[3] == "ok" for r in righe),
          "predecessori ledger")


if __name__ == "__main__":
    lavori = os.environ["C3_PRIOR"].split(":")[1:]
    verifica(os.environ["C3_SHA"], lavori)
    if sys.argv[1] == "train":
        zero = os.environ["C3_ESITO"]
        esigi(zero in lavori, "passo zero")
        prova = json.loads((Path("outputs/recupero-c3")/zero/"indice.json").read_bytes())
        esigi(prova["job"] == zero and prova["braccio"] == "I" and prova["logiche"] == 52
              and prova["completo"] and prova["codice"]["commit"] == os.environ["C3_SHA"]
              and prova["generazione"] in lavori and prova["riusi"] == 0, "passo zero incompleto")
    print("Sorgenti e ledger verificati", os.environ["C3_SHA"], lavori)
