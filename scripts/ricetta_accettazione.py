#!/usr/bin/env python3
"""Accettazione dell'ingresso unico del training sugli asset completi (job CPU, slurm/ricetta_accettazione_cpu.sbatch).
Cinque verifiche col comando ordinario `scripts/pilota1_addestramento.py ricetta R --verifica --out D
--riferimento-consumati TSV --criterio C`, che attraversa caricamento della ricetta, controlli e costruttore del piano
dell'avvio e si ferma prima di CUDA. Il rapporto di ogni verifica distingue la preparazione (valida o no) dal criterio
richiesto (rispettato o no); uscita 0 conforme, 1 preparazione non valida, 3 criterio non rispettato.

1. **Riferimento**, criterio `coppie` (config/runs/c3-mm1-riferimento-32194.json contro consumati.tsv del run 32194):
   ogni coppia (passo, ID) uguale e piano.tsv identico al file; 57.676 esposizioni, 3.605 lotti, ultimo da 12, sequenza
   19c2d850…; manifest di mm-1 4f3de586…, adapter iniziale 3fe9a1ae…; config del trainer uguale a quella registrata del
   32194 salvo formato e coda, coda storica; destinazione nuova; CUDA non inizializzata. Uscita 0.
2. **Controprova, solo pianificazione**, criterio `sequenza`: copia della ricetta col solo piano.esempi_per_passo 8.
   Stesso corpus (manifest, file, conteggi), stessi ID nello stesso ordine del riferimento e dei consumati, confini dei
   lotti diversi, 7.210 lotti, ultimo da 4. Uscita 0.
3. **Criterio sbagliato sul riferimento** (`sequenza`): preparazione valida, criterio non rispettato perché i confini
   coincidono, uscita 3.
4. **Criterio sbagliato sul batch 8** (`coppie`): preparazione valida, criterio non rispettato, uscita 3.
5. **Digest errato**: copia col solo corpus.manifest_sha256 cambiato. Preparazione non valida (errore sul manifest del
   corpus coi due sha256), confronto non eseguito, uscita 1, prima del piano.

Copie in --out/ricette, uscite di ogni prova in --out/<prova> con il log in --out/<prova>.log, rapporto in
--out/accettazione.json. Esce con 1 se un'attesa non è rispettata. Il riservato non si tocca. Solo in un job CPU."""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from limite_vl import piano as piani  # noqa: E402
from limite_vl import provenance  # noqa: E402
from limite_vl import ricetta as ricette  # noqa: E402

TRAINER = ROOT / "scripts/pilota1_addestramento.py"
STORICA = ROOT / "config/runs/f1-architetture-3-C.json"  # config registrata del run 32194
ATTESO = {"esposizioni": 57676, "passi": 3605, "ultimo_lotto": 12, "passi_batch_8": 7210, "ultimo_lotto_batch_8": 4,
          "sha256_flusso": "19c2d850c6a09e1b01728962ca4e8b1faa2a201430fd3f5c04c3b39968df4ea6",
          "manifest_corpus": "4f3de5861898a85136b2d2b5fbacb409e7216a26f4f5d243fd5fd69f9b47e750",
          "adapter_iniziale": "3fe9a1ae9ca74a28ec52511cfc73e00642f1e7cb6c06d26f6a7a5ccd7ac76e0e",
          "consumati_tsv": "026d2edafacd436dd94c5540059f18ba1d61923a34a75f0bf6b7de0fc05c3476"}


def copia(ric: dict, chiave: str, valore, path: Path) -> dict:
    """Copia della ricetta con il solo campo `chiave` (percorso puntato) cambiato, scritta in path."""
    out = copy.deepcopy(ric)
    *testa, ultima = chiave.split(".")
    d = out
    for k in testa:
        d = d[k]
    d[ultima] = valore
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def verifica(ricetta: Path, out: Path, riferimento: Path, criterio: str) -> tuple[int, dict | None, float]:
    """Il comando di verifica CPU del trainer in un sottoprocesso: (uscita, rapporto o None, secondi)."""
    cmd = [sys.executable, "-u", "-B", str(TRAINER), "ricetta", str(ricetta), "--verifica", "--out", str(out),
           "--riferimento-consumati", str(riferimento), "--criterio", criterio]
    t0 = time.time()
    with open(out.with_suffix(".log"), "w", encoding="utf-8") as fh:
        fh.write(" ".join(cmd) + "\n")
        fh.flush()
        code = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT, env=os.environ).returncode
    reps = sorted(out.glob("verifica-*.json"))
    return code, (json.loads(reps[0].read_text(encoding="utf-8")) if len(reps) == 1 else None), round(time.time() - t0, 1)


def senza(d: dict, *chiavi) -> dict:
    return {k: v for k, v in d.items() if k not in chiavi}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ricetta", type=Path, required=True, help="config/runs/c3-mm1-riferimento-32194.json")
    ap.add_argument("--consumati", type=Path, required=True, help="consumati.tsv del run 32194")
    ap.add_argument("--out", type=Path, required=True, help="cartella nuova")
    args = ap.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("ricetta_accettazione.py va eseguito in un job SLURM")
    provenance.refuse_existing(args.out)
    (args.out / "ricette").mkdir(parents=True)
    t0 = time.time()
    ric = ricette.carica(args.ricetta)
    b8_path, errato_path = args.out / "ricette/batch-8.json", args.out / "ricette/digest-errato.json"
    b8 = copia(ric, "piano.esempi_per_passo", 8, b8_path)
    sha = ric["corpus"]["manifest_sha256"]
    errato = copia(ric, "corpus.manifest_sha256", sha[:-1] + ("1" if sha[-1] == "0" else "0"), errato_path)
    prove = {}
    for nome, path, criterio in (("riferimento", args.ricetta, "coppie"), ("batch-8", b8_path, "sequenza"),
                                 ("riferimento-sequenza", args.ricetta, "sequenza"), ("batch-8-coppie", b8_path, "coppie"),
                                 ("digest-errato", errato_path, "coppie")):
        code, rep, secondi = verifica(path, args.out / nome, args.consumati, criterio)
        prove[nome] = {"ricetta": str(path), "sha256_ricetta": provenance.sha256_file(path), "criterio": criterio,
                       "uscita": code, "secondi": secondi, "esito": rep and rep.get("esito"),
                       "preparazione": rep and rep.get("preparazione"),
                       "criterio_rispettato": rep and (rep.get("confronto_consumati") or {}).get("rispettato"),
                       "errore": rep and rep.get("errore")}
        prove[nome]["rapporto"] = rep
    r, b, e = (prove[k]["rapporto"] or {} for k in ("riferimento", "batch-8", "digest-errato"))
    rs, bk = (prove[k]["rapporto"] or {} for k in ("riferimento-sequenza", "batch-8-coppie"))
    rp, bp = r.get("piano", {}), b.get("piano", {})
    rc, bc = r.get("confronto_consumati", {}), b.get("confronto_consumati", {})
    storica = json.loads(STORICA.read_text(encoding="utf-8"))
    tsv_r, tsv_b = args.out / "riferimento/piano.tsv", args.out / "batch-8/piano.tsv"
    id_r = [s for _, s in piani.leggi_tsv(tsv_r)] if tsv_r.is_file() else None
    id_b = [s for _, s in piani.leggi_tsv(tsv_b)] if tsv_b.is_file() else None
    controlli = {
        "riferimento, criterio coppie: preparazione valida, criterio rispettato, esito conforme, uscita 0": (
            prove["riferimento"]["uscita"] == 0 and r.get("esito") == "conforme" and r.get("uscita") == 0
            and r.get("preparazione") == {"esito": "valida"} and rc.get("criterio") == "coppie"
            and rc.get("rispettato") is True),
        "riferimento: CUDA non inizializzata, nessuna GPU interrogata": r.get("cuda_inizializzata") is False
                                                                       and r.get("gpu") is None,
        "riferimento: 57.676 esposizioni, 3.605 lotti, ultimo da 12": (
            rp.get("esposizioni"), rp.get("passi"), rp.get("ultimo_lotto")) == (
            ATTESO["esposizioni"], ATTESO["passi"], ATTESO["ultimo_lotto"]),
        "riferimento: sequenza degli ID 19c2d850…": rp.get("sha256_flusso") == ATTESO["sha256_flusso"],
        "riferimento: ogni coppia (passo, ID) uguale a consumati.tsv del 32194": rc.get("coppie_uguali") is True
                                                                                and rc.get("esposizioni") == ATTESO["esposizioni"]
                                                                                and rc.get("lotti") == ATTESO["passi"]
                                                                                and rc.get("ultimo_lotto") == ATTESO["ultimo_lotto"],
        "riferimento: piano.tsv identico byte per byte a consumati.tsv (026d2eda…)": (
            rc.get("sha256") == ATTESO["consumati_tsv"] and rc.get("file_uguale_al_piano_tsv") is True
            and tsv_r.is_file() and provenance.sha256_file(tsv_r) == ATTESO["consumati_tsv"]),
        "riferimento: manifest di mm-1 4f3de586…": r.get("dati_f1", {}).get("manifest_sha256") == ATTESO["manifest_corpus"],
        "riferimento: adapter iniziale 3fe9a1ae…": r.get("inizializzazione", {}).get("adapter_sha256") == ATTESO["adapter_iniziale"],
        "riferimento: config del trainer uguale a quella del 32194 salvo formato e coda, coda storica": (
            "config" in r and not ricette.differenze(senza(r["config"], "formato", "coda"), senza(storica, "formato"))
            and r["config"].get("coda") == "storica" and r.get("coda_collator") == "storica"),
        "riferimento: flusso uguale a quello registrato dalla preparazione, stesso batch": (
            rp.get("confronto_preparazione", {}).get("stesso_flusso") is True
            and rp.get("confronto_preparazione", {}).get("stessi_esempi_per_passo") is True),
        "riferimento: pesi della ricetta e destinazione nuova": (
            r.get("pesi_ricetta", {}).get("uguali_alla_ricetta") is True and r.get("destinazione", {}).get("stato") == "nuova"),
        "batch 8: copia diversa dalla ricetta solo in piano.esempi_per_passo": ricette.differenze(b8, ric) == [
            "piano.esempi_per_passo"],
        "batch 8, criterio sequenza: preparazione valida, criterio rispettato, esito conforme, uscita 0": (
            prove["batch-8"]["uscita"] == 0 and b.get("esito") == "conforme" and b.get("preparazione") == {"esito": "valida"}
            and bc.get("criterio") == "sequenza" and bc.get("rispettato") is True),
        "batch 8: stesso corpus (manifest, file, conteggi, insiemi, adapter)": (
            bool(b) and all(not ricette.differenze(b.get(k), r.get(k)) for k in ("dati_f1", "dati", "insiemi"))
            and b.get("inizializzazione", {}).get("adapter_sha256") == ATTESO["adapter_iniziale"]),
        "batch 8: config del trainer diversa solo in esempi_per_passo": (
            "config" in b and "config" in r and ricette.differenze(b["config"], r["config"]) == ["esempi_per_passo"]),
        "batch 8: stessi ID nello stesso ordine del riferimento e dei consumati": (
            bp.get("sha256_flusso") == ATTESO["sha256_flusso"] and bc.get("sequenza_uguale") is True
            and id_r is not None and id_r == id_b),
        "batch 8: 7.210 lotti, ultimo da 4, 57.676 esposizioni": (
            bp.get("passi"), bp.get("ultimo_lotto"), bp.get("esposizioni")) == (
            ATTESO["passi_batch_8"], ATTESO["ultimo_lotto_batch_8"], ATTESO["esposizioni"]),
        "batch 8: coppie (passo, ID) diverse dai consumati del batch 16": bc.get("coppie_uguali") is False,
        "riferimento col criterio sequenza: preparazione valida, criterio NON rispettato (confini uguali), uscita 3": (
            prove["riferimento-sequenza"]["uscita"] == 3 and rs.get("esito") == "non conforme"
            and rs.get("preparazione") == {"esito": "valida"}
            and (rs.get("confronto_consumati") or {}).get("rispettato") is False
            and (rs.get("confronto_consumati") or {}).get("coppie_uguali") is True),
        "batch 8 col criterio coppie: preparazione valida, criterio NON rispettato (confini diversi), uscita 3": (
            prove["batch-8-coppie"]["uscita"] == 3 and bk.get("esito") == "non conforme"
            and bk.get("preparazione") == {"esito": "valida"}
            and (bk.get("confronto_consumati") or {}).get("rispettato") is False
            and (bk.get("confronto_consumati") or {}).get("sequenza_uguale") is True),
        "digest errato: copia diversa dalla ricetta solo in corpus.manifest_sha256": ricette.differenze(errato, ric) == [
            "corpus.manifest_sha256"],
        "digest errato: preparazione non valida coi due sha256 completi, confronto non eseguito, uscita 1": (
            prove["digest-errato"]["uscita"] == 1 and e.get("esito") == "non conforme"
            and (e.get("preparazione") or {}).get("esito") == "non valida"
            and (e.get("confronto_consumati") or {}).get("rispettato", "assente") is None
            and all(x in (e.get("errore") or "") for x in ("corpus.manifest_sha256", sha,
                                                          errato["corpus"]["manifest_sha256"]))),
        "digest errato: rifiutato prima del piano (nessun piano nel rapporto, nessun piano.tsv)": (
            bool(e) and "piano" not in e and not (args.out / "digest-errato/piano.tsv").exists()),
    }
    falliti = [k for k, ok in controlli.items() if not ok]
    rapporto = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT),
                "comando": sys.argv, "atteso": ATTESO,
                "osservato": {"riferimento": {k: rp.get(k) for k in ("esposizioni", "passi", "ultimo_lotto", "sha256_flusso",
                                                                     "sha256_piano_tsv")},
                              "batch-8": {k: bp.get(k) for k in ("esposizioni", "passi", "ultimo_lotto", "sha256_flusso",
                                                                 "sha256_piano_tsv")},
                              "consumati_32194": {k: rc.get(k) for k in ("file", "sha256", "esposizioni", "lotti",
                                                                         "ultimo_lotto", "sha256_sequenza")},
                              "manifest_corpus": r.get("dati_f1", {}).get("manifest_sha256"),
                              "adapter_iniziale": r.get("inizializzazione", {}).get("adapter_sha256"),
                              "errore_digest_errato": e.get("errore")},
                "controlli": controlli, "falliti": falliti,
                "prove": {k: {kk: vv for kk, vv in v.items() if kk != "rapporto"} for k, v in prove.items()},
                "esito": "conforme" if not falliti else "non conforme", "durata_s": round(time.time() - t0, 1)}
    provenance.write_new_json(args.out / "accettazione.json", rapporto)
    for k, ok in controlli.items():
        print(("ok   " if ok else "FAIL ") + k)
    print(f"ESITO: {rapporto['esito']} ({rapporto['durata_s']} s) -> {args.out / 'accettazione.json'}", flush=True)
    return 0 if not falliti else 1


if __name__ == "__main__":
    sys.exit(main())
