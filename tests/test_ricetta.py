#!/usr/bin/env python3
"""Test CPU dell'ingresso unico del training (limite_vl.ricetta, limite_vl.piano e il sottocomando `ricetta` di
scripts/pilota1_addestramento.py). Controlla:
- ricetta di riferimento (config/runs/c3-mm1-riferimento-32194.json): valida; config del trainer uguale a quella
  registrata del run 32194 salvo formato (limite-vl-f1/7) e coda esplicita (la storica del 32194), con le chiavi nello
  stesso ordine; adapter iniziale e corpus del 32194; percorsi uguali a quelli del lancio storico (comando nel manifest
  del 32194, se la copia c'è) e destinazione nuova sotto ${OUTPUT_ROOT}/runs/;
- validazione: chiavi mancanti o in più, tipi, sha256, percorsi (assoluti, radici sconosciute, ..), destinazione fuori
  da runs/ o con un nome non ammesso, valori non ancora supportati (esempi per riga, loss), prodotti dei proiettori
  bf16 senza encoder BF16 o con generazione_batch diverso da 1, fp16 o non stringa,
  insiemi e pacchetti del pilota, valori del trainer (coda, rami, NorMuon); risoluzione dei percorsi con le radici;
- piano (esito noto): flusso e lotti di pilota1_dati.ordine e lotti, identità, piano.tsv nel formato di consumati.tsv,
  batch diverso con lo stesso flusso, confronto col flusso della preparazione e coi consumati, criteri `coppie` e
  `sequenza`; registro (piano.verifica_registro): prefisso fino al checkpoint coppia per coppia nella stessa posizione,
  scena giusta nel passo sbagliato e scene scambiate rifiutate, righe dopo il checkpoint scartate, riga finale troncata;
  sui piani già consumati o verificati (consumati.tsv del 32194, piano.tsv a batch 8 dell'accettazione 32360: copie sul
  Mac o originali in $OUTPUT_ROOT sul cluster) le coppie a batch 16, la sequenza a batch 8, i due criteri e il registro
  del 32194 alterato (passo 10 -> 9, che il vecchio confronto dei soli ID accettava);
- numerazione dei passi del riferimento (piano.leggi_tsv): 0:A, 0:B, 1:C contro 1:A, 1:B, 2:C (stessi confini, passi
  traslati: rifiutato alla riga 2, mentre il vecchio criterio sequenza lo accettava), salto, ritorno, confini cambiati
  validi, lotti di lunghezza variabile; piani a batch 16 e 8 dell'accettazione 32365 letti e confrontati, e la loro
  versione traslata rifiutata;
- launcher slurm/train_inizializza_cpu.sbatch con srun finto: seme dei pesi, comando, ricetta definitiva e uscita;
- launcher slurm/train_verifica_cpu.sbatch (bash con un srun finto): invocazioni incomplete, fra cui RICETTA "" coppie e
  il criterio vuoto, rifiutate con 2 prima di srun e del ledger; la sola ricetta e le forme a tre argomenti accettate;
- piano passato ad addestra: parametri della config e scene note, altrimenti rifiutato;
- destinazione: nuova, registrata, ripresa compatibile; rifiutate ricetta e piano diversi, piano.tsv alterato,
  cartella estranea o incompleta; registrazione pubblicata con un rename, preparazione interrotta rimossa e rifatta,
  preparazione con file estranei lasciata; esclusiva (lock POSIX su .<nome>.lock) fra il padre e processi figli: un
  secondo ingresso rifiutato col proprietario, rilascio all'uscita, presa subito dopo il SIGKILL del proprietario;
- ingresso ordinario fino ad addestra con il collaudo ridotto dei modelli piccoli veri (Violetto e SigLIP2 di
  tests/test_f1_architetture.py, architettura C3) su un corpus mm-1 finto: verifica CPU senza modello, senza CUDA e
  senza scritture nella destinazione; avvio che passa ad addestra la config validata e il piano registrato, con
  consumati.tsv identico a piano.tsv; verifiche coi due criteri (uscite 0 e 3, preparazione e criterio distinti) e
  con un riferimento a passi traslati (preparazione valida, confronto fallito con la causa anche nell'output, uscita 3);
  nuovo avvio di un run completo; batch cambiato nella sola ricetta (stessa destinazione rifiutata, destinazione nuova
  accettata), con interruzione e ripresa; ripresa con la scena giusta nel passo sbagliato rifiutata a registri intatti;
  registro alterato durante l'ultimo passo rilevato a fine run; ripresa rifiutata con una ricetta diversa; digest del
  corpus errato rifiutato in verifica e nell'avvio; copie alterate di corpus e insiemi (manifest non conforme, archivio
  diverso dal manifest, PNG diverso dalla selezione, compito escluso, manifest degli insiemi diverso dalla ricetta)
  rifiutate nell'avvio prima del modello e della registrazione; main() con --verifica e il criterio, senza CUDA e senza
  criterio;
  la CLI espone inizializza, ricetta e predici, e il sottocomando ritirato addestra è rifiutato da argparse (uscita 2);
- diagnostica per tensore (addestramento.diagnostica_tensori_ogni_passi): campo facoltativo, 0, 1 e 3 accettati, valori
  negativi, booleani, decimali, stringhe e null rifiutati dalla ricetta e da valida_config; nella config solo se
  dichiarato, quindi la ricetta del 32194 risolve la config di prima e una destinazione registrata con quella si
  riprende, mentre dichiarare il campo (anche 1) la rende un'altra ricetta; sul collaudo ridotto, a batch 4 (13 passi),
  modalità storica, 1, 0 e 3 con loss, coppie (passo, ID), checkpoint (adapter, ottimizzatore, schedule), predizioni e
  campi non diagnostici di passi.jsonl uguali esattamente, misure campionate uguali alle storiche ai passi 2, 5, 8, 11 e
  null negli altri; interruzione dopo il checkpoint del passo 4 e ripresa con la cadenza assoluta (5, 8, 11, non 6, 9,
  12), uguale al run continuo; cadenza nella ricetta, nella config, nel manifest e nell'esito;
- precisione mista (modello.vision_precision e modello.prodotti_proiettori "bf16"): nella config solo prodotti_proiettori
  "bf16" dopo la coda, la ricetta del 32194 risolve la config di prima e la destinazione registrata dal codice
  precedente si riprende solo con quella; valida_config rifiuta fp32 esplicito, fp16, non stringhe, encoder non BF16,
  generazione_batch diverso da 1 e il campo fuori da f1/7. Sul collaudo ridotto (batch 16, 4 passi, valutazione al
  passo 2): torre BF16, prodotti bf16 in tutte le fc1 e fc2 e adapter float32 dalla costruzione, con richiesta, effettiva
  e attesa nel manifest; pesi iniziali registrati con l'encoder fp32 accettati con la differenza registrata, mentre
  l'encoder BF16 senza prodotti misti li rifiuta come prima e sha256 e norm restano controllati; loss del passo 0 uguale
  a quella calcolata a parte coi prodotti bf16 sugli stessi pesi e lotto e diversa da quella coi prodotti fp32; prodotti
  bf16 contati da modeling.linear_bf16_float32 in ogni passo (anche il primo dopo la valutazione e dopo la ripresa) e
  mai nella generazione, che usa i prodotti fp32 con la torre BF16 e batch 1; interruzione durante la valutazione del
  passo 2 (checkpoint salvato, predizioni non scritte) e ripresa che la completa e prosegue, uguale al run continuo in
  loss, coppie (passo, ID), checkpoint (adapter, ottimizzatori, schedule) e predizioni; adapter e stati degli
  ottimizzatori float32; una valutazione che non ripristina i prodotti ferma il run; il percorso storico resta senza
  sonda, senza prodotti bf16 e senza chiavi nuove;
- predizioni (pilota1_dati.scrivi_predizioni e stato_predizioni, esito noto): formato invariato, file definitivo solo
  completo (nessun file parziale dopo un errore di campi, serializzazione, I/O o pubblicazione, nessun temporaneo
  rimasto), file esistente non sovrascritto, temporaneo di un processo ucciso che non blocca; stati assente, completo,
  troncato (anche a metà di un carattere UTF-8), prefisso e file vuoto; file estranei (stessi ID permutati, altri ID con
  lo stesso numero di righe, righe o record in più, riga non JSON, campi, riga vuota) e permessi come errori. Ripresa
  attraverso il valutatore reale sul collaudo ridotto (due pacchetti al passo 2): interruzione durante la scrittura del
  secondo, lasciato troncato o con un prefisso come dal codice precedente; il primo resta identico byte per byte e non
  si rigenera, il secondo si rigenera con gli ID attesi, il run prosegue ed è uguale al continuo (predizioni,
  checkpoint, loss); un file estraneo con lo stesso numero di righe ferma il run senza toccarlo;
- identità dei pacchetti di valutazione (mm-sviluppo del corpus, pilota-sviluppo con immagini originali e neutre
  degli insiemi): con dati invariati righe, immagini e identità uguali coi manifest letti dall'avvio e con quelli su
  disco; dopo una sostituzione coerente di file e manifest con gli stessi ID (immagini, domanda, immagini neutre) i
  manifest su disco la accettano, quelli dell'avvio la rifiutano col file nel messaggio; ricetta senza insiemi coi soli
  pacchetti del corpus; nel run, sostituzione dopo l'avvio rifiutata prima della generazione e, in ripresa con le
  predizioni complete già presenti, prima di riusarle;
- processi veri (questo file con --figlio, come un job): due avvii sulla stessa destinazione (il secondo e il padre
  escono con 4 senza toccare nulla), SIGKILL del proprietario e rilancio che riprende dal suo checkpoint, SIGKILL durante
  la registrazione (destinazione assente, rilancio che la rifà) e durante il modello (destinazione completa, ripresa dal
  passo 0).
Importa torch e transformers: sul portatile o in un job CPU (slurm/tests_cpu.sbatch tests/test_ricetta.py). La cartella
di prova è LIMITE_TEST_DIR se definita (sul cluster il filesystem condiviso, dove passa il lock), altrimenti il /tmp
del sistema; il log ne riporta il filesystem."""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import errno
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import pilota1_addestramento as trainer  # noqa: E402
import test_f1_architetture as TA  # noqa: E402
import test_f1_ottimizzatore as TO  # noqa: E402
import test_pilota1_addestramento as tpa  # noqa: E402
from limite_vl import modeling, provenance  # noqa: E402
from limite_vl import piano as piani  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402
from limite_vl import ricetta as ricette  # noqa: E402

FAILS: list[str] = []
RIFERIMENTO = ROOT / "config/runs/c3-mm1-riferimento-32194.json"
STORICA = ROOT / "config/runs/f1-architetture-3-C.json"
# Copie sul Mac dei rapporti del run 32194 e della preparazione di mm-1 (assenti sul cluster: i controlli si saltano).
RAPPORTI = ROOT.parent / "rapporti"
RUN_32194 = RAPPORTI / "f1-architetture-3-run-32191-32197/run/C"
MANIFEST_MM1 = RAPPORTI / "f1-mm-32093/preparazione/manifest.json"


def copia(mac: Path, cluster: str) -> Path | None:
    """Il file sul Mac (rapporti/) o il suo originale sul cluster ($OUTPUT_ROOT/...), il primo che esiste."""
    root = os.environ.get("OUTPUT_ROOT")
    for p in (mac, Path(root) / cluster if root else None):
        if p is not None and p.is_file():
            return p
    return None


# Piani già consumati o verificati: consumati.tsv del run 32194 (batch 16) e piano.tsv a batch 8 dell'accettazione 32360;
# piani a batch 16 e 8 dell'accettazione 32365.
CONSUMATI_32194 = copia(RUN_32194 / "consumati.tsv", "f1-architetture-3/run/C/consumati.tsv")
PIANO_B8_32360 = copia(RAPPORTI / "ingresso-ricetta-92b9b5c-32360-32361/accettazione-32360/batch-8/piano.tsv",
                       "ricette-verifica/accettazione-32360/batch-8/piano.tsv")
_ACC_32365 = RAPPORTI / "esclusiva-registro-criteri-7c7b5c1-32363-32367/accettazione-32365"
PIANO_B16_32365 = copia(_ACC_32365 / "riferimento/piano.tsv", "ricette-verifica/accettazione-32365/riferimento/piano.tsv")
PIANO_B8_32365 = copia(_ACC_32365 / "batch-8/piano.tsv", "ricette-verifica/accettazione-32365/batch-8/piano.tsv")
ATTESO = {"manifest_mm1": "4f3de5861898a85136b2d2b5fbacb409e7216a26f4f5d243fd5fd69f9b47e750",
          "adapter": "3fe9a1ae9ca74a28ec52511cfc73e00642f1e7cb6c06d26f6a7a5ccd7ac76e0e",
          "sha256_flusso": "19c2d850c6a09e1b01728962ca4e8b1faa2a201430fd3f5c04c3b39968df4ea6",
          "consumati_tsv": "026d2edafacd436dd94c5540059f18ba1d61923a34a75f0bf6b7de0fc05c3476",
          "piano_b8_tsv": "d4654c08d4ba6ad44e249ad03f52e82b01262bcdf83453496238d3e7b382a3ba"}
SILENZIO = (lambda s: None)


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


def raises(fn, exc=Exception, testo: str | None = None) -> bool:
    try:
        fn()
    except exc as e:
        return testo is None or testo in str(e)
    return False


def senza(d: dict, *chiavi) -> dict:
    return {k: v for k, v in d.items() if k not in chiavi}


def riferimento() -> dict:
    return ricette.carica(RIFERIMENTO)


def con(ric: dict, **campi) -> dict:
    """Copia della ricetta con i campi dati, per percorso puntato (es. piano.esempi_per_passo=8)."""
    out = copy.deepcopy(ric)
    for chiave, valore in campi.items():
        *testa, ultima = chiave.split("__")
        d = out
        for k in testa:
            d = d[k]
        if valore is KeyError:
            del d[ultima]
        else:
            d[ultima] = valore
    return out


def rifiutata(ric: dict) -> bool:
    try:
        trainer.valida_config(ricette.config_trainer(ricette.valida_ricetta(ric)))
    except ValueError:
        return True
    return False


# ---------------------------------------------------------------- ricetta di riferimento

def test_riferimento():
    ric = riferimento()
    cfg = trainer.valida_config(ricette.config_trainer(ric))
    st = json.loads(STORICA.read_text(encoding="utf-8"))
    check("riferimento: config del trainer uguale alla config del 32194 salvo formato e coda, chiavi nello stesso ordine",
          not ricette.differenze(senza(cfg, "formato", "coda"), senza(st, "formato")) and list(cfg) == list(st) + ["coda"],
          ricette.differenze(senza(cfg, "formato", "coda"), senza(st, "formato")))
    check("riferimento: formato limite-vl-f1/7 con la coda storica, la stessa del 32194",
          cfg["formato"] == trainer.FORMATO_F1_7 == ricette.FORMATO_TRAINER
          and cfg["coda"] == trainer.CODA_STORICA == trainer.coda_del_collator(st))
    check("riferimento: seme 0, un'epoca, batch 16, un esempio per riga, chunked_ce, encoder e prodotti dei proiettori fp32",
          ric["piano"] == {"seme": 0, "epoche": 1, "esempi_per_passo": 16, "esempi_per_riga": 1}
          and ric["addestramento"]["loss"] == "chunked_ce" and ric["modello"]["vision_precision"] == "fp32"
          and ric["modello"]["prodotti_proiettori"] == "fp32")
    check("riferimento: adapter iniziale e manifest del corpus del 32194",
          ric["modello"]["adapter_iniziale"]["sha256"] == ATTESO["adapter"] == st["inizializzazione"]["adapter_sha256"]
          and ric["corpus"]["manifest_sha256"] == ATTESO["manifest_mm1"])
    radici = {"DATA_ROOT": "/home/lebone/vision_limite/data", "OUTPUT_ROOT": "/home/lebone/vision_limite/outputs"}
    p = ricette.percorsi(ric, radici)
    check("riferimento: destinazione nuova sotto outputs/runs, distinta dalla cartella del 32194",
          p["destinazione"] == Path("/home/lebone/vision_limite/outputs/runs/c3-mm1-riferimento-32194")
          and p["destinazione"] != Path("/home/lebone/vision_limite/outputs/f1-architetture-3/run/C"))
    manifest = RUN_32194 / "manifest-32194.json"
    if manifest.is_file():
        m = json.loads(manifest.read_text(encoding="utf-8"))
        cmd = m["comando"]
        arg = {k: Path(cmd[cmd.index(k) + 1]) for k in ("--dati", "--insiemi", "--parti-da")}
        check("riferimento: corpus, insiemi e adapter iniziale del comando del 32194 (manifest-32194.json)",
              (p["corpus"], p["insiemi"], p["adapter_iniziale"]) == (arg["--dati"], arg["--insiemi"], arg["--parti-da"])
              and m["dati_f1"]["manifest_sha256"] == ric["corpus"]["manifest_sha256"]
              and m["insiemi"]["manifest_sha256"] == ric["valutazione"]["insiemi"]["manifest_sha256"]
              and {w["modello"]: w["sha256"] for w in m["pesi"]} == ric["modello"]["pesi_sha256"]
              and not ricette.differenze(m["config"], st), arg)
    else:
        print("salto il confronto col manifest del 32194: copia assente")
    if MANIFEST_MM1.is_file():
        check("riferimento: manifest di mm-1 (copia del job 32093) con lo sha256 della ricetta",
              provenance.sha256_file(MANIFEST_MM1) == ric["corpus"]["manifest_sha256"])
    else:
        print("salto il manifest di mm-1: copia assente")


def test_validazione():
    ric = riferimento()
    check("validazione: ricetta di riferimento accettata", not rifiutata(ric))
    prep = con(ric, modello__adapter_iniziale={"seme": 0})
    check("inizializza e training: seme dei pesi e identità dell'adapter si escludono",
          ricette.valida_preparazione(prep) == prep and rifiutata(prep)
          and raises(lambda: ricette.valida_preparazione(ric), ValueError)
          and all(raises(lambda: ricette.valida_preparazione(con(ric, modello__adapter_iniziale=a)), ValueError)
                  for a in ({}, {"seme": False}, {"seme": -1}, {"seme": 2**30}, {"seme": 1, "origine": "x"})))
    b8 = con(ric, piano__esempi_per_passo=8)
    cfg8, cfg16 = (trainer.valida_config(ricette.config_trainer(r)) for r in (b8, ric))
    check("validazione: batch 8 nella sola ricetta accettato, config diversa solo in esempi_per_passo",
          not rifiutata(b8) and ricette.differenze(b8, ric) == ["piano.esempi_per_passo"]
          and ricette.differenze(cfg8, cfg16) == ["esempi_per_passo"])
    check("validazione: seme 1 nella sola ricetta accettato, config diversa solo in seme",
          not rifiutata(con(ric, piano__seme=1))
          and ricette.differenze(ricette.config_trainer(con(ric, piano__seme=1)), cfg16) == ["seme"])
    senza_pilota = con(ric, valutazione__intermedie=["mm-sviluppo"], valutazione__finali=["mm-sviluppo"])
    check("validazione: senza pacchetti del pilota gli insiemi sono null",
          rifiutata(senza_pilota) and not rifiutata(con(senza_pilota, valutazione__insiemi=None)))
    casi = {
        "formato": con(ric, formato="limite-vl-ricetta/2"),
        "sezione mancante": con(ric, piano=KeyError),
        "chiave in più": con(ric, extra=1),
        "chiave in più nel piano": con(ric, piano__batch=16),
        "seme stringa": con(ric, piano__seme="0"),
        "seme booleano": con(ric, piano__seme=True),
        "seme negativo": con(ric, piano__seme=-1),
        "esempi per passo zero": con(ric, piano__esempi_per_passo=0),
        "epoche zero": con(ric, piano__epoche=0),
        "due esempi per riga": con(ric, piano__esempi_per_riga=2),
        "loss non supportata": con(ric, addestramento__loss="supervised_chunked_ce"),
        "prodotti bf16 con l'encoder fp32": con(ric, modello__prodotti_proiettori="bf16"),
        "prodotti bf16 con generazione_batch 4": con(ric, modello__prodotti_proiettori="bf16",
                                                     modello__vision_precision="bf16", valutazione__generazione_batch=4),
        "prodotti fp16": con(ric, modello__prodotti_proiettori="fp16", modello__vision_precision="bf16"),
        "prodotti booleani": con(ric, modello__prodotti_proiettori=True, modello__vision_precision="bf16"),
        "coda sconosciuta": con(ric, addestramento__coda="Nuova"),
        "nome con maiuscole": con(ric, nome="C3 riferimento"),
        "scopo vuoto": con(ric, scopo=" "),
        "sha256 dell'adapter corto": con(ric, modello__adapter_iniziale__sha256="3fe9"),
        "sha256 del manifest in maiuscolo": con(ric, corpus__manifest_sha256=ATTESO["manifest_mm1"].upper()),
        "pesi senza l'encoder": con(ric, modello__pesi_sha256={"violetto": "a" * 64}),
        "percorso assoluto": con(ric, corpus__percorso="/home/lebone/vision_limite/data/f1/mm-1"),
        "radice sconosciuta": con(ric, corpus__percorso="${HOME}/f1/mm-1"),
        "percorso con ..": con(ric, corpus__percorso="${DATA_ROOT}/../f1/mm-1"),
        "destinazione fuori da runs": con(ric, destinazione="${OUTPUT_ROOT}/f1-architetture-3/run/C"),
        "destinazione runs vuota": con(ric, destinazione="${OUTPUT_ROOT}/runs/"),
        "destinazione nascosta (come il lock)": con(ric, destinazione="${OUTPUT_ROOT}/runs/.prova.lock"),
        "destinazione con maiuscole": con(ric, destinazione="${OUTPUT_ROOT}/runs/Prova"),
        "insiemi null coi pacchetti del pilota": con(ric, valutazione__insiemi=None),
        "pacchetto sconosciuto": con(ric, valutazione__finali=["boh"]),
        "ramo fuori dall'encoder": con(ric, modello__rami_ausiliari=[{"blocco_vit": 30, "inserimento": 0}]),
        "NorMuon senza una matrice": con(ric, addestramento__ottimizzatore__normuon__tensori=[
            "projector.fc1.weight", "projector.fc2.weight"]),
        "lr stringa": con(ric, addestramento__lr="0.001"),
        "diagnostica negativa": con(ric, addestramento__diagnostica_tensori_ogni_passi=-1),
        "diagnostica booleana": con(ric, addestramento__diagnostica_tensori_ogni_passi=True),
        "diagnostica decimale": con(ric, addestramento__diagnostica_tensori_ogni_passi=2.0),
        "diagnostica stringa": con(ric, addestramento__diagnostica_tensori_ogni_passi="3"),
        "diagnostica null": con(ric, addestramento__diagnostica_tensori_ogni_passi=None),
        "diagnostica fuori da addestramento": con(ric, piano__diagnostica_tensori_ogni_passi=1),
    }
    accettati = [k for k, r in casi.items() if not rifiutata(r)]
    check(f"validazione: {len(casi)} ricette non valide rifiutate", not accettati, accettati)
    diag = trainer.DIAGNOSTICA_TENSORI
    dich = {n: trainer.valida_config(ricette.config_trainer(con(ric, **{f"addestramento__{diag}": n}))) for n in (0, 1, 3)}
    check("diagnostica: assente nella ricetta del 32194 e nella sua config (nessun default scritto), cadenza 1",
          diag not in ric["addestramento"] and diag not in cfg16 and trainer.diagnostica_tensori(cfg16) == 1)
    check("diagnostica: 0, 1 e 3 accettati, in fondo alla config dopo la coda, unica differenza dalla config del 32194",
          all(list(c) == list(cfg16) + [diag] and c[diag] == n and ricette.differenze(c, cfg16) == [diag]
              for n, c in dich.items()) and all(trainer.diagnostica_tensori(c) == n for n, c in dich.items()))
    cattive = [{**cfg16, diag: v} for v in (-1, True, 2.0, "3", None)]
    f1_6 = {**senza(cfg16, "coda"), "formato": trainer.FORMATO_F1_6}
    check("diagnostica: valida_config rifiuta negativi, booleani, decimali, stringhe e null, e il campo fuori da f1/7",
          all(raises(lambda c=c: trainer.valida_config(c), ValueError, diag) for c in cattive)
          and trainer.valida_config(f1_6) == f1_6 and raises(lambda: trainer.valida_config({**f1_6, diag: 1}), ValueError))
    prod = trainer.PRODOTTI_PROIETTORI
    mista = con(ric, modello__vision_precision="bf16", modello__prodotti_proiettori="bf16")
    cfgm = trainer.valida_config(ricette.config_trainer(mista))
    cfgm3 = trainer.valida_config(ricette.config_trainer(con(mista, **{f"addestramento__{diag}": 3})))
    check("precisione mista: ricetta del 32194 senza il campo nella config (prodotti fp32, nessun default scritto)",
          prod not in cfg16 and trainer.prodotti_proiettori(cfg16) == "fp32" and cfg16["vision_precision"] == "fp32")
    check("precisione mista: vision_precision e prodotti_proiettori bf16 accettati; config del 32194 più prodotti_proiettori "
          "dopo la coda (prima dei facoltativi) e vision_precision bf16, nient'altro",
          not rifiutata(mista) and list(cfgm) == list(cfg16) + [prod] and cfgm[prod] == "bf16"
          and trainer.prodotti_proiettori(cfgm) == "bf16"
          and ricette.differenze(cfgm, cfg16) == [prod, "vision_precision"]
          and list(cfgm3)[-2:] == [prod, diag])
    check("precisione mista: valida_config rifiuta il campo fp32 esplicito (assente = fp32), fp16, non stringhe, l'encoder "
          "non bf16, generazione_batch diverso da 1 e il campo fuori da f1/7",
          all(raises(lambda c=c: trainer.valida_config(c), ValueError, prod) for c in (
              {**cfgm, prod: "fp32"}, {**cfgm, prod: "fp16"}, {**cfgm, prod: 1}, {**cfgm, prod: None},
              {**cfgm, "vision_precision": "tf32"}, {**cfgm, "generazione_batch": 4}))
          and raises(lambda: trainer.valida_config({**f1_6, prod: "bf16", "vision_precision": "bf16"}), ValueError))
    env = {"DATA_ROOT": "/r/data", "OUTPUT_ROOT": "/r/outputs"}
    check("percorsi: radici di config/paths.env, radice assente o relativa rifiutata",
          ricette.risolvi("${DATA_ROOT}/f1/mm-1", env) == Path("/r/data/f1/mm-1")
          and raises(lambda: ricette.risolvi("${CHECKPOINT_ROOT}/x", env), ValueError, "CHECKPOINT_ROOT")
          and raises(lambda: ricette.risolvi("${DATA_ROOT}/x", {"DATA_ROOT": "data"}), ValueError)
          and raises(lambda: ricette.risolvi("${DATA_ROOT}/./x", env), ValueError))


# ---------------------------------------------------------------- piano

def test_piano(tmp: Path):
    scenes = [{"scena": f"s{i:03d}"} for i in range(50)]
    pn = piani.costruisci(scenes, 0, 2, 16)
    pn8 = piani.costruisci(scenes, 0, 2, 8)
    ident, ident8 = pn.identita(), pn8.identita()
    check("piano: flusso e lotti di pilota1_dati.ordine e lotti",
          pn.flusso() == dati.ordine(scenes, 0, 2) and [list(b) for b in pn.lotti] == dati.lotti(dati.ordine(scenes, 0, 2), 16))
    check("piano: identità (7 passi, ultimo da 4, 100 esposizioni di 50 scene)",
          (ident["passi"], ident["ultimo_lotto"], ident["esposizioni"], ident["scene_distinte"]) == (7, 4, 100, 50), ident)
    check("piano: batch 8 con lo stesso flusso e un piano.tsv diverso (13 passi, ultimo da 4)",
          ident8["sha256_flusso"] == ident["sha256_flusso"] and ident8["sha256_piano_tsv"] != ident["sha256_piano_tsv"]
          and (ident8["passi"], ident8["ultimo_lotto"]) == (13, 4) and pn8.flusso() == pn.flusso())
    check("piano: sha256_flusso uguale a f1_dati.flusso_sha256 della preparazione",
          ident["sha256_flusso"] == __import__("limite_vl.f1_dati", fromlist=["x"]).flusso_sha256(scenes, 0, 2))
    tsv = tmp / "piano.tsv"
    tsv.write_text(pn.tsv(), encoding="utf-8")
    check("piano: piano.tsv nel formato di consumati.tsv, riletto uguale",
          pn.tsv().startswith("passo\tscena\n0\t") and piani.leggi_tsv(tsv) == pn.coppie()
          and trainer.leggi_consumati(tsv, 10 ** 9) == pn.coppie())
    check("piano: immutabile", isinstance(pn.lotti, tuple) and all(isinstance(b, tuple) for b in pn.lotti)
          and raises(lambda: setattr(pn, "lotti", ()), dataclasses.FrozenInstanceError))
    check("piano: parametri non validi e scene ripetute o assenti rifiutati",
          all(raises(f, ValueError) for f in (
              lambda: piani.costruisci(scenes, 0, 1, 16, esempi_per_riga=2), lambda: piani.costruisci(scenes, 0, 0, 16),
              lambda: piani.costruisci(scenes, 0, 1, True), lambda: piani.costruisci(scenes, -1, 1, 16),
              lambda: piani.costruisci(scenes + scenes[:1], 0, 1, 16), lambda: piani.costruisci([], 0, 1, 16))))
    reg = {"seme": 0, "epoche": 2, "esempi_per_passo": 16, "sha256_flusso": ident["sha256_flusso"]}
    c16, c8 = piani.confronta_preparazione(reg, pn), piani.confronta_preparazione(reg, pn8)
    check("piano: stesso seme ed epoche della preparazione, stesso flusso con qualunque batch",
          c16["confrontabile"] and c16["stessi_esempi_per_passo"] and c8["confrontabile"] and c8["stesso_flusso"]
          and not c8["stessi_esempi_per_passo"])
    check("piano: flusso diverso da quello della preparazione rifiutato; altro seme o nessun ordine non confrontabili",
          raises(lambda: piani.confronta_preparazione({**reg, "sha256_flusso": "0" * 64}, pn), ValueError)
          and not piani.confronta_preparazione({**reg, "seme": 1}, pn)["confrontabile"]
          and not piani.confronta_preparazione(None, pn)["confrontabile"])
    a, b = piani.confronta_consumati(pn, tsv), piani.confronta_consumati(pn8, tsv)
    corto = tmp / "corto.tsv"
    corto.write_text("".join(pn.tsv().splitlines(True)[:-1]), encoding="utf-8")
    c = piani.confronta_consumati(pn, corto)
    check("piano: confronto coi consumati, coppia per coppia",
          a["coppie_uguali"] and a["file_uguale_al_piano_tsv"] and a["lotti"] == 7 and a["ultimo_lotto"] == 4
          and b["sequenza_uguale"] and not b["coppie_uguali"] and b["prima_coppia_diversa"]["indice"] == 8
          and not c["coppie_uguali"] and c["prima_coppia_diversa"]["indice"] == 99, (b["prima_coppia_diversa"], c["prima_coppia_diversa"]))
    check("criteri: coppie per lo stesso piano, sequenza per gli stessi ID con altri confini; criterio ignoto rifiutato",
          piani.confronta_consumati(pn, tsv, "coppie")["rispettato"] is True
          and piani.confronta_consumati(pn, tsv, "sequenza")["rispettato"] is False
          and piani.confronta_consumati(pn8, tsv, "sequenza")["rispettato"] is True
          and piani.confronta_consumati(pn8, tsv, "coppie")["rispettato"] is False
          and piani.confronta_consumati(pn, corto, "sequenza")["rispettato"] is False
          and piani.confronta_consumati(pn, tsv, "coppie")["definizione"] == piani.CRITERI["coppie"]
          and raises(lambda: piani.confronta_consumati(pn, tsv, "id"), ValueError, "criterio"))
    test_registro(tmp, pn)
    cons = CONSUMATI_32194
    if cons is None:
        print("salto gli ID del 32194: consumati.tsv assente")
        return
    ids = [s for _, s in piani.leggi_tsv(cons)]
    reali = [{"scena": s} for s in ids]
    r16 = piani.costruisci(reali, 0, 1, 16)
    r8 = piani.costruisci(reali, 0, 1, 8)
    k16, k8 = piani.confronta_consumati(r16, cons), piani.confronta_consumati(r8, cons)
    i16, i8 = r16.identita(), r8.identita()
    check("piano sugli ID del 32194, batch 16: ogni coppia (passo, ID) uguale a consumati.tsv, 57.676 esposizioni, "
          "3.605 lotti, ultimo da 12, file identico",
          k16["coppie_uguali"] and k16["file_uguale_al_piano_tsv"] and k16["sha256"] == ATTESO["consumati_tsv"]
          and (i16["esposizioni"], i16["passi"], i16["ultimo_lotto"]) == (57676, 3605, 12)
          and i16["sha256_flusso"] == ATTESO["sha256_flusso"], {k: i16[k] for k in ("passi", "ultimo_lotto")})
    check("piano sugli ID del 32194, batch 8: stessi ID nello stesso ordine, 7.210 lotti, ultimo da 4",
          k8["sequenza_uguale"] and not k8["coppie_uguali"] and i8["sha256_flusso"] == ATTESO["sha256_flusso"]
          and (i8["passi"], i8["ultimo_lotto"]) == (7210, 4), {k: i8[k] for k in ("passi", "ultimo_lotto")})
    check("criteri sul 32194: batch 16 rispetta coppie e non sequenza; batch 8 rispetta sequenza e non coppie",
          [piani.confronta_consumati(r, cons, c)["rispettato"] for r, c in
           ((r16, "coppie"), (r16, "sequenza"), (r8, "sequenza"), (r8, "coppie"))] == [True, False, True, False])
    if PIANO_B8_32360 is not None:
        b8 = piani.confronta_consumati(r8, PIANO_B8_32360, "coppie")
        check("criteri sul piano a batch 8 del 32360: coppie col piano a batch 8 (file identico), sequenza col batch 16",
              b8["rispettato"] and b8["file_uguale_al_piano_tsv"] and b8["sha256"] == ATTESO["piano_b8_tsv"]
              and piani.confronta_consumati(r16, PIANO_B8_32360, "sequenza")["rispettato"]
              and not piani.confronta_consumati(r16, PIANO_B8_32360, "coppie")["rispettato"])
    else:
        print("salto il piano a batch 8 del 32360: copia assente")
    righe = cons.read_text(encoding="utf-8").splitlines(True)
    ok = all(piani.verifica_registro(cons, r16, f) == {"tenute": 16 * f, "scartate": 57676 - 16 * f, "troncata": False}
             for f in (0, 500, 2000, 3604)) and piani.verifica_registro(cons, r16, 3605)["scartate"] == 0
    check("registro del 32194: accettato a ogni checkpoint (0, 500, 2000, 3604, 3605), righe dopo il checkpoint scartate",
          ok)
    alterato = tmp / "consumati-32194-alterato.tsv"
    passo, scena = righe[1 + 160].rstrip("\n").split("\t")  # prima scena del passo 10, attribuita al passo 9
    alterato.write_text("".join(righe[:161] + [f"9\t{scena}\n"] + righe[162:]), encoding="utf-8")
    vecchio = [s for p, s in trainer.leggi_consumati(alterato, 500)] == [s for b in r16.lotti[:500] for s in b]
    check("registro del 32194 con la scena giusta nel passo sbagliato (passo 10 -> 9): rifiutato al checkpoint 500, che il "
          "vecchio confronto dei soli ID accettava",
          passo == "10" and vecchio and raises(lambda: piani.verifica_registro(alterato, r16, 500), ValueError, "riga 162"))
    coda = tmp / "consumati-32194-coda.tsv"
    j = 1 + 16 * 3000  # una riga del passo 3000, dopo il checkpoint 2000: si scarta
    coda.write_text("".join(righe[:j] + [righe[j].replace("3000\t", "3001\t", 1)] + righe[j + 1:]), encoding="utf-8")
    check("registro del 32194 alterato solo dopo il checkpoint: accettato a 2000 (righe scartate), rifiutato a fine run",
          piani.verifica_registro(coda, r16, 2000)["scartate"] == 57676 - 32000
          and raises(lambda: piani.verifica_registro(coda, r16, 3605), ValueError))


def test_numerazione(tmp: Path):
    """Numerazione dei passi del riferimento (piano.leggi_tsv) e criteri: piano 0:A, 0:B, 1:C con pochi ID, poi i piani
    a batch 16 e 8 dell'accettazione 32365 sugli ID del 32194."""
    pn = piani.Piano(seme=0, epoche=1, esempi_per_passo=2, esempi_per_riga=1, lotti=(("A", "B"), ("C",)))

    def tsv(nome, *righe):
        path = tmp / f"{nome}.tsv"
        path.write_text(piani.INTESTAZIONE + "".join(f"{r}\n" for r in righe), encoding="utf-8")
        return path

    traslato = tsv("traslato", "1\tA", "1\tB", "2\tC")
    # il vecchio criterio, senza controllo della numerazione: stessi ID, coppie diverse, quindi "confini diversi"
    vecchio = piani.rispetta_criterio({"coppie_uguali": False, "sequenza_uguale": True}, "sequenza")
    check("numerazione: passi traslati di uno con gli stessi confini (1:A, 1:B, 2:C) rifiutati alla riga 2 col passo "
          "osservato, in lettura e in entrambi i criteri; il vecchio criterio sequenza li accettava",
          vecchio and raises(lambda: piani.leggi_tsv(traslato), ValueError, "riga 2: primo passo 1, atteso 0")
          and raises(lambda: piani.confronta_consumati(pn, traslato, "sequenza"), ValueError, "riga 2: primo passo 1")
          and raises(lambda: piani.confronta_consumati(pn, traslato, "coppie"), ValueError, "riga 2: primo passo 1"))
    salto, ritorno = tsv("salto", "0\tA", "0\tB", "2\tC"), tsv("ritorno", "0\tA", "1\tB", "0\tC")
    check("numerazione: salto (0, 0, 2) e ritorno (0, 1, 0) rifiutati con la riga e il passo osservato",
          raises(lambda: piani.leggi_tsv(salto), ValueError, "riga 4: passo 2 dopo il passo 0, attesi 0 o 1 (salto")
          and raises(lambda: piani.leggi_tsv(ritorno), ValueError, "riga 4: passo 0 dopo il passo 1, attesi 1 o 2 (ritorno")
          and raises(lambda: piani.confronta_consumati(pn, salto, "sequenza"), ValueError, "riga 4"))
    uguale, cambiato = tsv("uguale", "0\tA", "0\tB", "1\tC"), tsv("cambiato", "0\tA", "1\tB", "1\tC")
    variabile = tsv("variabile", "0\tA", "1\tB", "1\tC", "1\tD", "2\tE")
    check("numerazione: stesso piano (0:A, 0:B, 1:C) rispetta coppie e non sequenza; confini cambiati (0:A, 1:B, 1:C) "
          "rispettano sequenza e non coppie; lotti di lunghezza variabile letti",
          [piani.confronta_consumati(pn, f, c)["rispettato"] for f, c in
           ((uguale, "coppie"), (uguale, "sequenza"), (cambiato, "sequenza"), (cambiato, "coppie"))]
          == [True, False, True, False]
          and piani.leggi_tsv(variabile) == [(0, "A"), (1, "B"), (1, "C"), (1, "D"), (2, "E")]
          and piani.leggi_tsv(tsv("vuoto")) == [])
    if CONSUMATI_32194 is None or PIANO_B16_32365 is None or PIANO_B8_32365 is None:
        print("salto i piani del 32365: copie assenti")
        return
    ids = [s for _, s in piani.leggi_tsv(CONSUMATI_32194)]
    r16, r8 = (piani.costruisci([{"scena": s} for s in ids], 0, 1, b) for b in (16, 8))
    b16, b8 = piani.leggi_tsv(PIANO_B16_32365), piani.leggi_tsv(PIANO_B8_32365)
    check("numerazione sui piani del 32365: batch 16 (3.605 lotti, ultimo da 12) e batch 8 (7.210, ultimo da 4) letti; "
          "coppie col proprio batch, sequenza con l'altro",
          (len(b16), b16[-1][0], sum(p == 3604 for p, _ in b16)) == (57676, 3604, 12)
          and (len(b8), b8[-1][0], sum(p == 7209 for p, _ in b8)) == (57676, 7209, 4)
          and [piani.confronta_consumati(r, f, c)["rispettato"] for r, f, c in
               ((r16, PIANO_B16_32365, "coppie"), (r8, PIANO_B8_32365, "coppie"), (r8, PIANO_B16_32365, "sequenza"),
                (r16, PIANO_B8_32365, "sequenza"), (r16, PIANO_B16_32365, "sequenza"))] == [True, True, True, True, False])
    righe = PIANO_B16_32365.read_text(encoding="utf-8").splitlines(True)
    tr = tmp / "piano-32365-traslato.tsv"
    tr.write_text(righe[0] + "".join(f"{int(p) + 1}\t{x}" for p, x in (r.split("\t", 1) for r in righe[1:])), encoding="utf-8")
    check("numerazione: il piano a batch 16 del 32365 coi passi traslati di uno rifiutato alla riga 2, col batch 8 e col "
          "batch 16", raises(lambda: piani.confronta_consumati(r8, tr, "sequenza"), ValueError, "riga 2: primo passo 1")
          and raises(lambda: piani.confronta_consumati(r16, tr, "coppie"), ValueError, "riga 2: primo passo 1"))


def test_registro(tmp: Path, pn: piani.Piano):
    """verifica_registro su un piano piccolo (7 passi da 16, l'ultimo da 4): esiti noti."""
    reg = tmp / "registro.tsv"
    righe = pn.tsv().splitlines(True)

    def scrivi_reg(*parti):
        reg.write_text("".join(parti), encoding="utf-8")
        return reg

    check("registro: assente accettato solo al passo 0",
          piani.verifica_registro(tmp / "assente.tsv", pn, 0) == {"tenute": 0, "scartate": 0, "troncata": False}
          and raises(lambda: piani.verifica_registro(tmp / "assente.tsv", pn, 1), ValueError, "assente"))
    scrivi_reg(*righe)
    check("registro: completo accettato a ogni passo, righe dopo il passo scartate",
          piani.verifica_registro(reg, pn, 7) == {"tenute": 100, "scartate": 0, "troncata": False}
          and piani.verifica_registro(reg, pn, 2) == {"tenute": 32, "scartate": 68, "troncata": False})
    scrivi_reg(*righe[:1 + 40], righe[41][:5])
    check("registro: riga finale troncata dopo il checkpoint accettata e scartata",
          piani.verifica_registro(reg, pn, 2) == {"tenute": 32, "scartate": 8, "troncata": True}
          and raises(lambda: piani.verifica_registro(reg, pn, 3), ValueError, "righe complete"))
    scena = righe[17].rstrip("\n").split("\t")[1]  # prima scena del passo 1, attribuita al passo 0
    scrivi_reg(*righe[:17], f"0\t{scena}\n", *righe[18:])
    check("registro: scena giusta nel passo sbagliato rifiutata con la riga e la coppia attesa",
          raises(lambda: piani.verifica_registro(reg, pn, 2), ValueError, f"riga 18 '0\\t{scena}'")
          and raises(lambda: piani.verifica_registro(reg, pn, 2), ValueError, f"'1\\t{scena}'"))
    scrivi_reg(*righe[:17], righe[18], righe[17], *righe[19:])
    check("registro: due scene scambiate nello stesso passo rifiutate",
          raises(lambda: piani.verifica_registro(reg, pn, 2), ValueError, "riga 18"))
    scrivi_reg(*righe[:33], righe[5], *righe[33:])
    check("registro: dopo il checkpoint una riga di un passo precedente rifiutata",
          raises(lambda: piani.verifica_registro(reg, pn, 2), ValueError, "non dichiara un passo successivo"))
    scrivi_reg(*righe[1:])
    check("registro: intestazione mancante o passo fuori dal piano rifiutati",
          raises(lambda: piani.verifica_registro(reg, pn, 0), ValueError, "intestazione")
          and raises(lambda: piani.verifica_registro(tmp / "assente.tsv", pn, 8), ValueError)
          and raises(lambda: piani.verifica_registro(tmp / "assente.tsv", pn, True), ValueError))


def test_piano_in_addestra():
    scenes = [{"scena": f"s{i:03d}"} for i in range(20)]
    cfg = {"seme": 0, "epoche": 1, "esempi_per_passo": 16}
    pn = piani.costruisci(scenes, 0, 1, 16)
    trainer.controlla_piano(pn, cfg, scenes)
    check("addestra: piano con altri parametri, scene estranee o di un altro tipo rifiutato",
          raises(lambda: trainer.controlla_piano(piani.costruisci(scenes, 0, 1, 8), cfg, scenes), ValueError)
          and raises(lambda: trainer.controlla_piano(piani.costruisci(scenes, 1, 1, 16), cfg, scenes), ValueError)
          and raises(lambda: trainer.controlla_piano(pn, cfg, scenes[1:]), ValueError)
          and raises(lambda: trainer.controlla_piano([list(b) for b in pn.lotti], cfg, scenes), TypeError))


# ---------------------------------------------------------------- destinazione

def test_destinazione(tmp: Path):
    ric = riferimento()
    cfg = trainer.valida_config(ricette.config_trainer(ric))
    scenes = [{"scena": f"s{i:03d}"} for i in range(40)]
    pn = piani.costruisci(scenes, 0, 1, 16)
    dest = tmp / "outputs/runs/prova"
    check("destinazione: assente = nuova", ricette.stato_destinazione(dest, ric, cfg, pn)["stato"] == "nuova")
    ricette.registra_destinazione(dest, ric, cfg, pn)
    check("destinazione: registrati ricetta, config, piano.tsv e piano.json",
          sorted(p.name for p in dest.iterdir()) == sorted(ricette.FILE_DESTINAZIONE)
          and (dest / "piano.tsv").read_text(encoding="utf-8") == pn.tsv()
          and json.loads((dest / "piano.json").read_text()) == pn.identita()
          and not ricette.differenze(json.loads((dest / "config.json").read_text()), cfg))
    check("destinazione: nessuna seconda registrazione", raises(lambda: ricette.registra_destinazione(dest, ric, cfg, pn),
                                                                FileExistsError))
    check("destinazione: ripresa con ricetta, config e piano uguali",
          ricette.stato_destinazione(dest, ric, cfg, pn)["stato"] == "ripresa")
    lr = con(ric, addestramento__lr=0.002)
    b8 = con(ric, piano__esempi_per_passo=8)
    check("destinazione: ripresa rifiutata con un'altra ricetta (lr, batch)",
          raises(lambda: ricette.stato_destinazione(dest, lr, ricette.config_trainer(lr), pn), ValueError, "addestramento.lr")
          and raises(lambda: ricette.stato_destinazione(dest, b8, ricette.config_trainer(b8), piani.costruisci(scenes, 0, 1, 8)),
                     ValueError, "piano.esempi_per_passo"))
    diag = trainer.DIAGNOSTICA_TENSORI
    uno = con(ric, **{f"addestramento__{diag}": 1})
    check("destinazione registrata senza diagnostica: con il campo dichiarato, anche 1, la ricetta è diversa e la ripresa "
          "è rifiutata", raises(lambda: ricette.stato_destinazione(dest, uno, ricette.config_trainer(uno), pn), ValueError,
                                f"addestramento.{diag}"))
    # destinazione registrata prima del campo: config.json come la risolveva il codice precedente, cioè la config
    # registrata del 32194 col formato f1/7 e la coda storica (test_riferimento), ricetta.json identica
    prima = tmp / "outputs/runs/prima-del-campo"
    vecchia = {**json.loads(STORICA.read_text(encoding="utf-8")), "formato": trainer.FORMATO_F1_7, "coda": "storica"}
    ricette.registra_destinazione(prima, ric, vecchia, pn)
    check("destinazione registrata dal codice precedente (config senza il campo): ripresa con la ricetta del 32194 invariata",
          ricette.stato_destinazione(prima, ric, cfg, pn)["stato"] == "ripresa" and diag not in cfg
          and json.loads((prima / "config.json").read_text()) == cfg)
    mista = con(ric, modello__vision_precision="bf16", modello__prodotti_proiettori="bf16")
    check("destinazione registrata dal codice precedente: con la precisione mista la ricetta è diversa e la ripresa è "
          "rifiutata; la ricetta del 32194 resta senza prodotti_proiettori nella config",
          raises(lambda: ricette.stato_destinazione(prima, mista, ricette.config_trainer(mista), pn), ValueError,
                 "modello.prodotti_proiettori") and trainer.PRODOTTI_PROIETTORI not in cfg)
    check("destinazione: ripresa rifiutata con un piano diverso (una scena in meno)",
          raises(lambda: ricette.stato_destinazione(dest, ric, cfg, piani.costruisci(scenes[1:], 0, 1, 16)), ValueError,
                 "piano diverso"))
    with open(dest / "piano.tsv", "a", encoding="utf-8") as fh:
        fh.write("99\tsXXX\n")
    check("destinazione: piano.tsv alterato rifiutato",
          raises(lambda: ricette.stato_destinazione(dest, ric, cfg, pn), ValueError, "piano.tsv"))
    estranea = tmp / "outputs/runs/estranea"
    estranea.mkdir(parents=True)
    (estranea / "config.json").write_text(json.dumps(cfg))
    file_ = tmp / "outputs/runs/file"
    file_.write_text("x")
    check("destinazione: cartella estranea o incompleta, o un file, rifiutati",
          raises(lambda: ricette.stato_destinazione(estranea, ric, cfg, pn), ValueError, "mancano")
          and raises(lambda: ricette.stato_destinazione(file_, ric, cfg, pn), ValueError))
    check("registrazione: nessuna preparazione rimasta accanto alla destinazione pubblicata",
          not ricette.cartella_registrazione(dest).exists()
          and ricette.cartella_registrazione(dest) == dest.parent / ".prova.registrazione")
    # avvio interrotto prima della pubblicazione: destinazione assente, preparazione con parte dei file
    d2 = tmp / "outputs/runs/interrotta"
    stage = ricette.cartella_registrazione(d2)
    stage.mkdir()
    (stage / "ricetta.json").write_text(json.dumps(ric))
    (stage / "config.json").write_text("{")
    st = ricette.stato_destinazione(d2, ric, cfg, pn)
    r = ricette.registra_destinazione(d2, ric, cfg, pn)
    check("registrazione interrotta: destinazione nuova, preparazione rimossa e rifatta, quattro file pubblicati",
          st == {"cartella": str(d2), "stato": "nuova", "registrazione_interrotta": str(stage)}
          and r["preparazione_interrotta_rimossa"] == ["config.json", "ricetta.json"] and not stage.exists()
          and ricette.stato_destinazione(d2, ric, cfg, pn)["stato"] == "ripresa"
          and json.loads((d2 / "config.json").read_text()) == cfg, (st, r))
    d3 = tmp / "outputs/runs/estranei"
    stage3 = ricette.cartella_registrazione(d3)
    stage3.mkdir()
    (stage3 / "piano.json").write_text("{}")
    (stage3 / "appunti.txt").write_text("non della registrazione")
    check("registrazione: preparazione con file estranei non rimossa, destinazione non creata",
          raises(lambda: ricette.registra_destinazione(d3, ric, cfg, pn), ValueError, "appunti.txt")
          and sorted(x.name for x in stage3.iterdir()) == ["appunti.txt", "piano.json"] and not d3.exists())
    test_esclusiva(tmp / "esclusiva")


# Figlio di test_esclusiva, solo libreria standard: prende l'esclusiva di una destinazione e la tiene per N secondi.
FIGLIO_LOCK = r'''
import json, os, sys, time
sys.path.insert(0, sys.argv[1])
from limite_vl import ricetta
dest, pronto, tieni = sys.argv[2], sys.argv[3], float(sys.argv[4])
try:
    with ricetta.esclusiva(dest, "figlio", ruolo="test") as info:
        with open(pronto + ".tmp", "w") as fh:
            json.dump(info, fh)
        os.replace(pronto + ".tmp", pronto)
        time.sleep(tieni)
except ricetta.DestinazioneOccupata as exc:
    print(exc, flush=True)
    sys.exit(4)
'''


def figlio_lock(dest: Path, pronto: Path, tieni: float) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-I", "-c", FIGLIO_LOCK, str(ROOT / "src"), str(dest), str(pronto),
                             str(tieni)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def attendi(path: Path, proc: subprocess.Popen | None = None, secondi: float = 180) -> bool:
    t0 = time.time()
    while time.time() - t0 < secondi:
        if path.is_file():
            return True
        if proc is not None and proc.poll() is not None:
            return False
        time.sleep(0.1)
    return False


def test_esclusiva(tmp: Path):
    """Esclusiva della destinazione fra processi (lock POSIX su .<nome>.lock), sul filesystem della cartella di prova."""
    dest = tmp / "runs/prova"
    lock = ricette.file_esclusiva(dest)
    procs = []
    try:
        with ricette.esclusiva(dest, "padre", ruolo="test") as info:
            dentro = raises(lambda: ricette.esclusiva(dest, "padre-2").__enter__(), ricette.DestinazioneOccupata,
                            "questo processo")
            f = figlio_lock(dest, tmp / "mai.json", 0)
            procs.append(f)
            uscita, testo = f.wait(60), f.stdout.read()
        scritto = json.loads(lock.read_text())  # dopo il rilascio: chiudere un altro descrittore rilascerebbe il lock
        check("esclusiva: presa dal padre, rifiutata a un secondo ingresso dello stesso processo e a un altro processo, "
              "che legge job e pid del proprietario",
              dentro and uscita == 4 and '"job_id": "padre"' in testo and f'"pid": {os.getpid()}' in testo
              and info["file"] == str(lock) and lock == dest.parent / ".prova.lock"
              and scritto["job_id"] == "padre" and scritto["pid"] == os.getpid() and scritto["ruolo"] == "test"
              and not dest.exists(), (uscita, testo))
        f = figlio_lock(dest, tmp / "pronto-1.json", 0)
        procs.append(f)
        check("esclusiva: rilasciata all'uscita dal blocco, un altro processo la prende",
              f.wait(60) == 0 and (tmp / "pronto-1.json").is_file(), f.stdout.read())
        f = figlio_lock(dest, tmp / "pronto-2.json", 300)
        procs.append(f)
        pronto = attendi(tmp / "pronto-2.json", f)
        figlio = json.loads((tmp / "pronto-2.json").read_text()) if pronto else {}
        occupata = raises(lambda: ricette.esclusiva(dest, "padre").__enter__(), ricette.DestinazioneOccupata,
                          f'"pid": {f.pid}')
        f.send_signal(signal.SIGKILL)
        ucciso = f.wait(60)
        with ricette.esclusiva(dest, "padre-dopo") as dopo:
            pass
        check("esclusiva: tenuta da un processo vivo rifiutata al padre; dopo il SIGKILL del proprietario il padre la "
              "prende subito",
              pronto and figlio.get("pid") == f.pid and occupata and ucciso == -signal.SIGKILL
              and dopo["job_id"] == "padre-dopo", (pronto, figlio, ucciso))
    finally:
        for f in procs:
            if f.poll() is None:
                f.kill()
                f.wait()


# ---------------------------------------------------------------- ingresso ordinario con il collaudo ridotto

def neutre_finte(sets: Path) -> None:
    """ingressi_neutri.jsonl e neutre.tar dello sviluppo degli insiemi finti (stessi ID, immagini bianche), registrati
    nel manifest come nel job 31880: l'ingresso li verifica coi pacchetti del pilota (PILOTA_VALUTAZIONE)."""
    sub = sets / "valutazione/sviluppo"
    rows = dati.ingressi_valutazione(sub / "ingressi.jsonl")
    (sub / "ingressi_neutri.jsonl").write_text("".join(json.dumps({**r, "immagine": r["immagine"].replace(
        "immagini/", "neutre/")}) + "\n" for r in rows))
    from PIL import Image
    import io

    with tarfile.open(sub / "neutre.tar", "w") as tar:
        for r in rows:
            buf = io.BytesIO()
            Image.new("RGB", (96, 64), "white").save(buf, format="PNG")
            tpa.tar_add(tar, r["immagine"].replace("immagini/", "neutre/"), buf.getvalue())
    manifest = json.loads((sets / "manifest.json").read_text())
    manifest["file"] += [{"file": f"valutazione/sviluppo/{n}", "sha256": provenance.sha256_file(sub / n)}
                         for n in ("ingressi_neutri.jsonl", "neutre.tar")]
    (sets / "manifest.json").write_text(json.dumps(manifest))


def scrivi(path: Path, ric: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ric, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------- modelli finti e addestra osservato

COSTRUITI: list = []  # modelli costruiti da modello_finto
CHIAMATE: list[dict] = []  # chiamate ad addestra: config, piano, ripresa, cartella
DOPO_PASSO: dict = {}  # passo -> funzione(passo, cartella), per la prossima chiamata ad addestra
ORIGINALI = {k: getattr(trainer, k) for k in ("modello_reale", "pesi", "addestra")}


def modello_finto(cfg, device, adapter=None, controlla_blocco=True):
    """Al posto di trainer.modello_reale: Violetto e SigLIP2 piccoli (tests/test_f1_architetture.py), architettura della
    config, torre in BF16 con vision_precision "bf16" (come from_pretrained), adapter caricato come nel trainer, poi il
    modo dei prodotti della config (trainer.applica_prodotti, come modello_reale)."""
    _, vision0 = TA.componenti()
    lm, vision = TA.decoder_nuovo(), copy.deepcopy(vision0)
    if cfg["vision_precision"] == "bf16":
        vision = vision.to(torch.bfloat16)
    torch.manual_seed(cfg["seme"])
    model = modeling.LimiteVLForConditionalGeneration(trainer.vl_config(cfg, "-", "-"), lm, vision).to(device)
    trainer.controlla_modello(cfg, model)
    if adapter is not None:
        model.load_adapter(str(adapter), check_block=controlla_blocco)
    trainer.applica_prodotti(cfg, model)
    COSTRUITI.append(model)
    return model, TA.ProcessoreFinto(model.patch_order), {"finto": True}


def pesi_finti(cfg):
    return [{"modello": m, "sha256": c * 64, "blob": c * 64, "fissato": None, "ok": True}
            for m, c in (("violetto", "a"), (cfg["encoder"], "b"))]


def addestra_osservato(model, processor, scenes, pngs, cfg, run, device, **kw):
    CHIAMATE.append({"cfg": copy.deepcopy(cfg), "piano": kw.get("piano"), "riprendi": kw.get("riprendi"), "run": run})
    if DOPO_PASSO:
        azioni = dict(DOPO_PASSO)
        DOPO_PASSO.clear()
        kw["dopo_passo"] = lambda step: azioni[step](step, run) if step in azioni else None
    return ORIGINALI["addestra"](model, processor, scenes, pngs, cfg, run, device, **kw)


def interrompi(step, run):
    raise trainer.InterruzioneSimulata(f"dopo il passo {step}")


@contextlib.contextmanager
def finti():
    trainer.modello_reale, trainer.pesi, trainer.addestra = modello_finto, pesi_finti, addestra_osservato
    try:
        yield
    finally:
        for k, f in ORIGINALI.items():
            setattr(trainer, k, f)
        for m in COSTRUITI:
            m.remove_hooks()
        COSTRUITI.clear()
        DOPO_PASSO.clear()


def ambiente(tmp: Path) -> dict:
    """Corpus mm-1 e insiemi finti (50 scene), adapter iniziale C3 piccolo e ricetta di prova: batch 16 in 4 passi,
    checkpoint ogni 2, valutazione intermedia al passo 2, destinazione ${OUTPUT_ROOT}/runs/prova."""
    data_root, out_root = tmp / "data", tmp / "outputs"
    scenes, pngs = TA.scene_finte(50)
    corpus, sets = TA.mm_finto(data_root, scenes, pngs)
    neutre_finte(sets)
    env = {"DATA_ROOT": str(data_root), "OUTPUT_ROOT": str(out_root)}
    ric = con(riferimento(), modello__pesi_sha256={"violetto": "a" * 64, "siglip2": "b" * 64},
              corpus={"percorso": "${DATA_ROOT}/mm-1", "manifest_sha256": provenance.sha256_file(corpus / "manifest.json")},
              valutazione__insiemi={"percorso": "${DATA_ROOT}/insiemi",
                                    "manifest_sha256": provenance.sha256_file(sets / "manifest.json")},
              valutazione__valuta_ai_passi=[2], valutazione__intermedie=["pilota-sviluppo"],
              valutazione__finali=["pilota-sviluppo", "mm-sviluppo"], valutazione__max_nuovi_token=4,
              addestramento__warmup_passi=2, addestramento__checkpoint_ogni_passi=2,
              destinazione="${OUTPUT_ROOT}/runs/prova")
    iniziale = out_root / "iniziale/C"
    with finti():
        m0, _, _ = modello_finto(trainer.valida_config(ricette.config_trainer(ric)), "cpu")
        m0.save_adapter(str(iniziale))
    ric = con(ric, modello__adapter_iniziale__percorso="${OUTPUT_ROOT}/iniziale/C",
              modello__adapter_iniziale__sha256=provenance.sha256_file(iniziale / modeling.ADAPTER_WEIGHTS))
    return {"tmp": tmp, "ric": ric, "env": env, "scenes": scenes, "out_root": out_root,
            "percorso": scrivi(tmp / "ricette/prova.json", ric), "cfg": trainer.valida_config(ricette.config_trainer(ric)),
            "atteso": piani.costruisci(scenes, 0, 1, 16), "dest": out_root / "runs/prova"}


def istantanea(*cartelle: Path) -> dict[str, str]:
    """sha256 di ogni file sotto le cartelle (o del file), per controllare che un rifiuto non tocchi nulla."""
    out = {}
    for c in cartelle:
        files = [c] if c.is_file() else sorted(x for x in c.rglob("*") if x.is_file()) if c.exists() else []
        out.update({str(f): provenance.sha256_file(f) for f in files})
    return out


def test_ingresso(amb: dict):
    tmp, ric, env, percorso, cfg, atteso, dest = (amb[k] for k in ("tmp", "ric", "env", "percorso", "cfg", "atteso", "dest"))
    out_root, scenes = amb["out_root"], amb["scenes"]
    with finti():
        # 1. verifica CPU: stessa preparazione, nessun modello, nessuna scrittura nella destinazione
        code = trainer.esegui_ricetta(percorso, "v1", verifica=True, out=tmp / "verifiche/v1", env=env, log=SILENZIO)
        v = json.loads((tmp / "verifiche/v1/verifica-v1.json").read_text())
        check("verifica: conforme, preparazione valida, nessun confronto richiesto, nessun modello, nessuna chiamata ad "
              "addestra, destinazione non creata, CUDA intatta",
              code == 0 and v["esito"] == "conforme" and v["preparazione"] == {"esito": "valida"}
              and v["confronto_consumati"] is None and v["uscita"] == 0 and not COSTRUITI and not CHIAMATE
              and not dest.exists() and not ricette.file_esclusiva(dest).exists()
              and v["cuda_inizializzata"] is False and v["gpu"] is None and v["destinazione"]["stato"] == "nuova",
              v.get("errore"))
        check("verifica: piano del costruttore comune, piano.tsv scritto, flusso uguale a quello della preparazione",
              not ricette.differenze(senza(v["piano"], "confronto_preparazione"), atteso.identita())
              and (tmp / "verifiche/v1/piano.tsv").read_text(encoding="utf-8") == atteso.tsv()
              and v["piano"]["confronto_preparazione"]["stesso_flusso"])
        check("verifica: corpus, insiemi, adapter, pesi e config della ricetta",
              v["dati_f1"]["manifest_sha256"] == ric["corpus"]["manifest_sha256"]
              and v["insiemi"]["manifest_sha256"] == ric["valutazione"]["insiemi"]["manifest_sha256"]
              and v["inizializzazione"]["adapter_sha256"] == ric["modello"]["adapter_iniziale"]["sha256"]
              and v["pesi_ricetta"]["uguali_alla_ricetta"] and v["png"]["verificati"] == 50
              and not ricette.differenze(v["config"], cfg) and v["coda_collator"] == "storica"
              and v["ricetta"]["sha256"] == provenance.sha256_file(percorso))
        # 2. avvio ordinario: addestra riceve la config validata e il piano registrato
        code = trainer.esegui_ricetta(percorso, "j1", env=env, device="cpu", log=SILENZIO)
        esito = json.loads((dest / "esito-j1.json").read_text())
        man = json.loads((dest / "manifest-j1.json").read_text())
        c1 = CHIAMATE[-1] if CHIAMATE else {}
        reg = json.loads((dest / "piano.json").read_text()) if (dest / "piano.json").is_file() else None
        check("avvio: conforme, una chiamata ad addestra senza ripresa",
              code == 0 and esito["esito"] == "conforme" and len(CHIAMATE) == 1 and c1["riprendi"] is False
              and c1["run"] == dest, esito.get("errore"))
        check("avvio: addestra riceve la config validata, uguale a config.json della destinazione",
              not ricette.differenze(c1["cfg"], cfg)
              and not ricette.differenze(json.loads((dest / "config.json").read_text()), cfg))
        check("avvio: addestra riceve il piano verificato e registrato (piano.json, piano.tsv)",
              isinstance(c1["piano"], piani.Piano) and c1["piano"] == atteso and reg == atteso.identita()
              and (dest / "piano.tsv").read_text(encoding="utf-8") == atteso.tsv()
              and esito["addestramento"]["piano"] == reg and esito["addestramento"]["piano_registrato"])
        check("avvio: consumati.tsv identico byte per byte a piano.tsv, coppie verificate a fine run",
              (dest / "consumati.tsv").read_bytes() == (dest / "piano.tsv").read_bytes()
              and esito["addestramento"]["consumati"]["uguali_al_piano"] and esito["addestramento"]["consumati"]["ok"]
              and esito["addestramento"]["consumati"]["errore_registro"] is None
              and esito["addestramento"]["inizializzazione_verificata"])
        check("avvio: manifest con ricetta, piano, coda, prodotti dei proiettori, esclusiva e registrazione; predizioni",
              man["ricetta"]["sha256"] == provenance.sha256_file(percorso) and man["piano"]["sha256_piano_tsv"] ==
              atteso.identita()["sha256_piano_tsv"] and man["coda_collator"] == "storica"
              and man["modello"]["prodotti_proiettori"] == "fp32"
              and man["esclusiva"]["job_id"] == "j1" and man["esclusiva"]["pid"] == os.getpid()
              and man["esclusiva"]["file"] == str(ricette.file_esclusiva(dest))
              and man["registrazione"]["file"] == list(ricette.FILE_DESTINAZIONE)
              and not ricette.cartella_registrazione(dest).exists()
              and all((dest / "predizioni" / f).is_file() for f in ("pilota-sviluppo-passo-000002.jsonl",
                                                                     "pilota-sviluppo-passo-000004.jsonl",
                                                                     "mm-sviluppo-passo-000004.jsonl")))
        # 3. confronto coi consumati di un run: preparazione e criterio richiesto distinti, uscita 3 se non rispettato
        cons = dest / "consumati.tsv"
        b8 = scrivi(tmp / "ricette/b8.json", con(ric, piano__esempi_per_passo=8, destinazione="${OUTPUT_ROOT}/runs/prova-b8"))
        esiti = {}
        for nome, ricetta, criterio in (("v2", percorso, "coppie"), ("v3", percorso, "sequenza"),
                                        ("v4", b8, "sequenza"), ("v5", b8, "coppie")):
            c = trainer.esegui_ricetta(ricetta, nome, verifica=True, out=tmp / f"verifiche/{nome}", env=env, log=SILENZIO,
                                       riferimento=cons, criterio=criterio)
            esiti[nome] = (c, json.loads((tmp / f"verifiche/{nome}/verifica-{nome}.json").read_text()))
        (c2, r2), (c3, r3), (c4, r4), (c5, r5) = (esiti[k] for k in ("v2", "v3", "v4", "v5"))
        check("verifica dopo il run, criterio coppie: rispettato, uscita 0; destinazione ripresa all'ultimo checkpoint",
              c2 == 0 and r2["esito"] == "conforme" and r2["preparazione"]["esito"] == "valida"
              and r2["confronto_consumati"]["criterio"] == "coppie" and r2["confronto_consumati"]["rispettato"] is True
              and r2["confronto_consumati"]["esito"] == "rispettato" and r3["confronto_consumati"]["esito"] == "non rispettato"
              and r2["confronto_consumati"]["file_uguale_al_piano_tsv"]
              and r2["destinazione"] == {"cartella": str(dest), "stato": "ripresa", "ultimo_checkpoint": "passo-000004"})
        check("verifica, stesso piano col criterio sequenza: preparazione valida, criterio non rispettato (confini uguali), "
              "esito non conforme, uscita 3",
              c3 == 3 and r3["uscita"] == 3 and r3["esito"] == "non conforme" and r3["preparazione"]["esito"] == "valida"
              and r3["confronto_consumati"]["rispettato"] is False and r3["confronto_consumati"]["sequenza_uguale"]
              and "criterio sequenza non rispettato" in r3["errore"])
        check("verifica, batch 8 contro i consumati a batch 16: sequenza rispettata (uscita 0), coppie non rispettate "
              "(uscita 3), preparazione valida in entrambe",
              c4 == 0 and r4["confronto_consumati"]["rispettato"] is True and c5 == 3
              and r5["confronto_consumati"]["rispettato"] is False and r5["confronto_consumati"]["sequenza_uguale"]
              and r4["preparazione"]["esito"] == r5["preparazione"]["esito"] == "valida"
              and r4["piano"]["passi"] == r5["piano"]["passi"] == 7)
        traslato = tmp / "consumati-traslati.tsv"
        rr = cons.read_text(encoding="utf-8").splitlines(True)
        traslato.write_text(rr[0] + "".join(f"{int(a) + 1}\t{b}" for a, b in (x.split("\t", 1) for x in rr[1:])),
                            encoding="utf-8")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            c7 = trainer.esegui_ricetta(percorso, "v7", verifica=True, out=tmp / "verifiche/v7", env=env, log=SILENZIO,
                                        riferimento=traslato, criterio="sequenza")
        r7 = json.loads((tmp / "verifiche/v7/verifica-v7.json").read_text())
        k7 = r7["confronto_consumati"]
        riga = next((x for x in buf.getvalue().splitlines() if x.startswith("CONFRONTO")), "")
        check("verifica col riferimento a passi traslati di uno (stessi confini), criterio sequenza: preparazione valida, "
              "confronto fallito con la causa, uscita 3; la causa è nel rapporto e nella riga CONFRONTO dell'output",
              c7 == 3 and r7["uscita"] == 3 and r7["esito"] == "non conforme" and r7["preparazione"] == {"esito": "valida"}
              and k7["esito"] == "fallito" and k7["rispettato"] is False and "riga 2: primo passo 1" in k7["errore"]
              and r7["errore"].startswith("confronto col criterio sequenza fallito:") and "primo passo 1" in r7["errore"]
              and "FALLITO" in riga and "riga 2: primo passo 1" in riga and "PREPARAZIONE: valida" in buf.getvalue(),
              (c7, k7.get("errore"), riga))
        check("verifica: riferimento senza criterio, criterio senza riferimento o criterio ignoto rifiutati",
              all(raises(lambda kw=kw: trainer.esegui_ricetta(percorso, "vx", verifica=True, out=tmp / "verifiche/vx",
                                                             env=env, log=SILENZIO, **kw), ValueError)
                  for kw in ({"riferimento": cons}, {"criterio": "coppie"}, {"riferimento": cons, "criterio": "id"}))
              and not (tmp / "verifiche/vx").exists())
        # 4. stesso comando su un run completo: ripresa senza nuovi passi
        code = trainer.esegui_ricetta(percorso, "j2", env=env, device="cpu", log=SILENZIO)
        e2 = json.loads((dest / "esito-j2.json").read_text())
        check("riavvio di un run completo: ripresa, nessun passo nuovo, consumati invariati",
              code == 0 and CHIAMATE[-1]["riprendi"] is True and e2["addestramento"]["passo_iniziale"] == 4
              and e2["addestramento"]["passo_finale"] == 4
              and (dest / "consumati.tsv").read_bytes() == (dest / "piano.tsv").read_bytes())
        # 5. ripresa con una ricetta diversa: rifiutata prima del modello, destinazione intatta
        prima = istantanea(dest)
        lr = scrivi(tmp / "ricette/lr.json", con(ric, addestramento__lr=0.002))
        n = len(COSTRUITI)
        check("ripresa con un'altra ricetta (lr) rifiutata prima del modello, destinazione intatta",
              raises(lambda: trainer.esegui_ricetta(lr, "j3", env=env, device="cpu", log=SILENZIO), ValueError,
                     "addestramento.lr")
              and len(COSTRUITI) == n and istantanea(dest) == prima)
        # 6. batch cambiato nella sola ricetta
        b8_stessa = scrivi(tmp / "ricette/b8-stessa.json", con(ric, piano__esempi_per_passo=8))
        check("batch 8 con la destinazione del run a batch 16: ripresa rifiutata",
              raises(lambda: trainer.esegui_ricetta(b8_stessa, "j4", env=env, device="cpu", log=SILENZIO), ValueError,
                     "piano.esempi_per_passo"))
        d8 = out_root / "runs/prova-b8"
        atteso8 = piani.costruisci(scenes, 0, 1, 8)
        DOPO_PASSO[3] = interrompi  # dopo il checkpoint del passo 2, prima di quello del passo 4
        code_i = trainer.esegui_ricetta(b8, "j5", env=env, device="cpu", log=SILENZIO)
        ei = json.loads((d8 / "esito-j5.json").read_text())
        # 7. registro alterato prima della ripresa: scena giusta nel passo sbagliato, prima del checkpoint 2
        originale = (d8 / "consumati.tsv").read_bytes()
        righe = originale.decode().splitlines(True)
        passo, scena = righe[1 + 8].rstrip("\n").split("\t")  # prima scena del passo 1, attribuita al passo 0
        (d8 / "consumati.tsv").write_text("".join(righe[:9] + [f"0\t{scena}\n"] + righe[10:]), encoding="utf-8")
        prima = istantanea(d8)
        vecchio = [s for _, s in trainer.leggi_consumati(d8 / "consumati.tsv", 2)] == [s for b in atteso8.lotti[:2] for s in b]
        code_x = trainer.esegui_ricetta(b8, "j5x", env=env, device="cpu", log=SILENZIO)
        ex = json.loads((d8 / "esito-j5x.json").read_text())
        dopo = istantanea(d8)
        nuovi = sorted(set(dopo) - set(prima))
        check("ripresa con la scena giusta nel passo sbagliato (passo 1 -> 0, che il vecchio confronto dei soli ID "
              "accettava): rifiutata, uscita 1, errore sulla riga",
              passo == "1" and vecchio and code_x == 1 and ex["esito"] == "non conforme"
              and "consumati.tsv non corrisponde al piano fino all'ultimo checkpoint (passo 2)" in ex["errore"]
              and "riga 10" in ex["errore"] and "registri non modificati" in ex["errore"], ex.get("errore"))
        check("ripresa rifiutata: consumati.tsv, passi.jsonl, tentativi.jsonl, checkpoint e predizioni intatti; solo "
              "manifest ed esito del job rifiutato in più",
              all(dopo[k] == v for k, v in prima.items()) and len(dopo) == len(prima) + 2
              and [Path(x).name for x in nuovi] == ["esito-j5x.json", "manifest-j5x.json"]
              and not (d8 / "passi-scartati.jsonl").exists(), nuovi)
        (d8 / "consumati.tsv").write_bytes(originale)
        code_r = trainer.esegui_ricetta(b8, "j6", env=env, device="cpu", log=SILENZIO)
        er = json.loads((d8 / "esito-j6.json").read_text())
        scartati = dati.leggi_jsonl(d8 / "passi-scartati.jsonl") if (d8 / "passi-scartati.jsonl").is_file() else []
        check("batch 8: interruzione registrata come non conforme; col registro ripristinato ripresa dal passo 2 fino in "
              "fondo, righe dopo il checkpoint scartate",
              code_i == 1 and "InterruzioneSimulata" in ei.get("errore", "") and code_r == 0
              and er["esito"] == "conforme" and CHIAMATE[-1]["riprendi"] is True
              and er["addestramento"]["passo_iniziale"] == 2 and [r["passo"] for r in scartati] == [2, 3]
              and er["addestramento"]["registro_consumati"] == {"tenute": 16, "scartate": 16, "troncata": False},
              (ei.get("errore"), er.get("errore")))
        check("batch 8: addestra riceve il piano a batch 8 (7 lotti, ultimo da 2) con lo stesso flusso del batch 16",
              CHIAMATE[-1]["piano"] == atteso8 and CHIAMATE[-1]["cfg"]["esempi_per_passo"] == 8
              and atteso8.identita()["passi"] == 7 and atteso8.identita()["ultimo_lotto"] == 2
              and atteso8.identita()["sha256_flusso"] == atteso.identita()["sha256_flusso"]
              and (d8 / "consumati.tsv").read_bytes() == (d8 / "piano.tsv").read_bytes() == atteso8.tsv().encode())
        # 8. registro alterato durante l'ultimo passo: la verifica di fine run lo rileva
        fine = scrivi(tmp / "ricette/fine.json", con(ric, destinazione="${OUTPUT_ROOT}/runs/prova-fine"))

        def altera(step, run):
            r = (run / "consumati.tsv").read_text(encoding="utf-8").splitlines(True)
            p_, s_ = r[2].rstrip("\n").split("\t")
            (run / "consumati.tsv").write_text("".join(r[:2] + [f"{int(p_) + 1}\t{s_}\n"] + r[3:]), encoding="utf-8")

        DOPO_PASSO[3] = altera
        code_f = trainer.esegui_ricetta(fine, "j8", env=env, device="cpu", log=SILENZIO)
        ef = json.loads((out_root / "runs/prova-fine/esito-j8.json").read_text())
        cf = ef.get("addestramento", {}).get("consumati", {})
        check("fine run con una coppia alterata nel registro: coppie non uguali al piano, esito non conforme, uscita 1",
              code_f == 1 and ef["esito"] == "non conforme" and cf.get("uguali_al_piano") is False
              and cf.get("ok") is False and "riga 3" in (cf.get("errore_registro") or ""), cf.get("errore_registro"))
        # 9. digest del corpus errato: rifiutato in verifica e nell'avvio, prima del piano
        vero = ric["corpus"]["manifest_sha256"]
        sbagliato = vero[:-1] + ("1" if vero[-1] == "0" else "0")  # come nell'accettazione: solo l'ultima cifra
        errato = scrivi(tmp / "ricette/errato.json", con(ric, corpus__manifest_sha256=sbagliato,
                                                          destinazione="${OUTPUT_ROOT}/runs/prova-errato"))
        n = len(COSTRUITI)
        ce = trainer.esegui_ricetta(errato, "v6", verifica=True, out=tmp / "verifiche/v6", env=env, log=SILENZIO,
                                    riferimento=cons, criterio="coppie")
        r6 = json.loads((tmp / "verifiche/v6/verifica-v6.json").read_text())
        check("digest del corpus errato: preparazione non valida coi due sha256 completi, confronto non eseguito, "
              "nessun piano, uscita 1",
              ce == 1 and r6["esito"] == "non conforme" and r6["preparazione"]["esito"] == "non valida"
              and "corpus.manifest_sha256" in r6["errore"] and vero in r6["errore"] and sbagliato in r6["errore"]
              and r6["confronto_consumati"]["rispettato"] is None
              and not (tmp / "verifiche/v6/piano.tsv").exists() and "piano" not in r6, r6.get("errore"))
        check("digest del corpus errato: avvio rifiutato prima del modello, destinazione non creata",
              raises(lambda: trainer.esegui_ricetta(errato, "j7", env=env, device="cpu", log=SILENZIO), ValueError,
                     "corpus.manifest_sha256")
              and len(COSTRUITI) == n and not (out_root / "runs/prova-errato").exists())
        # 9b. copie alterate di corpus e insiemi, col digest del manifest del corpus nella ricetta aggiornato e quello
        # degli insiemi originale: ogni avvio rifiutato dal suo controllo, prima del modello e della registrazione
        data_root = Path(env["DATA_ROOT"])

        def tar_alterato(c: Path) -> None:  # primo PNG sostituito da un altro
            with tarfile.open(c / "png/addestramento.tar") as t:
                membri = [(m.name, t.extractfile(m).read()) for m in t]
            with tarfile.open(c / "png/addestramento.tar", "w") as t:
                for i, (nome, byte) in enumerate(membri):
                    tpa.tar_add(t, nome, tpa.png(64, 96, 999) if i == 0 else byte)

        def manifest_con(c: Path, esito=None, rifai=()) -> None:  # esito cambiato o sha256 dei file rifatti
            m = json.loads((c / "manifest.json").read_text())
            m["esito"] = esito or m.get("esito")
            for f in m["file"]:
                if f["file"] in rifai:
                    f["sha256"] = provenance.sha256_file(c / f["file"])
            (c / "manifest.json").write_text(json.dumps(m))

        def compito_escluso(c: Path) -> None:
            righe = (c / "selezione.jsonl").read_text().splitlines(True)
            righe[0] = json.dumps({**json.loads(righe[0]), "compito": "function/exists"}) + "\n"
            (c / "selezione.jsonl").write_text("".join(righe))
            manifest_con(c, rifai=("selezione.jsonl",))

        def insiemi_diversi(s: Path) -> None:
            m = json.loads((s / "manifest.json").read_text())
            (s / "manifest.json").write_text(json.dumps({**m, "job_id": "altro"}))

        casi = {"non-conforme": (lambda c, s: manifest_con(c, esito="non conforme"), "esito 'non conforme'"),
                "archivio": (lambda c, s: tar_alterato(c), "png/addestramento.tar: sha256"),
                "png": (lambda c, s: (tar_alterato(c), manifest_con(c, rifai=("png/addestramento.tar",))),
                        f"{scenes[0]['membro']}: sha256 diverso"),
                "escluso": (lambda c, s: compito_escluso(c), "compito function/exists"),
                "insiemi": (lambda c, s: insiemi_diversi(s), "valutazione.insiemi.manifest_sha256")}
        esiti_alterati = {}
        for nome, (altera, testo) in casi.items():
            radice = data_root / "alterati" / nome
            for cartella in ("mm-1", "insiemi"):
                shutil.copytree(data_root / cartella, radice / cartella)
            altera(radice / "mm-1", radice / "insiemi")
            r = con(ric, corpus={"percorso": f"${{DATA_ROOT}}/alterati/{nome}/mm-1",
                                 "manifest_sha256": provenance.sha256_file(radice / "mm-1/manifest.json")},
                    valutazione__insiemi={**ric["valutazione"]["insiemi"],
                                          "percorso": f"${{DATA_ROOT}}/alterati/{nome}/insiemi"},
                    destinazione=f"${{OUTPUT_ROOT}}/runs/prova-{nome}")
            n, d = len(COSTRUITI), out_root / f"runs/prova-{nome}"
            esiti_alterati[nome] = (raises(lambda: trainer.esegui_ricetta(scrivi(tmp / f"ricette/{nome}.json", r),
                                                                          f"ja-{nome}", env=env, device="cpu",
                                                                          log=SILENZIO), ValueError, testo)
                                    and len(COSTRUITI) == n and not d.exists()
                                    and not ricette.cartella_registrazione(d).exists())
        check("corpus e insiemi alterati (manifest non conforme, archivio diverso dal manifest, PNG diverso dalla "
              "selezione con tar e manifest coerenti, compito escluso, manifest degli insiemi diverso dalla ricetta): "
              "avvio rifiutato dal controllo atteso prima del modello e della registrazione",
              all(esiti_alterati.values()), esiti_alterati)
        # 10. main(): verifica da riga di comando; avvio ordinario senza CUDA fermato prima di ogni scrittura
        salvati = {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "DATA_ROOT", "OUTPUT_ROOT")}
        argv = sys.argv
        try:
            os.environ.update(SLURM_JOB_ID="m1", **env)
            sys.argv = ["pilota1_addestramento.py", "ricetta", str(percorso), "--verifica", "--out", str(tmp / "verifiche/m1"),
                        "--riferimento-consumati", str(cons), "--criterio", "coppie"]
            code_m = trainer.main()
            nuova = scrivi(tmp / "ricette/nuova.json", con(ric, destinazione="${OUTPUT_ROOT}/runs/prova-senza-cuda"))
            sys.argv = ["pilota1_addestramento.py", "ricetta", str(nuova)]
            senza_cuda = torch.cuda.is_available() or raises(trainer.main, SystemExit, "CUDA non disponibile")
            sys.argv = ["pilota1_addestramento.py", "ricetta", str(nuova), "--out", str(tmp / "verifiche/m2")]
            out_senza_verifica = raises(trainer.main, SystemExit, "solo con --verifica")
            sys.argv = ["pilota1_addestramento.py", "ricetta", str(nuova), "--verifica", "--out", str(tmp / "verifiche/m3"),
                        "--riferimento-consumati", str(cons)]
            senza_criterio = raises(trainer.main, SystemExit, "vanno dati insieme")
            cli = {}
            for nome, args in (("aiuto", ["--help"]), ("ritirato", ["addestra", "--config", str(percorso), "--insiemi",
                                                                    str(tmp), "--out", str(tmp / "ritirato")])):
                sys.argv = ["pilota1_addestramento.py", *args]
                testo = io.StringIO()
                with contextlib.redirect_stdout(testo), contextlib.redirect_stderr(testo):
                    try:
                        trainer.main()
                        cli[nome] = (None, testo.getvalue())
                    except SystemExit as exc:
                        cli[nome] = (exc.code, testo.getvalue())
        finally:
            sys.argv = argv
            for k, val in salvati.items():
                if val is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = val
        check("main: ricetta --verifica col criterio coppie conforme; senza CUDA l'avvio si ferma prima di scrivere, "
              "anche il lock; --out senza --verifica e riferimento senza criterio rifiutati",
              code_m == 0 and json.loads((tmp / "verifiche/m1/verifica-m1.json").read_text())["confronto_consumati"][
                  "rispettato"] is True and senza_cuda and not (out_root / "runs/prova-senza-cuda").exists()
              and not ricette.file_esclusiva(out_root / "runs/prova-senza-cuda").exists()
              and out_senza_verifica and senza_criterio and not (tmp / "verifiche/m3").exists())
        check("main: la CLI espone predici, inizializza e ricetta; il sottocomando ritirato addestra è rifiutato da argparse "
              "(uscita 2) senza scrivere", cli["aiuto"][0] == 0 and "{predici,inizializza,ricetta}" in cli["aiuto"][1]
              and cli["ritirato"][0] == 2 and "invalid choice" in cli["ritirato"][1] and "'addestra'" in cli["ritirato"][1]
              and not (tmp / "ritirato").exists(), {k: v[0] for k, v in cli.items()})


# ---------------------------------------------------------------- cadenza della diagnostica per tensore

TEMPI = ("ora", "secondi", "secondi_dati", "secondi_ottimizzatore", "tentativo")  # esclusi dai confronti


def senza_tempi(righe: list[dict], *altre) -> list[dict]:
    return [{k: v for k, v in r.items() if k not in TEMPI + altre} for r in righe]


def checkpoint_uguali(a: Path, b: Path) -> tuple[bool, list[str]]:
    """Stessi checkpoint nei due run: per ciascuno tensori dell'adapter (torch.equal), vl_config.json e stato.pt
    (passo, ottimizzatore, schedule) uguali esattamente."""
    from safetensors.torch import load_file

    nomi = sorted(x.name for x in (a / trainer.CHECKPOINT_DIR).iterdir() if x.is_dir())
    if nomi != sorted(x.name for x in (b / trainer.CHECKPOINT_DIR).iterdir() if x.is_dir()):
        return False, nomi
    for n in nomi:
        ca, cb = a / trainer.CHECKPOINT_DIR / n, b / trainer.CHECKPOINT_DIR / n
        wa, wb = (load_file(str(c / modeling.ADAPTER_WEIGHTS)) for c in (ca, cb))
        sa, sb = (torch.load(c / "stato.pt", weights_only=True) for c in (ca, cb))
        if not (set(wa) == set(wb) and all(torch.equal(wa[k], wb[k]) for k in wa) and TO.stati_uguali(sa, sb)
                and (ca / modeling.ADAPTER_CONFIG).read_bytes() == (cb / modeling.ADAPTER_CONFIG).read_bytes()):
            return False, [n]
    return True, nomi


def predizioni(run: Path) -> dict[str, bytes]:
    return {x.name: x.read_bytes() for x in sorted((run / "predizioni").glob("*.jsonl"))}


def test_diagnostica(amb: dict):
    """Stessa ricetta di prova a batch 4 (13 passi, l'ultimo da 2; checkpoint ogni 2, valutazione al passo 2) con la
    diagnostica storica (campo assente), 1, 0 e 3, e con 3 interrotta dopo il passo 4 e ripresa dal checkpoint del passo
    4: la cadenza assoluta misura i passi 5, 8, 11, una cadenza ripartita da zero misurerebbe 6, 9, 12."""
    tmp, env, out_root = amb["tmp"], amb["env"], amb["out_root"]
    diag = trainer.DIAGNOSTICA_TENSORI
    base = con(amb["ric"], piano__esempi_per_passo=4)
    attesi = [2, 5, 8, 11]
    runs = {}
    with finti():
        for nome, ogni in (("storica", None), ("uno", 1), ("spenta", 0), ("campionata", 3), ("ripresa", 3)):
            r = con(base, destinazione=f"${{OUTPUT_ROOT}}/runs/diagnostica-{nome}")
            if ogni is not None:
                r = con(r, **{f"addestramento__{diag}": ogni})
            path = scrivi(tmp / f"ricette/diagnostica-{nome}.json", r)
            dest = out_root / f"runs/diagnostica-{nome}"
            codici = []
            if nome == "ripresa":
                DOPO_PASSO[4] = interrompi  # passo 4 scritto, checkpoint del passo 4 (4 passi completati) già salvato
                codici.append(trainer.esegui_ricetta(path, f"d-{nome}-1", env=env, device="cpu", log=SILENZIO))
            codici.append(trainer.esegui_ricetta(path, f"d-{nome}", env=env, device="cpu", log=SILENZIO))
            runs[nome] = {"ric": r, "dest": dest, "codici": codici, "passi": dati.leggi_jsonl(dest / "passi.jsonl"),
                          "esito": json.loads((dest / f"esito-d-{nome}.json").read_text()),
                          "manifest": json.loads((dest / f"manifest-d-{nome}.json").read_text())}
    st, uno, sp, ca, ri = (runs[k] for k in ("storica", "uno", "spenta", "campionata", "ripresa"))
    ps = st["passi"]
    check("diagnostica: cinque run conformi a batch 4, 13 passi; la ripresa dopo un'interruzione (uscite 1 e 0)",
          all(x["codici"][-1] == 0 and x["esito"]["esito"] == "conforme" for x in runs.values())
          and ri["codici"] == [1, 0] and [r["passo"] for r in ps] == list(range(13))
          and ri["esito"]["addestramento"]["passo_iniziale"] == 4,
          {k: (x["codici"], x["esito"].get("errore")) for k, x in runs.items()})
    check("diagnostica storica: misure a ogni passo per tutti i tensori addestrabili, nessuna null",
          all(isinstance(r[k], dict) and r[k] and set(r[k]) == set(r["lr_tensori"])
              for r in ps for k in trainer.CHIAVI_DIAGNOSTICA)
          and all(v is not None for r in ps for v in r["norme_gradiente_tensori"].values()))
    check("diagnostica 1: passi.jsonl uguale alla modalità storica (stesse chiavi nello stesso ordine e stessi valori)",
          senza_tempi(uno["passi"]) == senza_tempi(ps) and all(list(a) == list(b) for a, b in zip(uno["passi"], ps)))
    for nome, x in (("1", uno), ("0", sp), ("3", ca), ("3 con ripresa", ri)):
        ok, nomi = checkpoint_uguali(x["dest"], st["dest"])
        check(f"diagnostica {nome} contro la storica: loss per passo, coppie (passo, ID), campi non diagnostici di "
              "passi.jsonl, checkpoint (adapter, ottimizzatore, schedule) e predizioni uguali esattamente",
              [r["loss"] for r in x["passi"]] == [r["loss"] for r in ps]
              and (x["dest"] / "consumati.tsv").read_bytes() == (st["dest"] / "consumati.tsv").read_bytes()
              == (st["dest"] / "piano.tsv").read_bytes()
              and senza_tempi(x["passi"], *trainer.CHIAVI_DIAGNOSTICA) == senza_tempi(ps, *trainer.CHIAVI_DIAGNOSTICA)
              and all(list(a) == list(b) for a, b in zip(x["passi"], ps))
              and ok and len(nomi) == 7 and predizioni(x["dest"]) == predizioni(st["dest"])
              and len(predizioni(st["dest"])) == 3, nomi)
    misurati = lambda righe: [r["passo"] for r in righe if r["norme_gradiente_tensori"] is not None]  # noqa: E731
    null = lambda r: all(r[k] is None for k in trainer.CHIAVI_DIAGNOSTICA)  # noqa: E731
    check("diagnostica 0: le quattro misure per tensore null a ogni passo (assenti, non zero), lr per tensore presenti",
          all(null(r) for r in sp["passi"]) and all(r["lr_tensori"] == q["lr_tensori"] for r, q in zip(sp["passi"], ps)))
    check("diagnostica 3: misure ai passi 2, 5, 8, 11, uguali esattamente a quelle storiche; null negli altri passi",
          misurati(ca["passi"]) == attesi and all(null(r) for r in ca["passi"] if r["passo"] not in attesi)
          and all(ca["passi"][k][c] == ps[k][c] for k in attesi for c in trainer.CHIAVI_DIAGNOSTICA),
          misurati(ca["passi"]))
    scartati = dati.leggi_jsonl(ri["dest"] / "passi-scartati.jsonl")
    check("diagnostica 3 con ripresa dal passo 4: cadenza assoluta (5, 8, 11 nel secondo tentativo, non 6, 9, 12), "
          "passi.jsonl uguale al run continuo salvo i tempi, passo 4 del primo tentativo scartato senza misure",
          misurati(ri["passi"]) == attesi and senza_tempi(ri["passi"]) == senza_tempi(ca["passi"])
          and [r["tentativo"] for r in ri["passi"]] == [0] * 4 + [1] * 9
          and [r["passo"] for r in scartati] == [4] and null(scartati[0])
          and ri["esito"]["addestramento"]["diagnostica_tensori"] == {"ogni_passi": 3, "passi_misurati": 3},
          (misurati(ri["passi"]), [r["passo"] for r in scartati]))
    reg = {k: (json.loads((x["dest"] / "ricetta.json").read_text()), json.loads((x["dest"] / "config.json").read_text()))
           for k, x in runs.items()}
    check("diagnostica: provenienza (cadenza dichiarata in ricetta.json e config.json, cadenza effettiva nel manifest e "
          "nell'esito; assente nei file registrati della modalità storica)",
          diag not in reg["storica"][0]["addestramento"] and diag not in reg["storica"][1]
          and reg["campionata"][0]["addestramento"][diag] == reg["campionata"][1][diag] == 3
          and reg["spenta"][1][diag] == 0 and reg["uno"][1][diag] == 1
          and [runs[k]["manifest"]["diagnostica_tensori_ogni_passi"] for k in ("storica", "uno", "spenta", "campionata")]
          == [1, 1, 0, 3]
          and [runs[k]["esito"]["addestramento"]["diagnostica_tensori"] for k in ("storica", "spenta", "campionata")]
          == [{"ogni_passi": 1, "passi_misurati": 13}, {"ogni_passi": 0, "passi_misurati": 0},
              {"ogni_passi": 3, "passi_misurati": 4}])
    pn = piani.costruisci(amb["scenes"], 0, 1, 4)

    def ripresa(x: dict, r: dict):  # la destinazione di x con la ricetta r (stessa destinazione)
        r = {**r, "destinazione": x["ric"]["destinazione"]}
        return ricette.stato_destinazione(x["dest"], r, ricette.config_trainer(r), pn)["stato"]

    check("diagnostica: la destinazione storica si riprende solo senza il campo (con 1 dichiarato è un'altra ricetta), "
          "la campionata non si riprende senza il campo",
          ripresa(st, st["ric"]) == "ripresa" and ripresa(ca, ca["ric"]) == "ripresa"
          and raises(lambda: ripresa(st, uno["ric"]), ValueError, f"addestramento.{diag}")
          and raises(lambda: ripresa(ca, st["ric"]), ValueError, f"addestramento.{diag}"))


def tensori_stato(x) -> list:
    """Tensori di uno stato annidato (stato.pt dell'ottimizzatore)."""
    if torch.is_tensor(x):
        return [x]
    if isinstance(x, dict):
        return [t for v in x.values() for t in tensori_stato(v)]
    if isinstance(x, (list, tuple)):
        return [t for v in x for t in tensori_stato(v)]
    return []


def dtype_checkpoint(run: Path) -> dict[str, list[str]]:
    """dtype dei tensori dell'adapter e di quelli in virgola mobile degli ottimizzatori, per checkpoint."""
    from safetensors.torch import load_file

    out = {}
    for c in sorted(x for x in (run / trainer.CHECKPOINT_DIR).iterdir() if x.is_dir()):
        w = load_file(str(c / modeling.ADAPTER_WEIGHTS))
        st = torch.load(c / "stato.pt", weights_only=True)
        out[c.name] = sorted({f"adapter {v.dtype}" for v in w.values()}
                             | {f"ottimizzatore {t.dtype}" for t in tensori_stato(st["ottimizzatore"])
                                if t.is_floating_point()})
    return out


def test_precisione_mista(amb: dict):
    """Precisione mista dalla ricetta (modello.vision_precision e modello.prodotti_proiettori "bf16") sul collaudo
    ridotto (batch 16, 4 passi, checkpoint ai passi 2 e 4, valutazione intermedia al passo 2): torre BF16 e prodotti bf16
    del training applicati alla costruzione, prodotti fp32 nelle valutazioni, di nuovo bf16 nel passo dopo. Run continuo
    contro run interrotto durante la valutazione del passo 2 (checkpoint salvato, predizioni non scritte) e ripreso:
    uguali esattamente. I prodotti bf16 si contano da modeling.linear_bf16_float32, separati fra passi e generazione."""
    tmp, env, out_root = amb["tmp"], amb["env"], amb["out_root"]
    mista = con(amb["ric"], modello__vision_precision="bf16", modello__prodotti_proiettori="bf16")
    cfgm = trainer.valida_config(ricette.config_trainer(mista))
    conta = {"passi": 0, "valutazione": 0}
    fase = ["passi"]
    originali = {"lin": modeling.linear_bf16_float32, "predici": trainer.predici, "pm": trainer.predici_misurato}

    def lin(x, w, b):  # prodotti bf16 dei proiettori (ProjectorLinear con matmul "bf16")
        conta[fase[0]] += 1
        return originali["lin"](x, w, b)

    def predici_osservato(*a, **kw):
        fase[0] = "valutazione"
        try:
            return originali["predici"](*a, **kw)
        finally:
            fase[0] = "passi"

    interrotta = {}

    def predici_e_interrompi(model, processor, righe, immagini, cfg, device):  # generazione fatta, file non scritto
        out = originali["pm"](model, processor, righe, immagini, cfg, device)
        interrotta["modo_dopo_la_generazione"] = model.projector_matmul
        raise trainer.InterruzioneSimulata("durante la valutazione del passo 2")

    def predici_senza_ripristino(model, processor, righe, immagini, cfg, device):  # difetto simulato
        out = originali["pm"](model, processor, righe, immagini, cfg, device)
        model.set_projector_matmul("fp32")
        return out

    runs = {}

    def esegui(nome: str, ric: dict, *, interrompi_valutazione=False, difetto=None) -> dict:
        r = con(ric, destinazione=f"${{OUTPUT_ROOT}}/runs/mista-{nome}")
        path = scrivi(tmp / f"ricette/mista-{nome}.json", r)
        dest = out_root / f"runs/mista-{nome}"
        codici, conteggi = [], []
        tentativi = [predici_e_interrompi] if interrompi_valutazione else []
        tentativi += [difetto or originali["pm"]]
        for i, pm in enumerate(tentativi):
            conta.update(passi=0, valutazione=0)
            trainer.predici_misurato = pm
            try:
                codici.append(trainer.esegui_ricetta(path, f"m-{nome}-{i}", env=env, device="cpu", log=SILENZIO))
            finally:
                trainer.predici_misurato = originali["pm"]
            conteggi.append(dict(conta))
        x = {"ric": r, "dest": dest, "codici": codici, "conteggi": conteggi,
             "passi": dati.leggi_jsonl(dest / "passi.jsonl"),
             "valutazioni": dati.leggi_jsonl(dest / "valutazioni.jsonl") if (dest / "valutazioni.jsonl").is_file() else [],
             "esiti": [json.loads((dest / f"esito-m-{nome}-{i}.json").read_text()) for i in range(len(codici))],
             "manifest": json.loads((dest / f"manifest-m-{nome}-0.json").read_text()), "modelli": list(COSTRUITI)}
        runs[nome] = x
        return x

    with finti():
        modeling.linear_bf16_float32, trainer.predici = lin, predici_osservato
        try:
            st = esegui("storica", amb["ric"])
            n_storica = len(COSTRUITI)
            co = esegui("continua", mista)
            ri = esegui("ripresa", mista, interrompi_valutazione=True)
            di = esegui("difetto", mista, difetto=predici_senza_ripristino)
            # passo 0 dall'esterno, sugli stessi pesi iniziali e sullo stesso lotto: loss coi prodotti bf16 e fp32
            m0, proc, _ = modello_finto(cfgm, "cpu", adapter=out_root / "iniziale/C", controlla_blocco=False)
            prep = trainer.prepara_ricetta(scrivi(tmp / "ricette/mista-passo0.json", co["ric"]), env, SILENZIO)
            by = {x["scena"]: x for x in prep["scene"]}
            esempi = [dati.esempio(proc, prep["png"][n], by[n]["domanda"], by[n]["risposta"], cfgm["contratto"])
                      for n in prep["piano"].lotti[0]]
            lotto = {k: v for k, v in trainer.collate(esempi, trainer.coda_del_collator(cfgm)).items() if torch.is_tensor(v)}
            m0.train()
            m0.vision.eval()
            with torch.no_grad():
                loss_bf16 = float(m0(**lotto).loss)
                m0.set_projector_matmul("fp32")
                loss_fp32 = float(m0(**lotto).loss)
                m0.set_projector_matmul("bf16")
            with trainer.prodotti_in_valutazione(m0, cfgm) as visti:
                dentro = m0.projector_matmul
            try:
                with trainer.prodotti_in_valutazione(m0, cfgm):
                    raise RuntimeError("generazione interrotta")
            except RuntimeError:
                pass
            dopo_eccezione = m0.projector_matmul
            with trainer.prodotti_in_valutazione(m0, amb["cfg"]) as nessuna:
                storico_dentro = m0.projector_matmul
        finally:
            modeling.linear_bf16_float32, trainer.predici = originali["lin"], originali["predici"]
    k = lambda x: [r["prodotti_proiettori"] for r in x["passi"]]  # noqa: E731
    strati = co["manifest"]["precisione"]["addestramento"]["prodotti_strati"]
    check("precisione mista: run storico, continuo e ripreso conformi (ripreso: uscite 1 e 0, dal checkpoint del passo 2)",
          st["codici"] == [0] and co["codici"] == [0] and ri["codici"] == [1, 0]
          and ri["esiti"][1]["addestramento"]["passo_iniziale"] == 2
          and "InterruzioneSimulata" in ri["esiti"][0]["errore"] and [r["passo"] for r in co["passi"]] == list(range(4)),
          {n: (x["codici"], [e.get("errore") for e in x["esiti"]]) for n, x in runs.items()})
    check("precisione mista: modello costruito con la torre BF16, i prodotti bf16 in fc1 e fc2 del principale e dei rami 8 "
          "e 16 e l'adapter float32; manifest con richiesta, effettiva e attesa uguali",
          all(sorted({str(q.dtype) for q in m.vision.parameters()}) == ["torch.bfloat16"]
              and m.projector_matmul == "bf16" for m in ri["modelli"][n_storica:])
          and len(ri["modelli"]) == n_storica + 3
          and sorted(strati) == ["16.fc1", "16.fc2", "8.fc1", "8.fc2", "principale.fc1", "principale.fc2"]
          and co["manifest"]["precisione"]["richiesta"] == {"vision_precision": "bf16", "prodotti_proiettori": "bf16"}
          and co["manifest"]["precisione"]["addestramento"] == co["manifest"]["precisione"]["attesa"]
          == {"encoder_pesi": ["torch.bfloat16"], "encoder_calcolo": "bf16", "prodotti_proiettori": "bf16",
              "prodotti_strati": dict.fromkeys(strati, "bf16"), "adapter": ["torch.float32"]}
          and co["manifest"]["precisione"]["valutazione"] == {"encoder_pesi": ["torch.bfloat16"],
                                                              "prodotti_proiettori": "fp32", "generazione_batch": 1},
          co["manifest"].get("precisione"))
    check("precisione mista: pesi iniziali C3 registrati con l'encoder fp32 accettati, differenza registrata; sha256 e "
          "impronta dei tensori verificati",
          co["manifest"]["inizializzazione"]["precisione_encoder"] == {
              "pesi_iniziali": "fp32", "config": "bf16", "prodotti_proiettori": "bf16", "differenza_ammessa": True}
          and co["esiti"][0]["addestramento"]["inizializzazione_verificata"]
          and st["manifest"]["inizializzazione"]["precisione_encoder"]["differenza_ammessa"] is False)
    check("precisione mista: passo 0 coi prodotti bf16 uguale alla loss calcolata a parte sugli stessi pesi e lotto, e "
          "diversa da quella coi prodotti fp32",
          co["passi"][0]["loss"] == loss_bf16 != loss_fp32, (co["passi"][0]["loss"], loss_bf16, loss_fp32))
    check("precisione mista: ogni passo coi prodotti bf16 in tutti gli strati (sonda del trainer), anche il primo dopo la "
          "valutazione e il primo dopo la ripresa; prodotti bf16 contati nei passi uguali alla sonda, zero nella generazione",
          all(set(v) == {"bf16"} and v["bf16"] >= len(strati) for v in k(co)) and k(ri) == k(co)
          and [c["passi"] for c in co["conteggi"]] == [sum(v["bf16"] for v in k(co))]
          and [c["passi"] for c in ri["conteggi"]] == [sum(v["bf16"] for v in k(co)[:2]), sum(v["bf16"] for v in k(co)[2:])]
          and all(c["valutazione"] == 0 for x in (co, ri) for c in x["conteggi"])
          and interrotta.get("modo_dopo_la_generazione") == "bf16",
          (k(co), co["conteggi"], ri["conteggi"], interrotta))
    check("precisione mista: valutazioni coi prodotti fp32 (forward di fc1 e fc2 tutti fp32), torre BF16, batch 1; "
          "la ripresa completa la valutazione del passo 2 prima di ripartire",
          [(v["passo"], v["pacchetto"]) for v in co["valutazioni"]]
          == [(2, "pilota-sviluppo"), (4, "pilota-sviluppo"), (4, "mm-sviluppo")]
          == [(v["passo"], v["pacchetto"]) for v in ri["valutazioni"]]
          and all(set(v["prodotti_proiettori"]) == {"fp32"} and v["prodotti_proiettori"]["fp32"] >= len(strati)
                  and v["encoder_pesi"] == ["torch.bfloat16"] and v["generazione_batch"] == 1
                  and not v.get("gia_presenti") for x in (co, ri) for v in x["valutazioni"]),
          [v.get("prodotti_proiettori") for v in co["valutazioni"]])
    ok, nomi = checkpoint_uguali(ri["dest"], co["dest"])
    check("precisione mista: run ripreso uguale al continuo (loss per passo, coppie (passo, ID), passi.jsonl salvo tempi "
          "e tentativo, checkpoint con adapter, ottimizzatori e schedule, predizioni)",
          [r["loss"] for r in ri["passi"]] == [r["loss"] for r in co["passi"]]
          and (ri["dest"] / "consumati.tsv").read_bytes() == (co["dest"] / "consumati.tsv").read_bytes()
          == (co["dest"] / "piano.tsv").read_bytes()
          and senza_tempi(ri["passi"]) == senza_tempi(co["passi"])
          and ok and nomi == ["passo-000002", "passo-000004"] and predizioni(ri["dest"]) == predizioni(co["dest"])
          and len(predizioni(co["dest"])) == 3, nomi)
    check("precisione mista: adapter e stati degli ottimizzatori float32 in ogni checkpoint; vl_config del checkpoint con "
          "vision_precision bf16",
          all(v == ["adapter torch.float32", "ottimizzatore torch.float32"] for v in dtype_checkpoint(co["dest"]).values())
          and json.loads((co["dest"] / "checkpoint/passo-000004" / modeling.ADAPTER_CONFIG).read_text())[
              "vision_precision"] == "bf16", dtype_checkpoint(co["dest"]))
    check("precisione mista: il run differisce dal percorso storico (loss), che resta senza sonda, senza prodotti bf16 e "
          "senza chiavi nuove in passi.jsonl e valutazioni.jsonl",
          [r["loss"] for r in co["passi"]] != [r["loss"] for r in st["passi"]]
          and all("prodotti_proiettori" not in r for r in st["passi"] + st["valutazioni"])
          and all("encoder_pesi" not in r for r in st["valutazioni"])
          and st["conteggi"] == [{"passi": 0, "valutazione": 0}]
          and st["esiti"][0]["addestramento"]["prodotti_proiettori"] == {"addestramento": "fp32", "valutazione": "fp32",
                                                                         "passi_sondati": 0}
          and st["manifest"]["precisione"]["addestramento"] == st["manifest"]["precisione"]["attesa"]
          and st["manifest"]["precisione"]["addestramento"]["encoder_pesi"] == ["torch.float32"])
    check("precisione mista: esito con modo del training, delle valutazioni e passi sondati; ricetta.json e config.json "
          "con i due campi",
          co["esiti"][0]["addestramento"]["prodotti_proiettori"] == {"addestramento": "bf16", "valutazione": "fp32",
                                                                    "passi_sondati": 4}
          and ri["esiti"][1]["addestramento"]["prodotti_proiettori"]["passi_sondati"] == 2
          and json.loads((co["dest"] / "ricetta.json").read_text())["modello"]["prodotti_proiettori"] == "bf16"
          and json.loads((co["dest"] / "config.json").read_text())[trainer.PRODOTTI_PROIETTORI] == "bf16"
          and json.loads((co["dest"] / "config.json").read_text())["vision_precision"] == "bf16")
    check("precisione mista: una valutazione che lascia i prodotti fp32 ferma il run prima del passo successivo",
          di["codici"] == [1] and "dopo la valutazione del passo 2" in di["esiti"][0]["errore"]
          and [r["passo"] for r in di["passi"]] == [0, 1], di["esiti"][0].get("errore"))
    check("precisione mista: prodotti_in_valutazione passa a fp32 e ripristina bf16 anche dopo un'eccezione; per un run "
          "storico non tocca il modello",
          dentro == "fp32" and visti == {} and dopo_eccezione == "bf16" and nessuna is None
          and storico_dentro == "bf16")
    pn = piani.costruisci(amb["scenes"], 0, 1, 16)

    def stato(x: dict, r: dict):
        r = {**r, "destinazione": x["ric"]["destinazione"]}
        return ricette.stato_destinazione(x["dest"], r, ricette.config_trainer(r), pn)["stato"]

    solo_encoder = con(amb["ric"], modello__vision_precision="bf16")
    cfg_enc = trainer.valida_config(ricette.config_trainer(solo_encoder))
    cfg_sha = {**cfgm, "inizializzazione": {**cfgm["inizializzazione"], "adapter_sha256": "0" * 64}}
    cfg_norm = {**cfgm, "projector_input_norm": "layernorm"}
    check("precisione mista: la destinazione storica e quella mista si riprendono solo con la propria ricetta; l'encoder "
          "BF16 senza prodotti misti rifiuta i pesi iniziali FP32 come prima; nel run misto sha256 e norm restano controllati",
          stato(st, st["ric"]) == "ripresa" and stato(co, co["ric"]) == "ripresa"
          and raises(lambda: stato(st, mista), ValueError, "modello.prodotti_proiettori")
          and raises(lambda: stato(co, st["ric"]), ValueError, "modello.prodotti_proiettori")
          and raises(lambda: trainer.verifica_inizializzazione(cfg_enc, out_root / "iniziale/C"), ValueError,
                     "vision_precision")
          and raises(lambda: trainer.verifica_inizializzazione(cfg_sha, out_root / "iniziale/C"), ValueError, "sha256")
          and raises(lambda: trainer.verifica_inizializzazione(cfg_norm, out_root / "iniziale/C"), ValueError,
                     "projector_input_norm"))


@contextlib.contextmanager
def sostituiti(oggetto, **valori):
    """Attributi di un modulo sostituiti per la durata del blocco."""
    prima = {k: getattr(oggetto, k) for k in valori}
    for k, v in valori.items():
        setattr(oggetto, k, v)
    try:
        yield
    finally:
        for k, v in prima.items():
            setattr(oggetto, k, v)


def numeri_finti(r: dict, rif: dict, rumore: float, scala: float = 1.0) -> dict:
    """numeri_precisione di un passo nel formato del collaudo 32264 dalla riga r di passi.jsonl (MISTA, norme per gruppo
    moltiplicate per `scala`) e dalla riga rif (RIF), con lo stesso rumore fra ripetizioni per ogni gruppo."""
    from limite_vl import f1_precisione_mista as M

    out = {"loss": {"MISTA": [r["loss"]] * 3, "RIF": [rif["loss"]] * 3},
           "norma_prima_del_clip": {"MISTA": [r["norma_gradiente"]] * 3, "RIF": [rif["norma_gradiente"]] * 3}}
    for chiave, nome in (("norme_gradiente_tensori", "gradienti"), ("norma_aggiornamento_tensori", "aggiornamento")):
        out[nome] = {g: {"norma_MISTA": v * scala, "entro_MISTA_max": rumore}
                     for g, v in M.norme_gruppi(r[chiave]).items()}
    return out


def test_integrazione(amb: dict):
    """Collaudo simulato di scripts/f1_precisione_mista.py integrazione-prepara e integrazione-confronto sul collaudo
    ridotto: un run storico finto (la ricetta di prova, 4 passi) al posto del 32194, costanti del protocollo sostituite
    (stato del passo 2), due destinazioni miste preparate dallo stato del passo 2 (due pacchetti intermedi), una continua
    e una interrotta durante la valutazione del passo 3, dopo il primo pacchetto, e ripresa; collaudo finto del 32264
    dal passo 2 della continua. Confronto della ripresa col run continuo (--continuo) e, come caso negativo, del run
    continuo con l'interrotto. Criteri di f1_precisione_mista.confronto_integrazione su numeri noti, uguali e spostati
    del 5%."""
    import f1_precisione_mista as PM
    from limite_vl import f1_precisione_mista as M

    tmp, env, out_root = amb["tmp"], amb["env"], amb["out_root"]
    rif = con(amb["ric"], nome="sim-32194", destinazione="${OUTPUT_ROOT}/runs/sim-32194")
    rif_path = scrivi(tmp / "ricette/sim-32194.json", rif)
    run = out_root / "runs/sim-32194"
    ck = run / "checkpoint/passo-000002"
    with finti():
        codice_rif = trainer.esegui_ricetta(rif_path, "9000", env=env, device="cpu", log=SILENZIO)
    prima = istantanea(run)

    def collaudo(nome: str) -> Path:
        return scrivi(tmp / f"ricette/{nome}.json", con(
            rif, nome=nome, modello__vision_precision="bf16", modello__prodotti_proiettori="bf16",
            valutazione__valuta_ai_passi=[3], valutazione__intermedie=["pilota-sviluppo", "mm-sviluppo"],
            destinazione=f"${{OUTPUT_ROOT}}/runs/{nome}"))

    costanti = {"PASSO_STATO": 2, "PASSO_INTEGRAZIONE": 2, "PASSI_TOTALI_RUN": 4,
                "CHECKPOINT_STATO": "runs/sim-32194/checkpoint/passo-000002",
                "STATO_SHA256": {f: provenance.sha256_file(ck / f) for f in PM.FILE_STATO},
                "PASSI_RUN_SHA256": provenance.sha256_file(run / "passi.jsonl"),
                "CONSUMATI_RUN_SHA256": provenance.sha256_file(run / "consumati.tsv"),
                "RICETTA_RIFERIMENTO": str(rif_path)}
    ambiente_job = {"SLURM_JOB_ID": "9001", **env}
    vecchio = {k: os.environ.get(k) for k in ambiente_job}
    os.environ.update(ambiente_job)
    originale_pm = trainer.predici_misurato

    chiamate_pm = []

    def interrompi_valutazione(*a, **kw):  # come lo scancel del 32419: primo pacchetto scritto, secondo in corso
        chiamate_pm.append(1)
        if len(chiamate_pm) == 2:
            raise trainer.InterruzioneSimulata("durante la valutazione del passo 3, dopo il primo pacchetto")
        return originale_pm(*a, **kw)

    try:
        with finti(), sostituiti(M, **costanti):
            prep = {n: PM.main(["integrazione-prepara", "--ricetta", str(collaudo(n)), "--checkpoint", str(ck),
                                "--run", str(run), "--out", str(tmp / f"integrazione/prepara-{n}")])
                    for n in ("sim-continua", "sim-collaudo")}
            rifiutata = PM.main(["integrazione-prepara", "--ricetta", str(collaudo("sim-collaudo")), "--checkpoint",
                                 str(ck), "--run", str(run), "--out", str(tmp / "integrazione/prepara-di-nuovo")])
            codici = [trainer.esegui_ricetta(collaudo("sim-continua"), "9002", env=env, device="cpu", log=SILENZIO)]
            trainer.predici_misurato = interrompi_valutazione
            try:
                codici.append(trainer.esegui_ricetta(collaudo("sim-collaudo"), "9003", env=env, device="cpu",
                                                     log=SILENZIO))
            finally:
                trainer.predici_misurato = originale_pm
            codici.append(trainer.esegui_ricetta(collaudo("sim-collaudo"), "9004", env=env, device="cpu", log=SILENZIO))
            co, kd = out_root / "runs/sim-continua", out_root / "runs/sim-collaudo"
            pc, pr = dati.leggi_jsonl(co / "passi.jsonl"), dati.leggi_jsonl(run / "passi.jsonl")
            numeri = numeri_finti(pc[2], pr[2], 0.01)
            col = scrivi(tmp / "integrazione/collaudo.json", {"esito": "conforme", "numeri_precisione": {"2": numeri}})
            with sostituiti(M, COLLAUDO_32264_SHA256=provenance.sha256_file(col)):
                conf = PM.main(["integrazione-confronto", "--dest", str(kd), "--collaudo", str(col), "--run", str(run),
                                "--out", str(tmp / "integrazione/confronto")])
                conf_ripresa = PM.main(["integrazione-confronto", "--dest", str(kd), "--collaudo", str(col), "--run",
                                        str(run), "--continuo", str(co), "--out", str(tmp / "integrazione/ripresa")])
                conf_senza = PM.main(["integrazione-confronto", "--dest", str(co), "--collaudo", str(col), "--run",
                                      str(run), "--continuo", str(kd), "--out", str(tmp / "integrazione/senza-ripresa")])
    finally:
        for k, v in vecchio.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    rp = {n: json.loads((tmp / f"integrazione/prepara-{n}/integrazione-prepara.json").read_text()) for n in prep}
    rc = json.loads((tmp / "integrazione/confronto/integrazione.json").read_text())
    check("integrazione simulata: run storico finto, due destinazioni preparate dallo stato del passo 2, seconda "
          "preparazione sulla stessa destinazione rifiutata; run storico intatto",
          codice_rif == 0 and prep == {"sim-continua": 0, "sim-collaudo": 0} and rifiutata == 1
          and all(r["esito"] == "conforme" for r in rp.values()) and istantanea(run) == prima,
          {n: [k for k, v in r["controlli"].items() if not v] for n, r in rp.items()})
    kd = out_root / "runs/sim-collaudo"
    check("integrazione simulata: destinazione con ricetta, config e piano registrati, stato del passo 2 come ultimo "
          "checkpoint, consumati e passi del run fino al passo 2 e provenienza",
          (kd / "origine-passo-000002.json").is_file()
          and all((kd / f).is_file() for f in ricette.FILE_DESTINAZIONE)
          and rp["sim-collaudo"]["preparazione"]["inizializzazione"]["precisione_encoder"]["differenza_ammessa"]
          and rp["sim-collaudo"]["ricetta"]["differenze_dal_32194"] == [
              "destinazione", "modello.prodotti_proiettori", "modello.vision_precision", "nome",
              "valutazione.intermedie", "valutazione.valuta_ai_passi[0]"]
          and json.loads((kd / "origine-passo-000002.json").read_text())["checkpoint"]["sha256"]
          == costanti["STATO_SHA256"], rp["sim-collaudo"]["ricetta"]["differenze_dal_32194"])
    ok, nomi = checkpoint_uguali(kd, co)
    check("integrazione simulata: il trainer riprende dal passo 2 copiato; continua conforme, collaudo interrotto durante "
          "la valutazione del passo 3 e ripreso (uscite 0, 1, 0), uguale alla continua",
          codici == [0, 1, 0] and ok and nomi == ["passo-000002", "passo-000003", "passo-000004"]
          and [r["loss"] for r in dati.leggi_jsonl(kd / "passi.jsonl")] == [r["loss"] for r in pc]
          and [r["loss"] for r in pc[:2]] == [r["loss"] for r in pr[:2]]
          and predizioni(kd) == predizioni(co), nomi)
    check("integrazione simulata: confronto conforme (scarti nulli contro il collaudo finto dallo stesso stato), sonda bf16 "
          "nei passi, valutazioni fp32 complete, dtype float32, aggiornamento dai checkpoint, ripresa con la valutazione "
          "completata",
          conf == 0 and rc["esito"] == "conforme" and rc["passo_3500"]["loss"]["scarto_relativo_MISTA"] == 0
          and rc["passo_3500"]["norma_prima_del_clip"]["scarto_relativo"] <= 1e-12  # media delle tre copie
          and rc["ripresa"] == {"passi_iniziali": [2, 3], "valutazione_completata_alla_ripresa": True},
          {k: v for k, v in rc["controlli"].items() if not v})
    rr = json.loads((tmp / "integrazione/ripresa/integrazione.json").read_text())
    rs = json.loads((tmp / "integrazione/senza-ripresa/integrazione.json").read_text())
    ri, pcc = rr["ripresa_nella_valutazione"], rr["ripresa_nella_valutazione"]["passi_contro_il_run_continuo"]
    controlli_ripresa = {"ripresa_dal_passo_3501_dopo_un_tentativo_interrotto",
                         "valutazione_del_passo_3501_interrotta_e_completata_alla_ripresa",
                         "primo_passo_dopo_la_ripresa_coi_prodotti_bf16"}
    check("integrazione simulata, --continuo: ripresa conforme (due tentativi dal passo 2 e dal 3, il primo senza fine; "
          "al passo 3 il primo pacchetto prima dell'interruzione, già presente alla ripresa, poi il secondo; primo passo "
          "dopo la ripresa coi prodotti bf16); contro il run continuo coppie, valutazioni, loss, adapter finale e "
          "predizioni uguali",
          conf_ripresa == 0 and rr["esito"] == "conforme" and controlli_ripresa <= set(rr["controlli"])
          and ri["valutazione_del_passo_3501"]["righe"] == [["pilota-sviluppo", False], ["pilota-sviluppo", True],
                                                             ["mm-sviluppo", False]]
          and [(x["passo_iniziale"], x["finito"]) for x in ri["tentativi"]] == [(2, False), (3, True)]
          and pcc["loss_scarto_relativo_max"] == 0 and pcc["norma_scarto_relativo_max"] == 0
          and pcc["passi_con_loss_identica"] == pcc["passi"] == 2 and ri["adapter_finale_identico"] is True
          and all(x["relativa"] == 0 for x in ri["adapter_finale_contro_il_run_continuo"].values())
          and ri["predizioni_contro_il_run_continuo"]
          and all(x["uguali"] == x["righe"] > 0 for x in ri["predizioni_contro_il_run_continuo"].values()),
          ({k: v for k, v in rr["controlli"].items() if not v}, ri))
    check("integrazione simulata, --continuo sul run continuo (senza interruzione): non conforme, uscita 1, falliti solo "
          "i controlli della ripresa",
          conf_senza == 1 and rs["esito"] != "conforme"
          and {k for k, v in rs["controlli"].items() if not v} == controlli_ripresa,
          {k for k, v in rs["controlli"].items() if not v})
    t = M.TOLLERANZE_INTEGRAZIONE
    spostati = M.confronto_integrazione(pc[2], numeri_finti(pc[2], pr[2], 0.01, scala=1.05))
    rumorosi = M.confronto_integrazione(pc[2], numeri_finti(pc[2], pr[2], 0.06, scala=1.05))
    piu_loss = M.confronto_integrazione({**pc[2], "loss": pc[2]["loss"] * (1 + 2 * t["loss_relativa"])}, numeri)
    check("integrazione: criteri su numeri noti (norme per gruppo +5% fuori dal rumore 1%, dentro il rumore 6%; loss "
          "spostata di 2e-3 fuori dalla tolleranza 1e-3)",
          not spostati["controlli"]["aggiornamento_per_gruppo_entro_il_rumore_32264"]
          and not spostati["controlli"]["gradienti_per_gruppo"]
          and rumorosi["controlli"]["aggiornamento_per_gruppo_entro_il_rumore_32264"]
          and rumorosi["controlli"]["gradienti_per_gruppo"]
          and not piu_loss["controlli"]["loss_entro_1e-3_dalla_MISTA_32264"]
          and all(M.confronto_integrazione(pc[2], numeri)["controlli"].values())
          and M.ammessa("valutazione.valuta_ai_passi[0]") and not M.ammessa("piano.seme")
          and not M.ammessa("valutazione.max_nuovi_token"))


# ---------------------------------------------------------------- predizioni: scrittura atomica e ripresa

def righe_predizioni(preds: list[dict]) -> bytes:
    """Il contenuto di un file di predizioni come lo scriveva il codice precedente, direttamente nel file definitivo."""
    return "".join(json.dumps({k: p[k] for k in dati.CAMPI_PREDIZIONE if k in p}, ensure_ascii=False) + "\n"
                   for p in preds).encode()


def test_scrittura_predizioni(tmp: Path):
    """pilota1_dati.scrivi_predizioni e stato_predizioni su file noti (gira anche senza transformers)."""
    tmp.mkdir()
    ids = ["s001", "s002", "s003"]
    preds = [{"id": i, "testo": f"risposta è {n}", "eos": n != 2, "token_generati": n} for n, i in enumerate(ids, 1)]
    atteso = righe_predizioni(preds)

    def temporanei() -> list[str]:
        return sorted(x.name for x in tmp.iterdir() if x.name.endswith(".tmp"))

    f = tmp / "a-passo-000002.jsonl"
    dati.scrivi_predizioni(f, preds)
    check("scrivi_predizioni: formato invariato (una riga JSON per predizione, campi nell'ordine, UTF-8 senza escape), "
          "nessun temporaneo rimasto, stato completo",
          f.read_bytes() == atteso and temporanei() == []
          and dati.stato_predizioni(f, ids) == {"stato": "completo", "righe_valide": 3})
    check("scrivi_predizioni su un file definitivo esistente: FileExistsError, file intatto, nessun temporaneo",
          raises(lambda: dati.scrivi_predizioni(f, preds[:1]), FileExistsError) and f.read_bytes() == atteso
          and temporanei() == [])
    g = tmp / "b-passo-000002.jsonl"

    def con_errore():
        yield preds[0]
        raise OSError(errno.EIO, "errore di I/O simulato")

    def link_fallito(*a):
        raise OSError(errno.EIO, "pubblicazione fallita (simulata)")

    esiti = {"campi non ammessi alla terza riga": raises(lambda: dati.scrivi_predizioni(
                 g, preds[:2] + [{**preds[2], "risposta": "x"}]), ValueError),
             "testo non serializzabile alla terza riga": raises(lambda: dati.scrivi_predizioni(
                 g, preds[:2] + [{"id": "s003", "testo": object()}]), TypeError),
             "errore di I/O dopo la prima riga": raises(lambda: dati.scrivi_predizioni(g, con_errore()), OSError,
                                                        "simulato")}
    with sostituiti(dati.os, link=link_fallito):
        esiti["pubblicazione fallita"] = raises(lambda: dati.scrivi_predizioni(g, preds), OSError, "pubblicazione")
    check("errore durante una nuova scrittura (campi, serializzazione, I/O, pubblicazione): l'errore arriva a chi chiama, "
          "nessun file definitivo parziale, nessun temporaneo",
          all(esiti.values()) and not os.path.lexists(g) and temporanei() == [], esiti)
    morto = tmp / f".{g.name}.999999-deadbeef.tmp"
    morto.write_bytes(atteso[:20])
    dati.scrivi_predizioni(g, preds)
    check("temporaneo lasciato da un processo ucciso: la scrittura riesce col proprio temporaneo e non lo tocca",
          g.read_bytes() == atteso and morto.read_bytes() == atteso[:20] and temporanei() == [morto.name])
    morto.unlink()
    h = tmp / "c-passo-000002.jsonl"

    def stato(contenuto: bytes) -> dict:
        h.write_bytes(contenuto)
        return dati.stato_predizioni(h, ids)

    r = atteso.split(b"\n")[:-1]
    accento = atteso.rindex("è".encode()) + 1  # dentro i due byte di «è» nella terza riga
    stati = {"assente": dati.stato_predizioni(tmp / "nessuno.jsonl", ids),
             "troncato": stato(atteso[:-7]), "troncato in un carattere UTF-8": stato(atteso[:accento]),
             "troncato alla prima riga": stato(atteso[:10]), "prefisso di due righe": stato(r[0] + b"\n" + r[1] + b"\n"),
             "vuoto": stato(b"")}
    check("stato_predizioni: assente, troncato (anche a metà di un carattere UTF-8), prefisso, vuoto",
          stati == {"assente": {"stato": "assente", "righe_valide": 0},
                    "troncato": {"stato": "troncato", "righe_valide": 2},
                    "troncato in un carattere UTF-8": {"stato": "troncato", "righe_valide": 2},
                    "troncato alla prima riga": {"stato": "troncato", "righe_valide": 0},
                    "prefisso di due righe": {"stato": "prefisso", "righe_valide": 2},
                    "vuoto": {"stato": "prefisso", "righe_valide": 0}}, stati)
    estranei = {
        "stessi ID permutati": r[1] + b"\n" + r[0] + b"\n" + r[2] + b"\n",
        "altri ID, stesso numero di righe": righe_predizioni([{**x, "id": "x" + x["id"]} for x in preds]),
        "riga in più": atteso + r[0] + b"\n",
        "record in più senza a capo": atteso + b'{"id": "s0',
        "riga centrale non JSON": r[0] + b"\nxx\n" + r[2] + b"\n",
        "campi non ammessi": righe_predizioni(preds[:1]) + json.dumps({**preds[1], "risposta": "B"}).encode() + b"\n",
        "riga vuota": r[0] + b"\n\n" + r[1] + b"\n"}
    rifiuti = {k: raises(lambda c=c: stato(c), ValueError, "non è il file del pacchetto") for k, c in estranei.items()}
    check("stato_predizioni: un file estraneo (stessi ID permutati, altri ID con lo stesso numero di righe, righe o record "
          "in più, riga non JSON, campi, riga vuota) è un errore, non un file da rigenerare", all(rifiuti.values()), rifiuti)
    h.write_bytes(atteso)
    permessi = None
    if os.geteuid() != 0:
        h.chmod(0)
        try:
            permessi = raises(lambda: dati.stato_predizioni(h, ids), PermissionError)
        finally:
            h.chmod(0o644)
    d = tmp / "d-passo-000002.jsonl"
    d.mkdir()
    check("stato_predizioni: errori di lettura visibili (permessi, una cartella al posto del file)",
          permessi is not False and raises(lambda: dati.stato_predizioni(d, ids), (IsADirectoryError, PermissionError)),
          {"permessi": permessi})


def test_ripresa_predizioni(amb: dict):
    """Ripresa attraverso il valutatore reale (collaudo ridotto, pacchetti pilota-sviluppo e mm-sviluppo al passo 2) dopo
    un'interruzione durante la scrittura del secondo pacchetto, che il codice precedente lasciava troncato o con un
    prefisso delle righe nel file definitivo; un file estraneo con lo stesso numero di righe ferma il run."""
    tmp, env, out_root = amb["tmp"], amb["env"], amb["out_root"]
    originale = trainer.predici_misurato
    generati: list[list[str]] = []

    def ricetta(nome: str) -> Path:
        return scrivi(tmp / f"ricette/{nome}.json", con(amb["ric"], valutazione__intermedie=["pilota-sviluppo",
                                                                                            "mm-sviluppo"],
                                                        destinazione=f"${{OUTPUT_ROOT}}/runs/{nome}"))

    def osservato(model, processor, rows, images, cfg, device):
        generati.append([r["id"] for r in rows])
        return originale(model, processor, rows, images, cfg, device)

    def interrotto(nome: str, modo: str):
        """La seconda generazione (mm-sviluppo al passo 2) scrive nel file definitivo come il codice precedente e si
        interrompe a metà: l'ultimo record troncato, o le sole righe prima dell'ultima."""
        chiamate = []

        def predici(model, processor, rows, images, cfg, device):
            preds, info = originale(model, processor, rows, images, cfg, device)
            chiamate.append(1)
            if len(chiamate) == 2:
                tutto, ultima = righe_predizioni(preds), righe_predizioni(preds[-1:])
                out = out_root / f"runs/{nome}/predizioni/mm-sviluppo-passo-000002.jsonl"
                out.write_bytes(tutto[:len(tutto) - len(ultima) // 2] if modo == "troncato" else tutto[:-len(ultima)])
                raise trainer.InterruzioneSimulata("durante la scrittura di mm-sviluppo al passo 2")
            return preds, info
        return predici

    def esegui(nome: str, job: str, predici) -> int:
        trainer.predici_misurato = predici
        try:
            with finti():
                return trainer.esegui_ricetta(ricetta(nome), job, env=env, device="cpu", log=SILENZIO)
        finally:
            trainer.predici_misurato = originale

    cont = out_root / "runs/pred-continua"
    codici = {"pred-continua": [esegui("pred-continua", "8100", originale)]}
    mm_ids = [json.loads(x)["id"] for x in (cont / "predizioni/mm-sviluppo-passo-000002.jsonl").read_text().splitlines()]
    pil_ids = [json.loads(x)["id"]
               for x in (cont / "predizioni/pilota-sviluppo-passo-000002.jsonl").read_text().splitlines()]
    risultati = {}
    for nome, modo in (("pred-troncato", "troncato"), ("pred-prefisso", "prefisso"), ("pred-estraneo", "troncato")):
        dest = out_root / f"runs/{nome}"
        codici[nome] = [esegui(nome, "8101", interrotto(nome, modo))]
        pil, mm = (dest / f"predizioni/{n}-passo-000002.jsonl" for n in ("pilota-sviluppo", "mm-sviluppo"))
        if nome == "pred-estraneo":  # stessi ID, ordine diverso: lo stesso numero di righe del pacchetto
            mm.write_bytes(righe_predizioni([{"id": i, "testo": "estraneo"} for i in reversed(mm_ids)]))
        morto = dest / f"predizioni/.{mm.name}.999999-deadbeef.tmp"
        morto.write_bytes(b'{"id": "')
        prima = {"pilota": pil.read_bytes(), "mm": mm.read_bytes(),
                 "stato_mm": (dati.stato_predizioni(mm, mm_ids) if nome != "pred-estraneo" else None)}
        del generati[:]
        codici[nome].append(esegui(nome, "8102", osservato))
        val = [v for v in dati.leggi_jsonl(dest / "valutazioni.jsonl") if v["passo"] == 2]
        esiti = sorted(dest.glob("esito-*.json"), key=lambda x: x.stat().st_mtime_ns)
        risultati[nome] = {"prima": prima, "generati": list(generati), "pil": pil.read_bytes(), "mm": mm.read_bytes(),
                           "val": [(v["pacchetto"], bool(v.get("gia_presenti")), v.get("sostituito")) for v in val],
                           "esito": json.loads(esiti[-1].read_text()), "dest": dest, "morto": morto,
                           "temporanei": sorted(x.name for x in (dest / "predizioni").iterdir()
                                                if x.name.endswith(".tmp"))}
    finali = [pil_ids, mm_ids]  # valutazioni_finali della ricetta di prova: pilota-sviluppo, mm-sviluppo al passo 4
    for nome, modo in (("pred-troncato", "troncato"), ("pred-prefisso", "prefisso")):
        x = risultati[nome]
        ok, nomi = checkpoint_uguali(x["dest"], cont)
        check(f"ripresa con mm-sviluppo {modo} ({x['prima']['stato_mm']}): pilota-sviluppo identico byte per byte e non "
              "rigenerato, mm-sviluppo rigenerato con gli ID attesi, sostituzione registrata; il run prosegue (uscite 1 e "
              "0) ed è uguale al continuo in predizioni, checkpoint e loss; il temporaneo rimasto non blocca",
              codici[nome] == [1, 0] and x["prima"]["stato_mm"]["stato"] == modo
              and x["pil"] == x["prima"]["pilota"] and x["generati"] == [mm_ids] + finali
              and dati.stato_predizioni(x["dest"] / "predizioni/mm-sviluppo-passo-000002.jsonl", mm_ids)["stato"]
              == "completo"
              and x["val"][-2:] == [("pilota-sviluppo", True, None), ("mm-sviluppo", False, x["prima"]["stato_mm"])]
              and predizioni(x["dest"]) == predizioni(cont) and ok
              and [r["loss"] for r in dati.leggi_jsonl(x["dest"] / "passi.jsonl")]
              == [r["loss"] for r in dati.leggi_jsonl(cont / "passi.jsonl")]
              and x["esito"]["esito"] == "conforme" and x["morto"].read_bytes() == b'{"id": "'
              and x["temporanei"] == [x["morto"].name],
              {"codici": codici[nome], "generati": [len(g) for g in x["generati"]], "val": x["val"], "nomi": nomi})
    x = risultati["pred-estraneo"]
    check("ripresa con un mm-sviluppo estraneo (stessi ID in un altro ordine, stesso numero di righe): run fermo con "
          "l'errore (uscite 1 e 1), file intatto, nessuna generazione, nessun passo dopo il checkpoint 2",
          codici["pred-estraneo"] == [1, 1] and "non è il file del pacchetto" in (x["esito"].get("errore") or "")
          and x["mm"] == x["prima"]["mm"] and x["pil"] == x["prima"]["pilota"] and x["generati"] == []
          and trainer.ultimo_checkpoint(x["dest"]).name == "passo-000002",
          (codici["pred-estraneo"], x["esito"].get("errore"), x["generati"]))


# ---------------------------------------------------------------- identità dei pacchetti di valutazione

def rifai_manifest(c: Path, rel: str) -> None:
    """sha256 di `rel` rifatto nel manifest di `c`, il resto (esito compreso) invariato: una nuova versione dei dati
    internamente coerente."""
    m = json.loads((c / "manifest.json").read_text())
    for f in m["file"]:
        if f["file"] == rel:
            f["sha256"] = provenance.sha256_file(c / rel)
    (c / "manifest.json").write_text(json.dumps(m))


def sostituisci_png(c: Path, rel: str) -> None:
    """Primo PNG del tar `rel` sostituito da un altro, con gli stessi nomi dei membri (quindi gli stessi ID)."""
    with tarfile.open(c / rel) as t:
        membri = [(m.name, t.extractfile(m).read()) for m in t]
    with tarfile.open(c / rel, "w") as t:
        for i, (nome, byte) in enumerate(membri):
            tpa.tar_add(t, nome, tpa.png(64, 96, 4242) if i == 0 else byte)
    rifai_manifest(c, rel)


def sostituisci_domanda(c: Path, rel: str) -> None:
    """Domanda della prima riga degli ingressi `rel` cambiata, con gli stessi ID e immagini."""
    righe = (c / rel).read_text().splitlines(True)
    righe[0] = json.dumps({**json.loads(righe[0]), "domanda": "In which quadrant is the other point?"}) + "\n"
    (c / rel).write_text("".join(righe))
    rifai_manifest(c, rel)


def test_identita_valutazione(amb: dict):
    """Pacchetti di valutazione legati ai manifest letti e verificati dall'avvio (prepara_ricetta), per il corpus
    (mm-sviluppo, manifest conforme) e per lo sviluppo del pilota con immagini originali e neutre (insiemi, senza
    requisiti sull'esito). Con dati invariati, righe, immagini e identità uguali al caricamento coi manifest su disco.
    Dopo una sostituzione coerente (file e manifest aggiornati insieme, stessi ID) i manifest su disco, come nel
    codice precedente, la accettano; quelli della ricetta la rifiutano col file nel messaggio. Nel run: sostituzione
    dopo l'avvio e prima del primo caricamento rifiutata prima della generazione; in ripresa, con le predizioni complete
    già presenti per gli stessi ID, rifiutata prima di riusarle."""
    tmp, env, out_root, ric = amb["tmp"], amb["env"], amb["out_root"], amb["ric"]
    data_root = Path(env["DATA_ROOT"])
    pacchetti = ["pilota-sviluppo", "pilota-sviluppo-neutre", "mm-sviluppo"]
    sostituzioni = {"mm-sviluppo": ("mm-1", "valutazione/mm-sviluppo/immagini.tar", sostituisci_png),
                    "pilota-sviluppo": ("insiemi", "valutazione/sviluppo/ingressi.jsonl", sostituisci_domanda),
                    "pilota-sviluppo-neutre": ("insiemi", "valutazione/sviluppo/neutre.tar", sostituisci_png)}
    attesi = {"mm-1": ric["corpus"]["manifest_sha256"], "insiemi": ric["valutazione"]["insiemi"]["manifest_sha256"]}

    def ricetta(nome: str) -> tuple[Path, Path]:  # copia di corpus e insiemi, con gli stessi manifest
        radice = data_root / "sostituiti" / nome
        for cartella in ("mm-1", "insiemi"):
            shutil.copytree(data_root / cartella, radice / cartella)
        r = con(ric, corpus={**ric["corpus"], "percorso": f"${{DATA_ROOT}}/sostituiti/{nome}/mm-1"},
                valutazione__insiemi={**ric["valutazione"]["insiemi"],
                                      "percorso": f"${{DATA_ROOT}}/sostituiti/{nome}/insiemi"},
                valutazione__intermedie=pacchetti, destinazione=f"${{OUTPUT_ROOT}}/runs/{nome}")
        return scrivi(tmp / f"ricette/{nome}.json", r), radice

    def sostituisci(radice: Path, nome: str) -> Path:
        cartella, rel, fn = sostituzioni[nome]
        fn(radice / cartella, rel)
        return radice / cartella / rel

    def rifiutato(msg: str, nome: str, file: Path) -> bool:  # errore che nomina il file e il manifest della ricetta
        return msg.startswith(f"{file}: sha256 ") and f"(sha256 {attesi[sostituzioni[nome][0]][:16]})" in msg

    def errore(fn) -> str:
        try:
            fn()
        except ValueError as exc:
            return str(exc)
        return ""

    # 1. caricamento diretto dopo l'avvio
    path, radice = ricetta("sost-diretta")
    with finti():
        prep = trainer.prepara_ricetta(path, env, SILENZIO)
    corpus, insiemi = prep["percorsi"]["corpus"], prep["percorsi"]["insiemi"]
    letti = {n: trainer.pacchetto_valutazione(n, corpus, insiemi, prep["manifest"]) for n in pacchetti}
    su_disco = {n: trainer.pacchetto_valutazione(n, corpus, insiemi) for n in pacchetti}
    check("dati invariati: mm-sviluppo (corpus) e pilota-sviluppo con immagini originali e neutre (insiemi) uguali coi "
          "manifest della ricetta e con quelli su disco (righe, immagini, identità), manifest_sha256 della ricetta",
          letti == su_disco and all(len(letti[n][0]) == len(letti[n][1]) > 0 for n in pacchetti)
          and all(letti[n][2]["manifest_sha256"] == attesi[sostituzioni[n][0]] for n in pacchetti),
          {n: (len(letti[n][0]), sorted(letti[n][2]["file"])) for n in pacchetti})
    senza = scrivi(tmp / "ricette/sost-senza-insiemi.json",
                   con(ric, valutazione__insiemi=None, valutazione__intermedie=["mm-sviluppo"],
                       valutazione__finali=["mm-sviluppo"], destinazione="${OUTPUT_ROOT}/runs/sost-senza-insiemi"))
    with finti():
        prep0 = trainer.prepara_ricetta(senza, env, SILENZIO)
    check("ricetta senza insiemi del pilota: nessun manifest degli insiemi letto, mm-sviluppo caricato col manifest "
          "del corpus della ricetta come con gli insiemi",
          prep0["manifest"]["insiemi"] is None and prep0["rapporto"]["insiemi"] is None
          and trainer.pacchetto_valutazione("mm-sviluppo", prep0["percorsi"]["corpus"], None, prep0["manifest"])
          == letti["mm-sviluppo"])
    esiti = {}
    for n in pacchetti:
        file = sostituisci(radice, n)
        nuovo = trainer.pacchetto_valutazione(n, corpus, insiemi)
        msg = errore(lambda: trainer.pacchetto_valutazione(n, corpus, insiemi, prep["manifest"]))
        esiti[n] = {"stessi_id": [r["id"] for r in nuovo[0]] == [r["id"] for r in letti[n][0]],
                    "dati_nuovi_su_disco": (nuovo[0], nuovo[1]) != (letti[n][0], letti[n][1])
                    and nuovo[2]["manifest_sha256"] != attesi[sostituzioni[n][0]],
                    "rifiutato": rifiutato(msg, n, file), "errore": msg}
    check("sostituzione coerente dopo l'avvio, stessi ID (immagini di mm-sviluppo, domanda di pilota-sviluppo, "
          "immagini neutre): coi manifest su disco il pacchetto si carica con i dati nuovi, coi manifest della ricetta "
          "è rifiutato col file e lo sha256 del manifest della ricetta nel messaggio",
          all(e["stessi_id"] and e["dati_nuovi_su_disco"] and e["rifiutato"] for e in esiti.values()), esiti)

    # 2. nel run, con la sostituzione fatta alla costruzione del modello: dopo l'avvio, prima del primo caricamento
    originale = trainer.predici_misurato
    generati: list[str] = []

    def osservato(model, processor, rows, images, cfg, device):
        generati.append(next(n for n in pacchetti if [(r["id"], r["immagine"]) for r in rows]
                             == [(r["id"], r["immagine"]) for r in letti[n][0]]))
        return originale(model, processor, rows, images, cfg, device)

    def esegui(path: Path, job: str, altera=None) -> int:
        def costruisci(*a, **kw):
            if altera is not None:
                altera()
            return modello_finto(*a, **kw)
        trainer.predici_misurato = osservato
        try:
            with finti():
                trainer.modello_reale = costruisci
                return trainer.esegui_ricetta(path, job, env=env, device="cpu", log=SILENZIO)
        finally:
            trainer.predici_misurato = originale

    path, radice = ricetta("sost-avvio")
    dest, file = out_root / "runs/sost-avvio", []
    del generati[:]
    codice = esegui(path, "8201", lambda: file.append(sostituisci(radice, "pilota-sviluppo-neutre")))
    esito = json.loads((dest / "esito-8201.json").read_text())
    val = [(v["passo"], v["pacchetto"]) for v in dati.leggi_jsonl(dest / "valutazioni.jsonl")]
    pred = sorted(p.name for p in (dest / "predizioni").iterdir())
    check("run con le immagini neutre sostituite in modo coerente dopo l'avvio, prima del primo caricamento: "
          "pilota-sviluppo generato, pilota-sviluppo-neutre rifiutato prima della generazione col file nell'errore, "
          "mm-sviluppo non raggiunto; uscita 1, nessun passo dopo il checkpoint 2",
          codice == 1
          and rifiutato(esito.get("errore", "").removeprefix("ValueError: "), "pilota-sviluppo-neutre", file[0])
          and generati == ["pilota-sviluppo"] and val == [(2, "pilota-sviluppo")]
          and pred == ["pilota-sviluppo-passo-000002.jsonl"] and trainer.ultimo_checkpoint(dest).name == "passo-000002",
          {"codice": codice, "errore": esito.get("errore"), "generati": generati, "valutazioni": val})

    # 3. ripresa dal checkpoint 2 con le predizioni dei tre pacchetti già complete, mm-sviluppo sostituito dopo l'avvio
    path, radice = ricetta("sost-ripresa")
    dest, file = out_root / "runs/sost-ripresa", []
    with finti():
        DOPO_PASSO[3] = interrompi  # dopo il checkpoint e le valutazioni del passo 2
        codici = [trainer.esegui_ricetta(path, "8202", env=env, device="cpu", log=SILENZIO)]
    prima, righe_val = istantanea(dest / "predizioni"), len(dati.leggi_jsonl(dest / "valutazioni.jsonl"))
    del generati[:]
    codici.append(esegui(path, "8203", lambda: file.append(sostituisci(radice, "mm-sviluppo"))))
    esito = json.loads((dest / "esito-8203.json").read_text())
    nuove = [(v["pacchetto"], v.get("gia_presenti")) for v in dati.leggi_jsonl(dest / "valutazioni.jsonl")[righe_val:]]
    ids = [r["id"] for r in dati.ingressi_valutazione(radice / "mm-1/valutazione/mm-sviluppo/ingressi.jsonl")]
    stato = dati.stato_predizioni(dest / "predizioni/mm-sviluppo-passo-000002.jsonl", ids)["stato"]
    check("ripresa con le predizioni complete dei tre pacchetti e le immagini di mm-sviluppo sostituite in modo "
          "coerente dopo l'avvio (stessi ID: file di predizioni completo per gli ID): pilota-sviluppo e "
          "pilota-sviluppo-neutre riusati, mm-sviluppo rifiutato prima di riusarlo, col file nell'errore; nessuna "
          "generazione, predizioni intatte, uscite 1 (interruzione) e 1, nessun passo dopo il checkpoint 2",
          codici == [1, 1] and "InterruzioneSimulata" in json.loads((dest / "esito-8202.json").read_text())["errore"]
          and stato == "completo" and rifiutato(esito["errore"].removeprefix("ValueError: "), "mm-sviluppo", file[0])
          and nuove == [("pilota-sviluppo", True), ("pilota-sviluppo-neutre", True)] and generati == []
          and istantanea(dest / "predizioni") == prima and trainer.ultimo_checkpoint(dest).name == "passo-000002",
          {"codici": codici, "errore": esito.get("errore"), "registrate": nuove, "generati": generati, "stato": stato})


# ---------------------------------------------------------------- processi concorrenti e interruzioni vere

def figlio(spec_path: str) -> None:
    """Processo figlio di test_processi: esegui_ricetta con i modelli finti, come un job. Con `pausa_al_passo` si ferma
    dopo quel passo tenendo l'esclusiva (scrive `pronto` e aspetta di essere ucciso); con `uccidi_dopo_file` si uccide
    (SIGKILL) dopo aver scritto quel numero di file della registrazione; con `uccidi_nel_modello` durante la
    costruzione del modello, dopo la registrazione."""
    spec = json.loads(Path(spec_path).read_text())
    if spec.get("uccidi_dopo_file"):
        scritti, scrivi_vero = [], ricette._scrivi

        def scrivi_e_muori(path, testo):
            scrivi_vero(path, testo)
            scritti.append(path)
            if len(scritti) == spec["uccidi_dopo_file"]:
                os.kill(os.getpid(), signal.SIGKILL)

        ricette._scrivi = scrivi_e_muori
    if spec.get("pausa_al_passo") is not None:
        def pausa(step, run):
            tmp = Path(spec["pronto"] + ".tmp")
            tmp.write_text(json.dumps({"pid": os.getpid(), "passo": step}))
            os.replace(tmp, spec["pronto"])
            t0 = time.time()
            while time.time() - t0 < 600:
                time.sleep(0.2)
            os._exit(9)

        DOPO_PASSO[spec["pausa_al_passo"]] = pausa
    with finti():
        if spec.get("uccidi_nel_modello"):
            def modello_e_muori(*a, **kw):
                os.kill(os.getpid(), signal.SIGKILL)

            trainer.modello_reale = modello_e_muori
        code = trainer.esegui_ricetta(Path(spec["ricetta"]), spec["job"], env=spec["env"], device="cpu", log=SILENZIO)
    sys.exit(code)


def avvia_figlio(tmp: Path, nome: str, **spec) -> subprocess.Popen:
    path = tmp / f"figli/{nome}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec))
    log = open(tmp / f"figli/{nome}.log", "w")
    return subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "--figlio", str(path)], stdout=log,
                            stderr=subprocess.STDOUT)


def test_processi(amb: dict):
    """Esclusiva e registrazione con processi veri sulla cartella di prova: due avvii concorrenti sulla stessa
    destinazione, SIGKILL del proprietario e rilancio; SIGKILL durante la registrazione e durante il modello."""
    tmp, ric, env, out_root = amb["tmp"], amb["ric"], amb["env"], amb["out_root"]
    procs = []
    try:
        with finti():
            # 1. il proprietario si ferma al passo 2 tenendo l'esclusiva; un secondo job e il padre si fermano
            conc = scrivi(tmp / "ricette/concorrenza.json", con(ric, destinazione="${OUTPUT_ROOT}/runs/prova-concorrenza"))
            dest = out_root / "runs/prova-concorrenza"
            lock = ricette.file_esclusiva(dest)
            a = avvia_figlio(tmp, "A", ricetta=str(conc), job="A", env=env, pausa_al_passo=2, pronto=str(tmp / "figli/A.pronto"))
            procs.append(a)
            pronto = attendi(tmp / "figli/A.pronto", a, 300)
            prima = istantanea(dest, lock)
            b = avvia_figlio(tmp, "B", ricetta=str(conc), job="B", env=env)
            procs.append(b)
            uscita_b = b.wait(300)
            log_b = (tmp / "figli/B.log").read_text()
            n, k = len(COSTRUITI), len(CHIAMATE)
            uscita_p = trainer.esegui_ricetta(conc, "P", env=env, device="cpu", log=SILENZIO)
            dopo = istantanea(dest, lock)
            check("due avvii sulla stessa destinazione: col proprietario al passo 2, il secondo job esce con 4 "
                  "(DESTINAZIONE OCCUPATA, job e pid del proprietario) e il padre pure, senza modello né addestra",
                  pronto and uscita_b == 4 and "DESTINAZIONE OCCUPATA" in log_b and '"job_id": "A"' in log_b
                  and f'"pid": {a.pid}' in log_b and uscita_p == 4 and len(COSTRUITI) == n and len(CHIAMATE) == k,
                  (pronto, uscita_b, log_b[-400:]))
            check("due avvii: la destinazione e il lock non cambiano, nessun manifest o esito dei job rifiutati",
                  prima == dopo and not any((dest / f).exists() for f in ("manifest-B.json", "esito-B.json",
                                                                          "manifest-P.json", "esito-P.json"))
                  and (dest / "manifest-A.json").is_file() and (dest / "checkpoint/passo-000002").is_dir())
            # 2. SIGKILL del proprietario: il rilancio prende l'esclusiva e riprende dal suo checkpoint
            a.send_signal(signal.SIGKILL)
            ucciso = a.wait(60)
            code = trainer.esegui_ricetta(conc, "C", env=env, device="cpu", log=SILENZIO)
            ec = json.loads((dest / "esito-C.json").read_text())
            scartati = dati.leggi_jsonl(dest / "passi-scartati.jsonl") if (dest / "passi-scartati.jsonl").is_file() else []
            check("dopo il SIGKILL del proprietario: rilancio conforme, ripresa dal passo 2, passo 2 del proprietario "
                  "scartato, consumati identici al piano",
                  ucciso == -signal.SIGKILL and code == 0 and ec["esito"] == "conforme"
                  and ec["addestramento"]["passo_iniziale"] == 2 and [r["passo"] for r in scartati] == [2]
                  and ec["addestramento"]["registro_consumati"] == {"tenute": 32, "scartate": 16, "troncata": False}
                  and (dest / "consumati.tsv").read_bytes() == (dest / "piano.tsv").read_bytes()
                  and json.loads(lock.read_text())["job_id"] == "C", (ucciso, ec.get("errore")))
            # 3. SIGKILL durante la registrazione (dopo 2 dei 4 file): destinazione assente, rilancio che la rifà
            regi = scrivi(tmp / "ricette/registrazione.json",
                          con(ric, destinazione="${OUTPUT_ROOT}/runs/prova-registrazione"))
            dr = out_root / "runs/prova-registrazione"
            r = avvia_figlio(tmp, "R", ricetta=str(regi), job="R", env=env, uccidi_dopo_file=2)
            procs.append(r)
            ucciso_r = r.wait(300)
            assente = not os.path.lexists(dr)
            stage = ricette.cartella_registrazione(dr)
            rimasti = sorted(x.name for x in stage.iterdir()) if stage.is_dir() else None
            cv = trainer.esegui_ricetta(regi, "vr", verifica=True, out=tmp / "verifiche/vr", env=env, log=SILENZIO)
            vr = json.loads((tmp / "verifiche/vr/verifica-vr.json").read_text())
            code_r = trainer.esegui_ricetta(regi, "R2", env=env, device="cpu", log=SILENZIO)
            mr = json.loads((dr / "manifest-R2.json").read_text()) if (dr / "manifest-R2.json").is_file() else {}
            er = json.loads((dr / "esito-R2.json").read_text()) if (dr / "esito-R2.json").is_file() else {}
            check("SIGKILL durante la registrazione: destinazione assente, preparazione con 2 file, verifica 'nuova' con "
                  "registrazione interrotta",
                  ucciso_r == -signal.SIGKILL and assente and rimasti == ["config.json", "ricetta.json"] and cv == 0
                  and vr["destinazione"] == {"cartella": str(dr), "stato": "nuova", "registrazione_interrotta": str(stage)},
                  (ucciso_r, rimasti, vr.get("destinazione")))
            check("rilancio dopo la registrazione interrotta: preparazione rimossa e rifatta, run conforme dal passo 0",
                  code_r == 0 and er.get("esito") == "conforme"
                  and mr["registrazione"]["preparazione_interrotta_rimossa"] == ["config.json", "ricetta.json"]
                  and not stage.exists() and er["addestramento"]["passo_iniziale"] == 0
                  and (dr / "consumati.tsv").read_bytes() == (dr / "piano.tsv").read_bytes() == amb["atteso"].tsv().encode(),
                  (code_r, er.get("errore")))
            # 4. SIGKILL durante il modello, dopo la registrazione: la destinazione completa si riprende dal passo 0
            mod = scrivi(tmp / "ricette/modello.json", con(ric, destinazione="${OUTPUT_ROOT}/runs/prova-modello"))
            dm = out_root / "runs/prova-modello"
            m = avvia_figlio(tmp, "M", ricetta=str(mod), job="M", env=env, uccidi_nel_modello=True)
            procs.append(m)
            ucciso_m = m.wait(300)
            pubblicati = sorted(x.name for x in dm.iterdir()) if dm.is_dir() else None
            code_m = trainer.esegui_ricetta(mod, "M2", env=env, device="cpu", log=SILENZIO)
            em = json.loads((dm / "esito-M2.json").read_text()) if (dm / "esito-M2.json").is_file() else {}
            check("SIGKILL durante il modello: i quattro file pubblicati; il rilancio riprende dal passo 0, conforme, "
                  "con l'inizializzazione verificata",
                  ucciso_m == -signal.SIGKILL and pubblicati == sorted(ricette.FILE_DESTINAZIONE) and code_m == 0
                  and CHIAMATE[-1]["riprendi"] is True and em["esito"] == "conforme"
                  and em["addestramento"]["passo_iniziale"] == 0 and em["addestramento"]["inizializzazione_verificata"],
                  (ucciso_m, pubblicati, em.get("errore")))
    finally:
        for f in procs:
            if f.poll() is None:
                f.kill()
                f.wait()


# ---------------------------------------------------------------- launcher CPU

def test_launcher_inizializza(tmp: Path):
    """Prologo, ledger e srun simulati in una radice isolata. La lettura del seme usa il vero interprete."""
    (tmp / "slurm").mkdir(parents=True)
    (tmp / "slurm/prologue.sh").write_text("""
lagrange_prologue() { echo "$1 $SEED $CONFIG_PATH"; }
ledger_note() { echo "$1 $2" >> ledger; }
git() { echo revisione; }
srun() { printf '%s\\n' "$@" > comando; echo /iniziali/prova/ricetta.json; return "$ESITO"; }
""")
    launcher = (ROOT / "slurm/train_inizializza_cpu.sbatch").read_text()
    script = launcher.replace("source /home/lebone/vision_limite/config/paths.env", "source ./paths.env")
    if script == launcher:
        raise RuntimeError("paths.env del launcher non isolato")
    (tmp / "paths.env").write_text('PROJECT_ROOT=$PWD CACHE_ROOT=$PWD VENVS_DIR=$PWD\n')
    ric = "con spazi.json"
    scrivi(tmp / ric, con(riferimento(), modello__adapter_iniziale={"seme": 7}, piano__seme=42))

    def lancia(*args, esito=0):
        env = {**os.environ, "RUN_PYTHON": sys.executable, "SLURM_JOB_ID": "test", "ESITO": str(esito)}
        return subprocess.run(["bash", "-c", script, "launcher", *args], env=env, cwd=tmp, capture_output=True,
                              text=True, timeout=30)

    check("inizializzazione: argomenti errati e file assente rifiutati prima di srun e del ledger",
          all(lancia(*args).returncode == 2 for args in ((), ("",), (ric, ric), ("assente.json",)))
          and not (tmp / "comando").exists() and not (tmp / "ledger").exists())
    r = lancia(ric)
    atteso = [sys.executable, "-u", "-B", "scripts/pilota1_addestramento.py", "inizializza", ric]
    check("inizializzazione: prologo CPU, seme dei pesi, comando e percorso della ricetta definitiva",
          r.returncode == 0 and f"cpu 7 {ric}" in r.stdout and "/iniziali/prova/ricetta.json" in r.stdout
          and (tmp / "comando").read_text().splitlines() == atteso
          and (tmp / "ledger").read_text().startswith("ok ") and "--gres=gpu" not in launcher, r.stdout + r.stderr)
    scrivi(tmp / "definitiva.json", riferimento())
    r = lancia("definitiva.json", esito=37)
    check("inizializzazione: anche senza seme la diagnosi spetta a Python, errore propagato e registrato",
          r.returncode == 37 and "cpu - definitiva.json" in r.stdout
          and (tmp / "ledger").read_text().splitlines()[-1].startswith("failed ")
          and "uscita 37" in (tmp / "ledger").read_text(), r.stdout + r.stderr)

def test_launcher_verifica(tmp: Path):
    """slurm/train_verifica_cpu.sbatch eseguito con bash, con un srun finto che lascia un segno: argomenti incompleti
    rifiutati con 2 prima di paths.env, srun e ledger; le due forme valide passano il controllo degli argomenti e qui si
    fermano prima di srun (ricetta o riferimento assenti: sul cluster «file non trovato» con 2, sul Mac paths.env
    assente). Nessuna riga del job finto nel ledger."""
    launcher = ROOT / "slurm/train_verifica_cpu.sbatch"
    bin_ = tmp / "bin"
    bin_.mkdir(parents=True)
    segno = tmp / "srun-chiamato"
    (bin_ / "srun").write_text(f"#!/bin/sh\ntouch {segno}\nexit 97\n")
    (bin_ / "srun").chmod(0o755)
    job = "test-launcher-verifica"
    env = {**os.environ, "SLURM_JOB_ID": job, "PATH": f"{bin_}{os.pathsep}{os.environ.get('PATH', '')}"}
    ric, cons = "config/runs/c3-mm1-riferimento-32194.json", str(tmp / "assente.tsv")
    assente = str(tmp / "assente.json")

    def lancia(*argomenti):
        r = subprocess.run(["bash", str(launcher), *argomenti], env=env, cwd=tmp, capture_output=True, text=True,
                           timeout=60)
        return r.returncode, r.stderr

    rifiuti = {"RICETTA \"\" coppie": ((ric, "", "coppie"), "consumati.tsv di riferimento vuoto"),
               "RICETTA TSV \"\" (criterio vuoto)": ((ric, cons, ""), "criterio '', ammessi coppie e sequenza"),
               "RICETTA TSV Coppie": ((ric, cons, "Coppie"), "criterio 'Coppie'"),
               "RICETTA \"\" \"\"": ((ric, "", ""), "riferimento vuoto"),
               "RICETTA TSV (due argomenti)": ((ric, cons), "2 argomenti"),
               "nessun argomento": ((), "0 argomenti"),
               "quattro argomenti": ((ric, cons, "coppie", "x"), "4 argomenti"),
               "ricetta vuota": (("",), "ricetta vuota")}
    esiti = {k: lancia(*a) for k, (a, _) in rifiuti.items()}
    sbagliati = {k: e for k, e in esiti.items()
                 if e[0] != 2 or "argomenti non validi" not in e[1] or rifiuti[k][1] not in e[1]}
    check(f"launcher della verifica: {len(rifiuti)} invocazioni incomplete (fra cui RICETTA \"\" coppie e il criterio "
          "vuoto) rifiutate con 2 e il motivo, prima di srun", not sbagliati and not segno.exists(), sbagliati)
    cluster = Path("/home/lebone/vision_limite/config/paths.env").is_file()
    valide = {"sola ricetta": (assente,), "ricetta, consumati.tsv, coppie": (assente, cons, "coppie"),
              "ricetta, consumati.tsv, sequenza": (ric, cons, "sequenza")}
    attesi = {"sola ricetta": "file non trovato: ricetta", "ricetta, consumati.tsv, coppie": "file non trovato: ricetta",
              "ricetta, consumati.tsv, sequenza": "file non trovato: consumati.tsv"}
    esiti = {k: lancia(*a) for k, a in valide.items()}
    if cluster:
        ok = all(c == 2 and attesi[k] in e and "argomenti non validi" not in e for k, (c, e) in esiti.items())
    else:
        ok = all(c == 1 and "paths.env" in e and "argomenti non validi" not in e for k, (c, e) in esiti.items())
    ledger = (ROOT / "runs/ledger.tsv").read_text(encoding="utf-8")
    check("launcher della verifica: la sola ricetta e le forme a tre argomenti passano il controllo degli argomenti e si "
          "fermano prima di srun (" + ("ricetta o riferimento assenti" if cluster else "paths.env assente sul Mac") + "); "
          "nessuna riga del job finto nel ledger", ok and not segno.exists() and f"\t{job}\t" not in ledger, esiti)


def filesystem(path: Path) -> str:
    """Tipo del filesystem della cartella (da /proc/mounts su Linux), per il log: il lock dipende dal filesystem."""
    try:
        mounts = [x.split()[1:3] for x in Path("/proc/mounts").read_text().splitlines()]
    except OSError:
        return "sconosciuto (niente /proc/mounts)"
    real = os.path.realpath(path)
    best = max((m for m in mounts if real == m[0] or real.startswith(m[0].rstrip("/") + "/")), key=lambda m: len(m[0]))
    return f"{best[1]} su {best[0]}"


if __name__ == "__main__":
    if sys.argv[1:2] == ["--figlio"]:
        figlio(sys.argv[2])
    base = os.environ.get("LIMITE_TEST_DIR")  # sul cluster: una cartella sul filesystem condiviso (slurm/tests_cpu.sbatch)
    if base:
        os.makedirs(base, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as d:
        tmp = Path(d)
        print(f"cartella di prova {tmp}: filesystem {filesystem(tmp)}")
        test_riferimento()
        test_validazione()
        (tmp / "piano").mkdir()
        test_piano(tmp / "piano")
        (tmp / "numerazione").mkdir()
        test_numerazione(tmp / "numerazione")
        test_launcher_inizializza(tmp / "inizializza")
        test_launcher_verifica(tmp / "launcher")
        test_piano_in_addestra()
        test_destinazione(tmp)
        (tmp / "ingresso").mkdir()
        amb = ambiente(tmp / "ingresso")
        test_ingresso(amb)
        test_diagnostica(amb)
        test_precisione_mista(amb)
        test_integrazione(amb)
        test_scrittura_predizioni(tmp / "predizioni")
        test_ripresa_predizioni(amb)
        test_identita_valutazione(amb)
        test_processi(amb)
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
