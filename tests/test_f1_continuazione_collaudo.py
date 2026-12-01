#!/usr/bin/env python3
"""Test CPU del collaudo della continuazione F1 (scripts/f1_continuazione_collaudo.py --finto) su una cartella di dati
finta nel formato della preparazione (selezione formato 2, tar dei PNG, pacchetto lettere-sviluppo, manifest con
l'ordine dei lotti), col modello finto di tests/test_pilota1_collaudo.py e il processore finto di
tests/test_pilota1_addestramento.py. Controlla che il collaudo arrivi in fondo conforme: due rami dagli stessi pesi e
sugli stessi lotti, riprese con pesi, stati e learning rate uguali, NorMuon contro il riferimento entro le tolleranze,
regola del learning rate e proposta calcolate, predizioni di base scritte. Importa torch: in un job CPU o sul
portatile."""
from __future__ import annotations

import io
import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import f1_continuazione_collaudo as coll  # noqa: E402
import test_pilota1_addestramento as tpa  # noqa: E402
from limite_vl import f1_dati, f1_mix, processing, provenance  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402

FAILS: list[str] = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


def png(h, w, seed) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.random.RandomState(seed).randint(0, 256, (h, w, 3), dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def tar_add(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def dati_finti(root: Path, n: int = 160) -> Path:
    out = root / "continuazione"
    (out / "png").mkdir(parents=True)
    rows = []
    with tarfile.open(out / "png/addestramento.tar", "w") as tar:
        for i in range(n):
            orig = ("pilota1-31880", "lettere-1", "f1-proiettore-1")[i % 3]
            comp = {"pilota1-31880": "coord/quadrant", "lettere-1": "coord/pair_lr", "f1-proiettore-1": "shapes/count"}[orig]
            scene = f"s{i:04d}"
            data = png(*((64, 96), (96, 64))[i % 2], i)
            tar_add(tar, f"{scene}.png", data)
            pair = orig != "f1-proiettore-1"
            rows.append({"scena": scene, "origine": orig, "coppia": f"c{i // 2}" if pair else None,
                         "variante": "ab"[i % 2] if pair else None, "famiglia": comp.split("/")[0], "compito": comp,
                         "capacita": f1_mix.CAPACITA_DI[comp], "domanda": "In which quadrant is point L?",
                         "risposta": "first", "opzioni": [], "membro": f"{scene}.png",
                         "sha256": dati.sha256_bytes(data), "dimensioni": [96, 64] if i % 2 == 0 else [64, 96]})
    with open(out / "selezione.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    root_v = out / "valutazione/lettere-sviluppo"
    root_v.mkdir(parents=True)
    ingressi = [{"id": f"ID{i:03d}", "immagine": f"immagini/ID{i:03d}.png", "domanda": "Is point A to the left or to the right of point B?"}
                for i in range(6)]
    (root_v / "ingressi.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ingressi))
    with tarfile.open(root_v / "immagini.tar", "w") as tar:
        for i, r in enumerate(ingressi):
            tar_add(tar, r["immagine"], png(64, 64, 1000 + i))
    scenes, _ = f1_dati.scene_selezione(out / "selezione.jsonl")
    files = ["selezione.jsonl", "png/addestramento.tar", "valutazione/lettere-sviluppo/ingressi.jsonl",
             "valutazione/lettere-sviluppo/immagini.tar"]
    manifest = {"esito": "conforme", "job_id": "prova",
                "file": [{"file": f, "sha256": provenance.sha256_file(out / f)} for f in files],
                "ordine": {"seme": 0, "epoche": 1, "esempi_per_passo": 16, "sha256_flusso": f1_dati.flusso_sha256(scenes, 0, 1)}}
    (out / "manifest.json").write_text(json.dumps(manifest))
    return out


def config_a(path: Path) -> Path:
    cfg = {k: v for k, v in tpa.config().items() if k != "valuta_sviluppo_alla_fine"}
    cfg.update({"formato": "limite-vl-f1/2", "encoder": "siglip2", "epoche": 1, "esempi_per_passo": 16, "warmup_passi": 2,
                "valuta_ai_passi": [], "valutazioni_intermedie": [], "valutazioni_finali": [], "generazione_batch": 1,
                "max_nuovi_token": 4, "ottimizzatore": {"tipo": "adamw"},
                "inizializzazione": {"adapter_sha256": "0" * 64, "origine": "sostituita dal collaudo finto"}})
    path.write_text(json.dumps(cfg))
    return path


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        data = dati_finti(tmp)
        sets = tpa.fake_sets(tmp)
        cfg = config_a(tmp / "a.json")
        out = tmp / "collaudo"
        processing.LimiteVLProcessor.from_pretrained = classmethod(lambda cls, path, patch_order="rows": tpa.FakeProcessor(patch_order))
        os.environ.setdefault("SLURM_JOB_ID", "prova")
        sys.argv = ["f1_continuazione_collaudo.py", "--config", str(cfg), "--dati", str(data), "--insiemi", str(sets),
                    "--parti-da", str(tmp), "--out", str(out), "--finto"]
        code = coll.main()
        rep = json.loads((out / "collaudo.json").read_text())
        check("collaudo finto: conforme, codice d'uscita 0", rep["esito"] == "conforme" and code == 0, rep.get("errore"))
        rami = rep.get("rami", {})
        for nome in ("adamw", "normuon"):
            r = rami.get(nome, {})
            check(f"collaudo finto {nome}: controlli del ramo superati", r.get("ok") is True,
                  {k: v for k, v in r.get("controlli", {}).items() if not v})
        check("collaudo finto: stessi lotti, stessi pesi iniziali, congelati identici in tutti i run",
              rep.get("stessi_lotti") and rep.get("stessi_pesi_iniziali") and rep.get("congelati_identici_in_tutti_i_run"))
        nm = rami.get("normuon", {}).get("normuon_contro_riferimento", {})
        check("collaudo finto: NorMuon contro il riferimento entro le tolleranze, asse per colonna",
              nm.get("ok") and all(v["asse"] == "righe" for v in nm.get("per_tensore", {}).values()), nm.get("primo_scarto"))
        check("collaudo finto: regola del learning rate e proposta calcolate",
              rep.get("regola_eta", {}).get("eta_B", 0) > 0 and rep.get("proposta", {}).get("eta_proposto", 0) > 0,
              {"eta_B": rep.get("regola_eta", {}).get("eta_B"), "proposta": rep.get("proposta", {}).get("eta_proposto")})
        check("collaudo finto: predizioni di base sulle lettere scritte",
              len(dati.leggi_jsonl(out / "predizioni/lettere-sviluppo-passo-003080.jsonl")) == 6)
        lr_b = rami.get("normuon", {}).get("statistiche", {}).get("per_tensore", {})
        check("collaudo finto: learning rate effettivo e ||ΔW||/||W|| per matrice in ogni passo",
              all(len(lr_b[n]["lr"]) == coll.PASSI and all(x > 0 for x in lr_b[n]["aggiornamento_relativo"]) for n in coll.MATRICI))
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
