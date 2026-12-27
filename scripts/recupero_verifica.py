"""Verifica di ingresso con processor originale, senza costruire un modello o registrare un run."""
from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import sys
from pathlib import Path

import numpy as np
import torch

import recupero_pacchetti as W
import pilota1_addestramento as trainer
from limite_vl import (f1_dati as F, piano, pilota1_dati as D, processing, provenance as P, ricetta,
                       riferimento_c3 as R, train_utils)
from limite_vl.recupero_c3 import VARIANTI, SEME, esigi, impronta

INDICE = "9af945e6218eb2855ea2d262fa330839af72745c748f07d9c5e0ed30229b29dc"
PAC = R.ROOT / "data/recupero-c3/pacchetti-33401"
I = R.ROOT / "outputs/f1-architetture-3/iniziale/C"
SHA_I = "3fe9a1ae9ca74a28ec52511cfc73e00642f1e7cb6c06d26f6a7a5ccd7ac76e0e"
CONTRATTO = W.D.pilota.CONTRATTO


def leggi(path):
    return json.loads(path.read_text())


def ricette():
    return [R.ROOT / f"config/runs/bozza-recupero-c3-{v.lower()}.json" for v in VARIANTI]


def integrita(solo_tecnica=False):
    esigi(P.sha256_file(PAC / "indice.json") == INDICE, "indice")
    idx = leggi(PAC / "indice.json")
    for f, sha in idx["file"].items():
        if not solo_tecnica or f.startswith(("tecnico/", "chiavi/tecnico.", "bozza-")):
            esigi(P.sha256_file(PAC / f) == sha, f)
    for var, path in zip(VARIANTI, ricette()):
        esigi(P.sha256_file(path) == idx["file"][path.name], path)
        r, cfg, _ = trainer.carica_ricetta(path)
        esigi(r == W.bozza(var, r["corpus"]["percorso"], idx["corpus"][var]["manifest_sha256"]), "ricetta")
        paths = ricetta.percorsi(r)
        esigi(paths["corpus"] == PAC / var and paths["adapter_iniziale"] == R.ROOT / R.CHECKPOINT, var)
        P.refuse_existing(paths["destinazione"])
    ck = R.controlla_checkpoint(R.ROOT / R.CHECKPOINT)
    esigi(ck["ok"] and all(R.config_valutazione()[1].values()), "R")
    esigi(P.sha256_file(I / "vl_adapter.safetensors") == SHA_I, "I")
    return dict(indice=INDICE, R=ck, I=SHA_I, configurazioni=[P.sha256_file(d / "vl_config.json")
                                                            for d in (I, R.ROOT / R.CHECKPOINT)],
                destinazioni_assenti=[r["destinazione"] for r in map(ricetta.carica, ricette())])


def gruppi(opt, params, gruppi_attesi):
    eff = trainer.gruppi_effettivi(opt, params, gruppi_attesi)
    pref = ["projector", "aux_projectors.8", "aux_projectors.16"]
    mu = {f"{p}.fc{j}.weight" for p in pref for j in (1, 2)}
    adam = {f"{p}.fc{j}.bias" for p in pref for j in (1, 2)} | {"vision_token_embeds"}
    for p in pref:
        norm = "norm" if p == "projector" else "block_norm"
        adam.update(f"{p}.{norm}.{t}" for t in ("bias", "weight"))
    esigi(gruppi_attesi == {**dict.fromkeys(mu, "normuon"), **dict.fromkeys(adam, "adamw")} and
          eff["una_volta"] and not any(eff["weight_decay_per_tensore"].values()), "gruppi effettivi")
    return dict(nomi=gruppi_attesi, controlli=eff, dettagli=trainer.descrivi_gruppi(opt, params, gruppi_attesi))


def riepilogo(valori):
    return dict(totale=sum(valori), mediana=statistics.median(valori), p95=sorted(valori)[math.ceil(.95*len(valori))-1],
                massimo=max(valori))


def controlla_lotto(proc, righe, png, passo, varianti=VARIANTI, osserva=None):
    out = []
    prompts = [D.esempio(proc, png[r["scena"]], r["domanda"], None, CONTRATTO) for r in righe]
    for v in varianti:
        esempi = [D.esempio(proc, png[r["scena"]], r["domanda"], r["target"][v], CONTRATTO) for r in righe]
        batch = trainer.collate(esempi, "nuova")
        width = batch["input_ids"].size(1)
        n_tok = 0
        for j, (r, pr, e) in enumerate(zip(righe, prompts, esempi)):
            prefix = pr.input_ids.tolist()
            target = proc.tokenizer(r["target"][v], add_special_tokens=False)["input_ids"] + [processing.EOS_ID]
            esigi(prefix[-2:] == [151665, 151666] and target.count(processing.EOS_ID) == 1, "prefill/EOS")
            n = len(e)
            l = len(pr)
            pad = width-n
            labels = [processing.IGNORE]*l + target
            esigi(e.input_ids.tolist() == prefix+target and e.labels.tolist() == labels and
                  batch["input_ids"][j].tolist() == prefix+target+[processing.EOS_ID]*pad and
                  batch["labels"][j].tolist() == labels+[processing.IGNORE]*pad and
                  batch["labels"][j, 1:][l-1:n-1].tolist() == target and
                  batch["position_ids"][j].tolist() == list(range(width)), "supervisione/shift/coda")
            patches = len(pr.patches[0])
            esigi(e.grids == pr.grids and patches == processing.exact_patches(*reversed(r["dimensioni"])) and
                  np.array_equal(pr.patches[0], batch["pixel_values"][j, :patches].numpy()) and
                  int(batch["pixel_attention_mask"][j].sum()) == patches, "patch")
            out.append(dict(variante=v, passo=passo, id=r["scena"], lunghezza=n, prefisso=l, token=len(target),
                            patch=patches, padding=pad, padding_patch=batch["pixel_values"].size(1)-patches,
                            oltre_1024=n > 1024, larghezza=width, sha_prefisso=impronta(prefix)))
            if getattr(proc,"memory",False):
                esigi(pr.memory_start==e.memory_start and batch["memory_layout"][j].tolist()==
                      [pr.memory_start,n,0],"associazione Memoria")
                out[-1]["confine_memoria"] = pr.memory_start
            if varianti and varianti[0]=="compatta":
                out[-1]["sha_patch"] = hashlib.sha256(pr.patches[0]).hexdigest()
            n_tok += len(target)
            if osserva:
                osserva(r, v, prefix, target, out[-1])
        esigi(train_utils.token_supervisionati(batch["labels"]) == n_tok, "denominatore")
    return out


def misure(rows):
    out = {}
    for v in VARIANTI:
        rs = [r for r in rows if r["variante"] == v]
        s = {k: riepilogo([r[k] for r in rs]) for k in ("lunghezza", "token", "prefisso", "patch",
                                                       "padding", "padding_patch")}
        s["densita"] = s["token"]["totale"]/s["lunghezza"]["totale"]
        s["oltre_1024"] = sum(r["oltre_1024"] for r in rs)
        s["lotti_lunghi"] = sorted({(r["larghezza"], r["passo"]) for r in rs}, reverse=True)[:5]
        out[v] = s
    return out


def verifica_bozze(out):
    """Solo il ramo di ricetta --verifica. Nessun dispatcher o ingresso di training."""
    job = os.environ["SLURM_JOB_ID"]
    for v, path in zip(VARIANTI, ricette(), strict=True):
        run = ricetta.percorsi(ricetta.carica(path))["destinazione"]
        P.refuse_existing(run)
        print("Verifica CPU", path, "in", out / v)
        esigi(trainer.verifica_ricetta(path, job, out / v) == 0, f"preparazione {v}")
        P.refuse_existing(run)
    return job


def main(out):
    from safetensors.torch import load_file

    W.D.pilota.nel_job("controlli")
    esigi(not os.environ.get("SLURM_JOB_GPUS") and not torch.cuda.is_initialized(), "solo CPU")
    out.mkdir(parents=True)
    prima = integrita()
    job = verifica_bozze(out)
    piano_bytes = []
    per_id = {}
    for v, path in zip(VARIANTI, ricette(), strict=True):
        ric, cfg, sha = trainer.carica_ricetta(path)
        root = out / v
        rep = leggi(root / f"verifica-{job}.json")
        esigi(rep["esito"] == "conforme" and not rep["cuda_inizializzata"] and
              rep["ricetta"]["sha256"] == sha and rep["codice"]["commit"] == P.code_identity()["commit"],
              f"verifica {v}")
        corpus = PAC / v
        scene, _ = F.scene_selezione(corpus / "selezione.jsonl")
        pn = piano.costruisci(scene, SEME, 1, 8)
        raw = (root / "piano.tsv").read_bytes()
        esigi(raw == pn.tsv().encode() and len(pn.lotti) == 256, "piano")
        piano_bytes.append(raw)
        for r in scene:
            target = r.pop("risposta")
            record = per_id.setdefault(r["scena"], dict(r, target={}))
            esigi({k: record[k] for k in r} == r, "selezioni diverse oltre al target")
            record["target"][v] = target
    esigi(len(set(piano_bytes)) == 1, "piani diversi")
    png = D.carica_png(corpus / "png/addestramento.tar", scene)
    params = [(n, torch.nn.Parameter(p)) for n, p in load_file(str(R.ROOT/R.CHECKPOINT/"vl_adapter.safetensors")).items()]
    opt, _, groups = trainer.costruisci_ottimizzatore(cfg, params, 256, "cpu")
    eff = gruppi(opt, params, groups)
    proc = W.D.pilota.processore_cpu()
    risultati = []
    for passo, nomi in enumerate(pn.lotti):
        risultati.extend(controlla_lotto(proc, [per_id[n] for n in nomi], png, passo))
        if passo % 32 == 0:
            print("passo del piano controllato", passo)
    cal = W.leggi(PAC / "tecnico/lotti.jsonl")
    esigi(len(cal) == 16 and not {r["sha256"] for r in cal} & {r["sha256"] for r in scene}, "calibrazione")
    tecnici = []
    for j in (0, 8):
        batch = cal[j:j+8]
        immagini = {r["scena"]: (PAC / "tecnico" / (r["sha256"]+".png")).read_bytes() for r in batch}
        tecnici.extend(controlla_lotto(proc, batch, immagini, j//8))
    W.scrivi(out / "per_id.jsonl", risultati)
    W.scrivi(out / "tecnici.jsonl", tecnici)
    esigi(integrita() == prima and not torch.cuda.is_initialized(), "integrità CPU")
    P.write_new_json(out / "cpu.json", dict(**prima, verifica_cpu=job, piano=pn.identita(), gruppi=eff,
                                            misure=misure(risultati), tecnici=misure(tecnici), codice=P.code_identity()))
    print("Conforme", misure(risultati))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
