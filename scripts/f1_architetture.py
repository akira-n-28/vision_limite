#!/usr/bin/env python3
"""Sei architetture F1 per passare le informazioni visive da SigLIP2 SO400M NaFlex a Limite-1B Violetto
(docs/SCHEDA_PILOTA_1.md §18; incarico di Davide del 2026-12-03): pesi iniziali e config.

Varianti (config/runs/f1-architetture-1-<X>.json, formato limite-vl-f1/4; blocchi indicizzati da zero):
- A: principale 24 da solo;
- B: principale 24 con gli ausiliari 8 e 16 sommati all'ingresso;
- C: principale 24 all'ingresso, ausiliario 8 dopo il blocco 0 del decoder e 16 dopo il blocco 1;
- D: principale 26 da solo;
- E: principale 26 con gli ausiliari 8, 16 e 24 sommati all'ingresso;
- F: principale 26 all'ingresso, ausiliari 8, 16 e 24 dopo i blocchi 0, 1 e 2 del decoder.
SigLIP2 e Violetto congelati (MUDD e xSA nativi). Principale: proiettore 4608 → 2560 → 1280 coi pesi iniziali del job
32045 (5a0d619a…, proiettore e delimitatori); il 24 riceve post_layernorm(hidden_states[25]), il 26 last_hidden_state.
Ausiliari: uscita del blocco (hidden_states[k + 1]), LayerNorm per patch senza parametri, 2×2, MLP 4608 → 1280 → 1280
con GELU, prima matrice e primo bias casuali, seconda matrice e bias d'uscita a zero, somma sulle sole posizioni
immagine (limite_vl.modeling, VLConfig.vision_aux). Ricetta del 31992: NorMuon sulle matrici, AdamW su bias e
delimitatori; mix data/f1/mm-1, 57.676 esposizioni in 3.605 passi, ordine congelato.

`inizializza --ricetta R --base DIR32045 --out DIR` (CPU): sei cartelle DIR/<X> in sola lettura.
- A e D: vl_adapter.safetensors copiato byte per byte dal 32045 (sha256 BASE_SHA256), vl_config col proprio blocco;
  si registra anche se save_adapter avrebbe scritto gli stessi byte.
- Rami: per il blocco k, prima matrice e primo bias U(±1/√4608) (la distribuzione di nn.Linear) da un generatore CPU
  dedicato col seme seme_ausiliario(k); seconda matrice e bias a zero. Lo stesso ramo k è identico in tutte le
  varianti che lo hanno, quindi B e C (come E e F) hanno gli stessi byte; cambia solo vl_config (inserimenti).
- Modello reale su CPU (modello_reale): stato salvato con save_adapter e riletto con load_adapter stretto.
Record in DIR.json: sha256 dei pesi e di vl_config per variante, impronte, semi, controlli.

`configura --ricetta R --record DIR.json --out config/runs` (Mac): le sei config dalla ricetta
(config/runs/f1-mm-1-collaudo.json), coi rami, il blocco, i tensori di NorMuon e lo sha256 dei pesi iniziali.

Esce con 1 se un controllo fallisce. Solo in un job SLURM, salvo `configura`; le funzioni, con modelli piccoli, si
provano su CPU in tests/test_f1_architetture.py. Il collaudo GPU breve delle due serie (`collaudo`, job 32110 e 32113)
e i launcher slurm/f1_architetture_*.sbatch sono ritirati: si leggono alla revisione 3a7b6b1, per esempio con
`git show 3a7b6b1:scripts/f1_architetture.py`.

Ricetta del 2026-12-04 (serie f1-architetture-2, scheda §19; decisione di Davide): LayerNorm per patch prima del 2×2
con γ e β appresi nel proiettore principale di tutte e sei le varianti e in ciascun ramo ausiliario (projector_input_norm
"layernorm-affine", 1.152 elementi per vettore, γ = 1 e β = 0 all'inizio, AdamW con weight decay zero); SigLIP2, con la
sua post_layernorm, e Violetto congelati. La serie f1-architetture-1, il collaudo 32110 e i suoi checkpoint restano
come sono e si rileggono col codice nuovo.
- `estendi --configs config/runs --precedenti outputs/f1-architetture-1/iniziale --out DIR` (CPU): per variante i
  tensori del 32108, verificati con lo sha256 delle config della serie 1, più γ e β (estendi_stato); vl_config con
  la sola norm cambiata; A = D, B = C, E = F byte per byte. Record in DIR.json.
- `configura --serie f1-architetture-2 --ricetta R --record DIR.json --out config/runs` (Mac): le sei config della
  serie 2, uguali a quelle della serie 1 salvo projector_input_norm e pesi iniziali.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from limite_vl import provenance  # noqa: E402

NOME = "f1-architetture-1"
NOME_LN = "f1-architetture-2"  # ricetta del 2026-12-04: LayerNorm per patch con γ e β appresi (scheda §19)
NORM_SERIE = {NOME: "layernorm", NOME_LN: "layernorm-affine"}
ELEMENTI_NORM = 1152  # elementi di γ e di β: canali di SigLIP2 SO400M (hidden_size)
# variante -> (blocco del principale, rami ausiliari (blocco, inserimento))
VARIANTI = {
    "A": (24, ()),
    "B": (24, ((8, "ingresso"), (16, "ingresso"))),
    "C": (24, ((8, 0), (16, 1))),
    "D": (26, ()),
    "E": (26, ((8, "ingresso"), (16, "ingresso"), (24, "ingresso"))),
    "F": (26, ((8, 0), (16, 1), (24, 2))),
}
RIFERIMENTO = {"A": "A", "B": "A", "C": "A", "D": "D", "E": "D", "F": "D"}
GEMELLE = (("A", "D"), ("B", "C"), ("E", "F"))  # stessi byte dei pesi iniziali
BASE_SHA256 = "5a0d619a18d2ea95b2a6751a53bdfe07b0c218f0f74ee7a09870088eb2d145d9"  # job 32045
SEME_AUSILIARI = 20261203
PROIETTORE_NASCOSTO = 2560
AUSILIARIO_NASCOSTO = 1280
PASSI = 3605
PASSI_COLLAUDO = 12
SITI_MUDD = {24: (0, 12, 24), 47: (0, 23, 47)}
SIGMA_PERTURBAZIONE = 0.02
SIGMA_CACHE = 0.1  # residui ben diversi da zero nel controllo della cache
SEME_PERTURBAZIONE = 7
TOLLERANZA_CACHE = 1.0  # |Δ logit| massima (logit dopo il softcap, 0..23; in bf16 l'ulp vale 0,125 sopra 16) fra cache e
# forward completo; si registra anche la stessa misura senza residui (termine di confronto numerico)
NUOVI_TOKEN_CACHE = 8
NUOVE = ("grafici", "formule", "pagine")
DOMANDA_TESTO = "What is 2 + 3?"


def rami_json(x: str) -> list[dict]:
    return [{"blocco_vit": b, "inserimento": d} for b, d in VARIANTI[x][1]]


def seme_ausiliario(blocco: int) -> int:
    return SEME_AUSILIARI * 100 + blocco


def nome_config(x: str, serie: str = NOME) -> str:
    return f"{serie}-{x}.json"


# ---------------------------------------------------------------- config e pesi iniziali

def config_variante(ricetta: dict, x: str, sha: str, origine: str, serie: str = NOME) -> dict:
    """Config limite-vl-f1/4 della variante dalla ricetta (formato F1/3): norm della serie, blocco, rami, NorMuon su
    tutte le matrici dell'adapter, pesi iniziali."""
    import pilota1_addestramento as trainer

    cfg = copy.deepcopy(ricetta)
    cfg["formato"] = trainer.FORMATO_F1_4
    cfg["projector_input_norm"] = NORM_SERIE[serie]
    cfg["vision_feature_block"] = VARIANTI[x][0]
    cfg["rami_ausiliari"] = rami_json(x)
    if cfg["ottimizzatore"]["tipo"] != "normuon":
        raise ValueError("la ricetta deve usare NorMuon (job 31992)")
    cfg["ottimizzatore"]["normuon"]["tensori"] = trainer.matrici_adapter(cfg["rami_ausiliari"])
    cfg["inizializzazione"] = {"adapter_sha256": sha, "origine": origine}
    return trainer.valida_config(cfg)


def pesi_ausiliario(blocco: int, ingresso: int, nascosto: int, uscita: int) -> dict:
    """Tensori float32 del ramo del blocco: fc1 U(±1/√ingresso) (peso, poi bias) dal generatore CPU col seme
    seme_ausiliario(blocco); fc2 a zero."""
    import torch

    g = torch.Generator(device="cpu").manual_seed(seme_ausiliario(blocco))
    bound = 1.0 / math.sqrt(ingresso)
    w1 = torch.empty(nascosto, ingresso, dtype=torch.float32).uniform_(-bound, bound, generator=g)
    b1 = torch.empty(nascosto, dtype=torch.float32).uniform_(-bound, bound, generator=g)
    return {"fc1.weight": w1, "fc1.bias": b1, "fc2.weight": torch.zeros(uscita, nascosto, dtype=torch.float32),
            "fc2.bias": torch.zeros(uscita, dtype=torch.float32)}


def nomi_norm(x: str) -> list[str]:
    """γ e β (norm.weight, norm.bias) della LayerNorm appresa del principale e dei rami della variante (serie 2)."""
    out = ["projector.norm.weight", "projector.norm.bias"]
    for b, _ in VARIANTI[x][1]:
        out += [f"aux_projectors.{b}.norm.weight", f"aux_projectors.{b}.norm.bias"]
    return out


def estendi_stato(state: dict, nomi: list[str], dim: int) -> dict:
    """Stato dell'adapter con la norm senza parametri -> lo stesso con γ = 1 (norm.weight) e β = 0 (norm.bias) in
    float32, `dim` elementi per nome; gli altri tensori restano gli stessi oggetti. ValueError se un nome c'è già o non
    è γ o β di una norm."""
    import torch

    gia = sorted(set(nomi) & set(state))
    if gia:
        raise ValueError(f"tensori della norm appresa già presenti: {gia}")
    out = dict(state)
    for n in nomi:
        if n.endswith(".norm.weight"):
            out[n] = torch.ones(dim, dtype=torch.float32)
        elif n.endswith(".norm.bias"):
            out[n] = torch.zeros(dim, dtype=torch.float32)
        else:
            raise ValueError(f"{n}: non è γ o β di una norm")
    return out


def costruisci(cfg: dict, lm, vision, device, adapter: Path | None = None, controlla_blocco: bool = True,
               percorsi: tuple[str, str] = ("-", "-")):
    """Modello della variante su encoder e decoder già caricati (condivisi), col seme della config come
    modello_reale; con adapter, load_adapter."""
    import torch

    import pilota1_addestramento as trainer
    from limite_vl.modeling import LimiteVLForConditionalGeneration

    torch.manual_seed(cfg["seme"])
    model = LimiteVLForConditionalGeneration(trainer.vl_config(cfg, *percorsi), lm, vision).to(device)
    trainer.controlla_modello(cfg, model)
    if adapter is not None:
        model.load_adapter(str(adapter), check_block=controlla_blocco)
    return model


def cmd_inizializza(args) -> int:
    import torch
    from safetensors.torch import load_file

    import f1_livello as FL
    import pilota1_addestramento as trainer
    from limite_vl.modeling import ADAPTER_CONFIG, ADAPTER_WEIGHTS

    t0 = time.time()
    record = args.out.parent / f"{args.out.name}.json"
    provenance.refuse_existing(args.out, record)
    ricetta = trainer.carica_config(args.ricetta)
    base_path = args.base / ADAPTER_WEIGHTS
    base_sha = provenance.sha256_file(base_path)
    if base_sha != BASE_SHA256:
        raise ValueError(f"{base_path}: sha256 {base_sha[:16]}, atteso {BASE_SHA256[:16]} (job 32045)")
    base = load_file(str(base_path))
    base_vl = json.loads((args.base / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    cfgs = {x: config_variante(ricetta, x, "0" * 64, "provvisoria") for x in VARIANTI}
    model0, _, info = trainer.modello_reale(cfgs["A"], torch.device("cpu"))
    lm, vision = model0.language_model, model0.vision
    model0.remove_hooks()
    del model0
    percorsi = (info["violetto"], info["snapshot_encoder"])
    ingresso = int(vision.config.hidden_size) * 4
    uscita = int(lm.config.hidden_size)
    aux = {b: pesi_ausiliario(b, ingresso, AUSILIARIO_NASCOSTO, uscita) for b in (8, 16, 24)}
    voluti, sha, sha_vl, vl, riscritti = {}, {}, {}, {}, {}
    for x, cfg in cfgs.items():
        m = costruisci(cfg, lm, vision, "cpu", percorsi=percorsi)
        state = dict(base)
        for b, _ in m.aux:
            state.update({f"aux_projectors.{b}.{k}": v for k, v in aux[b].items()})
        if set(state) != set(m.adapter_state_dict()):
            raise RuntimeError(f"{x}: tensori {sorted(state)} invece di {sorted(m.adapter_state_dict())}")
        with torch.no_grad():
            m.projector.load_state_dict({k[len("projector."):]: v for k, v in state.items() if k.startswith("projector.")})
            m.vision_token_embeds.copy_(state["vision_token_embeds"])
            if m.aux_projectors is not None:
                m.aux_projectors.load_state_dict({k[len("aux_projectors."):]: v for k, v in state.items()
                                                  if k.startswith("aux_projectors.")})
        m.save_adapter(str(args.out / x))
        m.remove_hooks()
        if not m.aux:  # A e D: gli stessi byte del 32045
            riscritti[x] = provenance.sha256_file(args.out / x / ADAPTER_WEIGHTS) == BASE_SHA256
            shutil.copyfile(base_path, args.out / x / ADAPTER_WEIGHTS)
        voluti[x] = state
        sha[x] = provenance.sha256_file(args.out / x / ADAPTER_WEIGHTS)
        sha_vl[x] = provenance.sha256_file(args.out / x / ADAPTER_CONFIG)
        vl[x] = json.loads((args.out / x / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    # rilettura con load_adapter stretto, in un modello nuovo per variante
    riletti, verifiche = {}, {}
    for x, cfg in cfgs.items():
        m = costruisci(cfg, lm, vision, "cpu", adapter=args.out / x, percorsi=percorsi)
        riletti[x] = FL.adapter_uguali(FL.adapter_cpu(m), voluti[x])
        m.remove_hooks()
        verifiche[x] = trainer.verifica_inizializzazione(config_variante(ricetta, x, sha[x], "verifica"), args.out / x)
    files = {x: load_file(str(args.out / x / ADAPTER_WEIGHTS)) for x in VARIANTI}
    again = {b: pesi_ausiliario(b, ingresso, AUSILIARIO_NASCOSTO, uscita) for b in aux}
    bound = 1.0 / math.sqrt(ingresso)
    bound32 = float(torch.tensor(bound, dtype=torch.float32))  # uniform_ in float32 arriva al limite arrotondato
    for x in VARIANTI:
        for f in (args.out / x / ADAPTER_WEIGHTS, args.out / x / ADAPTER_CONFIG):
            os.chmod(f, 0o444)
    controlli = {
        "base_32045_con_lo_sha256_atteso": base_sha == BASE_SHA256,
        "A_e_D_stessi_byte_del_32045": sha["A"] == sha["D"] == BASE_SHA256,
        "B_e_C_stessi_byte": sha["B"] == sha["C"],
        "E_e_F_stessi_byte": sha["E"] == sha["F"],
        "riletti_uguali_allo_stato_voluto": all(riletti.values()),
        "principale_e_delimitatori_del_32045_in_tutte": all(
            all(torch.equal(files[x][k], base[k]) for k in base) for x in VARIANTI),
        "ramo_identico_in_tutte_le_varianti": all(
            torch.equal(files[x][f"aux_projectors.{b}.{k}"], aux[b][k]) for x in VARIANTI for b, _ in VARIANTI[x][1]
            for k in aux[b]),
        "seconda_matrice_e_bias_a_zero": all(
            not files[x][f"aux_projectors.{b}.fc2.{k}"].any() for x in VARIANTI for b, _ in VARIANTI[x][1]
            for k in ("weight", "bias")),
        "prima_matrice_e_bias_entro_il_limite_e_non_nulli": all(
            float(aux[b][k].abs().max()) <= bound32 and bool(aux[b][k].any()) for b in aux for k in ("fc1.weight", "fc1.bias")),
        "rami_riproducibili_dal_seme": all(torch.equal(aux[b][k], again[b][k]) for b in aux for k in aux[b]),
        "rami_diversi_fra_blocchi": not torch.equal(aux[8]["fc1.weight"], aux[16]["fc1.weight"])
                                   and not torch.equal(aux[16]["fc1.weight"], aux[24]["fc1.weight"]),
        "vl_config_coerenti": all(
            vl[x].get("vision_feature_block") == VARIANTI[x][0] and (vl[x].get("vision_aux") or []) == rami_json(x)
            and vl[x].get("aux_hidden") == AUSILIARIO_NASCOSTO and vl[x].get("projector_hidden") == PROIETTORE_NASCOSTO
            and vl[x].get("projector_input_norm") == ricetta["projector_input_norm"]
            and vl[x].get("vision_precision") == ricetta["vision_precision"] for x in VARIANTI),
        "verifica_inizializzazione_del_trainer": all(v["adapter_sha256"] == sha[x] for x, v in verifiche.items()),
    }
    res = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT),
           "versioni": {"torch": torch.__version__},
           "ricetta": {"file": str(args.ricetta), "sha256": provenance.sha256_file(args.ricetta)},
           "base": {"cartella": str(args.base), "adapter_sha256": base_sha, "vl_config": base_vl}, "modello": info,
           "varianti": {x: {"principale": VARIANTI[x][0], "rami_ausiliari": rami_json(x), "cartella": str(args.out / x),
                            "adapter_sha256": sha[x], "vl_config_sha256": sha_vl[x], "vl_config": vl[x],
                            "impronta_tensori": verifiche[x]["impronta_tensori"],
                            "parametri": sum(v.numel() for v in voluti[x].values())} for x in VARIANTI},
           "rami": {str(b): {"seme": seme_ausiliario(b), "limite": bound, "limite_float32": bound32,
                             "massimo_fc1_weight": float(aux[b]["fc1.weight"].abs().max()),
                             "massimo_fc1_bias": float(aux[b]["fc1.bias"].abs().max()), "ingresso": ingresso,
                             "nascosto": AUSILIARIO_NASCOSTO, "uscita": uscita,
                             "regola": "fc1.weight poi fc1.bias, uniform_(-1/√ingresso, 1/√ingresso) dal generatore CPU "
                                       "col seme; fc2.weight e fc2.bias a zero",
                             "norma_fc1_weight": float(aux[b]["fc1.weight"].norm()),
                             "norma_fc1_bias": float(aux[b]["fc1.bias"].norm())} for b in aux},
           "save_adapter_avrebbe_scritto_gli_stessi_byte_del_32045": riscritti,
           "controlli": controlli, "durata_s": round(time.time() - t0, 1)}
    res["esito"] = "conforme" if all(controlli.values()) else "non conforme"
    provenance.write_new_json(record, res)
    print(json.dumps({"sha256": sha, "controlli": controlli}, ensure_ascii=False, indent=1))
    print(f"ESITO: {res['esito']} ({res['durata_s']} s) -> {args.out}", flush=True)
    return 0 if res["esito"] == "conforme" else 1


def cmd_estendi(args) -> int:
    """Pesi iniziali della serie 2 (f1-architetture-2) da quelli della serie 1 (job 32108): stessi tensori, più γ = 1
    e β = 0 per il principale e ogni ramo; vl_config della serie 1 con projector_input_norm "layernorm-affine"."""
    import torch
    from safetensors.torch import load_file, save_file

    import f1_livello as FL
    import pilota1_addestramento as trainer
    from limite_vl.modeling import ADAPTER_CONFIG, ADAPTER_WEIGHTS, MERGE

    t0 = time.time()
    record = args.out.parent / f"{args.out.name}.json"
    provenance.refuse_existing(args.out, record)
    files_prec = {x: args.configs / nome_config(x, NOME) for x in VARIANTI}
    cfgs_prec = {x: trainer.carica_config(f) for x, f in files_prec.items()}
    rec_prec_path = args.precedenti.parent / f"{args.precedenti.name}.json"
    rec_prec = json.loads(rec_prec_path.read_text(encoding="utf-8"))
    ver_prec = {x: trainer.verifica_inizializzazione(cfgs_prec[x], args.precedenti / x) for x in VARIANTI}
    vecchi, voluti, sha, sha_vl, vl, vl_prec, verifiche, dims = {}, {}, {}, {}, {}, {}, {}, {}
    for x in VARIANTI:
        vecchi[x] = load_file(str(args.precedenti / x / ADAPTER_WEIGHTS))
        dims[x] = int(vecchi[x]["projector.fc1.weight"].shape[1]) // (MERGE * MERGE)
        voluti[x] = estendi_stato(vecchi[x], nomi_norm(x), dims[x])
        (args.out / x).mkdir(parents=True)
        # come save_adapter: tensori contigui su CPU, vl_config con indent=1 e a capo finale
        save_file({k: v.contiguous().cpu() for k, v in voluti[x].items()}, str(args.out / x / ADAPTER_WEIGHTS))
        vl_prec[x] = json.loads((args.precedenti / x / ADAPTER_CONFIG).read_text(encoding="utf-8"))
        vl[x] = {**vl_prec[x], "projector_input_norm": NORM_SERIE[NOME_LN]}
        (args.out / x / ADAPTER_CONFIG).write_text(json.dumps(vl[x], indent=1) + "\n")
        sha[x] = provenance.sha256_file(args.out / x / ADAPTER_WEIGHTS)
        sha_vl[x] = provenance.sha256_file(args.out / x / ADAPTER_CONFIG)
        cfg_x = trainer.valida_config({**cfgs_prec[x], "projector_input_norm": NORM_SERIE[NOME_LN],
                                       "inizializzazione": {"adapter_sha256": sha[x], "origine": "verifica"}})
        verifiche[x] = trainer.verifica_inizializzazione(cfg_x, args.out / x)
    riletti = {x: load_file(str(args.out / x / ADAPTER_WEIGHTS)) for x in VARIANTI}
    for x in VARIANTI:
        for f in (args.out / x / ADAPTER_WEIGHTS, args.out / x / ADAPTER_CONFIG):
            os.chmod(f, 0o444)
    norm_ok = all(
        tuple(riletti[x][n].shape) == (dims[x],) and riletti[x][n].dtype == torch.float32
        and bool((riletti[x][n] == (1.0 if n.endswith(".weight") else 0.0)).all())
        and not bool(torch.signbit(riletti[x][n]).any()) for x in VARIANTI for n in nomi_norm(x))
    controlli = {
        "precedenti_conformi_e_con_lo_sha256_delle_config": rec_prec.get("esito") == "conforme" and all(
            ver_prec[x]["adapter_sha256"] == rec_prec["varianti"][x]["adapter_sha256"]
            == cfgs_prec[x]["inizializzazione"]["adapter_sha256"] for x in VARIANTI),
        "tensori_precedenti_copiati_uguali": all(
            all(FL.uguali(riletti[x][k], vecchi[x][k]) for k in vecchi[x]) for x in VARIANTI),
        "tensori_nuovi_solo_gamma_e_beta": all(
            sorted(set(riletti[x]) - set(vecchi[x])) == sorted(nomi_norm(x)) and set(vecchi[x]) <= set(riletti[x])
            for x in VARIANTI),
        "gamma_uno_e_beta_zero_float32_da_1152": norm_ok and set(dims.values()) == {ELEMENTI_NORM},
        "riletti_uguali_allo_stato_voluto": all(FL.adapter_uguali(riletti[x], voluti[x]) for x in VARIANTI),
        "gemelle_stessi_byte": all(sha[a] == sha[b] for a, b in GEMELLE),
        "vl_config_diversi_solo_nella_norm": all(
            FL.chiavi_diverse({"prima": vl_prec[x], "dopo": vl[x]}) == ["projector_input_norm"]
            and vl_prec[x]["projector_input_norm"] == NORM_SERIE[NOME] for x in VARIANTI),
        "verifica_inizializzazione_del_trainer": all(v["adapter_sha256"] == sha[x] for x, v in verifiche.items()),
    }
    res = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT), "serie": NOME_LN,
           "versioni": {"torch": torch.__version__},
           "precedente": {"serie": NOME, "cartella": str(args.precedenti), "record": str(rec_prec_path),
                          "record_sha256": provenance.sha256_file(rec_prec_path), "job": rec_prec.get("job_id"),
                          "config": {x: {"file": str(f), "sha256": provenance.sha256_file(f)} for x, f in files_prec.items()}},
           "regola": "tensori della serie 1 copiati; per il principale e ogni ramo norm.weight = 1 e norm.bias = 0, "
                     "float32, un elemento per canale dell'encoder; vl_config della serie 1 con projector_input_norm "
                     "layernorm-affine",
           "varianti": {x: {"principale": VARIANTI[x][0], "rami_ausiliari": rami_json(x), "cartella": str(args.out / x),
                            "adapter_sha256": sha[x], "vl_config_sha256": sha_vl[x], "vl_config": vl[x],
                            "precedente_sha256": ver_prec[x]["adapter_sha256"], "norm_apprese": nomi_norm(x),
                            "elementi_per_vettore": dims[x], "impronta_tensori": verifiche[x]["impronta_tensori"],
                            "parametri": sum(v.numel() for v in voluti[x].values()),
                            "parametri_norm": sum(voluti[x][n].numel() for n in nomi_norm(x))} for x in VARIANTI},
           "controlli": controlli, "durata_s": round(time.time() - t0, 1)}
    res["esito"] = "conforme" if all(controlli.values()) else "non conforme"
    provenance.write_new_json(record, res)
    print(json.dumps({"sha256": sha, "controlli": controlli}, ensure_ascii=False, indent=1))
    print(f"ESITO: {res['esito']} ({res['durata_s']} s) -> {args.out}", flush=True)
    return 0 if res["esito"] == "conforme" else 1


def origine_ln(x: str, record: dict) -> str:
    """Origine dei pesi iniziali della serie 2, per inizializzazione.origine."""
    v = record["varianti"][x]
    commit = (record.get("codice") or {}).get("commit", "")[:7]
    rami = ", ".join(str(b) for b, _ in VARIANTI[x][1])
    gemella = next(a if b == x else b for a, b in GEMELLE if x in (a, b))
    return (f"outputs/{NOME_LN}/iniziale/{x} (job {record.get('job_id')}, commit {commit}, sola lettura): tensori dei "
            f"pesi iniziali outputs/{NOME}/iniziale/{x} (job {record['precedente']['job']}, "
            f"{v['precedente_sha256'][:8]}…) copiati uguali, più γ = 1 e β = 0 (float32, {v['elementi_per_vettore']} "
            f"elementi) della LayerNorm appresa del principale" + (f" e dei rami {rami}" if rami else "")
            + f"; stessi byte di {gemella}")


def origine(x: str, record: dict) -> str:
    v = record["varianti"][x]
    job = record.get("job_id")
    commit = (record.get("codice") or {}).get("commit", "")[:7]
    testa = (f"outputs/{NOME}/iniziale/{x} (job {job}, commit {commit}, sola lettura): principale e delimitatori uguali "
             f"byte per byte ai pesi del job 32045 ({BASE_SHA256[:8]}…: proiettore col seme 0 come nel 31988, "
             "delimitatori N(0, σ²) col seme 1)")
    if not VARIANTI[x][1]:
        return testa + f"; stesso file del 32045; vl_config col blocco {VARIANTI[x][0]} e senza rami"
    rami = ", ".join(str(b) for b, _ in VARIANTI[x][1])
    semi = ", ".join(str(seme_ausiliario(b)) for b, _ in VARIANTI[x][1])
    gemella = next(a if b == x else b for a, b in GEMELLE if x in (a, b))
    return (testa + f"; ausiliari {rami}: prima matrice e primo bias U(±1/√4608) dal generatore CPU coi semi {semi}, "
            f"seconda matrice e bias d'uscita a zero; stessi byte di {gemella}, vl_config coi propri inserimenti")


def cmd_configura(args) -> int:
    import f1_livello as FL
    import pilota1_addestramento as trainer

    serie = getattr(args, "serie", NOME)
    ricetta = trainer.carica_config(args.ricetta)
    record = json.loads(args.record.read_text(encoding="utf-8"))
    if record.get("esito") != "conforme":
        raise ValueError(f"{args.record}: esito {record.get('esito')!r}")
    if record.get("serie", NOME) != serie:
        raise ValueError(f"{args.record}: record della serie {record.get('serie', NOME)!r}, richiesta {serie!r}")
    paths = {x: args.out / nome_config(x, serie) for x in VARIANTI}
    provenance.refuse_existing(*paths.values())
    cfgs = {}
    for x in VARIANTI:
        sha = record["varianti"][x]["adapter_sha256"]
        cfgs[x] = config_variante(ricetta, x, sha, origine_ln(x, record) if serie == NOME_LN else origine(x, record), serie)
        if serie == NOME_LN:  # stesse config della serie 1 salvo la norm e i pesi iniziali
            prec = trainer.carica_config(args.out / nome_config(x, NOME))
            diverse = FL.chiavi_diverse({"prima": prec, "dopo": cfgs[x]})
            if diverse != ["inizializzazione", "projector_input_norm"]:
                raise ValueError(f"{x}: la config nuova differisce dalla serie 1 in {diverse}")
            if record["varianti"][x]["precedente_sha256"] != prec["inizializzazione"]["adapter_sha256"]:
                raise ValueError(f"{x}: pesi iniziali estesi da {record['varianti'][x]['precedente_sha256'][:16]}, "
                                 f"la serie 1 usa {prec['inizializzazione']['adapter_sha256'][:16]}")
    for x, path in paths.items():
        path.write_text(json.dumps(cfgs[x], indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{path}: sha256 {provenance.sha256_file(path)}")
    return 0


# ---------------------------------------------------------------- catture e confronti (provati su CPU)

def imposta_modo(model, modo: str) -> None:
    if modo == "train":
        model.train()
        model.vision.eval()
    elif modo == "eval":
        model.eval()
    else:
        raise ValueError(modo)


def cattura(model, batch: dict, modo: str = "eval") -> dict:
    """Un forward senza gradiente con le catture su CPU: ingressi dell'encoder per gruppo, blocchi del ViT eseguiti,
    uscite dei blocchi dei rami e del principale, ingresso e uscita del proiettore e dei rami, embedding, per ogni
    blocco del decoder ingresso, uscita grezza (prima degli hook del modello) e uscita (dopo la reiniezione), tap
    ricevuti dal MUDD per sito, stati finali, logit (float32) e loss."""
    import torch

    from limite_vl.processing import IMAGE_PAD_ID

    imposta_modo(model, modo)
    dec = model.language_model.model
    vit = model.vision.encoder.layers
    blocchi_vit = sorted({b for b, _ in model.aux} | {model.vision_blocks - 1 if model.feature_block() is None
                                                      else model.feature_block()})
    cat: dict = {"ingressi": [], "blocchi_vit": [], "uscite_vit": {b: [] for b in blocchi_vit}, "proiettore_in": [],
                 "proiettore_out": [], "aux_in": {b: [] for b, _ in model.aux}, "aux_out": {b: [] for b, _ in model.aux},
                 "dec_in": {}, "dec_raw": {}, "dec_post": {}, "mudd": {}}

    def cpu(t):
        return t.detach().cpu().clone()

    hooks = [model.vision.register_forward_pre_hook(
        lambda m, a, k: cat["ingressi"].append({n: cpu(v) for n, v in k.items() if torch.is_tensor(v)}), with_kwargs=True)]
    for i, layer in enumerate(vit):
        def su_vit(m, a, o, i=i):
            cat["blocchi_vit"].append(i)
            if i in cat["uscite_vit"]:
                cat["uscite_vit"][i].append(cpu(o[0] if isinstance(o, tuple) else o))
        hooks.append(layer.register_forward_hook(su_vit))
    def su_proiettore(m, a, o):  # None: l'uscita resta quella del modulo
        cat["proiettore_in"].append(cpu(a[0]))
        cat["proiettore_out"].append(cpu(o))

    hooks.append(model.projector.register_forward_hook(su_proiettore))
    for b, _ in model.aux:
        def su_ramo(m, a, o, b=b):
            cat["aux_in"][b].append(cpu(a[0]))
            cat["aux_out"][b].append(cpu(o))
        hooks.append(model.aux_projectors[str(b)].register_forward_hook(su_ramo))
    hooks.append(model.language_model.get_input_embeddings().register_forward_hook(
        lambda m, a, o: cat.__setitem__("emb", cpu(o))))
    for i, layer in enumerate(dec.layers):
        hooks.append(layer.register_forward_pre_hook(lambda m, a, i=i: cat["dec_in"].__setitem__(i, cpu(a[0]))))
        hooks.append(layer.register_forward_hook(lambda m, a, o, i=i: cat["dec_raw"].__setitem__(i, cpu(o[0])),
                                                 prepend=True))
        hooks.append(layer.register_forward_hook(lambda m, a, o, i=i: cat["dec_post"].__setitem__(i, cpu(o[0]))))
    mudd = dec.mudd
    saved = {k: mudd.__dict__[k] for k in ("forward", "forward_pair") if k in mudd.__dict__}
    orig_forward, orig_pair = mudd.forward, mudd.forward_pair

    def registra(taps, layer_idx):
        if layer_idx not in cat["mudd"]:
            cat["mudd"][layer_idx] = [cpu(t) for t in taps]

    def forward(taps, current, layer_idx, **kw):
        registra(taps, layer_idx)
        return orig_forward(taps, current, layer_idx, **kw)

    def forward_pair(taps, current, layer_idx):
        registra(taps, layer_idx)
        return orig_pair(taps, current, layer_idx)

    mudd.forward, mudd.forward_pair = forward, forward_pair
    try:
        with torch.no_grad():
            out = model(**batch)
            logits = model.logits(out.hidden_states).float().cpu()
    finally:
        for h in hooks:
            h.remove()
        for k in ("forward", "forward_pair"):
            if k in saved:
                setattr(mudd, k, saved[k])
            else:
                mudd.__dict__.pop(k, None)
    cat.update(stati=cpu(out.hidden_states), logits=logits, loss=None if out.loss is None else cpu(out.loss),
               img_mask=(batch["input_ids"] == IMAGE_PAD_ID).cpu())
    return cat


def differenze(a, b, img) -> dict:
    """Uguaglianza bit per bit e differenze massime su posizioni immagine e testo di due tensori (B, T, ...)."""
    import torch

    ok = tuple(a.shape) == tuple(b.shape)
    if not ok:
        return {"uguali": False, "forme": [list(a.shape), list(b.shape)]}
    d = (a.float() - b.float()).abs_()
    diverse = (a != b).reshape(*a.shape[:2], -1).any(-1)
    norm = float(a.float().norm())
    return {"uguali": bool(torch.equal(a, b)),
            "max_immagine": float(d[img].max()) if bool(img.any()) else 0.0,
            "max_testo": float(d[~img].max()) if bool((~img).any()) else 0.0,
            "posizioni_immagine_diverse": int((diverse & img).sum()), "posizioni_testo_diverse": int((diverse & ~img).sum()),
            "relativa": float(d.norm()) / norm if norm else 0.0}


def confronta_tracce(rif: dict, nuova: dict) -> dict:
    """Stessi ingressi in due modelli (o lo stesso con una perturbazione): differenze in x0, per blocco del decoder
    (ingresso, uscita grezza, uscita), nei tap del MUDD per sito e nei logit; primo blocco con l'uscita diversa."""
    img = rif["img_mask"]
    n = len(rif["dec_in"])
    blocchi = {i: {"ingresso": differenze(rif["dec_in"][i], nuova["dec_in"][i], img),
                   "uscita_grezza": differenze(rif["dec_raw"][i], nuova["dec_raw"][i], img),
                   "uscita": differenze(rif["dec_post"][i], nuova["dec_post"][i], img)} for i in range(n)}
    mudd = {str(s): {f"x{t}": differenze(a, b, img) for t, a, b in zip(SITI_MUDD.get(s, range(len(rif["mudd"][s]))),
                                                                        rif["mudd"][s], nuova["mudd"][s])}
            for s in sorted(rif["mudd"])}
    return {"x0": blocchi[0]["ingresso"], "embedding": differenze(rif["emb"], nuova["emb"], img),
            "prima_uscita_diversa": next((i for i in range(n) if not blocchi[i]["uscita"]["uguali"]), None),
            "prima_uscita_grezza_diversa": next((i for i in range(n) if not blocchi[i]["uscita_grezza"]["uguali"]), None),
            "mudd": mudd, "logit": differenze(rif["logits"], nuova["logits"], img), "blocchi": blocchi}


def coerenza_mudd(cat: dict) -> dict:
    """Tap ricevuti dal MUDD uguali agli stati del decoder: sito 24 = [ingresso del blocco 0, uscita del blocco 11,
    uscita del blocco 23], sito 47 = [ingresso del blocco 0, uscita del blocco 22, uscita del blocco 46]."""
    import torch

    out = {}
    for site, taps in SITI_MUDD.items():
        if site not in cat["mudd"]:
            out[str(site)] = False
            continue
        want = [cat["dec_in"][0] if t == 0 else cat["dec_post"][t - 1] for t in taps]
        out[str(site)] = len(cat["mudd"][site]) == len(want) and all(torch.equal(a, b) for a, b in zip(cat["mudd"][site], want))
    out["siti"] = sorted(cat["mudd"])
    out["ok"] = all(v for k, v in out.items() if k != "siti") and out["siti"] == sorted(SITI_MUDD)
    return out


def estrazione_una_passata(model, cat: dict) -> dict:
    """Le feature richieste vengono da una passata: blocchi 0..principale eseguiti una volta per gruppo; ingresso di
    ogni ramo uguale a hidden_states[k + 1] dell'encoder intero e all'uscita catturata del blocco k; ingresso del
    proiettore uguale a post_layernorm(hidden_states[principale + 1]) (= last_hidden_state per l'ultimo blocco)."""
    import torch

    import f1_livello as FL

    n = model.vision_blocks
    main = n - 1 if model.feature_block() is None else model.feature_block()
    gruppi = len(cat["ingressi"])
    norm = model.vision.post_layernorm
    tf32 = model.config.vision_precision == "tf32"
    eq_aux, eq_aux_cat, eq_main, eq_last = [], [], [], []
    for g, ingressi in enumerate(cat["ingressi"]):
        ref = FL.encoder_intero(model.vision, ingressi, tf32)
        hs = ref.hidden_states
        for b, _ in model.aux:
            eq_aux.append(FL.uguali(hs[b + 1].cpu(), cat["aux_in"][b][g]))
            eq_aux_cat.append(FL.uguali(cat["uscite_vit"][b][g], cat["aux_in"][b][g]))
        with torch.no_grad():
            eq_main.append(FL.uguali(norm(hs[main + 1]).cpu(), cat["proiettore_in"][g]))
            eq_last.append(FL.uguali(norm(hs[n]).cpu(), ref.last_hidden_state.cpu()))
        del ref, hs
    out = {"principale": main, "rami": [b for b, _ in model.aux], "gruppi": gruppi,
           "blocchi_eseguiti_una_volta_0_fino_al_principale": cat["blocchi_vit"] == list(range(main + 1)) * gruppi,
           "ingresso_dei_rami_uguale_hidden_states_k_piu_1": all(eq_aux) if model.aux else True,
           "ingresso_dei_rami_uguale_uscita_catturata_del_blocco": all(eq_aux_cat) if model.aux else True,
           "ingresso_del_principale_uguale_post_layernorm": all(eq_main),
           "post_layernorm_ultimo_uguale_last_hidden_state": all(eq_last),
           "encoder_intero_dopo_il_forward": len(model.vision.encoder.layers) == n,
           "rami_in_ogni_gruppo": all(len(cat["aux_in"][b]) == gruppi for b, _ in model.aux)}
    out["ok"] = all(v for v in out.values() if isinstance(v, bool))
    return out


@contextmanager
def perturbato(model, blocchi, sigma: float = SIGMA_PERTURBAZIONE, seme: int = SEME_PERTURBAZIONE):
    """Seconda matrice dei rami dati N(0, σ²) (generatore CPU col seme seme·100 + blocco), poi i valori di prima."""
    import torch

    saved = {}
    with torch.no_grad():
        for b in blocchi:
            w = model.aux_projectors[str(b)].fc2.weight
            saved[b] = w.detach().clone()
            g = torch.Generator(device="cpu").manual_seed(seme * 100 + b)
            w.copy_((torch.randn(tuple(w.shape), generator=g, dtype=torch.float32) * sigma).to(w.device, w.dtype))
    try:
        yield
    finally:
        with torch.no_grad():
            for b, w0 in saved.items():
                model.aux_projectors[str(b)].fc2.weight.copy_(w0)


def esito_perturbazione(model, blocco: int, inserimento, conf: dict) -> dict:
    """Controlli sulla traccia di una perturbazione del ramo del blocco dato rispetto alla stessa variante senza."""
    nb = len(conf["blocchi"])
    if inserimento == "ingresso":
        out = {"x0_cambia": not conf["x0"]["uguali"],
               "x0_cambia_solo_nelle_posizioni_immagine": conf["x0"]["posizioni_testo_diverse"] == 0
                                                         and conf["x0"]["posizioni_immagine_diverse"] > 0,
               "mudd_riceve_x0_diverso": all(not conf["mudd"][s]["x0"]["uguali"] for s in conf["mudd"])}
    else:
        j = inserimento
        out = {"x0_uguale": conf["x0"]["uguali"] and conf["embedding"]["uguali"],
               "uscite_precedenti_uguali": all(conf["blocchi"][i]["uscita"]["uguali"] for i in range(j)),
               "prima_differenza_dopo_il_blocco_assegnato": conf["prima_uscita_diversa"] == j,
               "uscita_grezza_del_blocco_assegnato_uguale": conf["blocchi"][j]["uscita_grezza"]["uguali"],
               "differenza_solo_nelle_posizioni_immagine_al_blocco_assegnato":
                   conf["blocchi"][j]["uscita"]["posizioni_testo_diverse"] == 0
                   and conf["blocchi"][j]["uscita"]["posizioni_immagine_diverse"] > 0,
               "mudd_riceve_x0_uguale": all(conf["mudd"][s]["x0"]["uguali"] for s in conf["mudd"]),
               "mudd_riceve_stati_diversi_dopo_l_inserimento": all(
                   not conf["mudd"][s][t]["uguali"] for s in conf["mudd"] for t in conf["mudd"][s] if t != "x0")}
    out["logit_cambiano"] = not conf["logit"]["uguali"]
    out["ok"] = all(out.values())
    out["blocchi_decoder"] = nb
    return out


def sintesi_traccia(conf: dict) -> dict:
    """Le differenze da riportare: x0, prima uscita diversa, tap del MUDD, logit (senza il dettaglio per blocco)."""
    keys = ("max_immagine", "max_testo", "posizioni_immagine_diverse", "posizioni_testo_diverse", "relativa", "uguali")
    short = lambda d: {k: d.get(k) for k in keys}  # noqa: E731
    return {"x0": short(conf["x0"]), "prima_uscita_diversa": conf["prima_uscita_diversa"],
            "prima_uscita_grezza_diversa": conf["prima_uscita_grezza_diversa"],
            "uscite_dei_primi_blocchi": {str(i): short(conf["blocchi"][i]["uscita"]) for i in range(min(4, len(conf["blocchi"])))},
            "mudd": {s: {t: short(d) for t, d in v.items()} for s, v in conf["mudd"].items()}, "logit": short(conf["logit"])}


def lotto_su(batch: dict, device) -> dict:
    import torch

    return {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}


def logit_su(model, batch: dict, modo: str):
    """Logit float32 su CPU di un forward senza gradiente."""
    import torch

    imposta_modo(model, modo)
    with torch.no_grad():
        return model.logits(model(**batch).hidden_states).float().cpu()


def parita_cache(model, esempio, device, nuovi: int = NUOVI_TOKEN_CACHE, tolleranza: float = TOLLERANZA_CACHE) -> dict:
    """Generazione greedy con la cache (nuovi token, EOS soppresso) contro il forward completo senza cache sulla
    sequenza generata: logit grezzi di ogni passo, token di massimo logit (EOS escluso) uguali nei due percorsi salvo
    quasi-pareggi (scarto fra i primi due logit del forward completo entro il doppio della differenza massima),
    reiniezioni registrate in ciascuno dei due (blocco, token immagine)."""
    import torch

    from limite_vl.generation import left_pad
    from limite_vl.processing import EOS_ID, IMAGE_PAD_ID

    batch = {k: v.to(device) for k, v in left_pad([esempio]).items()}
    model.eval()
    model.reinjection_log.clear()
    with torch.no_grad():
        gen = model.generate(batch["input_ids"], attention_mask=batch["attention_mask"],
                             pixel_values=batch.get("pixel_values"), pixel_attention_mask=batch.get("pixel_attention_mask"),
                             spatial_shapes=batch.get("spatial_shapes"), max_new_tokens=nuovi, min_new_tokens=nuovi,
                             do_sample=False, use_cache=True, pad_token_id=EOS_ID, output_logits=True,
                             return_dict_in_generate=True)
    log_gen = list(model.reinjection_log)
    prompt = batch["input_ids"].shape[1]
    seq = gen.sequences
    passi = torch.stack(gen.logits, 1)[0].float().cpu()
    model.reinjection_log.clear()
    with torch.no_grad():
        out = model(input_ids=seq, pixel_values=batch.get("pixel_values"),
                    pixel_attention_mask=batch.get("pixel_attention_mask"), spatial_shapes=batch.get("spatial_shapes"))
        full = model.logits(out.hidden_states)[0, prompt - 1: prompt - 1 + passi.shape[0]].float().cpu()
    log_full = list(model.reinjection_log)
    d = (passi - full).abs()
    dmax = float(d.max())
    masked, masked_cache = full.clone(), passi.clone()
    masked[:, EOS_ID] = float("-inf")
    masked_cache[:, EOS_ID] = float("-inf")
    top2 = masked.topk(2, dim=-1).values
    gap = (top2[:, 0] - top2[:, 1]).tolist()
    argmax, argmax_cache = masked.argmax(-1).tolist(), masked_cache.argmax(-1).tolist()
    diversi = [i for i, (a, b) in enumerate(zip(argmax_cache, argmax)) if a != b]
    pareggi = [i for i in diversi if gap[i] <= 2 * dmax]
    return {"token_prompt": prompt, "passi": int(passi.shape[0]), "diff_max": dmax, "diff_media": float(d.mean()),
            "token_diversi": diversi, "token_diversi_quasi_pareggi": pareggi,
            "token_uguali_salvo_quasi_pareggi": set(diversi) == set(pareggi),
            "entro_tolleranza": dmax <= tolleranza, "tolleranza": tolleranza,
            "token_immagine_prompt": int((batch["input_ids"] == IMAGE_PAD_ID).sum()),
            "reiniezioni_generazione": [list(x) for x in log_gen], "reiniezioni_forward": [list(x) for x in log_full],
            "sequenza": seq[0].tolist(), "logit_cache": passi}


def analisi_passi(passi: list[dict], cfg: dict, rami: list[int], totale: int = PASSI) -> dict:
    """Dai registri del trainer: gradiente (prima del clipping) e aggiornamento delle due matrici e dei due bias di ogni
    ramo e del principale per passo; attese del primo passo (gradiente nullo sulla prima matrice e sul primo bias,
    non nullo sulla seconda e sul bias d'uscita, seconda aggiornata, prima ferma) e del secondo (gradiente sulla prima
    dopo il primo aggiornamento della seconda); learning rate di ogni tensore uguale alla schedule su `totale` passi.
    Con γ e β (serie 2, o block_norm dopo il 2×2 con norma_rami "post-shuffle"): nei rami gradiente nullo e nessun
    aggiornamento al primo passo, gradiente non nullo al secondo
    e almeno un aggiornamento effettivo (il valore float32 cambia) entro i passi, col primo passo registrato; nel
    principale gradiente e aggiornamento a ogni passo."""
    import pilota1_addestramento as trainer

    lam = trainer.lr_lambda(cfg, totale)
    base = {"normuon": cfg["ottimizzatore"]["normuon"]["lr"], "adamw": cfg["lr"]}
    muon = set(cfg["ottimizzatore"]["normuon"]["tensori"])
    g = lambda k, n: passi[k]["norme_gradiente_tensori"][n]  # noqa: E731
    u = lambda k, n: passi[k]["norma_aggiornamento_tensori"][n]  # noqa: E731
    tabella = {}
    presenti = set(passi[0]["norme_gradiente_tensori"])
    norme = trainer.norm_adapter(sorted(presenti))  # γ e β (serie 2), assenti nella serie 1
    nomi = ["projector.fc1.weight", "projector.fc2.weight"]
    for b in rami:
        nomi += [f"aux_projectors.{b}.{t}" for t in ("fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias")]
    for n in nomi + norme:
        tabella[n] = {"gradiente": [g(k, n) for k in range(len(passi))], "aggiornamento": [u(k, n) for k in range(len(passi))]}
    primo = lambda f, n: next((k for k in range(len(passi)) if f(k, n) > 0), None)  # noqa: E731
    attese, primi = {}, {}
    for b in rami:
        p = f"aux_projectors.{b}"
        attese[str(b)] = {
            "passo_0_gradiente_nullo_prima_matrice_e_primo_bias": g(0, f"{p}.fc1.weight") == 0.0 and g(0, f"{p}.fc1.bias") == 0.0,
            "passo_0_gradiente_non_nullo_seconda_matrice_e_bias": g(0, f"{p}.fc2.weight") > 0 and g(0, f"{p}.fc2.bias") > 0,
            "passo_0_seconda_matrice_aggiornata_prima_ferma": u(0, f"{p}.fc2.weight") > 0 and u(0, f"{p}.fc1.weight") == 0.0
                                                              and u(0, f"{p}.fc1.bias") == 0.0,
            "passo_1_gradiente_arriva_alla_prima_matrice": len(passi) > 1 and g(1, f"{p}.fc1.weight") > 0
                                                           and g(1, f"{p}.fc1.bias") > 0,
            "passo_1_prima_matrice_aggiornata": len(passi) > 1 and u(1, f"{p}.fc1.weight") > 0,
            "aggiornamenti_successivi_di_entrambe": all(u(k, f"{p}.fc1.weight") > 0 and u(k, f"{p}.fc2.weight") > 0
                                                        for k in range(1, len(passi)))}
        # γ e β del ramo: norm per patch (serie 2) o norm dopo il 2×2 (block_norm, norma_rami "post-shuffle", §23)
        gb = next(((f"{p}.{m}.weight", f"{p}.{m}.bias") for m in ("norm", "block_norm") if f"{p}.{m}.weight" in presenti),
                  (f"{p}.norm.weight", f"{p}.norm.bias"))
        if gb[0] in presenti:  # γ e β del ramo: fermi finché la seconda matrice è zero, poi il gradiente arriva
            attese[str(b)].update({
                "passo_0_gradiente_nullo_su_gamma_e_beta": all(g(0, n) == 0.0 for n in gb),
                "passo_0_gamma_e_beta_fermi": all(u(0, n) == 0.0 for n in gb),
                "passo_1_gradiente_arriva_a_gamma_e_beta": len(passi) > 1 and all(g(1, n) > 0 for n in gb),
                "gamma_e_beta_aggiornati_entro_i_passi": all(primo(u, n) is not None for n in gb)})
            primi[str(b)] = {n: {"gradiente": primo(g, n), "aggiornamento": primo(u, n)} for n in gb}
        attese[str(b)]["ok"] = all(attese[str(b)].values())
    principale = all(g(k, n) > 0 and u(k, n) > 0 for k in range(len(passi)) for n in nomi[:2])
    gb = ("projector.norm.weight", "projector.norm.bias")
    principale_norm = None
    if gb[0] in presenti:  # γ e β del principale: gradiente e aggiornamento effettivo a ogni passo
        principale_norm = all(g(k, n) > 0 and u(k, n) > 0 for k in range(len(passi)) for n in gb)
        primi["principale"] = {n: {"gradiente": primo(g, n), "aggiornamento": primo(u, n)} for n in gb}
    lr_ok = all(math.isclose(r["lr_tensori"][n], base["normuon" if n in muon else "adamw"] * lam(r["passo"]),
                             rel_tol=1e-12, abs_tol=0.0) for r in passi for n in r["lr_tensori"])
    out = {"tabella": tabella, "rami": attese, "principale_gradiente_e_aggiornamento_a_ogni_passo": principale,
           "norm_apprese": norme, "principale_gamma_e_beta_a_ogni_passo": principale_norm,
           "primi_passi_gamma_e_beta": primi,
           "lr_dalla_schedule_su_tutti_i_passi": lr_ok, "lr_primo_passo": passi[0]["lr_tensori"],
           "loss": [r["loss"] for r in passi], "norma_gradiente_globale": [r["norma_gradiente"] for r in passi]}
    out["ok"] = (principale and lr_ok and all(v["ok"] for v in attese.values()) and all(math.isfinite(x) for x in out["loss"])
                 and principale_norm is not False)
    return out


# ---------------------------------------------------------------- esempi e lotto diagnostico

def esempio_due_immagini(processor, png1: bytes, png2: bytes, domanda: str, risposta: str | None, contratto: str):
    from limite_vl import pilota1_dati as dati
    from limite_vl.processing import exact_patches, image_to_patches

    pats = []
    for data in (png1, png2):
        im = dati.immagine(data)
        pats.append(image_to_patches(im, exact_patches(im.height, im.width), processor.patch_order))
    user = {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": domanda}]}
    if risposta is None:
        return processor.encode([user], pats, add_generation_prompt=True, prefill=dati.CONTRATTI[contratto])
    return processor.encode([user, {"role": "assistant", "content": risposta, "prefill": dati.CONTRATTI[contratto]}], pats)


def esempio_testo(processor, domanda: str, contratto: str):
    from limite_vl import pilota1_dati as dati

    return processor.encode([{"role": "user", "content": domanda}], [], add_generation_prompt=True,
                            prefill=dati.CONTRATTI[contratto])


def patch_png(data: bytes) -> tuple[int, int]:
    from limite_vl import pilota1_dati as dati

    im = dati.immagine(data)
    return im.height // 16, im.width // 16


def scegli_diagnostici(scene: list[dict], pngs: dict[str, bytes]) -> dict:
    """Scene dei primi lotti per il lotto diagnostico e per le latenze: la griglia più rettangolare (entro 1200 patch),
    due immagini diverse per la riga con due immagini (una formula e una geometria se ci sono) e una scena per famiglia."""
    def ratio(s):
        r, c = patch_png(pngs[s["scena"]])
        return (abs(r - c) / max(r, c), -r * c) if r * c <= 1200 else (-1, 0)

    rett = max(scene, key=ratio)
    resto = [s for s in scene if s["scena"] != rett["scena"]]
    formula = next((s for s in resto if s["famiglia"] == "formule"), resto[0])
    geo = next((s for s in resto if s["famiglia"] not in NUOVE and s["scena"] != formula["scena"]),
               next(s for s in resto if s["scena"] != formula["scena"]))
    famiglie = {}
    for s in scene:
        fam = s["famiglia"] if s["famiglia"] in NUOVE else "geometria"
        famiglie.setdefault(fam, s)
    return {"rettangolare": rett, "due": (formula, geo), "famiglie": famiglie}


def logit_su_lm(lm, batch: dict):
    """Logit float32 su CPU di Violetto da solo (senza hook del modello VL), in valutazione."""
    import torch

    lm.eval()
    with torch.no_grad():
        out = lm.model(input_ids=batch["input_ids"], use_cache=False, return_dict=True)
        return lm._softcapped_logits(out.last_hidden_state).float().cpu()


# ---------------------------------------------------------------- scala nel punto della somma (CPU, dopo il 32110)

BLOCCHI_SCALA = (0, 1, 2, 3, 11, 23)  # uscite dei blocchi del decoder misurate (0-2: siti della reiniezione)
QUANTILI_SCALA = (0.1, 0.5, 0.9)


def rms_posizioni(t, mask) -> dict:
    """RMS lungo l'ultima dimensione per ogni posizione della maschera: media, quantili 10-50-90, minimo e massimo."""
    import torch

    v = t.float()[mask].pow(2).mean(-1).sqrt()
    if not v.numel():
        return {"posizioni": 0}
    q = torch.quantile(v, torch.tensor(QUANTILI_SCALA))
    return {"posizioni": int(v.numel()), "media": float(v.mean()), "p10": float(q[0]), "mediana": float(q[1]),
            "p90": float(q[2]), "min": float(v.min()), "max": float(v.max())}


def scala_stati(cat: dict, valide) -> dict:
    """Dalle catture di un forward: RMS per posizione degli stati in cui un residuo si somma, sulle posizioni immagine
    e su quelle di testo valide. «embedding» è l'ingresso della RMSNorm iniziale (uscita del proiettore sulle posizioni
    immagine), dove si somma la fusione; «uscita_j» lo stato dopo il blocco j, dove si somma la reiniezione dopo j. Il
    rapporto di ciascuno stato con l'embedding dice quanto un residuo dovrebbe essere più ampio dopo il blocco j per
    cambiare lo stato della stessa frazione che all'ingresso."""
    img = cat["img_mask"] & valide
    txt = ~cat["img_mask"] & valide
    stati = {"embedding": cat["emb"], "x0": cat["dec_in"][0]}
    stati.update({f"uscita_{j}": cat["dec_post"][j] for j in BLOCCHI_SCALA if j in cat["dec_post"]})
    out = {k: {"immagine": rms_posizioni(v, img), "testo": rms_posizioni(v, txt)} for k, v in stati.items()}
    base = out["embedding"]["immagine"]["mediana"]
    out["rapporto_mediane_immagine_su_embedding"] = {k: v["immagine"]["mediana"] / base for k, v in out.items()
                                                     if isinstance(v, dict) and "immagine" in v}
    return out


def cmd_scala(args, device=None) -> int:
    """Ampiezza nel punto della somma (nota di ricerca, «Gradiente e misura»): coi pesi iniziali di A e D, sulle scene
    del lotto diagnostico del collaudo (una per famiglia e la griglia più rettangolare, dai primi 12 lotti), RMS per
    posizione dell'embedding (uscita del proiettore principale), di x0 e delle uscite dei blocchi BLOCCHI_SCALA del
    decoder. Al passo zero i residui sono nulli: si misura la scala degli stati a cui si sommano. Nessun training,
    nessun ottimizzatore; device CPU nel job."""
    import torch

    import pilota1_addestramento as trainer
    from limite_vl import f1_dati
    from limite_vl import pilota1_dati as dati

    t0 = time.time()
    device = torch.device("cpu") if device is None else torch.device(device)
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    cfgs = {x: trainer.carica_config(args.configs / nome_config(x)) for x in ("A", "D")}
    scenes, _ = f1_dati.scene_selezione(args.dati / "selezione.jsonl")
    batches = dati.lotti(dati.ordine(scenes, cfgs["A"]["seme"], cfgs["A"]["epoche"]), cfgs["A"]["esempi_per_passo"])
    by_name = {s["scena"]: s for s in scenes}
    primi = [by_name[n] for b in batches[:PASSI_COLLAUDO] for n in b]
    pngs = dati.carica_png(args.dati / "png/addestramento.tar", primi)
    sel = scegli_diagnostici(primi, pngs)
    scelte = [sel["rettangolare"]] + [s for f, s in sorted(sel["famiglie"].items()) if s["scena"] != sel["rettangolare"]["scena"]]
    res: dict = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT),
                 "dispositivo": str(device), "scene": [{k: s[k] for k in ("scena", "famiglia")} for s in scelte],
                 "blocchi": list(BLOCCHI_SCALA), "varianti": {}}
    model0, processor, info = trainer.modello_reale(cfgs["A"], device, adapter=args.iniziali / "A", controlla_blocco=False)
    lm, vision = model0.language_model, model0.vision
    percorsi = (info.get("violetto", "-"), info.get("snapshot_encoder", "-"))
    model0.remove_hooks()
    esempi = [dati.esempio(processor, pngs[s["scena"]], s["domanda"], s["risposta"], cfgs["A"]["contratto"]) for s in scelte]
    batch = lotto_su(trainer.collate(esempi), device)
    valide = torch.zeros(batch["input_ids"].shape, dtype=torch.bool)  # un esempio per riga, padding in coda
    for i, e in enumerate(esempi):
        valide[i, :len(e)] = True
    res["token_per_riga"] = [len(e) for e in esempi]
    res["token_immagine_per_riga"] = (batch["input_ids"] == trainer.IMAGE_PAD_ID).sum(1).tolist()
    for x in ("A", "D"):
        model = costruisci(cfgs[x], lm, vision, device, adapter=args.iniziali / x, percorsi=percorsi)
        cat = cattura(model, batch, "eval")
        model.remove_hooks()
        res["varianti"][x] = {"principale": VARIANTI[x][0], **scala_stati(cat, valide)}
        print(x, json.dumps(res["varianti"][x]["rapporto_mediane_immagine_su_embedding"]), flush=True)
    res["durata_s"] = round(time.time() - t0, 1)
    res["esito"] = "conforme" if all(v["embedding"]["immagine"].get("posizioni") for v in res["varianti"].values()) \
        else "non conforme"
    provenance.write_new_json(args.out / "scala.json", res)
    print(f"ESITO: {res['esito']} ({res['durata_s']} s) -> {args.out}", flush=True)
    return 0 if res["esito"] == "conforme" else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inizializza")
    p.add_argument("--ricetta", type=Path, required=True, help="config/runs/f1-mm-1-collaudo.json")
    p.add_argument("--base", type=Path, required=True, help="outputs/f1-livello-1/iniziale (job 32045)")
    p.add_argument("--out", type=Path, required=True)
    e = sub.add_parser("estendi")
    e.add_argument("--configs", type=Path, required=True, help=f"config/runs (config della serie {NOME})")
    e.add_argument("--precedenti", type=Path, required=True, help=f"outputs/{NOME}/iniziale (job 32108)")
    e.add_argument("--out", type=Path, required=True, help=f"outputs/{NOME_LN}/iniziale")
    q = sub.add_parser("configura")
    q.add_argument("--serie", choices=tuple(NORM_SERIE), default=NOME)
    q.add_argument("--ricetta", type=Path, required=True)
    q.add_argument("--record", type=Path, required=True, help="record di inizializza (<out>.json)")
    q.add_argument("--out", type=Path, required=True, help="config/runs")
    sc = sub.add_parser("scala")
    sc.add_argument("--configs", type=Path, required=True, help="config/runs")
    sc.add_argument("--iniziali", type=Path, required=True, help=f"outputs/{NOME}/iniziale")
    sc.add_argument("--dati", type=Path, required=True, help="data/f1/mm-1")
    sc.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "configura":
        return cmd_configura(args)
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("f1_architetture.py inizializza, estendi e scala vanno eseguiti in un job SLURM")
    return {"inizializza": cmd_inizializza, "estendi": cmd_estendi, "scala": cmd_scala}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
