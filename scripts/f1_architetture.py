#!/usr/bin/env python3
"""Sei architetture F1 per passare le informazioni visive da SigLIP2 SO400M NaFlex a Limite-1B Violetto
(docs/SCHEDA_PILOTA_1.md §18; incarico di Davide del 2026-12-03): pesi iniziali, config e collaudo GPU breve.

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

`collaudo --configs config/runs --iniziali DIR --dati data/f1/mm-1 --insiemi D --tempi-livello outputs/f1-livello-1
--out OUT` (GPU). Encoder e decoder si caricano una volta (modello_reale della variante A); ogni variante è un modello
sugli stessi pesi congelati, uno alla volta (gli hook del precedente si tolgono). Controlli e misure:
1. config uguali salvo blocco, rami, tensori di NorMuon e pesi iniziali; rami come in VARIANTI; pesi iniziali con lo
   sha256 delle config e del record; mix e ordine registrati (57.676 esposizioni, 3.605 passi);
2. per variante: adapter uguale al file, gruppi effettivi dell'ottimizzatore (ogni tensore una volta, NorMuon su tutte
   e sole le matrici), estrazione in una passata del ViT (blocchi 0..principale una volta per gruppo; ingressi dei rami
   uguali a hidden_states[k + 1] e del principale a post_layernorm(hidden_states[25]) o a last_hidden_state);
3. passo zero: logit di B e C uguali bit per bit a quelli di A, di E e F a quelli di D, in valutazione e in
   addestramento (tolleranza dichiarata 0), sul lotto diagnostico (griglia rettangolare, padding, una riga con due
   immagini); A e D uguali al modello costruito dal trainer;
4. MUDD: perturbazione N(0, σ²) della seconda matrice di un ramo alla volta. Fusione: cambia x0 (stato dopo la
   RMSNorm iniziale) nelle sole posizioni immagine. Reiniezione: x0 uguale, uscite dei blocchi precedenti uguali,
   prima differenza all'uscita del blocco assegnato (solo posizioni immagine; uscita grezza del blocco uguale). Si
   registra ciò che MUDD riceve ai siti 24 (x0, x12, x24) e 47 (x0, x23, x47), coerente con gli stati del decoder;
5. solo testo: logit uguali a Violetto senza hook; generazione con cache contro forward completo con residui non nulli
   (seconde matrici dei rami N(0, SIGMA_CACHE²); token greedy uguali salvo quasi-pareggi, differenza massima entro
   TOLLERANZA_CACHE; si registra anche l'effetto dei residui sugli stessi passi); reiniezione una sola volta, nel
   prefill;
6. PASSI_COLLAUDO passi reali del trainer (addestra con max_passi, stessi lotti e stesso ordine, schedule su 3.605
   passi): gradiente e aggiornamento delle due matrici di ogni ramo (al primo passo gradiente nullo sulla prima, non
   nullo sulla seconda; dopo il primo aggiornamento della seconda il gradiente arriva alla prima), congelamento,
   checkpoint multilivello ricaricato con gli stessi logit, rifiuto dei checkpoint delle altre varianti;
7. misure: parametri addestrabili, picco di memoria, secondi per passo senza i primi SCARTATI_TEMPO, latenza di
   prefill sugli stessi ingressi (anche il grafico PlotQA più lungo del supplemento), decodifica per token, tempo di
   generazione su campioni dei pacchetti; stima delle ore GPU dei run completi con l'intervallo.
Esce con 1 se un controllo fallisce. Solo in un job SLURM (slurm/f1_architetture_prep_cpu.sbatch,
f1_architetture_collaudo.sbatch); le funzioni, con modelli piccoli, si provano su CPU in tests/test_f1_architetture.py
(il collaudo intero su CPU è alla revisione 5410c38).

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
- `collaudo --serie f1-architetture-2 ... --precedente-iniziali outputs/f1-architetture-1/iniziale
  --precedente-collaudo outputs/f1-architetture-1/collaudo-32110` (GPU): tutti i controlli della serie 1 sulle config
  nuove, più, per variante: logit e stati al passo zero uguali bit per bit alla versione precedente (modello della serie
  1 coi suoi pesi iniziali, stessi ingressi); checkpoint del 32110 riletto dal modello della serie 1 col codice nuovo
  e, esteso con γ = 1 e β = 0, dal modello nuovo con gli stessi logit; γ e β in AdamW senza weight decay; gradiente
  nullo su γ e β dei rami al primo passo, non nullo dopo il primo aggiornamento della seconda matrice; primo passo con
  un aggiornamento effettivo di ogni γ e β (il valore float32 cambia) entro i 12 passi; checkpoint ricaricato con γ e β
  addestrati; rifiuto incrociato dei checkpoint fra le due serie.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import statistics
import sys
import time
import traceback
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
ESPOSIZIONI, PASSI = 57676, 3605
PASSI_COLLAUDO = 12
SCARTATI_TEMPO = 2  # passi iniziali esclusi dal tempo per passo (avvio, allocazioni)
SITI_MUDD = {24: (0, 12, 24), 47: (0, 23, 47)}
SIGMA_PERTURBAZIONE = 0.02
SIGMA_CACHE = 0.1  # residui ben diversi da zero nel controllo della cache
SEME_PERTURBAZIONE = 7
TOLLERANZA_PASSO_ZERO = 0.0  # uguaglianza bit per bit
TOLLERANZA_CACHE = 1.0  # |Δ logit| massima (logit dopo il softcap, 0..23; in bf16 l'ulp vale 0,125 sopra 16) fra cache e
# forward completo; si registra anche la stessa misura senza residui (termine di confronto numerico)
NUOVI_TOKEN_CACHE = 8
RIPETIZIONI_LATENZA, RISCALDAMENTO_LATENZA = 5, 2
NUOVI_TOKEN_DECODIFICA = 16
RIGHE_TEMPO = 16  # righe per pacchetto nel campione di generazione (solo varianti A e D)
PACCHETTI_TEMPO = ("pilota-sviluppo", "mm-sviluppo", "mm-sviluppo-stile-nuovo", "supplemento-32090")
PACCHETTO_LUNGO = "supplemento-32090"  # il grafico con più patch: PlotQA
NUOVE = ("grafici", "formule", "pagine")
RAMO_TEMPI = {24: "terzultimo", 26: "ultimo"}  # run del confronto fra livelli col blocco del principale
DOMANDA_DUE_IMMAGINI = "Describe the two images."
RISPOSTA_DUE_IMMAGINI = "Two images."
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


def latenze(model, esempi: dict, device, ripetizioni: int = RIPETIZIONI_LATENZA,
            riscaldamento: int = RISCALDAMENTO_LATENZA, decodifica: str | None = None,
            nuovi: int = NUOVI_TOKEN_DECODIFICA) -> dict:
    """Prefill a batch 1 (encoder, proiettori e decoder con la cache, logit dell'ultimo token): mediana, minimo e
    massimo di `ripetizioni` dopo `riscaldamento`. Con decodifica: secondi per token della generazione greedy di
    `nuovi` token sull'esempio indicato, tolto il prefill."""
    import torch

    from limite_vl.generation import left_pad
    from limite_vl.processing import EOS_ID

    cuda = torch.device(device).type == "cuda"

    def sync():
        if cuda:
            torch.cuda.synchronize(device)

    model.eval()
    out = {}
    for nome, ex in esempi.items():
        batch = {k: v.to(device) for k, v in left_pad([ex]).items()}
        tempi = []
        for k in range(riscaldamento + ripetizioni):
            sync()
            t = time.perf_counter()
            with torch.no_grad():
                o = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                          pixel_values=batch.get("pixel_values"), pixel_attention_mask=batch.get("pixel_attention_mask"),
                          spatial_shapes=batch.get("spatial_shapes"), use_cache=True)
                model.logits(o.hidden_states[:, -1:])
            sync()
            if k >= riscaldamento:
                tempi.append(time.perf_counter() - t)
        grids = batch.get("spatial_shapes")
        out[nome] = {"token": int(batch["input_ids"].shape[1]),
                     "patch": int((grids[:, 0] * grids[:, 1]).sum()) if grids is not None else 0,
                     "griglie": grids.tolist() if grids is not None else [],
                     "mediana_s": statistics.median(tempi), "min_s": min(tempi), "max_s": max(tempi)}
    if decodifica is not None:
        batch = {k: v.to(device) for k, v in left_pad([esempi[decodifica]]).items()}
        tempi = []
        for k in range(riscaldamento + 2):
            sync()
            t = time.perf_counter()
            with torch.no_grad():
                model.generate(batch["input_ids"], attention_mask=batch["attention_mask"],
                               pixel_values=batch.get("pixel_values"), pixel_attention_mask=batch.get("pixel_attention_mask"),
                               spatial_shapes=batch.get("spatial_shapes"), max_new_tokens=nuovi, min_new_tokens=nuovi,
                               do_sample=False, use_cache=True, pad_token_id=EOS_ID)
            sync()
            if k >= riscaldamento:
                tempi.append(time.perf_counter() - t)
        gen = statistics.median(tempi)
        out["decodifica"] = {"esempio": decodifica, "nuovi_token": nuovi, "generazione_s": gen,
                             "s_per_token": max(0.0, gen - out[decodifica]["mediana_s"]) / max(1, nuovi - 1)}
    return out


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


def tempi_passi(passi: list[dict], scartati: int = SCARTATI_TEMPO) -> dict:
    s = [r["secondi"] for r in passi[scartati:]]
    mem = [r.get("memoria_picco_byte", 0) for r in passi]
    return {"passi_misurati": len(s), "scartati": scartati, "mediana_s": statistics.median(s), "media_s": statistics.fmean(s),
            "min_s": min(s), "max_s": max(s), "dev_std_s": statistics.stdev(s) if len(s) > 1 else 0.0,
            "secondi_dati_mediana": statistics.median(r["secondi_dati"] for r in passi[scartati:]),
            "memoria_picco_gib": round(max(mem) / 2 ** 30, 3), "token_totali": [r["token_totali"] for r in passi],
            "token_immagine": [r["token_immagine"] for r in passi], "secondi": [r["secondi"] for r in passi]}


def tempi_livello(cartella: Path) -> dict:
    """Dal run del confronto fra livelli: secondi per riga di ogni pacchetto a ogni passo di valutazione, secondi dei
    passi, durata del job (esito-<job>.json) e quindi il tempo fuori da passi e valutazioni."""
    from limite_vl import pilota1_dati as dati

    val = dati.leggi_jsonl(cartella / "valutazioni.jsonl")
    passi = dati.leggi_jsonl(cartella / "passi.jsonl")
    esiti = sorted(cartella.glob("esito-*.json"))
    durata = json.loads(esiti[-1].read_text(encoding="utf-8")).get("durata_s") if esiti else None
    s_val = sum(r.get("secondi") or 0 for r in val)
    s_passi = sum(r["secondi"] for r in passi)
    return {"cartella": str(cartella),
            "per_pacchetto": {f"{r['pacchetto']}@{r['passo']}": {"righe": r.get("righe"), "secondi": r.get("secondi")}
                              for r in val if r.get("secondi") is not None},
            "secondi_per_riga": {p: sum(r["secondi"] for r in val if r["pacchetto"] == p and r.get("secondi"))
                                    / sum(r["righe"] for r in val if r["pacchetto"] == p and r.get("secondi"))
                                 for p in {r["pacchetto"] for r in val if r.get("secondi") and r.get("righe")}},
            "secondi_valutazioni": s_val, "secondi_passi": s_passi, "passi": len(passi),
            "mediana_s_passo": statistics.median(r["secondi"] for r in passi), "durata_job_s": durata,
            "altro_s": (durata - s_val - s_passi) if durata is not None else None}


def stima_ore(cfg: dict, righe: dict[str, int], tempi: dict, livello: dict, campione: dict | None,
              campione_rif: dict | None, prefill_delta_s: float = 0.0, rapporto_token: float | None = None) -> dict:
    """Ore GPU di un run completo: passi (PASSI × mediana, intervallo minimo-massimo dei passi misurati), valutazioni
    (pacchetti già valutati nel confronto fra livelli: secondi per riga misurati in quel run; pacchetti nuovi: secondi
    per riga del campione di generazione, centrale corretto col rapporto fra run e campione su pilota-sviluppo, alto
    senza correzione), più il tempo fuori dai passi del confronto fra livelli e la differenza di prefill dalla
    variante di riferimento. rapporto_token: token immagine medi per lotto in tutto il run diviso quelli dei lotti
    misurati; allarga l'intervallo dei passi al caso di un tempo proporzionale ai token immagine."""
    camp = campione or campione_rif or {}
    rapporto = None
    if "pilota-sviluppo" in camp and "pilota-sviluppo" in livello["secondi_per_riga"]:
        rapporto = livello["secondi_per_riga"]["pilota-sviluppo"] / camp["pilota-sviluppo"]["secondi_per_riga"]
    punti = [(p, cfg["valutazioni_intermedie"]) for p in cfg["valuta_ai_passi"]] + [(PASSI, cfg["valutazioni_finali"])]
    val_c = val_hi = val_lo = 0.0
    voci, mancanti = [], []
    for passo, nomi in punti:
        for nome in nomi:
            n = righe.get(nome)
            if n is None:
                mancanti.append(nome)
                continue
            if nome in livello["secondi_per_riga"]:
                s = livello["secondi_per_riga"][nome] * n
                c = lo = hi = s
                fonte = "confronto fra livelli"
            elif nome in camp:
                s_camp = camp[nome]["secondi_per_riga"] * n
                c = s_camp * rapporto if rapporto else s_camp
                lo, hi = min(c, s_camp), max(c, s_camp)
                fonte = "campione" + (" corretto" if rapporto else "")
            else:
                mancanti.append(nome)
                continue
            extra = prefill_delta_s * n
            val_c, val_lo, val_hi = val_c + c + extra, val_lo + lo + extra, val_hi + hi + extra
            voci.append({"passo": passo, "pacchetto": nome, "righe": n, "secondi": c + extra, "fonte": fonte})
    passi_c, passi_lo, passi_hi = PASSI * tempi["mediana_s"], PASSI * tempi["min_s"], PASSI * tempi["max_s"]
    passi_proporzionale = None
    if rapporto_token:
        passi_proporzionale = passi_c * rapporto_token
        passi_lo, passi_hi = min(passi_lo, passi_lo * rapporto_token), max(passi_hi, passi_hi * rapporto_token)
    altro = livello.get("altro_s") or 0.0
    return {"passi_s": {"centrale": passi_c, "basso": passi_lo, "alto": passi_hi,
                        "proporzionale_ai_token_immagine": passi_proporzionale, "rapporto_token": rapporto_token},
            "valutazioni_s": {"centrale": val_c, "basso": val_lo, "alto": val_hi}, "altro_s": altro,
            "ore": {"centrale": (passi_c + val_c + altro) / 3600, "basso": (passi_lo + val_lo + altro) / 3600,
                    "alto": (passi_hi + val_hi + altro) / 3600},
            "rapporto_run_su_campione_pilota": rapporto, "voci": voci, "pacchetti_senza_stima": mancanti,
            "nota": "intervallo dai passi misurati e dalla correzione del campione; la GPU assegnata e la composizione "
                    "dei lotti oltre i primi passi sono incertezze in più, non incluse"}


# ---------------------------------------------------------------- collaudo GPU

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


def cmd_collaudo(args, device=None) -> int:
    """device: CUDA 0 nel job; un altro dispositivo solo nel collaudo finto dei test CPU (alla revisione 5410c38)."""
    import torch
    from safetensors.torch import load_file

    import f1_livello as FL
    import pilota1_addestramento as trainer
    from limite_vl import f1_dati
    from limite_vl import pilota1_dati as dati
    from limite_vl.generation import left_pad
    from limite_vl.modeling import ADAPTER_CONFIG, ADAPTER_WEIGHTS, AUX_INPUT

    t0 = time.time()
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    device = torch.device("cuda", 0) if device is None else torch.device(device)
    cuda = device.type == "cuda"
    serie = getattr(args, "serie", NOME)
    ln = serie == NOME_LN  # serie 2: confronti con la serie 1 (pesi iniziali e checkpoint del collaudo precedente)

    def svuota() -> None:
        if cuda:
            torch.cuda.empty_cache()

    res: dict = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT), "gpu": trainer.gpu(),
                 "versioni": {"torch": torch.__version__, "cuda": torch.version.cuda}, "dispositivo": str(device),
                 "serie": serie, "norm": NORM_SERIE[serie],
                 "varianti": {x: {"principale": b, "rami_ausiliari": rami_json(x)} for x, (b, _) in VARIANTI.items()},
                 "tolleranze": {"passo_zero": TOLLERANZA_PASSO_ZERO, "cache": TOLLERANZA_CACHE,
                                "nota_cache": "logit dopo il softcap (0..23), bf16; token greedy uguali salvo quasi-pareggi"},
                 "perturbazione": {"sigma": SIGMA_PERTURBAZIONE, "sigma_cache": SIGMA_CACHE, "seme": SEME_PERTURBAZIONE,
                                   "regola": "seconda matrice del ramo N(0, σ²), generatore CPU col seme seme·100 + blocco"}}
    controlli: dict[str, bool] = {}
    per_variante: dict[str, dict] = {x: {} for x in VARIANTI}
    pronte: dict[str, list[str]] = {x: [] for x in VARIANTI}  # controlli falliti per variante

    def segna(x: str | None, nome: str, ok: bool) -> None:
        key = f"{x}_{nome}" if x else nome
        controlli[key] = bool(ok)
        if x and not ok:
            pronte[x].append(nome)

    try:
        files = {x: args.configs / nome_config(x, serie) for x in VARIANTI}
        cfgs = {x: trainer.carica_config(f) for x, f in files.items()}
        res["config"] = {x: {"file": str(f), "sha256": provenance.sha256_file(f)} for x, f in files.items()}
        diverse = FL.chiavi_diverse(cfgs)
        senza = {x: {**c, "ottimizzatore": {**c["ottimizzatore"], "normuon": {
            k: v for k, v in c["ottimizzatore"]["normuon"].items() if k != "tensori"}}} for x, c in cfgs.items()}
        segna(None, "config_uguali_salvo_blocco_rami_normuon_e_pesi_iniziali",
              set(diverse) <= {"vision_feature_block", "rami_ausiliari", "ottimizzatore", "inizializzazione"}
              and set(FL.chiavi_diverse(senza)) <= {"vision_feature_block", "rami_ausiliari", "inizializzazione"})
        for x, c in cfgs.items():
            segna(x, "config_della_variante", c["formato"] == trainer.FORMATO_F1_4 and c["vision_feature_block"] == VARIANTI[x][0]
                  and c["rami_ausiliari"] == rami_json(x) and c["projector_input_norm"] == NORM_SERIE[serie]
                  and sorted(c["ottimizzatore"]["normuon"]["tensori"]) == sorted(trainer.matrici_adapter(rami_json(x))))
        segna(None, "pesi_iniziali_gemelli_nelle_config",
              all(cfgs[a]["inizializzazione"]["adapter_sha256"] == cfgs[b]["inizializzazione"]["adapter_sha256"]
                  for a, b in GEMELLE) and (ln or cfgs["A"]["inizializzazione"]["adapter_sha256"] == BASE_SHA256))
        cfg_a = cfgs["A"]

        # pesi iniziali
        record_path = args.iniziali.parent / f"{args.iniziali.name}.json"
        record = json.loads(record_path.read_text(encoding="utf-8"))
        ini = {x: trainer.verifica_inizializzazione(c, args.iniziali / x) for x, c in cfgs.items()}
        res["inizializzazione"] = {"record": str(record_path), "record_sha256": provenance.sha256_file(record_path),
                                   "record_esito": record.get("esito"), "record_job": record.get("job_id"),
                                   "varianti": {x: {k: v[k] for k in ("cartella", "adapter_sha256", "impronta_tensori")}
                                                for x, v in ini.items()}}
        segna(None, "pesi_iniziali_conformi_e_uguali_al_record", record.get("esito") == "conforme" and all(
            record["varianti"][x]["adapter_sha256"] == ini[x]["adapter_sha256"] for x in VARIANTI))
        file_ini = {x: load_file(str(args.iniziali / x / ADAPTER_WEIGHTS)) for x in VARIANTI}
        if ln:  # serie 1: config, pesi iniziali (job 32108) e checkpoint del collaudo precedente, col codice nuovo
            files_prec = {x: args.configs / nome_config(x, NOME) for x in VARIANTI}
            cfgs_prec = {x: trainer.carica_config(f) for x, f in files_prec.items()}
            ini_prec = {x: trainer.verifica_inizializzazione(cfgs_prec[x], args.precedente_iniziali / x) for x in VARIANTI}
            ck_prec = {x: trainer.ultimo_checkpoint(args.precedente_collaudo / "trainer" / x) for x in VARIANTI}
            mancanti = sorted(x for x, c in ck_prec.items() if c is None)
            if mancanti:
                raise ValueError(f"{args.precedente_collaudo}: nessun checkpoint del trainer per {mancanti}")
            res["precedente"] = {"serie": NOME, "iniziali": str(args.precedente_iniziali),
                                 "collaudo": str(args.precedente_collaudo),
                                 "config": {x: {"file": str(f), "sha256": provenance.sha256_file(f)} for x, f in files_prec.items()},
                                 "pesi_iniziali_sha256": {x: v["adapter_sha256"] for x, v in ini_prec.items()},
                                 "checkpoint": {x: str(c) for x, c in ck_prec.items()}}
            segna(None, "config_uguali_alla_serie_1_salvo_norm_e_pesi_iniziali", all(
                FL.chiavi_diverse({"prima": cfgs_prec[x], "dopo": cfgs[x]}) == ["inizializzazione", "projector_input_norm"]
                for x in VARIANTI))
            segna(None, "pesi_iniziali_estesi_da_quelli_della_serie_1", record.get("serie") == NOME_LN and all(
                record["varianti"][x]["precedente_sha256"] == ini_prec[x]["adapter_sha256"] for x in VARIANTI))

        # mix e ordine
        nomi_dati = ["selezione.jsonl", "png/addestramento.tar"]
        manifest = json.loads((args.dati / "manifest.json").read_text(encoding="utf-8"))
        if "ordine.tsv" in {f["file"] for f in manifest["file"]}:
            nomi_dati.append("ordine.tsv")
        dati_f1 = f1_dati.verifica_file(args.dati, nomi_dati)
        scenes, counts = f1_dati.scene_selezione(args.dati / "selezione.jsonl")
        ordine = {x: f1_dati.verifica_ordine(args.dati, scenes, c) for x, c in cfgs.items()}
        batches = dati.lotti(dati.ordine(scenes, cfg_a["seme"], cfg_a["epoche"]), cfg_a["esempi_per_passo"])
        esposizioni = sum(len(b) for b in batches)
        res["mix"] = {"cartella": str(args.dati), "manifest_sha256": dati_f1["manifest_sha256"], "file": dati_f1["file"],
                      "job_preparazione": dati_f1["job_preparazione"], "conteggi": counts, "ordine": ordine["A"],
                      "esposizioni": esposizioni, "passi": len(batches),
                      "sha256_flusso_completo": dati.sha256_bytes("\n".join(s for b in batches for s in b).encode())}
        dims = {s["scena"]: s["dimensioni"] for s in scenes}
        per_lotto = [sum((dims[n][0] // 32) * (dims[n][1] // 32) for n in b) for b in batches]
        res["mix"]["token_immagine_per_lotto"] = {
            "media_tutti": statistics.fmean(per_lotto), "media_collaudo": statistics.fmean(per_lotto[:PASSI_COLLAUDO]),
            "min": min(per_lotto), "max": max(per_lotto),
            "rapporto_tutti_su_collaudo": statistics.fmean(per_lotto) / statistics.fmean(per_lotto[:PASSI_COLLAUDO])}
        segna(None, "mix_57676_esposizioni_in_3605_passi", (esposizioni, len(batches)) == (ESPOSIZIONI, PASSI))
        segna(None, "stesso_ordine_registrato_nelle_sei_varianti", all(ordine[x] == ordine["A"] for x in VARIANTI))
        by_name = {s["scena"]: s for s in scenes}
        primi = [by_name[n] for b in batches[:PASSI_COLLAUDO] for n in b]
        pngs = dati.carica_png(args.dati / "png/addestramento.tar", primi)

        # encoder e decoder una volta, dal trainer (variante A); riferimenti di Violetto senza hook
        model0, processor, info0 = trainer.modello_reale(cfg_a, device, adapter=args.iniziali / "A", controlla_blocco=False)
        res["modello"] = info0
        lm, vision = model0.language_model, model0.vision
        dim_norm = int(vision.config.hidden_size)  # elementi di γ e β
        if ln:
            segna(None, "gamma_e_beta_da_1152_elementi", dim_norm == ELEMENTI_NORM)
        percorsi = (info0.get("violetto", "-"), info0.get("snapshot_encoder", "-"))
        siti = {int(k): v for k, v in lm.config.mudd_tap_idx.items()} if hasattr(lm.config, "mudd_tap_idx") else {}
        segna(None, "siti_mudd_di_violetto_24_e_47", {k: tuple(v) for k, v in siti.items()} == SITI_MUDD)
        sel = scegli_diagnostici(primi, pngs)
        rett, (s1, s2) = sel["rettangolare"], sel["due"]
        ex_rett = dati.esempio(processor, pngs[rett["scena"]], rett["domanda"], rett["risposta"], cfg_a["contratto"])
        ex_due = esempio_due_immagini(processor, pngs[s1["scena"]], pngs[s2["scena"]], DOMANDA_DUE_IMMAGINI,
                                      RISPOSTA_DUE_IMMAGINI, cfg_a["contratto"])
        diag = lotto_su(trainer.collate([ex_rett, ex_due]), device)
        prompt_due = esempio_due_immagini(processor, pngs[s1["scena"]], pngs[s2["scena"]], DOMANDA_DUE_IMMAGINI, None,
                                          cfg_a["contratto"])
        rows_l, images_l, _ = trainer.pacchetto_valutazione(PACCHETTO_LUNGO, args.dati, args.insiemi)
        lunga = max(rows_l, key=lambda r: (lambda g: g[0] * g[1])(patch_png(images_l[r["immagine"]])))
        prompt_lungo = dati.esempio(processor, images_l[lunga["immagine"]], lunga["domanda"], None, cfg_a["contratto"])
        latenza_in = {f: dati.esempio(processor, pngs[s["scena"]], s["domanda"], None, cfg_a["contratto"])
                      for f, s in sel["famiglie"].items()}
        latenza_in["plotqa_lungo"] = prompt_lungo
        testo = lotto_su({"input_ids": torch.as_tensor(esempio_testo(processor, DOMANDA_TESTO, cfg_a["contratto"]).input_ids,
                                                       dtype=torch.long)[None]}, device)
        res["ingressi_diagnostici"] = {
            "lotto": {"righe": 2, "token": list(diag["input_ids"].shape), "griglie": diag["spatial_shapes"].tolist(),
                      "token_immagine_per_riga": (diag["input_ids"] == trainer.IMAGE_PAD_ID).sum(1).tolist(),
                      "padding_per_riga": [int(diag["input_ids"].shape[1]) - len(e) for e in (ex_rett, ex_due)],
                      "scene": [rett["scena"], s1["scena"], s2["scena"]]},
            "plotqa_lungo": {"id": lunga["id"], "griglia": list(patch_png(images_l[lunga["immagine"]])),
                             "token_prompt": len(prompt_lungo)},
            "latenza": {k: len(v) for k, v in latenza_in.items()}, "testo_token": int(testo["input_ids"].shape[1])}
        segna(None, "lotto_diagnostico_con_griglia_rettangolare_padding_e_due_immagini",
              diag["spatial_shapes"].shape[0] == 3 and any(int(r) != int(c) for r, c in diag["spatial_shapes"].tolist())
              and len(ex_rett) != len(ex_due) and len(ex_due.grids) == 2)
        logit_trainer = {m: logit_su(model0, diag, m) for m in ("eval", "train")}
        model0.remove_hooks()
        del model0
        svuota()
        logit_testo_violetto = logit_su_lm(lm, testo)
        impronta_iniziale = {k: trainer.impronta_sintetica(trainer.impronta(m)) for k, m in
                             (("vision", vision), ("language_model", lm))}

        riferimenti: dict[str, dict] = {}
        checkpoint: dict[str, Path] = {}
        for x in VARIANTI:
            cfg = cfgs[x]
            pv = per_variante[x]
            print(f"=== variante {x}: principale {VARIANTI[x][0]}, rami {rami_json(x)}", flush=True)
            if ln:  # versione precedente, prima del modello nuovo (gli hook stanno sugli stessi encoder e decoder)
                m_old = costruisci(cfgs_prec[x], lm, vision, device, adapter=args.precedente_iniziali / x,
                                   controlla_blocco=True, percorsi=percorsi)
                prec_traccia = cattura(m_old, diag, "eval")
                prec_train = logit_su(m_old, diag, "train")
                m_old.load_adapter(str(ck_prec[x]))  # checkpoint del collaudo precedente, riletto col codice nuovo
                prec_ck = {m: logit_su(m_old, diag, m) for m in ("eval", "train")}
                m_old.remove_hooks()
                del m_old
                svuota()
            model = costruisci(cfg, lm, vision, device, adapter=args.iniziali / x, controlla_blocco=True, percorsi=percorsi)
            rami = [b for b, _ in model.aux]
            sd = FL.adapter_cpu(model)
            segna(x, "adapter_uguale_ai_pesi_iniziali", FL.adapter_uguali(sd, file_ini[x]))
            segna(x, "principale_e_delimitatori_uguali_al_32045", all(
                torch.equal(sd[k], file_ini["A"][k]) for k in file_ini["A"]))
            model.set_trainable("f1")
            trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
            pv["parametri_addestrabili"] = sum(p.numel() for _, p in trainable)
            pv["parametri_rami"] = {str(b): sum(p.numel() for p in model.aux_projectors[str(b)].parameters()) for b in rami}
            segna(x, "addestrabili_solo_adapter", {n for n, _ in trainable} == model.adapter_parameter_names())
            segna(x, "backbone_congelati", not any(p.requires_grad for p in lm.parameters())
                  and not any(p.requires_grad for p in vision.parameters()))
            opt, _, groups = trainer.costruisci_ottimizzatore(cfg, trainable, PASSI, device)
            eff = trainer.gruppi_effettivi(opt, trainable, groups)
            pv["gruppi_effettivi"] = eff
            matrici = sorted(trainer.matrici_adapter(rami_json(x)))  # i delimitatori (2, 1280) restano in AdamW
            segna(x, "ogni_tensore_in_un_solo_gruppo_e_normuon_sulle_matrici", eff["una_volta"] and sorted(
                n for n, o in groups.items() if o == "normuon") == matrici
                  and all(o == "adamw" for n, o in groups.items() if n not in matrici))
            segna(x, "gamma_e_beta_in_adamw_senza_weight_decay", eff["norm_apprese_in_adamw_senza_weight_decay"]
                  and sorted(eff["norm_apprese"]) == sorted(nomi_norm(x) if ln else []))
            del opt
            # estrazione in una passata e tracce al passo zero
            traccia = cattura(model, diag, "eval")
            pv["estrazione"] = estrazione_una_passata(model, traccia)
            segna(x, "estrazione_in_una_passata", pv["estrazione"]["ok"])
            pv["coerenza_mudd"] = coerenza_mudd(traccia)
            segna(x, "tap_del_mudd_coerenti_con_gli_stati", pv["coerenza_mudd"]["ok"])
            logit_train = logit_su(model, diag, "train")
            ref = RIFERIMENTO[x]
            if x == ref:
                riferimenti[x] = {"traccia": traccia, "eval": traccia["logits"], "train": logit_train}
                pv["ripetizione"] = {m: FL.diff_max(riferimenti[x][m], logit_su(model, diag, m)) for m in ("eval", "train")}
                if x == "A":
                    segna(x, "logit_uguali_al_modello_del_trainer", FL.uguali(traccia["logits"], logit_trainer["eval"])
                          and FL.uguali(logit_train, logit_trainer["train"]))
                segna(x, "logit_ripetibili", all(v == 0.0 for v in pv["ripetizione"].values()))
            else:
                conf = confronta_tracce(riferimenti[ref]["traccia"], traccia)
                pv["passo_zero"] = {"riferimento": ref, "eval": sintesi_traccia(conf),
                                    "train_logit": differenze(riferimenti[ref]["train"], logit_train, traccia["img_mask"])}
                uguali = (conf["logit"]["uguali"] and pv["passo_zero"]["train_logit"]["uguali"]
                          and conf["prima_uscita_diversa"] is None and conf["x0"]["uguali"]
                          and all(d["uguali"] for site in conf["mudd"].values() for d in site.values()))
                segna(x, f"passo_zero_logit_uguali_a_{ref}", uguali)
                if x in ("C", "F"):
                    segna(x, "pesi_iniziali_identici_alla_gemella",
                          FL.adapter_uguali(sd, riferimenti[{"C": "B", "F": "E"}[x]]["adapter"]))
                del conf
            if x in ("B", "E"):
                riferimenti[x] = {"adapter": sd}
            if ln:  # passo zero e checkpoint del 32110 contro la versione precedente
                conf = confronta_tracce(prec_traccia, traccia)
                vp = {"passo_zero": {"eval": sintesi_traccia(conf),
                                     "train_logit": differenze(prec_train, logit_train, traccia["img_mask"])}}
                segna(x, "passo_zero_logit_uguali_alla_versione_precedente",
                      conf["logit"]["uguali"] and vp["passo_zero"]["train_logit"]["uguali"]
                      and conf["prima_uscita_diversa"] is None and conf["x0"]["uguali"] and conf["embedding"]["uguali"]
                      and all(d["uguali"] for site in conf["mudd"].values() for d in site.values()))
                del conf, prec_traccia
                stato = estendi_stato(load_file(str(ck_prec[x] / ADAPTER_WEIGHTS)), nomi_norm(x), dim_norm)
                model.load_adapter_state(stato, str(ck_prec[x]))
                nuovi = {m: logit_su(model, diag, m) for m in ("eval", "train")}
                vp["checkpoint_precedente"] = {"cartella": str(ck_prec[x]),
                                               **{m: differenze(prec_ck[m], nuovi[m], traccia["img_mask"]) for m in nuovi}}
                segna(x, "checkpoint_precedente_esteso_con_gli_stessi_logit",
                      all(vp["checkpoint_precedente"][m]["uguali"] for m in nuovi))
                model.load_adapter_state(file_ini[x], str(args.iniziali / x))
                segna(x, "pesi_iniziali_ripristinati_dopo_il_confronto", FL.adapter_uguali(FL.adapter_cpu(model), file_ini[x]))
                pv["versione_precedente"] = vp
                del stato, nuovi, prec_ck
            # perturbazioni, un ramo alla volta
            pert = {}
            for b, dest in model.aux:
                with perturbato(model, [b]):
                    tp = cattura(model, diag, "eval")
                conf = confronta_tracce(traccia, tp)
                del tp
                esito = esito_perturbazione(model, b, dest, conf)
                pert[str(b)] = {"inserimento": dest, "controlli": esito, "differenze": sintesi_traccia(conf)}
                segna(x, f"perturbazione_ramo_{b}_{'fusione' if dest == AUX_INPUT else f'dopo_blocco_{dest}'}", esito["ok"])
            pv["perturbazioni"] = pert
            segna(x, "adapter_invariato_dopo_le_perturbazioni", FL.adapter_uguali(FL.adapter_cpu(model), file_ini[x]))
            del traccia
            # solo testo, cache contro forward completo, reiniezione una volta
            segna(x, "solo_testo_uguale_a_violetto", FL.uguali(logit_su(model, testo, "eval"), logit_testo_violetto))
            cache = {}
            reinj = sorted(d for _, d in model.aux if d != AUX_INPUT)
            for nome, ex in (("due_immagini", prompt_due), ("plotqa_lungo", prompt_lungo)):
                senza_residui = parita_cache(model, ex, device)
                with perturbato(model, rami, sigma=SIGMA_CACHE):
                    p = parita_cache(model, ex, device)
                p["senza_residui"] = {k: senza_residui[k] for k in ("diff_max", "diff_media", "token_diversi",
                                                                    "token_diversi_quasi_pareggi")}
                n_img = p["token_immagine_prompt"]
                p["reiniezioni_una_volta_nel_prefill"] = all(
                    sorted(r[0] for r in p[k]) == reinj and all(r[1] == n_img for r in p[k])
                    for k in ("reiniezioni_generazione", "reiniezioni_forward"))
                seq = torch.tensor([p["sequenza"]], device=device)
                if rami:  # effetto della perturbazione sugli stessi passi: la parità deve discriminarlo
                    b = {k: v.to(device) for k, v in left_pad([ex]).items()}
                    with torch.no_grad():
                        model.eval()
                        o = model(input_ids=seq, pixel_values=b.get("pixel_values"),
                                  pixel_attention_mask=b.get("pixel_attention_mask"), spatial_shapes=b.get("spatial_shapes"))
                        senza = model.logits(o.hidden_states)[0, p["token_prompt"] - 1: p["token_prompt"] - 1 + p["passi"]].float().cpu()
                    p["effetto_perturbazione_max"] = float((senza - p["logit_cache"]).abs().max())
                    p["discrimina"] = p["effetto_perturbazione_max"] >= 4 * p["diff_max"]
                p.pop("logit_cache")
                p.pop("sequenza")
                cache[nome] = p
                # «discrimina» (effetto dei residui ≥ 4 volte la differenza fra i due percorsi) si registra soltanto
                segna(x, f"cache_contro_forward_{nome}", p["entro_tolleranza"] and p["token_uguali_salvo_quasi_pareggi"]
                      and p["reiniezioni_una_volta_nel_prefill"])
            pv["cache"] = cache
            segna(x, "adapter_invariato_prima_dei_passi", FL.adapter_uguali(FL.adapter_cpu(model), file_ini[x]))
            # latenze sugli stessi ingressi
            pv["latenza"] = latenze(model, latenza_in, device, decodifica="plotqa_lungo")
            svuota()
            # PASSI_COLLAUDO passi del trainer
            run_dir = args.out / "trainer" / x
            run_dir.mkdir(parents=True)
            model.reinjection_log.clear()
            out = trainer.addestra(model, processor, scenes, pngs, cfg, run_dir, device, max_passi=PASSI_COLLAUDO,
                                   log=lambda s: print(s, flush=True))
            passi = dati.leggi_jsonl(run_dir / "passi.jsonl")
            pv["trainer"] = {"ok": out["ok"], "congelati_identici": out["congelati_identici"],
                             "impronta_iniziale_uguale_al_file": out["impronta_addestrabili_iniziale"] == ini[x]["impronta_tensori"],
                             "passi": len(passi), "gruppi_effettivi": out["gruppi_effettivi"],
                             "reiniezioni_per_blocco": {str(d): sum(1 for r in model.reinjection_log if r[0] == d) for d in reinj}}
            segna(x, "trainer_passi_conformi", out["ok"] and all(out["congelati_identici"].values())
                  and pv["trainer"]["impronta_iniziale_uguale_al_file"] and len(passi) == PASSI_COLLAUDO)
            segna(x, "una_reiniezione_per_passo_e_blocco", all(v == PASSI_COLLAUDO for v in pv["trainer"]["reiniezioni_per_blocco"].values()))
            pv["gradienti"] = analisi_passi(passi, cfg, rami)
            segna(x, "gradienti_e_aggiornamenti_attesi", pv["gradienti"]["ok"])
            pv["tempi"] = tempi_passi(passi)
            segna(x, "nessun_gradiente_nei_backbone", all(p.grad is None for p in lm.parameters())
                  and all(p.grad is None for p in vision.parameters()))
            # checkpoint multilivello: logit prima e dopo la ricarica in un modello nuovo
            ck = trainer.ultimo_checkpoint(run_dir)
            checkpoint[x] = ck
            vl_ck = json.loads((ck / ADAPTER_CONFIG).read_text(encoding="utf-8"))
            prima = logit_su(model, diag, "eval")
            addestrato = FL.adapter_cpu(model)
            if ln:  # γ e β dopo i passi, salvati nel checkpoint
                tensori_ck = set(load_file(str(ck / ADAPTER_WEIGHTS)))
                pv["norm_apprese_dopo_i_passi"] = {
                    n: {"elementi": addestrato[n].numel(),
                        "elementi_cambiati": int((addestrato[n] != (1.0 if n.endswith(".weight") else 0.0)).sum()),
                        "scarto_max": float((addestrato[n] - (1.0 if n.endswith(".weight") else 0.0)).abs().max())}
                    for n in nomi_norm(x)}
                segna(x, "gamma_e_beta_cambiati_e_nel_checkpoint",
                      all(v["elementi_cambiati"] > 0 for v in pv["norm_apprese_dopo_i_passi"].values())
                      and set(nomi_norm(x)) <= tensori_ck)
            model.remove_hooks()
            del model
            svuota()
            nuovo = costruisci(cfg, lm, vision, device, adapter=ck, controlla_blocco=True, percorsi=percorsi)
            dopo = logit_su(nuovo, diag, "eval")
            pv["checkpoint"] = {"cartella": str(ck), "vl_config_rami": vl_ck.get("vision_aux"),
                                "vl_config_blocco": vl_ck.get("vision_feature_block"),
                                "tensori": sorted(load_file(str(ck / ADAPTER_WEIGHTS))), "diff_logit": FL.diff_max(prima, dopo)}
            segna(x, "checkpoint_multilivello_ricaricato_con_gli_stessi_logit",
                  FL.uguali(prima, dopo) and FL.adapter_uguali(FL.adapter_cpu(nuovo), addestrato)
                  and (vl_ck.get("vision_aux") or []) == rami_json(x) and vl_ck.get("vision_feature_block") == VARIANTI[x][0])
            # tempo di generazione su campioni dei pacchetti (A e D)
            if x == RIFERIMENTO[x]:
                camp = {}
                for nome in PACCHETTI_TEMPO:
                    rows, images, _ = trainer.pacchetto_valutazione(nome, args.dati, args.insiemi)
                    passo = max(1, len(rows) // RIGHE_TEMPO)
                    sample = rows[::passo][:RIGHE_TEMPO]
                    _, info = trainer.predici_misurato(nuovo, processor, sample, images, cfg, device)
                    camp[nome] = {"righe": len(sample), "secondi": info["secondi"],
                                  "secondi_per_riga": info["secondi"] / len(sample),
                                  "token_generati_totali": info["token_generati_totali"], "senza_eos": info["senza_eos"]}
                pv["campione_generazione"] = camp
            nuovo.remove_hooks()
            del nuovo
            if x == "C":
                riferimenti.pop("A", None)
            svuota()
            pronta = not pronte[x]
            pv["pronta"] = pronta
            print(f"variante {x}: {'pronta' if pronta else 'non pronta: ' + ', '.join(pronte[x])}", flush=True)

        # rifiuto dei checkpoint delle altre varianti
        rifiuti = {}
        for x in VARIANTI:
            m = costruisci(cfgs[x], lm, vision, device, percorsi=percorsi)
            for y in VARIANTI:
                if y != x:
                    rifiuti[f"{x}_rifiuta_{y}"] = FL.raises(lambda m=m, y=y: m.load_adapter(str(checkpoint[y])), ValueError)
            if ln:
                rifiuti[f"{x}_rifiuta_il_checkpoint_della_serie_1"] = FL.raises(
                    lambda m=m, x=x: m.load_adapter(str(ck_prec[x])), ValueError)
            m.remove_hooks()
            del m
            if ln:
                m = costruisci(cfgs_prec[x], lm, vision, device, percorsi=percorsi)
                rifiuti[f"{x}_serie_1_rifiuta_il_checkpoint_nuovo"] = FL.raises(
                    lambda m=m, x=x: m.load_adapter(str(checkpoint[x])), ValueError)
                m.remove_hooks()
                del m
        res["rifiuti"] = rifiuti
        segna(None, "ogni_variante_rifiuta_i_checkpoint_delle_altre", all(rifiuti.values()))
        impronta_finale = {k: trainer.impronta_sintetica(trainer.impronta(m)) for k, m in
                           (("vision", vision), ("language_model", lm))}
        res["impronta_congelati"] = {"inizio": impronta_iniziale, "fine": impronta_finale}
        segna(None, "encoder_e_decoder_identici_a_fine_collaudo", impronta_iniziale == impronta_finale)

        # stima dei costi
        righe = {}
        for nome in sorted(set(cfg_a["valutazioni_intermedie"]) | set(cfg_a["valutazioni_finali"])):
            righe[nome] = len(trainer.pacchetto_valutazione(nome, args.dati, args.insiemi)[0])
        livello = {b: tempi_livello(args.tempi_livello / r) for b, r in RAMO_TEMPI.items()}
        res["tempi_confronto_fra_livelli"] = livello
        stime = {}
        for x in VARIANTI:
            ref = RIFERIMENTO[x]
            delta = statistics.fmean(per_variante[x]["latenza"][k]["mediana_s"] - per_variante[ref]["latenza"][k]["mediana_s"]
                                     for k in latenza_in)
            stime[x] = stima_ore(cfgs[x], righe, per_variante[x]["tempi"], livello[VARIANTI[x][0]],
                                 per_variante[x].get("campione_generazione"), per_variante[ref].get("campione_generazione"),
                                 prefill_delta_s=delta,
                                 rapporto_token=res["mix"]["token_immagine_per_lotto"]["rapporto_tutti_su_collaudo"])
            per_variante[x]["stima"] = stime[x]
        res["righe_dei_pacchetti"] = righe
        res["tabella"] = {x: {"principale": VARIANTI[x][0], "rami": rami_json(x),
                              "parametri_addestrabili": per_variante[x]["parametri_addestrabili"],
                              "memoria_picco_gib": per_variante[x]["tempi"]["memoria_picco_gib"],
                              "s_passo_mediana": per_variante[x]["tempi"]["mediana_s"],
                              "s_passo_min_max": [per_variante[x]["tempi"]["min_s"], per_variante[x]["tempi"]["max_s"]],
                              "prefill_s": {k: v["mediana_s"] for k, v in per_variante[x]["latenza"].items() if k != "decodifica"},
                              "decodifica_s_per_token": per_variante[x]["latenza"]["decodifica"]["s_per_token"],
                              "ore_stimate": stime[x]["ore"], "pronta": per_variante[x]["pronta"],
                              "blocchi": pronte[x]} for x in VARIANTI}
    except Exception as exc:
        res["errore"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    comuni = [k for k, v in controlli.items() if not v and not any(k.startswith(f"{x}_") for x in VARIANTI)]
    if comuni or "errore" in res or set(per_variante) != {x for x in VARIANTI if "pronta" in per_variante[x]}:
        for x in VARIANTI:
            if comuni:
                pronte[x].append("controlli comuni falliti: " + ", ".join(comuni))
            if "pronta" not in per_variante[x]:
                pronte[x].append("collaudo interrotto prima della fine della variante")
            per_variante[x]["pronta"] = not pronte[x]
            if "tabella" in res:
                res["tabella"][x].update(pronta=not pronte[x], blocchi=pronte[x])
    res["per_variante"] = per_variante
    res["controlli"] = controlli
    res["non_pronte"] = {x: v for x, v in pronte.items() if v}
    res["durata_s"] = round(time.time() - t0, 1)
    res["esito"] = "conforme" if controlli and all(controlli.values()) and "errore" not in res else "non conforme"
    provenance.write_new_json(args.out / "collaudo.json", res)
    print(json.dumps({"controlli_falliti": [k for k, v in controlli.items() if not v], "errore": res.get("errore"),
                      "tabella": res.get("tabella")}, ensure_ascii=False, indent=1, default=str))
    print(f"ESITO: {res['esito']} ({res['durata_s']} s) -> {args.out / 'collaudo.json'}", flush=True)
    return 0 if res["esito"] == "conforme" else 1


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
    c = sub.add_parser("collaudo")
    c.add_argument("--serie", choices=tuple(NORM_SERIE), default=NOME)
    c.add_argument("--precedente-iniziali", type=Path, help=f"serie {NOME_LN}: outputs/{NOME}/iniziale")
    c.add_argument("--precedente-collaudo", type=Path, help=f"serie {NOME_LN}: outputs/{NOME}/collaudo-32110")
    c.add_argument("--configs", type=Path, required=True, help="config/runs")
    c.add_argument("--iniziali", type=Path, required=True, help=f"outputs/{NOME}/iniziale")
    c.add_argument("--dati", type=Path, required=True, help="data/f1/mm-1")
    c.add_argument("--insiemi", type=Path, required=True, help="data/pilota-1/insiemi-1")
    c.add_argument("--tempi-livello", type=Path, required=True, help="outputs/f1-livello-1 (run 32047-32049)")
    c.add_argument("--out", type=Path, required=True)
    sc = sub.add_parser("scala")
    sc.add_argument("--configs", type=Path, required=True, help="config/runs")
    sc.add_argument("--iniziali", type=Path, required=True, help=f"outputs/{NOME}/iniziale")
    sc.add_argument("--dati", type=Path, required=True, help="data/f1/mm-1")
    sc.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "collaudo" and args.serie == NOME_LN and not (args.precedente_iniziali and args.precedente_collaudo):
        ap.error(f"collaudo della serie {NOME_LN}: servono --precedente-iniziali e --precedente-collaudo")
    if args.cmd == "configura":
        return cmd_configura(args)
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("f1_architetture.py inizializza, estendi, collaudo e scala vanno eseguiti in un job SLURM")
    if args.cmd == "inizializza":
        return cmd_inizializza(args)
    if args.cmd == "estendi":
        return cmd_estendi(args)
    if args.cmd == "scala":
        return cmd_scala(args)
    import torch

    if not torch.cuda.is_available():
        sys.exit("CUDA non disponibile")
    return cmd_collaudo(args)


if __name__ == "__main__":
    sys.exit(main())
