#!/usr/bin/env python3
"""Trainer comune ai tre encoder del pilota 1 (docs/SCHEDA_PILOTA_1.md §8): SigLIP2 so400m NaFlex, Kanana-2 medium e
Kanana-2 tiny con lo stesso Violetto, sugli insiemi del job 31880. Riusa il percorso del passo tecnico del job 31878
(scripts/pilota1_minibatch.py): LimiteVLProcessor con patch_order=model.patch_order, max_patches = patch esatte
dell'immagine, PackedCollator con un esempio per riga, set_trainable("f1"), AdamW sui soli parametri addestrabili.

**Scelte comuni del primo confronto** (la config le dichiara e il manifest le registra):
- risoluzione nativa, ordine delle patch proprio di ogni encoder;
- encoder congelato in FP32 (`vision_precision: "fp32"`), Violetto congelato in BF16;
- proiettore 2x2 + MLP (4C -> 2560 -> 1280) nuovo per ogni run, col seme della config, più le righe addestrabili di
  <|vision_start|> e <|vision_end|> inizializzate da Violetto;
- `projector_input_norm: "layernorm"`: la stessa LayerNorm per patch, senza parametri appresi, prima del 2x2
  (modeling.PixelShuffleProjector), scelta sperimentale comune ai tre encoder.

**Dati.** Solo le scene di `insieme == "addestramento"` di coppie.jsonl, filtrate prima di costruire o mescolare i lotti
(limite_vl.pilota1_dati), coi PNG di png/addestramento.tar verificati sugli sha256 registrati e i file sugli sha256 del
manifest degli insiemi. Le scene effettivamente usate si scrivono in consumati.tsv e a fine run si verificano: tutte di
addestramento, ciascuna una volta per epoca.

**Valutazione.** `predici` dà al modello solo immagine e domanda di valutazione/<insieme>/ingressi.jsonl (o
ingressi_neutri.jsonl per il controllo T2) e scrive predizioni con l'ID opaco e il testo generato. La chiave non si
apre: il punteggio si calcola dopo, con scripts/pilota1_punteggio.py. Il riservato richiede --conferma-riservato.

Sottocomandi:
- `addestra --config C --insiemi D --out RUN [--riprendi]`: training con checkpoint ogni `checkpoint_ogni_passi` passi e
  alla fine (adapter, ottimizzatore, schedule, passo), ripresa dall'ultimo checkpoint; a fine run, se la config lo
  chiede, predizioni sullo sviluppo e sulle sue immagini neutre;
- `predici --run RUN --insiemi D --insieme sviluppo|riservato [--neutre] --out FILE`;
- `predici --run RUN --pacchetto DIR --out FILE`: stesse regole su un pacchetto diagnostico (ingressi.jsonl e
  immagini.tar in DIR), con gli sha256 registrati nel manifest.json della cartella madre, che deve essere conforme
  (scripts/pilota1_coords_varianti.py prepara).

**Formato F1** (`limite-vl-f1/1`, docs/SCHEDA_PILOTA_1.md §11): `addestra --config C --dati F1 --insiemi D --out RUN`.
Le scene vengono dalla selezione del mix (limite_vl.f1_dati, scripts/f1_mix.py prepara) invece che dagli insiemi del
pilota; ordine, lotti, parametri addestrabili, congelamento e registri sono gli stessi. In più:
- checkpoint anche ai passi di `valuta_ai_passi`;
- dopo quei checkpoint, predizioni sui pacchetti di `valutazioni_intermedie`; dopo il checkpoint finale, su quelli di
  `valutazioni_finali`. I pacchetti F1 stanno nella cartella F1, quelli del pilota (`pilota-sviluppo`,
  `pilota-sviluppo-neutre`) negli insiemi del job 31880. Le predizioni vanno in predizioni/<pacchetto>-passo-<passo>.jsonl;
  un file già completo non si rifà, quindi una ripresa completa solo quelle mancanti. Le chiavi non si aprono: il
  punteggio si calcola dopo, con scripts/f1_punteggio.py.

**Formato F1/2** (`limite-vl-f1/2`, continuazione del primo run F1): come F1, più due blocchi.
- `ottimizzatore`: {"tipo": "adamw"} (AdamW su tutti i tensori addestrabili, lo stesso codice e lo stesso checkpoint
  dei formati precedenti, che restano in AdamW) oppure {"tipo": "normuon", "normuon": {...}}: NorMuon
  (limite_vl.optim.normuon, Algoritmo 1 del report di Violetto) sui tensori elencati per nome, che devono essere
  matrici addestrabili, e AdamW con lr, betas, eps e weight decay della config sugli altri. Ogni tensore addestrabile
  compare esattamente una volta; una LambdaLR per ottimizzatore con la stessa funzione; clipping globale su tutti i
  tensori prima dei due passi; checkpoint e ripresa con lo stato di entrambi.
- `inizializzazione`: sha256 di vl_adapter.safetensors dei pesi iniziali, passati con `--parti-da`. Il run parte da
  quei pesi con ottimizzatore e schedule nuovi; una ripresa (`--riprendi`) parte invece dall'ultimo checkpoint del run,
  con gli stati salvati. La selezione è nel formato 2 (limite_vl.f1_dati) e il flusso dei lotti deve essere quello
  registrato dalla preparazione (`ordine` nel manifest dei dati).
Per ogni passo passi.jsonl registra anche, per tensore, il learning rate del suo gruppo, ||ΔW||_F, ||W||_F prima del
passo e il loro rapporto, e il tempo di clipping e ottimizzatore.

**Formato F1/3** (`limite-vl-f1/3`, confronto fra livelli di SigLIP2, scheda §15): come F1/2, più `vision_feature_block`,
l'indice da zero del blocco di SigLIP2 la cui uscita, dopo la post_layernorm congelata, alimenta il proiettore
(VLConfig.vision_feature_block; 26 = ultimo blocco di SO400M, il percorso storico). Il modello si costruisce con quel
blocco in training, ripresa e `predici`; i checkpoint lo registrano in vl_config.json e load_adapter rifiuta un
checkpoint di un altro blocco. I pesi iniziali di `--parti-da`, comuni ai rami, hanno il blocco nullo o uguale.

Ogni job scrive manifest-<job>.json ed esito-<job>.json nella cartella del run. Solo in un job GPU; le funzioni si
provano su CPU con modelli finti in tests/test_pilota1_addestramento.py e sui dati veri in scripts/pilota1_percorso_cpu.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from limite_vl import f1_dati  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402
from limite_vl import provenance  # noqa: E402
from limite_vl.collator import PackedCollator  # noqa: E402
from limite_vl.processing import IGNORE, IMAGE_PAD_ID  # noqa: E402

FORMATO_CONFIG = "pilota1-addestramento/1"
FORMATO_F1 = "limite-vl-f1/1"
FORMATO_F1_2 = "limite-vl-f1/2"
FORMATO_F1_3 = "limite-vl-f1/3"
CONFIG = {  # chiave -> tipo; tutte obbligatorie, nessuna in più
    "formato": str, "encoder": str, "seme": int, "epoche": int, "esempi_per_passo": int, "lr": float,
    "warmup_passi": int, "schedule": str, "betas": list, "eps": float, "weight_decay": float, "grad_clip": float,
    "contratto": str, "risoluzione": str, "vision_precision": str, "projector_input_norm": str,
    "checkpoint_ogni_passi": int, "max_nuovi_token": int, "generazione_batch": int, "valuta_sviluppo_alla_fine": bool}
CONFIG_F1 = {**{k: v for k, v in CONFIG.items() if k != "valuta_sviluppo_alla_fine"},
             "valuta_ai_passi": list, "valutazioni_intermedie": list, "valutazioni_finali": list}
# limite-vl-f1/2: come F1, più l'ottimizzatore e i pesi iniziali. lr, betas, eps e weight_decay restano quelli di
# AdamW, che nel ramo NorMuon ottimizza i tensori non elencati in ottimizzatore.normuon.tensori.
CONFIG_F1_2 = {**CONFIG_F1, "ottimizzatore": dict, "inizializzazione": dict}
# limite-vl-f1/3: come F1/2, più il blocco di SigLIP2 che alimenta il proiettore (scheda §15).
CONFIG_F1_3 = {**CONFIG_F1_2, "vision_feature_block": int}
SCHEMI = {FORMATO_CONFIG: CONFIG, FORMATO_F1: CONFIG_F1, FORMATO_F1_2: CONFIG_F1_2, FORMATO_F1_3: CONFIG_F1_3}
FORMATI_F1 = (FORMATO_F1, FORMATO_F1_2, FORMATO_F1_3)
FORMATI_INIZIALIZZAZIONE = (FORMATO_F1_2, FORMATO_F1_3)  # ottimizzatore, pesi iniziali e ordine registrato
# Blocchi dell'encoder per vision_feature_block (num_hidden_layers dello snapshot, ricontrollato sul modello costruito).
BLOCCHI_ENCODER = {"siglip2": 27}
OTTIMIZZATORI = ("adamw", "normuon")
CAMPI_NORMUON = {"tensori": list, "lr": float, "momentum": float, "beta2": float, "weight_decay": float, "reduce": str,
                 "shape_lr_mult": bool}
CAMPI_INIZIALIZZAZIONE = {"adapter_sha256": str, "origine": str}
ENCODER = ("siglip2", "kanana-medium", "kanana-tiny")
SCHEDULE = ("costante", "coseno")
FILE_INSIEMI = ("coppie.jsonl", "png/addestramento.tar")
CHECKPOINT_DIR = "checkpoint"
ULTIMO = "ULTIMO"


# ---------------------------------------------------------------- config e dati

def carica_config(path: Path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    return valida_config(cfg)


def valida_config(cfg: dict) -> dict:
    schema = SCHEMI.get(cfg.get("formato"))
    if schema is None:
        raise ValueError(f"config: formato {cfg.get('formato')!r}, atteso uno di {sorted(SCHEMI)}")
    missing, extra = sorted(set(schema) - set(cfg)), sorted(set(cfg) - set(schema))
    if missing or extra:
        raise ValueError(f"config: mancano {missing}, in più {extra}")
    for k, t in schema.items():
        ok = isinstance(cfg[k], (int, float)) and not isinstance(cfg[k], bool) if t is float else isinstance(cfg[k], t)
        if t is int and isinstance(cfg[k], bool):
            ok = False
        if not ok:
            raise ValueError(f"config: {k}={cfg[k]!r} non è {t.__name__}")
    from limite_vl.modeling import PROJECTOR_NORMS

    checks = {"formato": cfg["formato"] in SCHEMI, "encoder": cfg["encoder"] in ENCODER,
              "schedule": cfg["schedule"] in SCHEDULE, "contratto": cfg["contratto"] in dati.CONTRATTI,
              "risoluzione": cfg["risoluzione"] == "nativa", "vision_precision": cfg["vision_precision"] in ("fp32", "tf32", "bf16"),
              "projector_input_norm": cfg["projector_input_norm"] in PROJECTOR_NORMS,
              "betas": len(cfg["betas"]) == 2, "epoche": cfg["epoche"] >= 1, "esempi_per_passo": cfg["esempi_per_passo"] >= 1,
              "checkpoint_ogni_passi": cfg["checkpoint_ogni_passi"] >= 1, "lr": cfg["lr"] > 0}
    if cfg["formato"] in FORMATI_F1:
        steps = cfg["valuta_ai_passi"]
        known = set(f1_dati.PACCHETTI_F1) | set(f1_dati.PACCHETTI_PILOTA)
        checks["valuta_ai_passi"] = (all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in steps)
                                     and steps == sorted(set(steps)))
        for k in ("valutazioni_intermedie", "valutazioni_finali"):
            checks[k] = (all(x in known for x in cfg[k]) and len(set(cfg[k])) == len(cfg[k]))
    if cfg["formato"] in FORMATI_INIZIALIZZAZIONE:
        checks.update(_controlli_ottimizzatore(cfg["ottimizzatore"]))
        ini = cfg["inizializzazione"]
        checks["inizializzazione"] = (set(ini) == set(CAMPI_INIZIALIZZAZIONE)
                                      and all(isinstance(ini[k], t) for k, t in CAMPI_INIZIALIZZAZIONE.items())
                                      and len(ini["adapter_sha256"]) == 64
                                      and set(ini["adapter_sha256"]) <= set("0123456789abcdef"))
    if cfg["formato"] == FORMATO_F1_3:
        checks["vision_feature_block"] = (cfg["encoder"] in BLOCCHI_ENCODER
                                          and 0 <= cfg["vision_feature_block"] < BLOCCHI_ENCODER[cfg["encoder"]])
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        raise ValueError(f"config: valori non ammessi per {bad}")
    return cfg


def _controlli_ottimizzatore(spec: dict) -> dict[str, bool]:
    """Blocco `ottimizzatore` di limite-vl-f1/2: {"tipo": "adamw"} oppure {"tipo": "normuon", "normuon": {...}} con
    tutte e sole le chiavi di CAMPI_NORMUON."""
    tipo = spec.get("tipo")
    out = {"ottimizzatore.tipo": tipo in OTTIMIZZATORI,
           "ottimizzatore.chiavi": set(spec) == ({"tipo"} if tipo == "adamw" else {"tipo", "normuon"})}
    if tipo == "normuon" and isinstance(spec.get("normuon"), dict):
        nm = spec["normuon"]
        typed = set(nm) == set(CAMPI_NORMUON) and all(
            (isinstance(nm[k], (int, float)) and not isinstance(nm[k], bool)) if t is float else isinstance(nm[k], t)
            for k, t in CAMPI_NORMUON.items())
        out["ottimizzatore.normuon"] = typed and (
            nm["lr"] > 0 and 0 <= nm["momentum"] < 1 and 0 <= nm["beta2"] < 1 and nm["weight_decay"] >= 0
            and nm["reduce"] in ("auto", "cols", "rows") and len(nm["tensori"]) > 0
            and len(set(nm["tensori"])) == len(nm["tensori"]) and all(isinstance(x, str) for x in nm["tensori"]))
    elif tipo == "normuon":
        out["ottimizzatore.normuon"] = False
    return out


def verifica_file_insiemi(insiemi: Path, nomi=FILE_INSIEMI) -> dict:
    """sha256 dei file usati uguali a quelli del manifest degli insiemi (campo file)."""
    manifest = json.loads((insiemi / "manifest.json").read_text(encoding="utf-8"))
    recorded = {f["file"]: f["sha256"] for f in manifest["file"]}
    out = {"manifest_sha256": provenance.sha256_file(insiemi / "manifest.json"), "job_insiemi": manifest.get("job_id"),
           "file": {}}
    for name in nomi:
        digest = provenance.sha256_file(insiemi / name)
        if recorded.get(name) != digest:
            raise ValueError(f"{name}: sha256 {digest[:16]} diverso dal manifest degli insiemi")
        out["file"][name] = digest
    return out


def lr_lambda(cfg: dict, total: int):
    warm = cfg["warmup_passi"]

    def f(step: int) -> float:
        if warm and step < warm:
            return (step + 1) / warm
        if cfg["schedule"] == "costante":
            return 1.0
        progress = (step - warm) / max(1, total - warm)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return f


class OttimizzatoreComposto:
    """Più ottimizzatori torch avanzati insieme a ogni passo (ramo NorMuon: NorMuon sulle matrici, AdamW sul resto).
    state_dict e load_state_dict per nome: una ripresa recupera lo stato di tutti."""

    def __init__(self, ottimizzatori: dict[str, torch.optim.Optimizer]):
        self.ottimizzatori = dict(ottimizzatori)

    @property
    def param_groups(self) -> list[dict]:
        return [g for o in self.ottimizzatori.values() for g in o.param_groups]

    def step(self) -> None:
        for o in self.ottimizzatori.values():
            o.step()

    def zero_grad(self, set_to_none: bool = True) -> None:
        for o in self.ottimizzatori.values():
            o.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict:
        return {"composto": {k: o.state_dict() for k, o in self.ottimizzatori.items()}}

    def load_state_dict(self, state: dict) -> None:
        parts = state.get("composto") if isinstance(state, dict) else None
        if not isinstance(parts, dict) or set(parts) != set(self.ottimizzatori):
            raise ValueError(f"stato dell'ottimizzatore con parti {sorted(parts or [])}, attese {sorted(self.ottimizzatori)}")
        for k, o in self.ottimizzatori.items():
            o.load_state_dict(parts[k])


class ScheduleComposto:
    """Una LambdaLR per ottimizzatore, con la stessa funzione: stessa forma della schedule per tutti i gruppi."""

    def __init__(self, schedule: dict[str, torch.optim.lr_scheduler.LambdaLR]):
        self.schedule = dict(schedule)

    def step(self) -> None:
        for s in self.schedule.values():
            s.step()

    def state_dict(self) -> dict:
        return {"composto": {k: s.state_dict() for k, s in self.schedule.items()}}

    def load_state_dict(self, state: dict) -> None:
        parts = state.get("composto") if isinstance(state, dict) else None
        if not isinstance(parts, dict) or set(parts) != set(self.schedule):
            raise ValueError(f"stato della schedule con parti {sorted(parts or [])}, attese {sorted(self.schedule)}")
        for k, s in self.schedule.items():
            s.load_state_dict(parts[k])


def gruppi_ottimizzatore(cfg: dict, trainable: list[tuple[str, torch.nn.Parameter]]) -> dict[str, str]:
    """nome del tensore -> ottimizzatore ("adamw" o "normuon"). Senza blocco `ottimizzatore` (formati precedenti) tutto
    in AdamW. Ogni tensore addestrabile compare esattamente una volta; i tensori di NorMuon devono essere matrici
    addestrabili e presenti per nome."""
    spec = cfg.get("ottimizzatore", {"tipo": "adamw"})
    names = [n for n, _ in trainable]
    if len(set(names)) != len(names):
        raise RuntimeError(f"tensori addestrabili con nomi ripetuti: {names}")
    if spec["tipo"] == "adamw":
        return {n: "adamw" for n in names}
    muon = spec["normuon"]["tensori"]
    shapes = {n: tuple(p.shape) for n, p in trainable}
    unknown = sorted(set(muon) - set(names))
    not_2d = sorted(n for n in muon if n in shapes and len(shapes[n]) != 2)
    if unknown or not_2d or len(set(muon)) != len(muon):
        raise RuntimeError(f"tensori di NorMuon non validi: sconosciuti {unknown}, non 2D {not_2d}, elenco {muon}")
    out = {n: ("normuon" if n in set(muon) else "adamw") for n in names}
    if sorted(out) != sorted(names) or sum(v == "normuon" for v in out.values()) != len(muon):
        raise RuntimeError("assegnazione dei tensori agli ottimizzatori incoerente")
    return out


def costruisci_ottimizzatore(cfg: dict, trainable: list[tuple[str, torch.nn.Parameter]], total: int, device):
    """(ottimizzatore, schedule, assegnazione). Solo AdamW: torch.optim.AdamW e LambdaLR come nei run precedenti, con lo
    stesso formato del checkpoint. Con NorMuon: NorMuon sulle matrici elencate, AdamW (stessi lr, betas, eps, weight
    decay e fused del ramo AdamW) sugli altri tensori, una LambdaLR per ottimizzatore con la stessa funzione."""
    groups = gruppi_ottimizzatore(cfg, trainable)
    fused = torch.device(device).type == "cuda"
    adam_kw = dict(lr=cfg["lr"], betas=tuple(cfg["betas"]), eps=cfg["eps"], weight_decay=cfg["weight_decay"], fused=fused)
    lam = lr_lambda(cfg, total)
    if all(v == "adamw" for v in groups.values()):
        opt = torch.optim.AdamW([p for _, p in trainable], **adam_kw)
        return opt, torch.optim.lr_scheduler.LambdaLR(opt, lam), groups
    from limite_vl.optim.normuon import NorMuon

    nm = cfg["ottimizzatore"]["normuon"]
    by_name = dict(trainable)
    muon = NorMuon([by_name[n] for n in nm["tensori"]], lr=nm["lr"], momentum=nm["momentum"], beta2=nm["beta2"],
                   weight_decay=nm["weight_decay"], reduce=nm["reduce"], shape_lr_mult=nm["shape_lr_mult"])
    adam = torch.optim.AdamW([p for n, p in trainable if groups[n] == "adamw"], **adam_kw)
    opt = OttimizzatoreComposto({"normuon": muon, "adamw": adam})
    sched = ScheduleComposto({k: torch.optim.lr_scheduler.LambdaLR(o, lam) for k, o in opt.ottimizzatori.items()})
    return opt, sched, groups


def lr_per_tensore(opt, trainable: list[tuple[str, torch.nn.Parameter]]) -> dict[str, float]:
    """Learning rate del gruppo che contiene ciascun tensore, al passo corrente (dopo la schedule)."""
    by_id = {id(p): g["lr"] for g in opt.param_groups for p in g["params"]}
    return {n: float(by_id[id(p)]) for n, p in trainable}


def descrivi_gruppi(opt, trainable: list[tuple[str, torch.nn.Parameter]], groups: dict[str, str]) -> list[dict]:
    """Gruppi effettivi: ottimizzatore, nome, forma, numero di elementi e iperparametri del gruppo di ogni tensore."""
    by_id = {}
    for g in opt.param_groups:
        hyper = {k: (list(v) if isinstance(v, tuple) else v) for k, v in g.items() if k != "params"}
        for p in g["params"]:
            by_id[id(p)] = hyper
    return [{"tensore": n, "ottimizzatore": groups[n], "forma": list(p.shape), "elementi": p.numel(),
             "dtype": str(p.dtype), "iperparametri": by_id[id(p)]} for n, p in trainable]


def collate(examples: list) -> dict:
    """Un esempio per riga, come il passo del job 31878."""
    return PackedCollator(max(len(e) for e in examples))([[e] for e in examples])


def tensori_di_stato(module: torch.nn.Module, completa: bool = False) -> list[tuple[str, torch.Tensor]]:
    """Parametri e buffer persistenti (lo stato del modello, come in state_dict); con completa=True anche i buffer non
    persistenti. Quelli di Violetto (`_inference_*`) sono costanti bf16 derivate dai pesi: train() li azzera ed eval()
    li ricalcola sul dispositivo corrente, quindi dipendono dalla modalità e non sono pesi (collaudo GPU, job 31905)."""
    out = list(module.named_parameters())
    for prefix, sub in module.named_modules():
        skip = set() if completa else set(getattr(sub, "_non_persistent_buffers_set", ()))
        for name, buf in sub._buffers.items():
            if buf is not None and name not in skip:
                out.append((f"{prefix}.{name}" if prefix else name, buf))
    return out


def impronta(module: torch.nn.Module, completa: bool = False) -> dict[str, str]:
    """sha256 dei byte di ogni tensore di stato (tensori_di_stato), copiati su CPU uno alla volta: congelamento bit per
    bit dei pesi, indipendente dalla modalità train/eval. completa=True aggiunge i buffer non persistenti (diagnosi)."""
    out = {}
    for name, t in tensori_di_stato(module, completa):
        data = t.detach().to("cpu").contiguous().reshape(-1)  # anche i tensori scalari
        out[name] = hashlib.sha256(data.view(torch.uint8).numpy().tobytes() if data.numel() else b"").hexdigest()
    return out


# ---------------------------------------------------------------- checkpoint

def salva_checkpoint(run: Path, model, opt, sched, step: int) -> Path:
    d = run / CHECKPOINT_DIR / f"passo-{step:06d}"
    model.save_adapter(str(d))
    torch.save({"passo": step, "ottimizzatore": opt.state_dict(), "schedule": sched.state_dict()}, d / "stato.pt")
    tmp = run / CHECKPOINT_DIR / (ULTIMO + ".tmp")
    tmp.write_text(d.name + "\n")
    os.replace(tmp, run / CHECKPOINT_DIR / ULTIMO)
    return d


def ultimo_checkpoint(run: Path) -> Path | None:
    p = run / CHECKPOINT_DIR / ULTIMO
    return run / CHECKPOINT_DIR / p.read_text().strip() if p.is_file() else None


class InterruzioneSimulata(Exception):
    """Interruzione provocata dal callback dopo_passo (prove di ripresa su CPU e nel collaudo GPU)."""


def ora() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def impronta_sintetica(digests: dict[str, str]) -> str:
    """sha256 dell'elenco ordinato (nome, sha256) di un'impronta: un solo valore per confrontare due caricamenti."""
    return hashlib.sha256("\n".join(f"{k}\t{v}" for k, v in sorted(digests.items())).encode()).hexdigest()


def allinea_passi(run: Path, start: int, batches: list[list[str]], tentativo: int) -> dict:
    """Allinea passi.jsonl all'ultimo checkpoint valido, come consumati.tsv: tiene i passi < start, che devono essere
    0..start-1, ciascuno una volta, nell'ordine e con gli esempi dei lotti; sposta gli altri (scritti dopo l'ultimo
    checkpoint da un tentativo interrotto) in passi-scartati.jsonl, col numero del tentativo che li scarta."""
    path = run / "passi.jsonl"
    rows = dati.leggi_jsonl(path) if path.is_file() else []
    kept = [r for r in rows if r["passo"] < start]
    dropped = [r for r in rows if r["passo"] >= start]
    if [r["passo"] for r in kept] != list(range(start)) or any(r["esempi"] != len(batches[r["passo"]]) for r in kept):
        raise RuntimeError(f"passi.jsonl non corrisponde ai lotti fino all'ultimo checkpoint (passo {start})")
    if dropped:
        with open(run / "passi-scartati.jsonl", "a", encoding="utf-8") as fh:
            fh.writelines(json.dumps({**r, "scartato_dal_tentativo": tentativo}) + "\n" for r in dropped)
    tmp = run / "passi.jsonl.tmp"
    tmp.write_text("".join(json.dumps(r) + "\n" for r in kept), encoding="utf-8")
    os.replace(tmp, path)
    return {"mantenuti": len(kept), "scartati": len(dropped), "passi_scartati": [r["passo"] for r in dropped]}


def riepilogo_tempi(run: Path) -> dict:
    """Tempi per tentativo (passi eseguiti, mantenuti e scartati, secondi dei passi, interrotto se manca la fine) e costo
    dei passi del run, cioè la somma dei secondi dei passi in passi.jsonl, uno per passo."""
    events = dati.leggi_jsonl(run / "tentativi.jsonl") if (run / "tentativi.jsonl").is_file() else []
    kept = dati.leggi_jsonl(run / "passi.jsonl") if (run / "passi.jsonl").is_file() else []
    dropped = dati.leggi_jsonl(run / "passi-scartati.jsonl") if (run / "passi-scartati.jsonl").is_file() else []
    attempts = {}
    for e in events:
        a = attempts.setdefault(e["tentativo"], {"tentativo": e["tentativo"], "id": e.get("id"), "interrotto": True})
        if e["evento"] == "inizio":
            a.update(inizio=e["ora"], passo_iniziale=e["passo_iniziale"])
        else:
            a.update(fine=e["ora"], passo_finale=e["passo_finale"], interrotto=False)
    for a in attempts.values():
        mine_kept = [r for r in kept if r.get("tentativo") == a["tentativo"]]
        mine_dropped = [r for r in dropped if r.get("tentativo") == a["tentativo"]]
        steps = sorted(mine_kept + mine_dropped, key=lambda r: r["passo"])
        a.update(passi_eseguiti=[r["passo"] for r in steps], passi_mantenuti=[r["passo"] for r in mine_kept],
                 passi_scartati=[r["passo"] for r in mine_dropped],
                 secondi_passi_eseguiti=round(sum(r["secondi"] for r in steps), 3),
                 secondi_passi_scartati=round(sum(r["secondi"] for r in mine_dropped), 3),
                 ultimo_passo_ora=steps[-1]["ora"] if steps else None)
    return {"tentativi": [attempts[k] for k in sorted(attempts)], "passi_del_run": len(kept),
            "secondi_passi_del_run": round(sum(r["secondi"] for r in kept), 3),
            "esempi_del_run": sum(r["esempi"] for r in kept),
            "secondi_passi_scartati": round(sum(r["secondi"] for r in dropped), 3)}


def leggi_consumati(path: Path, fino_a: int) -> list[tuple[int, str]]:
    """Righe (passo, scena) di consumati.tsv dei passi < fino_a; le altre (dopo l'ultimo checkpoint) si scartano."""
    if not path.is_file():
        return []
    rows = [(int(a), b) for a, b in (x.split("\t") for x in path.read_text(encoding="utf-8").splitlines()[1:] if x)]
    return [r for r in rows if r[0] < fino_a]


# ---------------------------------------------------------------- addestramento

def addestra(model, processor, scenes: list[dict], pngs: dict[str, bytes], cfg: dict, run: Path, device,
             log=print, riprendi: bool = False, max_passi: int | None = None, dopo_passo=None,
             tentativo_id: str | None = None, valuta=None) -> dict:
    """Training sulle scene date (già filtrate all'addestramento). max_passi: si ferma prima (prove e collaudo).
    dopo_passo(passo): chiamato dopo aver scritto il passo nei registri e prima del suo eventuale checkpoint; se solleva
    un'eccezione (InterruzioneSimulata) il tentativo si interrompe lì. Ogni chiamata è un tentativo, registrato in
    tentativi.jsonl (inizio e, se arriva in fondo, fine); passi.jsonl e consumati.tsv si allineano all'ultimo
    checkpoint valido prima di ripartire.
    valuta(passo): valutazione intermedia o finale (formato F1), chiamata dopo il checkpoint dei passi di
    `valuta_ai_passi` e di quello finale; in una ripresa da uno di quei checkpoint, prima di ripartire. Deve saltare
    i pacchetti già completi; dopo la chiamata il modello torna in addestramento con l'encoder in eval."""
    model.set_trainable("f1")
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    expected = {f"projector.{n}" for n, _ in model.projector.named_parameters()}
    if model.vision_token_embeds is not None:
        expected.add("vision_token_embeds")
    if {n for n, _ in trainable} != expected:
        raise RuntimeError(f"parametri addestrabili {sorted(n for n, _ in trainable)}, attesi {sorted(expected)}")
    params = [p for _, p in trainable]
    batches = dati.lotti(dati.ordine(scenes, cfg["seme"], cfg["epoche"]), cfg["esempi_per_passo"])
    total = len(batches)
    opt, sched, groups = costruisci_ottimizzatore(cfg, trainable, total, device)
    by_name = {s["scena"]: s for s in scenes}
    start = 0
    last = ultimo_checkpoint(run)
    if last is not None:
        if not riprendi:
            raise FileExistsError(f"{run} ha già un checkpoint: usare --riprendi")
        model.load_adapter(str(last))
        state = torch.load(last / "stato.pt", map_location=device, weights_only=True)
        opt.load_state_dict(state["ottimizzatore"])
        sched.load_state_dict(state["schedule"])
        start = int(state["passo"])
        log(f"ripresa da {last.name}, passo {start} di {total}")
    tentativi_path = run / "tentativi.jsonl"
    attempt = sum(1 for e in (dati.leggi_jsonl(tentativi_path) if tentativi_path.is_file() else [])
                  if e["evento"] == "inizio")
    aligned = allinea_passi(run, start, batches, attempt)
    consumed_path = run / "consumati.tsv"
    kept = leggi_consumati(consumed_path, start)
    if len(kept) != sum(len(b) for b in batches[:start]) or [s for _, s in kept] != [s for b in batches[:start] for s in b]:
        raise RuntimeError("consumati.tsv non corrisponde ai lotti fino all'ultimo checkpoint")
    with open(consumed_path, "w", encoding="utf-8") as fh:
        fh.write("passo\tscena\n")
        fh.writelines(f"{a}\t{b}\n" for a, b in kept)
    frozen_modules = {"vision": model.vision, "language_model": model.language_model}
    frozen_before = {k: impronta(m) for k, m in frozen_modules.items()}
    model.train()
    model.vision.eval()
    end = total if max_passi is None else min(total, start + max_passi)
    eval_steps = set(cfg.get("valuta_ai_passi", ()))

    def evaluate(step_done: int) -> None:
        valuta(step_done)
        model.train()
        model.vision.eval()

    adapter_start = impronta_sintetica({n: hashlib.sha256(p.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8)
                                                          .numpy().tobytes()).hexdigest() for n, p in trainable})
    gruppi = descrivi_gruppi(opt, trainable, groups)
    with open(tentativi_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"tentativo": attempt, "evento": "inizio", "ora": ora(), "id": tentativo_id,
                             "passo_iniziale": start, "passo_finale_previsto": end, "allineamento": aligned,
                             "impronta_addestrabili_iniziale": adapter_start, "gruppi": gruppi}) + "\n")
    if valuta is not None and start and (start in eval_steps or start == total):
        evaluate(start)  # ripresa da un checkpoint di valutazione: completa le predizioni mancanti
    t_run = time.time()
    step_seconds = 0.0
    with open(consumed_path, "a", encoding="utf-8") as cons, open(run / "passi.jsonl", "a", encoding="utf-8") as steps_log:
        for step in range(start, end):
            t0 = time.time()
            names = batches[step]
            examples = [dati.esempio(processor, pngs[n], by_name[n]["domanda"], by_name[n]["risposta"], cfg["contratto"])
                        for n in names]
            batch = {k: v.to(device) for k, v in collate(examples).items() if torch.is_tensor(v)}
            data_seconds = time.time() - t0  # esempi, patch e collate sul processo principale
            if torch.device(device).type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            loss = model(**batch).loss
            if not torch.isfinite(loss.detach()):
                raise FloatingPointError(f"passo {step}: loss non finita")
            loss.backward()
            tensor_norms = {n: float(p.grad.norm()) if p.grad is not None else None for n, p in trainable}
            if torch.device(device).type == "cuda":
                torch.cuda.synchronize(device)
            t_opt = time.time()
            norm = torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
            if not torch.isfinite(norm):
                raise FloatingPointError(f"passo {step}: gradiente non finito")
            lrs = lr_per_tensore(opt, trainable)
            lr = next(lrs[n] for n, _ in trainable if groups[n] == "adamw") if "adamw" in groups.values() else None
            before = [p.detach().clone() for _, p in trainable]
            opt.step()
            if torch.device(device).type == "cuda":
                torch.cuda.synchronize(device)
            opt_seconds = time.time() - t_opt
            with torch.no_grad():
                upd_w = torch.stack([torch.linalg.vector_norm((p.detach() - b).float()) for (_, p), b in zip(trainable, before)]
                                    + [torch.linalg.vector_norm(b.float()) for b in before]).tolist()
            del before
            k = len(trainable)
            sched.step()
            opt.zero_grad(set_to_none=True)
            cons.writelines(f"{step}\t{n}\n" for n in names)
            cons.flush()
            if torch.device(device).type == "cuda":
                torch.cuda.synchronize(device)
            rec = {"passo": step, "tentativo": attempt, "ora": ora(), "esempi": len(names), "loss": float(loss.detach()),
                   "lr": lr, "lr_tensori": lrs, "norma_gradiente": float(norm), "norme_gradiente_tensori": tensor_norms,
                   "norma_aggiornamento_tensori": {n: upd_w[i] for i, (n, _) in enumerate(trainable)},
                   "norma_pesi_prima_tensori": {n: upd_w[k + i] for i, (n, _) in enumerate(trainable)},
                   "aggiornamento_relativo_tensori": {n: (upd_w[i] / upd_w[k + i] if upd_w[k + i] else None)
                                                      for i, (n, _) in enumerate(trainable)},
                   "secondi_ottimizzatore": round(opt_seconds, 4),
                   "token_con_label": int((batch["labels"] != IGNORE).sum()),
                   "token_immagine": int((batch["input_ids"] == IMAGE_PAD_ID).sum()),
                   "token_totali": int(batch["input_ids"].numel()), "secondi": round(time.time() - t0, 3),
                   "secondi_dati": round(data_seconds, 3)}
            if torch.device(device).type == "cuda":
                rec["memoria_picco_byte"] = torch.cuda.max_memory_allocated(device)
                rec["memoria_riservata_picco_byte"] = torch.cuda.max_memory_reserved(device)
            step_seconds += rec["secondi"]
            steps_log.write(json.dumps(rec) + "\n")
            steps_log.flush()
            if dopo_passo is not None:
                dopo_passo(step)
            if (step + 1) % cfg["checkpoint_ogni_passi"] == 0 or step + 1 == total or step + 1 in eval_steps:
                salva_checkpoint(run, model, opt, sched, step + 1)
                if valuta is not None and (step + 1 in eval_steps or step + 1 == total):
                    evaluate(step + 1)
            if step % 50 == 0 or step + 1 == end:
                lr_txt = ", ".join(f"{o} {max(v for n, v in lrs.items() if groups[n] == o):.3g}"
                                   for o in sorted(set(groups.values())))
                log(f"passo {step + 1}/{total}: loss {rec['loss']:.4f}, lr {lr_txt}, norma {rec['norma_gradiente']:.3g}, "
                    f"{rec['secondi']} s")
    if end < total and end > start and end % cfg["checkpoint_ogni_passi"] and end not in eval_steps:
        salva_checkpoint(run, model, opt, sched, end)
    model.eval()
    frozen_after = {k: impronta(m) for k, m in frozen_modules.items()}
    changed = {k: sorted(n for n in frozen_before[k] if frozen_before[k][n] != frozen_after[k][n])[:5] for k in frozen_modules}
    consumed = [s for _, s in leggi_consumati(consumed_path, end)]
    out = {"tentativo": attempt, "passi_totali": total, "passo_iniziale": start, "passo_finale": end,
           "completo": end == total, "secondi": round(time.time() - t_run, 1), "secondi_passi": round(step_seconds, 3),
           "allineamento": aligned,
           "congelati_identici": {k: not v for k, v in changed.items()}, "congelati_cambiati": changed,
           "tensori_congelati": {k: len(v) for k, v in frozen_before.items()},
           "impronta_congelati": {k: {"prima": impronta_sintetica(frozen_before[k]), "dopo": impronta_sintetica(frozen_after[k])}
                                  for k in frozen_modules},
           "parametri_addestrabili": sum(p.numel() for p in params),
           "impronta_addestrabili_iniziale": adapter_start, "gruppi": gruppi,
           "sha256_flusso_completo": dati.sha256_bytes("\n".join(s for b in batches for s in b).encode())}
    if end == total:
        out["consumati"] = dati.verifica_consumati(consumed, scenes, cfg["epoche"])
    else:
        expected_prefix = [s for b in batches[:end] for s in b]
        out["consumati"] = {"consumate": len(consumed), "uguali_ai_lotti": consumed == expected_prefix,
                            "fuori_addestramento": sorted(set(consumed) - set(by_name))[:10],
                            "sha256_sequenza": dati.sha256_bytes("\n".join(consumed).encode()),
                            "ok": consumed == expected_prefix and set(consumed) <= set(by_name)}
    steps = dati.leggi_jsonl(run / "passi.jsonl")
    out["passi_registrati"] = {"passi": len(steps), "in_ordine_una_volta": [r["passo"] for r in steps] == list(range(end)),
                               "esempi_uguali_ai_lotti": all(r["esempi"] == len(batches[r["passo"]]) for r in steps)}
    out["ok"] = (out["consumati"]["ok"] and all(out["congelati_identici"].values())
                 and out["passi_registrati"]["in_ordine_una_volta"] and out["passi_registrati"]["esempi_uguali_ai_lotti"])
    with open(tentativi_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"tentativo": attempt, "evento": "fine", "ora": ora(), "id": tentativo_id, "passo_finale": end,
                             "secondi": out["secondi"], "secondi_passi": out["secondi_passi"]}) + "\n")
    return out


# ---------------------------------------------------------------- predizioni

def predici(model, processor, righe: list[dict], immagini: dict[str, bytes], cfg: dict, device, generate=None) -> list[dict]:
    """Predizioni con soli immagine e domanda: [{id, testo, eos, token_generati}] nell'ordine delle righe."""
    if generate is None:
        from limite_vl.generation import generate_all as generate
    model.eval()
    examples = [dati.esempio(processor, immagini[r["immagine"]], r["domanda"], None, cfg["contratto"]) for r in righe]
    results = generate(model, processor.tokenizer, examples, cfg["max_nuovi_token"], batch_size=cfg["generazione_batch"],
                       device=device)
    return [{"id": r["id"], "testo": res["text"], "eos": bool(res["eos"]), "token_generati": int(res["new_tokens"])}
            for r, res in zip(righe, results)]


def predici_misurato(model, processor, righe: list[dict], immagini: dict[str, bytes], cfg: dict, device) -> tuple[list[dict], dict]:
    """predici con tempo, memoria di picco della GPU e conteggi di EOS e token generati."""
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    preds = predici(model, processor, righe, immagini, cfg, device)
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    info = {"righe": len(preds), "secondi": round(time.time() - t0, 1), "generazione_batch": cfg["generazione_batch"],
            "max_nuovi_token": cfg["max_nuovi_token"], "senza_eos": sum(not p["eos"] for p in preds),
            "token_generati_totali": sum(p["token_generati"] for p in preds)}
    if torch.device(device).type == "cuda":
        info["memoria_picco_byte"] = torch.cuda.max_memory_allocated(device)
        info["memoria_riservata_picco_byte"] = torch.cuda.max_memory_reserved(device)
    return preds, info


def pacchetto(insiemi: Path, insieme: str, neutre: bool) -> tuple[list[dict], dict[str, bytes], dict]:
    """Righe e immagini di valutazione/<insieme>/ (ingressi o ingressi neutri), con gli sha256 del manifest."""
    sub = f"valutazione/{insieme}"
    ingressi, tar = (f"{sub}/ingressi_neutri.jsonl", f"{sub}/neutre.tar") if neutre else (f"{sub}/ingressi.jsonl",
                                                                                         f"{sub}/immagini.tar")
    ident = verifica_file_insiemi(insiemi, (ingressi, tar))
    rows = dati.ingressi_valutazione(insiemi / ingressi)
    images = dati.immagini_tar(insiemi / tar, {r["immagine"] for r in rows})
    return rows, images, ident


def pacchetto_diagnostico(cartella: Path) -> tuple[list[dict], dict[str, bytes], dict]:
    """Righe e immagini di un pacchetto diagnostico <madre>/<condizione>/, con gli sha256 di <madre>/manifest.json
    (campo pacchetti) e il suo esito conforme."""
    manifest_path = cartella.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("esito") != "conforme":
        raise ValueError(f"{manifest_path}: esito {manifest.get('esito')!r}")
    recorded = manifest["pacchetti"][cartella.name]
    out = {"manifest": str(manifest_path), "manifest_sha256": provenance.sha256_file(manifest_path),
           "job_preparazione": manifest.get("job_id"), "condizione": cartella.name, "file": {}}
    for name in ("ingressi.jsonl", "immagini.tar"):
        digest = provenance.sha256_file(cartella / name)
        if recorded.get(name) != digest:
            raise ValueError(f"{cartella / name}: sha256 {digest[:16]} diverso dal manifest")
        out["file"][f"{cartella.name}/{name}"] = digest
    rows = dati.ingressi_valutazione(cartella / "ingressi.jsonl")
    images = dati.immagini_tar(cartella / "immagini.tar", {r["immagine"] for r in rows})
    return rows, images, out


PILOTA_VALUTAZIONE = ("valutazione/sviluppo/ingressi.jsonl", "valutazione/sviluppo/immagini.tar",
                      "valutazione/sviluppo/ingressi_neutri.jsonl", "valutazione/sviluppo/neutre.tar")


def pacchetto_valutazione(nome: str, dati_f1: Path, insiemi: Path) -> tuple[list[dict], dict[str, bytes], dict]:
    """Righe, immagini e identità di un pacchetto di valutazione del formato F1 (f1_dati.PACCHETTI_*)."""
    if nome in f1_dati.PACCHETTI_PILOTA:
        return pacchetto(insiemi, "sviluppo", nome == "pilota-sviluppo-neutre")
    if nome not in f1_dati.PACCHETTI_F1:
        raise ValueError(f"pacchetto {nome!r}")
    ingressi, tar = f1_dati.file_pacchetto(nome)
    ident = f1_dati.verifica_file(dati_f1, (ingressi, tar))
    rows = dati.ingressi_valutazione(dati_f1 / ingressi)
    return rows, dati.immagini_tar(dati_f1 / tar, {r["immagine"] for r in rows}), ident


def valutatore(model, processor, cfg: dict, run: Path, dati_f1: Path, insiemi: Path, total: int, device, esito: dict,
               log=print, predici_fn=None):
    """La funzione valuta(passo) di addestra per il formato F1: predizioni sui pacchetti del passo (intermedi o
    finali), un file per pacchetto e passo, saltando quelli già completi; registro in valutazioni.jsonl."""
    predici_fn = predici_fn or predici_misurato
    cache: dict[str, tuple] = {}

    def valuta(passo: int) -> None:
        names = cfg["valutazioni_finali"] if passo == total else cfg["valutazioni_intermedie"]
        (run / "predizioni").mkdir(exist_ok=True)
        for nome in names:
            if nome not in cache:
                cache[nome] = pacchetto_valutazione(nome, dati_f1, insiemi)
            rows, images, ident = cache[nome]
            out = run / "predizioni" / f"{nome}-passo-{passo:06d}.jsonl"
            if out.is_file() and len(dati.leggi_jsonl(out)) == len(rows):
                rec = {"passo": passo, "pacchetto": nome, "file": str(out), "righe": len(rows), "gia_presenti": True}
            else:
                if out.exists():
                    out.unlink()  # file incompleto di un tentativo interrotto: si rifà
                preds, info = predici_fn(model, processor, rows, images, cfg, device)
                dati.scrivi_predizioni(out, preds)
                rec = {"passo": passo, "pacchetto": nome, "file": str(out), **info, "file_pacchetto": ident["file"]}
            esito.setdefault("valutazioni", []).append(rec)
            with open(run / "valutazioni.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps({**rec, "ora": ora()}) + "\n")
            log(f"valutazione passo {passo}: {nome}, {rec['righe']} righe" + (" (già presenti)" if rec.get("gia_presenti") else
                                                                            f", {rec.get('secondi')} s"))

    return valuta


# ---------------------------------------------------------------- modello reale (GPU)

def modello_reale(cfg: dict, device, adapter: Path | None = None, controlla_blocco: bool = True):
    """Modello della config (encoder, precisione, norm del proiettore e, nel formato F1/3, blocco di SigLIP2) con
    l'adapter dato. controlla_blocco=False solo per i pesi iniziali comuni ai rami (--parti-da), verificati da
    verifica_inizializzazione; checkpoint di ripresa e di `predici` devono avere il blocco della config."""
    import pilota1_minibatch as mb  # snapshot e revisioni del job 31878
    from limite_vl.modeling import LimiteVLForConditionalGeneration, VLConfig
    from limite_vl.processing import LimiteVLProcessor

    snap = mb.snapshots()[cfg["encoder"]]
    config = VLConfig(decoder_path=str(mb.VIOLETTO), vision_path=str(snap), vision_precision=cfg["vision_precision"],
                      projector_input_norm=cfg["projector_input_norm"],
                      vision_feature_block=cfg.get("vision_feature_block"))
    torch.manual_seed(cfg["seme"])
    model = LimiteVLForConditionalGeneration.from_pretrained(config, dtype=torch.bfloat16, device=str(device),
                                                             adapter_dir=str(adapter) if adapter else None,
                                                             check_block=controlla_blocco)
    if model.patch_order != mb.EXPECTED_ORDER[cfg["encoder"]]:
        raise RuntimeError(f"ordine delle patch {model.patch_order} per {cfg['encoder']}")
    if "vision_feature_block" in cfg and model.vision_blocks != BLOCCHI_ENCODER[cfg["encoder"]]:
        raise RuntimeError(f"{cfg['encoder']}: {model.vision_blocks} blocchi, attesi {BLOCCHI_ENCODER[cfg['encoder']]}")
    processor = LimiteVLProcessor.from_pretrained(str(mb.VIOLETTO), patch_order=model.patch_order)
    info = {"snapshot_encoder": str(snap), "violetto": str(mb.VIOLETTO), "ordine_patch": model.patch_order,
            "precisione": {"decoder": str(next(model.language_model.parameters()).dtype),
                           "encoder_pesi": str(next(model.vision.parameters()).dtype),
                           "encoder_calcolo": model.config.vision_precision,
                           "proiettore": str(model.projector.fc1.weight.dtype),
                           "norm_proiettore": model.projector.input_norm,
                           "attenzione_decoder": model.language_model.config._attn_implementation},
            "proiettore": {"ingresso": model.projector.fc1.in_features, "nascosto": model.projector.fc1.out_features,
                           "uscita": model.projector.fc2.out_features,
                           "parametri": sum(p.numel() for p in model.projector.parameters())},
            "blocco_encoder": {"vision_feature_block": model.config.vision_feature_block,
                               "blocchi_encoder": model.vision_blocks,
                               "blocco_effettivo": (None if model.vision_blocks is None else
                                                    model.vision_blocks - 1 if model.feature_block() is None
                                                    else model.feature_block())},
            "tf32_globale": {"matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32}}
    return model, processor, info


def pesi(cfg: dict) -> list[dict]:
    import pilota1_minibatch as mb
    from limite_vl import kanana_code

    snaps = mb.snapshots()
    files = [("violetto", mb.VIOLETTO, None), (cfg["encoder"], snaps[cfg["encoder"]],
                                               kanana_code.WEIGHTS_SHA256.get(mb.KANANA.get(cfg["encoder"], "")))]
    out = []
    for name, snap, pinned in files:
        path = snap / "model.safetensors"
        digest = provenance.sha256_file(path)
        out.append({"modello": name, "sha256": digest, "blob": path.resolve().name, "fissato": pinned,
                    "ok": digest == path.resolve().name and (pinned is None or digest == pinned)})
    return out


def impronta_file_adapter(path: Path) -> str:
    """impronta_sintetica dei tensori di vl_adapter.safetensors, calcolata come impronta_addestrabili_iniziale di
    addestra (sha256 dei byte di ogni tensore, per nome): all'avvio di un run nuovo le due devono coincidere."""
    from safetensors.torch import load_file

    return impronta_sintetica({k: hashlib.sha256(v.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
                               for k, v in load_file(str(path)).items()})


def verifica_inizializzazione(cfg: dict, cartella: Path, projector_hidden: int | None = None) -> dict:
    """Pesi iniziali di limite-vl-f1/2 e /3: sha256 di vl_adapter.safetensors uguale a inizializzazione.adapter_sha256,
    vl_config.json con norm del proiettore, precisione dell'encoder e larghezza nascosta (default: quella di VLConfig,
    2560) compatibili con la config, e blocco dell'encoder nullo (pesi comuni ai rami) o uguale a quello della config."""
    from limite_vl.modeling import ADAPTER_CONFIG, ADAPTER_WEIGHTS, VLConfig

    if projector_hidden is None:
        projector_hidden = VLConfig.projector_hidden

    path = cartella / ADAPTER_WEIGHTS
    digest = provenance.sha256_file(path)
    if digest != cfg["inizializzazione"]["adapter_sha256"]:
        raise ValueError(f"{path}: sha256 {digest[:16]} diverso da inizializzazione.adapter_sha256")
    vl = json.loads((cartella / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    want = {"projector_input_norm": cfg["projector_input_norm"], "vision_precision": cfg["vision_precision"],
            "projector_hidden": projector_hidden}
    if any(vl.get(k) != v for k, v in want.items()):
        raise ValueError(f"{cartella / ADAPTER_CONFIG}: {({k: vl.get(k) for k in want})} invece di {want}")
    blocco = vl.get("vision_feature_block")
    if blocco is not None and blocco != cfg.get("vision_feature_block"):
        raise ValueError(f"{cartella / ADAPTER_CONFIG}: blocco {blocco!r}, config {cfg.get('vision_feature_block')!r}")
    return {"cartella": str(cartella), "adapter_sha256": digest, "origine": cfg["inizializzazione"]["origine"],
            "vl_config": vl, "blocco_iniziale": blocco, "impronta_tensori": impronta_file_adapter(path)}


def gpu() -> dict | None:
    """Nome, memoria e identificativi della GPU 0 (tempi e memoria dipendono dalla GPU assegnata)."""
    if not torch.cuda.is_available():
        return None
    p = torch.cuda.get_device_properties(0)
    return {"nome": p.name, "memoria_totale_byte": int(p.total_memory),
            **{k: str(getattr(p, k)) for k in ("uuid", "pci_bus_id") if getattr(p, k, None) is not None}}


def identita(args, cfg: dict | None) -> dict:
    import transformers

    return {"job_id": os.environ.get("SLURM_JOB_ID"), "nodo": platform.node(), "codice": provenance.code_identity(ROOT),
            "comando": sys.argv, "config": cfg, "gpu": gpu(),
            "versioni": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                         "transformers": transformers.__version__},
            "offline": {v: os.environ.get(v) for v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("addestra")
    a.add_argument("--config", type=Path, required=True)
    a.add_argument("--insiemi", type=Path, required=True, help="data/pilota-1/insiemi-1")
    a.add_argument("--dati", type=Path, help="formato F1: cartella di scripts/f1_mix.py prepara")
    a.add_argument("--out", type=Path, required=True, help="cartella del run (nuova, o esistente con --riprendi)")
    a.add_argument("--riprendi", action="store_true")
    a.add_argument("--parti-da", type=Path, help="limite-vl-f1/2 e /3: checkpoint con i pesi iniziali (vl_adapter.safetensors "
                                                 "con lo sha256 di inizializzazione.adapter_sha256); stati nuovi")
    p = sub.add_parser("predici")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--checkpoint", help="nome della cartella in checkpoint/ (default: l'ultimo)")
    p.add_argument("--insiemi", type=Path)
    p.add_argument("--insieme", choices=("sviluppo", "riservato"))
    p.add_argument("--pacchetto", type=Path, help="pacchetto diagnostico al posto di --insiemi e --insieme")
    p.add_argument("--neutre", action="store_true", help="controllo T2: immagini bianche della stessa dimensione")
    p.add_argument("--conferma-riservato", action="store_true", help="una valutazione per run, annotata nel ledger")
    p.add_argument("--out", type=Path, required=True, help="predizioni.jsonl (file nuovo)")
    p.add_argument("--solo-id", type=Path, help="file con gli ID da valutare (verifica su poche immagini)")
    p.add_argument("--generazione-batch", type=int, help="sostituisce generazione_batch della config del run")
    args = ap.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("pilota1_addestramento.py va eseguito in un job SLURM")
    if not torch.cuda.is_available():
        sys.exit("CUDA non disponibile")
    device = torch.device("cuda", 0)
    job = os.environ["SLURM_JOB_ID"]
    t0 = time.time()
    if args.cmd == "addestra":
        cfg = carica_config(args.config)
        if args.out.exists() and not args.riprendi:
            sys.exit(f"{args.out} esiste già: usare --riprendi o una cartella nuova")
        args.out.mkdir(parents=True, exist_ok=True)
        if args.riprendi and (args.out / "config.json").is_file():
            if json.loads((args.out / "config.json").read_text()) != cfg:
                sys.exit("config diversa da quella del run da riprendere")
        else:
            provenance.write_new_json(args.out / "config.json", cfg)
        report = identita(args, cfg)
        f1 = cfg["formato"] in FORMATI_F1
        if f1 != bool(args.dati):
            sys.exit("--dati serve con il formato F1 e solo con quello")
        if ("inizializzazione" in cfg) != bool(args.parti_da):
            sys.exit("--parti-da serve con inizializzazione nella config (limite-vl-f1/2 e /3) e solo con quella")
        report["pesi"] = pesi(cfg)
        if args.parti_da:
            report["inizializzazione"] = verifica_inizializzazione(cfg, args.parti_da)
        if f1:
            packs = sorted({p for p in cfg["valutazioni_intermedie"] + cfg["valutazioni_finali"] if p in f1_dati.PACCHETTI_F1})
            names = ["selezione.jsonl", "png/addestramento.tar"] + [f for p in packs for f in f1_dati.file_pacchetto(p)]
            report["dati_f1"] = f1_dati.verifica_file(args.dati, names)
            report["insiemi"] = verifica_file_insiemi(args.insiemi, PILOTA_VALUTAZIONE)
            scenes, counts = f1_dati.scene_selezione(args.dati / "selezione.jsonl")
            report["dati"] = {**counts, "tar": "png/addestramento.tar"}
            if cfg["formato"] in FORMATI_INIZIALIZZAZIONE:
                report["ordine"] = f1_dati.verifica_ordine(args.dati, scenes, cfg)
            pngs = dati.carica_png(args.dati / "png/addestramento.tar", scenes)
        else:
            report["insiemi"] = verifica_file_insiemi(args.insiemi)
            scenes, counts = dati.scene_addestramento(args.insiemi / "coppie.jsonl")
            report["dati"] = {**counts, "tar": "png/addestramento.tar"}
            pngs = dati.carica_png(args.insiemi / "png/addestramento.tar", scenes)
        model, processor, report["modello"] = modello_reale(cfg, device, adapter=args.parti_da,
                                                            controlla_blocco=args.parti_da is None)
        provenance.write_new_json(args.out / f"manifest-{job}.json", report)
        esito: dict = {"job_id": job}
        try:
            if not all(w["ok"] for w in report["pesi"]):
                raise RuntimeError(f"pesi non verificati: {report['pesi']}")
            valuta = None
            if f1:
                total = len(dati.lotti(dati.ordine(scenes, cfg["seme"], cfg["epoche"]), cfg["esempi_per_passo"]))
                valuta = valutatore(model, processor, cfg, args.out, args.dati, args.insiemi, total, device, esito,
                                    log=lambda s: print(s, flush=True))
            esito["addestramento"] = addestra(model, processor, scenes, pngs, cfg, args.out, device, riprendi=args.riprendi,
                                              log=lambda s: print(s, flush=True), valuta=valuta)
            if args.parti_da and esito["addestramento"]["passo_iniziale"] == 0:
                same = esito["addestramento"]["impronta_addestrabili_iniziale"] == report["inizializzazione"]["impronta_tensori"]
                esito["addestramento"]["inizializzazione_verificata"] = same
                esito["addestramento"]["ok"] = esito["addestramento"]["ok"] and same
            if esito["addestramento"]["completo"] and not f1 and cfg["valuta_sviluppo_alla_fine"]:
                for neutre in (False, True):  # prima le immagini reali, poi quelle bianche (T2), sugli stessi ID
                    rows, images, ident = pacchetto(args.insiemi, "sviluppo", neutre)
                    out = args.out / "predizioni" / f"sviluppo{'-neutre' if neutre else ''}-passo-{esito['addestramento']['passo_finale']:06d}.jsonl"
                    out.parent.mkdir(exist_ok=True)
                    if out.is_file() and len(dati.leggi_jsonl(out)) == len(rows):  # ripresa: già scritte da un job precedente
                        esito.setdefault("predizioni", []).append({"file": str(out), "righe": len(rows), "gia_presenti": True,
                                                                   **ident["file"]})
                        continue
                    preds, info = predici_misurato(model, processor, rows, images, cfg, device)
                    dati.scrivi_predizioni(out, preds)
                    esito.setdefault("predizioni", []).append({"file": str(out), **info, **ident["file"]})
            esito["esito"] = "conforme" if esito["addestramento"]["ok"] else "non conforme"
        except Exception as exc:
            esito["errore"] = f"{type(exc).__name__}: {exc}"
            esito["esito"] = "non conforme"
            traceback.print_exc()
    else:
        cfg = valida_config(json.loads((args.run / "config.json").read_text()))
        if bool(args.pacchetto) == bool(args.insiemi and args.insieme) or (args.pacchetto and args.neutre):
            sys.exit("servono --insiemi e --insieme, oppure solo --pacchetto (senza --neutre)")
        if args.insieme == "riservato" and not args.conferma_riservato:
            sys.exit("il riservato si valuta una volta per run: serve --conferma-riservato")
        ck = args.run / CHECKPOINT_DIR / args.checkpoint if args.checkpoint else ultimo_checkpoint(args.run)
        if ck is None or not ck.is_dir():
            sys.exit(f"checkpoint assente in {args.run}")
        provenance.refuse_existing(args.out)
        report = identita(args, cfg)
        report["checkpoint"] = str(ck)
        if args.pacchetto:
            rows, images, report["pacchetto"] = pacchetto_diagnostico(args.pacchetto)
        else:
            rows, images, report["pacchetto"] = pacchetto(args.insiemi, args.insieme, args.neutre)
        if args.solo_id:
            wanted = [x for x in args.solo_id.read_text().split() if x]
            known = {r["id"] for r in rows}
            if set(wanted) - known:
                sys.exit(f"ID non presenti negli ingressi: {sorted(set(wanted) - known)[:5]}")
            rows = [r for r in rows if r["id"] in set(wanted)]
            report["solo_id"] = {"file": str(args.solo_id), "id": len(rows)}
        if args.generazione_batch:
            cfg = {**cfg, "generazione_batch": args.generazione_batch}
            report["generazione_batch"] = args.generazione_batch
        model, processor, report["modello"] = modello_reale(cfg, device, adapter=ck)
        provenance.write_new_json(args.out.with_suffix(f".manifest-{job}.json"), report)
        esito = {"job_id": job}
        try:
            preds, info = predici_misurato(model, processor, rows, images, cfg, device)
            dati.scrivi_predizioni(args.out, preds)
            esito.update(esito="conforme", predizioni=str(args.out), **info)
        except Exception as exc:
            esito.update(esito="non conforme", errore=f"{type(exc).__name__}: {exc}")
            traceback.print_exc()
    esito["durata_s"] = round(time.time() - t0, 1)
    target = args.out / f"esito-{job}.json" if args.cmd == "addestra" else args.out.with_suffix(f".esito-{job}.json")
    provenance.write_new_json(target, esito)
    print(f"ESITO: {esito['esito']} ({esito['durata_s']} s) -> {target}", flush=True)
    return 0 if esito["esito"] == "conforme" else 1


if __name__ == "__main__":
    sys.exit(main())
