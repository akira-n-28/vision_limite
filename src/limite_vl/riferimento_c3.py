"""Riferimento scientifico C3/mm-1: C3 del run 32194 al passo 3.605 nella configurazione delle valutazioni scientifiche
(encoder SigLIP2 BF16, proiettori FP32, batch 1; docs/SCHEDA_PILOTA_1.md §§23-25 e README).

Il vincolo su questo singolo checkpoint appartiene alle valutazioni che lo misurano, non al caricamento. Il trainer
costruisce C3 da una ricetta (limite_vl.caricamento) e accetta ogni checkpoint compatibile con la ricetta. Questo modulo
esige invece, prima di costruire il modello:
- la cartella CHECKPOINT (`passo-003605`), in sola lettura, con vl_adapter.safetensors di sha256 ADAPTER_SHA256 e
  vl_config.json con l'architettura ARCHITETTURA: blocco del principale, rami (blocco, inserimento), somma della
  reiniezione, ordine della norm dei rami (controlla_checkpoint);
- la config registrata del run (CONFIG, sha256 dei byte CONFIG_SHA256) e la config di valutazione, cioè la stessa col
  solo vision_precision PRECISIONE_ENCODER, con lo sha256 canonico CONFIG_VALUTAZIONE_SHA256: la condizione BF16 del
  §24 (job 32238), riferimento delle valutazioni dal §25 (config_valutazione).
Il modello si costruisce col percorso comune (caricamento.costruisci) con quell'adapter e quella config. Dopo la
costruzione si controllano le precisioni effettive: tutti i pesi dell'encoder in BF16 e calcolo dell'encoder BF16;
tensori dell'adapter in FP32 con matrici e prodotti dei proiettori FP32; Violetto in BF16 (`carica`). La generazione di
riferimento è a batch 1 e la sceglie il chiamante.

I valori sono quelli registrati dalle serie f1-encoder-bf16 (§24) e f1-efficienza (§25); tests/test_caricamento.py li
confronta. Il modulo usa solo la libreria standard finché non si carica il modello.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path

from . import caricamento, provenance

ROOT = Path(__file__).resolve().parents[2]  # radice del progetto: config/ e outputs/ (sul cluster PROJECT_ROOT)
RUN = "outputs/f1-architetture-3/run/C"
JOB_RUN = 32194
PASSO = 3605
CHECKPOINT = f"{RUN}/checkpoint/passo-{PASSO:06d}"
ADAPTER_SHA256 = "8b5e5c19c8c887cc49478161c2ae2f36750bfde7164979472cc2b265f7603e80"
# blocco del principale, rami (blocco, inserimento), somma della reiniezione, ordine della norm dei rami
ARCHITETTURA = (24, ((8, 0), (16, 1)), "rms", "post-shuffle")
CONFIG = "config/runs/f1-architetture-3-C.json"
CONFIG_SHA256 = "77482bbc3bd54a3dfa961e48b543f41b65ef74449051298a8522e2cfe9e7f5b2"
PRECISIONE_ENCODER = "bf16"  # vision_precision della config di valutazione
CONFIG_VALUTAZIONE_SHA256 = "203f1602683f8d5ae947a75073597cc1d2e38617afb15c635126272ffb5a051a"  # sha256_config, 32238


def json_canonico(x) -> bytes:
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def sha256_config(cfg: dict) -> str:
    """sha256 del JSON canonico della config (chiavi ordinate, senza spazi)."""
    return hashlib.sha256(json_canonico(cfg)).hexdigest()


def architettura(vl: dict) -> tuple:
    """Architettura di un vl_config.json, nella forma di ARCHITETTURA; campi assenti coi valori dei checkpoint storici
    (somma diretta, norm dei rami per patch)."""
    rami = tuple((int(r["blocco_vit"]), r["inserimento"]) for r in (vl.get("vision_aux") or []))
    return (vl.get("vision_feature_block"), rami, vl.get("aux_reinjection", "diretta"),
            vl.get("aux_norm_order", "pre-shuffle"))


def controlla_checkpoint(ck: Path) -> dict:
    """sha256 e dimensione dell'adapter, architettura del vl_config.json e nome della cartella del passo; `ok` solo se
    coincidono col riferimento. mtime_ns e byte servono a verificare che il checkpoint non cambi durante il job."""
    vl = json.loads((ck / "vl_config.json").read_text(encoding="utf-8"))
    arch = architettura(vl)
    path = ck / "vl_adapter.safetensors"
    st = path.stat()
    sha = provenance.sha256_file(path)
    return {"cartella": str(ck), "adapter_sha256": sha, "architettura": list(arch), "mtime_ns": st.st_mtime_ns,
            "byte": st.st_size, "ok": sha == ADAPTER_SHA256 and arch == ARCHITETTURA and ck.name == f"passo-{PASSO:06d}"}


def config_valutazione(root: Path | None = None) -> tuple[dict, dict[str, bool]]:
    """(config di valutazione, controlli): la config registrata di C3 sotto `root` (default ROOT) con il solo
    vision_precision PRECISIONE_ENCODER, e i controlli su sha256 dei byte della config registrata, sha256 canonico della
    config di valutazione e unica differenza fra le due."""
    raw = ((ROOT if root is None else Path(root)) / CONFIG).read_bytes()
    base = json.loads(raw.decode("utf-8"))
    cfg = copy.deepcopy(base)
    cfg["vision_precision"] = PRECISIONE_ENCODER
    diverse = sorted(k for k in set(cfg) | set(base) if cfg.get(k) != base.get(k))
    return cfg, {"config_C3_registrata": hashlib.sha256(raw).hexdigest() == CONFIG_SHA256,
                 "config_condizione_bf16_registrata": sha256_config(cfg) == CONFIG_VALUTAZIONE_SHA256,
                 "diversa_solo_per_vision_precision": diverse == ["vision_precision"] and cfg["vision_precision"] == "bf16"}


def controlli_precisione(model, info: dict, effettiva: dict) -> dict[str, bool]:
    """Precisioni della valutazione scientifica sul modello costruito (effettiva = caricamento.precisione_effettiva)."""
    return {"encoder_bf16": effettiva["encoder_pesi"] == ["torch.bfloat16"] and effettiva["encoder_calcolo"] == "bf16"
            and info["precisione"]["encoder_pesi"] == "torch.bfloat16",
            "proiettori_fp32": effettiva["adapter"] == ["torch.float32"] and model.projector_precision == "fp32"
            and effettiva["prodotti_proiettori"] == "fp32" and set(effettiva["prodotti_strati"].values()) == {"fp32"},
            "decoder_bf16": info["precisione"]["decoder"] == "torch.bfloat16"}


def carica(device, root: Path | None = None) -> dict:
    """C3 di riferimento col percorso comune, in valutazione. Prima checkpoint e config (SystemExit se non coincidono
    col riferimento), poi caricamento.costruisci con l'adapter del passo 3.605, poi le precisioni effettive (SystemExit
    se non sono quelle della valutazione scientifica). Restituisce modello, processore, info del modello, config,
    controlli (config e precisioni, coi nomi dei job registrati), checkpoint, precisione effettiva e secondi di
    costruzione."""
    root = ROOT if root is None else Path(root)
    ck = root / CHECKPOINT
    ck_info = controlla_checkpoint(ck)
    if not ck_info["ok"]:
        raise SystemExit(f"checkpoint C3 non conforme: {ck_info}")
    cfg, controlli = config_valutazione(root)
    if not all(controlli.values()):
        raise SystemExit(f"config di valutazione di C3 non conforme: {controlli}")
    t0 = time.time()
    model, processor, info = caricamento.costruisci(cfg, device, adapter=ck)
    model.eval()
    effettiva = caricamento.precisione_effettiva(model)
    controlli.update(controlli_precisione(model, info, effettiva))
    if not all(controlli.values()):
        raise SystemExit(f"controlli del modello non superati: {controlli}")
    return {"modello": model, "processore": processor, "info": info, "cfg": cfg, "controlli": controlli,
            "checkpoint": ck_info, "cartella": ck, "precisione_effettiva": effettiva,
            "costruzione_s": round(time.time() - t0, 1)}
