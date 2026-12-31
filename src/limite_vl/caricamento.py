"""Costruzione di C3 e del suo processore dalla config del trainer: un solo percorso per il training e per l'inferenza.

Il trainer (scripts/pilota1_addestramento.py, modello_reale) e le valutazioni (limite_vl.riferimento_c3, usato da
scripts/algebra_grafico.py) costruiscono il modello con `costruisci` e il processore con `processore`, senza passare dagli
script dei collaudi precedenti. Le funzioni vengono dal trainer e i valori degli snapshot dal passo tecnico del job 31878.

- **Snapshot.** Violetto alla revisione limite_code.SOURCE_REVISION, SigLIP2 so400m NaFlex a SIGLIP_REVISION, Kanana-2
  alle revisioni di kanana_code.REVISIONS, nella cache Hugging Face del progetto: $HF_HOME/hub, altrimenti <repo>/hf/hub
  (config/paths.env definisce HF_HOME). La cartella si risolve a ogni chiamata. Modello e pesi risolvono solo Violetto
  e l'encoder della config (snapshot_encoder): con SigLIP2 Kanana-2 non si consulta, e lo snapshot di Kanana-2
  (kanana_code.snapshot) richiede HF_HOME.
- **Modello** (`costruisci`). VLConfig dalla config (vl_config), torch.manual_seed col seme della config subito prima di
  LimiteVLForConditionalGeneration.from_pretrained (Violetto BF16, encoder FP32 o BF16 secondo vision_precision,
  attenzione sdpa), adapter facoltativo caricato da from_pretrained con load_adapter (`controlla_blocco` è check_block),
  poi ordine delle patch e blocchi controllati (controlla_modello). I prodotti dei proiettori restano quelli di
  costruzione, fp32: il modo del training in precisione mista lo applica il trainer (applica_prodotti).
- **Processore** (`processore`). LimiteVLProcessor col tokenizer di Violetto e l'ordine delle patch dell'encoder, anche
  senza il modello: controllo dei prompt in un job CPU, condizioni di solo testo.
- **Violetto da solo** (`carica_violetto`): lo snapshot del decoder di C3, BF16, sdpa, per le condizioni di solo testo.
- **Pesi** (`pesi`): sha256 di model.safetensors uguale al nome del blob della cache e, per Kanana, al valore fissato.

Quale adapter caricare lo decide il chiamante. Il trainer segue la ricetta: adapter iniziale con lo sha256 registrato,
ultimo checkpoint del run in ripresa. Le valutazioni del riferimento scientifico passano da limite_vl.riferimento_c3,
che esige il checkpoint 32194/3.605. Solo libreria standard finché non si costruisce un modello.
"""
from __future__ import annotations

import os
from pathlib import Path

from . import kanana_code, limite_code, provenance

ROOT = Path(__file__).resolve().parents[2]
SIGLIP_REPO = "google/siglip2-so400m-patch16-naflex"
SIGLIP_REVISION = "cc24074f717b612951c2dead130904ab9b65a81e"
KANANA = {"kanana-medium": "kakaocorp/kanana-2-vision-encoder-medium", "kanana-tiny": "kakaocorp/kanana-2-vision-encoder-tiny"}
# Ordine delle patch per encoder della config (modeling.PATCH_ORDER del suo model_type), ricontrollato sul modello.
ORDINE_PATCH = {"siglip2": "rows", "kanana-medium": "blocks", "kanana-tiny": "blocks"}
# Blocchi dell'encoder per vision_feature_block (num_hidden_layers dello snapshot, ricontrollato sul modello costruito).
BLOCCHI_ENCODER = {"siglip2": 27}
BLOCCHI_DECODER = 48  # Violetto (num_hidden_layers), per gli inserimenti dei rami; ricontrollato sul modello costruito


# ---------------------------------------------------------------- snapshot

def hf_hub() -> Path:
    """Cartella hub della cache Hugging Face del progetto: $HF_HOME/hub, altrimenti <repo>/hf/hub."""
    return Path(os.environ.get("HF_HOME", str(ROOT / "hf"))) / "hub"


def snapshot(repo: str, revision: str) -> Path:
    """hub/models--<org>--<nome>/snapshots/<revisione>."""
    return hf_hub() / f"models--{repo.replace('/', '--')}" / "snapshots" / revision


def snapshot_violetto() -> Path:
    """Violetto alla revisione del codice verificato (limite_code.SOURCE_REVISION)."""
    return snapshot(limite_code.SOURCE_REPO, limite_code.SOURCE_REVISION)


def snapshot_encoder(nome: str) -> Path:
    """Snapshot del solo encoder `nome` della config: SigLIP2 dalla cache del progetto (hf_hub), Kanana-2 da
    kanana_code.snapshot, che richiede HF_HOME."""
    if nome == "siglip2":
        return snapshot(SIGLIP_REPO, SIGLIP_REVISION)
    return kanana_code.snapshot(KANANA[nome])


def pesi(cfg: dict) -> list[dict]:
    """sha256 di model.safetensors di Violetto e dell'encoder della config, uguale al nome del blob della cache HF (file
    LFS) e, per Kanana, al valore fissato in kanana_code."""
    files = [("violetto", snapshot_violetto(), None),
             (cfg["encoder"], snapshot_encoder(cfg["encoder"]),
              kanana_code.WEIGHTS_SHA256.get(KANANA.get(cfg["encoder"], "")))]
    out = []
    for name, snap, pinned in files:
        path = snap / "model.safetensors"
        digest = provenance.sha256_file(path)
        out.append({"modello": name, "sha256": digest, "blob": path.resolve().name, "fissato": pinned,
                    "ok": digest == path.resolve().name and (pinned is None or digest == pinned)})
    return out


# ---------------------------------------------------------------- modello e processore

def vl_config(cfg: dict, decoder_path: str, vision_path: str):
    """VLConfig della config del trainer: precisione dell'encoder, norm del proiettore e, nei formati F1/3-F1/6, blocco
    di SigLIP2, rami ausiliari, modalità della reiniezione (assente = somma diretta) e ordine della norm nei rami
    (norma_rami, assente nei formati precedenti a F1/6 = "pre-shuffle", il comportamento originale)."""
    from .modeling import AUX_NORM_ORDER_LEGACY, VLConfig

    from .memoria import scala, opzioni
    scala(cfg)
    xy, gate = opzioni(cfg)
    return VLConfig(decoder_path=decoder_path, vision_path=vision_path, vision_precision=cfg["vision_precision"],
                    projector_input_norm=cfg["projector_input_norm"], vision_feature_block=cfg.get("vision_feature_block"),
                    scala_lettori=cfg.get("scala_lettori"), variante=cfg.get("variante"),
                    coordinate_chiavi=xy, gate_dinamico=gate,
                    memoria=cfg.get("memoria"), vision_token_rows="memoria" not in cfg,
                    vision_aux=cfg.get("rami_ausiliari") or None, aux_reinjection=cfg.get("reiniezione", "diretta"),
                    aux_norm_order=cfg.get("norma_rami", AUX_NORM_ORDER_LEGACY))


def controlla_modello(cfg: dict, model) -> None:
    """Ordine delle patch, blocchi dell'encoder (formati con il blocco) e del decoder (formato con i rami)."""
    if model.patch_order != ORDINE_PATCH[cfg["encoder"]]:
        raise RuntimeError(f"ordine delle patch {model.patch_order} per {cfg['encoder']}")
    if tuple(cfg.get("memoria",()))!=getattr(model,"sites",()):
        raise RuntimeError("siti Memoria diversi dal modello")
    if "memoria" in cfg:
        from .memoria import verifica_scala
        verifica_scala(model, cfg)
    if "vision_feature_block" in cfg and model.vision_blocks != BLOCCHI_ENCODER[cfg["encoder"]]:
        raise RuntimeError(f"{cfg['encoder']}: {model.vision_blocks} blocchi, attesi {BLOCCHI_ENCODER[cfg['encoder']]}")
    if "rami_ausiliari" in cfg and model.decoder_layers != BLOCCHI_DECODER:
        raise RuntimeError(f"decoder con {model.decoder_layers} blocchi, attesi {BLOCCHI_DECODER}")


def processore(encoder: str, memoria=None):
    """LimiteVLProcessor col tokenizer di Violetto e l'ordine delle patch dell'encoder della config."""
    from .processing import LimiteVLProcessor

    return LimiteVLProcessor.from_pretrained(str(snapshot_violetto()), patch_order=ORDINE_PATCH[encoder], memory=bool(memoria))


def costruisci(cfg: dict, device, adapter: Path | None = None, controlla_blocco: bool = True):
    """(modello, processore, info) della config, con l'adapter dato. Seme della config subito prima di from_pretrained:
    senza adapter fissa l'inizializzazione del proiettore, dei rami e dei delimitatori. controlla_blocco=False solo per
    pesi iniziali comuni ai rami, verificati a parte (pilota1_addestramento.verifica_inizializzazione); un checkpoint di
    ripresa o di valutazione deve avere il blocco della config. I rami ausiliari dell'adapter devono essere sempre quelli
    della config (load_adapter). La torre BF16 la carica from_pretrained da vision_precision."""
    import torch

    from .modeling import LimiteVLForConditionalGeneration

    violetto, snap = snapshot_violetto(), snapshot_encoder(cfg["encoder"])
    config = vl_config(cfg, str(violetto), str(snap))
    torch.manual_seed(cfg["seme"])
    model = LimiteVLForConditionalGeneration.from_pretrained(config, dtype=torch.bfloat16, device=str(device),
                                                             adapter_dir=str(adapter) if adapter else None,
                                                             check_block=controlla_blocco)
    controlla_modello(cfg, model)
    return model, processore(cfg["encoder"], cfg["memoria"]) if "memoria" in cfg else processore(cfg["encoder"]), info_modello(model, snap, violetto)


def carica_violetto(device):
    """Violetto congelato da solo, lo snapshot del decoder di C3: BF16, attenzione sdpa, in valutazione."""
    import torch

    modeling = limite_code.load()
    return modeling.LimiteForCausalLM.from_pretrained(str(snapshot_violetto()), local_files_only=True,
                                                      dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()


# ---------------------------------------------------------------- descrizione del modello costruito

def norm_adapter(names) -> list[str]:
    """γ e β delle LayerNorm apprese del proiettore e dei rami ausiliari, nell'ordine dato: AdamW con weight decay
    zero. norm.* è la norm per patch (projector_input_norm "layernorm-affine"), block_norm.* quella dopo il 2×2 dei rami
    (norma_rami "post-shuffle")."""
    import re

    return [n for n in names if re.fullmatch(r"(projector|aux_projectors\.\d+)\.(norm|block_norm)\.(weight|bias)", n)]


def info_modello(model, snap, violetto) -> dict:
    """Precisioni, proiettore, blocco dell'encoder e rami ausiliari del modello costruito."""
    import torch

    info = {"snapshot_encoder": str(snap), "violetto": str(violetto), "ordine_patch": model.patch_order,
            "precisione": {"decoder": str(next(model.language_model.parameters()).dtype),
                           "encoder_pesi": str(next(model.vision.parameters()).dtype),
                           "encoder_calcolo": model.config.vision_precision,
                           "proiettore": str(model.projector.fc1.weight.dtype),
                           "norm_proiettore": model.projector.input_norm,
                           "attenzione_decoder": model.language_model.config._attn_implementation},
            "proiettore": {"ingresso": model.projector.fc1.in_features, "nascosto": model.projector.fc1.out_features,
                           "uscita": model.projector.fc2.out_features,
                           "parametri": sum(p.numel() for p in model.projector.parameters()),
                           "norm": model.projector.input_norm,
                           "norm_apprese": norm_adapter(n for n, _ in model.named_parameters())},
            "blocco_encoder": {"vision_feature_block": model.config.vision_feature_block,
                               "blocchi_encoder": model.vision_blocks,
                               "blocco_effettivo": (None if model.vision_blocks is None else
                                                    model.vision_blocks - 1 if model.feature_block() is None
                                                    else model.feature_block())},
            "tf32_globale": {"matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32}}
    if getattr(model.config, "variante", None):
        info["variante"] = model.config.variante
    if getattr(model,"sites",()):
        info["memoria"] = list(model.sites)
        info["scala_lettori"] = {s:r.scala for s,r in model.readers.items()}
    if getattr(model, "aux", ()):
        info["rami_ausiliari"] = [{"blocco_vit": b, "inserimento": d,
                                   "parametri": sum(p.numel() for p in model.aux_projectors[str(b)].parameters()),
                                   "norm": model.aux_projectors[str(b)].input_norm,
                                   "ingresso": model.aux_projectors[str(b)].fc1.in_features,
                                   "nascosto": model.aux_projectors[str(b)].fc1.out_features,
                                   "uscita": model.aux_projectors[str(b)].fc2.out_features} for b, d in model.aux]
        for r, (b, _) in zip(info["rami_ausiliari"], model.aux):
            r["ordine_norm"] = model.aux_projectors[str(b)].norm_order
            r["elementi_norm_blocco"] = (None if model.aux_projectors[str(b)].block_norm is None
                                         else model.aux_projectors[str(b)].block_norm.normalized_shape[0])
        info["blocchi_decoder"] = model.decoder_layers
        info["reiniezione"] = model.config.aux_reinjection
        info["norma_rami"] = model.config.aux_norm_order
    info["parametri_adapter"] = sum(v.numel() for v in model.adapter_state_dict().values())
    return info


def precisione_effettiva(model) -> dict:
    """Precisione del modello costruito: dtype dei pesi dell'encoder e suo calcolo, modo dei prodotti del modello e di
    ciascuna fc1 e fc2 dei proiettori, dtype dei tensori dell'adapter."""
    adapter = model.adapter_parameter_names()
    return {"encoder_pesi": sorted({str(p.dtype) for p in model.vision.parameters()}),
            "encoder_calcolo": model.config.vision_precision, "prodotti_proiettori": model.projector_matmul,
            "prodotti_strati": {f"{k}.{s}": getattr(p, s).matmul for k, p in model.projector_modules().items()
                                for s in ("fc1", "fc2")} | {
                f"readers.{k}.{s}":getattr(r,s).matmul for k,r in getattr(model,"readers",{}).items() for s in r.prodotti},
            "adapter": sorted({str(p.dtype) for n, p in model.named_parameters() if n in adapter})}


def gpu() -> dict | None:
    """Nome, memoria e identificativi della GPU 0 (tempi e memoria dipendono dalla GPU assegnata)."""
    import torch

    if not torch.cuda.is_available():
        return None
    p = torch.cuda.get_device_properties(0)
    return {"nome": p.name, "memoria_totale_byte": int(p.total_memory),
            **{k: str(getattr(p, k)) for k in ("uuid", "pci_bus_id") if getattr(p, k, None) is not None}}


def carica_corrente(stato, checkpoint, digest, piano, *, bivio=False, limite_ripresa=None):
    """Ripristino completo per inferenza imposta e training. Mai sovrapporre i soli adapter."""
    model = stato.model
    model.train()
    model.vision.eval()
    model.check_tied()
    info = stato.carica(checkpoint, digest, piano, bivio, limite_ripresa=limite_ripresa)
    model.check_tied()
    return info
