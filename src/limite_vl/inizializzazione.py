"""Adapter iniziale su CPU per le ricette F1 (scheda del pilota, §§15, 18, 19, 23).

Con seme 0 i delimitatori e i rami usano le estrazioni di f1_livello e f1_architetture. Il principale
parte dal proprio seme subito prima del costruttore VL, indipendentemente dal caricamento degli snapshot.
Il riferimento storico continua a usare il file del job 32191.
"""
from __future__ import annotations

import math
from pathlib import Path

from . import caricamento

SEME_DELIMITATORI = 1
SEME_AUSILIARI = 20261203


def scala_righe(rows) -> float:
    """σ in float32: radice della media dei quadrati degli elementi."""
    import torch

    r = rows.detach().to(torch.float32)
    return float(torch.sqrt(torch.mean(r * r)))


def delimitatori_casuali(rows, seme: int = SEME_DELIMITATORI):
    """(delimitatori, σ): N(0, σ²) in float32 con la forma di rows, da un generatore CPU dedicato col seme dato; σ è
    scala_righe(rows), usata come float32."""
    import torch

    sigma = scala_righe(rows)
    g = torch.Generator(device="cpu").manual_seed(seme)
    z = torch.randn(tuple(rows.shape), generator=g, dtype=torch.float32)
    return z * torch.tensor(sigma, dtype=torch.float32), sigma


def seme_ausiliario(blocco: int, seme: int = 0) -> int:
    return (SEME_AUSILIARI + seme) * 100 + blocco


def pesi_ausiliario(blocco: int, ingresso: int, nascosto: int, uscita: int, seme: int = 0) -> dict:
    """Tensori float32 del ramo del blocco: fc1 U(±1/√ingresso) (peso, poi bias) dal generatore CPU col seme
    seme_ausiliario(blocco, seme); fc2 a zero."""
    import torch

    g = torch.Generator(device="cpu").manual_seed(seme_ausiliario(blocco, seme))
    bound = 1.0 / math.sqrt(ingresso)
    w1 = torch.empty(nascosto, ingresso, dtype=torch.float32).uniform_(-bound, bound, generator=g)
    b1 = torch.empty(nascosto, dtype=torch.float32).uniform_(-bound, bound, generator=g)
    return {"fc1.weight": w1, "fc1.bias": b1, "fc2.weight": torch.zeros(uscita, nascosto, dtype=torch.float32),
            "fc2.bias": torch.zeros(uscita, dtype=torch.float32)}


def salva_iniziale(modello: dict, seme: int, out: Path) -> dict:
    """Costruttore VL ordinario, coi soli parametri dell'adapter su CPU. Salva in una cartella nuova."""
    import torch
    from safetensors.torch import load_file

    from . import limite_code
    from .modeling import (ADAPTER_WEIGHTS, PATCH_ORDER,
                           LimiteVLForConditionalGeneration, load_vision_tower, vision_model_type)

    violetto = caricamento.snapshot_violetto()
    config = caricamento.vl_config(modello, str(violetto), str(caricamento.snapshot_encoder(modello["encoder"])))
    if PATCH_ORDER[vision_model_type(config.vision_path)] != "rows":
        raise ValueError(f"{config.vision_path}: atteso SigLIP2")
    # Stessi moduli e controlli di blocchi del trainer, senza allocare i pesi congelati né caricare il tokenizer.
    lm = limite_code.load()
    with torch.random.fork_rng(devices=[]):
        with torch.device("meta"):
            decoder = lm.LimiteForCausalLM(lm.LimiteConfig.from_pretrained(config.decoder_path, local_files_only=True))
            vision = load_vision_tower(config.vision_path, torch.float32, weights=False)
        torch.default_generator.manual_seed(seme)
        model = LimiteVLForConditionalGeneration(config, decoder, vision)
    model.remove_hooks()
    caricamento.controlla_modello(modello, model)

    sigma = None
    semi = {}
    if model.sites:
        with torch.random.fork_rng(devices=[]):
            for site,reader in model.readers.items():
                semi[site] = (20261227+seme)*100+int(site)
                torch.default_generator.manual_seed(semi[site])
                for name in "qkvo":
                    getattr(reader,name).reset_parameters()
    else:
        model.vision_token_embeds, sigma = prepara_delimitatori(violetto,decoder,seme)

    # Le norm restano quelle del costruttore (γ = 1, β = 0). Le estrazioni sequenziali dei rami si sostituiscono
    # per blocco, senza dipendere dagli altri rami o dal punto d'inserimento.
    for b, _ in model.aux:
        ramo = model.aux_projectors[str(b)]
        pesi = pesi_ausiliario(b, ramo.fc1.in_features, ramo.fc1.out_features, ramo.fc2.out_features, seme)
        ramo.load_state_dict({**ramo.state_dict(), **pesi})

    out.mkdir()
    model.save_adapter(str(out))
    attesi = model.adapter_state_dict()
    riletti = load_file(str(out / ADAPTER_WEIGHTS))
    if attesi.keys() != riletti.keys() or any(
            t.dtype != torch.float32 or riletti[k].dtype != t.dtype or riletti[k].shape != t.shape
            or not torch.equal(t.reshape(-1).view(torch.uint8), riletti[k].reshape(-1).view(torch.uint8)) for k, t in attesi.items()):
        raise RuntimeError("adapter salvato diverso dai tensori iniziali")
    model.load_adapter(str(out))  # controllo stretto della configurazione, senza le esenzioni dei pesi storici
    if model.sites:
        return {"seme_principale":seme, "semi_lettori":semi}
    return {"seme_principale": seme, "seme_delimitatori": SEME_DELIMITATORI + seme, "sigma_delimitatori": sigma,
            "semi_rami": {str(b): seme_ausiliario(b, seme) for b, _ in model.aux}}


def prepara_delimitatori(violetto,decoder,seme):
    import torch
    from safetensors import safe_open
    from .modeling import VISION_START_ID, VISION_END_ID
    # La copia delle due righe nel costruttore è su meta. Leggere solo queste righe, in BF16 come nel trainer.
    with safe_open(str(violetto / "model.safetensors"), framework="pt") as f:
        embed = f.get_slice("model.embed_tokens.weight")
        if tuple(embed.get_shape()) != decoder.get_input_embeddings().weight.shape:
            raise ValueError("forma degli embedding di Violetto incompatibile con la configurazione")
        rows = embed[[VISION_START_ID, VISION_END_ID]].bfloat16()
    delimitatori, sigma = delimitatori_casuali(rows, SEME_DELIMITATORI + seme)
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"scala dei delimitatori di Violetto non valida: {sigma}")
    return torch.nn.Parameter(delimitatori), sigma
