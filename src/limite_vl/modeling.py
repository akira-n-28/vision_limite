"""LimiteVLForConditionalGeneration: encoder SigLIP2 NaFlex o Kanana-2 (tiny, medium), proiettore pixel shuffle 2x2 + MLP,
Limite invariato.

Ordine delle patch (PATCH_ORDER): SigLIP2 le riceve e le restituisce riga per riga, e il proiettore le raggruppa nei
blocchi 2x2; Kanana-2 le riceve e le restituisce già per blocchi 2x2 (processing.image_to_patches(order="blocks"), come il
suo processore), e il proiettore concatena 4 patch consecutive senza riordinarle. Tiny e medium usano lo stesso codice
(kanana_code) e lo stesso percorso.

Il decoder è il LimiteForCausalLM originale (copia verificata, limite_code.py), senza modifiche al
suo forward: LimiteModel rifiuta inputs_embeds perché i value embeddings sono un secondo lookup per
token, quindi le immagini entrano con due forward hook sugli embedding.

- embed_tokens: le posizioni <|image_pad|> ricevono l'output del proiettore, prima della rms_norm
  iniziale (che è anche il tap x(0) del MUDD); <|vision_start|> e <|vision_end|> ricevono righe
  addestrabili (vision_token_embeds, F1) inizializzate dalle righe originali.
- value_embeds: contributo azzerato sulle posizioni <|image_pad|> (image_value_embeds="zero"),
  altrimenti tutte riceverebbero il vettore di <|image_pad|>.

Così il ciclo dei layer, il MUDD, le cache e generate() restano quelli del modello originale, e un
input solo testo dà esattamente gli stessi logit di Violetto. Le feature di un forward si consumano al
primo lookup degli embedding (il prefill, in generate()).

Livello di SigLIP2 (VLConfig.vision_feature_block, scheda §15): None o l'indice dell'ultimo blocco danno il percorso
storico, last_hidden_state dopo la post_layernorm. Con un indice k minore, durante la chiamata all'encoder
vision.encoder.layers contiene solo i blocchi 0..k: l'encoder di Transformers 5.6.2 li esegue in ordine e applica la
stessa post_layernorm congelata una volta, quindi il proiettore riceve post_layernorm(hidden_states[k + 1]) e i blocchi
successivi non si eseguono. Fuori dalla chiamata l'encoder resta intero, con gli stessi pesi in tutti i rami.

Rami ausiliari (VLConfig.vision_aux, scheda §18): ogni ramo legge l'uscita di un blocco k di SigLIP2 (hidden_states[k + 1],
senza post_layernorm), catturata con un forward hook nella stessa passata che alimenta il principale (blocchi 0..k
eseguiti una volta per gruppo), la normalizza per patch (LayerNorm senza parametri), la raggruppa 2x2 come il principale
e la proietta con un MLP proprio 4C -> aux_hidden -> 1280 (GELU), con la seconda matrice e il bias d'uscita a zero. Con
projector_input_norm "layernorm-affine" (ricetta del 2026-12-04, scheda §19) la LayerNorm di ogni ramo, come quella del
principale, ha γ e β propri. La somma è diretta e tocca solo le posizioni <|image_pad|>:
- inserimento "ingresso" (fusione): l'uscita si somma, in float32, a quella del principale prima dell'hook degli
  embedding, quindi entra nella rms_norm iniziale, cioè nel tap x(0) del MUDD;
- inserimento j (reiniezione, come DeepStack): l'uscita si somma, in float32 con un solo arrotondamento, all'uscita del
  blocco j del decoder, con un forward hook su quel blocco. L'hook degli embedding arma il residuo con le posizioni
  delle immagini quando consuma le feature (il prefill); l'hook del blocco lo consuma una volta, quindi i passi di
  decodifica con la cache non ricevono nulla. Un residuo non consumato alla fine del forward è un errore.
Con le uscite a zero ogni somma aggiunge +0 e il modello dà gli stessi logit del solo principale.

Modalità della reiniezione (VLConfig.aux_reinjection, incarico di Davide del 2026-12-04, scheda §21): "diretta" è la
somma qui sopra, h + r; "rms" riscala il residuo con l'RMS dello stato lungo i canali, token per token,
h + rms(h).detach() · r (reinjection_sum), con il gradiente fermato soltanto sulla scala. La fusione all'ingresso non
cambia. La modalità si salva in vl_config.json; un vl_config.json senza il campo è della somma diretta.

Ordine della norm nei rami ausiliari (VLConfig.aux_norm_order, incarico di Davide del 2026-12-05, scheda §23):
- "post-shuffle", il default nuovo: il ramo raggruppa prima le quattro patch del blocco 2x2 (feature grezze
  hidden_states[k + 1], riga per riga come il principale), poi applica una LayerNorm affine standard sui 4C canali del
  vettore concatenato (block_norm, nn.LayerNorm(4C) con 4C scale γ e 4C bias β propri del ramo, 1 e 0 all'inizio),
  poi l'MLP;
- "pre-shuffle", il comportamento originale dei rami: LayerNorm per patch sui C canali (con γ e β di C elementi se
  projector_input_norm è "layernorm-affine"), poi il 2x2.
Il proiettore principale non cambia (norm per patch prima del 2x2). L'ordine si salva in vl_config.json; un
vl_config.json senza il campo è "pre-shuffle" (AUX_NORM_ORDER_LEGACY), e load_adapter rifiuta sempre, prima di toccare i
pesi, un adapter coi rami di un ordine diverso da quello del modello (i tensori della norm hanno nomi e forme diversi).

Precisione delle matrici dei proiettori in inferenza (set_projector_precision, incarico di Davide del 2026-12-06, scheda
§25): "fp32", il percorso storico, oppure "bf16", con fc1 e fc2 del principale e dei rami sostituite una volta da
ProjectorLinearBF16 (matrice bfloat16, bias float32). Solo inferenza: non si salva, e save_adapter, set_trainable e il
caricamento dell'adapter la rifiutano.

Prodotti dei proiettori in bf16 nel training (set_projector_matmul, precisione mista scelta da Davide per i training
successivi, collaudo della scheda §26): fc1 e fc2 del principale e dei rami sono ProjectorLinear, un nn.Linear con gli
stessi tensori, la stessa inizializzazione e, per default ("fp32"), lo stesso forward. Con "bf16" i pesi restano float32
(pesi master, addestrabili, negli stati degli ottimizzatori) e a ogni forward l'ingresso e la matrice si convertono in
bf16; il prodotto accumula e restituisce float32 (linear_bf16_float32, gli stessi fattori e la stessa moltiplicazione di
ProjectorLinearBF16), il bias float32 si somma in float32. Nel backward il gradiente in arrivo si arrotonda a bf16 e i due
prodotti (gradiente dell'ingresso e della matrice) usano fattori bf16 con accumulo e uscita float32. Norm, GELU, RMS e
somma della reiniezione non cambiano. Non si salva: è una scelta di calcolo, i pesi dell'adapter restano float32.
"""
from __future__ import annotations

import json
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import limite_code, memoria
from .processing import IMAGE_PAD_ID, MERGE, PATCH_DIM, PATCH_SIZE, VISION_END_ID, VISION_START_ID, image_pad_runs
from .train_utils import chunked_ce

# Normalizzazione (preprocessor_config.json), uguale per SigLIP2 e Kanana-2: rescale 1/255, media e deviazione 0.5.
PIXEL_MEAN = 0.5
PIXEL_STD = 0.5
ADAPTER_WEIGHTS = "vl_adapter.safetensors"
ADAPTER_CONFIG = "vl_config.json"
# Ordine delle patch in ingresso e in uscita per model_type: del config.json dello snapshot e del config dell'encoder.
PATCH_ORDER = {"siglip2": "rows", "siglip2_vision_model": "rows", "kanana2_vision_encoder": "blocks"}
PROJECTOR_NORMS = ("none", "layernorm", "layernorm-affine")
PROJECTOR_NORM_LEGACY = "none"  # vl_config.json senza projector_input_norm (adapter precedenti al pilota 1, ad71789)
IMAGE_VALUE_EMBEDS = ("zero", "token")
IMAGE_VALUE_EMBEDS_LEGACY = "zero"  # vl_config.json senza image_value_embeds (il default di VLConfig da F0)
AUX_NORMS = ("layernorm", "layernorm-affine")  # i rami ausiliari normalizzano sempre le patch
PROJECTOR_NORM_EPS = 1e-6
AUX_INPUT = "ingresso"  # inserimento di un ramo ausiliario sommato all'ingresso (fusione)
AUX_REINJECTION = ("diretta", "rms")  # modalità della somma nei punti di reiniezione (VLConfig.aux_reinjection)
AUX_REINJECTION_LEGACY = "diretta"  # vl_config.json senza aux_reinjection (checkpoint precedenti alla scheda §21)
AUX_KEYS = ("blocco_vit", "inserimento")
AUX_NORM_ORDERS = ("pre-shuffle", "post-shuffle")  # ordine della norm nei rami ausiliari (VLConfig.aux_norm_order)
AUX_NORM_ORDER_DEFAULT = "post-shuffle"  # default nuovo dei rami (scheda §23)
AUX_NORM_ORDER_LEGACY = "pre-shuffle"  # vl_config.json senza aux_norm_order (checkpoint precedenti alla scheda §23)
PROJECTOR_PRECISIONS = ("fp32", "bf16")  # matrici dei proiettori in inferenza (set_projector_precision, scheda §25)
PROJECTOR_MATMULS = ("fp32", "bf16")  # prodotti dei proiettori con pesi master float32 (set_projector_matmul, scheda §26)


def vision_model_type(path: str) -> str:
    """model_type del config.json dello snapshot dell'encoder."""
    model_type = json.loads((Path(path) / "config.json").read_text()).get("model_type")
    if model_type not in PATCH_ORDER:
        raise ValueError(f"{path}: encoder {model_type!r} non supportato ({sorted(PATCH_ORDER)})")
    return model_type


def kanana_patches(pixels: Tensor, temporal: int) -> Tensor:
    """Patch normalizzate (..., 16·16·3), pixel riga per riga e canali in fondo -> formato del processore di Kanana-2
    (..., 3·temporal·16·16): canali, poi i fotogrammi (l'immagine ripetuta), poi righe e colonne della patch.
    Non cambia l'ordine delle patch."""
    lead = pixels.shape[:-1]
    x = pixels.reshape(*lead, PATCH_SIZE, PATCH_SIZE, 3).movedim(-1, -3).unsqueeze(-3)
    return x.expand(*lead, 3, temporal, PATCH_SIZE, PATCH_SIZE).reshape(*lead, 3 * temporal * PATCH_SIZE * PATCH_SIZE)


@dataclass
class VLConfig:
    decoder_path: str  # snapshot di Violetto (o checkpoint del decoder addestrato)
    vision_path: str  # snapshot di SigLIP2 NaFlex (so400m o base) o di Kanana-2 Vision Encoder (tiny o medium)
    projector_hidden: int = 2560
    image_value_embeds: str = "zero"  # "zero" | "token" (ablation: vettore di <|image_pad|>)
    vision_token_rows: bool = True
    # Precisione dell'encoder congelato. In bf16 SigLIP2 so400m si allontana molto da fp32 (job 29446:
    # differenza relativa media 26% sull'ultimo hidden state, 13% dopo il proiettore) e l'output cambia
    # del 5-13% con la composizione del batch (job 29445); TF32 resta entro il 2% (0.7% dopo il
    # proiettore) a circa 4 volte il costo di bf16. "bf16" | "tf32" | "fp32". Riguarda solo l'encoder (compresa la sua
    # post_layernorm): le feature passano in float32 al confine coi proiettori (_encode_groups, scheda §24) e i flag
    # TF32 valgono solo nel forward dell'encoder (_vision_tf32).
    vision_precision: str = "tf32"
    # Norm delle feature di ogni patch prima del 2x2. "none": la baseline storica. "layernorm": LayerNorm sui canali di
    # ogni patch, senza parametri appresi (media 0, varianza 1, eps PROJECTOR_NORM_EPS), scelta sperimentale comune ai
    # tre encoder del pilota 1 (scheda §8): Kanana-2 restituisce feature senza norm finale, SigLIP2 dopo post_layernorm.
    # "layernorm-affine" (scheda §19): la stessa norm seguita da y·γ + β, con γ e β appresi per canale (1 e 0
    # all'inizio), propri del proiettore principale e di ciascun ramo ausiliario; con γ = 1 e β = 0 l'uscita coincide
    # bit per bit con "layernorm". I rami ausiliari usano "layernorm-affine" se la usa il principale, altrimenti la
    # LayerNorm senza parametri (aux_input_norm).
    projector_input_norm: str = "none"
    # Blocco di SigLIP2, indice da zero, la cui uscita entra nel proiettore dopo la post_layernorm congelata, applicata
    # una volta. None: l'ultimo blocco (last_hidden_state), il comportamento storico; l'indice dell'ultimo blocco dà lo
    # stesso percorso. Solo SigLIP2. Si salva in vl_config.json; load_adapter rifiuta un adapter di un altro blocco.
    vision_feature_block: int | None = None
    # Rami ausiliari (scheda §18): [{"blocco_vit": k, "inserimento": "ingresso" | j}, ...], blocchi di SigLIP2 da zero
    # (k non oltre il blocco del principale) e blocchi del decoder da zero; None o [] = nessun ramo. Solo SigLIP2. Si
    # salvano in vl_config.json nella forma normale (aux_json) e load_adapter rifiuta rami diversi.
    vision_aux: list | None = None
    aux_hidden: int = 1280  # larghezza nascosta dell'MLP di ogni ramo ausiliario
    # Somma nei punti di reiniezione (scheda §21): "diretta" h + r; "rms" h + rms(h).detach() · r, con rms lungo i
    # canali di ogni token immagine (reinjection_sum). "rms" vale solo con almeno un ramo reiniettato. Si salva in
    # vl_config.json; un vl_config.json senza il campo è "diretta" (AUX_REINJECTION_LEGACY).
    aux_reinjection: str = "diretta"
    # Ordine della norm nei rami ausiliari (scheda §23): "post-shuffle" (default nuovo) 2x2, poi LayerNorm affine sui
    # 4C canali del blocco; "pre-shuffle" LayerNorm per patch (aux_input_norm), poi 2x2, come i rami fino alla scheda
    # §22. Il principale non cambia. Si salva in vl_config.json; un vl_config.json senza il campo è "pre-shuffle"
    # (AUX_NORM_ORDER_LEGACY): i checkpoint storici si rileggono col comportamento originale. Senza rami non conta.
    aux_norm_order: str = AUX_NORM_ORDER_DEFAULT
    memoria: list[int] | None = None
    scala_lettori: str | None = None
    coordinate_chiavi: bool = False
    gate_dinamico: bool = False
    variante: str | None = None


def aux_spec(spec, vision_blocks: int | None = None, feature_block: int | None = None,
             decoder_layers: int | None = None) -> tuple[tuple[int, str | int], ...]:
    """Forma normale dei rami ausiliari: tupla di (blocco_vit, inserimento) in ordine di blocco, () senza rami.
    Errore (ValueError) per voci che non sono dizionari con le sole chiavi AUX_KEYS, blocchi non interi o ripetuti,
    inserimenti diversi da AUX_INPUT e da un intero, due rami nello stesso blocco del decoder. Con vision_blocks: blocco
    entro 0..blocco del principale (feature_block in forma normale, None = ultimo); con decoder_layers: inserimento
    entro 0..decoder_layers - 1."""
    if spec is None:
        return ()
    if not isinstance(spec, (list, tuple)):
        raise ValueError(f"vision_aux={spec!r}: serve un elenco")
    out = []
    for item in spec:
        if not isinstance(item, dict) or set(item) != set(AUX_KEYS):
            raise ValueError(f"ramo ausiliario {item!r}: servono le chiavi {AUX_KEYS}")
        block, dest = item["blocco_vit"], item["inserimento"]
        if isinstance(block, bool) or not isinstance(block, int):
            raise ValueError(f"ramo ausiliario {item!r}: blocco_vit non intero")
        if dest != AUX_INPUT and (isinstance(dest, bool) or not isinstance(dest, int)):
            raise ValueError(f"ramo ausiliario {item!r}: inserimento {AUX_INPUT!r} o un blocco del decoder")
        out.append((block, dest))
    blocks = [b for b, _ in out]
    dests = [d for _, d in out if d != AUX_INPUT]
    if len(set(blocks)) != len(blocks):
        raise ValueError(f"rami ausiliari con blocchi ripetuti: {blocks}")
    if len(set(dests)) != len(dests):
        raise ValueError(f"due rami ausiliari dopo lo stesso blocco del decoder: {dests}")
    if vision_blocks is not None:
        top = vision_blocks - 1 if feature_block is None else feature_block
        if any(not 0 <= b <= top for b in blocks):
            raise ValueError(f"rami ausiliari {blocks}: blocchi ammessi 0..{top} (il principale legge il blocco {top})")
    if decoder_layers is not None and any(not 0 <= d < decoder_layers for d in dests):
        raise ValueError(f"rami ausiliari dopo i blocchi {dests}: il decoder ha {decoder_layers} blocchi")
    return tuple(sorted(out, key=lambda x: x[0]))


def aux_input_norm(projector_input_norm: str) -> str:
    """Norm per patch dei rami ausiliari: "layernorm-affine" (γ e β propri del ramo) se il principale la usa,
    altrimenti la LayerNorm senza parametri dei collaudi precedenti (job 32110)."""
    return "layernorm-affine" if projector_input_norm == "layernorm-affine" else "layernorm"


def aux_json(aux: tuple[tuple[int, str | int], ...]) -> list[dict] | None:
    """Forma di vl_config.json e delle config del trainer: None senza rami."""
    return [{"blocco_vit": b, "inserimento": d} for b, d in aux] or None


def reinjection_sum(hidden: Tensor, residual: Tensor, mode: str = "diretta") -> Tensor:
    """Stato dopo la reiniezione per i token immagine: hidden (token, canali) è l'uscita del blocco del decoder prima
    della somma, residual l'uscita del ramo. In float32 con un solo arrotondamento al dtype di hidden.
    "diretta": h + r. "rms": h + scala · r, con scala = sqrt(mean(h²)) lungo i canali di ogni token, calcolata su
    h.detach(): il gradiente si ferma soltanto sulla scala, mentre la via diretta di h e quella di r restano
    differenziabili (∂/∂h = identità, ∂/∂r = scala). Con r = 0 entrambe restituiscono h."""
    h32 = hidden.float()
    if mode == "rms":
        scale = h32.detach().square().mean(dim=-1, keepdim=True).sqrt()
        return (h32 + scale * residual.float()).to(hidden.dtype)
    if mode != "diretta":
        raise ValueError(f"aux_reinjection={mode!r}, ammesse {AUX_REINJECTION}")
    return (h32 + residual.float()).to(hidden.dtype)


def vision_blocks(vision: nn.Module) -> int | None:
    """Numero di blocchi dell'encoder (vision.encoder.layers, SigLIP2); None se l'encoder non ha quell'elenco."""
    layers = getattr(getattr(vision, "encoder", None), "layers", None)
    return len(layers) if isinstance(layers, nn.ModuleList) else None


@dataclass
class VLOutput:
    loss: Tensor | None
    hidden_states: Tensor  # dopo la norm finale
    past_key_values: object | None = None


def load_vision_tower(path: str, dtype: torch.dtype, attn_implementation: str = "sdpa", weights: bool = True):
    """Siglip2VisionModel senza testa di pooling, pesi letti dalle sole chiavi vision_model.* del checkpoint.
    weights=False: pesi casuali, per i controlli su CPU che dipendono solo dal codice e dalla configurazione."""
    from safetensors import safe_open
    from transformers import Siglip2Config, Siglip2VisionModel

    config = Siglip2Config.from_pretrained(path, local_files_only=True).vision_config
    config.vision_use_head = False
    config._attn_implementation = attn_implementation
    model = Siglip2VisionModel(config)
    if weights:
        prefix, state = "vision_model.", {}
        with safe_open(str(Path(path) / "model.safetensors"), framework="pt") as f:
            for key in f.keys():
                if key.startswith(prefix) and not key.startswith(prefix + "head."):
                    state[key[len(prefix):]] = f.get_tensor(key)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"encoder visivo: chiavi mancanti {missing[:5]}, inattese {unexpected[:5]}")
    return model.to(dtype).eval()


def load_kanana_vision(path: str, dtype: torch.dtype, attn_implementation: str = "sdpa", weights: bool = True):
    """Kanana2VisionEncoder (tiny o medium) dal codice verificato dello snapshot (kanana_code, niente
    trust_remote_code); pesi da model.safetensors con tutte e sole le chiavi del modello. Senza norm finale: secondo il
    codice di Kanana la applica il merger a valle. weights=False: pesi casuali, come in load_vision_tower."""
    from . import kanana_code

    modeling = kanana_code.load(path)
    pre = kanana_code.preprocessor_config(path)
    if (pre["patch_size"], pre["merge_size"], pre["image_mean"], pre["image_std"]) != (
            PATCH_SIZE, MERGE, [PIXEL_MEAN] * 3, [PIXEL_STD] * 3):
        raise ValueError(f"{path}: preprocessor_config.json diverso da patch {PATCH_SIZE}, blocchi {MERGE}, media e "
                         f"deviazione {PIXEL_MEAN}")
    config = modeling.Kanana2VisionEncoderConfig.from_pretrained(path, local_files_only=True)
    config._attn_implementation = attn_implementation
    model = modeling.Kanana2VisionEncoder(config)
    if weights:
        from safetensors.torch import load_file

        missing, unexpected = model.load_state_dict(load_file(str(Path(path) / "model.safetensors")), strict=False)
        if missing or unexpected:
            raise RuntimeError(f"encoder Kanana-2: chiavi mancanti {missing[:5]}, inattese {unexpected[:5]}")
    return model.to(dtype).eval()


class PatchAffine(nn.Module):
    """γ (weight) e β (bias) per canale della LayerNorm appresa del proiettore, 1 e 0 all'inizio. Si applicano
    all'uscita di F.layer_norm senza parametri come y·γ + β, invece di passarli al kernel della norm: con i valori
    iniziali y·1 + 0 = y esattamente, quindi il proiettore dà le stesse uscite bit per bit della norm senza parametri
    (equivalenza al passo zero con i collaudi precedenti, scheda §19). Il calcolo segue la promozione dei tipi (feature
    bf16 e parametri float32 danno float32)."""

    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, y: Tensor) -> Tensor:
        return y * self.weight + self.bias


def matmul_bf16_float32(x: Tensor, weight: Tensor) -> Tensor:
    """x (..., in) per weight (out, in) bfloat16: x si converte una volta in bfloat16, il prodotto accumula in float32 e
    restituisce float32 senza arrotondare l'uscita (torch.mm con out_dtype, come la testa di Violetto). mm.dtype esiste
    solo su CUDA: su CPU gli stessi fattori bf16 si moltiplicano in float32 (prodotti esatti, accumulo float32)."""
    a = x.reshape(-1, x.shape[-1]).to(torch.bfloat16)
    if a.is_cuda:
        out = torch.mm(a, weight.t(), out_dtype=torch.float32)
    else:
        out = torch.mm(a.float(), weight.t().float())
    return out.reshape(*x.shape[:-1], weight.shape[0])


class ProjectorLinearBF16(nn.Module):
    """fc1 o fc2 di un proiettore con la matrice in bfloat16, solo inferenza (scheda §25). Si costruisce una volta da un
    nn.Linear float32 (set_projector_precision): weight = matrice arrotondata a bf16, bias = copia float32. Forward:
    ingresso float32 convertito in bf16, prodotto bf16 × bf16 con accumulo e uscita float32 (matmul_bf16_float32), poi il
    bias float32 sommato in float32. Stessi nomi dei tensori di nn.Linear (weight, bias)."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        if linear.bias is None:
            raise ValueError("ProjectorLinearBF16: serve un nn.Linear con bias")
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.weight = nn.Parameter(linear.weight.detach().to(torch.bfloat16).clone(), requires_grad=False)
        self.bias = nn.Parameter(linear.bias.detach().float().clone(), requires_grad=False)

    def forward(self, x: Tensor) -> Tensor:
        return matmul_bf16_float32(x, self.weight) + self.bias


def mm_bf16_float32(a: Tensor, b: Tensor) -> Tensor:
    """a @ b con fattori bfloat16 2D: accumulo e uscita float32 (torch.mm con out_dtype su CUDA; su CPU, dove mm.dtype
    non esiste, gli stessi fattori bf16 moltiplicati in float32, prodotti esatti e accumulo float32: solo per i test)."""
    if a.is_cuda:
        return torch.mm(a, b, out_dtype=torch.float32)
    return torch.mm(a.float(), b.float())


class MatmulBF16Float32(torch.autograd.Function):
    """x (..., in) per weight (out, in) float32 con prodotti bf16 (scheda §26). Forward: x e weight convertiti in bf16
    (una copia per chiamata, salvata per il backward), uscita float32 non arrotondata. Backward: gradiente in arrivo
    arrotondato a bf16; gradiente dell'ingresso gb @ w e della matrice gbᵀ @ a, fattori bf16, accumulo e uscita float32,
    restituiti nel dtype di x e di weight."""

    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor) -> Tensor:
        a = x.reshape(-1, x.shape[-1]).to(torch.bfloat16)
        w = weight.to(torch.bfloat16)
        ctx.save_for_backward(a, w)
        ctx.forma_x, ctx.dtype_x, ctx.dtype_w = x.shape, x.dtype, weight.dtype
        return mm_bf16_float32(a, w.t()).reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad: Tensor):
        a, w = ctx.saved_tensors
        g = grad.reshape(-1, grad.shape[-1]).to(torch.bfloat16)
        gx = gw = None
        if ctx.needs_input_grad[0]:
            gx = mm_bf16_float32(g, w).reshape(ctx.forma_x).to(ctx.dtype_x)
        if ctx.needs_input_grad[1]:
            gw = mm_bf16_float32(g.t(), a).to(ctx.dtype_w)
        return gx, gw


def linear_bf16_float32(x: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
    """F.linear con prodotti bf16 e pesi master float32 (MatmulBF16Float32), bias float32 sommato in float32."""
    out = MatmulBF16Float32.apply(x, weight)
    return out if bias is None else out + bias


class ProjectorLinear(nn.Linear):
    """fc1 e fc2 dei proiettori: un nn.Linear (stessi tensori weight e bias, stessa inizializzazione, stesso forward con
    matmul "fp32", il default) che con matmul "bf16" (set_projector_matmul, training in precisione mista, scheda §26)
    calcola linear_bf16_float32 sui propri pesi float32."""

    matmul = "fp32"

    def forward(self, x: Tensor) -> Tensor:
        if self.matmul == "bf16":
            return linear_bf16_float32(x, self.weight, self.bias)
        return super().forward(x)


class PixelShuffleProjector(nn.Module):
    """Pixel shuffle 2x2 (C -> 4C) per immagine, poi MLP 4C -> hidden -> 1280 con GELU: 4608 in ingresso per SigLIP2
    so400m, 3072 per Kanana-2 medium, 2048 per tiny.

    `order` è l'ordine delle patch nelle feature dell'encoder. "rows" (SigLIP2): riga per riga, raggruppate qui nei
    blocchi m x m. "blocks" (Kanana-2): già per blocchi, m·m patch consecutive per blocco, che qui si concatenano
    senza riordinarle. Raggruppare come "rows" feature già per blocchi mescola regioni lontane della figura e lascia
    giuste tutte le forme dei tensori.

    `input_norm` (VLConfig.projector_input_norm): "layernorm" normalizza i canali di ogni patch (media 0, varianza 1)
    prima del 2x2, senza parametri appresi e nella precisione delle feature; "layernorm-affine" aggiunge γ e β appresi
    (PatchAffine, norm.weight e norm.bias, uno per canale dell'encoder); "none" lascia le feature come escono
    dall'encoder. La norm è per patch, quindi non dipende dall'ordine delle patch né dal padding.

    `block_norm=True` (rami ausiliari con VLConfig.aux_norm_order "post-shuffle", scheda §23): nessuna norm per patch
    (input_norm deve essere "none"); dopo il 2x2 una LayerNorm affine standard sui C·m·m canali di ogni token
    (nn.LayerNorm, eps PROJECTOR_NORM_EPS, γ = 1 e β = 0 all'inizio), in float32 come le matrici, poi l'MLP. La norm
    mescola le quattro patch del blocco: media e varianza sono quelle del vettore concatenato."""

    def __init__(self, vision_dim: int, text_dim: int, hidden: int, merge: int = MERGE, order: str = "rows",
                 input_norm: str = "none", block_norm: bool = False):
        super().__init__()
        if order not in ("rows", "blocks"):
            raise ValueError(f"order={order!r}")
        if input_norm not in PROJECTOR_NORMS:
            raise ValueError(f"input_norm={input_norm!r}, ammessi {PROJECTOR_NORMS}")
        if block_norm and input_norm != "none":
            raise ValueError(f"block_norm con input_norm={input_norm!r}: la norm dopo il 2x2 sostituisce quella per patch")
        self.merge = merge
        self.order = order
        self.input_norm = input_norm
        self.norm_order = "post-shuffle" if block_norm else "pre-shuffle"
        # γ e β prima delle matrici: non consumano il generatore casuale, quindi fc1 e fc2 restano quelli di prima
        self.norm = PatchAffine(vision_dim) if input_norm == "layernorm-affine" else None
        self.block_norm = nn.LayerNorm(vision_dim * merge * merge, eps=PROJECTOR_NORM_EPS) if block_norm else None
        self.fc1 = ProjectorLinear(vision_dim * merge * merge, hidden)
        self.fc2 = ProjectorLinear(hidden, text_dim)

    def normalize(self, x: Tensor) -> Tensor:
        """Feature (..., C) di patch, con la norm d'ingresso scelta."""
        if self.input_norm == "none":
            return x
        y = F.layer_norm(x, (x.shape[-1],), eps=PROJECTOR_NORM_EPS)
        return y if self.norm is None else self.norm(y)

    def shuffle(self, features: Tensor, spatial_shapes: Tensor) -> Tensor:
        """(N, P, C) con padding -> (token totali, C·m·m): token riga per riga sulla griglia dei blocchi, immagini in
        ordine; ogni token concatena le patch del suo blocco riga per riga, dopo la norm d'ingresso."""
        m, out = self.merge, []
        for i, (rows, cols) in enumerate(spatial_shapes.tolist()):
            if rows % m or cols % m:
                raise ValueError(f"immagine {i}: griglia {rows}x{cols} non divisibile per {m}")
            x = self.normalize(features[i, : rows * cols])
            if self.order == "rows":
                x = x.view(rows // m, m, cols // m, m, -1).permute(0, 2, 1, 3, 4)
            out.append(x.reshape((rows // m) * (cols // m), -1))
        return torch.cat(out)

    def fc1_input(self, features: Tensor, spatial_shapes: Tensor) -> Tensor:
        """Ingresso della prima matrice: 2x2 (con la norm per patch, se c'è) nel dtype dei bias delle matrici, poi la
        norm del blocco (block_norm), se c'è. Nel percorso storico matrici e bias hanno lo stesso dtype (float32); con
        ProjectorLinearBF16 (scheda §25) il bias resta float32, quindi 2x2 e block_norm restano in float32 e la
        conversione in bf16 avviene dentro fc1. La norm per patch segue il dtype delle feature ricevute: nel modello VL
        arrivano già in float32 dal confine con l'encoder (_encode_groups), anche con l'encoder in BF16."""
        x = self.shuffle(features, spatial_shapes).to(self.fc1.bias.dtype)
        return x if self.block_norm is None else self.block_norm(x)

    def forward(self, features: Tensor, spatial_shapes: Tensor) -> Tensor:
        return self.fc2(F.gelu(self.fc1(self.fc1_input(features, spatial_shapes))))


def aux_projector(vision_dim: int, text_dim: int, hidden: int, order: str,
                  input_norm: str = "layernorm", norm_order: str = AUX_NORM_ORDER_LEGACY) -> PixelShuffleProjector:
    """Ramo ausiliario, MLP 4C -> hidden -> text_dim con GELU; prima matrice e primo bias con l'inizializzazione di
    nn.Linear, seconda matrice e bias d'uscita a zero. Norm secondo norm_order (VLConfig.aux_norm_order):
    - "pre-shuffle": LayerNorm per patch (senza parametri, o con γ = 1 e β = 0 propri del ramo se input_norm è
      "layernorm-affine"), poi 2x2 come il principale;
    - "post-shuffle": 2x2 sulle feature grezze, poi LayerNorm affine sui 4C canali del blocco (block_norm, γ = 1 e
      β = 0 di 4C elementi); input_norm non conta."""
    if input_norm not in AUX_NORMS:
        raise ValueError(f"norm dei rami ausiliari {input_norm!r}, ammesse {AUX_NORMS}")
    if norm_order not in AUX_NORM_ORDERS:
        raise ValueError(f"ordine della norm dei rami {norm_order!r}, ammessi {AUX_NORM_ORDERS}")
    if norm_order == "post-shuffle":
        projector = PixelShuffleProjector(vision_dim, text_dim, hidden, order=order, input_norm="none", block_norm=True)
    else:
        projector = PixelShuffleProjector(vision_dim, text_dim, hidden, order=order, input_norm=input_norm)
    with torch.no_grad():
        projector.fc2.weight.zero_()
        projector.fc2.bias.zero_()
    return projector


def vl_embed_hook_owners(embed: nn.Module) -> list:
    """Modelli VL con l'hook degli embedding registrato su `embed`, anche di un'altra copia di questo modulo (i
    riferimenti storici caricati dai collaudi). Con due modelli attivi l'ultimo sovrascrive i delimitatori del primo e
    gli hook dell'uno toccano il forward dell'altro: forward e generate lo rifiutano (_check_shared_decoder). Costruire
    più modelli sullo stesso decoder resta possibile, per esempio per confrontarne i parametri."""
    return [h.__self__ for h in embed._forward_hooks.values()
            if getattr(h, "__name__", None) == "_embed_hook" and getattr(h, "__self__", None) is not None]


class LimiteVLForConditionalGeneration(nn.Module):
    def __init__(self, config: VLConfig, language_model: nn.Module, vision: nn.Module):
        super().__init__()
        if config.image_value_embeds not in IMAGE_VALUE_EMBEDS:
            raise ValueError(f"image_value_embeds={config.image_value_embeds!r}")
        if config.vision_precision not in ("bf16", "tf32", "fp32"):
            raise ValueError(f"vision_precision={config.vision_precision!r}")
        self.config = config
        self.language_model = language_model
        self.vision = vision
        self.patch_order = PATCH_ORDER[vision.config.model_type]  # anche per processing.LimiteVLProcessor
        self.vision_blocks = vision_blocks(vision) if self.patch_order == "rows" else None
        block = config.vision_feature_block
        if block is not None:
            if isinstance(block, bool) or not isinstance(block, int):
                raise ValueError(f"vision_feature_block={block!r}: serve un intero o None")
            if self.vision_blocks is None:
                raise ValueError("vision_feature_block vale solo per SigLIP2 (vision.encoder.layers)")
            if not 0 <= block < self.vision_blocks:
                raise ValueError(f"vision_feature_block={block}: l'encoder ha {self.vision_blocks} blocchi "
                                 f"(0..{self.vision_blocks - 1})")
        self.projector = PixelShuffleProjector(int(vision.config.hidden_size), int(language_model.config.hidden_size),
                                               config.projector_hidden, order=self.patch_order,
                                               input_norm=config.projector_input_norm)
        embed = language_model.get_input_embeddings()
        self.sites = memoria.siti(config.memoria)
        xy, gate = memoria.opzioni(vars(config))
        if config.scala_lettori is not None:
            memoria.scala(vars(config))
        if self.sites and (config.vision_token_rows or config.vision_aux or self.patch_order!="rows"):
            raise ValueError("Memoria incompatibile con delimitatori, rami o encoder")
        if config.vision_token_rows:
            rows = embed.weight.detach()[[VISION_START_ID, VISION_END_ID]].float().clone()
            self.vision_token_embeds = nn.Parameter(rows)
        else:
            self.register_parameter("vision_token_embeds", None)
        # rami ausiliari, costruiti dopo il principale: senza rami il generatore casuale avanza come prima
        layers = getattr(getattr(language_model, "model", None), "layers", None)
        self.decoder_layers = len(layers) if isinstance(layers, nn.ModuleList) else None
        self.aux = aux_spec(config.vision_aux, self.vision_blocks, self.feature_block(), self.decoder_layers)
        if self.aux and self.vision_blocks is None:
            raise ValueError("rami ausiliari solo con SigLIP2 (vision.encoder.layers)")
        if any(d != AUX_INPUT for _, d in self.aux) and self.decoder_layers is None:
            raise ValueError("reiniezione con un decoder senza model.layers")
        if config.aux_reinjection not in AUX_REINJECTION:
            raise ValueError(f"aux_reinjection={config.aux_reinjection!r}, ammesse {AUX_REINJECTION}")
        if config.aux_reinjection != "diretta" and not any(d != AUX_INPUT for _, d in self.aux):
            raise ValueError(f"aux_reinjection={config.aux_reinjection!r} senza rami reiniettati")
        if config.aux_norm_order not in AUX_NORM_ORDERS:
            raise ValueError(f"aux_norm_order={config.aux_norm_order!r}, ammessi {AUX_NORM_ORDERS}")
        if self.aux:
            self.aux_projectors = nn.ModuleDict({
                str(b): aux_projector(int(vision.config.hidden_size), int(language_model.config.hidden_size),
                                      config.aux_hidden, self.patch_order, aux_input_norm(config.projector_input_norm),
                                      config.aux_norm_order)
                for b, _ in self.aux})
        else:
            self.aux_projectors = None
        self.projector_precision = "fp32"  # set_projector_precision (solo inferenza, scheda §25)
        self.projector_matmul = "fp32"  # set_projector_matmul (prodotti bf16 con pesi master float32, scheda §26)
        self._image_features: Tensor | None = None
        self._aux_residuals: dict[int, Tensor] | None = None  # residui della reiniezione, per blocco del decoder
        self._armed: dict[int, tuple[tuple[Tensor, Tensor], Tensor]] = {}  # armati dall'hook degli embedding
        self.reinjection_log: list[tuple[int, int]] = []  # (blocco del decoder, token) di ogni somma applicata
        self.readers = nn.ModuleDict()
        self._bank = self._visible = None
        self._pending_sites = set()
        self._busy = False
        if self.sites:
            width = language_model.config.hidden_size
            heads = (10,2) if width==1280 else (language_model.config.num_attention_heads,
                                                 language_model.config.num_key_value_heads)
            for s in self.sites:
                if not layers or s>=len(layers) or language_model.config.layer_types[s]!="full_attention":
                    raise ValueError("Memoria: sito non globale")
                self.readers[str(s)] = memoria.Reader(width,ProjectorLinear,*heads,
                                                      scala_lettori=config.scala_lettori,
                                                      coordinate_chiavi=xy, gate_dinamico=gate)
            self._hooks = [language_model.model.register_forward_pre_hook(self._begin_memory, with_kwargs=True)]
            for s in self.sites:
                self._hooks.append(layers[s].register_forward_hook(self._read_memory(str(s))))
            return
        self._hooks = [embed.register_forward_hook(self._embed_hook)]
        if config.image_value_embeds == "zero":
            self._hooks.append(language_model.model.value_embeds.register_forward_hook(self._value_embed_hook))
        for _, dest in self.aux:
            if dest != AUX_INPUT:
                self._hooks.append(layers[dest].register_forward_hook(self._reinjection_hook(dest)))

    # ---- caricamento e salvataggio ----
    @classmethod
    def from_pretrained(cls, config: VLConfig, dtype: torch.dtype = torch.bfloat16, device: str = "cuda",
                        attn_implementation: str = "sdpa", adapter_dir: str | None = None, check_block: bool = True):
        modeling = limite_code.load()
        language_model = modeling.LimiteForCausalLM.from_pretrained(
            config.decoder_path, local_files_only=True, dtype=dtype, attn_implementation=attn_implementation)
        vision_dtype = torch.bfloat16 if config.vision_precision == "bf16" else torch.float32
        load = load_kanana_vision if PATCH_ORDER[vision_model_type(config.vision_path)] == "blocks" else load_vision_tower
        model = cls(config, language_model, load(config.vision_path, vision_dtype))
        model.check_tied()
        if adapter_dir:
            model.load_adapter(adapter_dir, check_block=check_block)
            model.check_tied()
        model.to(device)
        model.check_tied()
        return model

    def check_tied(self):
        lm = self.language_model
        if getattr(lm.config, "tie_word_embeddings", False):
            if lm.get_input_embeddings().weight is not lm.lm_head.weight:
                raise ValueError("embedding e testa non condivisi")

    def normal_block(self, block: int | None) -> int | None:
        """Forma con cui si confrontano config e adapter: None per l'ultimo blocco, anche se scritto per indice."""
        if block is None or (self.vision_blocks is not None and block == self.vision_blocks - 1):
            return None
        return block

    def feature_block(self) -> int | None:
        """Blocco del modello che alimenta il proiettore, in forma normale (None = ultimo)."""
        return self.normal_block(self.config.vision_feature_block)

    def adapter_state_dict(self) -> dict[str, Tensor]:
        state = {f"projector.{k}": v for k, v in self.projector.state_dict().items()}
        if self.vision_token_embeds is not None:
            state["vision_token_embeds"] = self.vision_token_embeds.detach()
        if self.aux_projectors is not None:
            state.update({f"aux_projectors.{k}": v for k, v in self.aux_projectors.state_dict().items()})
        state.update({f"readers.{k}":v for k,v in self.readers.state_dict().items()})
        return state

    def adapter_parameter_names(self) -> set[str]:
        """Nomi (named_parameters) dei tensori dell'adapter, gli addestrabili di F1: proiettore, delimitatori, rami."""
        names = {f"projector.{n}" for n, _ in self.projector.named_parameters()}
        if self.vision_token_embeds is not None:
            names.add("vision_token_embeds")
        if self.aux_projectors is not None:
            names |= {f"aux_projectors.{n}" for n, _ in self.aux_projectors.named_parameters()}
        names.update(f"readers.{k}" for k,_ in self.readers.named_parameters())
        return names

    def projector_modules(self) -> dict[str, PixelShuffleProjector]:
        """Proiettore principale ("principale") e rami ausiliari (blocco di SigLIP2 come chiave)."""
        out = {"principale": self.projector}
        if self.aux_projectors is not None:
            out.update(dict(self.aux_projectors.items()))
        return out

    def set_projector_precision(self, precision: str) -> None:
        """Solo inferenza (scheda §25). "bf16": sostituisce una volta fc1 e fc2 del principale e dei rami con
        ProjectorLinearBF16 (matrici arrotondate a bfloat16, bias float32), dopo il caricamento dell'adapter e fuori da
        ogni misura; le norm dei proiettori, la GELU, l'RMS e la somma della reiniezione non cambiano e restano in
        float32. "fp32" lascia il percorso storico e vale solo se le matrici non sono già state convertite: la conversione
        non si annulla (si ricarica il modello)."""
        if precision not in PROJECTOR_PRECISIONS:
            raise ValueError(f"precisione dei proiettori {precision!r}, ammesse {PROJECTOR_PRECISIONS}")
        if self.sites and precision!="fp32":
            raise ValueError("Memoria richiede master FP32")
        if precision == self.projector_precision:
            return
        if self.projector_precision != "fp32":
            raise ValueError(f"proiettori già in {self.projector_precision!r}: ricaricare il modello")
        for p in self.projector_modules().values():
            if not all(isinstance(m, nn.Linear) and m.weight.dtype == torch.float32 for m in (p.fc1, p.fc2)):
                raise ValueError("set_projector_precision: fc1 e fc2 devono essere nn.Linear float32")
            p.fc1, p.fc2 = ProjectorLinearBF16(p.fc1), ProjectorLinearBF16(p.fc2)
        self.projector_precision = precision

    def set_projector_matmul(self, matmul: str) -> None:
        """Precisione dei prodotti di fc1 e fc2 del principale e dei rami (scheda §26), anche nel training: "fp32" è il
        percorso storico, "bf16" usa linear_bf16_float32 sui pesi float32, che restano i pesi addestrabili. Reversibile,
        nessun tensore cambia e nulla si salva. Vale solo coi proiettori ProjectorLinear float32 (non dopo
        set_projector_precision("bf16"))."""
        if matmul not in PROJECTOR_MATMULS:
            raise ValueError(f"prodotti dei proiettori {matmul!r}, ammessi {PROJECTOR_MATMULS}")
        self._require_fp32_projectors("set_projector_matmul")
        layers = [m for p in self.projector_modules().values() for m in (p.fc1, p.fc2)]
        layers.extend(getattr(r,n) for r in self.readers.values() for n in r.prodotti)
        if not all(isinstance(m, ProjectorLinear) and m.weight.dtype == torch.float32 for m in layers):
            raise ValueError("set_projector_matmul: fc1 e fc2 devono essere ProjectorLinear float32")
        for m in layers:
            m.matmul = matmul
        self.projector_matmul = matmul

    def _require_fp32_projectors(self, operation: str) -> None:
        if self.projector_precision != "fp32":
            raise RuntimeError(f"{operation}: proiettori in {self.projector_precision!r} (solo inferenza, scheda §25)")

    def save_adapter(self, directory: str) -> None:
        """Proiettore, righe dei token visivi e rami ausiliari (F1); il decoder addestrato si salva a parte."""
        from safetensors.torch import save_file

        self._require_fp32_projectors("save_adapter")
        cfg = asdict(self.config)
        for k in (*memoria.OPZIONI, "variante"):
            if not cfg[k]:
                del cfg[k]
        if cfg["scala_lettori"] is None:
            del cfg["scala_lettori"]
        memoria.verifica_scala(self, cfg)
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous().cpu() for k, v in self.adapter_state_dict().items()}, str(out / ADAPTER_WEIGHTS))
        if not self.sites:
            cfg.pop("memoria",None)
        cfg["vision_aux"] = aux_json(self.aux)
        (out / ADAPTER_CONFIG).write_text(json.dumps(cfg, indent=1) + "\n")

    def load_adapter(self, directory: str, check_block: bool = True) -> None:
        """Proiettore, righe dei token visivi e rami ausiliari da vl_adapter.safetensors, con tutti e soli i tensori
        dell'adapter del modello. check_block: il vision_feature_block di vl_config.json (assente, null o l'ultimo
        indice = ultimo blocco) deve essere quello del modello, così valutazione e generazione rileggono un checkpoint
        col livello con cui è stato addestrato. False solo per pesi iniziali comuni a più rami, verificati a parte
        (sha256 e vl_config). I rami ausiliari di vl_config.json (assenti = nessuno) devono essere sempre quelli del
        modello, blocchi e inserimenti. Anche la modalità della reiniezione (aux_reinjection, assente = "diretta") deve
        essere quella del modello; check_block=False la esenta come il blocco, per i pesi iniziali (seconde matrici dei
        rami a zero, quindi la modalità non conta: verifica_inizializzazione del trainer lo controlla). L'ordine della
        norm nei rami (aux_norm_order, assente = "pre-shuffle") deve essere quello del modello quando il modello ha
        rami, anche per i pesi iniziali: i tensori della norm hanno nomi e forme diversi nei due ordini. Anche la norm
        d'ingresso dei proiettori (projector_input_norm, assente = "none") e i value embeddings delle posizioni immagine
        (image_value_embeds, assente = "zero") devono essere quelli del modello, sempre: con gli stessi tensori
        cambiano le feature o lo stato del decoder, e check_block=False non li esenta. Tutti i controlli, compresi nomi
        e forme dei tensori (load_adapter_state), precedono il caricamento dei pesi."""
        from safetensors.torch import load_file

        if (Path(directory)/"continuazione.json").exists():
            raise ValueError("checkpoint completo, usare caricamento.carica_corrente")
        path = Path(directory) / ADAPTER_CONFIG
        saved_cfg = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        memoria.verifica_scala(self, saved_cfg)
        if self.sites and memoria.scala(saved_cfg) != (self.config.scala_lettori or "originale"):
            raise ValueError("scala Memoria diversa dal modello")
        if memoria.siti(saved_cfg.get("memoria"))!=self.sites:
            raise ValueError("siti Memoria diversi")
        if self.sites:
            check_block = True
            if saved_cfg.get("vision_token_rows") is not False:
                raise ValueError("delimitatori Memoria")
        if check_block:
            saved = saved_cfg.get("vision_feature_block")
            if saved is not None and (isinstance(saved, bool) or not isinstance(saved, int)):
                raise ValueError(f"{path}: vision_feature_block={saved!r}")
            if self.normal_block(saved) != self.feature_block():
                raise ValueError(f"{directory}: adapter del blocco {saved!r} (None = ultimo), modello col blocco "
                                 f"{self.config.vision_feature_block!r}")
        saved_mode = saved_cfg.get("aux_reinjection", AUX_REINJECTION_LEGACY)
        if saved_mode not in AUX_REINJECTION:
            raise ValueError(f"{path}: aux_reinjection={saved_mode!r}")
        if check_block and saved_mode != self.config.aux_reinjection:
            raise ValueError(f"{directory}: adapter con aux_reinjection={saved_mode!r}, modello con "
                             f"{self.config.aux_reinjection!r}")
        saved_aux = aux_spec(saved_cfg.get("vision_aux"))
        if saved_aux != self.aux:
            raise ValueError(f"{directory}: rami ausiliari {aux_json(saved_aux)}, modello con {aux_json(self.aux)}")
        if self.aux and saved_cfg.get("aux_hidden", VLConfig.aux_hidden) != self.config.aux_hidden:
            raise ValueError(f"{path}: aux_hidden={saved_cfg.get('aux_hidden')!r}, modello {self.config.aux_hidden}")
        saved_order = saved_cfg.get("aux_norm_order", AUX_NORM_ORDER_LEGACY)
        if saved_order not in AUX_NORM_ORDERS:
            raise ValueError(f"{path}: aux_norm_order={saved_order!r}")
        if self.aux and saved_order != self.config.aux_norm_order:
            raise ValueError(f"{directory}: adapter coi rami aux_norm_order={saved_order!r} (assente = "
                             f"{AUX_NORM_ORDER_LEGACY!r}), modello con {self.config.aux_norm_order!r}")
        saved_norm = saved_cfg.get("projector_input_norm", PROJECTOR_NORM_LEGACY)
        if saved_norm not in PROJECTOR_NORMS:
            raise ValueError(f"{path}: projector_input_norm={saved_norm!r}")
        if saved_norm != self.config.projector_input_norm:
            raise ValueError(f"{directory}: adapter con projector_input_norm={saved_norm!r} (assente = "
                             f"{PROJECTOR_NORM_LEGACY!r}), modello con {self.config.projector_input_norm!r}")
        saved_values = saved_cfg.get("image_value_embeds", IMAGE_VALUE_EMBEDS_LEGACY)
        if saved_values not in IMAGE_VALUE_EMBEDS:
            raise ValueError(f"{path}: image_value_embeds={saved_values!r}")
        if saved_values != self.config.image_value_embeds:
            raise ValueError(f"{directory}: adapter con image_value_embeds={saved_values!r} (assente = "
                             f"{IMAGE_VALUE_EMBEDS_LEGACY!r}), modello con {self.config.image_value_embeds!r}")
        self.load_adapter_state(load_file(str(Path(directory) / ADAPTER_WEIGHTS)), str(directory))

    def load_adapter_state(self, state: dict[str, Tensor], origin: str = "stato") -> None:
        """Carica tutti e soli i tensori dell'adapter del modello da un dizionario. ValueError per tensori in più,
        mancanti o di forma diversa da quella del modello, controllati tutti prima di copiarne uno: un caricamento
        rifiutato lascia l'adapter com'era. load_adapter lo usa dopo i controlli di vl_config.json."""
        self._require_fp32_projectors("caricamento dell'adapter")
        if any(not isinstance(v, Tensor) for v in state.values()):
            raise ValueError(f"{origin}: tipo di tensore")
        expected = {k: tuple(v.shape) for k, v in self.adapter_state_dict().items()}
        if set(state) != set(expected):
            raise ValueError(f"{origin}: tensori in più {sorted(set(state) - set(expected))[:5]}, mancanti "
                             f"{sorted(set(expected) - set(state))[:5]}")
        wrong = [f"{k} {tuple(state[k].shape)} invece di {shape}" for k, shape in sorted(expected.items())
                 if tuple(state[k].shape) != shape]
        if wrong:
            raise ValueError(f"{origin}: {len(wrong)} tensori con forma diversa dal modello: {wrong[:5]}")
        if any(v.dtype!=torch.float32 or not torch.isfinite(v).all()
               for v in state.values()):
            raise ValueError(f"{origin}: tensore non FP32 finito")
        self.readers.load_state_dict({k.removeprefix("readers."):v for k,v in state.items() if k.startswith("readers.")})
        self.projector.load_state_dict({k[len("projector."):]: v for k, v in state.items() if k.startswith("projector.")})
        if self.aux_projectors is not None:
            self.aux_projectors.load_state_dict({k[len("aux_projectors."):]: v for k, v in state.items()
                                                 if k.startswith("aux_projectors.")})
        if self.vision_token_embeds is not None:
            with torch.no_grad():
                self.vision_token_embeds.copy_(state["vision_token_embeds"])

    def set_trainable(self, phase: str) -> None:
        """R0 e R1 aprono gli stessi moduli di f1 e f2. R2 aggiunge solo la torre attiva."""
        if phase not in ("f1", "f2", "R0", "R1", "R2"):
            raise ValueError(f"fase {phase!r}")
        self._require_fp32_projectors("set_trainable")
        self.vision.requires_grad_(False)
        self.language_model.requires_grad_(phase in ("f2", "R1", "R2"))
        if phase == "R2":
            if self.feature_block() != 24 or self.vision_blocks != 27 or self.patch_order != "rows":
                raise ValueError("R2 richiede SigLIP2 al blocco 24")
            for part in (self.vision.embeddings, *self.vision.encoder.layers[:25], self.vision.post_layernorm):
                part.requires_grad_(True)
        self.projector.requires_grad_(True)
        self.readers.requires_grad_(True)
        if self.aux_projectors is not None:
            self.aux_projectors.requires_grad_(True)
        if self.vision_token_embeds is not None:
            self.vision_token_embeds.requires_grad_(True)

    def remove_hooks(self) -> None:
        """Toglie gli hook del modello da embedding, value embedding e blocchi del decoder: serve quando più modelli
        condividono encoder e decoder (collaudo), uno alla volta. Dopo, il modello non accetta più immagini e sullo
        stesso decoder se ne può costruire un altro."""
        if self._busy:
            raise RuntimeError("richiesta attiva")
        self._clear_staged()
        for hook in self._hooks:
            hook.remove()
        self._hooks = []

    # ---- hook sugli embedding ----
    def _embed_hook(self, module: nn.Module, args: tuple, output: Tensor) -> Tensor:
        input_ids = args[0]
        if self.vision_token_embeds is not None:
            rows = self.vision_token_embeds.to(output.dtype)
            output = torch.where((input_ids == VISION_START_ID).unsqueeze(-1), rows[0], output)
            output = torch.where((input_ids == VISION_END_ID).unsqueeze(-1), rows[1], output)
        features, self._image_features = self._image_features, None
        residuals, self._aux_residuals = self._aux_residuals, None
        if features is not None:
            mask = input_ids == IMAGE_PAD_ID
            output = output.masked_scatter(mask.unsqueeze(-1), features.to(output.dtype))
            if residuals:
                # stesse posizioni e stesso ordine (riga per riga) di masked_scatter
                where = mask.nonzero(as_tuple=True)
                self._armed = {layer: (where, r) for layer, r in residuals.items()}
        return output

    def _value_embed_hook(self, module: nn.Module, args: tuple, output: Tensor) -> Tensor:
        return output.masked_fill((args[0] == IMAGE_PAD_ID).unsqueeze(-1), 0)

    def _reinjection_hook(self, layer: int):
        """Forward hook del blocco `layer` del decoder: somma il residuo armato all'uscita del blocco nelle posizioni
        <|image_pad|> (reinjection_sum, nella modalità del modello), in float32 con un solo arrotondamento al dtype
        del decoder, e lo consuma."""
        def hook(module: nn.Module, args: tuple, output):
            armed = self._armed.pop(layer, None)
            if armed is None:
                return None
            (rows, cols), residual = armed
            hidden = output[0]
            summed = reinjection_sum(hidden[rows, cols], residual, self.config.aux_reinjection)
            self.reinjection_log.append((layer, int(rows.numel())))
            return (hidden.index_put((rows, cols), summed), *output[1:])
        return hook

    def _check_consumed(self) -> None:
        """Dopo la chiamata al decoder: feature delle immagini inserite dall'hook degli embedding e residui dei rami
        sommati dopo i blocchi previsti. Se l'hook degli embedding non è entrato, feature e residui sono ancora qui."""
        problems = []
        if self._bank is not None and (self._visible is None or self._pending_sites):
            problems.append("lettori non eseguiti")
        if self._image_features is not None:
            problems.append("feature delle immagini non inserite (l'hook degli embedding non è entrato)")
        if self._aux_residuals is not None:
            problems.append(f"residui dei rami per i blocchi {sorted(self._aux_residuals)} mai armati")
        if self._armed:
            problems.append(f"residui dei rami ausiliari non sommati dopo i blocchi {sorted(self._armed)}")
        if problems:
            self._clear_staged()
            raise RuntimeError("; ".join(problems))

    def _check_shared_decoder(self) -> None:
        """All'inizio di forward e generate: nessun altro modello VL con l'hook degli embedding sullo stesso decoder.
        Vale per entrambi: il primo si vedrebbe sostituire i delimitatori, il secondo subirebbe gli hook del primo (per
        esempio i value embedding azzerati sulle immagini)."""
        others = [m for m in vl_embed_hook_owners(self.language_model.get_input_embeddings()) if m is not self]
        native = getattr(self.language_model,"model",None)
        if native is not None:
            others.extend(h.__self__ for h in native._forward_pre_hooks.values()
                          if getattr(h,"__name__",None)=="_begin_memory" and h.__self__ is not self)
        if others:
            chi = "un altro modello VL" if len(others) == 1 else f"altri {len(others)} modelli VL"
            raise RuntimeError(f"sul decoder ci sono anche gli hook di {chi}: i delimitatori e gli hook dell'uno "
                               "entrerebbero nel forward dell'altro. Chiamare remove_hooks() sul modello che non si usa")

    # ---- forward ----
    def encode_images(self, pixel_values: Tensor, pixel_attention_mask: Tensor, spatial_shapes: Tensor,
                      max_group_patches: int | None = 32768) -> Tensor:
        """Patch (uint8 o già normalizzate) -> embedding per i token <|image_pad|>, (token totali, 1280): il principale
        più i rami ausiliari sommati all'ingresso (encode_visual).

        Le immagini passano nell'encoder a gruppi di lunghezza simile (ordinate per numero di patch, al più
        max_group_patches patch per gruppo contando il padding), invece che tutte allineate alla più lunga
        del batch: con formule da poche decine di patch e diagrammi da 2304 nello stesso micro-batch il
        padding sarebbe quasi tutto il lavoro. Con la maschera ogni immagine è indipendente dalle altre,
        quindi il risultato non cambia; None = un solo gruppo. Le patch arrivano nell'ordine dell'encoder
        (self.patch_order) e ogni embedding corrisponde a un blocco 2x2, riga per riga sulla griglia dei blocchi.
        """
        return self.encode_visual(pixel_values, pixel_attention_mask, spatial_shapes, max_group_patches)[0]

    def encode_visual(self, pixel_values: Tensor, pixel_attention_mask: Tensor, spatial_shapes: Tensor,
                      max_group_patches: int | None = 32768) -> tuple[Tensor, dict[int, Tensor]]:
        """(embedding dei token <|image_pad|>, {blocco del decoder: residuo}) da una passata dell'encoder per gruppo.
        Il primo è il principale più i rami con inserimento "ingresso", sommati in float32 in ordine di blocco; i
        residui sono le uscite dei rami da reiniettare, con le stesse righe (token totali, 1280). Gli ingressi passano da
        _check_visual_tensors."""
        lengths, grids = self._check_visual_tensors(pixel_values, pixel_attention_mask, spatial_shapes)
        return self._encode_checked(lengths, grids, pixel_values, pixel_attention_mask, spatial_shapes, max_group_patches)

    def _check_visual_tensors(self, pixel_values: Tensor, pixel_attention_mask: Tensor,
                              spatial_shapes: Tensor, layout=None, rows=None) -> tuple[list[int], list[tuple[int, int]]]:
        """Contratto degli ingressi tensoriali dell'encoder: pixel_values (immagini, patch, 768) uint8 oppure float già
        normalizzati, pixel_attention_mask (immagini, patch) con le patch valide all'inizio, spatial_shapes (immagini, 2)
        con righe e colonne positive e pari, e per ogni immagine tante patch valide quante righe·colonne. Maschera e
        griglie arrivano sulla CPU con una sola lettura, che sostituisce quelle che l'encoder faceva comunque. Restituisce
        (patch valide, griglie) per immagine."""
        if pixel_values.ndim != 3 or pixel_values.shape[-1] != PATCH_DIM:
            raise ValueError(f"pixel_values di forma {tuple(pixel_values.shape)}, attesa (immagini, patch, {PATCH_DIM})")
        if pixel_values.dtype != torch.uint8 and not pixel_values.dtype.is_floating_point:
            raise ValueError(f"pixel_values {pixel_values.dtype}: attesi uint8 (0-255) oppure float già normalizzati")
        n, p = pixel_values.shape[:2]
        if n == 0:
            raise ValueError("pixel_values senza immagini")
        if pixel_attention_mask is None or tuple(pixel_attention_mask.shape) != (n, p):
            got = None if pixel_attention_mask is None else tuple(pixel_attention_mask.shape)
            raise ValueError(f"pixel_attention_mask di forma {got}, attesa {(n, p)}")
        if spatial_shapes is None or tuple(spatial_shapes.shape) != (n, 2):
            got = None if spatial_shapes is None else tuple(spatial_shapes.shape)
            raise ValueError(f"spatial_shapes di forma {got}, attesa {(n, 2)}")
        valid = pixel_attention_mask != 0
        holes = valid[:, 1:] & ~valid[:, :-1]  # una patch valida dopo una di padding
        values = torch.cat([valid.sum(dim=1), holes.any(dim=1).long(),
                            spatial_shapes.reshape(-1).to(valid.device, torch.long)] +
                           ([] if layout is None else [layout.flatten()])).tolist()
        if layout is not None:
            rows.extend(zip(*[iter(values[4*n:])]*3))
            values = values[:4*n]
        lengths, gaps, flat = values[:n], values[n:2 * n], values[2 * n:]
        grids = list(zip(flat[0::2], flat[1::2]))
        merge = self.projector.merge
        for i, ((rows, cols), length, gap) in enumerate(zip(grids, lengths, gaps)):
            if rows <= 0 or cols <= 0 or rows % merge or cols % merge:
                raise ValueError(f"immagine {i}: griglia ({rows}, {cols}), attese righe e colonne positive e divisibili "
                                 f"per {merge}")
            if gap:
                raise ValueError(f"immagine {i}: pixel_attention_mask con patch valide dopo il padding, attese tutte "
                                 "all'inizio")
            if length != rows * cols:
                raise ValueError(f"immagine {i}: {length} patch valide in pixel_attention_mask, attese {rows * cols} per "
                                 f"la griglia ({rows}, {cols})")
        return lengths, grids

    def _encode_checked(self, lengths: list[int], grids: list[tuple[int, int]], pixel_values: Tensor,
                        pixel_attention_mask: Tensor, spatial_shapes: Tensor,
                        max_group_patches: int | None = 32768) -> tuple[Tensor, dict[int, Tensor]]:
        """encode_visual su ingressi già controllati (_check_visual_tensors)."""
        dtype = next(self.vision.parameters()).dtype
        frozen = not any(p.requires_grad for p in self.vision.parameters())
        order = sorted(range(len(lengths)), key=lambda i: lengths[i])
        groups, current = [], []
        for i in order:  # in ordine crescente: l'immagine corrente è la più lunga del gruppo
            if current and max_group_patches is not None and lengths[i] * (len(current) + 1) > max_group_patches:
                groups.append(current)
                current = []
            current.append(i)
        groups.append(current)
        pieces: dict[str, list[Tensor | None]] = {"principale": [None] * len(lengths)}
        pieces.update({str(b): [None] * len(lengths) for b, _ in self.aux})
        self._encode_groups(groups, lengths, grids, pieces, pixel_values, pixel_attention_mask, spatial_shapes, dtype,
                            frozen)
        features = torch.cat(pieces["principale"])
        residuals = {}
        for block, dest in self.aux:
            out = torch.cat(pieces[str(block)])
            if dest == AUX_INPUT:
                features = features + out
            else:
                residuals[dest] = out
        return features, residuals

    def _encode_groups(self, groups, lengths, grids, pieces, pixel_values, pixel_attention_mask, spatial_shapes,
                       dtype, frozen) -> None:
        """Una passata dell'encoder per gruppo; le uscite dei blocchi dei rami ausiliari si catturano con un forward
        hook sui blocchi (gli stessi moduli di encoder.layers), una per gruppo."""
        for group in groups:
            index = torch.tensor(group, device=pixel_values.device)
            longest = int(max(lengths[i] for i in group))
            pixels = pixel_values[index, :longest].float()
            if pixel_values.dtype == torch.uint8:
                pixels = (pixels / 255.0 - PIXEL_MEAN) / PIXEL_STD
            shapes = spatial_shapes[index]
            captured: dict[int, Tensor] = {}
            hooks = [self.vision.encoder.layers[b].register_forward_hook(self._capture_hook(b, captured))
                     for b, _ in self.aux]
            try:
                with torch.no_grad() if frozen else nullcontext(), self._vision_tf32():
                    if self.patch_order == "blocks":  # Kanana-2: formato del suo processore, griglie (1, righe, colonne)
                        thw = torch.cat([torch.ones_like(shapes[:, :1]), shapes], dim=1)
                        features = self.vision(pixel_values=kanana_patches(pixels, self.vision.config.temporal_patch_size)
                                               .to(dtype), grid_thw=thw).last_hidden_state
                    else:
                        with self._vision_up_to_block():
                            features = self.vision(pixel_values=pixels.to(dtype),
                                                   pixel_attention_mask=pixel_attention_mask[index, :longest],
                                                   spatial_shapes=shapes).last_hidden_state
            finally:
                for hook in hooks:
                    hook.remove()
            if not frozen and torch.is_grad_enabled() and not all(
                    t.requires_grad for t in (features, *captured.values())):
                raise RuntimeError("grafo interrotto nella torre o nei tap")
            if sorted(captured) != sorted(b for b, _ in self.aux):
                raise RuntimeError(f"blocchi catturati {sorted(captured)}, attesi {[b for b, _ in self.aux]}")
            # confine fra encoder e proiettori (scheda §24): le feature passano in float32 prima della prima norm dei
            # proiettori (la LayerNorm per patch del principale dentro shuffle, block_norm dei rami). Con l'encoder in
            # FP32 o TF32 .float() restituisce lo stesso tensore, quindi il percorso storico non cambia; con l'encoder in
            # BF16 la norm del principale non si calcola più in bf16. La post_layernorm di SigLIP2 resta nell'encoder.
            features = features.float()
            captured = {b: t.float() for b, t in captured.items()}
            tokens = [(grids[i][0] // self.projector.merge) * (grids[i][1] // self.projector.merge) for i in group]
            outputs = {"principale": self.projector(features, shapes)}
            outputs.update({str(b): self.aux_projectors[str(b)](captured[b], shapes) for b, _ in self.aux})
            for name, out in outputs.items():
                for i, piece in zip(group, out.split(tokens)):
                    pieces[name][i] = piece

    @contextmanager
    def _vision_tf32(self):
        """allow_tf32 di matmul e cuDNN come vuole vision_precision ("tf32" acceso, "fp32" e "bf16" spento), solo
        attorno al forward dell'encoder: proiettori, decoder e backward restano coi valori del chiamante, che tornano
        anche dopo un'eccezione. Anche cuDNN: Kanana-2 proietta le patch con una Conv3d, che con cudnn.allow_tf32 (vero
        per default) resterebbe in TF32 pure con vision_precision="fp32"."""
        saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = self.config.vision_precision == "tf32"
        try:
            yield
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved

    @staticmethod
    def _capture_hook(block: int, captured: dict):
        def hook(module: nn.Module, args: tuple, output) -> None:
            if block in captured:
                raise RuntimeError(f"blocco {block} dell'encoder eseguito due volte nella stessa passata")
            captured[block] = output[0] if isinstance(output, tuple) else output
        return hook

    @contextmanager
    def _vision_up_to_block(self):
        """Durante la chiamata a SigLIP2, encoder.layers con i soli blocchi 0..vision_feature_block (gli stessi moduli);
        poi l'elenco intero. Con l'ultimo blocco non cambia nulla."""
        block = self.feature_block()
        if block is None:
            yield
            return
        layers = self.vision.encoder.layers
        self.vision.encoder.layers = nn.ModuleList(list(layers)[: block + 1])
        try:
            yield
        finally:
            self.vision.encoder.layers = layers

    def _check_placeholders(self, input_ids: Tensor, grids: list[tuple[int, int]], spatial_shapes: Tensor) -> None:
        """Le serie di <|image_pad|> di input_ids (B, L), riga per riga come le riempie masked_scatter, una per immagine
        e lunghe quanto i token della sua griglia: il confronto è immagine per immagine, quindi due errori opposti non si
        compensano. Sul dispositivo degli ingressi, con una sola lettura (quella del conteggio dei token che c'era già);
        solo in caso di errore si rilegge input_ids per il messaggio."""
        merge = self.projector.merge
        tokens = [(r // merge) * (c // merge) for r, c in grids]
        total = sum(tokens)
        mask = input_ids == IMAGE_PAD_ID
        starts = mask.clone()
        starts[:, 1:] &= ~mask[:, :-1]
        run = starts.reshape(-1).cumsum(0) - 1  # indice della serie in ogni posizione
        flat = mask.reshape(-1)
        position = (flat.cumsum(0) - 1).clamp(0, total - 1)  # indice del token <|image_pad|> nell'ordine di masked_scatter
        per_image = ((spatial_shapes[:, 0] // merge) * (spatial_shapes[:, 1] // merge)).to(input_ids.device)
        image = torch.repeat_interleave(torch.arange(len(tokens), device=input_ids.device), per_image, output_size=total)
        wrong = flat & (run != image[position])
        n_pad, bad = torch.stack([flat.sum(), wrong.any().long()]).tolist()
        if n_pad == total and not bad:
            return
        k = 0
        for b, row in enumerate(input_ids.detach().cpu().numpy()):
            for j, n in enumerate(image_pad_runs(row)):
                if k == len(tokens):
                    raise ValueError(f"riga {b}, serie {j} di <|image_pad|>: {n} token oltre le {len(tokens)} immagini")
                if n != tokens[k]:
                    raise ValueError(f"riga {b}, immagine {j} della riga ({k} del lotto): {n} token <|image_pad|>, attesi "
                                     f"{tokens[k]} per la griglia {tuple(grids[k])}")
                k += 1
        raise ValueError(f"{k} serie di <|image_pad|> per {len(tokens)} immagini ({n_pad} token, attesi {total})")

    def _begin_memory(self, module, args, kwargs):
        if self._bank is not None:
            ids = kwargs.get("input_ids") if not args else args[0]
            if self._pending_sites:
                raise RuntimeError("lettori mancanti nel passo precedente")
            self._visible = self._bank.visibility(ids,kwargs.get("past_key_values"))
            self._pending_sites = set(self.readers)

    def _read_memory(self, site):
        def read(module, args, output):
            if self._bank is None:
                return None
            self._pending_sites.remove(site)
            h = self.readers[site](output[0],self._bank.kv[site],self._visible)
            return (h,*output[1:])
        return read

    def _stage_images(self, input_ids: Tensor, pixel_values, pixel_attention_mask, spatial_shapes,
                      layout=None, past=None, cache=False) -> None:
        previous = getattr(past,"_limite_bank",None)
        if layout is not None and (not self.sites or pixel_values is None):
            raise ValueError("associazione memoria senza figura o lettori")
        if self.sites:
            if previous is not None:
                if previous.owner is not self or pixel_values is not None or not self._hooks:
                    raise ValueError("cache memoria incompatibile")
                if self.training or cache is not True:
                    raise ValueError("continuazione Memoria solo in eval con use_cache=True")
                self._bank = previous
            if pixel_values is None:
                if pixel_attention_mask is not None or spatial_shapes is not None:
                    raise ValueError("griglia senza figura")
                return
            if not self._hooks:
                raise RuntimeError("Memoria dopo remove_hooks()")
            if past is not None or (cache and self.training):
                raise ValueError("Memoria: prefill iniziale, cache solo in inferenza")
            if layout is None or layout.dtype!=torch.long or layout.shape!=(len(input_ids),3):
                raise ValueError("layout Memoria")
            rows = []
            lengths, grids = self._check_visual_tensors(pixel_values,pixel_attention_mask,spatial_shapes,layout,rows)
            if sum(s>=0 for s,_,_ in rows)!=len(lengths) or any(
                (s,e,l)!=(-1,0,0) and not (0<=s<input_ids.size(1)-l and l>=0 and
                 (e==-1 or (not l and s<e<=input_ids.size(1)))) for s,e,l in rows):
                raise ValueError("associazione memoria non valida")
            features,_ = self._encode_checked(lengths,grids,pixel_values,pixel_attention_mask,spatial_shapes)
            self._bank = memoria.bank(self,features,lengths,layout,rows,grids)
            return
        if pixel_values is None:
            n_pad = int((input_ids == IMAGE_PAD_ID).sum())
            if n_pad:
                raise ValueError(f"{n_pad} token <|image_pad|> senza immagini")
            return
        if not self._hooks:
            raise RuntimeError("immagini dopo remove_hooks(): senza l'hook degli embedding il decoder le ignorerebbe")
        lengths, grids = self._check_visual_tensors(pixel_values, pixel_attention_mask, spatial_shapes)
        self._check_placeholders(input_ids, grids, spatial_shapes)
        features, residuals = self._encode_checked(lengths, grids, pixel_values, pixel_attention_mask, spatial_shapes)
        total = sum((r // self.projector.merge) * (c // self.projector.merge) for r, c in grids)
        if features.shape[0] != total or any(r.shape[0] != total for r in residuals.values()):
            raise RuntimeError(f"{features.shape[0]} feature delle immagini per {total} token <|image_pad|>")
        self._image_features = features
        self._aux_residuals = residuals or None
        self._armed = {}

    def forward(self, input_ids: Tensor, pixel_values: Tensor | None = None,
                pixel_attention_mask: Tensor | None = None, spatial_shapes: Tensor | None = None,
                labels: Tensor | None = None, position_ids: Tensor | None = None,
                attention_mask: Tensor | None = None, past_key_values=None, use_cache: bool = False,
                *, loss_fn=chunked_ce, memory_layout=None, **kwargs) -> VLOutput:
        """Con labels, applica loss_fn agli stati finali (default chunked_ce). Logit con logits().

        La cache visiva vale solo nella richiesta corrente a pesi invariati.
        Ripetere il prefill dopo cambi di pesi o adapter o un forward interrotto.
        Il controllo su training non rileva aggiornamenti precedenti a eval().
        """
        kwargs.pop("num_examples", None)
        if kwargs:
            raise TypeError(f"argomenti inattesi: {sorted(kwargs)}")
        with self._request(input_ids,pixel_values,pixel_attention_mask,spatial_shapes,
                           memory_layout,past_key_values,use_cache):
            out = self.language_model.model(input_ids=input_ids, attention_mask=attention_mask,
                                            position_ids=position_ids, past_key_values=past_key_values,
                                            use_cache=use_cache, return_dict=True)
            if self._bank is not None and use_cache:
                out.past_key_values._limite_bank = self._bank
        hidden = out.last_hidden_state
        loss = loss_fn(self.language_model, hidden, labels) if labels is not None else None
        return VLOutput(loss=loss, hidden_states=hidden, past_key_values=out.past_key_values)

    def logits(self, hidden_states: Tensor) -> Tensor:
        return self.language_model._softcapped_logits(hidden_states)

    @torch.no_grad()
    def generate(self, input_ids: Tensor, pixel_values: Tensor | None = None,
                 pixel_attention_mask: Tensor | None = None, spatial_shapes: Tensor | None = None, **kwargs):
        """generate() di Limite; le feature delle immagini e i residui dei rami ausiliari entrano al prefill."""
        if self.sites and (kwargs.get("num_beams",1)!=1 or kwargs.get("num_return_sequences",1)!=1
                           or kwargs.get("past_key_values") is not None):
            raise ValueError("Memoria: generazione con espansione o ripresa non supportata")
        with self._request(input_ids,pixel_values,pixel_attention_mask,spatial_shapes,
                           kwargs.pop("memory_layout",None),None,kwargs.get("use_cache",True)):
            return self.language_model.generate(input_ids=input_ids, **kwargs)

    @contextmanager
    def _request(self,*args):
        self._check_shared_decoder()
        if self._busy:
            raise RuntimeError("richiesta già attiva")
        self._busy = True
        try:
            self._stage_images(*args)
            yield
            self._check_consumed()
        finally:
            self._clear_staged()

    def _clear_staged(self) -> None:
        self._busy = False
        self._bank = self._visible = None
        self._pending_sites = set()
        self._image_features = None
        self._aux_residuals = None
        self._armed = {}
