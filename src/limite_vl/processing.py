"""Processor di Limite-VL: immagini in patch NaFlex a griglia pari, conversazioni in token con label.

Immagini. Patch 16 e pixel shuffle 2x2 danno 1 token ogni 32x32 pixel, quindi la griglia di patch
deve essere pari in entrambe le direzioni. Si riusa la ricerca della scala di SigLIP2 NaFlex
(`get_image_size_for_max_num_patches` di transformers) con passo 32 e un quarto del budget di patch:
lati multipli di 32, al più `max_patches` patch da 16, aspect ratio conservato come in NaFlex
(immagini piccole comprese, che vengono ingrandite fino al budget). Le patch restano uint8, con i pixel
di ciascuna riga per riga e i canali in fondo, nell'ordine che vuole l'encoder: riga per riga per SigLIP2, per blocchi
2x2 per Kanana-2 (tiny e medium, come il suo processore). La normalizzazione (x/255 - 0.5) / 0.5 si fa in GPU.

Testo. La conversazione passa dal chat template ufficiale di Violetto (system prompt fisso); ogni
immagine diventa `<|vision_start|><|image_pad|><|vision_end|>` nel messaggio utente, prima del
testo, e `<|image_pad|>` si espande poi in N token. Le label coprono solo il contenuto dei turni
dell'assistente. Il formato della risposta segue quello che Violetto genera, non il template: il
ragionamento è `<think>...</think>` senza a capo (soluzioni del valutatore, job 29393) e l'ultimo
turno finisce con `<|endoftext|>` subito dopo il testo, senza `<|im_end|>\\n` (generazione greedy,
job 29400). Nei turni intermedi `<|im_end|>\\n` resta nell'input, come lo scrive il template nella
cronologia, ma senza label. Nelle didascalie di F1 il turno dell'assistente comincia con un
ragionamento vuoto dato in input senza label (F1_PREFILL).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

PATCH_SIZE = 16
MERGE = 2
UNIT = PATCH_SIZE * MERGE  # pixel per lato di un token
PATCH_DIM = PATCH_SIZE * PATCH_SIZE * 3  # valori di una patch (16·16 pixel RGB), per SigLIP2 e Kanana-2
DEFAULT_MAX_PATCHES = 1024  # 256 token
DIAGRAM_MAX_PATCHES = 2304  # 576 token, diagrammi con testo piccolo
MAX_IMAGE_TOKENS = 768  # tetto rigido: 36 layer su 48 vedono solo 1024 token
# Ordine delle patch: "rows" riga per riga (SigLIP2); "blocks" per blocchi MERGE x MERGE, cioè riga e colonna del blocco,
# poi riga e colonna dentro il blocco (Kanana-2, il suo processore e il suo encoder).
PATCH_ORDERS = ("rows", "blocks")

VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"
IMAGE_PAD = "<|image_pad|>"
IMAGE_PLACEHOLDER = VISION_START + IMAGE_PAD + VISION_END
VISION_START_ID = 151652
VISION_END_ID = 151653
IMAGE_PAD_ID = 151655
EOS_ID = 151643  # <|endoftext|>: fine generazione di Violetto, pad e inizio del chat template
# Ragionamento vuoto dato prima delle didascalie di F1 (scelta dell'utente, opzione B, 2026-10-09):
# Violetto comincia sempre con <think>, così la loss resta solo sui token che dipendono dall'immagine
# e il proiettore non impara a far saltare al decoder il suo formato.
F1_PREFILL = "<think></think>"
# Token aggiunti (non speciali) del formato di Violetto, ammessi solo nei testi dell'assistente.
THINK_TOKENS = ("<think>", "</think>")  # 151665, 151666
IM_END_ID = 151645
NEWLINE_ID = 198
IGNORE = -100


def target_size(height: int, width: int, max_patches: int = DEFAULT_MAX_PATCHES) -> tuple[int, int]:
    """(altezza, larghezza) in pixel, multipli di 32, con (h/16)·(w/16) <= max_patches."""
    from transformers.models.siglip2.image_processing_pil_siglip2 import get_image_size_for_max_num_patches

    per_token = MERGE * MERGE
    if max_patches % per_token or not 0 < max_patches // per_token <= MAX_IMAGE_TOKENS:
        raise ValueError(f"max_patches={max_patches}: serve un multiplo di 4 fino a {MAX_IMAGE_TOKENS * 4}")
    return get_image_size_for_max_num_patches(height, width, patch_size=UNIT, max_num_patches=max_patches // per_token)


def capped_size(height: int, width: int, max_scale: float = 2.0,
                max_patches: int = DEFAULT_MAX_PATCHES) -> tuple[int, int]:
    """(altezza, larghezza) multipli di 32 per immagini piccole con testo (formule): ingrandimento al più
    `max_scale` e al più `max_patches` patch, invece di riempire il budget come NaFlex. Con
    max_patches = (h/16)·(w/16) della dimensione restituita, target_size la lascia invariata
    (job 29436: 4000 immagini di UniMER su 4000)."""
    def up(x: float) -> int:  # multiplo di 32 superiore, senza errori di virgola mobile su valori esatti
        return max(UNIT, math.ceil(x / UNIT - 1e-9) * UNIT)

    scale = min(max_scale, (max_patches * PATCH_SIZE * PATCH_SIZE / (height * width)) ** 0.5)
    while True:
        h, w = up(height * scale), up(width * scale)
        if (h // PATCH_SIZE) * (w // PATCH_SIZE) <= max_patches:
            return h, w
        if h == UNIT and w == UNIT:
            raise ValueError(f"budget di {max_patches} patch troppo piccolo")
        scale *= 0.98


def exact_patches(height: int, width: int) -> int:
    """Patch di un'immagine già a lati multipli di 32: il max_patches che target_size lascia invariato."""
    if height % UNIT or width % UNIT:
        raise ValueError(f"{height}x{width}: servono lati multipli di {UNIT}")
    return (height // PATCH_SIZE) * (width // PATCH_SIZE)


# Conversioni in RGB, col nome che manifest e indici registrano. to_rgb è la convenzione corrente; to_rgb_v1 resta
# congelata per rileggere e verificare quello che è stato fatto con la /1 (indici di decontaminazione, supplemento
# 32090, shard storici).
RGB_CONVENTION_V1 = "rgb-su-bianco/1"
RGB_CONVENTION = "rgb-su-bianco/2"
GRAY16_MODES = ("I;16", "I;16L", "I;16B", "I;16N")


def _on_white(image: Image.Image) -> Image.Image:
    rgba = image.convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba).convert("RGB")


def to_rgb_v1(image: Image.Image) -> Image.Image:
    """Convenzione rgb-su-bianco/1: la to_rgb fino al commit 0512c18, copiata senza modifiche. Solo per rileggere e
    verificare indici, manifest e shard fatti con la /1; per i dati nuovi to_rgb. Sbaglia in silenzio i grigi a 16 e
    32 bit (valori tagliati a 255 invece che scalati), e PA, RGBa, P con palette RGBA e la trasparenza a chiave di 1, L
    e RGB (le zone trasparenti tengono il colore dei pixel invece del bianco)."""
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        return Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba).convert("RGB")
    return image.convert("RGB")


def to_rgb(image: Image.Image) -> Image.Image:
    """RGB a 8 bit con le trasparenze composte su fondo bianco (convenzione rgb-su-bianco/2).
    - Alfa (RGBA, LA, PA, RGBa, P con palette RGBA) e trasparenza a chiave di 1, L, P e RGB (info["transparency"]):
      passano da RGBA e vanno su bianco.
    - Grigi a 16 bit (GRAY16_MODES): byte alto, v >> 8, come Pillow riduce i PNG a 16 bit a colori o con alfa, sulla
      scala piena 0-65535 prescritta dal PNG (dati a 12 bit in un contenitore a 16 verrebbero scuri); i pixel uguali
      alla chiave a 16 bit vanno su bianco.
    - ValueError dove la scala o l'alfa non sono definiti: I (interi a 32 bit), F (virgola mobile), La, chiave oltre
      gli 8 bit in un'immagine a 8 bit (PNG RGB a 16 bit: Pillow riduce i pixel ma non la chiave).
    - Gli altri modi (RGB, L, P, 1 senza chiave, CMYK, YCbCr...) come to_rgb_v1, con convert("RGB").
    Da to_rgb_v1 cambiano solo i 16 bit, PA, RGBa, P con palette RGBA e 1, L, RGB con la chiave; I, F e La danno errore.
    Limite di Pillow che qui non si vede: nei PNG grigi a 2 e 4 bit la chiave resta nella scala originale, mentre i
    pixel vengono riportati a 0-255, quindi una chiave intermedia non rende trasparente nessun pixel."""
    mode = image.mode
    if mode in ("I", "F"):
        raise ValueError(f"to_rgb: modo {mode} ({'interi a 32 bit' if mode == 'I' else 'virgola mobile'}) senza una "
                         "scala definita verso 8 bit: convertire esplicitamente prima di to_rgb")
    if mode == "La":
        raise ValueError("to_rgb: modo La (alfa premoltiplicato) non convertibile in modo affidabile con Pillow: "
                         "convertire prima in LA")
    key = image.info.get("transparency")
    if mode in GRAY16_MODES:
        values = np.asarray(image).astype(np.uint16)
        gray = (values >> 8).astype(np.uint8)
        if isinstance(key, int):
            gray[values == key] = 255
        return Image.fromarray(np.repeat(gray[:, :, None], 3, axis=2))
    if mode in ("1", "L", "RGB") and key is not None:
        if max(key if isinstance(key, tuple) else (key,)) > 255:
            raise ValueError(f"to_rgb: chiave di trasparenza {key!r} oltre gli 8 bit in un'immagine {mode} (PNG a 16 "
                             "bit ridotto da Pillow): non si sa quali pixel siano trasparenti")
        return _on_white(image)
    palette_alpha = mode == "P" and image.palette is not None and image.palette.mode == "RGBA"
    if mode in ("RGBA", "LA", "PA", "RGBa") or (mode == "P" and key is not None) or palette_alpha:
        return _on_white(image)
    return image.convert("RGB")


def rgb_conversion(convention: str | None = None):
    """Conversione in RGB di una convenzione registrata: RGB_CONVENTION (anche None, la corrente) o RGB_CONVENTION_V1
    (per rileggere quello che è stato fatto con la /1)."""
    if convention in (None, RGB_CONVENTION):
        return to_rgb
    if convention == RGB_CONVENTION_V1:
        return to_rgb_v1
    raise ValueError(f"convenzione RGB sconosciuta: {convention!r}, ammesse {RGB_CONVENTION!r} e {RGB_CONVENTION_V1!r}")


def image_to_patches(image: Image.Image, max_patches: int = DEFAULT_MAX_PATCHES,
                     order: str = "rows") -> tuple[np.ndarray, tuple[int, int]]:
    """Patch uint8 (n, 16·16·3) e griglia (righe, colonne), entrambe pari; `order` in PATCH_ORDERS."""
    if order not in PATCH_ORDERS:
        raise ValueError(f"ordine delle patch {order!r}, ammessi {PATCH_ORDERS}")
    image = to_rgb(image)
    height, width = target_size(image.height, image.width, max_patches)
    if (image.width, image.height) != (width, height):
        image = image.resize((width, height), Image.BILINEAR)  # resample=2 di preprocessor_config.json
    pixels = np.asarray(image, dtype=np.uint8)
    rows, cols = height // PATCH_SIZE, width // PATCH_SIZE
    if order == "rows":
        patches = pixels.reshape(rows, PATCH_SIZE, cols, PATCH_SIZE, 3).transpose(0, 2, 1, 3, 4)
    else:
        patches = pixels.reshape(rows // MERGE, MERGE, PATCH_SIZE, cols // MERGE, MERGE, PATCH_SIZE, 3)
        patches = patches.transpose(0, 3, 1, 4, 2, 5, 6)
    return np.ascontiguousarray(patches.reshape(rows * cols, -1)), (rows, cols)


def image_tokens(grid: tuple[int, int]) -> int:
    return (grid[0] // MERGE) * (grid[1] // MERGE)


def check_patches(patches, grid, where: str) -> tuple[int, int]:
    """Contratto delle patch di un'immagine sulla CPU (processore, collator, generazione): griglia di due interi
    positivi e pari (righe, colonne di patch), patch numpy uint8 di forma (righe·colonne, PATCH_DIM). Restituisce la
    griglia come coppia di int; `where` (esempio, immagine) apre il messaggio d'errore."""
    ok = (isinstance(grid, (tuple, list)) and len(grid) == 2
          and all(isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)) for x in grid))
    if not ok:
        raise ValueError(f"{where}: griglia {grid!r}, attese due interi (righe, colonne)")
    rows, cols = int(grid[0]), int(grid[1])
    if rows <= 0 or cols <= 0 or rows % MERGE or cols % MERGE:
        raise ValueError(f"{where}: griglia ({rows}, {cols}), attese righe e colonne positive e divisibili per {MERGE}")
    if not isinstance(patches, np.ndarray) or patches.dtype != np.uint8:
        got = f"{type(patches).__name__} {getattr(patches, 'dtype', '')}".strip()
        raise ValueError(f"{where}: patch {got}, attese numpy uint8 (pixel 0-255)")
    if patches.shape != (rows * cols, PATCH_DIM):
        raise ValueError(f"{where}: patch di forma {tuple(patches.shape)}, attesa ({rows * cols}, {PATCH_DIM}) per la "
                         f"griglia ({rows}, {cols})")
    return rows, cols


def image_pad_runs(input_ids) -> list[int]:
    """Lunghezze delle serie consecutive di <|image_pad|>, nell'ordine in cui compaiono."""
    mask = np.concatenate([[False], np.asarray(input_ids) == IMAGE_PAD_ID, [False]]).astype(np.int8)
    edges = np.diff(mask)
    return (np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)).tolist()


def check_example_images(example: "Example", where: str = "esempio") -> None:
    """Prima di unire esempi in un lotto (PackedCollator, generation.left_pad): per ogni immagine, nell'ordine, patch e
    griglia (check_patches) e una serie di <|image_pad|> lunga quanto i token della griglia. Il confronto è immagine per
    immagine, quindi un errore non si compensa con quello opposto di un'altra immagine. Vale anche per gli Example
    costruiti senza il processore."""
    if len(example.patches) != len(example.grids):
        raise ValueError(f"{where}: {len(example.patches)} insiemi di patch per {len(example.grids)} griglie")
    if example.memory_start is not None:
        if (len(example.patches) != 1 or type(example.memory_start) is not int
                or not 0 <= example.memory_start < len(example)
                or np.isin(example.input_ids, [VISION_START_ID, IMAGE_PAD_ID, VISION_END_ID]).any()):
            raise ValueError(f"{where}: associazione memoria non valida")
        check_patches(example.patches[0], example.grids[0], where)
        return
    runs = image_pad_runs(example.input_ids)
    if len(runs) != len(example.grids):
        raise ValueError(f"{where}: {len(runs)} serie di <|image_pad|> {runs} per {len(example.grids)} immagini")
    for k, (patches, grid, n) in enumerate(zip(example.patches, example.grids, runs)):
        rows, cols = check_patches(patches, grid, f"{where}, immagine {k}")
        if n != image_tokens((rows, cols)):
            raise ValueError(f"{where}, immagine {k}: {n} token <|image_pad|>, attesi {image_tokens((rows, cols))} per la "
                             f"griglia ({rows}, {cols})")


@dataclass
class Example:
    """Un esempio tokenizzato: label = IGNORE fuori dai turni dell'assistente."""

    input_ids: np.ndarray  # int32
    labels: np.ndarray  # int32
    patches: list[np.ndarray] = field(default_factory=list)  # uint8 (n_i, 768), in ordine di apparizione
    grids: list[tuple[int, int]] = field(default_factory=list)
    source: str = ""  # tipo di sorgente e chiave del campione (data.build_example), per statistiche e test
    key: str = ""
    tasks: tuple = ()  # compiti svolti dal campione (data.Sample.tasks), per i contatori per compito
    blocked: dict = field(default_factory=dict)  # domande bloccate per compito non ammesso (data.Sample.blocked)

    memory_start: int | None = None  # primo token che contiene testo dell'utente dopo la figura

    def __len__(self) -> int:
        return len(self.input_ids)


class LimiteVLProcessor:
    """Messaggi: {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": ...}]} oppure
    content stringa; {"role": "assistant", "content": ..., "reasoning_content": ... (facoltativo)}."""

    def __init__(self, tokenizer, max_patches: int = DEFAULT_MAX_PATCHES, patch_order: str = "rows", memory: bool = False):
        if patch_order not in PATCH_ORDERS:
            raise ValueError(f"ordine delle patch {patch_order!r}, ammessi {PATCH_ORDERS}")
        self.memory = memory
        self.tokenizer = tokenizer
        self.max_patches = max_patches
        self.patch_order = patch_order  # modeling.PATCH_ORDER dell'encoder
        for token, expected in ((VISION_START, VISION_START_ID), (VISION_END, VISION_END_ID),
                                (IMAGE_PAD, IMAGE_PAD_ID), ("<|endoftext|>", EOS_ID), ("<|im_end|>", IM_END_ID)):
            if tokenizer.convert_tokens_to_ids(token) != expected:
                raise ValueError(f"{token}: id {tokenizer.convert_tokens_to_ids(token)}, atteso {expected}")
        if tokenizer("\n", add_special_tokens=False)["input_ids"] != [NEWLINE_ID]:
            raise ValueError(f"'\\n' non è il token {NEWLINE_ID}")
        self.special_tokens = sorted({t for t in tokenizer.all_special_tokens} |
                                     set(tokenizer.added_tokens_encoder), key=len, reverse=True)
        target_size(UNIT, UNIT, max_patches)  # valida il budget

    @classmethod
    def from_pretrained(cls, path: str, **kwargs) -> "LimiteVLProcessor":
        # La classe di tokenizer_config.json, non AutoTokenizer: la config di Violetto dichiara codice
        # remoto (auto_map) e AutoTokenizer chiederebbe se eseguirlo.
        import json
        from pathlib import Path

        from transformers import Qwen2Tokenizer

        declared = json.loads((Path(path) / "tokenizer_config.json").read_text()).get("tokenizer_class")
        if declared != "Qwen2Tokenizer":
            raise ValueError(f"tokenizer_class {declared!r}, atteso Qwen2Tokenizer")
        return cls(Qwen2Tokenizer.from_pretrained(path, local_files_only=True), **kwargs)

    def _check_text(self, text: str, allowed: tuple[str, ...] = ()) -> str:
        for token in self.special_tokens:
            if token in text and token not in allowed:
                raise ValueError(f"il testo contiene il token speciale {token!r}")
        return text

    def render(self, messages: list[dict]) -> tuple[list[dict], int]:
        """Messaggi con contenuto stringa per il chat template e numero di immagini."""
        out, n_images = [], 0
        for message in messages:
            role, content = message["role"], message["content"]
            if isinstance(content, str):
                text = self._check_text(content, THINK_TOKENS if role == "assistant" else ())
            elif role == "user":
                parts, seen_text = [], False
                for item in content:
                    if item["type"] == "image":
                        if seen_text:
                            raise ValueError("immagine dopo il testo: il piano vuole l'immagine prima della domanda")
                        if not self.memory:
                            parts.append(IMAGE_PLACEHOLDER)
                        elif n_images:
                            raise ValueError("Memoria ammette una sola immagine")
                        n_images += 1
                    elif item["type"] == "text":
                        parts.append(self._check_text(item["text"]))
                        seen_text = True
                    else:
                        raise ValueError(f"tipo di contenuto non supportato: {item['type']!r}")
                text = "".join(parts)
            else:
                raise ValueError(f"contenuto strutturato ammesso solo per l'utente, non per {role!r}")
            if message.get("reasoning_content"):
                if role != "assistant":
                    raise ValueError("reasoning_content ammesso solo per l'assistente")
                # Formato generato da Violetto, non quello del template (<think>\n...\n</think>\n\n).
                text = "<think>" + self._check_text(message["reasoning_content"]) + "</think>" + text
            out.append({"role": role, "content": text})
        return out, n_images

    def _ids(self, messages: list[dict], add_generation_prompt: bool = False) -> list[int]:
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
        return self._text_ids(text)

    def _text_ids(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def encode(self, messages: list[dict], images: list = (), max_patches: int | None = None,
               add_generation_prompt: bool = False, prefill: str = "") -> Example:
        """Tokenizza una conversazione. `images`: PIL.Image oppure coppie (patch, griglia) già calcolate, con il contratto
        di check_patches (uint8, forma (righe·colonne, 768), griglia positiva e pari) e l'ordine delle patch del processore.

        L'ultimo turno dell'assistente si costruisce come in generazione: il prompt del template fino a
        `<|im_start|>assistant\\n`, poi l'eventuale `prefill` del messaggio (dato al modello, senza label,
        es. F1_PREFILL), poi il contenuto e `<|endoftext|>` con label. Prefill e contenuto si tokenizzano
        a parte, come i token che il modello genera dopo il prompt. Con add_generation_prompt=True
        (inferenza) il risultato finisce con il prompt e l'argomento `prefill`, senza label.
        """
        rendered, n_images = self.render(messages)
        if n_images != len(images):
            raise ValueError(f"{n_images} immagini nei messaggi, {len(images)} passate")
        final = not add_generation_prompt and bool(rendered) and rendered[-1]["role"] == "assistant"
        if any(m.get("prefill") for m in messages[: len(messages) - final]):
            raise ValueError("prefill ammesso solo nell'ultimo turno dell'assistente")
        if final:
            if prefill:
                raise ValueError("in training il prefill va nel messaggio dell'assistente")
            prefill = messages[-1].get("prefill", "")
        elif prefill and not add_generation_prompt:
            raise ValueError("prefill senza un turno dell'assistente da generare")
        history = rendered[:-1] if final else rendered
        ids = self._ids(history, add_generation_prompt=add_generation_prompt or final)
        labels = [IGNORE] * len(ids)
        if not add_generation_prompt:
            for i, message in enumerate(history):
                if message["role"] != "assistant":
                    continue
                start = self._ids(history[:i], add_generation_prompt=True)
                end = self._ids(history[: i + 1])
                if ids[: len(end)] != end or end[: len(start)] != start:
                    raise ValueError(f"turno {i}: la tokenizzazione del prefisso non è un prefisso di quella completa")
                if end[-2:] != [IM_END_ID, NEWLINE_ID]:
                    raise ValueError(f"turno {i}: il template non chiude il turno con <|im_end|>\\n")
                labels[len(start):len(end) - 2] = ids[len(start):len(end) - 2]  # <|im_end|>\n senza label
        if prefill:
            given = self._text_ids(self._check_text(prefill, THINK_TOKENS))
            ids += given
            labels += [IGNORE] * len(given)
        if final:
            content = self._text_ids(rendered[-1]["content"]) + [EOS_ID]  # Violetto chiude con EOS
            ids += content
            labels += content

        patches, grids = [], []
        for k, image in enumerate(images):
            if isinstance(image, tuple):
                if len(image) != 2:
                    raise ValueError(f"immagine {k}: attesa la coppia (patch, griglia), ricevuta una tupla di {len(image)}")
                p, g = image[0], check_patches(image[0], image[1], f"immagine {k}")
            else:
                p, g = image_to_patches(image, max_patches or self.max_patches, self.patch_order)
            patches.append(p)
            grids.append(g)
        if self.memory and images:
            j = next(j for j,m in enumerate(messages) if isinstance(m["content"],list)
                     and any(x["type"]=="image" for x in m["content"]))
            content = history[j]["content"]
            if not content:
                raise ValueError("Memoria richiede contenuto utente")
            # Localizza il contenuto nel template effettivo. Il marcatore di
            # controllo non entra mai nella tokenizzazione.
            def chat(msg):
                return self.tokenizer.apply_chat_template(msg,tokenize=False,
                                                          add_generation_prompt=add_generation_prompt or final)
            probe = list(history)
            marker = "__limite_boundary__"
            probe[j] = dict(history[j],content=marker)
            prefix, suffix = chat(probe).split(marker)
            text = chat(history)
            if text != prefix+content+suffix:
                raise ValueError("confine memoria ambiguo nel template")
            tokens = self.tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
            start = next(k for k,(_,end) in enumerate(tokens["offset_mapping"]) if end>len(prefix))
            if tokens["input_ids"] != ids[:len(tokens["input_ids"])]:
                raise ValueError("offset e token incoerenti")
            e = Example(np.asarray(ids,np.int32), np.asarray(labels,np.int32), patches, grids, memory_start=start)
            check_example_images(e)
            return e
        if ids.count(IMAGE_PAD_ID) != len(grids) or ids.count(VISION_START_ID) != len(grids):
            raise ValueError("segnaposti delle immagini incoerenti dopo il chat template")
        out_ids, out_labels, k = [], [], 0
        for token, label in zip(ids, labels):
            if token == IMAGE_PAD_ID:
                n = image_tokens(grids[k])
                out_ids.extend([IMAGE_PAD_ID] * n)
                out_labels.extend([IGNORE] * n)
                k += 1
            else:
                out_ids.append(token)
                out_labels.append(label)
        return Example(np.asarray(out_ids, dtype=np.int32), np.asarray(out_labels, dtype=np.int32), patches, grids)
