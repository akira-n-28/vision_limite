"""Funzioni diagnostiche condivise delle sei architetture F1 A–F (docs/SCHEDA_PILOTA_1.md §§18-19), senza riga di
comando.

Varianti (config/runs/f1-architetture-1-<X>.json; f1-architetture-2-<X>.json con la LayerNorm per patch con γ e β
appresi; blocchi indicizzati da zero):
- A: principale 24 da solo;
- B: principale 24 con gli ausiliari 8 e 16 sommati all'ingresso;
- C: principale 24 all'ingresso, ausiliario 8 dopo il blocco 0 del decoder e 16 dopo il blocco 1;
- D: principale 26 da solo;
- E: principale 26 con gli ausiliari 8, 16 e 24 sommati all'ingresso;
- F: principale 26 all'ingresso, ausiliari 8, 16 e 24 dopo i blocchi 0, 1 e 2 del decoder.
Ausiliari: uscita del blocco (hidden_states[k + 1]), LayerNorm per patch, 2×2, MLP con GELU, seconda matrice e bias
d'uscita a zero all'inizio, somma sulle sole posizioni immagine (limite_vl.modeling, VLConfig.vision_aux).

Contiene le specifiche delle varianti, le tracce del decoder al passo zero con verifica dei tap MUDD, le
perturbazioni delle seconde matrici, i logit, la parità della generazione con la cache e gli esempi del lotto
diagnostico. Li usano i test su CPU coi modelli piccoli (tests/test_f1_architetture.py e le suite
della reiniezione riscalata e della serie 3). La diagnosi dei rami (scripts/f1_architetture_diagnosi.py, scheda §20-§21,
con il modello di una variante costruito qui) si legge alla revisione 55816cc.

Le dodici config delle serie 1 e 2 e i loro pesi iniziali restano registrati; i nuovi adapter iniziali si preparano
dalla ricetta col percorso comune (src/limite_vl/inizializzazione.py). I sottocomandi storici `inizializza` (adapter
iniziali delle sei varianti dai pesi del job 32045), `estendi` (pesi iniziali della serie 2 da quelli della serie 1, con
γ = 1 e β = 0), `configura` (le config delle due serie dalla ricetta) e `scala` (ampiezza degli stati nei punti della
somma di A e D, scheda §18.5, job 32111) si leggono alla revisione 8fff3c1, per esempio con
`git show 8fff3c1:scripts/f1_architetture.py`. Il collaudo GPU breve delle due serie (`collaudo`, job 32110 e 32113) e i
launcher slurm/f1_architetture_*.sbatch sono ritirati: si leggono alla revisione 3a7b6b1.
"""
from __future__ import annotations

import sys
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

NOME = "f1-architetture-1"
NOME_LN = "f1-architetture-2"  # ricetta del 2026-12-04: LayerNorm per patch con γ e β appresi (scheda §19)
NORM_SERIE = {NOME: "layernorm", NOME_LN: "layernorm-affine"}
# variante -> (blocco del principale, rami ausiliari (blocco, inserimento))
VARIANTI = {
    "A": (24, ()),
    "B": (24, ((8, "ingresso"), (16, "ingresso"))),
    "C": (24, ((8, 0), (16, 1))),
    "D": (26, ()),
    "E": (26, ((8, "ingresso"), (16, "ingresso"), (24, "ingresso"))),
    "F": (26, ((8, 0), (16, 1), (24, 2))),
}
SITI_MUDD = {24: (0, 12, 24), 47: (0, 23, 47)}
SIGMA_PERTURBAZIONE = 0.02
SIGMA_CACHE = 0.1  # residui ben diversi da zero nel controllo della cache
SEME_PERTURBAZIONE = 7
TOLLERANZA_CACHE = 1.0  # |Δ logit| massima (logit dopo il softcap, 0..23; in bf16 l'ulp vale 0,125 sopra 16) fra cache e
# forward completo; si registra anche la stessa misura senza residui (termine di confronto numerico)
NUOVI_TOKEN_CACHE = 8
DOMANDA_TESTO = "What is 2 + 3?"


def rami_json(x: str) -> list[dict]:
    return [{"blocco_vit": b, "inserimento": d} for b, d in VARIANTI[x][1]]


def nome_config(x: str, serie: str = NOME) -> str:
    return f"{serie}-{x}.json"


# ---------------------------------------------------------------- catture e confronti (provati su CPU)

def imposta_modo(model, modo: str) -> None:
    if modo == "train":
        model.train()
        model.vision.eval()
    elif modo == "eval":
        model.eval()
    else:
        raise ValueError(modo)


def logit_su(model, batch: dict, modo: str):
    """Solo i logit, senza calcolare la loss né modificare il lotto condiviso."""
    import torch

    imposta_modo(model, modo)
    with torch.no_grad():
        out = model(**{k: v for k, v in batch.items() if k != "labels"})
        return model.logits(out.hidden_states)


def cattura(model, batch: dict, caso: str) -> dict:
    """Traccia in eval. x[0] entra nel decoder, x[i+1] esce dal blocco i dopo gli hook.
    Il decoder produce nuovi stati a ogni blocco. Prima della reiniezione si salva una copia della sua uscita grezza."""
    from unittest.mock import patch

    import f1_livello as FL

    dec = model.language_model.model
    emb, x, grezze, siti = [], [], {}, []
    destinazioni = {d for _, d in model.aux if d != "ingresso"}
    coppia = dec.mudd.forward_pair  # in eval Violetto calcola insieme i due mix del MUDD

    def uscita(i, m, a, o):
        if len(x) != i + 1:
            raise AssertionError(f"{caso}: blocco {i} fuori ordine o stato mancante")
        x.append(o[0])

    def verifica_tap(taps, current, layer_idx):
        siti.append(layer_idx)
        attesi = SITI_MUDD.get(layer_idx)
        if attesi is None or len(taps) != len(attesi):
            raise AssertionError(f"{caso}: sito MUDD {layer_idx} con {len(taps)} tap")
        for t, stato in zip(attesi, taps, strict=True):
            if not FL.uguali(stato, x[t]):
                raise AssertionError(f"{caso}: MUDD {layer_idx}, tap diverso da x{t}")
        return coppia(taps, current, layer_idx)

    with ExitStack() as hooks:
        embed = model.language_model.get_input_embeddings()
        hooks.enter_context(embed.register_forward_hook(lambda m, a, o: emb.append(o)))
        hooks.enter_context(dec.layers[0].register_forward_pre_hook(lambda m, a: x.append(a[0])))
        for i, layer in enumerate(dec.layers):
            if i in destinazioni:
                hooks.enter_context(layer.register_forward_hook(
                    lambda m, a, o, i=i: grezze.__setitem__(i, o[0].clone()), prepend=True))
            hooks.enter_context(layer.register_forward_hook(partial(uscita, i)))
        hooks.enter_context(patch.object(dec.mudd, "forward_pair", verifica_tap))
        logits = logit_su(model, batch, "eval")
    if len(emb) != 1 or len(x) != len(dec.layers) + 1 or grezze.keys() != destinazioni or siti != list(SITI_MUDD):
        raise AssertionError(f"{caso}: embedding {len(emb)}, stati {len(x)}, uscite grezze {list(grezze)}, siti MUDD {siti}")
    return {"emb": emb[0], "x": x, "grezze": grezze, "logits": logits}


def verifica_passo_zero(check, caso, rif, nuova):
    """I tap sono già stati verificati contro gli stessi stati in ciascun forward."""
    import f1_livello as FL

    diversi = [i for i, (a, b) in enumerate(zip(rif["x"], nuova["x"], strict=True)) if not FL.uguali(a, b)]
    check(f"{caso}: embedding e stati x0…x48 identici", FL.uguali(rif["emb"], nuova["emb"]) and not diversi, diversi or "")
    cambiati = [i for tr in (rif, nuova) for i, grezza in tr["grezze"].items() if not FL.uguali(grezza, tr["x"][i + 1])]
    check(f"{caso}: blocchi invariati con residui nulli", not cambiati, cambiati or "")
    check(f"{caso}: logit identici in valutazione", FL.uguali(rif["logits"], nuova["logits"]))


@contextmanager
def perturbato(model, blocchi, sigma: float = SIGMA_PERTURBAZIONE, seme: int = SEME_PERTURBAZIONE):
    """Perturba le seconde matrici con un generatore per ramo e ripristina i pesi anche se la preparazione fallisce."""
    import torch

    salvati = {}
    try:
        with torch.no_grad():
            for b in dict.fromkeys(blocchi):
                w = model.aux_projectors[str(b)].fc2.weight
                salvati[b] = (w, w.clone())
                g = torch.Generator().manual_seed(seme * 100 + b)
                w.copy_(torch.randn(w.shape, generator=g, dtype=torch.float32) * sigma)
        yield
    finally:
        with torch.no_grad():
            for w, originale in salvati.values():
                w.copy_(originale)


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


def logit_su_lm(lm, batch: dict):
    """Logit float32 su CPU di Violetto da solo (senza hook del modello VL), in valutazione."""
    import torch

    lm.eval()
    with torch.no_grad():
        out = lm.model(input_ids=batch["input_ids"], use_cache=False, return_dict=True)
        return lm._softcapped_logits(out.last_hidden_state).float().cpu()
