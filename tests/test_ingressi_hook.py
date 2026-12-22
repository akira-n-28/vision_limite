#!/usr/bin/env python3
"""Test CPU di due correzioni dopo la revisione al commit 0512c18 (§§2.1-2.2, prove E47-E52), con un Violetto piccolo
vero (codice vendorizzato, float32) e un SigLIP2 piccolo vero di 27 blocchi nella configurazione di C3 (principale 24,
rami 8 e 16 reiniettati dopo i blocchi 0 e 1, RMS, norm dei rami dopo il 2x2, LayerNorm affine).
- Contratto delle immagini sulla CPU (processing.check_patches e check_example_images), condiviso da processore,
  PackedCollator e generation.left_pad: patch uint8 (righe·colonne, 768), griglia positiva e pari, una serie di
  <|image_pad|> per immagine lunga quanto i token della sua griglia. Casi: 28 patch per una griglia 4x6, patch float,
  griglie dispari o nulle, due immagini col totale dei token giusto e i conteggi individuali scambiati, Example
  costruiti senza il processore; errori con esempio, immagine, valori attesi e ricevuti.
- Contratto dei tensori diretti al modello: maschera con più o meno patch della griglia o con buchi, griglia dispari,
  serie di <|image_pad|> scambiate col totale giusto; patch float già normalizzate accettate e uguali alle uint8;
  forward C3 con due immagini di dimensioni diverse, feature inserite nell'ordine delle serie, value embeddings nulli
  sui token immagine (image_value_embeds="zero", il default di VLConfig) ed embedding del testo invariati.
- Ciclo di vita degli hook: chiamata ordinaria (feature consumate, residui sommati dopo i blocchi 0 e 1), generazione
  greedy con cache uguale al forward completo, forward e generate con immagini dopo remove_hooks rifiutati, hook degli
  embedding mai entrato rilevato dopo il decoder, due modelli attivi sullo stesso decoder rifiutati in forward e
  generate (per entrambi), riuso A -> remove_hooks -> B, modello utilizzabile dopo un errore.
- Con un tokenizer (LIMITE_TOKENIZER, oppure lo snapshot di Violetto del progetto): la stessa immagine come PIL e come
  patch dà gli stessi ID, patch e griglie nel percorso del training (encode -> PackedCollator) e in quello della
  generazione (encode con add_generation_prompt -> left_pad); le patch incoerenti sono rifiutate da encode.
Importa torch e transformers: sul portatile o in un job CPU."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))
import fixture_vl as T  # noqa: E402  componenti piccoli di C3 (Violetto e SigLIP2)
from limite_vl import generation, processing  # noqa: E402
from limite_vl.collator import PackedCollator  # noqa: E402
from limite_vl.processing import (EOS_ID, IGNORE, IMAGE_PAD_ID, PATCH_DIM, VISION_END_ID, VISION_START_ID,  # noqa: E402
                                  Example, check_example_images, check_patches, exact_patches, image_to_patches,
                                  image_tokens)

FAILS: list[str] = []
VIOLETTO = ROOT / "hf/hub/models--paradigma-inc--limite-1b-violetto/snapshots/b1f3d572ccacb6919f4d64c321b70ba034ddaef2"
TOLLERANZA = 1e-5


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


def errore(fn, exc=Exception) -> str | None:
    """Messaggio dell'eccezione `exc` sollevata da fn, None se fn termina."""
    try:
        fn()
    except exc as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"
    return None


def contiene(msg: str | None, *parti: str) -> bool:
    return msg is not None and all(p in msg for p in parti)


def immagine(h, w, seme):
    from PIL import Image

    return Image.fromarray(np.random.default_rng(seme).integers(0, 256, (h, w, 3), dtype=np.uint8), "RGB")


def esempio_due(dims=((64, 96), (128, 160)), semi=(0, 1), runs=None, testo=(3838, 374, 30), risposta=(18, 19)):
    """Example con due immagini nello stesso turno, scritto a mano come dal processore; runs cambia le lunghezze delle
    serie di <|image_pad|> (per costruire esempi incoerenti)."""
    patches, grids = [], []
    for (h, w), s in zip(dims, semi):
        p, g = image_to_patches(immagine(h, w, s), exact_patches(h, w), "rows")
        patches.append(p)
        grids.append(g)
    runs = runs or [image_tokens(g) for g in grids]
    prompt = [151644, 872, 198]
    for n in runs:
        prompt += [VISION_START_ID] + [IMAGE_PAD_ID] * n + [VISION_END_ID]
    prompt += list(testo) + [151645, 198, 151644, 77091, 198, 151665, 151666]
    ids = prompt + list(risposta) + [EOS_ID]
    labels = [IGNORE] * len(prompt) + list(risposta) + [EOS_ID]
    return Example(np.asarray(ids, np.int32), np.asarray(labels, np.int32), patches, grids)


def tensori(batch: dict) -> dict:
    return {k: v for k, v in batch.items() if torch.is_tensor(v) and k != "num_examples"}


# ---------------------------------------------------------------- contratto sulla CPU

def test_contratto_cpu():
    p, g = image_to_patches(immagine(64, 96, 0), exact_patches(64, 96), "rows")
    check("patch valide: griglia (4, 6) e forma (24, 768)", check_patches(p, g, "x") == (4, 6) and p.shape == (24, PATCH_DIM))
    check("griglia come lista accettata e normalizzata", check_patches(p, [4, 6], "x") == (4, 6))
    casi = {
        "28 patch per una griglia 4x6": (np.concatenate([p, p[:4]]), g, ("immagine 3", "(28, 768)", "(24, 768)", "(4, 6)")),
        "20 patch per una griglia 4x6": (p[:20], g, ("(20, 768)", "(24, 768)")),
        "patch float già normalizzate": ((p.astype(np.float32) / 255 - 0.5) / 0.5, g, ("float32", "uint8")),
        "patch torch uint8": (torch.from_numpy(p), g, ("Tensor", "numpy uint8")),
        "patch di 767 valori": (p[:, :767], g, ("(24, 767)", "(24, 768)")),
        "griglia dispari (3, 8)": (p, (3, 8), ("(3, 8)", "divisibili per 2")),
        "griglia nulla (0, 6)": (p[:0], (0, 6), ("(0, 6)", "positive")),
        "griglia di booleani": (p, (True, 6), ("attese due interi",)),
        "griglia di tre valori": (p, (4, 6, 1), ("attese due interi",)),
    }
    for nome, (pp, gg, parti) in casi.items():
        msg = errore(lambda pp=pp, gg=gg: check_patches(pp, gg, "immagine 3"), ValueError)
        check(f"check_patches rifiuta: {nome}", contiene(msg, *parti), msg)

    buono = esempio_due()
    check("check_example_images: esempio valido con due immagini", errore(lambda: check_example_images(buono)) is None)
    t0, t1 = (image_tokens(x) for x in buono.grids)
    scambiate = esempio_due(runs=[t1, t0])  # 20 + 6 = 6 + 20: il totale torna
    msg = errore(lambda: check_example_images(scambiate, "riga 2, esempio 1"), ValueError)
    check("due immagini col totale giusto e i conteggi scambiati: rifiutato alla prima immagine con atteso e ricevuto",
          contiene(msg, "riga 2, esempio 1, immagine 0", f"{t1} token <|image_pad|>", f"attesi {t0}", "(4, 6)"), msg)
    meno = esempio_due(runs=[t0])
    meno.patches, meno.grids = buono.patches, buono.grids
    msg = errore(lambda: check_example_images(meno), ValueError)
    check("una serie di <|image_pad|> per due immagini: rifiutato", contiene(msg, "1 serie", "2 immagini"), msg)
    diretto = Example(buono.input_ids, buono.labels, [buono.patches[0].astype(np.float32), buono.patches[1]], buono.grids)
    msg = errore(lambda: check_example_images(diretto, "esempio 0"), ValueError)
    check("Example costruito a mano con patch float: rifiutato", contiene(msg, "esempio 0, immagine 0", "float32"), msg)
    sbilanciato = Example(buono.input_ids, buono.labels, buono.patches[:1], buono.grids)
    msg = errore(lambda: check_example_images(sbilanciato), ValueError)
    check("Example con più griglie che patch: rifiutato", contiene(msg, "1 insiemi di patch per 2 griglie"), msg)


def test_collator_e_left_pad():
    buono = esempio_due()
    a = T.esempio(64, 96, 0, [3838, 374, 30], [18, 19])
    p0 = a.patches[0]
    t0, t1 = (image_tokens(x) for x in buono.grids)
    cattivi = {
        "28 patch per una griglia 4x6 (E50)": (
            Example(a.input_ids, a.labels, [np.concatenate([p0, p0[:4]])], a.grids), ("immagine 0", "(28, 768)", "(24, 768)")),
        "patch float convertite implicitamente (E52)": (
            Example(a.input_ids, a.labels, [(p0.astype(np.float32) / 255 - 0.5) / 0.5], a.grids), ("immagine 0", "float32")),
        "due immagini col totale giusto e i conteggi scambiati": (
            esempio_due(runs=[t1, t0]), ("immagine 0", f"{t1} token", f"attesi {t0}")),
    }
    for nome, (ex, parti) in cattivi.items():
        L = len(ex) + len(a)
        msg = errore(lambda ex=ex, L=L: PackedCollator(L)([[a], [a, ex]]), ValueError)
        check(f"PackedCollator rifiuta: {nome}", contiene(msg, "riga 1, esempio 1", *parti), msg)
        msg = errore(lambda ex=ex: generation.left_pad([a, buono, ex]), ValueError)
        check(f"left_pad rifiuta: {nome}", contiene(msg, "esempio 2", *parti), msg)
    b = PackedCollator(len(buono))([[buono]])
    check("PackedCollator: esempio valido con due immagini, patch uint8 e griglie nell'ordine",
          b["pixel_values"].dtype == torch.uint8 and b["spatial_shapes"].tolist() == [list(g) for g in buono.grids]
          and b["pixel_attention_mask"].sum(1).tolist() == [24, 80])
    lp = generation.left_pad([a, buono])
    check("left_pad: tre immagini nell'ordine degli esempi", lp["spatial_shapes"].tolist() == [[4, 6], [4, 6], [8, 10]])


# ---------------------------------------------------------------- tensori diretti al modello

def lotto_due_immagini():
    ex = esempio_due()
    return ex, tensori(PackedCollator(len(ex))([[ex]]))


def test_tensori_modello():
    m = T.modello(perturba=True)
    m.train()
    m.vision.eval()
    ex, b = lotto_due_immagini()
    t0, t1 = (image_tokens(x) for x in ex.grids)
    with torch.no_grad():
        rif = m(**b).hidden_states

        def con(**over):
            return lambda: m(**{**b, **over})

        mask28 = b["pixel_attention_mask"].clone()
        mask28[0, 24:28] = 1  # 28 patch valide per la griglia 4x6
        mask20 = b["pixel_attention_mask"].clone()
        mask20[0, 20:24] = 0
        buco = b["pixel_attention_mask"].clone()
        buco[0, 3] = 0
        buco[0, 24] = 1
        dispari = b["spatial_shapes"].clone()
        dispari[0] = torch.tensor([3, 8])
        casi = {
            "maschera di 28 patch per una griglia 4x6": (con(pixel_attention_mask=mask28), ("immagine 0", "28 patch valide", "attese 24", "(4, 6)")),
            "maschera di 20 patch per una griglia 4x6": (con(pixel_attention_mask=mask20), ("immagine 0", "20 patch valide", "attese 24")),
            "maschera con un buco": (con(pixel_attention_mask=buco), ("immagine 0", "dopo il padding")),
            "griglia dispari": (con(spatial_shapes=dispari), ("immagine 0", "(3, 8)")),
            "pixel_values int64": (con(pixel_values=b["pixel_values"].long()), ("torch.int64",)),
            "spatial_shapes di un'immagine sola": (con(spatial_shapes=b["spatial_shapes"][:1]), ("spatial_shapes", "(2, 2)")),
        }
        sc = esempio_due(runs=[t1, t0])  # il collator lo rifiuta: tensori costruiti a mano, stessa lunghezza
        bs = {**b, "input_ids": torch.from_numpy(sc.input_ids.astype(np.int64))[None]}
        casi["serie di <|image_pad|> scambiate col totale giusto"] = (
            lambda: m(**bs), ("riga 0, immagine 0 della riga", f"{t1} token <|image_pad|>", f"attesi {t0}", "(4, 6)"))
        for nome, (fn, parti) in casi.items():
            msg = errore(fn, ValueError)
            check(f"forward rifiuta: {nome}", contiene(msg, *parti), msg)
        dopo = m(**b).hidden_states
        check("dopo gli errori il forward valido dà lo stesso risultato", torch.equal(dopo, rif)
              and m._image_features is None and not m._armed)
        norm = (b["pixel_values"].float() / 255.0 - modeling_mean()) / modeling_std()
        fl = m(**{**b, "pixel_values": norm}).hidden_states
        check("patch float già normalizzate (percorso tensoriale diretto) accettate e uguali alle uint8",
              torch.equal(fl, rif), float((fl - rif).abs().max()))
        # ordine: le feature dell'immagine k vanno nella k-esima serie di <|image_pad|>
        visto = {}
        emb, ve = m.language_model.get_input_embeddings(), m.language_model.model.value_embeds
        hs = [emb.register_forward_hook(lambda mod, a, o: visto.__setitem__("emb", o.detach().clone())),
              ve.register_forward_hook(lambda mod, a, o: visto.__setitem__("ve", o.detach().clone()))]
        m(**b)
        for h in hs:
            h.remove()
        feats = m.encode_images(b["pixel_values"], b["pixel_attention_mask"], b["spatial_shapes"])
        pos = (b["input_ids"][0] == IMAGE_PAD_ID).nonzero().flatten()
        got = visto["emb"][0, pos]
        check("due immagini di dimensioni diverse: feature della prima nella prima serie e della seconda nella seconda",
              torch.equal(got[:t0], feats[:t0]) and torch.equal(got[t0:], feats[t0:]) and len(pos) == t0 + t1,
              (t0, t1))
        # forward() senza hook: valori del decoder da solo
        ids = b["input_ids"]
        img = ids[0] == IMAGE_PAD_ID
        testo = ~img & (ids[0] != VISION_START_ID) & (ids[0] != VISION_END_ID)
        check("value embeddings nulli sui token immagine, uguali al decoder sugli altri; embedding del testo invariati",
              bool((visto["ve"][0, img] == 0).all()) and torch.equal(visto["ve"][0, ~img], ve.forward(ids)[0, ~img])
              and torch.equal(visto["emb"][0, testo], emb.forward(ids)[0, testo]), int(img.sum()))
        uno = tensori(PackedCollator(len(T.esempio(64, 96, 0, [3838, 374, 30], [18, 19])))(
            [[T.esempio(64, 96, 0, [3838, 374, 30], [18, 19])]]))
        f_sola = m.encode_images(uno["pixel_values"], uno["pixel_attention_mask"], uno["spatial_shapes"])
        check("feature della prima immagine uguali a quelle dell'immagine da sola", torch.allclose(feats[:t0], f_sola, atol=TOLLERANZA),
              float((feats[:t0] - f_sola).abs().max()))
    m.remove_hooks()


def modeling_mean():
    from limite_vl import modeling

    return modeling.PIXEL_MEAN


def modeling_std():
    from limite_vl import modeling

    return modeling.PIXEL_STD


# ---------------------------------------------------------------- ciclo di vita degli hook

def avido(m, b, n):
    """Greedy senza cache: forward completo a ogni passo con le stesse immagini (riga sola, senza padding, quindi
    senza attention_mask)."""
    ids = b["input_ids"]
    visivi = {k: b[k] for k in ("pixel_values", "pixel_attention_mask", "spatial_shapes")}
    logit = []
    for _ in range(n):
        out = m(input_ids=ids, use_cache=False, **visivi)
        logit.append(m.logits(out.hidden_states[:, -1]))
        ids = torch.cat([ids, logit[-1].argmax(-1, keepdim=True)], dim=1)
    return ids, logit


def test_hook():
    m = T.modello(perturba=True)
    m.train()
    m.vision.eval()
    ex, b = lotto_due_immagini()
    n_pad = int((b["input_ids"] == IMAGE_PAD_ID).sum())
    with torch.no_grad():
        m.reinjection_log.clear()
        rif = m(**b).hidden_states
        check("chiamata ordinaria: feature consumate, residui sommati dopo i blocchi 0 e 1 su tutti i token immagine",
              m._image_features is None and m._aux_residuals is None and not m._armed
              and m.reinjection_log == [(0, n_pad), (1, n_pad)], m.reinjection_log)
        testo = m(input_ids=b["input_ids"][:, :3]).hidden_states
        check("chiamata di solo testo: nessun residuo", testo.shape[1] == 3)

        # generazione greedy con cache (percorso scientifico) contro il forward completo; il decoder piccolo in float32
        # resta in modalità train, perché in eval il MUDD usa costanti bf16
        prompt = generation.left_pad([Example(ex.input_ids[:-3], ex.labels[:-3], ex.patches, ex.grids)])
        m.reinjection_log.clear()
        out = m.generate(prompt["input_ids"], attention_mask=prompt["attention_mask"], pixel_values=prompt["pixel_values"],
                         pixel_attention_mask=prompt["pixel_attention_mask"], spatial_shapes=prompt["spatial_shapes"],
                         max_new_tokens=4, min_new_tokens=4, do_sample=False, use_cache=True, pad_token_id=EOS_ID,
                         output_logits=True, return_dict_in_generate=True)
        log_gen = list(m.reinjection_log)
        gen = out.sequences
        piena, logit_pieni = avido(m, tensori(prompt), 4)
        dl = max(float((a.float() - b.float()).abs().max()) for a, b in zip(out.logits, logit_pieni))
        check("generate greedy con cache: stessi token e logit del forward completo, residui sommati solo al prefill",
              torch.equal(gen, piena) and dl <= TOLLERANZA and log_gen == [(0, n_pad), (1, n_pad)]
              and m._image_features is None, (gen[0, -4:].tolist(), f"max |Δ logit| {dl:.2e}", log_gen))

        # errore dentro il decoder: lo stato si pulisce e la chiamata valida successiva è uguale
        def esplodi(mod, a, o):
            raise RuntimeError("errore simulato nel blocco 5")
        h = m.language_model.model.layers[5].register_forward_hook(esplodi)
        msg = errore(lambda: m(**b), RuntimeError)
        h.remove()
        check("errore nel decoder durante una chiamata con immagini: propagato", contiene(msg, "errore simulato"), msg)
        dopo = m(**b).hidden_states
        check("dopo l'errore nel decoder la chiamata valida è uguale e lo stato è vuoto",
              torch.equal(dopo, rif) and m._image_features is None and m._aux_residuals is None and not m._armed)

        # hook degli embedding mai entrato: lo rileva il controllo dopo il decoder, non quello dei residui armati
        emb_hook = m._hooks[0]
        emb_hook.remove()
        msg = errore(lambda: m(**b), RuntimeError)
        check("hook degli embedding mai entrato: errore dopo il decoder (feature non inserite, residui mai armati)",
              contiene(msg, "feature delle immagini non inserite", "mai armati"), msg)
        check("dopo quell'errore lo stato è vuoto", m._image_features is None and m._aux_residuals is None and not m._armed)
        m._hooks[0] = m.language_model.get_input_embeddings().register_forward_hook(m._embed_hook)
        check("hook degli embedding registrato di nuovo: stesso risultato", torch.equal(m(**b).hidden_states, rif))

        # remove_hooks: immagini rifiutate, solo testo invariato
        m.remove_hooks()
        msg = errore(lambda: m(**b), RuntimeError)
        check("forward con immagini dopo remove_hooks: rifiutato (E47)", contiene(msg, "remove_hooks"), msg)
        msg = errore(lambda: m.generate(prompt["input_ids"], attention_mask=prompt["attention_mask"],
                                        pixel_values=prompt["pixel_values"],
                                        pixel_attention_mask=prompt["pixel_attention_mask"],
                                        spatial_shapes=prompt["spatial_shapes"], max_new_tokens=2, do_sample=False,
                                        pad_token_id=EOS_ID), RuntimeError)
        check("generate con immagini dopo remove_hooks: rifiutato", contiene(msg, "remove_hooks"), msg)
        check("solo testo dopo remove_hooks: uguale al decoder", torch.equal(
            m(input_ids=b["input_ids"][:, :3]).hidden_states, testo))


def test_decoder_condiviso():
    ex, b = lotto_due_immagini()
    s = int((b["input_ids"][0] == VISION_START_ID).nonzero()[0])

    def delimitatore(m):
        visto = {}
        h = m.language_model.get_input_embeddings().register_forward_hook(
            lambda mod, a, o: visto.__setitem__("emb", o.detach().clone()))
        out = m(**b).hidden_states
        h.remove()
        return out, visto["emb"][0, s]

    with torch.no_grad():
        A = T.modello(seme=2, perturba=True)
        A.train()
        A.vision.eval()
        rif_a, d_a = delimitatore(A)
        check("A da solo: delimitatore di inizio = riga di A", torch.equal(d_a, A.vision_token_embeds[0]))
        B = T.modello(seme=3, perturba=True)  # costruire B è possibile (confronto dei parametri)
        B.train()
        B.vision.eval()
        msg = errore(lambda: A(**b), RuntimeError)
        check("A e B attivi sullo stesso decoder: forward di A rifiutato (E48)", contiene(msg, "un altro modello VL", "remove_hooks()"), msg)
        msg = errore(lambda: B(**b), RuntimeError)
        check("A e B attivi: forward di B rifiutato", contiene(msg, "un altro modello VL", "remove_hooks()"), msg)
        msg = errore(lambda: A.generate(b["input_ids"], max_new_tokens=1, do_sample=False, pad_token_id=EOS_ID), RuntimeError)
        check("A e B attivi: generate di A rifiutato", contiene(msg, "un altro modello VL", "remove_hooks()"), msg)
        B.remove_hooks()
        out_a, d_a2 = delimitatore(A)
        check("tolti gli hook di B, A torna utilizzabile con i suoi delimitatori e lo stesso risultato",
              torch.equal(out_a, rif_a) and torch.equal(d_a2, A.vision_token_embeds[0]))
        # riuso sequenziale dei confronti architetturali: A -> remove_hooks -> B
        A.remove_hooks()
        C = T.modello(seme=3, perturba=True)
        C.train()
        C.vision.eval()
        out_c, d_c = delimitatore(C)
        check("riuso A -> remove_hooks -> C sullo stesso decoder: C usa i suoi delimitatori",
              torch.equal(d_c, C.vision_token_embeds[0]) and not torch.equal(d_c, A.vision_token_embeds[0]))
        check("C diverso da A (adapter diverso)", not torch.allclose(out_c, rif_a))
        msg = errore(lambda: A(**b), RuntimeError)
        check("A dopo remove_hooks, con C attivo: rifiutato", msg is not None, msg)
        C.remove_hooks()


# ---------------------------------------------------------------- processore con un tokenizer vero

def tokenizer_path() -> str | None:
    path = os.environ.get("LIMITE_TOKENIZER") or (str(VIOLETTO) if VIOLETTO.is_dir() else None)
    return path


def test_processore():
    path = tokenizer_path()
    if path is None:
        check("processore: tokenizer disponibile (LIMITE_TOKENIZER o snapshot di Violetto)", False, "nessun tokenizer")
        return
    proc = processing.LimiteVLProcessor.from_pretrained(path)
    imgs = [immagine(64, 96, 0), immagine(128, 160, 1)]
    pg = [image_to_patches(i, proc.max_patches, proc.patch_order) for i in imgs]
    user = [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": "Q?"}]}]
    train = user + [{"role": "assistant", "content": "A"}]
    for nome, msgs, kw, unisci in (("training", train, {}, lambda e: PackedCollator(len(e))([[e]])),
                                    ("generazione", user, {"add_generation_prompt": True}, lambda e: generation.left_pad([e]))):
        e_pil, e_pg = proc.encode(msgs, imgs, **kw), proc.encode(msgs, pg, **kw)
        stessi = (np.array_equal(e_pil.input_ids, e_pg.input_ids) and np.array_equal(e_pil.labels, e_pg.labels)
                  and e_pil.grids == e_pg.grids and all(np.array_equal(x, y) for x, y in zip(e_pil.patches, e_pg.patches)))
        b_pil, b_pg = unisci(e_pil), unisci(e_pg)
        check(f"{nome}: PIL e patch valide danno gli stessi ID, patch e griglie, anche nel lotto",
              stessi and set(b_pil) == set(b_pg) and all(torch.equal(b_pil[k], b_pg[k]) for k in b_pil), e_pil.grids)
    p, g = image_to_patches(imgs[0], exact_patches(64, 96), proc.patch_order)  # griglia (4, 6)
    for nome, img, parti in (("28 patch per una griglia 4x6", (np.concatenate([p, p[:4]]), g),
                              ("immagine 0", "(28, 768)", "(24, 768)", "(4, 6)")),
                             ("patch float", ((p.astype(np.float32) / 255 - 0.5) / 0.5, g), ("immagine 0", "float32")),
                             ("griglia dispari", (p, (3, 8)), ("immagine 0", "(3, 8)")),
                             ("tupla di tre", (p, g, 0), ("immagine 0", "coppia"))):
        msg = errore(lambda img=img: proc.encode(train, [img, pg[1]]), ValueError)
        check(f"encode rifiuta: {nome}", contiene(msg, *parti), msg)


if __name__ == "__main__":
    for name, fn in (("contratto sulla CPU", test_contratto_cpu), ("collator e left_pad", test_collator_e_left_pad),
                     ("tensori diretti al modello", test_tensori_modello), ("hook", test_hook),
                     ("decoder condiviso", test_decoder_condiviso)):
        print(f"--- {name}")
        fn()
    if os.environ.get("LIMITE_TEST_ASSET") == "1":
        test_processore()
    print(f"\n{'FALLITI: ' + ', '.join(FAILS) if FAILS else 'tutti i controlli superati'}")
    sys.exit(1 if FAILS else 0)
