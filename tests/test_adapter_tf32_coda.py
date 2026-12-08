#!/usr/bin/env python3
"""Test CPU di tre correzioni dopo la revisione al commit 0512c18, con un Violetto piccolo vero (codice vendorizzato,
float32, modalità train) e un SigLIP2 piccolo vero di 27 blocchi, nella configurazione di C3 (principale 24, rami 8 e
16 reiniettati dopo i blocchi 0 e 1, RMS, norm dei rami dopo il 2x2, LayerNorm affine):
- load_adapter rifiuta projector_input_norm e image_value_embeds diversi da quelli del modello, anche coi campi assenti
  (valori storici "none" e "zero") e con check_block=False, senza toccare i pesi; accetta i campi uguali;
- load_adapter_state controlla nomi e forme di tutti i tensori prima di copiarne uno: delimitatori (1, d) e (3, d) al
  posto di (2, d), e una matrice di un ramo trasposta, rifiutati da load_adapter e da load_adapter_state con l'adapter
  invariato tensore per tensore; un adapter valido si ricarica uguale dal normale punto d'ingresso (load_adapter, che
  from_pretrained chiama con adapter_dir), con le stesse feature;
- vision_precision accende o spegne TF32 solo nel forward dell'encoder: proiettori principale e ramo coi flag del
  chiamante; flag ripristinati dopo un'eccezione nell'encoder;
- PackedCollator: nelle righe con un solo esempio le posizioni proseguono nella coda, fra esempi impacchettati e nella
  loro coda ripartono; con un esempio per riga create_causal_mask e create_sliding_window_causal_mask non costruiscono
  maschere (con la coda storica sì), le perdite dei token supervisionati restano entro 1e-5, e la maschera a blocchi
  isola due esempi impacchettati (perdite uguali a quelle da soli entro 1e-5; con le posizioni continue
  cambiano oltre 1e-4);
- PackedCollator con coda="storica" (scheda §27.4): coda che riparte da 0 anche con un solo esempio, posizioni uguali
  alla coda del collator fino al 0512c18 e maschere dense come quella; righe impacchettate uguali alla nuova; una coda
  sconosciuta rifiutata.
Importa torch e transformers: sul portatile o in un job CPU."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from limite_vl import limite_code, modeling  # noqa: E402
from limite_vl.collator import CODA_NUOVA, CODA_STORICA, CODE, PackedCollator  # noqa: E402
from limite_vl.processing import (EOS_ID, IGNORE, IMAGE_PAD_ID, VISION_END_ID, VISION_START_ID, Example,  # noqa: E402
                                  exact_patches, image_to_patches, image_tokens)

FAILS: list[str] = []
TOLLERANZA_CE = 1e-5  # float32 su CPU: kernel SDPA con maschera contro causale implicita
C3_AUX = [{"blocco_vit": 8, "inserimento": 0}, {"blocco_vit": 16, "inserimento": 1}]
BASE: dict = {}


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


def raises(fn, exc=Exception):
    try:
        fn()
    except exc:  # noqa: BLE001
        return True
    return False


def violetto_piccolo():
    ml = limite_code.load()
    from limite_modeling.configuration_limite import LimiteConfig

    n = 48
    cfg = LimiteConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=n, num_attention_heads=2,
                       num_key_value_heads=1, head_dim=32, global_layers=list(range(3, n, 4)),
                       ve_layers=list(range(1, n, 3)), ve_dim=32, ve_stored_heads=1, xsa=True, xsa_layers=list(range(n)),
                       mudd=True, mudd_at=[24, 47], mudd_taps=3, mudd_inter=8,
                       mudd_tap_idx={"24": [0, 12, 24], "47": [0, 23, 47]}, mudd_mlp=True, mudd_r_site="resid",
                       attn_gate_channels=16, sliding_window=1024)
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    lm = ml.LimiteForCausalLM(cfg)
    with torch.no_grad():  # MUDD, gate e xSA lontani dai valori iniziali: senza, l'attenzione non porta informazione
        for name, p in lm.named_parameters():  # fra i token e il controllo negativo non distingue nulla
            if p.dtype == torch.float32 and ("mudd" in name or "gate" in name or "xsa" in name):
                p.normal_(0, 0.2)
        lm.model.mudd.bias.add_(0.4)
        lm.model.mudd.bias_mlp.add_(0.4)
    return lm.float().train()


def siglip_piccolo():
    from transformers import Siglip2VisionConfig, Siglip2VisionModel

    vcfg = Siglip2VisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=27, num_attention_heads=4,
                               num_patches=256, patch_size=16, vision_use_head=False)
    vcfg._attn_implementation = "sdpa"
    torch.manual_seed(1)
    return Siglip2VisionModel(vcfg).eval()


def componenti():
    if not BASE:
        BASE["lm"], BASE["vision"] = violetto_piccolo(), siglip_piccolo()
    return BASE["lm"], BASE["vision"]


def modello(seme=2, perturba=False, **over):
    """C3 piccolo; over cambia la config (per esempio senza rami, norm o value embeddings diversi)."""
    lm, vision = componenti()
    kw = dict(decoder_path="-", vision_path="-", projector_hidden=48, projector_input_norm="layernorm-affine",
              vision_precision="fp32", vision_feature_block=24, vision_aux=C3_AUX, aux_hidden=40,
              aux_reinjection="rms", aux_norm_order="post-shuffle")
    kw.update(over)
    torch.manual_seed(seme)
    m = modeling.LimiteVLForConditionalGeneration(modeling.VLConfig(**kw), lm, vision)
    if perturba:  # ogni tensore dell'adapter diverso dai valori di costruzione
        g = torch.Generator().manual_seed(seme + 100)
        with torch.no_grad():
            for t in m.adapter_state_dict().values():
                t.add_(0.05 * torch.randn(t.shape, generator=g))
    return m


def adapter(m) -> dict:
    return {k: v.detach().clone() for k, v in m.adapter_state_dict().items()}


def uguali(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def esempio(h, w, seme, testo, risposta) -> Example:
    rng = np.random.default_rng(seme)
    from PIL import Image

    img = Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8), "RGB")
    p, g = image_to_patches(img, exact_patches(h, w), "rows")
    prompt = [151644, 872, 198, VISION_START_ID] + [IMAGE_PAD_ID] * image_tokens(g) + [VISION_END_ID] + testo \
        + [151645, 198, 151644, 77091, 198, 151665, 151666]
    ids = prompt + risposta + [EOS_ID]
    labels = [IGNORE] * len(prompt) + risposta + [EOS_ID]
    return Example(np.asarray(ids, np.int32), np.asarray(labels, np.int32), [p], [g])


def lotto_immagini():
    a, b = esempio(64, 96, 0, [3838, 374, 30], [18, 19]), esempio(128, 160, 1, [3838, 374, 11, 30], [20, 21, 22, 23])
    return {k: v for k, v in PackedCollator(max(len(a), len(b)))([[a], [b]]).items() if torch.is_tensor(v)}


# ---------------------------------------------------------------- adapter

def test_controlli_config(tmp: Path):
    casi = [("projector_input_norm", "none", "layernorm"), ("projector_input_norm", "layernorm", "none"),
            ("image_value_embeds", "zero", "token"), ("image_value_embeds", "token", "zero")]
    for campo, salvato, modello_val in casi:
        src = modello(vision_aux=None, aux_reinjection="diretta", **{"projector_input_norm": "layernorm", campo: salvato})
        d = tmp / f"{campo}-{salvato}"
        src.save_adapter(str(d))
        src.remove_hooks()
        dst = modello(seme=5, vision_aux=None, aux_reinjection="diretta",
                      **{"projector_input_norm": "layernorm", campo: modello_val})
        prima = adapter(dst)
        rif = raises(lambda: dst.load_adapter(str(d)), ValueError)
        rif_esenzione = raises(lambda: dst.load_adapter(str(d), check_block=False), ValueError)
        check(f"adapter {campo}={salvato!r} in un modello {modello_val!r}: rifiutato, anche con check_block=False, "
              "pesi invariati", rif and rif_esenzione and uguali(prima, adapter(dst)))
        dst.remove_hooks()
    # campi assenti: valori storici (ultimo blocco, come un adapter senza vl_config.json)
    src = modello(vision_aux=None, aux_reinjection="diretta", projector_input_norm="none", vision_feature_block=None)
    storico = tmp / "senza-campi"
    src.save_adapter(str(storico))
    cfg = json.loads((storico / modeling.ADAPTER_CONFIG).read_text())
    cfg.pop("projector_input_norm")
    cfg.pop("image_value_embeds")
    (storico / modeling.ADAPTER_CONFIG).write_text(json.dumps(cfg))
    nudo = tmp / "senza-vl-config"
    nudo.mkdir()
    shutil.copy(storico / modeling.ADAPTER_WEIGHTS, nudo / modeling.ADAPTER_WEIGHTS)
    attesi = adapter(src)
    src.remove_hooks()
    for d in (storico, nudo):
        ok = modello(seme=5, vision_aux=None, aux_reinjection="diretta", projector_input_norm="none",
                     vision_feature_block=None)
        ok.load_adapter(str(d))
        check(f"{d.name}: campi assenti = \"none\" e \"zero\", accettato da un modello uguale", uguali(adapter(ok), attesi))
        ok.remove_hooks()
        for over in ({"projector_input_norm": "layernorm"}, {"projector_input_norm": "none", "image_value_embeds": "token"}):
            no = modello(seme=5, vision_aux=None, aux_reinjection="diretta", vision_feature_block=None, **over)
            prima = adapter(no)
            check(f"{d.name}: rifiutato da un modello con {over}, pesi invariati",
                  raises(lambda: no.load_adapter(str(d)), ValueError) and uguali(prima, adapter(no)))
            no.remove_hooks()


def test_forme(tmp: Path):
    from safetensors.torch import load_file, save_file

    src = modello(perturba=True)
    valido = tmp / "valido"
    src.save_adapter(str(valido))
    batch = lotto_immagini()
    with torch.no_grad():
        f_src, r_src = src.encode_visual(batch["pixel_values"], batch["pixel_attention_mask"], batch["spatial_shapes"])
    attesi = adapter(src)
    src.remove_hooks()
    stato = load_file(str(valido / modeling.ADAPTER_WEIGHTS))
    d = stato["vision_token_embeds"].shape[1]
    check("adapter di C3: delimitatori di forma (2, d)", tuple(stato["vision_token_embeds"].shape) == (2, d))
    varianti = {"delimitatori (1, d)": {**stato, "vision_token_embeds": stato["vision_token_embeds"][:1].clone()},
                "delimitatori (3, d)": {**stato, "vision_token_embeds": torch.cat([stato["vision_token_embeds"],
                                                                                  stato["vision_token_embeds"][:1]])},
                "ramo 16, fc2 trasposta": {**stato, "aux_projectors.16.fc2.weight":
                                           stato["aux_projectors.16.fc2.weight"].t().contiguous()}}
    for nome, st in varianti.items():
        cartella = tmp / nome.replace(" ", "-").replace(",", "")
        cartella.mkdir()
        save_file(st, str(cartella / modeling.ADAPTER_WEIGHTS))
        shutil.copy(valido / modeling.ADAPTER_CONFIG, cartella / modeling.ADAPTER_CONFIG)
        dst = modello(seme=7, perturba=True)
        prima = adapter(dst)
        da_cartella = raises(lambda: dst.load_adapter(str(cartella)), ValueError)
        da_stato = raises(lambda: dst.load_adapter_state(st, nome), ValueError)
        check(f"{nome}: rifiutato da load_adapter e da load_adapter_state, ogni tensore invariato",
              da_cartella and da_stato and uguali(prima, adapter(dst)))
        dst.remove_hooks()
    dst = modello(seme=7, perturba=True)
    check("adapter valido: pesi di partenza diversi", not uguali(adapter(dst), attesi))
    dst.load_adapter(str(valido))
    with torch.no_grad():
        f_dst, r_dst = dst.encode_visual(batch["pixel_values"], batch["pixel_attention_mask"], batch["spatial_shapes"])
    check("adapter valido da load_adapter: tensori uguali e stesse feature e residui",
          uguali(adapter(dst), attesi) and torch.equal(f_src, f_dst) and r_src.keys() == r_dst.keys()
          and all(torch.equal(r_src[k], r_dst[k]) for k in r_src))
    dst.remove_hooks()


# ---------------------------------------------------------------- TF32

def test_tf32():
    batch = lotto_immagini()
    stato = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)

    def flags():
        return (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)

    def imposta(v):
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = v

    try:
        for precisione, chiamante, encoder_atteso in (("tf32", (False, False), (True, True)),
                                                     ("fp32", (True, True), (False, False)),
                                                     ("tf32", (True, False), (True, True))):
            m = modello(vision_precision=precisione)
            visti: dict = {}

            def spia(nome):
                def hook(mod, a):  # None: l'ingresso non cambia
                    visti.setdefault(nome, flags())
                return hook
            hooks = [m.vision.encoder.layers[0].register_forward_pre_hook(spia("encoder")),
                     m.vision.encoder.layers[24].register_forward_pre_hook(spia("encoder_24")),
                     m.projector.fc1.register_forward_pre_hook(spia("principale")),
                     m.aux_projectors["8"].fc1.register_forward_pre_hook(spia("ramo_8"))]
            imposta(chiamante)
            with torch.no_grad():
                m.encode_visual(batch["pixel_values"], batch["pixel_attention_mask"], batch["spatial_shapes"])
            dopo = flags()
            for h in hooks:
                h.remove()
            check(f"TF32 con vision_precision={precisione!r} e chiamante {chiamante}: encoder {encoder_atteso}, "
                  "proiettori e dopo come il chiamante",
                  visti.get("encoder") == visti.get("encoder_24") == encoder_atteso
                  and visti.get("principale") == visti.get("ramo_8") == chiamante and dopo == chiamante, visti)

            def esplode(mod, a):
                raise RuntimeError("guasto simulato nell'encoder")
            h = m.vision.encoder.layers[3].register_forward_pre_hook(esplode)
            imposta(chiamante)
            errore = raises(lambda: m.encode_visual(batch["pixel_values"], batch["pixel_attention_mask"],
                                                     batch["spatial_shapes"]), RuntimeError)
            h.remove()
            check(f"TF32 ({precisione!r}, chiamante {chiamante}): eccezione nell'encoder, flag del chiamante ripristinati",
                  errore and flags() == chiamante, flags())
            m.remove_hooks()
    finally:
        imposta(stato)


# ---------------------------------------------------------------- coda del collator

def test_posizioni():
    a, b, c = (esempio(32, 32, s, [3838] * k, [18] * r) for s, k, r in ((0, 60, 30), (1, 20, 20), (2, 10, 10)))
    n_a, n_b, n_c = len(a), len(b), len(c)
    L = 256
    pos = PackedCollator(L)([[a, b], [c], []])["position_ids"]
    check("posizioni: due esempi impacchettati ripartono a ogni esempio e nella coda",
          pos[0, :n_a].tolist() == list(range(n_a)) and pos[0, n_a:n_a + n_b].tolist() == list(range(n_b))
          and pos[0, n_a + n_b:].tolist() == list(range(L - n_a - n_b)))
    check("posizioni: un solo esempio, la coda prosegue senza reset", pos[1].tolist() == list(range(L)))
    check("posizioni: riga vuota continua da 0", pos[2].tolist() == list(range(L)))
    check("coda: default nuova, valori ammessi nuova e storica",
          PackedCollator(L).coda == CODA_NUOVA and CODE == ("nuova", "storica"))
    st = PackedCollator(L, coda=CODA_STORICA)([[a, b], [c], []])["position_ids"]
    check("coda storica: con un solo esempio la coda riparte da 0",
          st[1].tolist() == list(range(n_c)) + list(range(L - n_c)), st[1, n_c - 2:n_c + 3].tolist())
    check("coda storica: righe impacchettate e riga vuota uguali alla nuova",
          torch.equal(st[0], pos[0]) and torch.equal(st[2], pos[2]))
    try:
        PackedCollator(L, coda="Nuova")
        ok, msg = False, "nessun errore"
    except ValueError as e:
        ok, msg = "nuova" in str(e) and "storica" in str(e), str(e)
    check("coda sconosciuta: ValueError con le code ammesse", ok, msg)


def perdite(m, batch):
    out = m(**batch)
    logits = m.logits(out.hidden_states[:, :-1]).float()
    y = batch["labels"][:, 1:]
    return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=IGNORE,
                                             reduction="none").reshape(y.shape)


def test_maschere_e_perdite():
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

    m = modello(perturba=True)
    m.train()
    m.vision.eval()
    cfg = m.language_model.config
    esempi = [esempio(64, 96, 0, [3838, 374, 30], [18, 19]), esempio(128, 160, 1, [3838, 374, 11, 30] * 3, [20, 21, 22]),
              esempio(32, 64, 2, [3838], [24])]
    L = max(len(e) for e in esempi)
    nuovo = PackedCollator(L)([[e] for e in esempi])
    storico = dict(nuovo)
    storico["position_ids"] = nuovo["position_ids"].clone()
    for r, e in enumerate(esempi):  # coda come documento a sé (collator fino a 0512c18)
        storico["position_ids"][r, len(e):] = torch.arange(L - len(e))
    opzione = PackedCollator(L, coda=CODA_STORICA)([[e] for e in esempi])
    check("coda storica: stessi tensori della coda del collator fino a 0512c18",
          set(opzione) == set(storico) and all(torch.equal(opzione[k], storico[k]) for k in storico))

    def maschere(pos):
        emb = torch.zeros(*pos.shape, cfg.hidden_size)
        kw = dict(config=cfg, inputs_embeds=emb, attention_mask=None, past_key_values=None, position_ids=pos)
        return create_causal_mask(**kw), create_sliding_window_causal_mask(**kw)

    mn, ms = maschere(nuovo["position_ids"])
    on, os_ = maschere(storico["position_ids"])
    check("un esempio per riga: nessuna maschera (causale implicita) per i layer globali e a finestra",
          mn is None and ms is None, (type(mn).__name__, type(ms).__name__))
    check("un esempio per riga, coda storica: maschere dense B x 1 x T x T",
          torch.is_tensor(on) and torch.is_tensor(os_) and tuple(on.shape) == (len(esempi), 1, L, L))
    with torch.no_grad():
        ce_n, ce_s = perdite(m, {k: v for k, v in nuovo.items() if torch.is_tensor(v)}), \
            perdite(m, {k: v for k, v in storico.items() if torch.is_tensor(v)})
    sel = nuovo["labels"][:, 1:] != IGNORE
    d = float((ce_n[sel] - ce_s[sel]).abs().max())
    check(f"un esempio per riga: perdite dei token supervisionati uguali entro {TOLLERANZA_CE}", d <= TOLLERANZA_CE, f"{d:.2e}")

    # due esempi impacchettati: isolati come da soli
    a, b = esempi[0], esempi[1]
    riga = PackedCollator(len(a) + len(b) + 7)([[a, b]])
    mp, _ = maschere(riga["position_ids"])
    qa, qb = len(a) - 1, len(a) + len(b) - 1
    vede = mp if mp is None or mp.dtype == torch.bool else mp == 0  # booleana (True = vede) o additiva
    check("riga impacchettata: maschera a blocchi, l'ultimo token di B non vede A e vede B",
          torch.is_tensor(mp) and not bool(vede[0, 0, qb, :len(a)].any()) and bool(vede[0, 0, qb, len(a):qb + 1].all())
          and bool(vede[0, 0, qa, :qa + 1].all()), None if mp is None else str(mp.dtype))
    with torch.no_grad():
        ce_p = perdite(m, {k: v for k, v in riga.items() if torch.is_tensor(v)})
        soli = [perdite(m, {k: v for k, v in PackedCollator(len(e))([[e]]).items() if torch.is_tensor(v)}) for e in (a, b)]
        continua = {k: v for k, v in riga.items() if torch.is_tensor(v)}
        continua["position_ids"] = torch.arange(riga["input_ids"].shape[1]).unsqueeze(0)
        ce_c = perdite(m, continua)
    y = riga["labels"][0, 1:] != IGNORE
    ia = y.clone()
    ia[len(a) - 1:] = False
    ib = y.clone()
    ib[:len(a)] = False
    ib[len(a) + len(b) - 1:] = False
    da = float((ce_p[0][ia] - soli[0][0][PackedCollator(len(a))([[a]])["labels"][0, 1:] != IGNORE]).abs().max())
    db = float((ce_p[0][ib] - soli[1][0][PackedCollator(len(b))([[b]])["labels"][0, 1:] != IGNORE]).abs().max())
    dc = float((ce_c[0][ib] - soli[1][0][PackedCollator(len(b))([[b]])["labels"][0, 1:] != IGNORE]).abs().max())
    check(f"riga impacchettata: perdite di A e B uguali a quelle da soli entro {TOLLERANZA_CE}",
          da <= TOLLERANZA_CE and db <= TOLLERANZA_CE, f"A {da:.2e}, B {db:.2e}")
    check(f"controllo negativo: con le posizioni continue B vede A e la perdita cambia (oltre {10 * TOLLERANZA_CE})",
          dc > 10 * TOLLERANZA_CE, f"{dc:.2e}")
    m.remove_hooks()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        for name, fn in (("controlli di vl_config", lambda: test_controlli_config(tmp / "config")),
                         ("forme dei tensori", lambda: test_forme(tmp / "forme")), ("TF32", test_tf32),
                         ("posizioni", test_posizioni), ("maschere e perdite", test_maschere_e_perdite)):
            print(f"--- {name}")
            (tmp / "config").mkdir(exist_ok=True)
            (tmp / "forme").mkdir(exist_ok=True)
            fn()
    print(f"\n{'FALLITI: ' + ', '.join(FAILS) if FAILS else 'tutti i controlli superati'}")
    sys.exit(1 if FAILS else 0)
