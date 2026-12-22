#!/usr/bin/env python3
"""Test CPU della selezione del blocco SigLIP2 con encoder Transformers ridotto e decoder finto.
Confronta i percorsi train ed eval con gli stati dell'encoder completo. Verifica anche le configurazioni
del modello e del trainer, i delimitatori iniziali e la compatibilità degli adapter salvati."""
from __future__ import annotations

import copy
import json
import math
import shutil
import sys
import tempfile
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import fixture_vl as FV  # noqa: E402
import pilota1_addestramento as trainer  # noqa: E402
import pilota1_encoder_cpu as cpu_job  # noqa: E402
import test_f1_ottimizzatore as tfo  # noqa: E402
from test_pilota1_addestramento import StubLM  # noqa: E402
from limite_vl import inizializzazione, modeling, processing, provenance  # noqa: E402
from limite_vl.processing import EOS_ID, IGNORE, IMAGE_PAD_ID, VISION_END_ID, VISION_START_ID, Example  # noqa: E402

FAILS: list[str] = []
BLOCCHI_FINTI = 4


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


def encoder_piccolo():
    from transformers import Siglip2VisionConfig, Siglip2VisionModel

    torch.manual_seed(0)
    cfg = Siglip2VisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=BLOCCHI_FINTI, num_attention_heads=4,
                              num_patches=256, patch_size=16, vision_use_head=False)
    cfg._attn_implementation = "sdpa"
    return Siglip2VisionModel(cfg).eval()


BASE = {}


def componenti():
    if not BASE:
        BASE["vision"] = encoder_piccolo()
        torch.manual_seed(1)
        BASE["lm"] = StubLM()
    return copy.deepcopy(BASE["vision"]), copy.deepcopy(BASE["lm"])


def vl(block):
    v, m = componenti()
    cfg = modeling.VLConfig(decoder_path="-", vision_path="-", projector_hidden=32, projector_input_norm="layernorm",
                            vision_precision="fp32", vision_feature_block=block)
    torch.manual_seed(2)
    return modeling.LimiteVLForConditionalGeneration(cfg, m, v)


def lotto():
    rng = np.random.RandomState(0)
    examples = []
    for h, w, answer in ((96, 64, [7, 8, 9]), (64, 128, [10, 11])):
        image = Image.fromarray(rng.randint(0, 256, (h, w, 3), dtype=np.uint8))
        patches, grid = processing.image_to_patches(image, processing.exact_patches(h, w), "rows")
        prompt = [151644, 872, 198, VISION_START_ID] + [IMAGE_PAD_ID] * processing.image_tokens(grid)
        prompt += [VISION_END_ID, 3838, 374, 30, 151645, 198, 151644, 77091, 198, 151665, 151666]
        ids = np.asarray(prompt + answer + [EOS_ID], np.int32)
        labels = np.asarray([IGNORE] * len(prompt) + answer + [EOS_ID], np.int32)
        examples.append(Example(ids, labels, [patches], [grid]))
    batch = trainer.collate(examples)
    return {k: v for k, v in batch.items() if torch.is_tensor(v)}


def pesi_iniziali(tmp: Path) -> tuple[Path, torch.Tensor]:
    """Adapter comune coi delimitatori estratti a caso, salvato da un modello col blocco nullo."""
    m = vl(None)
    rows = m.language_model.get_input_embeddings().weight.detach()[[VISION_START_ID, VISION_END_ID]].float()
    d, _ = inizializzazione.delimitatori_casuali(rows)
    with torch.no_grad():
        m.vision_token_embeds.copy_(d)
        m.projector.fc1.weight.mul_(3.0)  # pesi diversi da quelli di costruzione, per vedere che si caricano
    out = tmp / "iniziale"
    m.save_adapter(str(out))
    return out, d


# ---------------------------------------------------------------- modello

def test_config_modello():
    check("VLConfig: vision_feature_block None di default", modeling.VLConfig("-", "-").vision_feature_block is None)
    bad = [BLOCCHI_FINTI, -1, True, "2", 2.0]
    check("modello: blocco fuori dall'encoder, booleano, testo o reale rifiutato",
          all(FV.raises(lambda b=b: vl(b), ValueError) for b in bad))
    for model_type in ("kanana2_vision_encoder", "siglip2_vision_model"):
        cfg = modeling.VLConfig("-", "-", projector_hidden=32, vision_feature_block=0)
        check(f"modello: vision_feature_block rifiutato con un encoder senza encoder.layers ({model_type})",
              FV.raises(lambda c=cfg, t=model_type: modeling.LimiteVLForConditionalGeneration(
                  c, StubLM(), cpu_job.IdVision(t, "pixel")), ValueError))
    ok = modeling.LimiteVLForConditionalGeneration(modeling.VLConfig("-", "-", projector_hidden=32), StubLM(),
                                                   cpu_job.IdVision("kanana2_vision_encoder", "pixel"))
    check("modello: encoder finti senza blocco invariati", ok.vision_blocks is None and ok.feature_block() is None)


@torch.no_grad()
def test_percorso_e_blocco(tmp: Path):
    ini, delim = pesi_iniziali(tmp)
    ultimo, k = BLOCCHI_FINTI - 1, 1
    a, esplicito, b = vl(None), vl(ultimo), vl(k)
    modelli = (a, esplicito, b)
    check("modello: blocchi contati e ultimo indice equivalente a None",
          a.vision_blocks == BLOCCHI_FINTI and [m.feature_block() for m in modelli] == [None, None, k])
    for m in modelli:
        m.load_adapter(str(ini), check_block=False)
        m.set_trainable("f1")
    check("stesso adapter iniziale e delimitatori estratti", FV.uguali(a.vision_token_embeds, delim)
          and all(FV.stessi_tensori(a.adapter_state_dict(), m.adapter_state_dict()) for m in (esplicito, b)))
    impronta = trainer.impronta(a.vision)
    batch = lotto()
    ids, griglie = batch["input_ids"], batch["spatial_shapes"]
    img = ids == IMAGE_PAD_ID
    start, end = ids == VISION_START_ID, ids == VISION_END_ID
    mask = batch["pixel_attention_mask"]
    valide = torch.arange(mask.shape[1]) < griglie.prod(1, keepdim=True)
    check("due griglie rettangolari in ordine di lunghezza, maschere con padding a destra",
          griglie.tolist() == [[6, 4], [4, 8]] and FV.uguali(mask, valide.int()))
    check("un token per ogni gruppo 2×2 e un delimitatore per lato in ogni riga",
          FV.uguali(img.sum(1), (griglie // 2).prod(1)) and (start.sum(1) == 1).all() and (end.sum(1) == 1).all())

    # Un solo gruppo. SigLIP2 resta in eval anche nel training del proiettore.
    ingressi = dict(pixel_values=(batch["pixel_values"].float() / 255.0 - 0.5) / 0.5,
                    pixel_attention_mask=mask, spatial_shapes=griglie)
    ref = FV.encoder_intero(a.vision, ingressi)
    hs = ref.hidden_states
    norm = a.vision.post_layernorm
    check("SigLIP2 completo: uno stato iniziale e uno per blocco, ultimo normalizzato",
          len(hs) == BLOCCHI_FINTI + 1 and FV.uguali(norm(hs[-1]), ref.last_hidden_state))
    attesi = {ultimo: ref.last_hidden_state, k: norm(hs[k + 1])}

    def verifica(m, modo, blocco):
        FV.imposta_modo(m, modo)
        caso = f"{modo}, blocco {m.config.vision_feature_block}"
        layers = m.vision.encoder.layers
        eseguiti, visti, proiezioni, embeddings = [], [], [], []

        def registra(i, modulo, args, out):
            eseguiti.append(i)
            if i == blocco:
                check(f"{caso}: uscita grezza del blocco", FV.uguali(out[0] if isinstance(out, tuple) else out, hs[i + 1]))

        with ExitStack() as hooks:
            hooks.enter_context(m.vision.register_forward_pre_hook(lambda _, a, kw: visti.append(kw), with_kwargs=True))
            for i, layer in enumerate(layers):
                hooks.enter_context(layer.register_forward_hook(partial(registra, i)))
            hooks.enter_context(m.projector.register_forward_hook(lambda _, a, o: proiezioni.append((*a, o))))
            embed = m.language_model.get_input_embeddings()
            hooks.enter_context(embed.register_forward_hook(lambda _, a, o: embeddings.append(o)))
            out = m(**batch)
        check(f"{caso}: solo i blocchi richiesti, encoder ripristinato",
              eseguiti == list(range(blocco + 1)) and m.vision.encoder.layers is layers and len(layers) == BLOCCHI_FINTI)
        (x, forme, feature), = proiezioni
        emb, = embeddings
        check(f"{caso}: stessi pixel, maschere e griglie",
              len(visti) == 1 and FV.stessi_tensori(visti[0], ingressi) and FV.uguali(forme, griglie))
        check(f"{caso}: al proiettore lo stato normalizzato del livello scelto",
              FV.uguali(x, attesi[blocco]) and not FV.uguali(x, attesi[ultimo if blocco == k else k]))
        check(f"{caso}: feature in ordine nelle posizioni immagine", FV.uguali(emb[img], feature.to(emb.dtype)))
        righe = torch.stack((emb[start], emb[end]), dim=1)
        attese = delim.to(emb.dtype).expand_as(righe)
        check(f"{caso}: delimitatori iniziali, scambio rilevato",
              FV.uguali(righe, attese) and not FV.uguali(righe, attese.flip(1)))
        return {"feature": feature, "emb": emb, "stati": out.hidden_states, "loss": out.loss}

    for modo in ("train", "eval"):
        base = verifica(a, modo, ultimo)
        check(f"{modo}: ultimo esplicito identico a None fino alla loss",
              FV.stessi_tensori(base, verifica(esplicito, modo, ultimo)))
        intermedio = verifica(b, modo, k)
        diversi = (base["emb"] != intermedio["emb"]).any(-1)
        check(f"{modo}: cambiano le feature e solo gli embedding immagine",
              not FV.uguali(base["feature"], intermedio["feature"]) and FV.uguali(diversi, img))

    def interrompi(module, args):
        raise InterruptedError

    layers = b.vision.encoder.layers
    originali = list(layers)
    with layers[0].register_forward_pre_hook(interrompi):
        stopped = FV.raises(lambda: b.encode_images(batch["pixel_values"], mask, griglie), InterruptedError)
    check("encoder intero anche dopo un forward interrotto",
          stopped and b.vision.encoder.layers is layers and list(layers) == originali)
    check("pesi degli encoder congelati e invariati", all(trainer.impronta(m.vision) == impronta for m in modelli)
          and all(not p.requires_grad for m in modelli for p in m.vision.parameters()))


def test_ricarica(tmp: Path):
    a, a_last, b = vl(None), vl(BLOCCHI_FINTI - 1), vl(1)
    dirs = {}
    for name, m in (("a", a), ("a_last", a_last), ("b", b)):
        dirs[name] = tmp / name
        m.save_adapter(str(dirs[name]))
    saved = {n: json.loads((d / modeling.ADAPTER_CONFIG).read_text())["vision_feature_block"] for n, d in dirs.items()}
    check("ricarica: vl_config.json registra il blocco", saved == {"a": None, "a_last": BLOCCHI_FINTI - 1, "b": 1}, saved)
    legacy = tmp / "storico"
    shutil.copytree(dirs["a"], legacy)
    vl_old = json.loads((legacy / modeling.ADAPTER_CONFIG).read_text())
    vl_old.pop("vision_feature_block")
    (legacy / modeling.ADAPTER_CONFIG).write_text(json.dumps(vl_old))
    bare = tmp / "senza-config"
    bare.mkdir()
    shutil.copy(dirs["a"] / modeling.ADAPTER_WEIGHTS, bare / modeling.ADAPTER_WEIGHTS)
    weird = tmp / "strano"
    shutil.copytree(dirs["a"], weird)
    (weird / modeling.ADAPTER_CONFIG).write_text(json.dumps({**vl_old, "vision_feature_block": "x"}))
    salvato = FV.adapter_cpu(b)
    with torch.no_grad():
        b.projector.fc1.weight.add_(1.0)
    before = FV.adapter_cpu(b)
    check("ricarica: B rifiuta A, A con l'ultimo indice, l'adapter storico e quello senza vl_config.json",
          all(FV.raises(lambda d=d: b.load_adapter(str(d)), ValueError) for d in (dirs["a"], dirs["a_last"], legacy, bare)))
    check("ricarica: il rifiuto avviene prima di toccare i pesi", FV.stessi_tensori(b.adapter_state_dict(), before))
    check("ricarica: A rifiuta B; A e A con l'ultimo indice si accettano a vicenda e accettano lo storico senza blocco",
          FV.raises(lambda: a.load_adapter(str(dirs["b"])), ValueError)
          and not any(FV.raises(lambda m=m, d=d: m.load_adapter(str(d))) for m in (a, a_last)
                      for d in (dirs["a"], dirs["a_last"], legacy)))
    check("ricarica: senza vl_config.json la norm d'ingresso vale \"none\": i modelli \"layernorm\" lo rifiutano",
          all(FV.raises(lambda m=m: m.load_adapter(str(bare)), ValueError) for m in (a, a_last)))
    check("ricarica: B accetta il proprio e, con l'esenzione, i pesi iniziali comuni",
          not FV.raises(lambda: b.load_adapter(str(dirs["b"]))) and FV.stessi_tensori(b.adapter_state_dict(), salvato)
          and not FV.raises(lambda: b.load_adapter(str(legacy), check_block=False)))
    check("ricarica: valore non intero nel vl_config rifiutato", FV.raises(lambda: a.load_adapter(str(weird)), ValueError))


# ---------------------------------------------------------------- trainer

def config_f1_3(block=24, **over) -> dict:
    cfg = {**tfo.config_f1_2("normuon"), "formato": trainer.FORMATO_F1_3, "encoder": "siglip2", "vision_feature_block": block}
    cfg.update(over)
    return cfg


def test_trainer(tmp: Path):
    check("formato F1/3 fra i formati F1 e con pesi iniziali", trainer.FORMATO_F1_3 in trainer.FORMATI_F1
          and trainer.FORMATO_F1_3 in trainer.FORMATI_INIZIALIZZAZIONE and trainer.BLOCCHI_ENCODER == {"siglip2": 27})
    check("config F1/3 accettata con i blocchi 0, 24, 25 e 26",
          all(trainer.valida_config(config_f1_3(b)) == config_f1_3(b) for b in (0, 24, 25, 26)))
    bad = [config_f1_3(27), config_f1_3(-1), config_f1_3(True), config_f1_3(24, encoder="kanana-tiny"),
           {k: v for k, v in config_f1_3().items() if k != "vision_feature_block"},
           {**tfo.config_f1_2("normuon"), "vision_feature_block": 24}, config_f1_3(None)]
    check("config F1/3 rifiutata fuori dai 27 blocchi, con booleano o None, con Kanana, senza il campo; F1/2 col campo",
          all(FV.raises(lambda c=c: trainer.valida_config(c), ValueError) for c in bad))
    ini, _ = pesi_iniziali(tmp)
    sha = provenance.sha256_file(ini / modeling.ADAPTER_WEIGHTS)
    ok = {b: trainer.verifica_inizializzazione(config_f1_3(b, inizializzazione={"adapter_sha256": sha, "origine": "prova"}),
                                               ini, projector_hidden=32) for b in (24, 26)}
    check("pesi iniziali col blocco nullo accettati da entrambi i rami", all(v["blocco_iniziale"] is None for v in ok.values())
          and ok[24]["impronta_tensori"] == ok[26]["impronta_tensori"])
    other = tmp / "blocco-1"
    vl(1).save_adapter(str(other))
    sha1 = provenance.sha256_file(other / modeling.ADAPTER_WEIGHTS)
    cfg = config_f1_3(24, inizializzazione={"adapter_sha256": sha1, "origine": "prova"})
    check("pesi iniziali con un altro blocco rifiutati",
          FV.raises(lambda: trainer.verifica_inizializzazione(cfg, other, projector_hidden=32), ValueError))
    g = trainer.gpu()
    check("identità della GPU: None senza CUDA, altrimenti nome e memoria",
          g is None if not torch.cuda.is_available() else {"nome", "memoria_totale_byte"} <= set(g), g)


# ---------------------------------------------------------------- delimitatori

def test_delimitatori():
    torch.manual_seed(5)
    rows = torch.randn(2, 1280) * 1.2
    d, s = inizializzazione.delimitatori_casuali(rows)
    d2, s2 = inizializzazione.delimitatori_casuali(rows, 1)
    d3, _ = inizializzazione.delimitatori_casuali(rows, 2)
    z = torch.randn((2, 1280), generator=torch.Generator().manual_seed(1), dtype=torch.float32)
    check("delimitatori: forma e float32", tuple(d.shape) == (2, 1280) and d.dtype == torch.float32)
    check("delimitatori: stesso seme stessi tensori, seme diverso tensori diversi",
          torch.equal(d, d2) and s == s2 and not torch.equal(d, d3))
    check("delimitatori: N(0,1) del generatore dedicato per σ in float32",
          torch.equal(d, z * torch.tensor(s, dtype=torch.float32)))
    check("delimitatori: σ dalle righe (radice della media dei quadrati)",
          abs(s - math.sqrt(float((rows.double() ** 2).mean()))) < 1e-6 and abs(inizializzazione.scala_righe(d) / s - 1) < 0.1, s)
    cos = torch.nn.functional.cosine_similarity(d, rows, dim=1)
    check("delimitatori: diversi dalle righe e quasi ortogonali", not torch.equal(d, rows) and bool((cos.abs() < 0.2).all()),
          cos.tolist())


if __name__ == "__main__":
    test_config_modello()
    test_delimitatori()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for name, fn in (("percorso", test_percorso_e_blocco), ("ricarica", test_ricarica), ("trainer", test_trainer)):
            (tmp / name).mkdir()
            fn(tmp / name)
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
