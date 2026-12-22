#!/usr/bin/env python3
"""Test CPU del trainer comune del pilota 1 (scripts/pilota1_addestramento.py, limite_vl.pilota1_dati) senza Violetto,
pesi né dati veri: insiemi finti in una cartella temporanea, decoder causale finto, encoder
finti nei due ordini delle patch, processore finto con la stessa interfaccia di LimiteVLProcessor.encode. Controlla:
- filtro dell'addestramento prima di leggere le altre righe, prefissi e PNG verificati;
- ordine per epoca col seme, lotti, scene consumate (positivi e negativi);
- LayerNorm per patch senza parametri prima del 2x2: invarianza a scala e spostamento, nessun parametro in più,
  "none" invariato;
- passi di training con proiettore e righe visive addestrati, encoder e decoder identici bit per bit, ripresa dal
  checkpoint con lo stesso risultato di un run senza interruzioni;
- interruzione dopo un passo già scritto nel registro e prima del checkpoint successivo: passi.jsonl e consumati.tsv
  allineati all'ultimo checkpoint, passo rifatto in passi-scartati.jsonl, tempi del tentativo interrotto distinti dal
  costo dei passi del run;
- predizioni con soli immagine e domanda, file con ID opaco e testo, punteggio dopo l'inferenza con la chiave;
  generazione effettiva a lotti per lunghezza con un modello finto: testo e token fino al primo EOS, ordine degli
  ingressi, confronto con la singola e controprova senza maschera;
- T1 sulla sola domanda, col prefill del contratto e arresto a EOS o al limite di token;
- config con tutte e sole le chiavi previste;
- coda del collator (scheda §27.4): limite-vl-f1/7 con `coda` obbligatoria fra "nuova" e "storica", formati precedenti
  (tutte le config registrate) con la storica, collate col default nuovo; il ciclo di training passa al collator la
  coda della config.
Importa torch: solo in un job CPU o sul portatile."""
from __future__ import annotations

import io
import json
import random
import sys
import tarfile
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import pilota1_addestramento as trainer  # noqa: E402
import pilota1_encoder_cpu as cpu_job  # noqa: E402
import pilota1_punteggio as punteggio  # noqa: E402
import test_pilota1_correttore as tcorr  # noqa: E402
from limite_vl import modeling, pilota1_dati as dati, processing  # noqa: E402
from limite_vl.processing import EOS_ID, IGNORE, IMAGE_PAD_ID, VISION_END_ID, VISION_START_ID, Example  # noqa: E402

FAILS = []
CPU = torch.device("cpu")
VOCAB = 151_680  # copre gli ID visivi e il prefill di Violetto
PAIRS = 2  # coppie per compito negli insiemi finti
GOLD = {"quadrant": ("first", "third"), "coords": ("(2, 3)", "(2, 5)"), "intersections": ("0", "2")}
QUESTION = {"quadrant": "In which quadrant is point L?", "coords": "What are the coordinates of point L?",
            "intersections": "How many times do the graphs of f and g intersect in the figure?"}


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


def raises(fn, exc=Exception) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


# ---------------------------------------------------------------- insiemi finti

def png(h: int, w: int, seed: int) -> bytes:
    rng = np.random.RandomState(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.randint(0, 256, (h, w, 3), dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def tar_add(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def fake_sets(root: Path) -> Path:
    """coppie.jsonl con addestramento, sviluppo e riservato; png/addestramento.tar; manifest.json col campo file. Le
    righe di sviluppo e riservato hanno solo l'insieme e campi illeggibili: il filtro non deve leggerle."""
    out = root / "insiemi"
    (out / "png").mkdir(parents=True)
    rows, k = [], 0
    with tarfile.open(out / "png/addestramento.tar", "w") as tar:
        for task in dati.TASKS:
            for j in range(PAIRS):
                pair = f"pilota1-addestramento-{task}-{j:04d}"
                variants = []
                for v, answer in zip("ab", GOLD[task]):
                    h, w = ((64, 96), (96, 64))[k % 2]
                    data = png(h, w, k)
                    k += 1
                    tar_add(tar, f"{pair}-{v}.png", data)
                    variants.append({"variante": v, "scena": f"{pair}-{v}", "domanda": QUESTION[task], "risposta": answer,
                                     "png": {"tar": "png/addestramento.tar", "membro": f"{pair}-{v}.png",
                                             "sha256": dati.sha256_bytes(data), "dimensioni": [w, h]}})
                rows.append({"coppia": pair, "insieme": "addestramento", "compito": task, "varianti": variants})
    rows.insert(1, {"insieme": "sviluppo", "varianti": "illeggibile"})
    rows.append({"insieme": "riservato"})
    with open(out / "coppie.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    files = [{"file": n, "sha256": dati.sha256_bytes((out / n).read_bytes())} for n in trainer.FILE_INSIEMI]
    (out / "manifest.json").write_text(json.dumps({"job_id": "prova", "file": files}))
    return out


class FakeTokenizer:
    def decode(self, ids, skip_special_tokens=False):
        return " ".join(map(str, ids))


class FakeProcessor:
    """Interfaccia di LimiteVLProcessor.encode: immagine prima della domanda, prefill senza label, risposta + EOS con
    label; con add_generation_prompt il solo prompt col prefill."""

    def __init__(self, order: str):
        self.patch_order = order
        self.tokenizer = FakeTokenizer()

    @staticmethod
    def text_ids(text: str) -> list[int]:
        return [1000 + ord(ch) % 200 for ch in text]

    def encode(self, messages, images, max_patches=None, add_generation_prompt=False, prefill=""):
        p, g = processing.image_to_patches(images[0], max_patches, self.patch_order)
        user = messages[0]["content"]
        assert [x["type"] for x in user] == ["image", "text"]
        prompt = [151644, VISION_START_ID] + [IMAGE_PAD_ID] * processing.image_tokens(g) + [VISION_END_ID]
        prompt += self.text_ids(user[1]["text"]) + [151645, 151644]
        pre = prefill if add_generation_prompt else messages[-1].get("prefill", "")
        pre_ids = [151665, 151666] if pre == "<think></think>" else []
        if add_generation_prompt:
            ids, labels = prompt + pre_ids, [IGNORE] * (len(prompt) + len(pre_ids))
        else:
            answer = self.text_ids(messages[-1]["content"]) + [EOS_ID]
            ids, labels = prompt + pre_ids + answer, [IGNORE] * (len(prompt) + len(pre_ids)) + answer
        return Example(np.asarray(ids, np.int32), np.asarray(labels, np.int32), [p], [g])


class StubInner(torch.nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(VOCAB, hidden)
        self.value_embeds = torch.nn.Embedding(VOCAB, hidden)
        self.mix = torch.nn.Linear(hidden, hidden)

    def forward(self, input_ids, attention_mask=None, position_ids=None, past_key_values=None, use_cache=False,
                return_dict=True):
        x = self.embed_tokens(input_ids) + 0.1 * self.value_embeds(input_ids)
        steps = torch.arange(1, x.shape[1] + 1, dtype=x.dtype).view(1, -1, 1)
        h = torch.cumsum(self.mix(x), dim=1) / steps  # ogni posizione vede le precedenti, token immagine compresi
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
        return SimpleNamespace(last_hidden_state=h, past_key_values=None)


class StubLM(torch.nn.Module):
    def __init__(self, hidden: int = 16):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden, _attn_implementation="eager")
        self.model = StubInner(hidden)
        self.lm_head = torch.nn.Linear(hidden, VOCAB, bias=False)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def _softcapped_logits(self, h):
        return 15.0 * torch.tanh(self.lm_head(h) / 15.0)


def stub_model(model_type: str, norm: str = "layernorm"):
    torch.manual_seed(0)
    config = modeling.VLConfig(decoder_path="-", vision_path="-", projector_hidden=32, projector_input_norm=norm,
                               vision_precision="fp32")
    return modeling.LimiteVLForConditionalGeneration(config, StubLM(), cpu_job.IdVision(model_type, "pixel"))


def config(**over) -> dict:
    cfg = {"formato": trainer.FORMATO_CONFIG, "encoder": "kanana-tiny", "seme": 0, "epoche": 2, "esempi_per_passo": 5,
           "lr": 1e-3, "warmup_passi": 2, "schedule": "coseno", "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.0,
           "grad_clip": 1.0, "contratto": "f1-prefill-vuoto", "risoluzione": "nativa", "vision_precision": "fp32",
           "projector_input_norm": "layernorm", "checkpoint_ogni_passi": 2, "max_nuovi_token": 8,
           "generazione_batch": 4, "valuta_sviluppo_alla_fine": True}
    cfg.update(over)
    return cfg


# ---------------------------------------------------------------- test

def test_data(sets: Path):
    scenes, counts = dati.scene_addestramento(sets / "coppie.jsonl", coppie_per_compito=PAIRS)
    check("filtro: solo addestramento, altre righe contate senza leggerle",
          len(scenes) == 6 * PAIRS and counts["righe_di_altri_insiemi"] == {"sviluppo": 1, "riservato": 1}
          and all(s["scena"].startswith(dati.PREFISSO) for s in scenes), counts)
    check("filtro: numero di coppie per compito diverso dall'atteso rifiutato",
          raises(lambda: dati.scene_addestramento(sets / "coppie.jsonl"), ValueError))
    bad = sets.parent / "coppie-bad.jsonl"
    rows = dati.leggi_jsonl(sets / "coppie.jsonl")
    rows[0] = {**rows[0], "coppia": "pilota1-sviluppo2-quadrant-0000"}
    bad.write_text("".join(json.dumps(r) + "\n" for r in rows))
    check("filtro: riga «addestramento» con prefisso di un altro insieme rifiutata",
          raises(lambda: dati.scene_addestramento(bad, coppie_per_compito=PAIRS), ValueError))
    pngs = dati.carica_png(sets / "png/addestramento.tar", scenes)
    check("PNG dal tar con gli sha256 registrati", set(pngs) == {s["scena"] for s in scenes})
    altered = [dict(scenes[0], sha256="0" * 64)] + scenes[1:]
    check("PNG con sha256 diverso rifiutato", raises(lambda: dati.carica_png(sets / "png/addestramento.tar", altered),
                                                      ValueError))
    check("file degli insiemi uguali al manifest", trainer.verifica_file_insiemi(sets)["file"].keys() == set(trainer.FILE_INSIEMI))
    o1, o2 = dati.ordine(scenes, 0, 3), dati.ordine(scenes, 0, 3)
    n = len(scenes)
    check("ordine: deterministico, una permutazione per epoca, epoche diverse",
          o1 == o2 and all(sorted(o1[i * n:(i + 1) * n]) == sorted(s["scena"] for s in scenes) for i in range(3))
          and o1[:n] != o1[n:2 * n] and dati.ordine(scenes, 1, 1) != o1[:n])
    b = dati.lotti(o1, 5)
    check("lotti consecutivi, l'ultimo più corto", [len(x) for x in b] == [5] * 7 + [1] and sum(b, []) == o1)
    good = dati.verifica_consumati(o1, scenes, 3)
    foreign = dati.verifica_consumati(o1[:-1] + ["pilota1-sviluppo2-quadrant-0000-a"], scenes, 3)
    short = dati.verifica_consumati(o1[:-1], scenes, 3)
    check("scene consumate: positivo, scena estranea, scena mancante",
          good["ok"] and not foreign["ok"] and foreign["fuori_addestramento"] and not short["ok"]
          and good["prefissi"] == [dati.PREFISSO], (good["ok"], foreign["ok"], short["ok"]))
    return scenes, pngs


def test_layernorm():
    torch.manual_seed(0)
    feats = torch.randn(2, 16, 6) * 7 + 3
    shapes = torch.tensor([[4, 4], [2, 4]])
    for order in ("rows", "blocks"):
        ln = modeling.PixelShuffleProjector(6, 8, 16, order=order, input_norm="layernorm")
        none = modeling.PixelShuffleProjector(6, 8, 16, order=order)
        check(f"LayerNorm {order}: nessun parametro in più", set(ln.state_dict()) == set(none.state_dict()))
        scaled = feats * torch.linspace(0.5, 4, 16).view(1, 16, 1) + torch.linspace(-5, 5, 16).view(1, 16, 1)
        a, b = ln.shuffle(feats, shapes), ln.shuffle(scaled, shapes)
        check(f"LayerNorm {order}: per patch, invariante a scala e spostamento della patch",
              torch.allclose(a, b, atol=1e-4), float((a - b).abs().max()))
        per_patch = ln.normalize(feats[0, :16])
        check(f"LayerNorm {order}: media 0 e varianza 1 per patch",
              per_patch.mean(-1).abs().max() < 1e-5 and (per_patch.var(-1, unbiased=False) - 1).abs().max() < 1e-3)
        check(f"senza norm {order}: shuffle invariato", torch.equal(none.shuffle(feats, shapes), modeling.PixelShuffleProjector(
            6, 8, 16, order=order).shuffle(feats, shapes)) and not torch.allclose(none.shuffle(feats, shapes), a))
    check("norm ignota rifiutata", raises(lambda: modeling.PixelShuffleProjector(6, 8, 16, input_norm="rms"), ValueError))
    m = stub_model("kanana2_vision_encoder")
    check("VLConfig.projector_input_norm arriva al proiettore", m.projector.input_norm == "layernorm"
          and stub_model("siglip2_vision_model", "none").projector.input_norm == "none")


def run_dir(tmp: Path, name: str) -> Path:
    d = tmp / name
    d.mkdir()
    return d


def test_training(scenes, pngs, tmp: Path):
    for model_type, order in (("siglip2_vision_model", "rows"), ("kanana2_vision_encoder", "blocks")):
        cfg = config()
        proc = FakeProcessor(order)
        full = run_dir(tmp, f"intero-{order}")
        model = stub_model(model_type)
        before = {k: v.clone() for k, v in model.adapter_state_dict().items()}
        row_grads = []
        with model.vision_token_embeds.register_hook(lambda g: row_grads.append(g.norm(dim=1))):
            out = trainer.addestra(model, proc, scenes, pngs, cfg, full, CPU, log=lambda s: None)
        total = -(-2 * len(scenes) // cfg["esempi_per_passo"])
        steps = dati.leggi_jsonl(full / "passi.jsonl")
        check(f"training {order}: completo, scene consumate verificate, congelati identici",
              out["ok"] and out["completo"] and out["passi_totali"] == total and out["consumati"]["ok"]
              and all(out["congelati_identici"].values()), {k: out[k] for k in ("ok", "passi_totali", "congelati_cambiati")})
        check(f"training {order}: una riga per passo, loss e norma finite",
              len(steps) == total and all(np.isfinite(s["loss"]) and np.isfinite(s["norma_gradiente"]) for s in steps))
        after = model.adapter_state_dict()
        expected = {f"projector.{n}" for n, _ in model.projector.named_parameters()} | {"vision_token_embeds"}
        check(f"training {order}: solo proiettore e delimitatori addestrabili, nessun gradiente sui congelati",
              {n for n, p in model.named_parameters() if p.requires_grad} == expected
              and all(p.grad is None for m in (model.vision, model.language_model) for p in m.parameters()))
        norms = [s["norme_gradiente_tensori"] for s in steps]
        check(f"training {order}: gradienti finiti e non nulli anche su ciascun delimitatore",
              all(set(d) == expected and all(v is not None and 0 < v < float("inf") for v in d.values()) for d in norms)
              and len(row_grads) == total and all(g.shape == (2,) and torch.isfinite(g).all() and (g > 0).all()
                                                  for g in row_grads))
        rows = "vision_token_embeds"
        check(f"training {order}: proiettore ed entrambe le righe visive aggiornati",
              all(not torch.equal(before[k], after[k]) for k in expected)
              and (before[rows] != after[rows]).any(dim=1).tolist() == [True, True], sorted(before))
        check(f"training {order}: checkpoint finale con adapter, ottimizzatore e passo",
              trainer.ultimo_checkpoint(full).name == f"passo-{total:06d}"
              and (trainer.ultimo_checkpoint(full) / modeling.ADAPTER_WEIGHTS).is_file()
              and torch.load(trainer.ultimo_checkpoint(full) / "stato.pt", weights_only=True)["passo"] == total)
        check(f"training {order}: senza --riprendi un run con checkpoint non riparte",
              raises(lambda: trainer.addestra(stub_model(model_type), proc, scenes, pngs, cfg, full, CPU, log=lambda s: None),
                     FileExistsError))
        part = run_dir(tmp, f"ripreso-{order}")
        first = trainer.addestra(stub_model(model_type), proc, scenes, pngs, cfg, part, CPU, log=lambda s: None, max_passi=3)
        with open(part / "consumati.tsv", "a") as fh:  # righe dopo l'ultimo checkpoint, come dopo un'interruzione
            fh.write("3\tpilota1-addestramento-quadrant-0000-a\n")
        resumed_model = stub_model(model_type)
        second = trainer.addestra(resumed_model, proc, scenes, pngs, cfg, part, CPU, log=lambda s: None, riprendi=True)
        same = all(torch.equal(resumed_model.adapter_state_dict()[k], after[k]) for k in after)
        check(f"ripresa {order}: dal passo 3, stesso adapter del run senza interruzioni, scene consumate verificate",
              not first["completo"] and first["consumati"]["ok"] and second["passo_iniziale"] == 3 and second["ok"]
              and same, (second["passo_iniziale"], same))
        cons = (part / "consumati.tsv").read_text().splitlines()[1:]
        check(f"ripresa {order}: consumati.tsv senza righe duplicate dopo l'interruzione",
              len(cons) == 2 * len(scenes) and [x.split("\t")[1] for x in cons] == dati.ordine(scenes, 0, 2))
        test_interruption(scenes, pngs, tmp, model_type, order, proc, cfg, after)
    m = stub_model("kanana2_vision_encoder")
    set_trainable = m.set_trainable

    def wrong(phase):
        set_trainable(phase)
        m.language_model.model.mix.requires_grad_(True)

    m.set_trainable = wrong
    check("training: un decoder addestrabile ferma il run",
          raises(lambda: trainer.addestra(m, FakeProcessor("blocks"), scenes, pngs, config(), run_dir(tmp, "neg"), CPU,
                                          log=lambda s: None), RuntimeError))


def test_interruption(scenes, pngs, tmp: Path, model_type: str, order: str, proc, cfg: dict, reference: dict):
    """Interruzione dopo un passo già scritto in passi.jsonl e consumati.tsv ma prima del checkpoint successivo, poi
    ripresa con un modello nuovo: ogni passo una volta, nell'ordine, con gli esempi dei lotti e i tempi del tentativo che
    lo ha mantenuto; il passo rifatto va in passi-scartati.jsonl; stesso adapter del run senza interruzioni."""
    run = run_dir(tmp, f"interrotto-{order}")
    batches = dati.lotti(dati.ordine(scenes, cfg["seme"], cfg["epoche"]), cfg["esempi_per_passo"])

    def stop(step):
        if step == 2:  # checkpoint dopo il passo 1 (passo-000002); il prossimo sarebbe dopo il passo 3
            raise trainer.InterruzioneSimulata(f"dopo il passo {step}")

    interrupted = raises(lambda: trainer.addestra(stub_model(model_type), proc, scenes, pngs, cfg, run, CPU,
                                                  log=lambda s: None, dopo_passo=stop, tentativo_id="primo"),
                         trainer.InterruzioneSimulata)
    before = dati.leggi_jsonl(run / "passi.jsonl")
    check(f"interruzione {order}: passo 2 scritto nel registro, ultimo checkpoint al passo 2",
          interrupted and [r["passo"] for r in before] == [0, 1, 2]
          and trainer.ultimo_checkpoint(run).name == "passo-000002")
    resumed = stub_model(model_type)
    out = trainer.addestra(resumed, proc, scenes, pngs, cfg, run, CPU, log=lambda s: None, riprendi=True,
                           tentativo_id="secondo")
    steps = dati.leggi_jsonl(run / "passi.jsonl")
    dropped = dati.leggi_jsonl(run / "passi-scartati.jsonl")
    total = len(batches)
    check(f"ripresa {order}: ogni passo una volta, nell'ordine, con gli esempi dei lotti",
          [r["passo"] for r in steps] == list(range(total))
          and [r["esempi"] for r in steps] == [len(b) for b in batches] and out["passi_registrati"]["in_ordine_una_volta"]
          and out["ok"], [r["passo"] for r in steps])
    check(f"ripresa {order}: il passo 2 del tentativo interrotto è in passi-scartati.jsonl, non nel registro",
          [(r["passo"], r["tentativo"], r["scartato_dal_tentativo"]) for r in dropped] == [(2, 0, 1)]
          and [r["tentativo"] for r in steps] == [0, 0, 1, 1, 1] and out["allineamento"]["passi_scartati"] == [2])
    check(f"ripresa {order}: tempi e ore del passo 2 sono quelli del tentativo che lo ha mantenuto",
          steps[2]["ora"] > dropped[0]["ora"] and steps[2]["ora"] > before[1]["ora"])
    cons = [x.split("\t") for x in (run / "consumati.tsv").read_text().splitlines()[1:]]
    check(f"ripresa {order}: consumati.tsv uguale ai lotti, senza le scene del passo rifatto ripetute",
          [b for _, b in cons] == [x for b in batches for x in b] and [int(a) for a, _ in cons] ==
          [i for i, b in enumerate(batches) for _ in b])
    t = trainer.riepilogo_tempi(run)
    a0, a1 = t["tentativi"]
    check(f"tempi {order}: tentativo interrotto distinto dal costo dei passi del run",
          a0["interrotto"] and not a1["interrotto"] and a0["passi_eseguiti"] == [0, 1, 2] and a0["passi_mantenuti"] == [0, 1]
          and a0["passi_scartati"] == [2] and a1["passi_eseguiti"] == [2, 3, 4] and t["passi_del_run"] == total
          and abs(t["secondi_passi_del_run"] - sum(r["secondi"] for r in steps)) < 1e-6
          and abs(a0["secondi_passi_eseguiti"] - sum(r["secondi"] for r in before)) < 1e-6
          and abs(t["secondi_passi_scartati"] - dropped[0]["secondi"]) < 1e-6 and t["esempi_del_run"] == 2 * len(scenes),
          {k: t[k] for k in ("secondi_passi_del_run", "secondi_passi_scartati")})
    same = all(torch.equal(resumed.adapter_state_dict()[k], reference[k]) for k in reference)
    check(f"ripresa {order}: stesso adapter del run senza interruzioni", same)
    norms = [v for r in steps for v in r["norme_gradiente_tensori"].values()]
    check(f"ripresa {order}: norme del gradiente per tensore finite e non nulle in ogni passo",
          all(v is not None and np.isfinite(v) and v > 0 for v in norms) and len(norms) == 5 * total)
    check(f"ripresa {order}: impronta dei congelati uguale prima e dopo il tentativo ripreso",
          len({x for v in out["impronta_congelati"].values() for x in v.values()}) == 2)
    bad = run_dir(tmp, f"registro-alterato-{order}")
    trainer.addestra(stub_model(model_type), proc, scenes, pngs, cfg, bad, CPU, log=lambda s: None, max_passi=2)
    rows = dati.leggi_jsonl(bad / "passi.jsonl")
    (bad / "passi.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [rows[1], rows[0]]))
    check(f"ripresa {order}: un registro con i passi fuori ordine ferma la ripresa",
          raises(lambda: trainer.addestra(stub_model(model_type), proc, scenes, pngs, cfg, bad, CPU, log=lambda s: None,
                                          riprendi=True), RuntimeError))


def test_predictions(pngs, tmp: Path):
    rng = random.Random(0)
    names = sorted(pngs)[:7]
    rows = [{"id": f"ID{i:03d}", "immagine": f"immagini/ID{i:03d}.png", "domanda": QUESTION["quadrant"]}
            for i in range(len(names))]
    images = {r["immagine"]: pngs[n] for r, n in zip(rows, names)}
    seen = []

    def fake_generate(model, tokenizer, examples, max_new_tokens, batch_size, device):
        seen.extend(examples)
        return [{"text": rng.choice(["second", "<think></think>third"]), "eos": True, "new_tokens": 2} for _ in examples]

    preds = trainer.predici(stub_model("kanana2_vision_encoder"), FakeProcessor("blocks"), rows, images, config(), CPU,
                            generate=fake_generate)
    tail = [VISION_END_ID] + FakeProcessor.text_ids(QUESTION["quadrant"]) + [151645, 151644, 151665, 151666]
    check("predizioni: dopo l'immagine solo domanda e prefill, senza ID né label",
          len(seen) == len(rows) and all((e.labels == IGNORE).all() and (e.input_ids == IMAGE_PAD_ID).any()
                                         and e.input_ids[-len(tail):].tolist() == tail
                                         for e in seen))
    check("predizioni: ID opaco, testo, eos e token generati, nell'ordine degli ingressi",
          [p["id"] for p in preds] == [r["id"] for r in rows] and all(set(p) == {"id", "testo", "eos", "token_generati"}
                                                                     for p in preds))
    predizioni_generate(pngs[names[0]])
    out = tmp / "predizioni.jsonl"
    dati.scrivi_predizioni(out, preds)
    check("predizioni: file nuovo, riletto uguale", dati.leggi_jsonl(out) == preds
          and raises(lambda: dati.scrivi_predizioni(out, preds), FileExistsError))
    check("predizioni: campo della chiave rifiutato", raises(
        lambda: dati.scrivi_predizioni(tmp / "x.jsonl", [{**preds[0], "risposta": "second"}]), ValueError))
    ing = tmp / "ingressi.jsonl"
    ing.write_text("".join(json.dumps(r) + "\n" for r in rows))
    leak = tmp / "ingressi-con-risposta.jsonl"
    leak.write_text("".join(json.dumps({**r, "risposta": "x"}) + "\n" for r in rows))
    check("ingressi: soli id, immagine e domanda", dati.ingressi_valutazione(ing) == rows
          and raises(lambda: dati.ingressi_valutazione(leak), ValueError))
    check("immagini del pacchetto: membro mancante rifiutato", raises(
        lambda: dati.immagini_tar(tmp / "vuoto.tar", {"immagini/X.png"}), Exception))


def predizioni_generate(png: bytes):
    """predici con la generazione effettiva (generation.generate_all) e un modello finto: le domande «x»·k ricevono la
    continuazione cont[k] (151666 è </think>), col padding EOS dopo le righe più corte del lotto, come generate."""
    from limite_vl.generation import generate_batch

    cont = {5: [EOS_ID], 1: [5, 6, EOS_ID], 3: [7] * 8, 4: [151666, 9, EOS_ID], 2: [11, EOS_ID]}
    lotti = []

    class Modello:
        def __init__(self, usa_maschera=True):
            self.usa_maschera = usa_maschera

        def eval(self):
            return self

        def generate(self, input_ids, attention_mask, max_new_tokens, pad_token_id, **kw):
            assert kw["do_sample"] is False and kw["use_cache"] and pad_token_id == EOS_ID
            assert torch.equal(attention_mask.bool(), input_ids != EOS_ID)
            assert (attention_mask[:, 1:] >= attention_mask[:, :-1]).all()
            # Stessa immagine e stesso template: la posizione finale indica il numero di x.
            mask = attention_mask if self.usa_maschera else torch.ones_like(input_ids)
            lunghezze = (mask.sum(1) - fissi).tolist()
            lotti.append(lunghezze)
            nuovi = [cont[k][:max_new_tokens] for k in lunghezze]
            width = max(map(len, nuovi))
            return torch.cat([input_ids, torch.tensor([n + [pad_token_id] * (width - len(n)) for n in nuovi])], 1)

    class Tok:
        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(i) for i in ids if not (skip_special_tokens and i >= EOS_ID))

    proc = FakeProcessor("rows")
    proc.tokenizer = Tok()
    rows = [{"id": f"G{k}", "immagine": "i.png", "domanda": "x" * k} for k in cont]
    cfg = config()
    examples = [dati.esempio(proc, png, r["domanda"], None, cfg["contratto"]) for r in rows]
    fissi = len(examples[0]) - len(rows[0]["domanda"])
    preds = trainer.predici(Modello(), proc, rows, {"i.png": png}, cfg, CPU)
    check("predizioni: generazione a lotti per lunghezza (4 e 1 con generazione_batch 4), testo e token fino al "
          "primo EOS escluso (token speciali compresi, padding fuori), eos, nell'ordine degli ingressi",
          lotti == [[1, 2, 3, 4], [5]]
          and [(p["id"], p["testo"], p["eos"], p["token_generati"]) for p in preds]
          == [("G5", "", True, 0), ("G1", "5 6", True, 2), ("G3", "7 7 7 7 7 7 7 7", False, 8),
              ("G4", "151666 9", True, 2), ("G2", "11", True, 1)], (lotti, preds))

    def singole(model):
        return [generate_batch(model, proc.tokenizer, [e], cfg["max_nuovi_token"], device=CPU)[0] for e in examples]

    single = singole(Modello())
    check("greedy: singole e batch con padding a sinistra identici per ID, continuazione, EOS e token",
          preds == [{"id": r["id"], "testo": s["text"], "eos": s["eos"], "token_generati": s["new_tokens"]}
                    for r, s in zip(rows, single)])
    broken = Modello(usa_maschera=False)
    batch = trainer.predici(broken, proc, rows, {"i.png": png}, cfg, CPU)
    diversi = [p["id"] for p, q in zip(preds, batch, strict=True) if p != q]
    check("greedy: ignorare la maschera cambia solo le righe con padding e nessuna singola",
          singole(broken) == single and diversi == ["G1", "G3", "G2"], diversi)


def test_t1_path():
    from pilota1_controlli import genera_testo

    domanda = QUESTION["quadrant"]
    prompt = [151644, *FakeProcessor.text_ids(domanda), 151645, 151644, 151665, 151666]

    class ProcessoreTesto:
        tokenizer = FakeTokenizer()

        def encode(self, messages, images, add_generation_prompt=False, prefill=""):
            assert messages == [{"role": "user", "content": [{"type": "text", "text": domanda}]}]
            assert images == [] and add_generation_prompt and prefill == "<think></think>"
            return Example(np.asarray(prompt, np.int32), np.full(len(prompt), IGNORE, np.int32), [], [])

    class Decoder:
        def generate(self, ids, attention_mask, max_new_tokens, do_sample, use_cache, pad_token_id):
            assert ids.tolist() == [prompt] and torch.equal(attention_mask, torch.ones_like(ids))
            assert do_sample is False and use_cache and pad_token_id == EOS_ID
            return torch.tensor([prompt + [7, 8, EOS_ID, 9][:max_new_tokens]])

    for limite, testo, eos, n in [(4, "7 8", True, 2), (1, "7", False, 1)]:
        out = genera_testo(Decoder(), ProcessoreTesto(), domanda, "f1-prefill-vuoto", limite, CPU)
        check(f"T1: sola domanda, prefill, greedy e limite {limite}",
              out == {"testo": testo, "eos": eos, "token_generati": n, "token_prompt": len(prompt)}, out)


def test_scoring(tmp: Path):
    key = tcorr.fake_key("sviluppo", seed=3)
    kp = tmp / "chiave.jsonl"
    kp.write_text("".join(json.dumps(r) + "\n" for r in key))
    pp = tmp / "pred-gold.jsonl"
    dati.scrivi_predizioni(pp, [{"id": r["id"], "testo": r["risposta"]} for r in key])
    res = punteggio.punteggio(kp, pp, "sviluppo")
    check("punteggio dopo l'inferenza: risposte gold → 150/150 per compito, completa",
          res["completa"] and all(m["coppie_corrette"] == 150 for m in res["per_compito"].values())
          and res["file"]["chiave"]["sha256"])
    pm = tmp / "pred-meno.jsonl"
    dati.scrivi_predizioni(pm, [{"id": r["id"], "testo": r["risposta"]} for r in key
                                if r["coppia"] != "prova-coords-0007"])
    res = punteggio.punteggio(kp, pm, "sviluppo")
    check("punteggio: coppia intera mancante → incompleta, 149/150 su coords",
          not res["completa"] and res["per_compito"]["coords"]["coppie_corrette"] == 149
          and res["per_compito"]["coords"]["coppie_senza_predizioni"] == 1)


def test_flagged(tmp: Path):
    """Coppie segnalate per il punteggio: stessa regola della selezione per la revisione; solo l'insieme chiesto. Sul
    cluster, se ci sono i dati, le coppie di sviluppo segnalate coincidono con quelle della selezione del job 31895."""
    import pilota1_revisione_selezione as sel

    def row(pair, insieme, angles_a, dist_a, angles_b=(40.0,), dist_b=None):
        return {"coppia": pair, "insieme": insieme, "compito": "intersections",
                "varianti": [{"indipendente": {"angoli_incrocio_gradi": list(angles_a), "distanza_minima_px": dist_a}},
                             {"indipendente": {"angoli_incrocio_gradi": list(angles_b), "distanza_minima_px": dist_b}}]}
    rows = [row("s1", "sviluppo", [9.9], None), row("s2", "sviluppo", [10.0], None), row("s3", "sviluppo", [], 4.9),
            row("s4", "sviluppo", [], 5.0), row("s5", "sviluppo", [30.0], None, [], 3.0),
            row("s6", "sviluppo", [35.0], None), row("r1", "riservato", [2.0], None),
            {"insieme": "addestramento", "compito": "coords"}]
    for i, r in enumerate(rows[:6]):
        r["transizione"] = (i // 2, i // 2 + 1)
    path = tmp / "coppie-segnalate.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    got = dati.coppie_segnalate(path, "sviluppo")
    check("coppie segnalate: angolo < 10° o distanza < 5 px in una variante, solo l'insieme chiesto",
          got == {"s1", "s3", "s5"} and dati.coppie_segnalate(path, "riservato") == {"r1"}, sorted(got))
    flagged, controls = sel.scegli(sel.coppie_sviluppo_intersezioni(path), 10.0, 5.0, seed=7)
    check("revisione: sole segnalate di sviluppo e controlli distinti con le stesse transizioni",
          {p["coppia"] for p in flagged} == got and [p["coppia"] for p in controls] == ["s2", "s4", "s6"])
    real = ROOT / "data/pilota-1/insiemi-1/coppie.jsonl"
    selection = ROOT / "outputs/pilota1-revisione/intersezioni-31895/selezione.json"
    if real.is_file() and selection.is_file():
        want = set(json.loads(selection.read_text())["segnalate"])
        check("dati veri: le coppie di sviluppo segnalate sono le 5 della selezione del job 31895",
              dati.coppie_segnalate(real, "sviluppo") == want and len(want) == dati.SEGNALATE_ATTESE["sviluppo"])
    else:
        print("salto il confronto coi dati veri: insiemi o selezione assenti")


def test_fingerprint():
    m = torch.nn.Module()
    m.register_buffer("scalare", torch.tensor(1.5, dtype=torch.bfloat16))
    m.peso = torch.nn.Parameter(torch.zeros(3, 2, dtype=torch.bfloat16))
    a = trainer.impronta(m)
    with torch.no_grad():
        m.peso[0, 0] = 1e-3
    b = trainer.impronta(m)
    check("impronta: tensori scalari e bf16, un solo elemento cambiato si vede",
          set(a) == {"scalare", "peso"} and a["scalare"] == b["scalare"] and a["peso"] != b["peso"])

    class ConCostanti(torch.nn.Module):
        """Come i moduli di Violetto: una costante derivata dai pesi, non persistente, azzerata da train() e
        ricalcolata da eval()."""

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.randn(4, 3), requires_grad=False)
            self.register_buffer("persistente", torch.arange(3.0))
            self.register_buffer("_inference_w", None, persistent=False)

        def train(self, mode=True):
            super().train(mode)
            self._inference_w = None if mode else (self.w * 1.000001).to(torch.bfloat16)
            return self

    outer = torch.nn.Sequential(ConCostanti())
    outer.eval()
    e1, f1 = trainer.impronta(outer), trainer.impronta(outer, completa=True)
    outer.train()
    t1, ft = trainer.impronta(outer), trainer.impronta(outer, completa=True)
    outer.eval()
    e2 = trainer.impronta(outer)
    check("impronta: parametri e buffer persistenti, uguale in train ed eval; i non persistenti solo nella completa",
          e1 == t1 == e2 and set(e1) == {"0.w", "0.persistente"} and "0._inference_w" in f1 and "0._inference_w" not in ft)


def test_config():
    check("config completa accettata", trainer.valida_config(config()) == config())
    check("config con chiave mancante, in più, tipo o valore sbagliato rifiutata",
          all(raises(lambda c=c: trainer.valida_config(c), ValueError) for c in (
              {k: v for k, v in config().items() if k != "seme"}, {**config(), "extra": 1}, config(lr="1e-3"),
              config(encoder="qwen"), config(risoluzione="448"), config(projector_input_norm="rms"), config(epoche=True))))
    f1 = trainer.carica_config(ROOT / "config/runs/f1-proiettore-1-siglip2.json")
    check("config F1: pacchetto sconosciuto, passi non ordinati e chiave del pilota rifiutati",
          all(raises(lambda: trainer.valida_config({**f1, **mod}), ValueError) for mod in (
              {"valutazioni_finali": ["boh"]}, {"valuta_ai_passi": [3, 2]}, {"valuta_sviluppo_alla_fine": True})))
    f = trainer.lr_lambda(config(warmup_passi=2, schedule="coseno"), 10)
    check("schedule: riscaldamento lineare poi coseno fino a 0", [round(f(i), 3) for i in (0, 1, 2)] == [0.5, 1.0, 1.0]
          and f(10) < 1e-9)
    g = trainer.lr_lambda(config(warmup_passi=0, schedule="costante"), 10)
    check("schedule costante", all(g(i) == 1.0 for i in range(10)))


def test_coda(scenes, pngs, tmp: Path):
    from limite_vl.collator import CODA_NUOVA, CODA_STORICA

    registrate = {}
    for f in sorted((ROOT / "config/runs").glob("*.json")):
        c = json.loads(f.read_text(encoding="utf-8"))
        if c.get("formato") in trainer.SCHEMI:
            registrate[f.name] = trainer.coda_del_collator(trainer.valida_config(c))
    check("coda: tutte le config registrate con la storica (nessuna in limite-vl-f1/7)",
          len(registrate) >= 28 and set(registrate.values()) == {CODA_STORICA}, len(registrate))
    c6 = json.loads((ROOT / "config/runs/f1-architetture-3-C.json").read_text(encoding="utf-8"))

    def f17(**over):
        return {**c6, "formato": trainer.FORMATO_F1_7, "coda": CODA_NUOVA, **over}

    check("coda: limite-vl-f1/7 accetta nuova e storica e le usa",
          [trainer.coda_del_collator(trainer.valida_config(f17(coda=x))) for x in (CODA_NUOVA, CODA_STORICA)]
          == [CODA_NUOVA, CODA_STORICA])
    check("coda: limite-vl-f1/7 è un formato F1 con pesi iniziali, blocco, rami, reiniezione e norma_rami",
          all(trainer.FORMATO_F1_7 in g for g in (trainer.FORMATI_F1, trainer.FORMATI_INIZIALIZZAZIONE,
                                                  trainer.FORMATI_BLOCCO, trainer.FORMATI_RAMI,
                                                  trainer.FORMATI_REINIEZIONE, trainer.FORMATI_NORMA_RAMI)))
    check("coda: rifiutate una coda sconosciuta, la coda assente in F1/7 e la coda in F1/6",
          all(raises(lambda c=c: trainer.valida_config(c), ValueError) for c in (
              f17(coda="Nuova"), f17(coda=1), {k: v for k, v in f17().items() if k != "coda"}, {**c6, "coda": CODA_NUOVA})))
    check("coda: limite-vl-f1/7 controlla ancora norma_rami", raises(lambda: trainer.valida_config(f17(norma_rami="x")),
                                                                    ValueError))
    usate, visti = [], []
    originale, coda_originale = trainer.collate, trainer.coda_del_collator

    def registra(examples, coda=CODA_NUOVA):
        batch = originale(examples, coda)
        n = [len(e) for e in examples]
        usate.append((coda, [batch["position_ids"][i, k:].tolist() for i, k in enumerate(n)], max(n)))
        visti.append(examples)
        return batch

    trainer.collate = registra
    try:
        cfg, proc = config(), FakeProcessor("rows")
        trainer.addestra(stub_model("siglip2_vision_model"), proc, scenes, pngs, cfg, run_dir(tmp, "coda-storica"), CPU,
                         log=lambda s: None, max_passi=2)
        storiche, usate[:] = list(usate), []
        trainer.coda_del_collator = lambda c: CODA_NUOVA
        trainer.addestra(stub_model("siglip2_vision_model"), proc, scenes, pngs, cfg, run_dir(tmp, "coda-nuova"), CPU,
                         log=lambda s: None, max_passi=2)
        nuove = list(usate)
    finally:
        trainer.collate, trainer.coda_del_collator = originale, coda_originale
    check("coda: nei passi registrati almeno una riga ha la coda", any(r for _, rs, _ in storiche for r in rs))
    check("coda: il ciclo di training usa la coda della config (pilota1-addestramento/1: storica, code da 0)",
          len(storiche) == 2 and all(c == CODA_STORICA and all(r == list(range(len(r))) for r in rs) for c, rs, _ in storiche),
          [c for c, _, _ in storiche])
    check("coda: e la passa al collator (nuova: code che proseguono)",
          len(nuove) == 2 and all(c == CODA_NUOVA and all(r == list(range(L - len(r), L)) for r in rs) for c, rs, L in nuove),
          [c for c, _, _ in nuove])
    b = originale(visti[0])
    n = [len(e) for e in visti[0]]
    check("coda: collate senza coda usa la nuova (code che proseguono)",
          all(b["position_ids"][i].tolist() == list(range(max(n))) for i in range(len(n))))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        sets = fake_sets(tmp)
        scenes, pngs = test_data(sets)
        test_layernorm()
        test_training(scenes, pngs, tmp)
        test_predictions(pngs, tmp)
        test_t1_path()
        test_scoring(tmp)
        test_fingerprint()
        test_flagged(tmp)
        test_config()
        test_coda(scenes, pngs, tmp)
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
