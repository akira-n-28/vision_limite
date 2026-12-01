#!/usr/bin/env python3
"""Test CPU del collaudo GPU del pilota 1 (scripts/pilota1_collaudo_gpu.py) con modelli finti, senza pesi né dati veri:
- gruppo fisso di generazione (prompt più corto e più lungo per domanda, poi quantili), statistiche dei passi con i
  passi di riscaldamento esclusi, confronto fra generazione singola e in batch con e senza divergenze;
- generazione greedy del modello VL con un decoder finto che rispetta l'attention mask: singola uguale al batch con
  padding a sinistra; con un decoder che la ignora la divergenza si vede, col margine dei logit;
- il collaudo completo di un encoder nei due ordini delle patch: primo tentativo interrotto dopo un passo già scritto,
  ripresa da un caricamento nuovo, controlli, costi, tempi e confronto della generazione.
Fornisce anche il caricatore finto usato da `pilota1_collaudo_gpu.py --finto` nel job CPU. Importa torch: in un job o
sul portatile."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import pilota1_collaudo_gpu as col  # noqa: E402
import pilota1_encoder_cpu as cpu_job  # noqa: E402
import test_pilota1_addestramento as tadd  # noqa: E402
import test_pilota1_minibatch as tmb  # noqa: E402
from limite_vl import modeling, pilota1_dati as dati  # noqa: E402
from limite_vl.processing import EOS_ID  # noqa: E402

FAILS = []
CPU = torch.device("cpu")
MODEL_TYPE = {"siglip2": "siglip2_vision_model", "kanana-medium": "kanana2_vision_encoder",
              "kanana-tiny": "kanana2_vision_encoder"}


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


class StubInnerMask(tmb.StubInner):
    """Decoder finto causale che ignora le posizioni con attention mask 0 (padding a sinistra in generazione)."""

    def __init__(self, hidden: int, use_mask: bool = True):
        super().__init__(hidden)
        self.use_mask = use_mask

    def forward(self, input_ids, attention_mask=None, position_ids=None, past_key_values=None, use_cache=False,
                return_dict=True):
        x = self.embed_tokens(input_ids) + 0.1 * self.value_embeds(input_ids)
        m = (attention_mask if attention_mask is not None and self.use_mask else torch.ones_like(input_ids)).to(x.dtype)
        m = m.unsqueeze(-1)
        h = torch.cumsum(self.mix(x) * m, dim=1) / torch.cumsum(m, dim=1).clamp(min=1)
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
        return SimpleNamespace(last_hidden_state=h, past_key_values=None)


class StubLMGen(tmb.StubLM):
    """Decoder finto con generate() greedy senza cache: come quello di transformers restituisce prompt + token nuovi e,
    dopo EOS, riempie con pad_token_id."""

    def __init__(self, hidden: int = 16, use_mask: bool = True):
        super().__init__(hidden)
        self.model = StubInnerMask(hidden, use_mask)

    @torch.no_grad()
    def generate(self, input_ids, attention_mask=None, max_new_tokens=8, pad_token_id=EOS_ID, **kwargs):
        ids = input_ids
        mask = attention_mask if attention_mask is not None else torch.ones_like(input_ids)
        done = torch.zeros(ids.shape[0], dtype=torch.bool)
        for _ in range(max_new_tokens):
            h = self.model(ids, attention_mask=mask).last_hidden_state[:, -1]
            nxt = self._softcapped_logits(h).argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, pad_token_id), nxt)
            ids = torch.cat([ids, nxt[:, None]], dim=1)
            mask = torch.cat([mask, torch.ones_like(nxt[:, None])], dim=1)
            done |= nxt == EOS_ID
            if bool(done.all()):
                break
        return ids


def modello_finto(cfg: dict, use_mask: bool = True):
    torch.manual_seed(cfg["seme"])
    config = modeling.VLConfig(decoder_path="-", vision_path="-", projector_hidden=32,
                               projector_input_norm=cfg["projector_input_norm"], vision_precision=cfg["vision_precision"])
    vision = cpu_job.IdVision(MODEL_TYPE[cfg["encoder"]], "pixel")
    return modeling.LimiteVLForConditionalGeneration(config, StubLMGen(use_mask=use_mask), vision)


def caricatore_finto(make_processor, use_mask: bool = True):
    """carica(cfg) -> (modello finto, processore nell'ordine dell'encoder, informazioni), per il collaudo --finto."""
    def carica(cfg):
        model = modello_finto(cfg, use_mask)
        return model, make_processor(model.patch_order), {"finto": True, "ordine_patch": model.patch_order,
                                                          "norm_proiettore": model.projector.input_norm}
    return carica


# ---------------------------------------------------------------- test

def test_pure():
    rows = [{"id": f"I{i:02d}", "domanda": q, "immagine": f"immagini/I{i:02d}.png"} for i, q in
            enumerate(["qa", "qb", "qc"] * 6)]
    lengths = {r["id"]: 100 + (i * 37) % 50 for i, r in enumerate(rows)}
    g = col.gruppo_generazione(rows, lengths, 8)
    per_q = {q: sorted((lengths[r["id"]], r["id"]) for r in rows if r["domanda"] == q) for q in ("qa", "qb", "qc")}
    check("gruppo di generazione: 8 ID distinti, per ogni domanda il prompt più corto e il più lungo",
          len(g) == len(set(g)) == 8 and all(v[0][1] in g and v[-1][1] in g for v in per_q.values())
          and g == col.gruppo_generazione(rows, lengths, 8), g)
    steps = [{"passo": i, "secondi": s, "esempi": 4, "token_totali": 400, "memoria_picco_byte": m}
             for i, (s, m) in enumerate([(9.0, 5 * 2**30), (1.0, 2**30), (2.0, 2**30), (3.0, 2 * 2**30)])]
    st = col.statistiche_passi(steps, {0})
    check("statistiche: passi di riscaldamento esclusi, mediana e memoria dei passi usati",
          st["passi_usati"] == [1, 2, 3] and st["secondi_mediana"] == 2.0 and st["memoria_picco_gib_max"] == 2.0
          and st["secondi_esclusi"] == {0: 9.0} and st["esempi_al_secondo"] == 2.0, st)
    same = col.confronta_generazioni(["A"], [{"token": [1, 2], "eos": True}], [{"token": [1, 2], "eos": True}])
    diff = col.confronta_generazioni(["A", "B", "C"], [{"token": [1, 2], "eos": True}, {"token": [1, 2], "eos": True},
                                                       {"token": [1, 2], "eos": True}],
                                     [{"token": [1, 3], "eos": True}, {"token": [1, 2, 4], "eos": False},
                                      {"token": [1, 2], "eos": False}])
    check("confronto: uguali; token diverso, uno in più, arresto diverso",
          same[0]["uguali"] and [d["prima_divergenza"] for d in diff] == [1, 2, None] and not any(d["uguali"] for d in diff))


def fake_examples(order: str, pngs: dict):
    proc = tadd.FakeProcessor(order)
    names = sorted(pngs)[:5]
    qs = list(tadd.QUESTION.values())
    return proc, [dati.esempio(proc, pngs[n], qs[i % 3], None, "f1-prefill-vuoto") for i, n in enumerate(names)]


def test_generation(pngs):
    cfg = {**col.CONFIG_COLLAUDO, "encoder": "kanana-tiny", "max_nuovi_token": 6}
    proc, exs = fake_examples("blocks", pngs)
    check("esempi di generazione con prompt di lunghezze diverse", len({len(e) for e in exs}) > 1)
    model = modello_finto(cfg).eval()
    single = [col.genera_ids(model, proc.tokenizer, [e], 6, CPU)[0] for e in exs]
    batch = col.genera_ids(model, proc.tokenizer, exs, 6, CPU)
    cmp = col.confronta_generazioni(list("ABCDE"), single, batch)
    check("generazione: con l'attention mask rispettata la singola è uguale al batch", all(c["uguali"] for c in cmp),
          [(c["id"], c["prima_divergenza"]) for c in cmp if not c["uguali"]])
    dl = col.diagnosi_logit(model, exs, single, list("ABCDE"), CPU, copie=3)
    check("diagnosi dei logit: con l'attention mask rispettata padding e copie non cambiano i logit",
          dl["scarto_max_con_padding"] < 1e-4 and dl["controllo_senza_padding"]["scarto_max_fra_copia_e_singola"] < 1e-4
          and all(not r["argmax_diversi"] for r in dl["per_id"]), (dl["scarto_max_con_padding"], dl["controllo_senza_padding"]))
    broken = modello_finto(cfg, use_mask=False).eval()
    s2 = [col.genera_ids(broken, proc.tokenizer, [e], 6, CPU)[0] for e in exs]
    b2 = col.genera_ids(broken, proc.tokenizer, exs, 6, CPU)
    cmp2 = col.confronta_generazioni(list("ABCDE"), s2, b2)
    div = [(c, e, s) for c, e, s in zip(cmp2, exs, s2) if not c["uguali"]]
    check("generazione: se il decoder ignora il padding la divergenza si vede", len(div) > 0)
    if div:
        c, e, s = div[0]
        k = c["prima_divergenza"]
        m = col.margine(broken, e, s["token"][:k], CPU)
        check("margine: il miglior token nel punto di divergenza è quello della generazione singola",
              k < len(s["token"]) and m["top1"] == s["token"][k] and m["margine"] >= 0, m)
    db = col.diagnosi_logit(broken, exs, s2, list("ABCDE"), CPU, copie=3)
    check("diagnosi dei logit: se il padding entra nel calcolo lo scarto si vede, senza padding no",
          db["scarto_max_con_padding"] > 1e-3 and db["controllo_senza_padding"]["scarto_max_fra_copia_e_singola"] < 1e-4,
          (db["scarto_max_con_padding"], db["controllo_senza_padding"]))


def test_full(sets: Path, tmp: Path):
    check("collaudo: interruzione fuori da un checkpoint rifiutata", tadd.raises(lambda: col.collauda_encoder(
        "siglip2", None, [], {}, [], {}, [], tmp, CPU, "x", passi=6, interruzione=3,
        config={**col.CONFIG_COLLAUDO, "checkpoint_ogni_passi": 2}), ValueError))
    scenes, _ = dati.scene_addestramento(sets / "coppie.jsonl", coppie_per_compito=tadd.PAIRS)
    pngs = dati.carica_png(sets / "png/addestramento.tar", scenes)
    rows = [{"id": f"ID{i:03d}", "immagine": f"immagini/ID{i:03d}.png", "domanda": list(tadd.QUESTION.values())[i % 3]}
            for i in range(6)]
    images = {r["immagine"]: pngs[n] for r, n in zip(rows, sorted(pngs))}
    cfg = {**col.CONFIG_COLLAUDO, "esempi_per_passo": 2, "epoche": 2, "warmup_passi": 2, "max_nuovi_token": 5}
    out = tmp / "collaudo"
    out.mkdir()
    for name in ("siglip2", "kanana-tiny"):
        carica = caricatore_finto(tadd.FakeProcessor)
        res = col.collauda_encoder(name, carica, scenes, pngs, rows, images, [r["id"] for r in rows[:4]], out, CPU,
                                   "prova", passi=6, interruzione=4, config=cfg, log=lambda s: None)
        failed = [k for k, v in res["controlli"].items() if not v]
        check(f"collaudo {name}: tutti i controlli superati", res["esito"] == "conforme" and not failed,
              failed or res.get("errore"))
        t = res.get("tempi", {})
        check(f"collaudo {name}: tentativo interrotto e run distinti nei tempi",
              t and t["tentativi"][0]["interrotto"] and t["tentativi"][0]["passi_scartati"] == [4]
              and t["passi_del_run"] == 6 and res["costi"]["passi_esclusi"] == [0, 4]
              and res["costi"]["passi_usati"] == [1, 2, 3, 5], res.get("costi"))
        lr = res.get("controlli_run", {}).get("loss_passo_rifatto", {})
        check(f"collaudo {name}: il passo rifatto ha la stessa loss su CPU", lr.get("differenza_assoluta") == 0.0, lr)


def test_t1_path():
    """T1 (scripts/pilota1_controlli.py genera_testo): sola domanda, nessuna immagine, prefill del contratto, greedy a batch
    1, testo fino a EOS escluso."""
    import pilota1_controlli as ctl
    from limite_vl.processing import IGNORE, Example

    seen = []

    class TextProcessor:
        tokenizer = tadd.FakeTokenizer()

        def encode(self, messages, images, add_generation_prompt=False, prefill=""):
            seen.append((messages, list(images), add_generation_prompt, prefill))
            ids = [151644] + [1000 + ord(ch) % 200 for ch in messages[0]["content"][0]["text"]] + [151645, 151644]
            ids += [151665, 151666] if prefill == "<think></think>" else []
            return Example(np.asarray(ids, np.int32), np.full(len(ids), IGNORE, np.int32), [], [])

    lm = StubLMGen().eval()
    out = ctl.genera_testo(lm, TextProcessor(), "In which quadrant is point L?", "f1-prefill-vuoto", 5, CPU)
    msg, images, gen, prefill = seen[0]
    check("T1: sola domanda (nessuna immagine), prompt di generazione col prefill del contratto",
          images == [] and gen and prefill == "<think></think>" and [c["type"] for c in msg[0]["content"]] == ["text"])
    check("T1: testo, arresto e token generati al più 5", isinstance(out["testo"], str) and isinstance(out["eos"], bool)
          and 0 <= out["token_generati"] <= 5 and out["token_prompt"] > 0, out)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        sets = tadd.fake_sets(tmp)
        scenes, _ = dati.scene_addestramento(sets / "coppie.jsonl", coppie_per_compito=tadd.PAIRS)
        pngs = dati.carica_png(sets / "png/addestramento.tar", scenes)
        test_pure()
        test_generation(pngs)
        test_full(sets, tmp)
    test_t1_path()
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
