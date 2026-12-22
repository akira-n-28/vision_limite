#!/usr/bin/env python3
"""Test CPU della precisione di inferenza di C3 e delle due loss del trainer.
- matrici bf16 dei proiettori in inferenza (modeling.ProjectorLinearBF16, set_projector_precision): prodotto dei
  fattori bf16, bias float32, percorso fp32 invariato, sostituzione una sola volta, rifiuti dell'adapter; matrici PBF16
  = PF32 arrotondate e resto uguale;
- percorso reale con l'encoder FP32 o BF16 e i proiettori PF32, e con l'encoder BF16 e i proiettori PBF16: dtype dei
  pesi, uscite dell'encoder e TF32, feature float32 al confine uguali all'uscita dell'encoder convertita, norm, ingresso
  di fc1 e uscite in float32, uscita dei proiettori contro il riferimento float64 dalle formule
  (test_f1_precisione_mista.riferimento_float64) coi proiettori PF32; coi PBF16 ogni stadio dal proprio ingresso
  effettivo (test_f1_precisione_mista.scarti_stadi: ingresso di fc1, uscite di fc1 e fc2 sui fattori bf16, GELU), encode_visual,
  reiniezione RMS e residui in float32 con l'encoder BF16 e i proiettori PF32 e PBF16.
- chunked_ce e supervised_chunked_ce contro una formula scalare con derivate analitiche, fra loro su risposte di
  lunghezza variabile e con la testa di Violetto ridotto.
La formula della reiniezione si prova in tests/test_f1_reiniezione_rms.py, i prodotti bf16 del training (precisione
mista) in tests/test_f1_precisione_mista.py. I controlli del confronto PF32/PBF16 (§25.1: config della condizione,
registro degli operatori aten, scarto fra le condizioni, punteggio su predizioni finte, sintesi delle latenze) e quelli
delle definizioni del §24 (tests/test_f1_encoder_bf16.py) si leggono alla revisione 876af14.

Importa torch e transformers: in un job CPU o sul portatile. Su CPU mm con out_dtype non esiste: il prodotto bf16 usa
il ripiego float32 sugli stessi fattori bf16, quindi le moltiplicazioni bf16 → float32 della GPU non sono provate."""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as tF

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import fixture_vl as FV  # noqa: E402
import test_f1_precisione_mista as TPM  # noqa: E402
from limite_vl import modeling, train_utils  # noqa: E402
from limite_vl.generation import left_pad  # noqa: E402

FAILS: list[str] = []


def check(name: str, ok: bool, detail=None) -> None:
    print(("ok   " if ok else "FAIL ") + name + ("" if ok or detail is None else f": {detail}"))
    if not ok:
        FAILS.append(name)


raises = TPM.raises


# ---------------------------------------------------------------- matrici bf16

def test_linear_bf16():
    g = torch.Generator().manual_seed(3)
    lin = torch.nn.Linear(48, 24)
    with torch.no_grad():
        lin.weight.copy_(torch.randn(lin.weight.shape, generator=g))
        lin.bias.copy_(torch.randn(lin.bias.shape, generator=g))
    q = modeling.ProjectorLinearBF16(lin)
    check("ProjectorLinearBF16: matrice bf16 = float32 arrotondata, bias float32 uguale, niente gradiente",
          q.weight.dtype == torch.bfloat16 and torch.equal(q.weight, lin.weight.to(torch.bfloat16))
          and q.bias.dtype == torch.float32 and torch.equal(q.bias, lin.bias)
          and not q.weight.requires_grad and not q.bias.requires_grad
          and (q.in_features, q.out_features) == (48, 24))
    x = torch.randn(2, 5, 48, generator=g)
    with torch.no_grad():
        y = q(x)
    atteso = x.to(torch.bfloat16).double() @ q.weight.double().t() + q.bias.double()
    d = float((y.double() - atteso).norm() / atteso.norm())
    check("ProjectorLinearBF16: uscita float32 (2, 5, 24) = prodotto dei fattori bf16 in float64 più il bias",
          y.dtype == torch.float32 and tuple(y.shape) == (2, 5, 24) and d < 1e-6, d)
    with torch.no_grad():
        y32 = lin(x)
    d32 = float((y32.double() - (x.double() @ lin.weight.detach().double().t() + lin.bias.detach().double())).norm()
                / atteso.norm())
    check("l'arrotondamento bf16 si vede (scarto dal float32 ben sopra quello del float32)",
          float((y - y32).norm() / y32.norm()) > 100 * d32)
    check("serve un nn.Linear con bias", raises(lambda: modeling.ProjectorLinearBF16(torch.nn.Linear(4, 4, bias=False)),
                                                ValueError))


# ---------------------------------------------------------------- encoder BF16 e matrici bf16 dei proiettori

CHIAVI = ("input_ids", "attention_mask", "pixel_values", "pixel_attention_mask", "spatial_shapes")
F32 = "torch.float32"


def modelli():
    """C3 piccolo di tests/test_f1_precisione_mista.py nelle tre condizioni d'inferenza, con lo stesso adapter e lo
    stesso decoder: encoder FP32 e BF16 coi proiettori PF32, encoder BF16 coi proiettori PBF16 (li prepara
    test_precisione_proiettori)."""
    mf, mb, mp = TPM.c3_piccolo("fp32"), TPM.c3_piccolo("bf16"), TPM.c3_piccolo("bf16")
    for m in (mb, mp):
        m.load_state_dict(mf.adapter_state_dict(), strict=False)
    return mf.eval(), mb.eval(), mp.eval()


def percorso(model, batch: dict) -> dict:
    """Un forward senza gradiente con hook: flag TF32 all'ingresso dell'encoder; uscite dell'encoder (dopo la
    post_layernorm per il principale, blocchi dei rami) e dtype della post_layernorm; per proiettore ingresso (feature e
    griglie), ingressi e uscite di fc1 e fc2 (TPM.aggancia_stadi), dtype della norm per patch (uscita di F.layer_norm e
    di γβ) o di block_norm, uscita."""
    v = model.vision
    cat: dict = {"tf32": [], "enc": {}, "pln": {}, "pin": {}, "pout": {}, "stadi": {}, "norm": {}, "bn": {}}

    def uscita(o):
        return (o[0] if isinstance(o, tuple) else o).detach().clone()

    hooks = [v.register_forward_pre_hook(lambda m, a, k: cat["tf32"].append(
                 (bool(torch.backends.cuda.matmul.allow_tf32), bool(torch.backends.cudnn.allow_tf32))), with_kwargs=True),
             v.register_forward_hook(lambda m, a, o: cat["enc"].__setitem__("principale", o.last_hidden_state.detach().clone())),
             v.post_layernorm.register_forward_hook(lambda m, a, o: cat["pln"].update(
                 ingresso=str(a[0].dtype), uscita=str(o.dtype), pesi=str(m.weight.dtype)))]
    for b, _ in model.aux:
        hooks.append(v.encoder.layers[b].register_forward_hook(lambda m, a, o, b=b: cat["enc"].__setitem__(str(b), uscita(o))))
    for k, p in model.projector_modules().items():
        hooks.append(p.register_forward_pre_hook(lambda m, a, k=k: cat["pin"].__setitem__(
            k, (a[0].detach().clone(), a[1].detach().clone()))))
        hooks.append(p.register_forward_hook(lambda m, a, o, k=k: cat["pout"].__setitem__(k, o.detach().clone())))
        hooks += TPM.aggancia_stadi(p, cat["stadi"].setdefault(k, {}))
        if p.norm is not None:
            hooks.append(p.norm.register_forward_hook(lambda m, a, o, k=k: cat["norm"].__setitem__(
                k, {"uscita_layer_norm": str(a[0].dtype), "uscita_affine": str(o.dtype)})))
        if p.block_norm is not None:
            hooks.append(p.block_norm.register_forward_hook(lambda m, a, o, k=k: cat["bn"].__setitem__(
                k, {"ingresso": str(a[0].dtype), "uscita": str(o.dtype), "pesi": str(m.weight.dtype)})))
    try:
        with torch.no_grad():
            model(**{k: batch[k] for k in CHIAVI}, use_cache=True)
    finally:
        for h in hooks:
            h.remove()
    return cat


def test_precisione_proiettori(mb, mp, lotto: dict):
    """API della modalità PBF16 d'inferenza (set_projector_precision) e pesi delle due condizioni, encoder BF16."""
    check("projector_modules: principale e rami 8, 16", sorted(mb.projector_modules()) == ["16", "8", "principale"])
    with torch.no_grad():
        f_prima, r_prima = mb.encode_visual(lotto["pixel_values"], lotto["pixel_attention_mask"], lotto["spatial_shapes"])
    mb.set_projector_precision("fp32")  # nessun effetto
    with torch.no_grad():
        f_dopo, r_dopo = mb.encode_visual(lotto["pixel_values"], lotto["pixel_attention_mask"], lotto["spatial_shapes"])
    check("fp32: percorso storico invariato (set_projector_precision('fp32') non cambia nulla)",
          torch.equal(f_prima, f_dopo) and all(torch.equal(r_prima[d], r_dopo[d]) for d in r_prima)
          and all(isinstance(p.fc1, torch.nn.Linear) for p in mb.projector_modules().values()))
    p = mb.projector
    feat = torch.randn(1, 16, p.fc1.in_features // 4, generator=torch.Generator().manual_seed(1))
    shapes = torch.tensor([[4, 4]])
    with torch.no_grad():
        storico = p.fc2(tF.gelu(p.fc1(p.shuffle(feat, shapes).to(p.fc1.weight.dtype))))
        check("fp32: forward del proiettore = formula storica (cast al dtype delle matrici) bit per bit",
              torch.equal(p(feat, shapes), storico))
    mp.set_projector_precision("bf16")
    mp.set_projector_precision("bf16")  # idempotente
    check("bf16: fc1 e fc2 sostituite in principale e rami, precisione registrata",
          mp.projector_precision == "bf16" and all(isinstance(q.fc1, modeling.ProjectorLinearBF16)
                                                   and isinstance(q.fc2, modeling.ProjectorLinearBF16)
                                                   for q in mp.projector_modules().values()))
    check("bf16: niente ritorno a fp32, precisione sconosciuta rifiutata",
          raises(lambda: mp.set_projector_precision("fp32"), ValueError)
          and raises(lambda: mb.set_projector_precision("fp16"), ValueError))
    with tempfile.TemporaryDirectory() as t:
        check("bf16: save_adapter, set_trainable e caricamento dell'adapter rifiutati",
              raises(lambda: mp.save_adapter(str(Path(t) / "x")), RuntimeError) and not (Path(t) / "x").exists()
              and raises(lambda: mp.set_trainable("f1"), RuntimeError)
              and raises(lambda: mp.load_adapter_state(mb.adapter_state_dict()), RuntimeError))
    sb, sp = mb.state_dict(), mp.state_dict()
    matrici = {f"{pre}{n}.weight" for pre in ("projector.", *(f"aux_projectors.{b}." for b, _ in mb.aux))
               for n in ("fc1", "fc2")}
    altri = [k for k in sb if k not in matrici]
    check("pesi: matrici PBF16 = matrici PF32 arrotondate a bf16; bias, norm, encoder e decoder uguali bit per bit",
          sorted(sb) == sorted(sp) and len(matrici) == 6 and matrici <= set(sb)
          and all(sb[k].dtype == torch.float32 and sp[k].dtype == torch.bfloat16
                  and torch.equal(sp[k], sb[k].to(torch.bfloat16)) for k in matrici)
          and all(sp[k].dtype == sb[k].dtype and torch.equal(sp[k], sb[k]) for k in altri))


def test_percorso(mf, mb, mp, lotto: dict, ex1):
    """Encoder FP32 e BF16 coi proiettori PF32 e BF16 coi PBF16: dtype sul percorso reale, confine, uscite dei
    proiettori contro il riferimento float64 dalle formule, reiniezione e residui."""
    a, b = mf.adapter_state_dict(), mb.adapter_state_dict()
    d32, d16 = dict(mf.language_model.named_parameters()), dict(mb.language_model.named_parameters())
    v32, v16 = dict(mf.vision.named_parameters()), dict(mb.vision.named_parameters())
    check("pesi: stesso adapter e stesso decoder bit per bit, encoder BF16 = encoder FP32 arrotondato a bf16",
          sorted(a) == sorted(b) and all(torch.equal(a[k], b[k]) for k in a)
          and sorted(d32) == sorted(d16) and all(torch.equal(d32[k], d16[k]) for k in d32)
          and sorted(v32) == sorted(v16) and all(torch.equal(v32[k].to(torch.bfloat16), v16[k]) for k in v32))
    cat = {}
    for k, m, dt, pbf16 in (("FP32", mf, torch.float32, False), ("BF16", mb, torch.bfloat16, False),
                            ("BF16-PBF16", mp, torch.bfloat16, True)):
        with FV.reiniezioni(m, lotto, "rms") as esiti:
            cat[k] = c = percorso(m, lotto)
        check(f"{k}: reiniezione RMS e residui float32 nei blocchi 0 e 1", esiti == {0: True, 1: True}, esiti)
        dec = {}
        for q in m.language_model.parameters():
            dec[q.dtype] = dec.get(q.dtype, 0) + q.numel()
        att = (m.vision.config._attn_implementation, m.language_model.config._attn_implementation)
        proj = [(n, q.dtype) for pr in m.projector_modules().values() for n, q in pr.named_parameters()]
        check(f"{k}: pesi dell'encoder in {dt}, dei proiettori in float32 (matrici fc1 e fc2 in bf16 con PBF16), del "
              "decoder in bf16 (≥ 99% degli elementi); attenzione sdpa; vision_precision della condizione",
              {q.dtype for q in m.vision.parameters()} == {dt}
              and all(d == (torch.bfloat16 if pbf16 and n in ("fc1.weight", "fc2.weight") else torch.float32)
                      for n, d in proj) and {"fc1.weight", "norm.weight", "block_norm.weight"} <= {n for n, _ in proj}
              and dec.get(torch.bfloat16, 0) >= 0.99 * sum(dec.values()) and att == ("sdpa", "sdpa")
              and m.config.vision_precision == ("fp32" if dt == torch.float32 else "bf16"), (dec, att))
        check(f"{k}: uscite dell'encoder in {dt}, post_layernorm compresa; TF32 spento durante l'encoder",
              sorted(c["enc"]) == sorted(m.projector_modules()) and all(e.dtype == dt for e in c["enc"].values())
              and c["pln"]["pesi"] == c["pln"]["uscita"] == str(dt)
              and bool(c["tf32"]) and all(t == (False, False) for t in c["tf32"]), (c["pln"], c["tf32"]))
        confine, dtype, stadi, esatti = True, True, {}, {}
        for nome, p in m.projector_modules().items():
            feat, shapes = c["pin"][nome]
            st, out = c["stadi"][nome], c["pout"][nome]
            confine = confine and feat.dtype == torch.float32 and torch.equal(feat, c["enc"][nome].float())
            norm = (c["norm"].get(nome) == {"uscita_layer_norm": F32, "uscita_affine": F32} if p.norm is not None
                    else c["bn"].get(nome) == {"ingresso": F32, "uscita": F32, "pesi": F32})
            dtype = dtype and norm and st["fc1"][0].dtype == out.dtype == torch.float32
            with torch.no_grad():
                esatti[nome] = TPM.rel(out, TPM.riferimento_float64(p, feat, shapes))
                if pbf16:
                    stadi[nome] = dict(TPM.scarti_stadi(p, feat, shapes, st), uscita_uguale_a_fc2=bool(
                        torch.equal(out, st["fc2"][1]) and all(t.dtype == torch.float32 for v in st.values() for t in v)))
                    print(f"     stadi {nome}: " + ", ".join(f"{s} {v:.3g}" for s, v in stadi[nome].items()
                                                         if not isinstance(v, bool)) + f"; dal calcolo esatto {esatti[nome]:.6g}")
        check(f"{k}: feature dei proiettori in float32 al confine, uguali bit per bit all'uscita dell'encoder convertita",
              confine)
        check(f"{k}: norm per patch del principale e block_norm dei rami, ingresso di fc1 e uscite in float32", dtype,
              {q: (c["norm"].get(q), c["bn"].get(q)) for q in m.projector_modules()})
        if pbf16:
            check(f"{k}: principale e rami 8 e 16, ogni stadio dal proprio ingresso effettivo entro 1e-6: ingresso di fc1 = "
                  "formule float64 (norm, γβ, 2x2, padding escluso, block_norm), uscite di fc1 e fc2 = prodotto float64 dei "
                  "fattori bf16 più il bias, ingresso di fc2 = GELU float64 dell'uscita di fc1; tutto float32, uscita del "
                  "proiettore = uscita di fc2; dal calcolo esatto oltre 1e-4",
                  sorted(stadi) == ["16", "8", "principale"]
                  and all(v["uscita_uguale_a_fc2"] and max(x for x in v.values() if not isinstance(x, bool)) < 1e-6
                          for v in stadi.values()) and all(v > 1e-4 for v in esatti.values()), (stadi, esatti))
        else:
            check(f"{k}: uscita del principale e dei rami 8 e 16 = riferimento float64 dalle formule entro 1e-6",
                  sorted(esatti) == ["16", "8", "principale"] and all(v < 1e-6 for v in esatti.values()), esatti)
    check("encoder BF16 diverso da FP32 (non bit per bit)",
          not torch.equal(cat["FP32"]["enc"]["principale"], cat["BF16"]["enc"]["principale"].float()))
    # una sola immagine: l'uscita di encode_visual con l'encoder BF16 è quella dei proiettori sulle feature bf16
    # convertite in float32 (con più immagini encode_visual le raggruppa per lunghezza)
    uno = left_pad([ex1])
    c1 = percorso(mb, uno)
    with torch.no_grad():
        f16, r16 = mb.encode_visual(uno["pixel_values"], uno["pixel_attention_mask"], uno["spatial_shapes"])
        shapes = c1["pin"]["principale"][1]
        atteso = mb.projector(c1["enc"]["principale"].float(), shapes)
        atteso_r = {d: mb.aux_projectors[str(b)](c1["enc"][str(b)].float(), shapes) for b, d in mb.aux}
    check("BF16: encode_visual = proiettori(feature bf16 → float32), uscite float32",
          torch.equal(f16, atteso) and f16.dtype == torch.float32 and sorted(r16) == sorted(atteso_r)
          and all(torch.equal(r16[d], atteso_r[d]) and r16[d].dtype == torch.float32 for d in r16))


# ---------------------------------------------------------------- loss e gradienti

LOSS = (train_utils.chunked_ce, train_utils.supervised_chunked_ce)


def loss_e_gradienti(fn, lm, hidden, labels, chunk, *pesi):
    """Deriva solo rispetto agli stati e agli eventuali pesi in prova, senza accumulare nei parametri condivisi."""
    h = hidden.detach().requires_grad_()
    loss = fn(lm, h, labels, chunk=chunk)
    grad, *dw = torch.autograd.grad(loss, (h, *pesi))
    # Su questi esempi ogni stato supervisionato deve ricevere un gradiente non nullo.
    attivi = grad.any(-1)
    if attivi[:, -1].any() or not torch.equal(attivi[:, :-1], labels[:, 1:] != -100):
        check(f"{fn.__name__}, chunk {chunk}: posizioni del gradiente errate", False, (labels, attivi))
    return loss.detach(), grad, *dw


def test_loss_scalare():
    """Due classi di peso +1 e −1, con la sigmoide di Violetto. Valori attesi scalari senza autograd."""
    w = torch.tensor([[1.], [-1.]], dtype=torch.float64, requires_grad=True)
    lm = SimpleNamespace(_softcapped_logits=lambda h: 23 * torch.sigmoid((h @ w.T + 5) / 7.5))
    h = torch.tensor([[[.25], [.5], [-1.75], [-.5]]], dtype=torch.float64)
    labels = torch.tensor([[1, 0, -100, 1]])

    # Solo gli stati 0 e 2 predicono rispettivamente le classi 0 e 1. La media è su due token.
    attesa, dh, dw = 0., torch.zeros_like(h), torch.zeros_like(w)
    for j, segno in ((0, 1), (2, -1)):
        x = float(h[0, j, 0])
        a, b = [1 / (1 + math.exp(-(v + 5) / 7.5)) for v in (x, -x)]
        odds = math.exp(segno * 23 * (b - a))
        attesa += math.log1p(odds) / 2
        # Derivate rispetto ai due prodotti prima del soft-capping.
        fattore = segno * odds / (1 + odds) * (23 / 7.5) / 2
        da, db = -fattore * a * (1 - a), fattore * b * (1 - b)
        dh[0, j, 0] = da - db
        dw[0, 0] += x * da
        dw[1, 0] += x * db

    for fn in LOSS:
        loss, g, p = loss_e_gradienti(fn, lm, h, labels, 1, w)
        # La CE arrotonda i logit a FP32 (passo circa 1e-6 intorno a 15), anche con testa e stati FP64.
        errori = abs(float(loss) - attesa), float((g - dh).abs().max()), float((p - dw).abs().max())
        check(f"{fn.__name__}: media e derivate analitiche di stati e pesi, prima label esclusa e ultima predetta",
              loss.dtype == torch.float32 and all(e <= 1e-6 for e in errori), errori)
        check(f"{fn.__name__}: testa senza _softcapped_logits rifiutata",
              raises(lambda: fn(object(), h, labels), RuntimeError))


class LMFinto(torch.nn.Module):
    """Testa sintetica addestrabile in FP64 con tanh. Violetto usa invece una sigmoide."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.randn(11, 8, generator=torch.Generator().manual_seed(5), dtype=torch.float64))

    def _softcapped_logits(self, h):
        return 15 * torch.tanh(h @ self.w.T / 15)


def etichette(prompt, risposte, larghezza):
    """Prompt e padding a destra ignorati, risposte di lunghezza variabile."""
    g = torch.Generator().manual_seed(11)
    lab = torch.full((len(prompt), larghezza), -100)
    for i, (a, r) in enumerate(zip(prompt, risposte, strict=True)):
        lab[i, a:a + r] = torch.randint(0, 11, (r,), generator=g)
    return lab


def test_loss_supervisionate():
    lm = LMFinto()
    g = torch.Generator().manual_seed(2)
    hidden = torch.randn(3, 12, 8, generator=g, dtype=torch.float64)
    casi = {"padding e risposte di lunghezza diversa": etichette([3, 5, 2], [4, 1, 7], 12),
            "una riga senza supervisione": etichette([3, 5, 2], [4, 0, 7], 12),
            "ultima label supervisionata": etichette([9, 5, 2], [3, 6, 10], 12)}
    for nome, lab in casi.items():
        for chunk in (1, 2, 3, 2048):
            (la, ga, pa), (lb, gb, pb) = [loss_e_gradienti(fn, lm, hidden, lab, chunk, lm.w) for fn in LOSS]
            # L'ordine della somma può cambiare in FP32. Sulla testa sintetica i gradienti tornano in FP64.
            dl, dh, dw = abs(float(la - lb)), float((ga - gb).abs().max()), float((pa - pb).abs().max())
            check(f"loss: {nome}, blocchi da {chunk}, media e gradienti di stati e testa",
                  dl <= 1e-6 * abs(float(la)) and dh <= 1e-14 and dw <= 1e-14, (dl, dh, dw))

    vuoto = torch.full((3, 12), -100)
    for fn in LOSS:
        for chunk in (2, 2048):
            loss, _ = loss_e_gradienti(fn, lm, hidden, vuoto, chunk)
            check(f"{fn.__name__} senza supervisione, blocchi da {chunk}: loss nulla", loss == 0)

    # Testa reale di Violetto ridotto, prodotto BF16 e sigmoide in FP32.
    lm, _ = FV.componenti()
    lm.train()
    ids = torch.randint(0, 100, (2, 10), generator=g)
    lab = etichette([4, 6], [5, 3], 10)
    with torch.no_grad():
        h = lm.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
        stati = h[:, :-1][lab[:, 1:] != -100]
        z = tF.linear(stati, lm.lm_head.weight).float()
        logits = lm._softcapped_logits(stati)
        check("Violetto: testa oracle_exact BF16 e soft-capping sigmoid in FP32",
              lm.head_precision_mode == "oracle_exact" and h.dtype == lm.lm_head.weight.dtype == torch.bfloat16
              and logits.dtype == torch.float32 and torch.equal(logits, 23 * torch.sigmoid((z + 5) / 7.5)))
    (la, ga), (lb, gb) = [loss_e_gradienti(fn, lm, h, lab, 4) for fn in LOSS]
    check("Violetto: stessa loss e stesso gradiente degli stati",
          abs(float(la - lb)) <= 1e-6 * abs(float(la))
          and float((ga.float() - gb.float()).norm()) <= 1e-5 * float(ga.float().norm()), (float(la), float(lb)))


def main() -> int:
    test_linear_bf16()
    mf, mb, mp = modelli()
    _, ex1, ex2 = FV.lotto_diagnostico()
    lotto = left_pad([ex1, ex2])  # prompt allineati a destra come in generazione, tre immagini
    test_precisione_proiettori(mb, mp, lotto)
    test_percorso(mf, mb, mp, lotto, ex1)
    test_loss_supervisionate()
    test_loss_scalare()
    print(f"\n{'FALLITI: ' + ', '.join(FAILS) if FAILS else 'tutti i controlli superati'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
