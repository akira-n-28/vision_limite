#!/usr/bin/env python3
"""Test della precisione d'inferenza di C3 e della loss sulle sole posizioni supervisionate (docs/SCHEDA_PILOTA_1.md §§24
e 25), sul C3 piccolo di tests/test_f1_precisione_mista.py:
- protocollo registrato della loss (limite_vl.f1_efficienza): config di training di C3 (encoder FP32), stato e passi,
  letture su scenari noti, tolleranze;
- matrici bf16 dei proiettori in inferenza (modeling.ProjectorLinearBF16, set_projector_precision): prodotto dei
  fattori bf16, bias float32, percorso fp32 invariato, sostituzione una sola volta, rifiuti dell'adapter; matrici PBF16
  = PF32 arrotondate e resto uguale;
- percorso reale con l'encoder FP32 o BF16 e i proiettori PF32, e con l'encoder BF16 e i proiettori PBF16: dtype dei
  pesi, uscite dell'encoder e TF32, feature float32 al confine uguali all'uscita dell'encoder convertita, norm, ingresso
  di fc1 e uscite in float32, uscita dei proiettori contro il riferimento float64 dalle formule
  (test_f1_precisione_mista.riferimento_float64) coi proiettori PF32; coi PBF16 ogni stadio dal proprio ingresso
  effettivo (test_f1_precisione_mista.scarti_stadi: ingresso di fc1, uscite di fc1 e fc2 sui fattori bf16, GELU), con
  una nota informativa sulle decisioni di arrotondamento rispetto al riferimento completo (job 33246); encode_visual;
  reiniezione rms e residui in float32 con l'encoder BF16 e i proiettori PF32 e PBF16;
- train_utils.supervised_chunked_ce contro chunked_ce; diagnosi del collaudo 32245 (testa in float32, confronto dei
  gradienti degli stati, lettura).
La formula della reiniezione si prova in tests/test_f1_reiniezione_rms.py, i prodotti bf16 del training (precisione
mista) in tests/test_f1_precisione_mista.py. I controlli del confronto PF32/PBF16 (§25.1: config della condizione,
registro degli operatori aten, scarto fra le condizioni, punteggio su predizioni finte, sintesi delle latenze) e quelli
delle definizioni del §24 (tests/test_f1_encoder_bf16.py) si leggono alla revisione 876af14.

Importa torch e transformers: in un job CPU o sul portatile. Su CPU mm con out_dtype non esiste: il prodotto bf16 usa
il ripiego float32 sugli stessi fattori bf16, quindi le moltiplicazioni bf16 → float32 della GPU non sono provate."""
from __future__ import annotations

import json
import math
import platform
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as tF

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import f1_architetture_3 as FA3  # noqa: E402
import f1_efficienza as FE  # noqa: E402
import f1_reiniezione_rms as RR  # noqa: E402
import test_f1_architetture as TA  # noqa: E402
import test_f1_precisione_mista as TPM  # noqa: E402
from limite_vl import f1_efficienza as F  # noqa: E402
from limite_vl import modeling, train_utils  # noqa: E402
from limite_vl import riferimento_c3 as R  # noqa: E402
from limite_vl.generation import left_pad  # noqa: E402

FAILS: list[str] = []


def check(name: str, ok: bool, detail=None) -> None:
    print(("ok   " if ok else "FAIL ") + name + ("" if ok or detail is None else f": {detail}"))
    if not ok:
        FAILS.append(name)


def raises(fn, exc) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


# ---------------------------------------------------------------- protocollo della loss

def test_protocollo():
    json.dumps(F.CRITERIO)
    check("criterio serializzabile in JSON, solo la loss", sorted(F.CRITERIO) == ["loss"])
    base, info = FE.config_storica()
    check("config di training di C3 registrata (run 32194, encoder FP32), la stessa di riferimento_c3",
          info == {"file": R.CONFIG, "sha256": R.CONFIG_SHA256, "registrata": True} and base["vision_precision"] == "fp32"
          and F.CRITERIO["loss"]["config"] == {"file": R.CONFIG, "sha256": R.CONFIG_SHA256}, info)
    check("stato della loss: passo 3.500 del run C3, minibatch 3.500-3.507",
          F.CHECKPOINT_LOSS == f"{R.RUN}/checkpoint/passo-003500" and F.PASSI_LOSS == tuple(range(3500, 3508))
          and F.PASSO_AGGIORNAMENTO in F.PASSI_EQUIVALENZA)
    sc = FE.scenari_letture()
    check("letture della loss su scenari noti", len(sc) == 3 and all(v["ok"] for v in sc.values()),
          {k: v for k, v in sc.items() if not v["ok"]})
    check("entro_tolleranza: minimo e fattore", F.entro_tolleranza(1e-6, 0.0, 1e-5) and not F.entro_tolleranza(2e-5, 0.0, 1e-5)
          and F.entro_tolleranza(1.9e-2, 1e-2, 1e-3) and not F.entro_tolleranza(2.1e-2, 1e-2, 1e-3))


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


def ambiente_numerico() -> str:
    """Macchina, CPU (/proc/cpuinfo se c'è), torch, capacità vettoriale, thread e oneDNN: i valori float32 e bf16 dei
    controlli sul percorso dipendono dalla piattaforma."""
    info = Path("/proc/cpuinfo")
    cpu = next((r.split(":", 1)[1].strip() for r in info.read_text().splitlines() if r.startswith("model name")),
               "") if info.exists() else platform.processor()
    return (f"     ambiente numerico: {platform.machine()}, {cpu or platform.processor()}, torch {torch.__version__}, "
            f"capacità CPU {torch.backends.cpu.get_cpu_capability()}, {torch.get_num_threads()} thread, "
            f"oneDNN {torch.backends.mkldnn.is_available()}")


def nota_arrotondamenti(p, feat, shapes, st: dict, uscita, nome: str) -> str:
    """Informazione, non un controllo (diagnosi del job 33246): decisioni di arrotondamento a bf16 del modello, sui suoi
    ingressi float32 di fc1 e fc2, contro quelle del riferimento float64 completo (TPM.riferimento_float64 coi fattori
    bf16, arrotondati da valori float64); per fc2 anche contro la catena float64 che parte dalle decisioni di fc1 del
    modello. Per gli elementi diversi: distanza del valore float64 dal punto medio fra i due bf16 e differenza
    float32 - float64, in ulp float32. Infine lo scarto dell'uscita dal riferimento completo e quello del riferimento
    completo dal riferimento con le decisioni del modello (prodotto float64 sui fattori bf16 dell'ingresso di fc2)."""
    bf = torch.bfloat16
    (x1, _), (x2, _) = st["fc1"], st["fc2"]
    x64 = TPM.ingresso_fc1_float64(p, feat, shapes)
    h64 = TPM.gelu_float64(TPM.prodotto_float64(x64, p.fc1, True))
    completo, decisioni = TPM.prodotto_float64(h64, p.fc2, True), TPM.prodotto_float64(x2, p.fc2, True)
    parti, primo = [], None
    for stadio, mod, rif in (("fc1", x1, x64), ("fc2", x2, h64),
                             ("fc2 dalle decisioni di fc1 del modello", x2,
                              TPM.gelu_float64(TPM.prodotto_float64(x1, p.fc1, True)))):
        diversi = mod.to(bf) != rif.to(bf)
        testo = f"{stadio} {int(diversi.sum())} su {diversi.numel()}"
        if diversi.any():
            primo = primo or (stadio if stadio in ("fc1", "fc2") else None)
            r, a, b = rif[diversi], mod[diversi].to(bf).double(), rif[diversi].to(bf).double()
            ulp = (torch.nextafter(r.float().abs(), torch.tensor(math.inf)) - r.float().abs()).double()
            dist, diff = (r - (a + b) / 2).abs() / ulp, (mod[diversi].double() - r).abs() / ulp
            testo += (f" (dal punto medio {float(dist.min()):.3g}-{float(dist.max()):.3g} ulp, float32 - float64 "
                      f"{float(diff.min()):.3g}-{float(diff.max()):.3g} ulp)")
        parti.append(testo)
    return (f"     nota {nome}: decisioni bf16 diverse dal riferimento float64 completo: {'; '.join(parti)}; primo stadio "
            f"{primo or 'nessuno'}; uscita dal riferimento completo {TPM.rel(uscita, completo):.6g}; riferimento completo "
            f"dal riferimento con le decisioni del modello {TPM.rel(decisioni, completo):.6g}")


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


def test_percorso(mf, mb, mp, lotto: dict):
    """Encoder FP32 e BF16 coi proiettori PF32 e BF16 coi PBF16: dtype sul percorso reale, confine, uscite dei
    proiettori contro il riferimento float64 dalle formule, reiniezione e residui."""
    a, b = mf.adapter_state_dict(), mb.adapter_state_dict()
    d32, d16 = dict(mf.language_model.named_parameters()), dict(mb.language_model.named_parameters())
    v32, v16 = dict(mf.vision.named_parameters()), dict(mb.vision.named_parameters())
    check("pesi: stesso adapter e stesso decoder bit per bit, encoder BF16 = encoder FP32 arrotondato a bf16",
          sorted(a) == sorted(b) and all(torch.equal(a[k], b[k]) for k in a)
          and sorted(d32) == sorted(d16) and all(torch.equal(d32[k], d16[k]) for k in d32)
          and sorted(v32) == sorted(v16) and all(torch.equal(v32[k].to(torch.bfloat16), v16[k]) for k in v32))
    print(ambiente_numerico())
    cat = {}
    for k, m, dt, pbf16 in (("FP32", mf, torch.float32, False), ("BF16", mb, torch.bfloat16, False),
                            ("BF16-PBF16", mp, torch.bfloat16, True)):
        cat[k] = c = percorso(m, lotto)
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
                esatti[nome] = TPM.rel(out, TPM.riferimento_float64(p, feat, shapes, False))
                if pbf16:
                    stadi[nome] = dict(TPM.scarti_stadi(p, feat, shapes, st, True), uscita_uguale_a_fc2=bool(
                        torch.equal(out, st["fc2"][1]) and all(t.dtype == torch.float32 for v in st.values() for t in v)))
                    print(nota_arrotondamenti(p, feat, shapes, st, out, nome))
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
    _, ex1, _ = TA.lotto_diagnostico()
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
    for k, m in (("PF32", mb), ("PBF16", mp)):
        rr = RR.verifica_formula(m, lotto)
        check(f"{k}: reiniezione rms in float32, residui float32", rr["ok"] and rr["modalita"] == "rms"
              and FA3.dtype_residui(m, lotto) == {0: "torch.float32", 1: "torch.float32"})


# ---------------------------------------------------------------- loss sulle posizioni supervisionate

class LMFinto(torch.nn.Module):
    """Testa con soft-capping come Limite (cap · tanh(logit / cap)), in float64."""

    def __init__(self, d=8, v=11, cap=15.0):
        super().__init__()
        self.w = torch.nn.Parameter(torch.randn(v, d, generator=torch.Generator().manual_seed(5), dtype=torch.float64))
        self.cap = cap

    def _softcapped_logits(self, h):
        return self.cap * torch.tanh(h @ self.w.t() / self.cap)


def etichette(lunghezze_prompt, lunghezze_risposta, larghezza, padding=-100):
    """Righe con prompt senza label, risposta con label e padding a destra senza label."""
    g = torch.Generator().manual_seed(11)
    lab = torch.full((len(lunghezze_prompt), larghezza), padding, dtype=torch.long)
    for i, (a, r) in enumerate(zip(lunghezze_prompt, lunghezze_risposta)):
        lab[i, a:a + r] = torch.randint(0, 11, (r,), generator=g)
    return lab


def due_percorsi(model, hidden, labels, chunk):
    out = {}
    for nome, fn in (("tutte", train_utils.chunked_ce), ("supervisionate", train_utils.supervised_chunked_ce)):
        h = hidden.detach().clone().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        loss = fn(model, h, labels, chunk=chunk)
        loss.backward()
        out[nome] = (loss.detach(), h.grad, [p.grad for p in model.parameters()])
    return out


def test_loss_supervisionate():
    lm = LMFinto()
    g = torch.Generator().manual_seed(2)
    hidden = torch.randn(3, 12, 8, generator=g, dtype=torch.float64)
    casi = {"padding e risposte di lunghezza diversa": etichette([3, 5, 2], [4, 1, 7], 12),
            "una riga senza supervisione": etichette([3, 5, 2], [4, 0, 7], 12),
            "label sull'ultima posizione (esclusa dallo shift)": etichette([9, 5, 2], [3, 6, 10], 12)}
    for nome, lab in casi.items():
        for chunk in (1, 2, 3, 2048):
            r = due_percorsi(lm, hidden, lab, chunk)
            (la, ga, pa), (lb, gb, pb) = r["tutte"], r["supervisionate"]
            # la somma della cross-entropy si accumula in float32 in entrambe (logits.float()): ordine diverso, scarto ~1e-7
            ok = (abs(float(la - lb)) <= 1e-6 * abs(float(la)) and float((ga - gb).abs().max()) <= 1e-14
                  and all(x is not None and y is not None and float((x - y).abs().max()) <= 1e-14 for x, y in zip(pa, pb)))
            check(f"loss: {nome}, blocchi da {chunk}: loss (entro l'accumulo float32) e gradienti uguali a chunked_ce", ok,
                  (float(la), float(lb), float((ga - gb).abs().max())))
        sel = (lab[:, 1:] != -100)
        r = due_percorsi(lm, hidden, lab, 2)
        gb = r["supervisionate"][1]
        check(f"loss: {nome}: gradiente nullo sulle posizioni non supervisionate e sull'ultima",
              float(gb[:, :-1][~sel].abs().sum()) == 0.0 and float(gb[:, -1].abs().sum()) == 0.0)
    vuoto = torch.full((3, 12), -100, dtype=torch.long)
    for chunk in (2, 2048):
        r = due_percorsi(lm, hidden, vuoto, chunk)
        (la, ga, pa), (lb, gb, pb) = r["tutte"], r["supervisionate"]
        check(f"loss senza supervisione (blocchi da {chunk}): 0 in entrambi, gradienti presenti e nulli",
              float(la) == 0.0 and float(lb) == 0.0 and gb is not None and float(gb.abs().max()) == 0.0
              and float(ga.abs().max()) == 0.0)
    check("loss: modello senza _softcapped_logits rifiutato",
          raises(lambda: train_utils.supervised_chunked_ce(torch.nn.Linear(2, 2), hidden, casi[
              "padding e risposte di lunghezza diversa"]), RuntimeError))
    uno = torch.ones(3, dtype=torch.float64)
    d = FE.distanze_relative({"tutte": [uno, uno.clone()], "supervisionate": [uno * 1.001]}, 3 ** 0.5)
    check("distanze relative: entro 0, fra 0,001", d["entro"] == 0.0 and abs(d["fra"] - 0.001) < 1e-9
          and not d["uguali_bit_per_bit"])
    # Limite piccolo: testa vera (soft-capping di modeling_limite), stati dal decoder, bf16
    lm_vero, _ = TA.componenti()
    lm_vero.train()
    ids = torch.randint(0, 100, (2, 10), generator=g)
    lab = etichette([4, 6], [5, 3], 10)
    with torch.no_grad():
        h = lm_vero.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
    r = due_percorsi(lm_vero, h, lab, 4)
    (la, ga, _), (lb, gb, _) = r["tutte"], r["supervisionate"]
    check("Limite piccolo: stessa loss e stesso gradiente degli stati (entro l'arrotondamento float32)",
          abs(float(la - lb)) <= 1e-6 * abs(float(la)) and float((ga.float() - gb.float()).norm()) <= 1e-5 * float(ga.float().norm()),
          (float(la), float(lb)))


# ---------------------------------------------------------------- diagnosi del collaudo 32245 (§25.5)

def test_diagnosi_loss():
    one = torch.tensor([1.0], dtype=torch.bfloat16)
    succ = (one.view(torch.int16) + 1).view(torch.bfloat16)
    zero, mzero = torch.tensor([0.0], dtype=torch.bfloat16), torch.tensor([-0.0], dtype=torch.bfloat16)
    tiny = torch.tensor([1e-38], dtype=torch.bfloat16)
    check("ulp bf16: successivo di 1 a 1 ulp, +0 e −0 a 0, simmetrica attorno allo zero",
          int(FE.ulp_bf16(one, succ)) == 1 and int(FE.ulp_bf16(zero, mzero)) == 0
          and int(FE.ulp_bf16(tiny, -tiny)) == 2 * int(FE.ulp_bf16(tiny, zero)) and int(FE.ulp_bf16(one, one)) == 0)
    lab = etichette([3, 5], [4, 6], 12)
    r = FE.righe_supervisionate(lab)
    check("posizioni supervisionate: labels spostate di uno, ultima esclusa",
          torch.equal(r[:, :-1], lab[:, 1:] != -100) and not bool(r[:, -1].any()) and int(r.sum()) == 10)
    # Limite piccolo con la testa vera ("oracle_exact", bf16, 151.680 righe)
    lm_vero, _ = TA.componenti()
    g = torch.Generator().manual_seed(4)
    ids = torch.randint(0, 100, (2, 12), generator=g)
    with torch.no_grad():
        h = lm_vero.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
    righe = FE.righe_supervisionate(lab)
    check("testa del Limite piccolo in modo oracle_exact, bf16", lm_vero.head_precision_mode == "oracle_exact"
          and lm_vero.lm_head.weight.dtype == torch.bfloat16)
    check("replica bf16 della formula della testa uguale bit per bit a _softcapped_logits",
          torch.equal(FE.TestaFormula(lm_vero, "bfloat16")._softcapped_logits(h[righe]),
                      lm_vero._softcapped_logits(h[righe])))
    t32 = FE.TestaFormula(lm_vero, "float32")
    l32 = t32._softcapped_logits(h[righe])
    rif = lm_vero.softcap_a * torch.sigmoid((h[righe].double() @ lm_vero.lm_head.weight.double().t() + lm_vero.softcap_b)
                                           / lm_vero.softcap_c)
    check("testa float32: logit float32 vicini al calcolo float64", l32.dtype == torch.float32
          and float((l32.double() - rif).abs().max()) <= 1e-5, float((l32.double() - rif).abs().max()))
    check("testa: dtype non previsto rifiutato", raises(lambda: FE.TestaFormula(lm_vero, "float16"), ValueError))
    FN = {"tutte": train_utils.chunked_ce, "supervisionate": train_utils.supervised_chunked_ce}

    def gs(p, testa, hh):
        x = hh.clone().requires_grad_(True)
        (gg,) = torch.autograd.grad(FN[p](testa, x, lab), x)
        return gg

    for nome, testa, hh in (("bf16", lm_vero, h), ("float32", t32, h.float())):
        gr = {p: [gs(p, testa, hh) for _ in range(2)] for p in F.PERCORSI_LOSS}
        cs = FE.confronto_stati(gr, righe)
        check(f"confronto degli stati, testa {nome}: zeri fuori dalle posizioni supervisionate, ripetibile, 10 posizioni",
              cs["righe_non_supervisionate_nulle"] and all(cs["ripetibile_bit_per_bit"].values())
              and cs["posizioni_supervisionate"] == 10 and cs["elementi"] == 10 * h.shape[-1], cs)
        if nome == "bf16":
            check("confronto bf16: ulp e istogramma presenti", "ulp_massimo" in cs and "≥4" in cs["ulp_istogramma"], cs)
        else:
            check("confronto float32: distanza entro la soglia registrata",
                  cs["distanza_relativa"] <= F.DIAGNOSI_LOSS["soglia_gradiente_stati_float32"]
                  and "elementi_diversi_dopo_bf16" in cs, cs["distanza_relativa"])
    sporco = {p: [x.clone() for x in gr[p]] for p in F.PERCORSI_LOSS}
    sporco["supervisionate"][0][0, 0, 0] = 1.0  # posizione 0 della riga 0: non supervisionata
    check("confronto degli stati: un valore fuori dalle posizioni supervisionate si vede",
          not FE.confronto_stati(sporco, righe)["righe_non_supervisionate_nulle"])
    sl = F.lettura_diagnosi_loss
    check("lettura della diagnosi: confermata solo con i quattro criteri",
          sl(True, 1e-6, True, True)["ipotesi_confermata"]
          and not sl(False, 1e-6, True, True)["ipotesi_confermata"]
          and not sl(True, 2e-4, True, True)["ipotesi_confermata"]
          and not sl(True, 1e-6, False, True)["ipotesi_confermata"]
          and not sl(True, 1e-6, True, False)["ipotesi_confermata"]
          and sl(True, 1e-4, True, True)["lettura"] == F.LETTURA_DIAGNOSI_LOSS[1])
    check("protocollo della diagnosi: 32245 registrato", F.JOB_LOSS == 32245 and len(F.LOSS_32245_SHA256) == 64
          and F.DIAGNOSI_LOSS["ripetizioni"] == 3)
    def aiuto():
        try:
            FE.main(["diagnosi-loss", "--help"])
        except SystemExit as e:
            return e.code == 0
        return False

    check("sottocomando diagnosi-loss registrato", "diagnosi-loss" in FE.FORMATO and aiuto())


def test_fp64():
    from types import SimpleNamespace

    import pilota1_addestramento as trainer

    # Due classi di peso +1 e -1. Formula scalare e derivata esplicita senza autograd.
    lm = SimpleNamespace(softcap_a=23., softcap_b=5., softcap_c=7.5,
                         lm_head=SimpleNamespace(weight=torch.tensor([[1.], [-1.]], dtype=torch.bfloat16)))
    h = torch.tensor([[[.25], [.5], [-1.75], [-.5]]], dtype=torch.bfloat16)
    lab = torch.tensor([[1, 0, -100, 1]])
    l, g = FE.riferimento_fp64(lm, h, lab)
    attesa, grad = 0., torch.zeros_like(h, dtype=torch.float64)
    for j, segno in ((0, 1), (2, -1)):
        x = float(h[0, j, 0])
        a, b = [1 / (1 + math.exp(-(v + 5) / 7.5)) for v in (x, -x)]
        odds = math.exp(segno * 23 * (b - a))
        attesa += math.log1p(odds) / 2
        grad[0, j, 0] = -segno * 23 / 7.5 * (a * (1 - a) + b * (1 - b)) * odds / (1 + odds) / 2
    check("FP64, formula scalare e derivata su due stati, label iniziale ignorata, ultima predetta, media su due",
          g.dtype == torch.float64 and abs(l - attesa) < 1e-14 and (g - grad).abs().max() < 1e-14, (l, attesa, g, grad))
    vuoto, nullo = FE.riferimento_fp64(lm, h, lab.new_full(lab.shape, -100))
    check("FP64, nessuna label valida", vuoto == 0 and not int(nullo.count_nonzero()))
    errata = lab.clone()
    errata[0, 3] = 0
    le, ge = FE.riferimento_fp64(lm, h, errata)
    check("controprova, cambiare l'ultima label altera loss e solo il gradiente dello stato penultimo",
          le != l and (ge != g).flatten().tolist() == [False, False, True, False])
    misure = {p: [{"v": torch.tensor([x], dtype=torch.float64)} for x in xs]
              for p, xs in (("tutte", [1., 1., 1.]), ("supervisionate", [1.004, 1.001, 1.005]),
                            ("controllo", [1., 2., 3.]))}
    d = FE.confronto_adapter(misure, 1e-3)["globale"]
    check("controprova, il rumore del controllo non alza la soglia e il massimo usa tutte le coppie",
          abs(d["fra"] - .005) < 1e-14 and abs(d["entro"] - .004) < 1e-14 and d["ok"]
          and d["controprova"]["entro"] == 2.)
    misure["supervisionate"][1]["v"].fill_(1.004)
    check("controprova, stessa distanza con rumore interno minore, gradiente respinto e delta ammesso",
          FE.confronto_adapter(misure, 1e-3)["fuori_tolleranza"] == ["v"]
          and not FE.confronto_adapter(misure, 1e-2)["fuori_tolleranza"])

    base, _ = FE.config_storica()
    s = F.PASSO_FP64
    esempi = {"a": dict(domanda="?", risposta="ok", membro="a"), "b": dict(domanda="?", risposta="yes", membro="b")}
    png = {"a": TA.png(32, 32, 1), "b": TA.png(64, 96, 2)}
    res, c = {}, {}
    lotto = FE.lotti_loss(base, TA.ProcessoreFinto(), {"lotti": {s: list(esempi)}}, esempi, png, (s,), "cpu", res)[s]
    fine = res["esempi"][0]["lunghezza"]
    check("3.501 distinto da 3.500, coda storica esplicita, padding riparte da zero",
          s == 3501 and F.PASSO_AGGIORNAMENTO == 3500 and res["coda"] == "storica"
          and fine < lotto["position_ids"].shape[1] and int(lotto["position_ids"][0, fine]) == 0)
    m = TPM.c3_piccolo()
    m.set_trainable("f1")
    m.train()
    m.vision.eval()
    tr = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
    opt, sched, _ = trainer.costruisci_ottimizzatore(base, tr, F.PASSI_TOTALI_RUN, "cpu")
    # Fixture locale con momenti non nulli per entrambi gli ottimizzatori.
    for _, q in tr:
        q.grad = torch.ones_like(q)
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    prima = [q.detach().clone() for _, q in tr]
    with tempfile.TemporaryDirectory() as tmp:
        torch.save({"passo": 3500, "ottimizzatore": opt.state_dict(), "schedule": sched.state_dict()}, Path(tmp) / "stato.pt")
        FE.confronti_fp64(m, lotto, tr, base, Path(tmp), "cpu", res, c)
    check("C3 piccolo, sei backward e tre controlli, NorMuon e AdamW con momenti, schedule e pesi ripristinati",
          all(c.values()) and all(torch.equal(q, t) for (_, q), t in zip(tr, prima)) and len(res["prove"]) == 9
          and res["ottimizzatore"]["lr"] == trainer.lr_per_tensore(opt, tr)
          and res["stati"]["righe_non_supervisionate_nulle"] and res["aggiornamenti"]["globale"]["norma"] > 0
          and set(res["aggiornamenti"]["tensori"]) == set(res["gradienti"]["tensori"]) == set(dict(tr)), c)
    json.dumps(res, allow_nan=False)


def main() -> int:
    test_protocollo()
    test_linear_bf16()
    mf, mb, mp = modelli()
    _, ex1, ex2 = TA.lotto_diagnostico()
    lotto = left_pad([ex1, ex2])  # prompt allineati a destra come in generazione, tre immagini
    test_precisione_proiettori(mb, mp, lotto)
    test_percorso(mf, mb, mp, lotto)
    test_loss_supervisionate()
    test_diagnosi_loss()
    test_fp64()
    print(f"\n{'FALLITI: ' + ', '.join(FAILS) if FAILS else 'tutti i controlli superati'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
