#!/usr/bin/env python3
"""Test della precisione mista e del batch di C3 (docs/SCHEDA_PILOTA_1.md §26): protocollo registrato
(limite_vl.f1_precisione_mista); prodotti bf16 dei proiettori con pesi master float32 (modeling.ProjectorLinear,
MatmulBF16Float32, set_projector_matmul) su moduli e su un C3 piccolo; esami degli operatori (proiettore, reiniezione,
backward) su registri reali e finti; gruppi lunghi, microbatch, pesi, padding e accumulo del gradiente; letture; le due
code del collator (§27) con la stessa gestione della GQA: stessa loss e stessi gradienti su un C3 piccolo.

Importa torch e transformers: in un job CPU o sul portatile. Su CPU mm con out_dtype non esiste: il prodotto bf16 usa il
ripiego float32 sugli stessi fattori bf16, quindi le moltiplicazioni bf16 → float32 si controllano solo sulla GPU
(collaudo); qui si controlla che sia proprio quel controllo, e solo quello, a distinguere il ripiego."""
from __future__ import annotations

import contextlib
import copy
import json
import math
import os
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import f1_architetture_3 as FA3  # noqa: E402
import f1_efficienza as FES  # noqa: E402
import f1_precisione_mista as PM  # noqa: E402
import pilota1_addestramento as trainer  # noqa: E402
import test_f1_architetture as TA  # noqa: E402
from limite_vl import f1_efficienza as FE  # noqa: E402
from limite_vl import f1_precisione_mista as M  # noqa: E402
from limite_vl import modeling, provenance, train_utils  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402
from limite_vl.collator import CODA_NUOVA, CODA_STORICA  # noqa: E402

FAILS: list[str] = []
POST = modeling.AUX_NORM_ORDER_DEFAULT
F32, B16 = M.F32, M.B16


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


def rel(x, ref) -> float:
    return float((x.double() - ref.double()).norm() / ref.double().norm())


# ---------------------------------------------------------------- protocollo

def test_protocollo():
    json.dumps(M.CRITERIO)
    check("criterio serializzabile in JSON", True)
    check("config registrata di C3 (sha del §25), loss storica",
          provenance.sha256_file(ROOT / M.CONFIG) == M.CONFIG_SHA256 == FE.CONFIG_SHA256
          and trainer.carica_config(ROOT / M.CONFIG)["vision_precision"] == "fp32")
    check("stato: passo 3.500 del run 32194, stessa cartella del collaudo 32245",
          M.PASSO_STATO == 3500 and M.CHECKPOINT_STATO == FE.CHECKPOINT_LOSS and M.JOB_RUN == 32194
          and sorted(M.STATO_SHA256) == sorted(PM.FILE_STATO))
    locale = ROOT.parent / "rapporti/f1-efficienza-32241-32249/verifica-32241/verifica.json"
    if locale.exists():  # sul Mac: la copia riportata della verifica 32241
        v = json.loads(locale.read_text(encoding="utf-8"))
        check("sha256 dello stato e della verifica 32241 uguali alla copia sul Mac",
              provenance.sha256_file(locale) == M.VERIFICA_32241_SHA256
              and v["loss"]["checkpoint"]["sha256"] == M.STATO_SHA256)
    check("minibatch del punto 1 = quelli del collaudo 32245", M.PASSI == FE.PASSI_LOSS == tuple(range(3500, 3508)))
    std = [s for g in M.GRUPPI_STANDARD for s in g]
    check("gruppi standard: le coppie (2k, 2k + 1) dei minibatch 3.500-3.507", std == list(M.PASSI)
          and all(a % 2 == 0 and b == a + 1 for a, b in M.GRUPPI_STANDARD))
    lunghi = [s for g in M.GRUPPI_LUNGHI for s in g]
    check("gruppi lunghi: 4 coppie (2k, 2k + 1) distinte dalle standard", len(M.GRUPPI_LUNGHI) == M.N_LUNGHI == 4
          and all(a % 2 == 0 and b == a + 1 for a, b in M.GRUPPI_LUNGHI) and not set(lunghi) & set(std)
          and len(set(lunghi)) == 8)
    check("condizioni: RIF = encoder e prodotti FP32, MISTA = encoder BF16 e prodotti bf16",
          M.VISION_PRECISION == {"RIF": "fp32", "MISTA": "bf16"}
          and M.PRODOTTI_PROIETTORI == {"RIF": "fp32", "MISTA": "bf16"}
          and set(M.PRODOTTI_PROIETTORI.values()) <= set(modeling.PROJECTOR_MATMULS))
    check("tempi: riscaldamento separato, giri alternati, caricamento dei dati escluso e misurato a parte",
          M.TEMPI["riscaldamento"] >= 1 and M.TEMPI["giri"] >= 3 and M.TEMPI_BATCH["giri"] >= 3
          and "non comprendono il caricamento" in M.TEMPI["passo"] and "dati" in M.TEMPI_BATCH)
    check("configurazioni del batch: B16, B32F, B32A", M.CONFIG_BATCH == ("B16", "B32F", "B32A")
          and M.ESEMPI_GRUPPO == 2 * M.ESEMPI_MICRO == 32)
    nomi = [g["nome"] for g in PM.gruppi_registrati()]
    check("nomi dei gruppi: S1-S4 standard, L1-L4 lunghi", nomi == ["S1", "S2", "S3", "S4", "L1", "L2", "L3", "L4"])
    check("passi necessari: 8 + 8", PM.passi_necessari() == sorted(set(M.PASSI) | set(lunghi)))


def test_gruppi_lunghi():
    righe = [{"passo": s, "esempi": 16, "token_totali": 16 * L} for s, L in
             enumerate([100, 300, 200, 300, 300, 100, 250, 250, 300, 50, 120, 130])]
    # coppie: k0 (100,300) max 300 somma 400; k1 (200,300) 500; k2 (300,100) 400; k3 (250,250) 250/500;
    #         k4 (300,50) 350; k5 (120,130)
    got = M.gruppi_lunghi(righe, n=4)
    check("gruppi lunghi: massima, poi somma, poi k", got == ((2, 3), (0, 1), (4, 5), (8, 9)), got)
    check("gruppi lunghi: passi mancanti rifiutati", raises(lambda: M.coppie_run(righe[:-2] + righe[-1:]), ValueError))
    c = M.coppie_run(righe)
    check("coppie: lunghezza riempita = token_totali / esempi", c[0]["massima"] == 300 and c[0]["somma"] == 400
          and len(c) == 6)
    run = ROOT.parent / "rapporti/f1-architetture-3-run-32191-32197/run/C/passi.jsonl"
    if run.exists():
        check("gruppi lunghi del run 32194 = registrati (copia sul Mac)",
              provenance.sha256_file(run) == M.PASSI_RUN_SHA256
              and M.gruppi_lunghi(dati.leggi_jsonl(run)) == M.GRUPPI_LUNGHI)


def test_microbatch():
    L = [7, 3, 3, 9, 5, 5, 1, 8] * 4
    corti, lunghi = M.dividi_microbatch(L)
    check("microbatch: 16 + 16, partizione, ordine originale", len(corti) == len(lunghi) == 16
          and sorted(corti + lunghi) == list(range(32)) and corti == sorted(corti) and lunghi == sorted(lunghi))
    check("microbatch: i corti non superano i lunghi", max(L[i] for i in corti) <= min(L[i] for i in lunghi))
    # pareggi: a parità di lunghezza l'indice più piccolo va fra i corti
    L2 = [5] * 32
    check("microbatch: pareggi per posizione", M.dividi_microbatch(L2) == (list(range(16)), list(range(16, 32))))
    check("microbatch: servono 32 esempi", raises(lambda: M.dividi_microbatch([1] * 31), ValueError))
    w = M.pesi_microbatch([30, 90])
    check("pesi: token supervisionati / totale", w == [0.25, 0.75] and math.isclose(math.fsum(w), 1.0))
    check("pesi: nessun token supervisionato rifiutato", raises(lambda: M.pesi_microbatch([0, 0]), ValueError))
    check("padding: righe × massima − somma", M.posizioni_padding([[3, 5], [4, 4, 1], []]) == 2 + 3)
    pad_f = M.posizioni_padding([L])
    pad_a = M.posizioni_padding([[L[i] for i in corti], [L[i] for i in lunghi]])
    check("padding separato dei microbatch ≤ padding unico", pad_a <= pad_f, (pad_a, pad_f))


# ---------------------------------------------------------------- prodotti bf16 con pesi master float32

def test_projector_linear():
    torch.manual_seed(11)
    a = torch.nn.Linear(48, 24)
    torch.manual_seed(11)
    b = modeling.ProjectorLinear(48, 24)
    check("ProjectorLinear: stessa inizializzazione di nn.Linear", torch.equal(a.weight, b.weight)
          and torch.equal(a.bias, b.bias) and b.matmul == "fp32" and isinstance(b, torch.nn.Linear)
          and sorted(dict(b.named_parameters())) == ["bias", "weight"])
    g = torch.Generator().manual_seed(3)
    x = torch.randn(2, 5, 48, generator=g)
    xa, xb = x.clone().requires_grad_(), x.clone().requires_grad_()
    ya, yb = a(xa), b(xb)
    gy = torch.randn(ya.shape, generator=g)
    ya.backward(gy)
    yb.backward(gy)
    check("ProjectorLinear fp32: forward e gradienti uguali bit per bit a nn.Linear",
          torch.equal(ya, yb) and torch.equal(xa.grad, xb.grad) and torch.equal(a.weight.grad, b.weight.grad)
          and torch.equal(a.bias.grad, b.bias.grad))
    b.weight.grad = b.bias.grad = None
    b.matmul = "bf16"
    q = modeling.ProjectorLinearBF16(a)
    xc = x.clone().requires_grad_()
    yc = b(xc)
    with torch.no_grad():
        yq = q(x)
    check("ProjectorLinear bf16: uscita float32 uguale a ProjectorLinearBF16 (stessi fattori)",
          yc.dtype == torch.float32 and torch.equal(yc.detach(), yq))
    yc.backward(gy)
    x2 = x.reshape(-1, 48).to(torch.bfloat16).double()
    w2 = b.weight.detach().to(torch.bfloat16).double()
    g2 = gy.reshape(-1, 24).to(torch.bfloat16).double()
    ey = rel(yc, (x2 @ w2.t() + b.bias.detach().double()).reshape(2, 5, 24))
    egx = rel(xc.grad, (g2 @ w2).reshape(2, 5, 48))
    egw = rel(b.weight.grad, g2.t() @ x2)
    egb = rel(b.bias.grad, gy.reshape(-1, 24).double().sum(0))
    check("ProjectorLinear bf16: uscita, gradiente dell'ingresso e della matrice = float64 sui fattori bf16",
          max(ey, egx, egw) < 1e-6, (ey, egx, egw))
    check("ProjectorLinear bf16: gradiente del bias dal gradiente non arrotondato (somma float32)", egb < 1e-6, egb)
    check("ProjectorLinear bf16: gradienti float32, pesi float32 invariati",
          xc.grad.dtype == b.weight.grad.dtype == b.bias.grad.dtype == torch.float32
          and b.weight.dtype == torch.float32 and torch.equal(b.weight, a.weight))
    d = rel(b.weight.grad, a.weight.grad)
    check("ProjectorLinear bf16: l'arrotondamento si vede nel gradiente della matrice (> 1e-4 da float32)", d > 1e-4, d)
    # accumulo su due chiamate (gruppi dell'encoder): gradiente = somma
    b.weight.grad = None
    x3, x4 = torch.randn(4, 48, generator=g), torch.randn(6, 48, generator=g)
    (b(x3).sum() + 2 * b(x4).sum()).backward()
    ref = (torch.ones(4, 24).to(torch.bfloat16).double().t() @ x3.to(torch.bfloat16).double()
           + (2 * torch.ones(6, 24)).to(torch.bfloat16).double().t() @ x4.to(torch.bfloat16).double())
    check("ProjectorLinear bf16: due chiamate accumulano il gradiente della matrice", rel(b.weight.grad, ref) < 1e-6)
    xn = torch.randn(3, 48, generator=g)
    with torch.no_grad():
        yn = b(xn)
    check("ProjectorLinear bf16: anche senza gradiente", yn.dtype == torch.float32 and tuple(yn.shape) == (3, 24))


def c3_piccolo(vision_precision="fp32"):
    """C3 piccolo con γ e β casuali e fc2 dei rami non nulle (come in test_f1_efficienza), encoder FP32 o BF16, col suo
    decoder (TA.decoder_nuovo), come ogni modello caricato nei job."""
    lm, vis = TA.decoder_nuovo(), TA.componenti()[1]
    v = copy.deepcopy(vis).to(torch.bfloat16 if vision_precision == "bf16" else torch.float32)
    kw = dict(projector_input_norm="layernorm-affine", aux_reinjection="rms", aux_norm_order=POST)
    m = TA.variante("C", lm, v, vision_precision=vision_precision, **kw)
    m.projector = FA3.gamma_beta_casuali(m.projector)
    g = torch.Generator().manual_seed(7)
    for i, (b, _) in enumerate(m.aux):
        pr = FA3.gamma_beta_casuali(m.aux_projectors[str(b)], seme=100 + i)
        with torch.no_grad():
            pr.fc2.weight.copy_(0.05 * torch.randn(pr.fc2.weight.shape, generator=g))
        m.aux_projectors[str(b)] = pr
    return m


def passo(model, batch, cond: str):
    model.set_projector_matmul(M.PRODOTTI_PROIETTORI[cond])
    model.zero_grad(set_to_none=True)
    torch.manual_seed(M.SEME_PASSO)
    out = model(**{k: v for k, v in batch.items() if k != "labels"})
    loss = train_utils.chunked_ce(model.language_model, out.hidden_states, batch["labels"])
    loss.backward()
    return float(loss.detach()), {n: p.grad.detach().clone() for n, p in model.named_parameters()
                                  if p.requires_grad and p.grad is not None}


def test_set_projector_matmul():
    m = c3_piccolo()
    m.set_trainable("f1")
    m.train()
    m.vision.eval()
    strati = [x for p in m.projector_modules().values() for x in (p.fc1, p.fc2)]
    check("C3 piccolo: 6 matrici ProjectorLinear float32 (principale, 8, 16)", len(strati) == 6
          and all(isinstance(x, modeling.ProjectorLinear) and x.weight.dtype == torch.float32 for x in strati)
          and sorted(m.projector_modules()) == ["16", "8", "principale"])
    chiavi = set(m.adapter_state_dict())
    batch, _, _ = TA.lotto_diagnostico()
    l0, g0 = passo(m, batch, M.RIF)
    m.set_projector_matmul("bf16")
    check("set_projector_matmul bf16: tutte le matrici, nessun tensore cambiato",
          m.projector_matmul == "bf16" and all(x.matmul == "bf16" for x in strati)
          and set(m.adapter_state_dict()) == chiavi and all(x.weight.dtype == torch.float32 for x in strati))
    l1, g1 = passo(m, batch, M.MISTA)
    check("MISTA su CPU: loss e gradienti finiti, gradienti float32 su tutti gli addestrabili",
          math.isfinite(l1) and set(g1) == set(g0) == m.adapter_parameter_names()
          and all(bool(torch.isfinite(g).all()) and g.dtype == torch.float32 for g in g1.values()))
    dl = abs(l1 - l0) / abs(l0)
    dg = rel(torch.cat([g1[n].flatten() for n in sorted(g1)]), torch.cat([g0[n].flatten() for n in sorted(g0)]))
    check("MISTA vicina a RIF ma non uguale (prodotti bf16)", 0 < dl < 1e-2 and 0 < dg < 5e-2, (dl, dg))
    l2, g2 = passo(m, batch, M.RIF)
    check("set_projector_matmul reversibile: di nuovo fp32 = RIF bit per bit",
          l2 == l0 and all(torch.equal(g2[n], g0[n]) for n in g0))
    check("set_projector_matmul: valore non ammesso rifiutato", raises(lambda: m.set_projector_matmul("fp16"), ValueError))
    m.eval()
    m.set_projector_precision("bf16")
    check("set_projector_matmul rifiutato dopo set_projector_precision bf16 (solo inferenza)",
          raises(lambda: m.set_projector_matmul("bf16"), RuntimeError))


# ---------------------------------------------------------------- esami degli operatori

def op(nome, ingressi, uscite, forme=None):
    return {"op": nome, "ingressi": ingressi, "uscite": uscite, "forme": forme or [[1]] * len(ingressi)}


def registro_proiettore(p, feat, shapes):
    reg = FES.registro_operatori()
    with torch.no_grad(), reg:
        p(feat, shapes)
    return reg.ops


def test_operatori_proiettore():
    m = c3_piccolo()
    g = torch.Generator().manual_seed(5)
    shapes = torch.tensor([[4, 6], [2, 4]])
    for k, p in m.projector_modules().items():
        feat = torch.randn(2, 24, p.fc1.in_features // 4, generator=g)
        tok = 6 + 2
        fa = [[tok, p.fc1.in_features], [tok, p.fc2.in_features]]
        fm = [list(p.fc1.weight.shape), list(p.fc2.weight.shape)]
        p.fc1.matmul = p.fc2.matmul = "fp32"
        e = M.operatori_proiettore(registro_proiettore(p, feat, shapes), M.RIF, fa, fm)
        check(f"operatori del proiettore {k}, RIF reale su CPU: conforme", e["ok"], e)
        p.fc1.matmul = p.fc2.matmul = "bf16"
        e = M.operatori_proiettore(registro_proiettore(p, feat, shapes), M.MISTA, fa, fm)
        check(f"operatori del proiettore {k}, MISTA su CPU: conversioni, norm e GELU conformi, solo le moltiplicazioni "
              "no (ripiego float32)", e["conversioni_ok"] and e["norm_ok"] and e["gelu_ok"] and not e["moltiplicazioni_ok"]
              and e["norm"] >= 1, e)
        e = M.operatori_proiettore(registro_proiettore(p, feat, shapes), M.RIF, fa, fm)
        check(f"operatori del proiettore {k}: MISTA letto come RIF non è conforme", not e["ok"])
    fa, fm = [[8, 16], [8, 4]], [[4, 16], [2, 4]]
    conv = [op("_to_copy", [F32], [B16], [f]) for f in ([8, 16], [4, 16], [8, 4], [2, 4])]
    base = [op("native_layer_norm", [F32, F32, F32], [F32, F32, F32]), op("mm", [B16, B16], [F32]),
            op("add", [F32, F32], [F32]), op("gelu", [F32], [F32]), op("mm", [B16, B16], [F32]),
            op("add", [F32, F32], [F32]), op("t", [B16], [B16])]
    check("MISTA finto: conforme", M.operatori_proiettore(base + conv, M.MISTA, fa, fm)["ok"])
    check("MISTA finto: una conversione in più non è conforme",
          not M.operatori_proiettore(base + conv + conv[:1], M.MISTA, fa, fm)["ok"])
    check("MISTA finto: forme delle conversioni diverse non conformi",
          not M.operatori_proiettore(base + conv[:3] + [op("_to_copy", [F32], [B16], [[9, 9]])], M.MISTA, fa, fm)["ok"])
    check("MISTA finto: GELU in bf16 non conforme",
          not M.operatori_proiettore([op("gelu", [B16], [B16]) if o["op"] == "gelu" else o for o in base] + conv,
                                     M.MISTA, fa, fm)["ok"])
    check("MISTA finto: norm assente non conforme",
          not M.operatori_proiettore([o for o in base if o["op"] != "native_layer_norm"] + conv, M.MISTA, fa, fm)["ok"])
    check("MISTA finto: moltiplicazione con uscita bf16 non conforme",
          not M.operatori_proiettore([op("mm", [B16, B16], [B16]) if o["op"] == "mm" else o for o in base] + conv,
                                     M.MISTA, fa, fm)["ok"])
    rif = [op("native_layer_norm", [F32] * 3, [F32] * 3), op("addmm", [F32] * 3, [F32]), op("gelu", [F32], [F32]),
           op("addmm", [F32] * 3, [F32])]
    check("RIF finto: conforme; con un'uscita bf16 no", M.operatori_proiettore(rif, M.RIF, fa, fm)["ok"]
          and not M.operatori_proiettore(rif + conv[:1], M.RIF, fa, fm)["ok"])
    check("condizione sconosciuta rifiutata", raises(lambda: M.operatori_proiettore(rif, "X", fa, fm), ValueError))


def test_operatori_reiniezione():
    g = torch.Generator().manual_seed(9)
    h = torch.randn(10, 32, generator=g).to(torch.bfloat16)
    r = torch.randn(10, 32, generator=g) * 0.01
    reg = FES.registro_operatori()
    with reg:
        out = modeling.reinjection_sum(h, r, "rms")
    e = M.operatori_reiniezione(reg.ops)
    check("reiniezione rms reale: RMS e somma float32, un solo arrotondamento", e["ok"] and out.dtype == torch.bfloat16, e)
    reg = FES.registro_operatori()
    with reg:
        modeling.reinjection_sum(h, r, "diretta")
    check("reiniezione diretta: manca l'RMS, non conforme", not M.operatori_reiniezione(reg.ops)["ok"])
    finto = [op("_to_copy", [B16], [F32]), op("pow", [F32], [F32]), op("mean", [F32], [F32]), op("sqrt", [F32], [F32]),
             op("mul", [F32, F32], [F32]), op("add", [B16, B16], [B16]), op("_to_copy", [F32], [B16])]
    check("reiniezione finta con la somma in bf16: non conforme", not M.operatori_reiniezione(finto)["ok"])
    finto2 = [op("_to_copy", [B16], [F32]), op("pow", [F32], [F32]), op("_to_copy", [F32], [B16]),
              op("mean", [F32], [F32]), op("sqrt", [F32], [F32]), op("mul", [F32, F32], [F32]),
              op("add", [F32, F32], [F32]), op("_to_copy", [F32], [B16])]
    check("reiniezione finta con due arrotondamenti: non conforme", not M.operatori_reiniezione(finto2)["ok"])


def test_backward():
    lin = modeling.ProjectorLinear(16, 8)
    x = torch.randn(5, 16, requires_grad=True)
    regs = {}
    for cond in M.CONDIZIONI:
        lin.matmul = M.PRODOTTI_PROIETTORI[cond]
        lin.zero_grad(set_to_none=True)
        y = lin(x)
        reg = FES.registro_operatori()
        with reg:
            y.sum().backward()
        regs[cond] = M.moltiplicazioni_backward(reg.ops)
    check("backward reale su CPU: RIF 2 moltiplicazioni float32 per matrice", regs[M.RIF]["float32"] == 2
          and regs[M.RIF]["totale"] == 2, regs)
    fin = {"RIF": {"bf16_float32": 0, "float32": 24, "totale": 30}, "MISTA": {"bf16_float32": 24, "float32": 0, "totale": 30}}
    check("backward differenziale: 12 per chiamata, 2 chiamate", M.backward_differenziale(fin["RIF"], fin["MISTA"], 2)["ok"])
    check("backward differenziale: una moltiplicazione in più non è conforme",
          not M.backward_differenziale(fin["RIF"], {**fin["MISTA"], "bf16_float32": 25, "totale": 31}, 2)["ok"])
    check("backward differenziale: chiamate sbagliate non conformi",
          not M.backward_differenziale(fin["RIF"], fin["MISTA"], 1)["ok"])
    check("firme: viste escluse, conteggi per operatore e dtype",
          M.conteggio_firme([op("mm", [B16, B16], [F32]), op("mm", [B16, B16], [F32]), op("t", [F32], [F32])])
          == {"mm|torch.bfloat16,torch.bfloat16|torch.float32": 2})


# ---------------------------------------------------------------- batch: lotti, accumulo, letture

def esempi_finti(n=32, seme=0):
    proc = TA.ProcessoreFinto()
    out = []
    for i in range(n):
        h, w = [(32, 32), (32, 64), (64, 64), (64, 96)][(i * 7 + seme) % 4]
        out.append(dati.esempio(proc, TA.png(h, w, i + 10 * seme), "Where is L?" + " x" * (i % 5),
                                "first" if i % 3 else "the second answer", "f1-prefill-vuoto"))
    return proc, out


def test_lotti_e_accumulo():
    proc, ex = esempi_finti()
    nomi = [f"s{i}" for i in range(32)]
    by_name = {n: {"domanda": None, "risposta": None} for n in nomi}
    # gruppo_lotti costruisce gli esempi dai PNG: qui li sostituisce con quelli già pronti
    reale = dati.esempio
    dati.esempio = lambda processor, data, domanda, risposta, contratto: ex[data]
    try:
        g = {cfg: PM.gruppo_lotti(None, proc, {n: i for i, n in enumerate(nomi)}, by_name, nomi, {"contratto": None},
                                  torch.device("cpu"), cfg) for cfg in M.CONFIG_BATCH}
    finally:
        dati.esempio = reale
    L = [len(e) for e in ex]
    d = {cfg: PM.descrivi_lotti(g[cfg]) for cfg in M.CONFIG_BATCH}
    check("lotti: B16 due da 16, B32F uno da 32, B32A due da 16", d["B16"]["righe"] == [16, 16]
          and d["B32F"]["righe"] == [32] and d["B32A"]["righe"] == [16, 16])
    check("lotti: padding contato = tensori", all(d[c]["padding"] == d[c]["padding_dai_tensori"] for c in M.CONFIG_BATCH),
          {c: (d[c]["padding"], d[c]["padding_dai_tensori"]) for c in M.CONFIG_BATCH})
    check("lotti: B32A con meno padding di B32F, stessi token supervisionati",
          d["B32A"]["padding"] <= d["B32F"]["padding"] and sum(d["B32A"]["supervisionati"]) == sum(d["B32F"]["supervisionati"])
          == sum(d["B16"]["supervisionati"]), (d["B32A"]["padding"], d["B32F"]["padding"]))
    check("lotti: B32A = dividi_microbatch delle lunghezze", g["B32A"]["parti"] == list(M.dividi_microbatch(L))
          and d["B32A"]["lunghezza"] == [max(L[i] for i in p) for p in g["B32A"]["parti"]])
    # accumulo: B32A pesato = B32F (loss e gradienti) sul C3 piccolo, prodotti fp32 e bf16
    m = c3_piccolo()
    m.set_trainable("f1")
    m.train()
    m.vision.eval()
    params = [p for p in m.parameters() if p.requires_grad]
    for cond in M.CONDIZIONI:
        m.set_projector_matmul(M.PRODOTTI_PROIETTORI[cond])
        m.zero_grad(set_to_none=True)
        torch.manual_seed(M.SEME_PASSO)
        b = g["B32F"]["lotti"][0]
        out = m(**{k: v for k, v in b.items() if k != "labels"})
        lf = train_utils.chunked_ce(m.language_model, out.hidden_states, b["labels"])
        lf.backward()
        gf = [p.grad.clone() for p in params]
        m.zero_grad(set_to_none=True)
        pesi = M.pesi_microbatch(d["B32A"]["supervisionati"])
        la = 0.0
        for bb, w in zip(g["B32A"]["lotti"], pesi):
            torch.manual_seed(M.SEME_PASSO)
            o = m(**{k: v for k, v in bb.items() if k != "labels"})
            l_i = train_utils.chunked_ce(m.language_model, o.hidden_states, bb["labels"])
            (l_i * w).backward()
            la += float(l_i) * w
        ga = [p.grad.clone() for p in params]
        dg = rel(torch.cat([x.flatten() for x in ga]), torch.cat([x.flatten() for x in gf]))
        check(f"accumulo {cond}: loss pesata sui token supervisionati = loss di B32F, gradienti uguali entro bf16",
              abs(la - float(lf)) <= 1e-3 * abs(float(lf)) and dg < 2e-2, (la, float(lf), dg))


def passo_stessa_gqa(model, batch):
    """passo in RIF con K e V ripetuti su tutte le teste in ogni attenzione del decoder, come con la coda storica
    (use_gqa_in_sdpa di transformers → False: repeat_kv anche senza maschera). Restituisce anche, per ogni chiamata, se
    l'attenzione riceve una maschera esplicita. use_gqa_in_sdpa torna l'originale anche dopo un'eccezione."""
    import transformers.integrations.sdpa_attention as TS

    maschere, originale = [], TS.use_gqa_in_sdpa

    def kv_ripetuti(attention_mask, key):
        maschere.append(attention_mask is not None)
        return False

    TS.use_gqa_in_sdpa = kv_ripetuti
    try:
        return (*passo(model, batch, M.RIF), maschere)
    finally:
        TS.use_gqa_in_sdpa = originale


def test_coda_stessa_gqa():
    """Code storica e nuova di trainer.collate (PackedCollator, scheda §27) sul C3 piccolo con la stessa gestione della
    GQA: stessa loss e stessi gradienti dei parametri addestrabili, bit per bit su CPU. Con la gestione di default la
    coda nuova, senza maschera, passa la GQA al kernel (enable_gqa) e la storica ripete K e V: i gradienti differiscono
    per la somma del gruppo in bf16 fuori dal kernel (1,46e-2 relativo qui, torch 2.11) e sulla GPU cambia il kernel
    (§27.1-27.3), quindi lì l'identità non si chiede."""
    import transformers.integrations.sdpa_attention as TS

    _, ex = esempi_finti(n=4)
    code = (CODA_STORICA, CODA_NUOVA)
    lotti = {c: {k: v for k, v in trainer.collate(ex, coda=c).items() if torch.is_tensor(v)} for c in code}
    st, nu = lotti[CODA_STORICA], lotti[CODA_NUOVA]
    lung, L = [len(e) for e in ex], st["input_ids"].shape[1]
    ps, pn = st["position_ids"], nu["position_ids"]
    check("coda: esempi di lunghezza diversa, righe con la coda di padding", len(set(lung)) > 1 and min(lung) < L, lung)
    check("coda: le due code cambiano solo le position_ids, in ogni coda di padding",
          st.keys() == nu.keys() and all(torch.equal(st[k], nu[k]) for k in st if k != "position_ids")
          and all(torch.equal(ps[r, :n], pn[r, :n]) and (n == L or not torch.equal(ps[r, n:], pn[r, n:]))
                  for r, n in enumerate(lung)))
    m = c3_piccolo()
    m.set_trainable("f1")
    m.train()
    m.vision.eval()
    originale = TS.use_gqa_in_sdpa
    (l_s, g_s, m_s), (l_n, g_n, m_n) = (passo_stessa_gqa(m, lotti[c]) for c in code)
    n_layer = m.language_model.config.num_hidden_layers
    check("coda: attenzione del decoder con maschera esplicita in ogni layer con la storica, mai con la nuova; "
          "use_gqa_in_sdpa ripristinata", m_s == [True] * n_layer and m_n == [False] * n_layer
          and TS.use_gqa_in_sdpa is originale, (sum(m_s), len(m_s), sum(m_n), len(m_n)))
    addestrabili = {n for n, p in m.named_parameters() if p.requires_grad}
    check("coda: un gradiente non nullo per ogni parametro addestrabile",
          addestrabili and g_s.keys() == g_n.keys() == addestrabili and all(bool(g.any()) for g in g_s.values()),
          sorted(addestrabili ^ g_s.keys()))
    diversi = sorted(k for k in g_s if not torch.equal(g_s[k], g_n[k]))
    norma = sum(float(g.double().norm()) ** 2 for g in g_s.values()) ** 0.5
    print(f"     stessa GQA: loss {l_s!r} con la storica, {l_n!r} con la nuova; {len(g_s)} gradienti, "
          f"norma {norma:.6e}, diversi fra le code {len(diversi)}")
    check("coda, stessa GQA: loss e gradienti dei parametri addestrabili identici fra storica e nuova",
          l_s == l_n and not diversi, (l_s, l_n, diversi))


def test_letture():
    s = PM.scenari_letture()
    for k, v in s.items():
        check(f"lettura su scenario noto: {k}", v["ok"], v)
    lb = M.lettura_batch({"B16": {"esempi_s": 20.0, "ampiezza_esempi_s": 0.1, "gruppi_completati": 8, "gruppi": 8,
                                  "picco_allocato": 1},
                          "B32F": {"esempi_s": None, "ampiezza_esempi_s": None, "gruppi_completati": 0, "gruppi": 8,
                                   "picco_allocato": 0},
                          "B32A": {"esempi_s": 25.0, "ampiezza_esempi_s": 0.1, "gruppi_completati": 8, "gruppi": 8,
                                   "picco_allocato": 1}}, 100)
    check("lettura: B32F mai completato, B32A proposto", lb["scelta"] == "B32A" and lb["batch"] == 32
          and not lb["valutazione"]["B32F"]["eseguibile"])
    t = {"RIF": {"mediana_s": 1.0, "ampiezza_s": 0.01}, "MISTA": {"mediana_s": 0.8, "ampiezza_s": 0.02}}
    lp = M.lettura_precisione(t, {"RIF": 10.0, "MISTA": 7.0})
    check("lettura della precisione: guadagno, accelerazione, esempi al secondo, memoria",
          math.isclose(lp["guadagno_s"], 0.2) and math.isclose(lp["accelerazione"], 1.25) and lp["distinguibile"]
          and math.isclose(lp["esempi_al_secondo"]["MISTA"], 20.0) and lp["risparmio_memoria_byte"] == 3.0)
    c = PM.confronto([1.0, 1.1, 1.0], [2.0, 2.0, 2.1], ("A", "B"))
    check("confronto di scalari: fra e entro relativi", math.isclose(c["fra_mediana"], 1.0)
          and math.isclose(c["entro_A_max"], 0.1, rel_tol=1e-9))
    u = [[torch.ones(3)], [torch.ones(3)]]
    v = [[2 * torch.ones(3)], [2 * torch.ones(3)]]
    c = PM.confronto(u, v, ("A", "B"))
    check("confronto di tensori: distanza relativa e coseno", math.isclose(c["fra_mediana"], 1.0)
          and math.isclose(c["coseno"], 1.0) and c["rapporto_fra_entro"] is None)
    gr = PM.per_gruppo(["projector.fc1.weight", "aux_projectors.8.fc1.weight", "vision_token_embeds"],
                       [torch.ones(1), torch.ones(2), torch.ones(3)])
    check("aggiornamento per proiettore: principale, rami, delimitatori, proiettori insieme",
          sorted(gr) == ["8", "delimitatori", "principale", "proiettori"] and len(gr["proiettori"]) == 2)


# ---------------------------------------------------------------- collaudo finto (cmd_collaudo per intero su CPU)

CONTROLLI_SOLO_GPU = {
    "percorso_e_dtype_MISTA": "su CPU mm con out_dtype non esiste: i prodotti bf16 usano il ripiego float32",
    "backward_solo_prodotti_dei_proiettori_diversi": "stesso motivo, nel backward",
    "riproduzione_del_passo_3500_del_run": "loss e norma del run 32194 non si riproducono col modello piccolo"}


class Sostituzioni:
    """Attributi di moduli sostituiti per la durata di un test e poi ripristinati."""

    def __init__(self):
        self.vecchi = []

    def __call__(self, obj, nome, valore):
        self.vecchi.append((obj, nome, getattr(obj, nome)))
        setattr(obj, nome, valore)

    def ripristina(self):
        for obj, nome, v in reversed(self.vecchi):
            setattr(obj, nome, v)


def esempio_finto(proc, i: int, lungo: bool):
    h, w = ((64, 96), (64, 64))[i % 2] if lungo else ((32, 32), (32, 64), (64, 64))[i % 3]
    risposta = "the answer is" + " long" * (i % 3) if lungo else ("first" if i % 2 else "ok")
    return dati.esempio(proc, TA.png(h, w, 1000 + i), "Where is L?" + " x" * (i % 3), risposta, "f1-prefill-vuoto")


def test_collaudo_finto(tmp: Path):
    import os

    from limite_vl.processing import IGNORE, IMAGE_PAD_ID
    import f1_encoder_bf16 as EB

    sub = Sostituzioni()
    try:
        # protocollo ridotto: un gruppo standard e uno lungo, meno ripetizioni e giri
        sub(M, "PASSI", (3500, 3501))
        sub(M, "GRUPPI_STANDARD", ((3500, 3501),))
        sub(M, "GRUPPI_LUNGHI", ((2910, 2911),))
        sub(M, "RIPETIZIONI", 2)
        sub(M, "RIPETIZIONI_BATCH", 2)
        sub(M, "TEMPI", {**M.TEMPI, "riscaldamento": 1, "giri": 2})
        sub(M, "TEMPI_BATCH", {**M.TEMPI_BATCH, "giri": 2})
        sub(PM, "DISPOSITIVO", "cpu")
        lotto, _, _ = TA.lotto_diagnostico()  # prima di sostituire dati.esempio
        sub(os, "environ", {**os.environ, "SLURM_JOB_ID": "finto"})
        base, _ = EB.config_base()
        proc = TA.ProcessoreFinto()
        passi = PM.passi_necessari()
        lunghi = {s for g in M.GRUPPI_LUNGHI for s in g}
        nomi, esempi = {}, {}
        for s in passi:
            nomi[s] = [f"p{s}-{j}" for j in range(16)]
            for j, n in enumerate(nomi[s]):
                esempi[n] = esempio_finto(proc, j + s, s in lunghi)
        righe = {}
        for s in passi:
            b = trainer.collate([esempi[n] for n in nomi[s]])
            righe[s] = {"passo": s, "esempi": 16, "token_totali": int(b["input_ids"].numel()),
                        "token_con_label": int((b["labels"] != IGNORE).sum()),
                        "token_immagine": int((b["input_ids"] == IMAGE_PAD_ID).sum()), "loss": 1.0,
                        "norma_gradiente": 1.0}
        scene = [{"scena": n, "domanda": "q", "risposta": "r"} for s in passi for n in nomi[s]]
        sub(PM, "minibatch_run", lambda dati_dir, run, cfg, ps: {
            "scene": scene, "lotti": {s: nomi[s] for s in ps}, "passi": {s: righe[s] for s in ps},
            "righe_passi": list(righe.values()), "ok": True})
        sub(dati, "carica_png", lambda tar, servono: {x["scena"]: x["scena"] for x in servono})
        sub(dati, "esempio", lambda processor, data, domanda, risposta, contratto: esempi[data])
        # modello e stato: C3 piccolo, ottimizzatori della config dopo un passo
        m = c3_piccolo()
        m.set_trainable("f1")
        trainable = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
        opt, sched, _ = trainer.costruisci_ottimizzatore(base, trainable, M.PASSI_TOTALI_RUN, torch.device("cpu"))
        torch.manual_seed(0)
        out = m(**{k: v for k, v in lotto.items() if k != "labels"})
        train_utils.chunked_ce(m.language_model, out.hidden_states, lotto["labels"]).backward()
        opt.step()
        sched.step()
        ck = tmp / "ck"
        ck.mkdir()
        torch.save({"ottimizzatore": opt.state_dict(), "schedule": sched.state_dict(), "passo": 3500}, ck / "stato.pt")
        (ck / "vl_adapter.safetensors").write_bytes(b"adapter finto")
        (ck / "vl_config.json").write_text("{}")
        sub(M, "STATO_SHA256", {f: provenance.sha256_file(ck / f) for f in PM.FILE_STATO})
        m.zero_grad(set_to_none=True)
        stato_m = copy.deepcopy(m.state_dict())

        def modello_reale(cfg, device, adapter=None, controlla_blocco=True):
            mm = c3_piccolo()
            mm.load_state_dict(stato_m)
            vero = mm.forward
            lung_l = max(len(esempi[n]) for s in sorted(lunghi) for n in nomi[s])

            def forward(*a, **kw):  # esaurimento di memoria simulato: B32F sul gruppo lungo
                ids = kw["input_ids"]
                if ids.shape[0] == 32 and ids.shape[1] == lung_l:
                    raise torch.OutOfMemoryError("CUDA out of memory (simulato)")
                return vero(*a, **kw)

            mm.forward = forward
            return mm, proc, {"snapshot_encoder": "finto"}

        verifica = tmp / "verifica"
        verifica.mkdir()
        provenance.write_new_json(verifica / "gruppi.json", {"gruppi": PM.gruppi_registrati(),
                                                             "lotti": {str(s): nomi[s] for s in passi}})
        provenance.write_new_json(verifica / "verifica.json", {
            "esito": "conforme", "stato": {"sha256": M.STATO_SHA256},
            "gruppi": {"sha256": provenance.sha256_file(verifica / "gruppi.json")}})
        # la torre BF16 è la FP32 del modello arrotondata (come load_vision_tower con dtype bf16)
        def torre_bf16(path, dtype):
            return copy.deepcopy(torre_bf16.fp32).to(dtype).eval()

        def modello_reale_con_torre(*a, **kw):
            mm, pr, info = modello_reale(*a, **kw)
            torre_bf16.fp32 = mm.vision
            return mm, pr, info

        sub(trainer, "modello_reale", modello_reale_con_torre)
        sub(modeling, "load_vision_tower", torre_bf16)
        args = Namespace(verifica=verifica, checkpoint=ck, dati=tmp / "dati", run=tmp / "run", out=tmp / "collaudo")
        with open(tmp / "collaudo-finto.log", "w", encoding="utf-8") as fh, contextlib.redirect_stdout(fh):
            code = PM.cmd_collaudo(args)  # la stampa del collaudo (anche i FAIL attesi su CPU) resta fuori dal log
    finally:
        sub.ripristina()
    res = json.loads((tmp / "collaudo" / "collaudo.json").read_text())
    falliti = sorted(k for k, v in res["controlli"].items() if not v)
    check("collaudo finto: arriva in fondo, falliscono solo i controlli che dipendono dalla GPU",
          code == 1 and set(falliti) <= set(CONTROLLI_SOLO_GPU) and "percorso_e_dtype_MISTA" in falliti, falliti)
    check("collaudo finto: uscite scritte", all((tmp / "collaudo" / f).exists() for f in
                                                ("collaudo.json", "operatori.json", "passi-precisione.jsonl",
                                                 "passi-batch.jsonl", "TABELLA.md")))
    e = res["esami"]
    check("collaudo finto: esame RIF conforme (operatori, dtype, prodotti contro float64, reiniezione)", e["RIF"]["ok"],
          {k: e["RIF"].get(k) for k in ("proiettori_ok", "reiniezione_ok", "prodotti_ok", "encoder", "pesi")})
    check("collaudo finto: esame MISTA, tutto conforme tranne le moltiplicazioni del ripiego",
          e["MISTA"]["reiniezione_ok"] and e["MISTA"]["prodotti_ok"] and e["MISTA"]["encoder"]["ok"]
          and e["MISTA"]["pesi"]["ok"] and all(x["conversioni_ok"] and x["norm_ok"] and x["gelu_ok"]
                                               and not x["moltiplicazioni_ok"]
                                               for v in e["MISTA"]["proiettori"].values() for x in v),
          {k: e["MISTA"].get(k) for k in ("reiniezione_ok", "prodotti_ok")})
    check("collaudo finto: decoder, loss e ottimizzatori uguali fra le condizioni",
          res["controlli"]["decoder_loss_ottimizzatore_uguali_fra_condizioni"])
    es = res.get("esaurimenti_memoria", [])
    check("collaudo finto: esaurimento di B32F sul gruppo lungo registrato, prova continuata con B32A",
          [(x["gruppo"], x["configurazione"]) for x in es] == [("L1", "B32F")]
          and res["tempi_batch"]["B32F"]["gruppi_completati"] == 1
          and res["tempi_batch"]["B32A"]["gruppi_completati"] == 2 and res["controlli"]["tempi_completi_batch"]
          and not res["lettura_batch"]["valutazione"]["B32F"]["eseguibile"], es)
    nb = res["numeri_batch"]
    check("collaudo finto: B32F contro B32A dallo stesso stato sul gruppo standard, loss vicine",
          abs(nb["S1"]["confronto_loss"]["fra_mediana"]) < 2e-2 and nb["L1"]["solo"] == ["B32A"],
          nb["S1"].get("confronto_loss"))
    check("collaudo finto: padding di B32A ≤ B32F per gruppo", all(
        v["B32A"]["padding"] <= v["B32F"]["padding"] for v in res["lotti_gruppi"].values()))
    check("collaudo finto: righe dei tempi complete", len((tmp / "collaudo" / "passi-precisione.jsonl").read_text()
                                                          .splitlines()) == 2 * 2 * 2
          and len((tmp / "collaudo" / "passi-batch.jsonl").read_text().splitlines()) == 2 * (3 + 2))


def main() -> int:
    test_protocollo()
    test_gruppi_lunghi()
    test_microbatch()
    test_projector_linear()
    test_set_projector_matmul()
    test_operatori_proiettore()
    test_operatori_reiniezione()
    test_backward()
    test_lotti_e_accumulo()
    test_coda_stessa_gqa()
    test_letture()
    if os.environ.get("LIMITE_SALTA_COLLAUDI_SIMULATI") == "1":  # verifiche mirate su dtype e accumulo (scheda §26)
        print("collaudo finto saltato (LIMITE_SALTA_COLLAUDI_SIMULATI=1)")
    else:
        with tempfile.TemporaryDirectory() as t:
            test_collaudo_finto(Path(t))
    print(f"\n{'FALLITI: ' + ', '.join(FAILS) if FAILS else 'tutti i controlli superati'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
