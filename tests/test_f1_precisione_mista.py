#!/usr/bin/env python3
"""Test della precisione mista dei proiettori di C3 (docs/SCHEDA_PILOTA_1.md §26) e delle due code del collator con la
stessa gestione della GQA (§27), su moduli reali e su un C3 piccolo:
- ProjectorLinear (modeling): con prodotti "fp32" stessa inizializzazione, forward e gradienti di nn.Linear bit per bit;
  con "bf16" uscita float32 e gradienti dell'ingresso e della matrice uguali al calcolo float64 sugli stessi fattori
  bf16, gradiente del bias dal gradiente non arrotondato, pesi master e gradienti float32, accumulo su più chiamate,
  anche senza gradiente;
- proiettori del C3 piccolo (principale, rami 8 e 16): uscita uguale a un riferimento float64 scritto dalle formule
  (norm per patch o del blocco con i loro γ e β, 2x2 riga per riga, GELU con erf, bias), coi soli fattori dei prodotti
  arrotondati a bf16 per i prodotti "bf16" e senza arrotondamenti per "fp32";
- set_projector_matmul sul C3 piccolo: tutte le matrici dei proiettori, nessun tensore cambiato, loss e gradienti finiti
  e float32 vicini a quelli fp32 ma non uguali, ritorno a fp32 bit per bit, modalità non valide rifiutate;
- code storica e nuova di trainer.collate: con la stessa gestione della GQA stessa loss e stessi gradienti di tutti i
  parametri addestrabili.
La reiniezione RMS si prova in tests/test_f1_reiniezione_rms.py, l'accumulo pesato e la precisione mista nel trainer in
tests/test_accumulo.py e tests/test_ricetta.py. Il protocollo dei job 32263 e 32264, le letture e il collaudo simulato
(scripts/f1_precisione_mista.py e limite_vl.f1_precisione_mista) si leggono alla revisione 7ce1d4b.

Importa torch e transformers: in un job CPU o sul portatile. Su CPU mm con out_dtype non esiste: i prodotti bf16 usano
il ripiego float32 sugli stessi fattori bf16 (prodotti esatti, accumulo float32). Qui si controllano quindi fattori,
uscite e gradienti del ripiego; le moltiplicazioni bf16 -> float32 della GPU non sono provate."""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import f1_architetture_3 as FA3  # noqa: E402
import pilota1_addestramento as trainer  # noqa: E402
import test_f1_architetture as TA  # noqa: E402
from limite_vl import modeling, train_utils  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402
from limite_vl.collator import CODA_NUOVA, CODA_STORICA  # noqa: E402

FAILS: list[str] = []
POST = modeling.AUX_NORM_ORDER_DEFAULT
SEME_PASSO = 20261206  # torch.manual_seed prima di ogni forward, come nei confronti del §25 (f1_efficienza)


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


def riferimento_float64(p, feat, shapes, fattori_bf16: bool):
    """Uscita di un proiettore "rows" 2x2 calcolata in float64 dalle formule, senza il suo forward: LayerNorm per
    patch (con γ e β se affine) o del blocco dopo il 2x2, token riga per riga sulla griglia dei blocchi con le patch del
    blocco riga per riga, GELU esatta con erf, prodotti e bias. Con fattori_bf16 ingresso e matrice di ogni prodotto si
    arrotondano a bf16 e il prodotto resta in float64: il riferimento dei prodotti "bf16"."""
    assert p.order == "rows" and p.merge == 2, (p.order, p.merge)
    f = (lambda x: x.to(torch.bfloat16).double()) if fattori_bf16 else (lambda x: x)

    def ln(x, mod=None):
        var = x.var(-1, unbiased=False, keepdim=True)
        y = (x - x.mean(-1, keepdim=True)) / torch.sqrt(var + modeling.PROJECTOR_NORM_EPS)
        return y if mod is None else y * mod.weight.double() + mod.bias.double()

    token = []
    for i, (h, w) in enumerate(shapes.tolist()):
        x = feat[i, :h * w].double()
        x = x if p.input_norm == "none" else ln(x, p.norm)
        token.append(x.view(h // 2, 2, w // 2, 2, -1).permute(0, 2, 1, 3, 4).reshape(h // 2 * w // 2, -1))
    x = torch.cat(token)
    x = x if p.block_norm is None else ln(x, p.block_norm)
    x = f(x) @ f(p.fc1.weight.double()).T + p.fc1.bias.double()
    x = 0.5 * x * (1 + torch.erf(x / math.sqrt(2)))
    return f(x) @ f(p.fc2.weight.double()).T + p.fc2.bias.double()


def test_proiettori():
    m = c3_piccolo()
    g = torch.Generator().manual_seed(5)
    shapes = torch.tensor([[4, 6], [2, 4]])
    for k, p in m.projector_modules().items():
        feat = torch.randn(2, 24, p.fc1.in_features // 4, generator=g)
        norm = "norm per patch" if p.norm is not None else "norm del blocco"
        with torch.no_grad():
            esatto = riferimento_float64(p, feat, shapes, False)
            arrotondato = riferimento_float64(p, feat, shapes, True)
            p.fc1.matmul = p.fc2.matmul = "fp32"
            y32 = p(feat, shapes)
            p.fc1.matmul = p.fc2.matmul = "bf16"
            y16 = p(feat, shapes)
        e32, e16, d = rel(y32, esatto), rel(y16, arrotondato), rel(y16, esatto)
        check(f"proiettore {k} ({norm}), prodotti fp32: uscita float32 = riferimento float64 entro 1e-6",
              y32.dtype == torch.float32 and e32 < 1e-6, e32)
        check(f"proiettore {k} ({norm}), prodotti bf16: uscita float32 = riferimento float64 coi soli fattori dei "
              "prodotti in bf16 entro 1e-6 (norm, 2x2, GELU e bias in precisione piena); dal calcolo esatto oltre 1e-4",
              y16.dtype == torch.float32 and e16 < 1e-6 and d > 1e-4, (e16, d))


def passo(model, batch, modo: str):
    """Forward e backward di un lotto coi prodotti dei proiettori `modo` ("fp32" o "bf16"); loss e gradienti."""
    model.set_projector_matmul(modo)
    model.zero_grad(set_to_none=True)
    torch.manual_seed(SEME_PASSO)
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
    l0, g0 = passo(m, batch, "fp32")
    m.set_projector_matmul("bf16")
    check("set_projector_matmul bf16: tutte le matrici, nessun tensore cambiato",
          m.projector_matmul == "bf16" and all(x.matmul == "bf16" for x in strati)
          and set(m.adapter_state_dict()) == chiavi and all(x.weight.dtype == torch.float32 for x in strati))
    l1, g1 = passo(m, batch, "bf16")
    check("prodotti bf16 su CPU: loss e gradienti finiti, gradienti float32 su tutti gli addestrabili",
          math.isfinite(l1) and set(g1) == set(g0) == m.adapter_parameter_names()
          and all(bool(torch.isfinite(g).all()) and g.dtype == torch.float32 for g in g1.values()))
    dl = abs(l1 - l0) / abs(l0)
    dg = rel(torch.cat([g1[n].flatten() for n in sorted(g1)]), torch.cat([g0[n].flatten() for n in sorted(g0)]))
    check("prodotti bf16 vicini a fp32 ma non uguali", 0 < dl < 1e-2 and 0 < dg < 5e-2, (dl, dg))
    l2, g2 = passo(m, batch, "fp32")
    check("set_projector_matmul reversibile: di nuovo fp32 = primo passo fp32 bit per bit",
          l2 == l0 and all(torch.equal(g2[n], g0[n]) for n in g0))
    check("set_projector_matmul: valore non ammesso rifiutato", raises(lambda: m.set_projector_matmul("fp16"), ValueError))
    m.eval()
    m.set_projector_precision("bf16")
    check("set_projector_matmul rifiutato dopo set_projector_precision bf16 (solo inferenza)",
          raises(lambda: m.set_projector_matmul("bf16"), RuntimeError))


# ---------------------------------------------------------------- code del collator con la stessa GQA

def esempi_finti(n=32, seme=0):
    proc = TA.ProcessoreFinto()
    out = []
    for i in range(n):
        h, w = [(32, 32), (32, 64), (64, 64), (64, 96)][(i * 7 + seme) % 4]
        out.append(dati.esempio(proc, TA.png(h, w, i + 10 * seme), "Where is L?" + " x" * (i % 5),
                                "first" if i % 3 else "the second answer", "f1-prefill-vuoto"))
    return proc, out


def passo_stessa_gqa(model, batch):
    """passo coi prodotti fp32 e con K e V ripetuti su tutte le teste in ogni attenzione del decoder, come con la coda
    storica (use_gqa_in_sdpa di transformers → False: repeat_kv anche senza maschera). Restituisce anche, per ogni
    chiamata, se l'attenzione riceve una maschera esplicita. use_gqa_in_sdpa torna l'originale anche dopo un'eccezione."""
    import transformers.integrations.sdpa_attention as TS

    maschere, originale = [], TS.use_gqa_in_sdpa

    def kv_ripetuti(attention_mask, key):
        maschere.append(attention_mask is not None)
        return False

    TS.use_gqa_in_sdpa = kv_ripetuti
    try:
        return (*passo(model, batch, "fp32"), maschere)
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


def main() -> int:
    test_projector_linear()
    test_proiettori()
    test_set_projector_matmul()
    test_coda_stessa_gqa()
    print(f"\n{'FALLITI: ' + ', '.join(FAILS) if FAILS else 'tutti i controlli superati'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
