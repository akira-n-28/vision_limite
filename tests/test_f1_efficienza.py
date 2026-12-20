#!/usr/bin/env python3
"""Test dell'efficienza di C3 (docs/SCHEDA_PILOTA_1.md §25): protocollo registrato (limite_vl.f1_efficienza); matrici
dei proiettori in bf16 (modeling.ProjectorLinearBF16, set_projector_precision) su un C3 piccolo con l'encoder BF16;
registro degli operatori; loss sulle sole posizioni supervisionate (train_utils.supervised_chunked_ce) contro
chunked_ce; campione del batching; letture; punteggio e sintesi su chiavi e predizioni finte.

Importa torch e transformers: in un job CPU o sul portatile. Su CPU mm con out_dtype non esiste: il prodotto bf16 usa
il ripiego float32 sugli stessi fattori, quindi il controllo delle moltiplicazioni bf16 → float32 si fa solo sulla GPU
(collaudo)."""
from __future__ import annotations

import copy
import json
import random
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

import torch
import torch.nn.functional as tF

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import f1_architetture_3 as FA3  # noqa: E402
import f1_efficienza as FE  # noqa: E402
import f1_encoder_bf16 as FEB  # noqa: E402
import f1_reiniezione_rms as RR  # noqa: E402
import pilota1_addestramento as trainer  # noqa: E402
import test_f1_architetture as TA  # noqa: E402
import test_f1_architetture_selezione as TSEL  # noqa: E402
import test_f1_continuazione_punteggio as tcp  # noqa: E402
from limite_vl import f1_efficienza as F  # noqa: E402
from limite_vl import f1_encoder_bf16 as E  # noqa: E402
from limite_vl import f1_selezione as S  # noqa: E402
from limite_vl import f1_selezione_3 as S3  # noqa: E402
from limite_vl import f1_valutazione as V  # noqa: E402
from limite_vl import modeling, provenance, train_utils  # noqa: E402

FAILS: list[str] = []
POST = modeling.AUX_NORM_ORDER_DEFAULT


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


# ---------------------------------------------------------------- protocollo

def test_protocollo():
    json.dumps(F.CRITERIO)
    check("criterio serializzabile in JSON", True)
    base = trainer.carica_config(ROOT / F.CONFIG)
    cfg = trainer.valida_config(E.config_condizione(base, F.CONDIZIONE_ENCODER))
    check("config della condizione = quella BF16 del 32238 (sha registrato)", E.sha256_config(cfg) == F.CONFIG_P_SHA256)
    c = FE.controlli_config_p(base, {"sha256": provenance.sha256_file(ROOT / F.CONFIG)}, cfg)
    check("controlli della config tutti veri", all(c.values()), c)
    check("pacchetti: i sette del §24, nessun riservato", F.PACCHETTI == E.PACCHETTI and len(F.PACCHETTI) == 7
          and not any("riservato" in p for p in F.PACCHETTI))
    check("archivio del 32238: un file registrato per pacchetto", sorted(F.ARCHIVIO_P_SHA256) == sorted(F.PACCHETTI))
    check("stesso checkpoint del §24", F.CHECKPOINT == E.CHECKPOINT and F.ADAPTER_SHA256 == E.ADAPTER_SHA256
          and F.PASSO == 3605)
    check("stato della loss: passo 3.500 del run C3, minibatch 3.500-3.507",
          F.CHECKPOINT_LOSS == f"{E.RUN}/checkpoint/passo-003500" and F.PASSI_LOSS == tuple(range(3500, 3508))
          and F.PASSO_AGGIORNAMENTO in F.PASSI_EQUIVALENZA)
    check("quote del campione: 448 esempi, entro le righe di ogni pacchetto",
          F.ESEMPI_CAMPIONE == 448 and all(F.QUOTE_CAMPIONE[p] <= F.RIGHE_PACCHETTO[p] for p in F.PACCHETTI)
          and sorted(F.QUOTE_CAMPIONE) == sorted(F.PACCHETTI))
    check("punteggi attesi del riferimento = condizione BF16 del 32240",
          F.PUNTEGGI_32240_BF16["primario"] == 0.6033193989235002 and F.PUNTEGGI_32240_BF16["plotqa"] == 0.0)
    sc = FE.scenari_letture()
    check("letture su scenari noti", all(v["ok"] for v in sc.values()), {k: v for k, v in sc.items() if not v["ok"]})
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


def c3_piccolo_bf16():
    """C3 piccolo con l'encoder BF16, γ e β casuali, fc2 dei rami non nulle (come in test_f1_encoder_bf16), col suo
    decoder (TA.decoder_nuovo), come ogni modello caricato nei job."""
    lm, vis = TA.decoder_nuovo(), TA.componenti()[1]
    vis16 = copy.deepcopy(vis).to(torch.bfloat16)
    kw = dict(projector_input_norm="layernorm-affine", aux_reinjection="rms", aux_norm_order=POST)
    m = TA.variante("C", lm, vis16, vision_precision="bf16", **kw)
    m.projector = FA3.gamma_beta_casuali(m.projector)
    g = torch.Generator().manual_seed(7)
    for i, (b, _) in enumerate(m.aux):
        pr = FA3.gamma_beta_casuali(m.aux_projectors[str(b)], seme=100 + i)
        with torch.no_grad():
            pr.fc2.weight.copy_(0.05 * torch.randn(pr.fc2.weight.shape, generator=g))
        m.aux_projectors[str(b)] = pr
    return m.eval()


def test_precisione_proiettori():
    from limite_vl.generation import left_pad

    m32 = c3_piccolo_bf16()
    m16 = c3_piccolo_bf16()  # un modello per condizione, ciascuno col suo decoder, come nel job
    m16.load_state_dict(m32.adapter_state_dict(), strict=False)
    check("projector_modules: principale e rami 8, 16", sorted(m32.projector_modules()) == sorted(["principale", "8", "16"]))
    _, ex1, ex2 = TA.lotto_diagnostico()
    lotto = left_pad([ex1, ex2])
    with torch.no_grad():
        f_prima, r_prima = m32.encode_visual(lotto["pixel_values"], lotto["pixel_attention_mask"], lotto["spatial_shapes"])
    m32.set_projector_precision("fp32")  # nessun effetto
    with torch.no_grad():
        f_dopo, r_dopo = m32.encode_visual(lotto["pixel_values"], lotto["pixel_attention_mask"], lotto["spatial_shapes"])
    check("fp32: percorso storico invariato (set_projector_precision('fp32') non cambia nulla)",
          torch.equal(f_prima, f_dopo) and all(torch.equal(r_prima[d], r_dopo[d]) for d in r_prima)
          and all(isinstance(p.fc1, torch.nn.Linear) for p in m32.projector_modules().values()))
    p = m32.projector
    feat = torch.randn(1, 16, p.fc1.in_features // 4, generator=torch.Generator().manual_seed(1))
    shapes = torch.tensor([[4, 4]])
    with torch.no_grad():
        storico = p.fc2(tF.gelu(p.fc1(p.shuffle(feat, shapes).to(p.fc1.weight.dtype))))
        check("fp32: forward del proiettore = formula storica (cast al dtype delle matrici) bit per bit",
              torch.equal(p(feat, shapes), storico))
    m16.set_projector_precision("bf16")
    m16.set_projector_precision("bf16")  # idempotente
    check("bf16: fc1 e fc2 sostituite in principale e rami, precisione registrata",
          m16.projector_precision == "bf16" and all(isinstance(q.fc1, modeling.ProjectorLinearBF16)
                                                    and isinstance(q.fc2, modeling.ProjectorLinearBF16)
                                                    for q in m16.projector_modules().values()))
    check("bf16: niente ritorno a fp32, precisione sconosciuta rifiutata",
          raises(lambda: m16.set_projector_precision("fp32"), ValueError)
          and raises(lambda: m32.set_projector_precision("fp16"), ValueError))
    with tempfile.TemporaryDirectory() as t:
        check("bf16: save_adapter, set_trainable e caricamento dell'adapter rifiutati",
              raises(lambda: m16.save_adapter(str(Path(t) / "x")), RuntimeError) and not (Path(t) / "x").exists()
              and raises(lambda: m16.set_trainable("f1"), RuntimeError)
              and raises(lambda: m16.load_adapter_state(m32.adapter_state_dict()), RuntimeError))
    for k, m in (("PF32", m32), ("PBF16", m16)):
        d = FE.dtype_pesi_p(m, k)
        check(f"{k}: dtype dei pesi (encoder bf16, matrici dei proiettori {F.PRECISIONE_PROIETTORI[k]}, resto float32)",
              d["ok"], d)
    pu = FE.pesi_uguali_p(m32, m16)
    check("pesi: stesso encoder e decoder, matrici PBF16 = PF32 arrotondate, resto uguale", pu["ok"], pu)
    cat = {"PF32": FEB.percorso(m32, lotto), "PBF16": FEB.percorso(m16, lotto)}
    cp = FE.controlli_percorso_p(m32, cat["PF32"], "PF32")
    check("PF32: percorso, confine, norm, fc1, operatori e matrici contro float64", cp["ok"],
          {q: {z: v[z] for z in ("confine_esatto", "dtype_fc1", "scarto_fc1_float64")} | {"esame": {
              z: v["esame"][z] for z in ("matrici", "operatori", "gelu_float32_esatta")}} for q, v in cp["proiettori"].items()})
    ops = cp["proiettori"]["principale"]["esame"]["registro"]
    check("PF32: due moltiplicazioni float32 (addmm) e nessuna uscita bf16 nel registro",
          [o["op"] for o in ops if o["op"] in ("mm", "addmm")] == ["addmm", "addmm"]
          and not any("torch.bfloat16" in o["uscite"] for o in ops), [o["op"] for o in ops])
    cb = FE.controlli_percorso_p(m16, cat["PBF16"], "PBF16")
    tutti = [v["esame"] for v in cb["proiettori"].values()]
    check("PBF16 su CPU: confine, norm, ingresso di fc1, GELU e conversioni come attesi",
          all(v["confine_esatto"] and v["dtype_fc1"] == "torch.float32" and v["scarto_fc1_float64"] <= F.TOLLERANZA_NORM
              for v in cb["proiettori"].values())
          and all(e["gelu_float32_esatta"] and e["operatori"]["conversioni_ok"] and e["operatori"]["norm_ok"]
                  and e["operatori"]["gelu_ok"] and e["uscita_uguale_senza_registro"] for e in tutti),
          [e["operatori"] for e in tutti])
    check("PBF16 su CPU: fc1 e fc2 = prodotto dei fattori bf16 in float64 entro la tolleranza, matrici bf16",
          all(v["scarto_float64"] <= F.TOLLERANZA_MATMUL and v["dtype_matrice"] == "torch.bfloat16"
              and v["dtype_bias"] == "torch.float32" for e in tutti for v in e["matrici"].values()))
    check("PBF16 su CPU: le moltiplicazioni non sono bf16 × bf16 → float32 (ripiego senza mm.dtype; controllo GPU)",
          not any(e["operatori"]["moltiplicazioni_ok"] for e in tutti) and not cb["ok"])
    for k, m in (("PF32", m32), ("PBF16", m16)):
        rr = RR.verifica_formula(m, lotto)
        check(f"{k}: reiniezione rms in float32, residui float32", rr["ok"] and rr["modalita"] == "rms"
              and FA3.dtype_residui(m, lotto) == {0: "torch.float32", 1: "torch.float32"})
    sp = FE.scarto_p(cat["PF32"], cat["PBF16"])
    check("scarto PBF16/PF32: proiettori e logit diversi ma vicini, primo token riportato",
          all(0 < v < 0.05 for v in sp["proiettori"].values()) and 0 <= sp["logit"] < 0.05
          and "uguale" in sp["primo_token"], sp)


def op(nome, ingressi, uscite, forme=None):
    return {"op": nome, "ingressi": ingressi, "uscite": uscite, "forme": forme or [[1]] * len(ingressi)}


def test_operatori_attesi():
    f, b = "torch.float32", "torch.bfloat16"
    norm = [op("native_layer_norm", [f], [f, f, f]), op("mul", [f, f], [f]), op("add", [f, f], [f])]
    rif = norm + [op("t", [f], [f]), op("addmm", [f, f, f], [f]), op("gelu", [f], [f]), op("t", [f], [f]),
                  op("addmm", [f, f, f], [f])]
    forme = [[6, 32], [6, 16]]
    var = norm + [op("_to_copy", [f], [b], [[6, 32]]), op("t", [b], [b]), op("mm", [b, b], [f]), op("add", [f, f], [f]),
                  op("gelu", [f], [f]), op("_to_copy", [f], [b], [[6, 16]]), op("t", [b], [b]), op("mm", [b, b], [f]),
                  op("add", [f, f], [f])]
    check("operatori: riferimento float32 conforme", F.operatori_attesi(rif, "PF32", forme)["ok"])
    check("operatori: variante bf16 conforme", F.operatori_attesi(var, "PBF16", forme)["ok"])
    check("operatori: la variante non passa come riferimento e viceversa",
          not F.operatori_attesi(var, "PF32", forme)["ok"] and not F.operatori_attesi(rif, "PBF16", forme)["ok"])
    conv_w = var[:4] + [op("_to_copy", [f], [b], [[16, 32]])] + var[4:]
    check("operatori: una matrice convertita nel forward è rifiutata", not F.operatori_attesi(conv_w, "PBF16", forme)["ok"])
    out_b = [dict(o, uscite=[b]) if o["op"] == "mm" else o for o in var]
    check("operatori: mm con uscita bf16 rifiutata", not F.operatori_attesi(out_b, "PBF16", forme)["ok"])
    gelu_b = [dict(o, ingressi=[b], uscite=[b]) if o["op"] == "gelu" else o for o in var]
    check("operatori: GELU in bf16 rifiutata", not F.operatori_attesi(gelu_b, "PBF16", forme)["ok"])
    check("operatori: forme delle conversioni diverse rifiutate",
          not F.operatori_attesi(var, "PBF16", [[6, 32], [7, 16]])["ok"])
    rif_b = rif + [op("_to_copy", [f], [b])]
    check("operatori: un'uscita bf16 nel riferimento rifiutata", not F.operatori_attesi(rif_b, "PF32", forme)["ok"])
    check("operatori: condizione sconosciuta", raises(lambda: F.operatori_attesi(rif, "X", forme), ValueError))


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


# ---------------------------------------------------------------- campione del batching e letture

def per_pacchetto_finto(seme=0):
    rng = random.Random(seme)
    out = {}
    for p in F.PACCHETTI:
        n = F.RIGHE_PACCHETTO[p]
        out[p] = [{"id": f"{p}-{i:04d}", "patch": rng.choice([256, 576, 1024, 2304]) + rng.randrange(8),
                   "token_generati": rng.choice([1, 2, 5, 9, 14, 32]), "eos": rng.random() > 0.1} for i in range(n)]
    return out


def test_campione_batch():
    meta = per_pacchetto_finto()
    camp = F.campione_batch(meta)
    check("campione: 448 esempi, quote per pacchetto, nessun ripetuto",
          len(camp) == 448 and all(sum(x["pacchetto"] == p for x in camp) == q for p, q in F.QUOTE_CAMPIONE.items())
          and len({(x["pacchetto"], x["id"]) for x in camp}) == 448)
    check("campione: ripetibile e indipendente dall'ordine dei pacchetti nel dizionario",
          F.campione_batch(meta) == camp and F.campione_batch(dict(reversed(list(meta.items())))) == camp)
    check("campione: i tre terzili di patch e le tre classi di lunghezza in ogni pacchetto",
          all({x["terzile_patch"] for x in camp if x["pacchetto"] == p} == {0, 1, 2}
              and {x["lunghezza"] for x in camp if x["pacchetto"] == p} == {"breve", "media", "lunga"} for p in F.PACCHETTI))
    check("campione: classi di lunghezza dalle uscite (≥ 12 o senza EOS lunga, ≥ 4 media)",
          F.classe_lunghezza({"eos": True, "token_generati": 3}) == "breve"
          and F.classe_lunghezza({"eos": True, "token_generati": 4}) == "media"
          and F.classe_lunghezza({"eos": True, "token_generati": 12}) == "lunga"
          and F.classe_lunghezza({"eos": False, "token_generati": 2}) == "lunga")
    corto = dict(meta)
    corto["elenco-sviluppo"] = meta["elenco-sviluppo"][:10]
    check("campione: righe insufficienti o pacchetti diversi rifiutati",
          raises(lambda: F.campione_batch(corto), ValueError)
          and raises(lambda: F.campione_batch({p: v for p, v in meta.items() if p != "f1-sviluppo"}), ValueError))
    lb = F.lettura_batch({2: {"uguali": 448, "esempi": 448}, 4: {"uguali": 440, "esempi": 448},
                          8: {"uguali": 448, "esempi": 448}}, {1: 2.0, 2: 3.0, 4: 5.0, 8: 7.0})
    check("lettura del batching: batch maggiore equivalente e accelerazione",
          lb["batch_maggiore_equivalente"] == 8 and lb["equivalenti_sul_campione"] == {2: True, 4: False, 8: True}
          and abs(lb["accelerazione_su_batch_1"][8] - 3.5) < 1e-12 and "batch 1 per le valutazioni" in lb["raccomandazione"])
    check("sintesi_giri = S.riassumi_latenza (stessa aggregazione, anche per famiglia)", sintesi_come_riassumi())
    uno = torch.ones(3, dtype=torch.float64)
    d = FE.distanze_relative({"tutte": [uno, uno.clone()], "supervisionate": [uno * 1.001]}, 3 ** 0.5)
    check("distanze relative: entro 0, fra 0,001", d["entro"] == 0.0 and abs(d["fra"] - 0.001) < 1e-9
          and not d["uguali_bit_per_bit"])


def sintesi_come_riassumi() -> bool:
    rng = random.Random(4)
    fam = {f"x{i}": ("geometria" if i % 2 else "grafici") for i in range(6)}
    righe = [{"variante": k, "condizione": k, "giro": g, "id": i, "ripetizione": r, "ttft_s": rng.random(),
              "prefill_s": rng.random()} for k in ("PF32", "PBF16") for g in range(3) for i in fam for r in range(2)]
    a = S.riassumi_latenza(righe, fam)
    b = FE.sintesi_giri(righe, "ttft_s", fam)
    return all(a[k]["ttft_s"][q] == b[k][q] for k in a for q in ("per_giro", "mediana", "ampiezza", "per_famiglia"))


# ---------------------------------------------------------------- punteggio e sintesi su predizioni finte

def scrivi_pacchetti(d: Path, keys: dict, errori: dict, senza_eos: set[str] = frozenset()) -> Path:
    for p in F.PACCHETTI:
        rows = TSEL.predizioni_con_errori(keys[p], errori.get(p, set()))
        for r in rows:
            if r["id"] in senza_eos:
                r.update(eos=False, token_generati=F.MAX_NUOVI_TOKEN, testo="nessuna")
        tcp.scrivi(d / f"{p}-passo-{F.PASSO:06d}.jsonl", rows)
    return d


def test_punteggio_e_sintesi(tmp: Path):
    ck, pk = TSEL.chiavi_complete(tmp)
    keys = V.carica_chiavi(ck, pk)
    strutt = S.struttura(keys)
    coords = strutt[S3.COORDINATE]["grappoli"]
    pag = {k["id"] for k in keys["mm-sviluppo"] if k["compito"] == "pagine/cella"}
    unimer = sorted(k["id"] for k in keys["supplemento-32090"] if k["sorgente"] == "unimer")
    e32 = {"pilota-sviluppo": {g[0] for g in coords[:3]}}
    e16 = {"pilota-sviluppo": {g[1] for g in coords[1:5]}, "mm-sviluppo": pag}
    inf = tmp / "inferenza"
    dirs = {"PF32": scrivi_pacchetti(inf / "PF32" / "predizioni", keys, e32, set(unimer[:2])),
            "PBF16": scrivi_pacchetti(inf / "PBF16" / "predizioni", keys, e16, set(unimer[:3]))}
    ck_ok = {"adapter_sha256": F.ADAPTER_SHA256}
    reg = {p: {k: {"sha256": provenance.sha256_file(dd / f"{p}-passo-{F.PASSO:06d}.jsonl"), "secondi": 1.0}
               for k, dd in dirs.items()} for p in F.PACCHETTI}
    (inf / "inferenza.json").write_text(json.dumps({
        "esito": "conforme", "job_id": "40011", "checkpoint": ck_ok, "pacchetti": {p: {"condizioni": reg[p]} for p in F.PACCHETTI},
        "pf32_contro_archivio": {"identiche": True, "uguali": 10, "righe": 10, "disaccordi": []},
        "pbf16_contro_pf32": {p: {"uguali": 1} for p in F.PACCHETTI}}))
    col = tmp / "collaudo"
    col.mkdir()
    (col / "collaudo.json").write_text(json.dumps({"esito": "conforme", "job_id": "40010", "checkpoint": ck_ok}))
    costi = tmp / "costi"
    (costi / "latenza").mkdir(parents=True)
    fam = {f: 0.044 for f in ("formule", "geometria", "grafici", "pagine", "plotqa", "unimer")}

    def misura(m, a):
        return {"mediana": m, "ampiezza": a, "per_giro": [m] * 3, "per_famiglia": fam}

    gpu = {"nome": "GPU finta", "uuid": "GPU-1"}
    (costi / "latenza" / "latenza.json").write_text(json.dumps({
        "esito": "conforme", "job_id": "40012", "gpu": gpu, "checkpoint": ck_ok,
        "sintesi": {k: {"ttft_s": misura(t, 0.0003), "prefill_s": misura(t - 0.003, 0.0003)}
                    for k, t in (("PF32", 0.0440), ("PBF16", 0.0430))},
        "tpot": {k: misura(t, 0.0001) for k, t in (("PF32", 0.0150), ("PBF16", 0.0150))},
        "proiettori": {k: misura(t, 0.00001) for k, t in (("PF32", 0.0012), ("PBF16", 0.0004))},
        "encoder_e_proiettori": {"PF32": 0.0090, "PBF16": 0.0082}, "pareggi_esatti": {k: [] for k in F.CONDIZIONI_P}}))
    for i, (k, gib) in enumerate((("PF32", 3.3), ("PBF16", 3.25))):
        g = {"dopo_il_caricamento_allocata": gib, "dopo_il_caricamento_riservata": gib + 0.1,
             "dopo_il_caricamento_occupata_dispositivo": gib + 0.6, "picco_inferenza_allocata": gib + 0.2,
             "picco_inferenza_riservata": gib + 0.4}
        (costi / f"memoria-{k}.json").write_text(json.dumps({
            "esito": "conforme", "condizione": k, "job_id": "40012", "passo_slurm": str(i), "pid": 100 + i, "gpu": gpu,
            "checkpoint": ck_ok, "memoria_gib": g, "parametri_byte": {}}))
    args = Namespace(collaudo=col, inferenza=inf, costi=costi, chiave=ck, chiave_pilota=pk, out=tmp / "punteggio")
    code = FE.cmd_punteggio(args)
    r = json.loads((tmp / "punteggio" / "punteggi.json").read_text())
    check("punteggio finto: valido", code == 0 and r["validi"], sorted(k for k, v in r["controlli"].items() if not v))
    co = r["coordinate"]
    check("coordinate: solo PF32 2, solo PBF16 1", (co["solo_PF32"], co["solo_PBF16"], co["PF32"], co["PBF16"])
          == (2, 1, 147, 146), {q: co[q] for q in ("solo_PF32", "solo_PBF16", "PF32", "PBF16")})
    check("supplemento: UniMER senza EOS al limite 2 (PF32) e 3 (PBF16)",
          r["supplemento"]["PF32"]["unimer"]["senza_eos_al_limite_di_32_token"] == 2
          and r["supplemento"]["PBF16"]["unimer"]["senza_eos_al_limite_di_32_token"] == 3)
    la = r["latenza"]["PF32_meno_PBF16_ms"]
    check("latenza: TTFT −1 ms, proiettori −0,8 ms, quota 1,25", abs(la["ttft_s"] - 1.0) < 1e-9
          and abs(la["proiettori_s"] - 0.8) < 1e-9 and abs(r["latenza"]["quota_del_risparmio_dei_proiettori_nella_ttft"] - 1.25)
          < 1e-9, la)
    check("memoria: PF32 − PBF16 = 0,05 GiB dopo il caricamento",
          abs(r["memoria"]["PF32_meno_PBF16_gib"]["dopo_il_caricamento_allocata"] - 0.05) < 1e-9)
    amm = (r["punteggi"]["PBF16"]["primario"] >= r["punteggi"]["PF32"]["primario"] - 0.03
           and all(r["punteggi"]["PBF16"][f] >= r["punteggi"]["PF32"][f] - 0.05 for f in S.FAMIGLIE))
    check("lettura coerente coi margini e con la variabilità",
          r["lettura"]["pbf16_ammessa"] == amm and r["lettura"]["scelta"] == ("PBF16" if amm else "PF32"), r["lettura"])
    check("tabella scritta", "PBF16 − PF32" in (tmp / "punteggio" / "TABELLA.md").read_text())
    scelta = r["lettura"]["scelta"]
    # batch finto: batch 2 e 4 uguali a batch 1, batch 8 sbaglia due coppie del pilota
    meta = {p: [{"id": k["id"], "patch": 256 + 64 * (j % 5), "token_generati": 3, "eos": True}
                for j, k in enumerate(keys[p])] for p in F.PACCHETTI}
    salvati = {k: copy.deepcopy(getattr(F, k)) for k in ("QUOTE_CAMPIONE", "ESEMPI_CAMPIONE")}
    try:
        F.QUOTE_CAMPIONE = {p: min(4, len(keys[p])) for p in F.PACCHETTI}
        F.ESEMPI_CAMPIONE = sum(F.QUOTE_CAMPIONE.values())
        camp = F.campione_batch(meta)
    finally:
        for k, v in salvati.items():
            setattr(F, k, v)
    rif = {p: {q["id"]: q for q in json.loads("[" + ",".join(
        (dirs[scelta] / f"{p}-passo-{F.PASSO:06d}.jsonl").read_text().splitlines()) + "]")} for p in F.PACCHETTI}
    bat = tmp / "batch"
    (bat / "predizioni").mkdir(parents=True)
    pil = [x for x in camp if x["pacchetto"] == "pilota-sviluppo"][:2]
    for b in F.BATCH:
        with open(bat / "predizioni" / f"batch-{b}.jsonl", "x") as fh:
            for x in camp:
                o = dict(rif[x["pacchetto"]][x["id"]])
                if b == 8 and x in pil:
                    o.update(testo="sbagliata", token_generati=2)
                fh.write(json.dumps({"pacchetto": x["pacchetto"], **o}) + "\n")
    conc = {str(b): {"uguali": len(camp) - (2 if b == 8 else 0), "esempi": len(camp)} for b in (2, 4, 8)}
    (bat / "batch.json").write_text(json.dumps({
        "esito": "conforme", "job_id": "40013", "configurazione": {"condizione": scelta},
        "throughput": {str(b): {"esempi_al_secondo_mediana": 2.0 * b ** 0.5, "picco_allocata_gib": 3.3 + 0.1 * b}
                       for b in F.BATCH},
        "concordanza_con_batch_1": conc, "divergenze": [{"quasi_pareggio": True}, {"quasi_pareggio": False}],
        "ripetibilita_fra_passaggi": {str(b): True for b in F.BATCH},
        "lettura": F.lettura_batch({int(b): v for b, v in conc.items()}, {b: 2.0 * b ** 0.5 for b in F.BATCH})}))
    los = tmp / "loss"
    los.mkdir()
    (los / "loss.json").write_text(json.dumps({"esito": "conforme", "job_id": "40014",
                                               "lettura": {"raccomandazione": "supervisionate per i training successivi: x"},
                                               "tempi": {p: {"mediana_s": t} for p, t in (("tutte", 1.5), ("supervisionate", 1.3))},
                                               "memoria": {p: {"picco_allocata_massimo": m * F.GIB}
                                                           for p, m in (("tutte", 20), ("supervisionate", 15))}}))
    sa = Namespace(punteggio=tmp / "punteggio", batch=bat, loss=los, inferenza=inf, chiave=ck, chiave_pilota=pk,
                   out=tmp / "sintesi")
    code = FE.cmd_sintesi(sa)
    s = json.loads((tmp / "sintesi" / "sintesi.json").read_text())
    check("sintesi finta: valida", code == 0 and s["validi"], sorted(k for k, v in s["controlli"].items() if not v))
    check("sintesi: batch 1 uguale all'inferenza sul campione",
          s["batch_1_contro_inferenza"] == {"uguali": len(camp), "esempi": len(camp)}, s["batch_1_contro_inferenza"])
    d8, d2 = s["differenze_dal_batch_1_punti"]["8"], s["differenze_dal_batch_1_punti"]["2"]
    check("sintesi: batch 2 non cambia il punteggio, batch 8 cambia 2 esiti del campione",
          all(v == 0 for v in d2.values()) and s["esiti_cambiati_sul_campione"]["8"] == 2
          and s["esiti_cambiati_sul_campione"]["2"] == 0, (d8, s["esiti_cambiati_sul_campione"]))
    check("sintesi: tabella dei tre interventi", "Batching:" in (tmp / "sintesi" / "SINTESI.md").read_text()
          and "Loss:" in (tmp / "sintesi" / "SINTESI.md").read_text())


def main() -> int:
    test_protocollo()
    test_linear_bf16()
    test_operatori_attesi()
    test_precisione_proiettori()
    test_loss_supervisionate()
    test_diagnosi_loss()
    test_campione_batch()
    with tempfile.TemporaryDirectory() as t:
        test_punteggio_e_sintesi(Path(t))
    print(f"\n{'FALLITI: ' + ', '.join(FAILS) if FAILS else 'tutti i controlli superati'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
