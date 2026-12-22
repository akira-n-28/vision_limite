#!/usr/bin/env python3
"""Test CPU della norm dei rami DeepStack dopo il 2×2 (VLConfig.aux_norm_order "post-shuffle", trainer limite-vl-f1/6,
docs/SCHEDA_PILOTA_1.md §23), coi modelli piccoli veri di
tests/test_f1_architetture.py (SigLIP2 di 27 blocchi e 32 canali, Violetto di 48 blocchi). Controlla:
- quattro patch su due immagini di dimensioni diverse, padding escluso. L'ingresso di fc1 del principale e dei rami
  con γ e β iniziali e casuali è confrontato con il riferimento FP64 e un esempio a mano. Le controprove alterano
  l'ordine delle patch, aggiungono una norm per patch o cambiano epsilon.
- modello: default "post-shuffle", ramo con block_norm di 4·C elementi e senza norm per patch, principale invariato,
  matrici uguali al ramo storico con lo stesso seme, passo zero uguale bit per bit alla variante storica; ordine
  sconosciuto rifiutato;
- ricarica: vl_config.json registra l'ordine; checkpoint storico senza campo = "pre-shuffle"; rifiuti incrociati prima
  di toccare i pesi; senza rami l'ordine non conta;
- trainer, con le config registrate di C3 (limite-vl-f1/6) e della C riscalata (limite-vl-f1/5): norma_rami
  obbligatoria e fra quelle ammesse, vl_config dei formati precedenti "pre-shuffle", γ e β di block_norm in AdamW senza
  weight decay, verifica_inizializzazione con l'ordine dei pesi; primi due passi di C3 con reiniezione RMS nei
  blocchi 0 e 1, gradienti e aggiornamenti di fc1 e block_norm solo dopo l'aggiornamento di fc2.
La conversione dei pesi iniziali e delle config della serie 2 (stato_nuovo, config_nuova, digest per tensore) e i suoi
controlli si leggono alla revisione e70b5d6.
La simulazione del punteggio dei quattro run della serie 3 si legge alla revisione 5947968.
Il bootstrap per componente, i tassi per stile e le differenze appaiate di limite_vl.f1_selezione_3, usati dal
punteggio dei proiettori (§25.1), e i loro controlli si leggono alla revisione 876af14.
Il collaudo finto da capo a fondo della serie 3 (run storici finti di C e F, inizializza, configura e collaudo su CPU,
con manomissioni) è alla revisione 5410c38.
Importa torch e transformers: in un job CPU o sul portatile."""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import f1_architetture as FA  # noqa: E402
import f1_livello as FL  # noqa: E402
import pilota1_addestramento as trainer  # noqa: E402
import test_f1_architetture as TA  # noqa: E402
from limite_vl import modeling, provenance  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402
from limite_vl import riferimento_c3 as R  # noqa: E402

FAILS: list[str] = []
POST, PRE = modeling.AUX_NORM_ORDER_DEFAULT, modeling.AUX_NORM_ORDER_LEGACY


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


# ---------------------------------------------------------------- quattro patch

def cattura_ingressi(hooks, modulo):
    chiamate = []
    hooks.enter_context(modulo.register_forward_pre_hook(lambda m, a: chiamate.append(a)))
    return chiamate


def scarto(x, atteso):
    """Errore massimo relativo alla scala del riferimento FP64."""
    return float((x - atteso).abs().max() / atteso.abs().max().clamp_min(1))


@torch.no_grad()
def test_quattro_patch():
    torch.manual_seed(0)
    post = modeling.aux_projector(3, 12, 16, "rows", "layernorm-affine", POST)
    torch.manual_seed(0)
    pre = modeling.aux_projector(3, 12, 16, "rows", "layernorm-affine", PRE)
    main = modeling.PixelShuffleProjector(3, 12, 16, input_norm="layernorm-affine")
    check("quattro patch: prima matrice uguale al ramo storico, seconda matrice a zero",
          torch.equal(post.fc1.weight, pre.fc1.weight) and not post.fc2.weight.any())

    # Sei token in ordine di riga e un settimo calcolabile a mano. Il padding vale 1.000.
    shapes = torch.tensor([[4, 6], [2, 2]])
    f = torch.full((2, 24, 3), 1000.)
    g = torch.Generator().manual_seed(20261205)
    f[0] = torch.randn(24, 3, generator=g) + torch.arange(24).remainder(4)[:, None]
    f[1, :4] = torch.tensor([[1., 2., 3.], [10., 20., 30.], [-1., 0., 1.], [5., 5., 6.]])
    v = f[1, :4].double().numpy()
    mano = (v - v.mean()) / np.sqrt(v.var() + 1e-6)
    mano_pp = np.stack([(r - r.mean()) / np.sqrt(r.var() + 1e-6) for r in v])
    congiunta = TA.ingresso_fc1_float64(post, f, shapes)
    per_patch = TA.ingresso_fc1_float64(pre, f, shapes)
    check("quattro patch: riferimento FP64 uguale al calcolo a mano congiunto e per patch",
          congiunta.dtype == per_patch.dtype == torch.float64
          and np.allclose(congiunta[-1].numpy(), mano.ravel(), atol=1e-12)
          and np.allclose(per_patch[-1].numpy(), mano_pp.ravel(), atol=1e-12))

    def ingresso(p):
        with ExitStack() as hooks:
            chiamate = cattura_ingressi(hooks, p.fc1)
            p(f, shapes)
        [(x,)] = chiamate
        return x

    for nome, p, iniziale in (("ramo post", post, congiunta), ("ramo pre", pre, per_patch),
                              ("principale", main, per_patch)):
        q = TA.gamma_beta_casuali(p)
        for caso, pr, atteso in (("iniziali", p, iniziale), ("casuali", q, TA.ingresso_fc1_float64(q, f, shapes))):
            x = ingresso(pr)
            check(f"quattro patch: {nome}, γ e β {caso}, fc1 conforme, padding escluso (6 + 1 token)",
                  x.dtype == torch.float32 and x.shape == atteso.shape == (7, 12) and x.abs().max() < 10
                  and scarto(x, atteso) <= 1e-4)
            if p is post:
                check(f"quattro patch: norm congiunta distinta da quella per patch, γ e β {caso}",
                      scarto(x, per_patch) >= 0.1)

    for nome, guasta in (("ordine per blocchi al posto delle righe", lambda m: setattr(m, "order", "blocks")),
                         ("norm per patch prima della norm del blocco", lambda m: setattr(m, "input_norm", "layernorm")),
                         ("eps della norm del blocco diverso", lambda m: setattr(m.block_norm, "eps", 1.0))):
        m = copy.deepcopy(post)
        guasta(m)
        errore = scarto(ingresso(m), congiunta)
        check(f"quattro patch: la prova vede {nome}", errore >= 0.1, errore)


# ---------------------------------------------------------------- modello e ricarica

def senza_ordine(src: Path, dst: Path) -> Path:
    import shutil

    shutil.copytree(src, dst)
    vl = json.loads((dst / modeling.ADAPTER_CONFIG).read_text())
    vl.pop("aux_norm_order")
    (dst / modeling.ADAPTER_CONFIG).write_text(json.dumps(vl, indent=1) + "\n")
    return dst


@contextmanager
def verifica_rami(model):
    """Controlla ogni gruppo di immagini nello stesso forward usato per i logit o per i residui."""
    with torch.no_grad(), ExitStack() as hooks:
        ingressi = {b: (cattura_ingressi(hooks, p), cattura_ingressi(hooks, p.fc1))
                    for b, p in model.aux_projectors.items()}
        yield
        for b, (gruppi, fc1) in ingressi.items():
            p = model.aux_projectors[b]
            check(f"modello: ramo {b} eseguito", bool(gruppi))
            for (feat, shapes), (x,) in zip(gruppi, fc1, strict=True):
                atteso = TA.ingresso_fc1_float64(p, feat, shapes)
                check(f"modello: ramo {b} {p.norm_order}, ingresso reale di fc1 conforme",
                      x.dtype == torch.float32 and x.shape == atteso.shape and scarto(x, atteso) <= 1e-4)
                if p.norm_order == POST:
                    # Il principale ha ancora γ = 1 e β = 0 per patch.
                    per_patch = TA.ingresso_fc1_float64(model.projector, feat, shapes)
                    check(f"modello: ramo {b} distinto dalla norm per patch", scarto(x, per_patch) > 0.1)


def test_modello_e_ricarica(tmp: Path):
    check("modello: default dell'ordine 'post-shuffle', storico 'pre-shuffle'",
          modeling.VLConfig(decoder_path="-", vision_path="-").aux_norm_order == POST == "post-shuffle"
          and PRE == "pre-shuffle" and modeling.AUX_NORM_ORDERS == (PRE, POST))
    lm, vision = TA.componenti()
    batch = TA.lotto_diagnostico()[0]
    storico = TA.variante("C", lm, vision, projector_input_norm="layernorm-affine", aux_reinjection="rms")
    with verifica_rami(storico):
        ls = FA.logit_su(storico, batch, "eval")
    storico.remove_hooks()
    nuovo = TA.variante("C", lm, vision, projector_input_norm="layernorm-affine", aux_reinjection="rms", aux_norm_order=POST)
    for model, ordine in ((storico, PRE), (nuovo, POST)):
        check(f"modello: configurazione dei rami {ordine}",
              model.config.aux_norm_order == ordine and set(model.aux_projectors) == {"8", "16"})
        for nome, p in model.projector_modules().items():
            if nome == "principale" or ordine == PRE:
                norm, n = p.norm, 32
                struttura = (p.norm_order == PRE and p.input_norm == "layernorm-affine" and p.block_norm is None
                             and norm is not None)
            else:
                norm, n = p.block_norm, 128
                struttura = (p.norm_order == POST and p.input_norm == "none" and p.norm is None
                             and norm is not None and norm.eps == 1e-6)
            check(f"modello {ordine}: {nome}, norm affine di {n} elementi",
                  struttura and norm.weight.shape == norm.bias.shape == (n,)
                  and norm.weight.dtype == norm.bias.dtype == torch.float32
                  and bool((norm.weight == 1).all()) and not norm.bias.any())
    s_n, s_s = nuovo.adapter_state_dict(), storico.adapter_state_dict()
    comuni = s_n.keys() & s_s.keys()
    check("modello: solo γ e β dei rami cambiano nome, tensori comuni uguali con lo stesso seme",
          s_n.keys() - comuni == set(BLOCK_NORM_C)
          and s_s.keys() - comuni == {k.replace("block_norm", "norm") for k in BLOCK_NORM_C}
          and all(FL.uguali(s_n[k], s_s[k]) for k in comuni))
    ln = FA.logit_su(nuovo, batch, "eval")
    check("modello: passo zero uguale bit per bit alla storica (seconde matrici dei rami a zero)", FL.uguali(ln, ls))
    with torch.no_grad():
        for b in (8, 16):
            nuovo.aux_projectors[str(b)].block_norm.weight.normal_()
            nuovo.aux_projectors[str(b)].block_norm.bias.normal_()
            nuovo.aux_projectors[str(b)].fc2.weight.normal_()
    with verifica_rami(nuovo), TA.reiniezioni(nuovo, batch, "rms") as esiti:
        nuovo(**{k: v for k, v in batch.items() if k != "labels"})
    check("modello: residui float32 reiniettati con RMS nei blocchi 0 e 1", esiti == {0: True, 1: True}, esiti)
    check("modello: ordine sconosciuto rifiutato", raises(lambda: TA.variante("C", lm, vision, aux_norm_order="boh"), ValueError))
    # ricarica
    nuovo.save_adapter(str(tmp / "nuovo"))
    vl = json.loads((tmp / "nuovo" / modeling.ADAPTER_CONFIG).read_text())
    check("ricarica: vl_config.json registra aux_norm_order 'post-shuffle'", vl.get("aux_norm_order") == POST)
    atteso = FL.adapter_cpu(nuovo)
    nuovo.remove_hooks()
    storico = TA.variante("C", lm, vision, projector_input_norm="layernorm-affine", aux_reinjection="rms")
    with torch.no_grad():
        storico.aux_projectors["8"].norm.weight.normal_()
    storico.save_adapter(str(tmp / "storico-con-campo"))
    senza_ordine(tmp / "storico-con-campo", tmp / "storico")
    prima = FL.adapter_cpu(storico)
    rif = FL.raises(lambda: storico.load_adapter(str(tmp / "nuovo")), ValueError)
    check("ricarica: il modello storico rifiuta il checkpoint nuovo prima di toccare i pesi",
          rif and FL.adapter_uguali(FL.adapter_cpu(storico), prima))
    fresco = TA.variante("C", lm, vision, projector_input_norm="layernorm-affine", aux_reinjection="rms")
    fresco.load_adapter(str(tmp / "storico"))
    check("ricarica: checkpoint storico senza campo riletto dal modello storico (pre-shuffle)",
          FL.adapter_uguali(FL.adapter_cpu(fresco), prima))
    fresco.remove_hooks()
    storico.remove_hooks()
    n2 = TA.variante("C", lm, vision, projector_input_norm="layernorm-affine", aux_reinjection="rms", aux_norm_order=POST)
    p2 = FL.adapter_cpu(n2)
    rifiuti = [FL.raises(lambda: n2.load_adapter(str(tmp / d)), ValueError) for d in ("storico", "storico-con-campo")]
    check("ricarica: il modello nuovo rifiuta i checkpoint storici (senza campo o pre-shuffle) prima di toccare i pesi",
          all(rifiuti) and FL.adapter_uguali(FL.adapter_cpu(n2), p2))
    check("ricarica: anche coi pesi iniziali (check_block=False) l'ordine conta",
          FL.raises(lambda: n2.load_adapter(str(tmp / "storico"), check_block=False), ValueError))
    n2.load_adapter(str(tmp / "nuovo"))
    check("ricarica: checkpoint nuovo riletto uguale", FL.adapter_uguali(FL.adapter_cpu(n2), atteso))
    n2.remove_hooks()
    vl["aux_norm_order"] = "boh"
    (tmp / "nuovo" / modeling.ADAPTER_CONFIG).write_text(json.dumps(vl))
    n3 = TA.variante("C", lm, vision, projector_input_norm="layernorm-affine", aux_reinjection="rms", aux_norm_order=POST)
    check("ricarica: ordine sconosciuto nel file rifiutato", FL.raises(lambda: n3.load_adapter(str(tmp / "nuovo")), ValueError))
    n3.remove_hooks()
    a = TA.variante("A", lm, vision, projector_input_norm="layernorm-affine")
    a.save_adapter(str(tmp / "A"))
    a.remove_hooks()
    a2 = TA.variante("A", lm, vision, projector_input_norm="layernorm-affine", aux_norm_order=POST)
    a2.load_adapter(str(tmp / "A"))
    check("ricarica: senza rami l'ordine non conta", FL.adapter_uguali(FL.adapter_cpu(a2), FL.adapter_cpu(a)))
    a2.remove_hooks()


# ---------------------------------------------------------------- trainer

# Nomi attesi del C piccolo (rami 8 e 16), scritti per esteso: γ e β di block_norm dei rami, γ e β appresi (principale
# per patch e block_norm dei rami) e matrici di NorMuon.
BLOCK_NORM_C = ["aux_projectors.8.block_norm.weight", "aux_projectors.8.block_norm.bias",
                "aux_projectors.16.block_norm.weight", "aux_projectors.16.block_norm.bias"]
NORM_APPRESE_C = ["projector.norm.weight", "projector.norm.bias"] + BLOCK_NORM_C
MATRICI_C = ["projector.fc1.weight", "projector.fc2.weight", "aux_projectors.8.fc1.weight", "aux_projectors.8.fc2.weight",
             "aux_projectors.16.fc1.weight", "aux_projectors.16.fc2.weight"]


def test_trainer(tmp: Path):
    c5 = trainer.carica_config(ROOT / "config/runs/f1-architetture-2-rms-C.json")  # F1/5 registrata, senza norma_rami
    c6 = trainer.carica_config(ROOT / R.CONFIG)  # config registrata di C3 (F1/6), run 32194
    senza = {k: v for k, v in c6.items() if k != "norma_rami"}
    check("trainer: config registrata di C3 in F1/6 con 'post-shuffle'; senza norma_rami o con un ordine sconosciuto "
          "rifiutata", c6["formato"] == trainer.FORMATO_F1_6 and c6["norma_rami"] == POST
          and raises(lambda: trainer.valida_config(senza)) and raises(lambda: trainer.valida_config({**c6, "norma_rami": "boh"})))
    check("trainer: vl_config con l'ordine della config (F1/6) e 'pre-shuffle' per i formati precedenti",
          trainer.vl_config(c6, "-", "-").aux_norm_order == POST and trainer.vl_config(c5, "-", "-").aux_norm_order == PRE)
    nomi = ["projector.norm.weight", "aux_projectors.8.block_norm.bias", "aux_projectors.8.fc1.weight",
            "aux_projectors.16.norm.weight", "aux_projectors.8.block_norm.weight"]
    check("trainer: norm_adapter riconosce block_norm", trainer.norm_adapter(nomi) == [
        "projector.norm.weight", "aux_projectors.8.block_norm.bias", "aux_projectors.16.norm.weight",
        "aux_projectors.8.block_norm.weight"])
    m = TA.variante("C", projector_input_norm="layernorm-affine", aux_reinjection="rms", aux_norm_order=POST)
    m.save_adapter(str(tmp / "ini"))
    sha = provenance.sha256_file(tmp / "ini" / modeling.ADAPTER_WEIGHTS)
    ver = trainer.verifica_inizializzazione({**c6, "inizializzazione": {"adapter_sha256": sha, "origine": "x"}}, tmp / "ini",
                                            projector_hidden=48, aux_hidden=40)
    check("trainer: verifica_inizializzazione registra l'ordine dei pesi e della config",
          ver["norma_rami"] == {"pesi_iniziali": POST, "config": POST})
    check("trainer: pesi iniziali post-shuffle rifiutati da una config storica",
          raises(lambda: trainer.verifica_inizializzazione({**c5, "inizializzazione": {"adapter_sha256": sha, "origine": "x"}},
                                                           tmp / "ini", projector_hidden=48, aux_hidden=40), ValueError))

    cfg = trainer.valida_config({**c6, "esempi_per_passo": 2})
    out = trainer.addestra(m, TA.ProcessoreFinto(), *TA.scene_finte(4), cfg, tmp, "cpu")
    eff = out["gruppi_effettivi"]
    check("trainer: γ e β di block_norm e del principale in AdamW senza weight decay, NorMuon sulle matrici",
          eff["una_volta"] and eff["norm_apprese_in_adamw_senza_weight_decay"]
          and sorted(eff["norm_apprese"]) == sorted(NORM_APPRESE_C)
          and sorted(g["tensore"] for g in out["gruppi"] if g["ottimizzatore"] == "normuon") == sorted(MATRICI_C))
    passi = dati.leggi_jsonl(tmp / "passi.jsonl")
    check("trainer C3: backbone invariati, una reiniezione per passo dopo i blocchi 0 e 1",
          out["ok"] and out["congelati_identici"] == {"vision": True, "language_model": True}
          and m.reinjection_log == [(i, p["token_immagine"]) for p in passi for i in (0, 1)])
    fermi = set(BLOCK_NORM_C) | {f"aux_projectors.{b}.fc1.{t}" for b in (8, 16) for t in ("weight", "bias")}
    TA.controlla_primi_passi(check, "C3", m.adapter_parameter_names(), fermi, passi)
    m.remove_hooks()


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    test_quattro_patch()
    with tempfile.TemporaryDirectory() as td:
        test_modello_e_ricarica(Path(td))
    with tempfile.TemporaryDirectory() as td:
        test_trainer(Path(td))
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
