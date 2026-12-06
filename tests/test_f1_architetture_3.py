#!/usr/bin/env python3
"""Test CPU della norm dei rami DeepStack dopo il 2×2 (VLConfig.aux_norm_order "post-shuffle", trainer limite-vl-f1/6,
scripts/f1_architetture_3.py, limite_vl.f1_selezione_3; docs/SCHEDA_PILOTA_1.md §23), coi modelli piccoli veri di
tests/test_f1_architetture.py (SigLIP2 di 27 blocchi e 32 canali, Violetto di 48 blocchi). Controlla:
- quattro patch: indici del blocco 2×2 con l'aritmetica esplicita, calcolo indipendente in float64 contro un calcolo a
  mano, prova_quattro_patch conforme per il ramo nuovo (congiunta), il ramo storico e il principale (per patch), con γ e
  β casuali; la prova vede l'ordine per blocchi al posto delle righe, la norm per patch prima di quella del blocco e un
  eps diverso;
- modello: default "post-shuffle", ramo con block_norm di 4·C elementi e senza norm per patch, principale invariato,
  matrici uguali al ramo storico con lo stesso seme, passo zero uguale bit per bit alla variante storica; ordine
  sconosciuto rifiutato;
- ricarica: vl_config.json registra l'ordine; checkpoint storico senza campo = "pre-shuffle"; rifiuti incrociati prima
  di toccare i pesi; senza rami l'ordine non conta;
- trainer: formato limite-vl-f1/6 (norma_rami obbligatoria e fra quelle ammesse), vl_config dei formati precedenti
  "pre-shuffle", γ e β di block_norm in AdamW senza weight decay, verifica_inizializzazione con l'ordine dei pesi;
- pesi iniziali: stato_nuovo (norm per patch tolta solo se vale 1 e 0, block_norm 1 e 0 aggiunta), digest per tensore;
- confronti registrati: bootstrap_componenti uguale a f1_selezione.bootstrap, tassi per stile, differenze per
  componente, regola fra le finaliste coi nomi della serie;
- collaudo finto da capo a fondo (serie 2, collaudo a somma diretta e collaudo RMS di tests/test_f1_reiniezione_rms.py,
  run storici finti di C e F), inizializza, configura e collaudo della serie 3, con manomissioni;
- punteggio finto da capo a fondo su run e latenza finti: valido con la scelta attesa, conteggi senza EOS, non valido
  con un ordine diverso nel run nuovo.
Importa torch e transformers: in un job CPU o sul portatile."""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
from argparse import Namespace
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import f1_architetture as FA  # noqa: E402
import f1_architetture_3 as FA3  # noqa: E402
import f1_architetture_punteggio as P  # noqa: E402
import f1_livello as FL  # noqa: E402
import f1_reiniezione_rms as R  # noqa: E402
import pilota1_addestramento as trainer  # noqa: E402
import test_f1_architetture as TA  # noqa: E402
import test_f1_architetture_selezione as TSEL  # noqa: E402
import test_f1_continuazione_punteggio as tcp  # noqa: E402
import test_f1_reiniezione_rms as TR  # noqa: E402
from limite_vl import f1_selezione as S  # noqa: E402
from limite_vl import f1_selezione_3 as S3  # noqa: E402
from limite_vl import modeling, provenance  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402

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

def test_quattro_patch():
    check("quattro patch: indici del 2×2 su una griglia 4×6 (righe e colonne)",
          FA3.indici_blocchi(4, 6)[:4] == [[0, 1, 6, 7], [2, 3, 8, 9], [4, 5, 10, 11], [12, 13, 18, 19]]
          and FA3.indici_blocchi(4, 6, "colonne")[0] == [0, 6, 1, 7] and len(FA3.indici_blocchi(4, 6)) == 6)
    # calcolo a mano su un'immagine 2×2 di 3 canali
    f = torch.tensor([[[1., 2., 3.], [10., 20., 30.], [-1., 0., 1.], [5., 5., 6.]]])
    shapes = torch.tensor([[2, 2]])
    v = f[0].reshape(-1).double().numpy()
    mano = (v - v.mean()) / np.sqrt(v.var() + 1e-6)
    att = FA3.ingresso_atteso(f, shapes, "congiunta", eps=1e-6)
    check("quattro patch: calcolo indipendente congiunto uguale al calcolo a mano (numpy, varianza distorta)",
          tuple(att.shape) == (1, 12) and np.allclose(att.numpy()[0], mano, atol=1e-12))
    pp = FA3.ingresso_atteso(f, shapes, "per_patch", eps=1e-6)[0].numpy().reshape(4, 3)
    mano_pp = np.stack([(r - r.mean()) / np.sqrt(r.var() + 1e-6) for r in f[0].double().numpy()])
    check("quattro patch: calcolo indipendente per patch uguale al calcolo a mano", np.allclose(pp, mano_pp, atol=1e-12))
    torch.manual_seed(0)
    post = modeling.aux_projector(8, 12, 16, "rows", "layernorm-affine", POST)
    torch.manual_seed(0)
    pre = modeling.aux_projector(8, 12, 16, "rows", "layernorm-affine", PRE)
    main = modeling.PixelShuffleProjector(8, 12, 16, input_norm="layernorm-affine")
    check("quattro patch: ramo nuovo senza norm per patch, block_norm di 4·C elementi, stesse matrici del ramo storico",
          post.norm is None and post.block_norm.weight.numel() == 32 and post.norm_order == POST and pre.norm_order == PRE
          and torch.equal(post.fc1.weight, pre.fc1.weight) and not post.fc2.weight.any())
    r_post, r_pre, r_main = (FA3.prova_quattro_patch(m, "cpu") for m in (post, pre, main))
    check("quattro patch: ramo nuovo conforme (congiunta), con γ e β del modulo e casuali, alternative distinte",
          r_post["ok"] and r_post["modo"] == "congiunta" and len(r_post["casi"]) == 4,
          {k: (v["scarto"], v["alternative"]) for k, v in r_post["casi"].items()})
    check("quattro patch: ramo storico e principale conformi (per patch)", r_pre["ok"] and r_main["ok"]
          and r_pre["modo"] == r_main["modo"] == "per_patch")
    check("quattro patch: l'alternativa per patch dista dal ramo nuovo almeno 0,1",
          all(v["alternative"]["norm_per_patch"] >= FA3.SCARTO_DISCRIMINANTE for v in r_post["casi"].values()))
    for nome, guasta in (("ordine per blocchi al posto delle righe", lambda m: setattr(m, "order", "blocks")),
                         ("norm per patch prima della norm del blocco", lambda m: setattr(m, "input_norm", "layernorm")),
                         ("eps della norm del blocco diverso", lambda m: setattr(m.block_norm, "eps", 1.0))):
        m = copy.deepcopy(post)
        guasta(m)
        check(f"quattro patch: la prova vede {nome}", not FA3.prova_quattro_patch(m, "cpu")["ok"])
    pad = FA3.patch_distinguibili(8, "cpu")["griglie_4x6_e_2x2"]
    check("quattro patch: padding da 1.000 escluso (24 + 1 token, valori finiti e piccoli)",
          FA3.cattura_fc1(post, *pad).shape[0] == 7 and float(FA3.cattura_fc1(post, *pad).abs().max()) < 10)


# ---------------------------------------------------------------- modello e ricarica

def senza_ordine(src: Path, dst: Path) -> Path:
    import shutil

    shutil.copytree(src, dst)
    vl = json.loads((dst / modeling.ADAPTER_CONFIG).read_text())
    vl.pop("aux_norm_order")
    (dst / modeling.ADAPTER_CONFIG).write_text(json.dumps(vl, indent=1) + "\n")
    return dst


def test_modello_e_ricarica(tmp: Path):
    check("modello: default dell'ordine 'post-shuffle', storico 'pre-shuffle'",
          modeling.VLConfig(decoder_path="-", vision_path="-").aux_norm_order == POST and PRE == "pre-shuffle"
          and modeling.AUX_NORM_ORDERS == (PRE, POST))
    lm, vision = TA.componenti()
    nuovo = TA.variante("C", lm, vision, projector_input_norm="layernorm-affine", aux_reinjection="rms", aux_norm_order=POST)
    nuovo.remove_hooks()
    storico = TA.variante("C", lm, vision, projector_input_norm="layernorm-affine", aux_reinjection="rms")
    s_n, s_s = FL.adapter_cpu(nuovo), FL.adapter_cpu(storico)
    check("modello: rami con block_norm da 128 (4 × 32), senza norm per patch; storica con la norm per patch da 32",
          all(s_n[f"aux_projectors.{b}.block_norm.weight"].numel() == 128 and f"aux_projectors.{b}.norm.weight" not in s_n
              and s_s[f"aux_projectors.{b}.norm.weight"].numel() == 32 for b in (8, 16)))
    comuni = sorted(set(s_n) & set(s_s))
    check("modello: tensori comuni uguali con lo stesso seme (block_norm non consuma il generatore)",
          len(comuni) == len(s_s) - 4 and all(FL.uguali(s_n[k], s_s[k]) for k in comuni))
    s = FA3.struttura_norm(nuovo)
    check("modello: struttura della norm attesa (principale per patch affine, rami post-shuffle)",
          FA3.struttura_attesa(s, POST, 32) and FA3.struttura_attesa(FA3.struttura_norm(storico), PRE, 32)
          and not FA3.struttura_attesa(s, PRE, 32))
    batch = TA.lotto_diagnostico()[0]
    storico.remove_hooks()
    nuovo = TA.variante("C", lm, vision, projector_input_norm="layernorm-affine", aux_reinjection="rms", aux_norm_order=POST)
    ln = FA.logit_su(nuovo, batch, "eval")
    nuovo.remove_hooks()
    storico = TA.variante("C", lm, vision, projector_input_norm="layernorm-affine", aux_reinjection="rms")
    ls = FA.logit_su(storico, batch, "eval")
    check("modello: passo zero uguale bit per bit alla storica (seconde matrici dei rami a zero)", FL.uguali(ln, ls))
    re = FA3.ingresso_fc1_reale(storico, batch)
    check("modello: percorso reale della storica uguale al calcolo per patch", re["ok"]
          and all(r["modo"] == "per_patch" for r in re["rami"].values()))
    storico.remove_hooks()
    nuovo = TA.variante("C", lm, vision, projector_input_norm="layernorm-affine", aux_reinjection="rms", aux_norm_order=POST)
    with torch.no_grad():
        for b in (8, 16):
            nuovo.aux_projectors[str(b)].block_norm.weight.normal_()
            nuovo.aux_projectors[str(b)].block_norm.bias.normal_()
            nuovo.aux_projectors[str(b)].fc2.weight.normal_()
    rn = FA3.ingresso_fc1_reale(nuovo, batch)
    check("modello: percorso reale del ramo nuovo uguale al calcolo congiunto coi γ e β del modulo, lontano dal per patch",
          rn["ok"] and all(r["modo"] == "congiunta" and all(g["scarto_per_patch"] > 0.1 for g in r["gruppi"])
                           for r in rn["rami"].values()), rn)
    check("modello: residui armati in float32", set(FA3.dtype_residui(nuovo, batch).values()) == {"torch.float32"})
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


# ---------------------------------------------------------------- trainer e pesi iniziali

def test_trainer_e_pesi(tmp: Path):
    c5 = TR.config_c("rms")
    c6 = FA3.config_nuova(c5, "b" * 64, "prova")
    check("trainer: config F1/6 dalla F1/5 rms, diversa solo in formato, norma_rami e inizializzazione",
          c6["formato"] == trainer.FORMATO_F1_6 and c6["norma_rami"] == POST
          and FL.chiavi_diverse({"a": c5, "b": c6}) == sorted(S3.CAMPI_DIVERSI))
    senza = {k: v for k, v in c6.items() if k != "norma_rami"}
    check("trainer: F1/6 senza norma_rami o con un ordine sconosciuto rifiutata",
          raises(lambda: trainer.valida_config(senza)) and raises(lambda: trainer.valida_config({**c6, "norma_rami": "boh"})))
    check("trainer: config_nuova rifiuta una config a somma diretta", raises(lambda: FA3.config_nuova(TR.config_c("diretta"),
                                                                                                   "b" * 64, "prova")))
    check("trainer: vl_config con l'ordine della config (F1/6) e 'pre-shuffle' per i formati precedenti",
          trainer.vl_config(c6, "-", "-").aux_norm_order == POST and trainer.vl_config(c5, "-", "-").aux_norm_order == PRE)
    nomi = ["projector.norm.weight", "aux_projectors.8.block_norm.bias", "aux_projectors.8.fc1.weight",
            "aux_projectors.16.norm.weight", "aux_projectors.8.block_norm.weight"]
    check("trainer: norm_adapter riconosce block_norm", trainer.norm_adapter(nomi) == [
        "projector.norm.weight", "aux_projectors.8.block_norm.bias", "aux_projectors.16.norm.weight",
        "aux_projectors.8.block_norm.weight"])
    lm, vision = TA.componenti()
    m = TA.variante("C", lm, vision, projector_input_norm="layernorm-affine", aux_reinjection="rms", aux_norm_order=POST)
    m.set_trainable("f1")
    trainable = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
    opt, _, groups = trainer.costruisci_ottimizzatore(c6, trainable, 10, "cpu")
    eff = trainer.gruppi_effettivi(opt, trainable, groups)
    check("trainer: γ e β di block_norm e del principale in AdamW senza weight decay, NorMuon sulle matrici",
          eff["una_volta"] and eff["norm_apprese_in_adamw_senza_weight_decay"]
          and sorted(eff["norm_apprese"]) == sorted(FA3.nomi_norm_apprese("C"))
          and sorted(n for n, o in groups.items() if o == "normuon") == sorted(trainer.matrici_adapter(FA.rami_json("C"))))
    m.save_adapter(str(tmp / "ini"))
    sha = provenance.sha256_file(tmp / "ini" / modeling.ADAPTER_WEIGHTS)
    ver = trainer.verifica_inizializzazione({**c6, "inizializzazione": {"adapter_sha256": sha, "origine": "x"}}, tmp / "ini",
                                            projector_hidden=48, aux_hidden=40)
    check("trainer: verifica_inizializzazione registra l'ordine dei pesi e della config",
          ver["norma_rami"] == {"pesi_iniziali": POST, "config": POST})
    check("trainer: pesi iniziali post-shuffle rifiutati da una config storica",
          raises(lambda: trainer.verifica_inizializzazione({**c5, "inizializzazione": {"adapter_sha256": sha, "origine": "x"}},
                                                           tmp / "ini", projector_hidden=48, aux_hidden=40), ValueError))
    m.remove_hooks()
    st = TA.variante("C", lm, vision, projector_input_norm="layernorm-affine")
    vecchio = FL.adapter_cpu(st)
    st.remove_hooks()
    nuovo_stato, cambi = FA3.stato_nuovo(vecchio, "C", 128)
    check("pesi iniziali: stato_nuovo toglie la norm per patch dei rami e aggiunge block_norm 1 e 0 da 128",
          sorted(set(vecchio) - set(nuovo_stato)) == sorted(FA3.nomi_norm_patch_rami("C"))
          and sorted(set(nuovo_stato) - set(vecchio)) == sorted(FA3.nomi_block_norm("C"))
          and all(nuovo_stato[n].numel() == 128 and bool((nuovo_stato[n] == (1.0 if n.endswith("weight") else 0.0)).all())
                  for n in cambi["aggiunti"])
          and all(nuovo_stato[k] is vecchio[k] for k in vecchio if k in nuovo_stato))
    rotto = dict(vecchio)
    rotto["aux_projectors.8.norm.weight"] = vecchio["aux_projectors.8.norm.weight"] * 2
    check("pesi iniziali: stato_nuovo rifiuta una norm per patch diversa da 1 e 0 e block_norm già presente",
          raises(lambda: FA3.stato_nuovo(rotto, "C", 128), ValueError)
          and raises(lambda: FA3.stato_nuovo(nuovo_stato | {k: vecchio[k] for k in FA3.nomi_norm_patch_rami("C")}, "C", 128),
                     ValueError))
    t = torch.arange(6, dtype=torch.float32)
    check("pesi iniziali: digest per tensore deterministico, sensibile a dtype e forma",
          FA3.digest_tensore(t) == FA3.digest_tensore(t.clone()) and FA3.digest_tensore(t) != FA3.digest_tensore(t.double())
          and FA3.digest_tensore(t) != FA3.digest_tensore(t.reshape(2, 3)))
    check("pesi iniziali: larghezze lette dallo stato", FA3.dimensioni(vecchio, "C") == {
        "vision_dim": 32, "text_dim": int(vecchio["vision_token_embeds"].shape[1]),
        "hidden": int(vecchio["projector.fc1.weight"].shape[0]), "aux_hidden": 40})


# ---------------------------------------------------------------- confronti registrati

def test_selezione(tmp: Path):
    ck, pk = TSEL.chiavi_complete(tmp)
    keys = P.carica_chiavi(ck, pk)
    strutt = S.struttura(keys)
    rng = np.random.default_rng(3)
    corr = {v: {p: {k["id"]: int(rng.random() < q) for k in keys[p]} for p in ("pilota-sviluppo", "lettere-sviluppo",
                                                                                 "mm-sviluppo", "mm-sviluppo-stile-nuovo",
                                                                                 "supplemento-32090")}
            for v, q in (("C2", 0.7), ("F2", 0.6), ("C3", 0.8), ("F3", 0.5))}
    cont = {v: S.conteggi(strutt, corr[v]) for v in corr}
    rep = S.bootstrap(cont, repliche=500)
    rep3, comp = S3.bootstrap_componenti(cont, repliche=500)
    sub = S.bootstrap({v: cont[v] for v in ("C2", "F2")}, repliche=500)
    check("selezione: bootstrap_componenti uguale a f1_selezione.bootstrap (e indipendente dall'insieme di varianti)",
          all(np.array_equal(rep[v][k], rep3[v][k]) for v in cont for k in S.PUNTEGGI)
          and all(np.array_equal(sub[v][k], rep[v][k]) for v in ("C2", "F2") for k in S.PUNTEGGI))
    tassi = S3.tassi_esatti(cont["C3"])
    ps = S3.per_stile(tassi)
    stime = S.punteggi(S.totali(cont["C3"]))
    check("selezione: famiglie = metà stili noti + metà stile nuovo (frazioni esatte)",
          all(stime[f] == (ps[f"{f}|stili noti"] + ps[f"{f}|stile nuovo"]) / 2 for f in S.COMPITI_MM))
    pr = S3.per_stile(comp["C3"])
    check("selezione: tassi per stile con le repliche", all(len(x) == 500 for x in pr.values()))
    dc = S3.differenze_componenti(cont, comp, (("C3", "C2"),), nomi=[S3.COORDINATE])
    d = dc["C3-C2"][S3.COORDINATE]
    check("selezione: differenza per componente coi conteggi, IC95 appaiato e del solo componente",
          d["differenza"] == float(Fraction(cont["C3"][S3.COORDINATE]["totale_c"] - cont["C2"][S3.COORDINATE]["totale_c"], 150))
          and d["ic95"][0] <= d["differenza"] <= d["ic95"][1] and len(d["ic95_solo_componente"]) == 2)
    check("selezione: sei componenti delle pagine registrati", len(S3.PAGINE) == 6 and S3.COORDINATE == "geometria|pilota-sviluppo|coords")
    st = {"C3": TSEL.stime(Fraction(59, 100), pag=Fraction(15, 100)), "F3": TSEL.stime(Fraction(60, 100), pag=Fraction(22, 100))}
    sc = S3.scelta_finaliste(st, {"C3": {"ttft": 0.071, "ampiezza": 0.0003}, "F3": {"ttft": 0.074, "ampiezza": 0.0009}},
                             {"C3": 10, "F3": 12})
    check("selezione: regola fra le finaliste coi nomi della serie (F3 riferimento, C3 esclusa per le pagine)",
          sc["riferimento"] == "F3" and sc["scelta"] == "F3" and list(sc["escluse"]) == ["C3"]
          and sc["motivo"].startswith("F3:") and set(sc["stime"]) == {"C3", "F3"})
    check("selezione: registrate() falsa finché mancano config e pesi nuovi", not S3.registrate()
          or all(S3.CONFIG_SHA256[v] for v in S3.NUOVE))


# ---------------------------------------------------------------- collaudo finto

def run_storico_finto(tmp: Path, x: str, cfgdir: Path, ini2: Path, data: Path, sets: Path, modello_finto) -> Path:
    """Run storico finto di C o F (config RMS della serie 2, pesi «del 32112», tutti i passi del mix finto), con le
    predizioni finali dei quattro pacchetti della ricarica."""
    from limite_vl import f1_dati

    cfg = trainer.carica_config(cfgdir / R.nome_config(x))
    model, processor, _ = modello_finto(cfg, "cpu", adapter=ini2 / x, controlla_blocco=False)
    scenes, _ = f1_dati.scene_selezione(data / "selezione.jsonl")
    pngs = dati.carica_png(data / "png/addestramento.tar", scenes)
    run = tmp / "storici" / x
    run.mkdir(parents=True)
    out = trainer.addestra(model, processor, scenes, pngs, cfg, run, "cpu", log=lambda s: None)
    assert out["ok"], out
    ck = trainer.ultimo_checkpoint(run)
    model.remove_hooks()
    m2, processor, _ = modello_finto(cfg, "cpu", adapter=ck)
    (run / "predizioni").mkdir()
    for nome in FA3.PACCHETTI_RICARICA:
        rows, images, _ = trainer.pacchetto_valutazione(nome, data, sets)
        dati.scrivi_predizioni(run / "predizioni" / f"{nome}-passo-{FA.PASSI:06d}.jsonl",
                               trainer.predici(m2, processor, rows, images, cfg, "cpu"))
    m2.remove_hooks()
    return run


def test_collaudo_finto(tmp: Path):
    import pilota1_minibatch as mb

    falliti_prima = len(TR.FAILS)
    TR.test_collaudo_finto(tmp)
    check("collaudo finto: serie 2, collaudo diretto e collaudo RMS preparati (tests/test_f1_reiniezione_rms.py)",
          len(TR.FAILS) == falliti_prima, TR.FAILS[falliti_prima:])
    cfgdir, ini2, rms = tmp / "configs", tmp / "f1-architetture-2" / "iniziale", tmp / "rms"
    data, sets = tmp / "mm-1", tmp / "insiemi"
    lm0, vision0 = TA.componenti()

    def modello_finto(cfg, device, adapter=None, controlla_blocco=True):
        lm, vision = copy.deepcopy(lm0), copy.deepcopy(vision0)
        torch.manual_seed(cfg["seme"])
        model = modeling.LimiteVLForConditionalGeneration(trainer.vl_config(cfg, "-", "-"), lm, vision).to(device)
        trainer.controlla_modello(cfg, model)
        if adapter is not None:
            model.load_adapter(str(adapter), check_block=controlla_blocco)
        return model, TA.ProcessoreFinto(model.patch_order), {"finto": True, "violetto": "-", "snapshot_encoder": "-"}

    s3_salvati = {k: copy.deepcopy(getattr(S3, k)) for k in ("CONFIG_SHA256", "INIZIALE_SHA256", "ELEMENTI_NORM_RAMI",
                                                             "CONSUMATI_STORICI_SHA256", "IMPRONTE_CONGELATI",
                                                             "CHECKPOINT_STORICO_SHA256")}
    salvati = {"modello_reale": trainer.modello_reale, "snapshots": mb.snapshots, "VISION_DIM": FA3.VISION_DIM,
               "PASSI_COLLAUDO": FA3.PASSI_COLLAUDO, "RIGHE": FA3.RIGHE_RICARICA,
               "FA": {k: getattr(FA, k) for k in ("ESPOSIZIONI", "PASSI", "NUOVI_TOKEN_CACHE", "RIPETIZIONI_LATENZA", "RISCALDAMENTO_LATENZA",
                                                  "NUOVI_TOKEN_DECODIFICA", "SCARTATI_TEMPO")}}
    try:
        trainer.modello_reale = modello_finto
        mb.snapshots = lambda: {"siglip2": Path("-")}
        FA.ESPOSIZIONI, FA.PASSI = 160, 10
        FA.NUOVI_TOKEN_CACHE, FA.RIPETIZIONI_LATENZA, FA.RISCALDAMENTO_LATENZA, FA.NUOVI_TOKEN_DECODIFICA = 4, 2, 1, 3
        FA.SCARTATI_TEMPO = 1
        FA3.VISION_DIM, FA3.PASSI_COLLAUDO, FA3.RIGHE_RICARICA = 32, 3, 3
        S3.ELEMENTI_NORM_RAMI[POST] = 128
        storici = {x: run_storico_finto(tmp, x, cfgdir, ini2, data, sets, modello_finto) for x in FA3.VARIANTI}
        ini_st = {x: trainer.verifica_inizializzazione(trainer.carica_config(cfgdir / R.nome_config(x)), ini2 / x)
                  for x in FA3.VARIANTI}
        for x in FA3.VARIANTI:
            S3.CONFIG_SHA256[f"{x}2"] = provenance.sha256_file(cfgdir / R.nome_config(x))
            S3.INIZIALE_SHA256[f"{x}2"] = ini_st[x]["adapter_sha256"]
            S3.CHECKPOINT_STORICO_SHA256[f"{x}2"] = provenance.sha256_file(
                storici[x] / "checkpoint" / f"passo-{FA.PASSI:06d}" / modeling.ADAPTER_WEIGHTS)
        S3.CONSUMATI_STORICI_SHA256 = provenance.sha256_file(storici["C"] / "consumati.tsv")
        S3.IMPRONTE_CONGELATI = {k: trainer.impronta_sintetica(trainer.impronta(m)) for k, m in
                                 (("vision", vision0), ("language_model", lm0))}
        ini3 = tmp / "f1-architetture-3" / "iniziale"
        code_i = FA3.cmd_inizializza(Namespace(configs=cfgdir, precedenti=ini2, out=ini3))
        rec = json.loads((ini3.parent / "iniziale.json").read_text())
        falliti_i = [k for k, v in rec["controlli"].items() if not v]
        check("collaudo finto: inizializza conforme salvo le larghezze reali di SigLIP2 e Violetto",
              code_i == 1 and sorted(falliti_i) == ["C_larghezze_di_siglip2_e_violetto", "F_larghezze_di_siglip2_e_violetto"],
              {"falliti": falliti_i, "errore": rec.get("errore")})
        check("collaudo finto: pesi iniziali in sola lettura, digest dei tensori copiati uguali, block_norm aggiunti",
              not (ini3 / "F" / modeling.ADAPTER_WEIGHTS).stat().st_mode & 0o222
              and rec["varianti"]["F"]["aggiunti"] == FA3.nomi_block_norm("F")
              and all(d["32112"] == d["nuovo"] for d in rec["varianti"]["F"]["digest_tensori_copiati"].values()))
        rec["esito"] = "conforme"  # le larghezze piccole sono attese nel test
        (ini3.parent / "iniziale-test.json").write_text(json.dumps(rec))
        check("collaudo finto: configura rifiuta un record non conforme",
              raises(lambda: FA3.cmd_configura(Namespace(configs=cfgdir, record=ini3.parent / "iniziale.json", out=cfgdir)),
                     ValueError))
        FA3.cmd_configura(Namespace(configs=cfgdir, record=ini3.parent / "iniziale-test.json", out=cfgdir))
        for x in FA3.VARIANTI:
            S3.CONFIG_SHA256[f"{x}3"] = provenance.sha256_file(cfgdir / FA3.nome_config(x))
            S3.INIZIALE_SHA256[f"{x}3"] = rec["varianti"][x]["adapter_sha256"]
        cfg3 = {x: trainer.carica_config(cfgdir / FA3.nome_config(x)) for x in FA3.VARIANTI}
        check("collaudo finto: config F1/6 diverse dalle storiche solo in formato, norma_rami e inizializzazione",
              all(FL.chiavi_diverse({"a": trainer.carica_config(cfgdir / R.nome_config(x)), "b": c}) == sorted(S3.CAMPI_DIVERSI)
                  for x, c in cfg3.items()))
        # il record usato dal collaudo deve essere quello conforme: si sostituisce per il test
        (ini3.parent / "iniziale.json").chmod(0o644)
        (ini3.parent / "iniziale.json").write_text(json.dumps(rec))
        out = tmp / "collaudo-3"
        ns = dict(configs=cfgdir, iniziali=ini3, precedenti=ini2, storici=tmp / "storici", riferimento_rms=rms, dati=data,
                  insiemi=sets)
        code = FA3.cmd_collaudo(Namespace(**ns, out=out), device="cpu")
        rep = json.loads((out / "collaudo.json").read_text())
        check("collaudo finto, serie 3: conforme, codice 0, nessun errore", code == 0 and rep["esito"] == "conforme",
              {"errore": rep.get("errore"), "falliti": [k for k, v in rep["controlli"].items() if not v]})
        attesi = {f"{x}_{n}" for x in FA3.VARIANTI for n in (
            "quattro_patch_rami_uguali_al_calcolo_indipendente_congiunto", "passo_zero_uguale_bit_per_bit_alla_storica",
            "ingresso_reale_dei_rami_uguale_al_calcolo_indipendente", "formula_rms_in_fp32_sul_modello_vero",
            "gamma_e_beta_di_block_norm_esaminati_e_aggiornati_dal_passo_1", "gamma_e_beta_di_block_norm_cambiati_dopo_12_passi",
            "quattro_patch_coi_gamma_e_beta_addestrati", "rifiuti_incrociati_prima_di_toccare_i_pesi",
            "checkpoint_finale_storico_registrato_e_ricaricato_pre_shuffle",
            "storico_predizioni_rigenerate_uguali_salvo_quasi_pareggi", "backbone_congelati",
            "loss_e_gradiente_del_principale_al_passo_0_uguali_al_run_storico",
            "ordine_effettivo_uguale_ai_primi_12_passi_del_run_storico")} | {
            "F_perturbazione_ramo_24_dopo_blocco_2", "impronte_dei_congelati_uguali_ai_run_storici_all_inizio",
            "ingressi_diagnostici_uguali_al_collaudo_rms", "encoder_e_decoder_identici_a_fine_collaudo"}
        check("collaudo finto, serie 3: controlli attesi presenti", attesi <= set(rep["controlli"]),
              sorted(attesi - set(rep["controlli"])))
        pv = rep["per_variante"].get("F", {})
        check("collaudo finto, serie 3: ricarica storica con righe uguali e checkpoint del passo 3 con block_norm",
              pv.get("storico", {}).get("ricarica", {}).get("uguali") == 3 * len(FA3.PACCHETTI_RICARICA)
              and pv.get("checkpoint", {}).get("tensori_block_norm") == sorted(FA3.nomi_block_norm("F")))
        check("collaudo finto, serie 3: la cartella esistente si rifiuta",
              raises(lambda: FA3.cmd_collaudo(Namespace(**ns, out=out), device="cpu")))
        # manomissione: predizione storica alterata -> ricarica non conforme
        import shutil

        storici_m = tmp / "storici-m"
        shutil.copytree(tmp / "storici", storici_m)
        f = storici_m / "C" / "predizioni" / f"pilota-sviluppo-passo-{FA.PASSI:06d}.jsonl"
        righe = dati.leggi_jsonl(f)
        righe[0]["testo"] = righe[0]["testo"] + " alterata"
        f.write_text("".join(json.dumps(r) + "\n" for r in righe))
        rif_m = FA3.ricarica_predizioni(
            modello_finto(trainer.carica_config(cfgdir / R.nome_config("C")), "cpu",
                          adapter=storici_m / "C" / "checkpoint" / f"passo-{FA.PASSI:06d}")[0],
            TA.ProcessoreFinto("rows"), trainer.carica_config(cfgdir / R.nome_config("C")),
            {n: trainer.pacchetto_valutazione(n, data, sets)[:2] for n in FA3.PACCHETTI_RICARICA},
            storici_m / "C" / "predizioni", FA.PASSI, "cpu")
        check("collaudo finto: una predizione storica alterata non passa la ricarica (nessun quasi-pareggio)",
              not rif_m["ok"] and len(rif_m["diverse"]) == 1, rif_m["diverse"])
    finally:
        trainer.modello_reale = salvati["modello_reale"]
        mb.snapshots = salvati["snapshots"]
        FA3.VISION_DIM, FA3.PASSI_COLLAUDO, FA3.RIGHE_RICARICA = (salvati["VISION_DIM"], salvati["PASSI_COLLAUDO"],
                                                                   salvati["RIGHE"])
        for k, v in salvati["FA"].items():
            setattr(FA, k, v)
        for k, v in s3_salvati.items():
            setattr(S3, k, v)


# ---------------------------------------------------------------- punteggio finto

def run_nuovo_finto(base: Path, x: str, keys: dict, errori: dict, cfg: dict, arch: tuple, job: int,
                    commit: str = "c" * 40, ordine=None, senza_eos: set[str] = frozenset()) -> Path:
    """Run finto da 3.605 passi (come test_f1_architetture_selezione.run_architettura) con config e architettura date."""
    d = base / x
    e = tcp.esito(job, True, True, S.PASSO_FINALE, S.PASSO_FINALE)
    e["durata_s"] = 3600.0
    e["addestramento"].update({"inizializzazione_verificata": True,
                               "congelati_identici": {"vision": True, "language_model": True},
                               "impronta_congelati": {"vision": {"prima": "v", "dopo": "v"},
                                                      "language_model": {"prima": "l", "dopo": "l"}}})
    tcp.run_finto(d, S.PASSO_FINALE, [(job, e)], [(0, S.PASSO_FINALE)])
    (d / "config.json").write_text(json.dumps(cfg))
    (d / f"manifest-{job}.json").write_text(json.dumps({"codice": {"commit": commit}, "nodo": "nodo1",
                                                        "gpu": {"nome": "GPU finta", "uuid": "GPU-1"}}))
    with open(d / "consumati.tsv", "w", encoding="utf-8") as fh:
        fh.write("passo\tscena\n")
        for p, s in (ordine or TSEL.ORDINE):
            fh.write(f"{p}\t{s}\n")
    ck = d / "checkpoint" / f"passo-{S.PASSO_FINALE:06d}"
    ck.mkdir(parents=True)
    b, rami, modo, norma = arch
    vl = {"vision_feature_block": b, "aux_reinjection": modo, "vision_aux": [{"blocco_vit": k, "inserimento": i} for k, i in rami]}
    if norma == POST:
        vl["aux_norm_order"] = POST
    (ck / "vl_config.json").write_text(json.dumps(vl))
    (ck / "vl_adapter.safetensors").write_bytes(f"pesi {x} {job}".encode())
    for step, names in ((500, cfg["valutazioni_intermedie"]), (2000, cfg["valutazioni_intermedie"]),
                        (S.PASSO_FINALE, cfg["valutazioni_finali"])):
        for n in names:
            rows = TSEL.predizioni_con_errori(keys[n], errori.get(n, set()) if step == S.PASSO_FINALE else set())
            if step == S.PASSO_FINALE:
                for r in rows:
                    if r["id"] in senza_eos:
                        r.update(eos=False, token_generati=32, testo="nessuna")
            tcp.scrivi(d / f"predizioni/{n}-passo-{step:06d}.jsonl", rows)
    return d


def test_punteggio_finto(tmp: Path):
    ck, pk = TSEL.chiavi_complete(tmp)
    keys = P.carica_chiavi(ck, pk)
    strutt = S.struttura(keys)
    dati_d = TSEL.dati_finti(tmp)
    tsv = TSEL.tsv_finto(tmp / "campione.tsv", keys)
    pag = {k["id"] for k in keys["mm-sviluppo"] if k["compito"] == "pagine/cella"}
    coords = sorted({k["coppia"] for k in keys["pilota-sviluppo"] if k["compito"] == "coords"})
    cid = lambda cs: {k["id"] for k in keys["pilota-sviluppo"] if k["coppia"] in cs}  # noqa: E731
    unimer = sorted(k["id"] for k in keys["supplemento-32090"] if k["sorgente"] == "unimer")
    errori = {"C2": {"mm-sviluppo": pag}, "F2": {"pilota-sviluppo": cid(coords[:2])},
              "C3": {"mm-sviluppo": pag, "pilota-sviluppo": cid(coords[:1])}, "F3": {"supplemento-32090": set(unimer[:1])}}
    s3_salvati = {k: copy.deepcopy(getattr(S3, k)) for k in (
        "CONFIG", "CONFIG_SHA256", "INIZIALE_SHA256", "PREDIZIONI_STORICHE_SHA256", "CHECKPOINT_STORICO_SHA256",
        "CONSUMATI_STORICI_SHA256", "SEQUENZA_SHA256", "IMPRONTE_CONGELATI", "PUNTEGGIO_32171_SHA256")}
    fa3_salvati = {k: copy.deepcopy(getattr(FA3, k)) for k in ("F_C_22_10", "COORDINATE_22_10")}
    try:
        storici = tmp / "storici"
        for i, x in enumerate(FA3.VARIANTI):
            run_nuovo_finto(storici, x, keys, errori[f"{x}2"], json.loads((ROOT / S.CONFIG[x]).read_text()),
                            S3.ARCHITETTURA[f"{x}2"], 34100 + i)
        cfgs3 = {}
        for x in FA3.VARIANTI:
            c = FA3.config_nuova(trainer.carica_config(ROOT / S.CONFIG[x]), "e" * 64, "prova")
            p = tmp / FA3.nome_config(x)
            p.write_text(json.dumps(c, indent=1) + "\n")
            S3.CONFIG[f"{x}3"] = str(p)
            S3.CONFIG_SHA256[f"{x}3"] = provenance.sha256_file(p)
            S3.INIZIALE_SHA256[f"{x}3"] = "e" * 64
            cfgs3[x] = c
        S3.PREDIZIONI_STORICHE_SHA256 = {f"{x}2": {f.name: provenance.sha256_file(f)
                                                    for f in sorted((storici / x / "predizioni").glob("*.jsonl"))}
                                          for x in FA3.VARIANTI}
        S3.CHECKPOINT_STORICO_SHA256 = {f"{x}2": provenance.sha256_file(
            storici / x / "checkpoint" / f"passo-{S.PASSO_FINALE:06d}" / "vl_adapter.safetensors") for x in FA3.VARIANTI}
        S3.CONSUMATI_STORICI_SHA256 = provenance.sha256_file(storici / "C" / "consumati.tsv")
        S3.SEQUENZA_SHA256 = "s" * 64
        S3.IMPRONTE_CONGELATI = {"vision": "v", "language_model": "l"}
        # «punteggio 32171» dalle storiche finte
        val = FA3.valuta_varianti({v: storici / S3.LETTERA[v] for v in S3.STORICHE}, keys)
        st, ct = {}, {}
        for v in S3.STORICHE:
            st[v], ct[v] = P.stime_passo(val[v][S.PASSO_FINALE], keys, strutt)
        rep = S.bootstrap({S3.LETTERA[v]: ct[v] for v in S3.STORICHE})
        rif = {"passi": {S3.LETTERA[v]: {str(S.PASSO_FINALE): {"punteggi": {k: float(x) for k, x in st[v].items()}}}
                         for v in S3.STORICHE},
               "ic95_varianti": {S3.LETTERA[v]: {k: [float(y) for y in np.percentile(rep[S3.LETTERA[v]][k], [2.5, 97.5])]
                                                 for k in S.PUNTEGGI} for v in S3.STORICHE}}
        rif_path = tmp / "punteggi-32171.json"
        rif_path.write_text(json.dumps(rif))
        S3.PUNTEGGIO_32171_SHA256 = provenance.sha256_file(rif_path)
        diff = S.differenze(st, S.bootstrap(ct), confronti=S3.CONFRONTI_DESCRITTIVI)["F2-C2"]
        FA3.F_C_22_10 = {k: (round(100 * diff[k]["differenza"], 1), round(100 * diff[k]["ic95"][0], 1),
                             round(100 * diff[k]["ic95"][1], 1)) for k in FA3.F_C_22_10}
        FA3.COORDINATE_22_10 = {v: (ct[v][S3.COORDINATE]["totale_c"], 150) for v in S3.STORICHE}

        def fa(nome: str, ttft: dict, **mod) -> tuple[int, dict]:
            runs = tmp / nome / "run"
            for i, x in enumerate(FA3.VARIANTI):
                run_nuovo_finto(runs, x, keys, errori[f"{x}3"], cfgs3[x], S3.ARCHITETTURA[f"{x}3"], 34200 + i,
                                senza_eos=set(unimer[1:3]) if x == "F" else set(), **mod.get(x, {}))
            paths = {**{f"{x}3": runs / x for x in FA3.VARIANTI}, **{f"{x}2": storici / x for x in FA3.VARIANTI}}
            var = {v: {"checkpoint": str(paths[v] / "checkpoint" / f"passo-{S.PASSO_FINALE:06d}"),
                       "adapter_sha256": provenance.sha256_file(paths[v] / "checkpoint" / f"passo-{S.PASSO_FINALE:06d}"
                                                                / "vl_adapter.safetensors"),
                       "parametri_visivi_attivi": {"C3": 412349520, "F3": 450376944, "C2": 412335696, "F2": 450356208}[v]}
                   for v in S3.VARIANTI}
            sint = {v: {"ttft_s": {"mediana": ttft[v], "ampiezza": 0.0005}, "prefill_s": {"mediana": ttft[v] - 0.003,
                                                                                       "ampiezza": 0.0005}}
                    for v in S3.VARIANTI}
            lat = tmp / nome / "latenza.json"
            lat.write_text(json.dumps({"formato": FA3.FORMATO_LATENZA, "esito": "conforme", "job_id": "34300",
                                       "gpu": {"nome": "GPU finta", "uuid": "GPU-1"}, "varianti": var, "sintesi": sint}))
            out = tmp / nome / "punteggio"
            code = FA3.cmd_punteggio(Namespace(runs=runs, storici=storici, dati=dati_d, chiave=ck, chiave_pilota=pk,
                                               latenza=lat, tsv_32109=tsv, punteggio_32171=rif_path, out=out))
            return code, json.loads((out / "punteggi.json").read_text())

        ttft = {"C3": 0.071, "F3": 0.074, "C2": 0.0712, "F2": 0.0742}
        code, r = fa("valido", ttft)
        falliti = sorted(k for k, v in r["controlli"].items() if not v)
        check("punteggio finto: valido, 32171 riprodotto", code == 0 and r["validi"] and r["riproduzione_32171"]["ok"], falliti)
        check("punteggio finto: confronti C3 − C2, F3 − F2, F3 − C3 e F2 − C2",
              sorted(r.get("confronti", {})) == sorted(["C3-C2", "F3-F2", "F3-C3", "F2-C2"]))
        d = r.get("decisione", {})
        check("punteggio finto: F3 riferimento, C3 esclusa per le pagine, scelta F3",
              d.get("riferimento") == "F3" and d.get("scelta") == "F3" and "C3" in d.get("escluse", {}), d)
        pc = r["pagine_e_coordinate"]["C3-C2"][S3.COORDINATE]
        check("punteggio finto: coordinate per componente (C3 una coppia sotto, C2 nessuna)",
              pc["C3"][0] == pc["C2"][0] - 1 and abs(pc["differenza"] + 1 / pc["C3"][1]) < 1e-12, pc)
        sup = r["supplemento"]["F3"]["unimer"]
        check("punteggio finto: UniMER di F3 con due uscite senza EOS a 32 token",
              sup["senza_eos_al_limite_di_32_token"] == 2 and sup["corrette"] == sup["n"] - 3, sup)
        check("punteggio finto: per stile, passi intermedi, per_id e TABELLA",
              "pagine|stili noti" in r["per_stile"]["C3"] and set(r["letture_intermedie"]) == {"500", "2000"}
              and (tmp / "valido/punteggio/per_id.jsonl").is_file()
              and "Pagine e coordinate" in (tmp / "valido/punteggio/TABELLA.md").read_text())
        righe = dati.leggi_jsonl(tmp / "valido/punteggio/per_id.jsonl")
        check("punteggio finto: per_id con le quattro varianti e le uscite del supplemento",
              all(all(v in x for v in S3.VARIANTI) for x in righe)
              and all("uscite" in x for x in righe if x["pacchetto"] == "supplemento-32090"))
        ordine = TSEL.ORDINE[:16] + list(reversed(TSEL.ORDINE[16:32])) + TSEL.ORDINE[32:]
        code2, r2 = fa("ordine", ttft, C={"ordine": ordine})
        check("punteggio finto: non valido con un ordine diverso nel run nuovo",
              code2 == 1 and not r2["validi"]
              and r2["controlli"].get("ordine_effettivo_uguale_a_ordine_tsv_e_ai_consumati_storici_C3") is False
              and r2["decisione"]["scelta"] is None)
    finally:
        for k, v in s3_salvati.items():
            setattr(S3, k, v)
        for k, v in fa3_salvati.items():
            setattr(FA3, k, v)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    test_quattro_patch()
    with tempfile.TemporaryDirectory() as td:
        test_modello_e_ricarica(Path(td))
    with tempfile.TemporaryDirectory() as td:
        test_trainer_e_pesi(Path(td))
    with tempfile.TemporaryDirectory() as td:
        test_selezione(Path(td))
    with tempfile.TemporaryDirectory() as td:
        test_punteggio_finto(Path(td))
    if os.environ.get("LIMITE_SALTA_COLLAUDI_SIMULATI") == "1":  # verifiche mirate (scheda §26); il collaudo finto della serie 3 richiama quelli RMS e di base
        print("collaudo finto saltato (LIMITE_SALTA_COLLAUDI_SIMULATI=1)")
    else:
        with tempfile.TemporaryDirectory() as td:
            test_collaudo_finto(Path(td))
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
