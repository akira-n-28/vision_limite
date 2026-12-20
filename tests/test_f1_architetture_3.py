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
  "pre-shuffle", γ e β di block_norm in AdamW senza weight decay, verifica_inizializzazione con l'ordine dei pesi; tre
  passi del trainer sul C piccolo: γ e β di block_norm fermi al passo 0 (seconde matrici dei rami a zero), raggiunti
  dal gradiente al passo 1 e aggiornati;
- pesi iniziali: stato_nuovo (norm per patch tolta solo se vale 1 e 0, block_norm 1 e 0 aggiunta), digest per tensore;
- metriche comuni del bootstrap per componente, tassi per stile e differenze appaiate.
La simulazione del punteggio dei quattro run della serie 3 si legge alla revisione 5947968.
Il collaudo finto da capo a fondo della serie 3 (run storici finti di C e F, inizializza, configura e collaudo su CPU,
con manomissioni) è alla revisione 5410c38.
Importa torch e transformers: in un job CPU o sul portatile."""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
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
import f1_livello as FL  # noqa: E402
import pilota1_addestramento as trainer  # noqa: E402
import test_f1_architetture as TA  # noqa: E402
import test_f1_architetture_selezione as TSEL  # noqa: E402
import test_f1_reiniezione_rms as TR  # noqa: E402
from limite_vl import f1_selezione as S  # noqa: E402
from limite_vl import f1_selezione_3 as S3  # noqa: E402
from limite_vl import f1_valutazione as V  # noqa: E402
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
    check("pesi iniziali: hash delle config e degli adapter dichiarati nelle config di C3 e F3",
          S3.registrate() and all(provenance.sha256_file(ROOT / S3.CONFIG[v]) == S3.CONFIG_SHA256[v]
                                 and trainer.carica_config(ROOT / S3.CONFIG[v])["inizializzazione"]["adapter_sha256"]
                                 == S3.INIZIALE_SHA256[v] for v in S3.NUOVE))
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
    # tre passi del trainer (dal collaudo finto della serie 3, ritirato, l'unico che li esaminava): γ e β di block_norm
    # fermi al passo 0 con le seconde matrici dei rami a zero, poi raggiunti dal gradiente e aggiornati
    scenes, pngs = TA.scene_finte(48)
    m = TA.variante("C", lm, vision, projector_input_norm="layernorm-affine", aux_reinjection="rms", aux_norm_order=POST)
    (tmp / "tre-passi").mkdir()
    out = trainer.addestra(m, TA.ProcessoreFinto(), scenes, pngs, c6, tmp / "tre-passi", "cpu", max_passi=3,
                           log=lambda s: None)
    an = FA.analisi_passi(dati.leggi_jsonl(tmp / "tre-passi" / "passi.jsonl"), c6, [8, 16], totale=3)
    esaminati = sorted(n for b in ("8", "16") for n in an["primi_passi_gamma_e_beta"].get(b, {}))
    check("trainer: tre passi conformi; γ e β di block_norm esaminati, fermi al passo 0, raggiunti dal gradiente al "
          "passo 1 e aggiornati", out["ok"] and an["ok"] and esaminati == sorted(FA3.nomi_block_norm("C")),
          {b: v for b, v in an["rami"].items() if not v["ok"]} or an["primi_passi_gamma_e_beta"])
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


# ---------------------------------------------------------------- metriche condivise

def test_metriche(tmp: Path):
    ck, pk = TSEL.chiavi_complete(tmp)
    keys = V.carica_chiavi(ck, pk)
    strutt = S.struttura(keys)
    rng = np.random.default_rng(3)
    corr = {v: {p: {k["id"]: int(rng.random() < q) for k in keys[p]} for p in V.COMPONENTI}
            for v, q in (("x", 0.7), ("y", 0.6))}
    cont = {v: S.conteggi(strutt, corr[v]) for v in corr}
    rep = S.bootstrap(cont, repliche=500)
    rep3, comp = S3.bootstrap_componenti(cont, repliche=500)
    sub = S.bootstrap({"x": cont["x"]}, repliche=500)
    check("metriche: bootstrap_componenti uguale a f1_selezione.bootstrap (e indipendente dall'insieme di varianti)",
          all(np.array_equal(rep[v][k], rep3[v][k]) for v in cont for k in S.PUNTEGGI)
          and all(np.array_equal(sub["x"][k], rep["x"][k]) for k in S.PUNTEGGI))
    stili = {v: S3.per_stile(S3.tassi_esatti(cont[v])) for v in cont}
    stime = S.punteggi(S.totali(cont["x"]))
    check("metriche: famiglie = metà stili noti + metà stile nuovo (frazioni esatte)",
          all(stime[f] == (stili["x"][f"{f}|stili noti"] + stili["x"][f"{f}|stile nuovo"]) / 2 for f in S.COMPITI_MM))
    pr = {v: S3.per_stile(comp[v]) for v in cont}
    diff = S3.differenze_stile(stili, pr, [("x", "y")])["x-y"]
    check("metriche: tassi per stile e IC95 delle differenze appaiate",
          all(len(pr["x"][k]) == 500 and diff[k]["differenza"] == float(t - stili["y"][k])
              and np.array_equal(diff[k]["ic95"], np.percentile(pr["x"][k] - pr["y"][k], [2.5, 97.5]))
              for k, t in stili["x"].items()))
    n = S3.COORDINATE
    d = S3.differenze_componenti(cont, comp, [("x", "y")], nomi=[n])["x-y"][n]
    check("metriche: differenza per componente coi conteggi, IC95 appaiato e del solo componente",
          n == "geometria|pilota-sviluppo|coords"
          and d["differenza"] == float(Fraction(cont["x"][n]["totale_c"] - cont["y"][n]["totale_c"], 150))
          and d["ic95"][0] <= d["differenza"] <= d["ic95"][1] and len(d["ic95_solo_componente"]) == 2)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    test_quattro_patch()
    with tempfile.TemporaryDirectory() as td:
        test_modello_e_ricarica(Path(td))
    with tempfile.TemporaryDirectory() as td:
        test_trainer_e_pesi(Path(td))
    with tempfile.TemporaryDirectory() as td:
        test_metriche(Path(td))
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
