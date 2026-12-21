#!/usr/bin/env python3
"""Test CPU della reiniezione riscalata in C e F (VLConfig.aux_reinjection "rms", scripts/f1_reiniezione_rms.py,
docs/SCHEDA_PILOTA_1.md §21), coi modelli piccoli veri di tests/test_f1_architetture.py (Violetto di 48 blocchi con MUDD
ai siti 24 e 47, SigLIP2 di 27 blocchi). Controlla:
- formula (modeling.reinjection_sum): h + sqrt(mean(h²)) · r lungo i canali, una scala per token, un solo
  arrotondamento al dtype dello stato, r = 0 lascia h uguale bit per bit, somma diretta invariata, modalità ignota =
  errore; gradienti: ∂/∂h identità (scala fermata), ∂/∂r = scala, anche con lo stato in bf16;
- modello: "rms" solo con rami reiniettati; maschera delle posizioni immagine e formula sul modello con residui non
  nulli (lotto con griglia rettangolare, padding e due immagini), con una manomissione che la prova deve vedere; passo
  zero uguale bit per bit alla somma diretta coi rami a zero (logit in valutazione e in addestramento, x0, uscite dei
  blocchi, tap del MUDD); solo testo uguale a Violetto; cache contro forward completo con residui non nulli e una
  reiniezione nel prefill;
- gradienti nel modello: al passo zero gradiente nullo sulla prima matrice e non nullo sulla seconda; con residui non
  nulli il gradiente della seconda matrice è Σ scala · g · aᵀ (contro Σ g · aᵀ della somma diretta) e quello che arriva
  allo stato prima della somma è uguale a quello dopo;
- ricarica: vl_config.json registra la modalità; rifiuti incrociati prima di toccare i pesi; checkpoint storico senza
  campo = somma diretta, accettato da "rms" solo come pesi iniziali; verifica_inizializzazione ammette una modalità
  diversa solo con le uscite dei rami reiniettati a zero;
- trainer, con le config registrate della serie 2 (C e B in limite-vl-f1/4) e della C riscalata (limite-vl-f1/5):
  reiniezione obbligatoria in F1/5 e rifiutata in F1/4, "rms" solo con rami reiniettati, "diretta" anche con la fusione,
  vl_config.
La produzione delle config RMS (config_rms) e la regola registrata del confronto storico (bootstrap stratificato,
decisione, abbinamento per variante, pacchetto e ID) si leggono alla revisione f6bc4c7.
Il collaudo finto da capo a fondo (config RMS, collaudo RMS di C e F contro quello diretto, diagnosi e confronto su CPU)
è alla revisione 5410c38.
Importa torch e transformers: in un job CPU o sul portatile."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import f1_architetture as FA  # noqa: E402
import f1_livello as FL  # noqa: E402
import f1_reiniezione_rms as R  # noqa: E402
import pilota1_addestramento as trainer  # noqa: E402
import test_f1_architetture as TA  # noqa: E402
from limite_vl import modeling  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402
from limite_vl.processing import IMAGE_PAD_ID  # noqa: E402

FAILS: list[str] = []
NORM = "layernorm-affine"


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


raises = FL.raises


def scala(h):
    return h.float().pow(2).mean(dim=-1, keepdim=True).sqrt()


# ---------------------------------------------------------------- formula

def test_formula():
    torch.manual_seed(0)
    h = torch.randn(5, 16) * torch.tensor([0.1, 1.0, 10.0, 100.0, 1000.0])[:, None]
    r = torch.randn(5, 16) * 0.01
    out = modeling.reinjection_sum(h, r, "rms")
    s64 = (h.double() ** 2).mean(-1, keepdim=True).sqrt()
    check("formula: h + sqrt(mean(h²)) · r in float32, uguale al calcolo indipendente in float64 entro 1e-6",
          torch.allclose(out.double(), h.double() + s64 * r.double(), rtol=1e-6, atol=0))
    check("formula: bit per bit uguale a h + scala · r con la scala per token lungo i canali",
          torch.equal(out, h + scala(h) * r) and scala(h).shape == (5, 1)
          and len(set(scala(h).flatten().tolist())) == 5)
    check("formula: la somma diretta resta h + r", torch.equal(modeling.reinjection_sum(h, r, "diretta"), h + r)
          and torch.equal(modeling.reinjection_sum(h, r), h + r))
    hb = h.to(torch.bfloat16)
    ob = modeling.reinjection_sum(hb, r, "rms")
    check("formula: stato bf16, un solo arrotondamento al dtype dello stato",
          ob.dtype == torch.bfloat16 and torch.equal(ob, (hb.float() + scala(hb) * r).to(torch.bfloat16)))
    z = torch.zeros_like(r)
    check("formula: r = 0 lascia h uguale bit per bit (bf16 e float32, entrambe le modalità)",
          all(torch.equal(modeling.reinjection_sum(t, z, m), t) for t in (h, hb) for m in ("rms", "diretta")))
    check("formula: modalità ignota = errore", raises(lambda: modeling.reinjection_sum(h, r, "somma"), ValueError))
    # gradienti: scala fermata, via diretta di h e via di r differenziabili
    h1 = (torch.randn(4, 8) * 3).requires_grad_()
    r1 = (torch.randn(4, 8) * 0.1).requires_grad_()
    g = torch.randn(4, 8)
    modeling.reinjection_sum(h1, r1, "rms").backward(g)
    s1 = scala(h1.detach())
    check("gradienti: ∂/∂h = identità (scala fermata), ∂/∂r = scala · g", torch.equal(h1.grad, g)
          and torch.equal(r1.grad, s1 * g))
    h2 = h1.detach().clone().requires_grad_()
    (h2 + scala(h2) * r1.detach()).backward(g)
    check("gradienti: senza fermare la scala il gradiente di h sarebbe diverso (il controllo discrimina)",
          not torch.allclose(h2.grad, g))
    hb1 = (torch.randn(4, 8) * 30).to(torch.bfloat16).requires_grad_()
    rb1 = (torch.randn(4, 8) * 0.1).requires_grad_()
    gb = torch.randn(4, 8).to(torch.bfloat16)
    modeling.reinjection_sum(hb1, rb1, "rms").backward(gb)
    check("gradienti: stato bf16, ∂/∂h = g e ∂/∂r = scala · g", torch.equal(hb1.grad, gb)
          and torch.equal(rb1.grad, scala(hb1.detach()) * gb.float()))


# ---------------------------------------------------------------- modello

def variante(x, modo="diretta", **over):
    return TA.variante(x, projector_input_norm=NORM, aux_reinjection=modo, **over)


def rami_di(model):
    return [b for b, _ in model.aux]


def test_modello():
    lm, vision = TA.componenti()
    diag, ex1, ex2 = TA.lotto_diagnostico()
    proc = TA.ProcessoreFinto()
    testo = {"input_ids": torch.as_tensor(FA.esempio_testo(proc, "What is 2 + 3?", "f1-prefill-vuoto").input_ids,
                                          dtype=torch.long)[None]}
    violetto_testo = FA.logit_su_lm(lm, testo)
    check("modello: «rms» rifiutato senza rami reiniettati (A, B, D, E) e modalità ignota rifiutata",
          all(raises(lambda x=x: variante(x, "rms"), ValueError) for x in ("A", "B", "D", "E"))
          and raises(lambda: variante("C", "somma"), ValueError))
    prompt = FA.esempio_due_immagini(proc, TA.png(32, 64, 2), TA.png(64, 64, 3), "Two?", None, "f1-prefill-vuoto")
    for x in ("C", "F"):
        md = variante(x)
        tr_d = FA.cattura(md, diag, "eval")
        train_d = FA.logit_su(md, diag, "train")
        with FA.perturbato(md, rami_di(md)):
            f_d = R.verifica_formula(md, diag)
            pert_d = FA.logit_su(md, diag, "eval")
        md.remove_hooks()
        mr = variante(x, "rms")
        check(f"modello {x}: stessi tensori dell'adapter della somma diretta (la modalità non consuma il generatore)",
              FL.adapter_uguali(FL.adapter_cpu(mr), FL.adapter_cpu(md)))
        tr = FA.cattura(mr, diag, "eval")
        conf = FA.confronta_tracce(tr_d, tr)
        check(f"passo zero {x}: logit, embedding, x0, uscite dei blocchi e tap del MUDD uguali bit per bit alla somma diretta",
              conf["logit"]["uguali"] and conf["embedding"]["uguali"] and conf["x0"]["uguali"]
              and conf["prima_uscita_diversa"] is None
              and all(d["uguali"] for site in conf["mudd"].values() for d in site.values()))
        check(f"passo zero {x}: logit in addestramento uguali bit per bit", FL.uguali(FA.logit_su(mr, diag, "train"), train_d))
        with FA.perturbato(mr, rami_di(mr)):
            f_r = R.verifica_formula(mr, diag)
            pert_r = FA.logit_su(mr, diag, "eval")
        rein = sorted(str(d) for _, d in mr.aux)
        check(f"formula {x}: stato scritto = bf16(h + rms(h) · r) nelle posizioni immagine, invariato fuori, con griglia "
              "rettangolare, padding e due immagini", f_r["ok"] and sorted(f_r["blocchi"]) == rein
              and all(b["posizioni"] == int((diag["input_ids"] == IMAGE_PAD_ID).sum()) for b in f_r["blocchi"].values()),
              {k: {kk: v[kk] for kk in ("stato_scritto_uguale_alla_formula", "fuori_dalle_immagini_invariato")}
               for k, v in f_r["blocchi"].items()})
        check(f"formula {x}: diversa dalla somma diretta degli stessi residui; la somma diretta passa la sua prova",
              all(b["diverso_dalla_somma_diretta"] for b in f_r["blocchi"].values()) and f_d["ok"]
              and not any(b["diverso_dalla_somma_diretta"] for b in f_d["blocchi"].values()))
        check(f"formula {x}: aggiornamento riscalato più grande del ramo grezzo (stato con RMS > 1) e quota misurata",
              all(b["rms_aggiornamento"] > b["rms_ramo"] and b["quota_scritta"] is not None for b in f_r["blocchi"].values()),
              {k: (round(v["rms_stato"], 3), round(v["rms_ramo"], 4), round(v["rms_aggiornamento"], 4))
               for k, v in f_r["blocchi"].items()})
        check(f"formula {x}: con residui non nulli le due modalità danno logit diversi", not FL.uguali(pert_r, pert_d))
        # manomissione: l'hook somma in modo diretto anche con la modalità rms
        originale = modeling.reinjection_sum
        try:
            modeling.reinjection_sum = lambda h, r, mode="diretta": originale(h, r, "diretta")
            with FA.perturbato(mr, rami_di(mr)):
                f_m = R.verifica_formula(mr, diag)
        finally:
            modeling.reinjection_sum = originale
        check(f"formula {x}: una somma diretta al posto della riscalata non passa la prova", not f_m["ok"])
        check(f"solo testo {x}: logit uguali a Violetto", FL.uguali(FA.logit_su(mr, testo, "eval"), violetto_testo))
        with FA.perturbato(mr, rami_di(mr), sigma=FA.SIGMA_CACHE):
            p = FA.parita_cache(mr, prompt, "cpu")
        n_img = p["token_immagine_prompt"]
        check(f"cache {x}: generazione con la cache contro forward completo con residui non nulli, una reiniezione nel "
              "prefill per blocco", p["entro_tolleranza"] and p["token_uguali_salvo_quasi_pareggi"] and all(
                  sorted(str(r[0]) for r in p[k]) == rein and all(r[1] == n_img for r in p[k])
                  for k in ("reiniezioni_generazione", "reiniezioni_forward")), {"diff_max": p["diff_max"]})
        mr.remove_hooks()


def gradienti_seconda_matrice(model, batch, blocco: int, dest: int) -> dict:
    """Un forward e un backward in addestramento coi residui del ramo `blocco` (inserito dopo il blocco `dest` del
    decoder): gradiente della seconda matrice e attesa Σ_t s_t · g_t · a_tᵀ (s_t = 1 nella somma diretta), gradiente
    dello stato prima e dopo la somma."""
    cap: dict = {}
    layer = model.language_model.model.layers[dest]
    fc2 = model.aux_projectors[str(blocco)].fc2

    def prima(m, a, o):
        cap["h"] = o[0].detach().clone()
        o[0].register_hook(lambda g: cap.__setitem__("g_prima", g.detach().clone()))

    def dopo(m, a, o):
        o[0].register_hook(lambda g: cap.__setitem__("g_dopo", g.detach().clone()))

    hooks = [layer.register_forward_hook(prima, prepend=True), layer.register_forward_hook(dopo),
             fc2.register_forward_hook(lambda m, a, o: cap.__setitem__("a", a[0].detach().clone()))]
    try:
        FA.imposta_modo(model, "train")
        model.zero_grad(set_to_none=True)
        model(**batch).loss.backward()
    finally:
        for h in hooks:
            h.remove()
    img = batch["input_ids"] == IMAGE_PAD_ID
    g = cap["g_dopo"][img].float()
    s = scala(cap["h"][img]) if model.config.aux_reinjection == "rms" else torch.ones(g.shape[0], 1)
    return {"grad": fc2.weight.grad.detach().clone(), "attesa": (s * g).t() @ cap["a"],
            "prima_uguale_dopo": bool(torch.equal(cap["g_prima"], cap["g_dopo"])),
            "fc1": model.aux_projectors[str(blocco)].fc1.weight.grad}


def test_gradienti_modello():
    # un esempio: immagine 64×96 col seme 11, domanda e risposta fisse, contratto f1-prefill-vuoto; solo i tensori
    ex = dati.esempio(TA.ProcessoreFinto(), TA.png(64, 96, 11), "Where is L?", "first answer", "f1-prefill-vuoto")
    batch = {k: v for k, v in trainer.collate([ex]).items() if torch.is_tensor(v)}
    out = {}
    for modo in ("diretta", "rms"):
        m = variante("C", modo)
        m.set_trainable("f1")
        zero = gradienti_seconda_matrice(m, batch, 16, 1)
        check(f"gradienti nel modello ({modo}): al passo zero gradiente nullo sulla prima matrice, non nullo sulla seconda",
              zero["fc1"] is not None and not bool(zero["fc1"].any()) and bool(zero["grad"].any()))
        with FA.perturbato(m, [8, 16]):
            out[modo] = gradienti_seconda_matrice(m, batch, 16, 1)
        m.zero_grad(set_to_none=True)
        m.remove_hooks()
        v = out[modo]
        rel = float((v["grad"] - v["attesa"]).norm() / v["attesa"].norm())
        check(f"gradienti nel modello ({modo}): seconda matrice = Σ {'scala · ' if modo == 'rms' else ''}g · aᵀ (entro 1e-5)",
              rel <= 1e-5, rel)
        check(f"gradienti nel modello ({modo}): lo stato prima della somma riceve lo stesso gradiente di quello dopo",
              v["prima_uguale_dopo"])
    # nei modelli piccoli lo stato ha RMS vicino a 1, quindi la scala cambia il gradiente di poco (in Violetto 29-2.890)
    rapporto = float(out["rms"]["grad"].norm() / out["diretta"]["grad"].norm())
    check("gradienti nel modello: la scala cambia il gradiente della seconda matrice (rms contro diretta)",
          not torch.allclose(out["rms"]["grad"], out["diretta"]["grad"], rtol=1e-3, atol=0), round(rapporto, 3))


# ---------------------------------------------------------------- ricarica e trainer

# Config registrate di C a somma diretta (serie 2, limite-vl-f1/4) e riscalata (limite-vl-f1/5), e di B con la fusione
# all'ingresso, senza rami reiniettati (limite-vl-f1/4).
CONFIG_C = {"diretta": ROOT / "config/runs/f1-architetture-2-C.json",
            "rms": ROOT / "config/runs/f1-architetture-2-rms-C.json"}
CONFIG_B = ROOT / "config/runs/f1-architetture-2-B.json"


def config_c(modo: str, sha: str | None = None) -> dict:
    """Config registrata di C nella modalità data; con sha, l'adapter di prova al posto dei pesi iniziali del 32112."""
    cfg = trainer.carica_config(CONFIG_C[modo])
    return cfg if sha is None else {**cfg, "inizializzazione": {"adapter_sha256": sha, "origine": "prova"}}


def senza_campo(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    vl = json.loads((dst / modeling.ADAPTER_CONFIG).read_text())
    vl.pop("aux_reinjection")
    (dst / modeling.ADAPTER_CONFIG).write_text(json.dumps(vl, indent=1) + "\n")
    return dst


def test_ricarica(tmp: Path):
    diag, _, _ = TA.lotto_diagnostico()
    m = variante("C", "rms")
    with torch.no_grad():
        for b in rami_di(m):
            m.aux_projectors[str(b)].fc2.weight.normal_(0, 0.05)
    m.save_adapter(str(tmp / "rms"))
    vl = json.loads((tmp / "rms" / modeling.ADAPTER_CONFIG).read_text())
    check("ricarica: vl_config.json registra aux_reinjection «rms»", vl.get("aux_reinjection") == "rms")
    prima = FA.logit_su(m, diag, "eval")
    m.remove_hooks()
    m2 = variante("C", "rms")
    m2.load_adapter(str(tmp / "rms"))
    check("ricarica: il modello rms rilegge il checkpoint con gli stessi logit", FL.uguali(FA.logit_su(m2, diag, "eval"), prima))
    m2.remove_hooks()
    md = variante("C")
    md.save_adapter(str(tmp / "diretta"))
    before = FL.adapter_cpu(md)
    check("ricarica: la somma diretta rifiuta il checkpoint rms prima di toccare i pesi",
          raises(lambda: md.load_adapter(str(tmp / "rms")), ValueError) and FL.adapter_uguali(FL.adapter_cpu(md), before))
    storico = senza_campo(tmp / "diretta", tmp / "storico")
    md.load_adapter(str(storico))
    check("ricarica: un checkpoint storico senza il campo è della somma diretta",
          json.loads((tmp / "diretta" / modeling.ADAPTER_CONFIG).read_text())["aux_reinjection"] == "diretta")
    md.remove_hooks()
    m3 = variante("C", "rms")
    before = FL.adapter_cpu(m3)
    check("ricarica: rms rifiuta il checkpoint diretto e quello storico (controllo stretto) prima di toccare i pesi",
          raises(lambda: m3.load_adapter(str(tmp / "diretta")), ValueError)
          and raises(lambda: m3.load_adapter(str(storico)), ValueError) and FL.adapter_uguali(FL.adapter_cpu(m3), before))
    m3.load_adapter(str(storico), check_block=False)
    check("ricarica: rms accetta lo storico come pesi iniziali (check_block=False)", True)
    strano = senza_campo(tmp / "diretta", tmp / "strano")
    vl = json.loads((strano / modeling.ADAPTER_CONFIG).read_text())
    vl["aux_reinjection"] = "somma"
    (strano / modeling.ADAPTER_CONFIG).write_text(json.dumps(vl))
    check("ricarica: una modalità ignota nel vl_config.json è un errore anche per i pesi iniziali",
          raises(lambda: m3.load_adapter(str(strano), check_block=False), ValueError))
    m3.remove_hooks()
    # verifica_inizializzazione: modalità diversa solo con le uscite dei rami reiniettati a zero
    from limite_vl.provenance import sha256_file

    ini = senza_campo(tmp / "diretta", tmp / "ini-storico")  # fc2 a zero: modello appena costruito
    sha = sha256_file(ini / modeling.ADAPTER_WEIGHTS)
    v = trainer.verifica_inizializzazione(config_c("rms", sha), ini, projector_hidden=48, aux_hidden=40)
    check("verifica_inizializzazione: pesi iniziali storici con le uscite dei rami a zero ammessi per «rms»",
          v["reiniezione"] == {"pesi_iniziali": "diretta", "config": "rms", "uscite_dei_rami_reiniettati_nulle": True})
    v2 = trainer.verifica_inizializzazione(config_c("diretta", sha), ini, projector_hidden=48, aux_hidden=40)
    check("verifica_inizializzazione: stessa modalità, nessuna verifica delle uscite", v2["reiniezione"]["uscite_dei_rami_reiniettati_nulle"] is None)
    sporco = senza_campo(tmp / "rms", tmp / "ini-sporco")
    vl = json.loads((sporco / modeling.ADAPTER_CONFIG).read_text())
    vl["aux_reinjection"] = "diretta"
    (sporco / modeling.ADAPTER_CONFIG).write_text(json.dumps(vl))
    sha2 = sha256_file(sporco / modeling.ADAPTER_WEIGHTS)
    check("verifica_inizializzazione: modalità diversa con uscite dei rami non nulle = errore",
          raises(lambda: trainer.verifica_inizializzazione(config_c("rms", sha2), sporco, projector_hidden=48, aux_hidden=40),
                 ValueError))


def test_config():
    c4, c5, b4 = config_c("diretta"), config_c("rms"), trainer.carica_config(CONFIG_B)
    check("config: registrate di C in F1/4 senza reiniezione e in F1/5 con «rms»; F1/5 senza reiniezione e F1/4 con "
          "reiniezione rifiutate",
          c4["formato"] == trainer.FORMATO_F1_4 and "reiniezione" not in c4
          and c5["formato"] == trainer.FORMATO_F1_5 and c5["reiniezione"] == "rms"
          and raises(lambda: trainer.valida_config({k: v for k, v in c5.items() if k != "reiniezione"}), ValueError)
          and raises(lambda: trainer.valida_config({**c4, "reiniezione": "rms"}), ValueError))
    check("config: «rms» senza rami reiniettati (B, fusione all'ingresso) e modalità ignota rifiutate; «diretta» "
          "ammessa anche con la fusione",
          b4["formato"] == trainer.FORMATO_F1_4 and all(r["inserimento"] == "ingresso" for r in b4["rami_ausiliari"])
          and raises(lambda: trainer.valida_config({**b4, "formato": trainer.FORMATO_F1_5, "reiniezione": "rms"}),
                     ValueError)
          and raises(lambda: trainer.valida_config({**c5, "reiniezione": "somma"}), ValueError)
          and trainer.valida_config({**b4, "formato": trainer.FORMATO_F1_5, "reiniezione": "diretta"})["reiniezione"] == "diretta")
    check("config: vl_config della modalità (F1/4 = diretta)", trainer.vl_config(c5, "-", "-").aux_reinjection == "rms"
          and trainer.vl_config(c4, "-", "-").aux_reinjection == "diretta")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    test_formula()
    test_modello()
    test_gradienti_modello()
    test_config()
    with tempfile.TemporaryDirectory() as td:
        test_ricarica(Path(td))
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
