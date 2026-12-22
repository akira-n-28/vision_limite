#!/usr/bin/env python3
"""Test CPU delle sei architetture F1 (docs/SCHEDA_PILOTA_1.md §18), con un
Violetto piccolo vero (codice di third_party/limite-modeling verificato da limite_code: 48 blocchi, MUDD ai siti 24 e
47 coi tap {24: [0, 12, 24], 47: [0, 23, 47]}, MUDD r-way, xSA, value embeddings, pesi casuali in bf16) e un
Siglip2VisionModel piccolo vero di 27 blocchi. Controlla:
- aux_spec e VLConfig.vision_aux: forma, blocchi entro il principale, inserimenti entro il decoder, niente ripetizioni;
- modello: tensori dell'adapter dei sei rami, seconda matrice e bias d'uscita a zero, hook di reiniezione solo dove
  servono, rifiuti di load_adapter (rami, inserimenti, larghezza, tensori in più o mancanti) prima di toccare i pesi,
  residuo non consumato = errore, hook tolti = Violetto da solo;
- passo zero: logit di B e C uguali bit per bit ad A, di E e F a D, in valutazione e in addestramento, su un lotto con
  griglia rettangolare, padding e una riga con due immagini; estrazione in una passata del ViT confrontata con
  hidden_states[k + 1]; tap del MUDD uguali agli stati del decoder;
- perturbazione di un ramo alla volta: fusione = x0 cambia solo nelle posizioni immagine; reiniezione = x0 e blocchi
  precedenti uguali, prima differenza all'uscita del blocco assegnato, uscita grezza uguale, MUDD riceve x0 uguale e
  stati diversi dopo l'inserimento; i controlli falliscono se il ramo entra nel posto sbagliato; somma della fusione
  (B, E) nelle posizioni immagine = principale più rami in float32 con un solo arrotondamento al dtype del decoder;
- solo testo uguale a Violetto; generazione con la cache contro forward completo con residui non nulli; reiniezione una
  volta nel prefill e mai nella decodifica;
- trainer, con le config registrate delle due serie (config/runs/f1-architetture-{1,2}-<X>.json, limite-vl-f1/4):
  blocco e rami delle varianti, NorMuon su tutte e sole le matrici, differenze fra varianti e fra serie, rifiuti;
  gruppi effettivi (tensore ripetuto, mancante, estraneo o nell'ottimizzatore sbagliato = errore);
- LayerNorm per patch con γ e β (serie 2): logit uguali con γ = 1 e β = 0 anche con residui non nulli, effetto di γ e β,
  AdamW senza weight decay, primi due aggiornamenti dei tre rami fusi di E, ricarica del checkpoint con gli stessi
  pesi e logit, rifiuti fra serie; pesi iniziali dei rami dell'implementazione comune (limite_vl.inizializzazione).
Il collaudo finto da capo a fondo delle serie 1 e 2 (inizializza, configura, estendi, collaudo e scala su CPU) è alla
revisione 5410c38; il collaudo GPU, coi controlli delle sue funzioni di tempo, stima e latenza, alla revisione 3a7b6b1.
I controlli della preparazione storica (config_variante ed estendi_stato) si leggono alla revisione 8fff3c1.
Importa torch e transformers: in un job CPU o sul portatile."""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import pilota1_addestramento as trainer  # noqa: E402
import fixture_vl as FV  # noqa: E402
from limite_vl import inizializzazione, modeling  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402
from limite_vl.processing import IMAGE_PAD_ID  # noqa: E402

FAILS: list[str] = []
RICETTA = ROOT / "config/runs/f1-mm-1-collaudo.json"
CONFIG_RUNS = ROOT / "config/runs"
AFF = "layernorm-affine"


def config_registrata(x: str, serie: int = 1, **over) -> dict:
    """Config registrata della variante (serie 1 o 2), coi campi dati cambiati e validata di nuovo."""
    return trainer.valida_config({**trainer.carica_config(CONFIG_RUNS / f"f1-architetture-{serie}-{x}.json"), **over})


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


# ---------------------------------------------------------------- aux_spec e modello

def test_aux_spec():
    spec = modeling.aux_spec
    ok = spec([{"blocco_vit": 16, "inserimento": 1}, {"blocco_vit": 8, "inserimento": 0}], 27, 24, 48)
    check("aux_spec: rami ordinati per blocco", ok == ((8, 0), (16, 1)), ok)
    check("aux_spec: None, lista vuota e aux_json inverso", spec(None) == () and spec([]) == ()
          and spec(modeling.aux_json(ok)) == ok and modeling.aux_json(()) is None)
    check("aux_spec: E con l'ausiliario 24 e il principale 26",
          spec(FV.rami("E"), 27, None, 48) == FV.VARIANTI["E"][1])
    bad = [[{"blocco_vit": 8}], [{"blocco_vit": 8, "inserimento": 0, "x": 1}], [{"blocco_vit": True, "inserimento": 0}],
           [{"blocco_vit": 8.0, "inserimento": 0}], [{"blocco_vit": 25, "inserimento": 0}],
           [{"blocco_vit": -1, "inserimento": 0}], [{"blocco_vit": 8, "inserimento": 48}],
           [{"blocco_vit": 8, "inserimento": -1}], [{"blocco_vit": 8, "inserimento": "input"}],
           [{"blocco_vit": 8, "inserimento": True}],
           [{"blocco_vit": 8, "inserimento": 0}, {"blocco_vit": 8, "inserimento": 1}],
           [{"blocco_vit": 8, "inserimento": 0}, {"blocco_vit": 16, "inserimento": 0}], {"blocco_vit": 8, "inserimento": 0},
           ["8"]]
    check("aux_spec: campi, tipi, blocco oltre il principale (25 con 24), inserimento fuori dal decoder, ripetizioni "
          "rifiutati", all(FV.raises(lambda b=b: spec(b, 27, 24, 48), ValueError) for b in bad))
    check("modello: rami rifiutati con un blocco oltre il principale e con un inserimento fuori dal decoder",
          FV.raises(lambda: FV.variante("A", vision_aux=[{"blocco_vit": 25, "inserimento": 0}]), ValueError)
          and FV.raises(lambda: FV.variante("D", vision_aux=[{"blocco_vit": 8, "inserimento": 48}]), ValueError))


def test_modello():
    m = {x: FV.variante(x) for x in FV.VARIANTI}
    base = {"projector.fc1.weight", "projector.fc1.bias", "projector.fc2.weight", "projector.fc2.bias",
            "vision_token_embeds"}
    ok = True
    for x, model in m.items():
        want = base | {f"aux_projectors.{b}.{t}" for b, _ in FV.VARIANTI[x][1]
                       for t in ("fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias")}
        ok &= set(model.adapter_state_dict()) == want == model.adapter_parameter_names()
    check("modello: tensori dell'adapter delle sei varianti (principale, delimitatori, quattro per ramo)", ok)
    zeri = all(not model.aux_projectors[str(b)].fc2.weight.any() and not model.aux_projectors[str(b)].fc2.bias.any()
               and model.aux_projectors[str(b)].fc1.weight.any() and model.aux_projectors[str(b)].fc1.bias.any()
               for x, model in m.items() for b, _ in FV.VARIANTI[x][1])
    check("modello: seconda matrice e bias d'uscita a zero, prima matrice e primo bias casuali", zeri)
    forme = all(tuple(model.aux_projectors[str(b)].fc1.weight.shape) == (40, 128)
                and tuple(model.aux_projectors[str(b)].fc2.weight.shape) == (64, 40)
                and model.aux_projectors[str(b)].input_norm == "layernorm"
                for x, model in m.items() for b, _ in FV.VARIANTI[x][1])
    check("modello: rami 4·larghezza ViT → aux_hidden → larghezza del decoder, LayerNorm per patch", forme)
    stessi = all(torch.equal(m[x].projector.fc1.weight, m["A"].projector.fc1.weight)
                 and torch.equal(m[x].vision_token_embeds, m["A"].vision_token_embeds) for x in FV.VARIANTI)
    check("modello: principale e delimitatori uguali in tutte (rami costruiti dopo, il seme del principale non cambia)",
          stessi)
    hooks = {x: len(model._hooks) for x, model in m.items()}
    check("modello: hook di reiniezione solo per C e F (2 e 3 blocchi in più)",
          hooks == {"A": 2, "B": 2, "C": 4, "D": 2, "E": 2, "F": 5}, hooks)
    for model in m.values():
        model.remove_hooks()


def test_ricarica(tmp: Path):
    b = FV.variante("B")
    with torch.no_grad():
        b.aux_projectors["8"].fc2.weight.normal_()
    b.save_adapter(str(tmp / "B"))
    vl = json.loads((tmp / "B" / modeling.ADAPTER_CONFIG).read_text())
    check("ricarica: vl_config registra rami e aux_hidden", vl["vision_aux"] == FV.rami("B") and vl["aux_hidden"] == 40)
    b.remove_hooks()
    nuovo = FV.variante("B")
    nuovo.load_adapter(str(tmp / "B"))
    check("ricarica: adapter della stessa variante riletto uguale",
          FV.stessi_tensori(nuovo.adapter_state_dict(), b.adapter_state_dict()))
    nuovo.remove_hooks()
    rifiuti = {}
    for x in ("A", "C", "E"):
        m = FV.variante(x)
        before = FV.adapter_cpu(m)
        rifiuti[x] = FV.raises(lambda m=m: m.load_adapter(str(tmp / "B"), check_block=False), ValueError) \
            and FV.stessi_tensori(before, m.adapter_state_dict())
        m.remove_hooks()
    check("ricarica: A, C ed E rifiutano l'adapter di B senza toccare i pesi (anche senza controllo del blocco)",
          all(rifiuti.values()), rifiuti)
    m = FV.variante("B", aux_hidden=24)
    check("ricarica: aux_hidden diverso rifiutato", FV.raises(lambda: m.load_adapter(str(tmp / "B")), ValueError))
    m.remove_hooks()
    from safetensors.torch import load_file, save_file

    state = load_file(str(tmp / "B" / modeling.ADAPTER_WEIGHTS))
    for nome, mod in (("in-piu", {**state, "extra": torch.zeros(1)}),
                      ("mancante", {k: v for k, v in state.items() if k != "aux_projectors.16.fc2.bias"})):
        d = tmp / nome
        d.mkdir()
        shutil.copy(tmp / "B" / modeling.ADAPTER_CONFIG, d / modeling.ADAPTER_CONFIG)
        save_file(mod, str(d / modeling.ADAPTER_WEIGHTS))
        m = FV.variante("B")
        check(f"ricarica: tensore {nome} rifiutato", FV.raises(lambda m=m, d=d: m.load_adapter(str(d)), ValueError))
        m.remove_hooks()


# ---------------------------------------------------------------- passo zero, MUDD e perturbazioni

def traccia_iniziale(x, model, batch, riferimenti):
    """Solo al passo zero osserva il ViT e gli ingressi dei proiettori. A–F condividono SigLIP2 in eval e FP32."""
    main, rami = FV.VARIANTI[x]
    vision = model.vision
    layers = vision.encoder.layers
    ingressi, blocchi = [], []
    uscite = {b: [] for b, _ in rami}
    moduli = model.projector_modules()
    proiettori = {nome: [] for nome in moduli}

    def blocco(i, m, a, o):
        blocchi.append(i)
        if i in uscite:
            uscite[i].append(o[0] if isinstance(o, tuple) else o)

    with ExitStack() as hooks:
        hooks.enter_context(vision.register_forward_pre_hook(lambda m, a, kw: ingressi.append(kw), with_kwargs=True))
        for i, layer in enumerate(layers):
            hooks.enter_context(layer.register_forward_hook(partial(blocco, i)))
        for nome, p in moduli.items():
            hooks.enter_context(p.register_forward_pre_hook(lambda m, a, k=nome: proiettori[k].append(a[0])))
        zero = FV.cattura(model, batch, x)

    gruppi = len(ingressi)
    check(f"{x}: ViT 0..{main} una volta per gruppo ed encoder ripristinato",
          gruppi > 0 and blocchi == list(range(main + 1)) * gruppi
          and vision.encoder.layers is layers and len(layers) == model.vision_blocks == 27
          and all(len(v) == gruppi for v in (*uscite.values(), *proiettori.values())))
    check(f"{x}: stesso encoder FP32 in valutazione", vision is FV.componenti()[1] and not vision.training
          and model.config.vision_precision == "fp32" and next(vision.parameters()).dtype == torch.float32)
    if x == "A":
        with torch.no_grad():
            for dati in ingressi:
                ref = FV.encoder_intero(vision, dati)
                hs = ref.hidden_states
                check("ViT completo: post_layernorm dell'ultimo blocco", len(hs) == 28
                      and FV.uguali(vision.post_layernorm(hs[-1]), ref.last_hidden_state))
                riferimenti.append((dati, {b: hs[b + 1] for b in (8, 16, 24)},
                                    {24: vision.post_layernorm(hs[25]), 26: ref.last_hidden_state}))
    for g, (dati, (attesi, aux, principali)) in enumerate(zip(ingressi, riferimenti, strict=True)):
        check(f"{x}: gruppo {g}, stessi ingressi del ViT completo e post_layernorm del blocco {main}",
              FV.stessi_tensori(dati, attesi)
              and FV.uguali(proiettori["principale"][g], principali[main]))
        for b, _ in rami:
            feat = proiettori[str(b)][g]
            check(f"{x}: gruppo {g}, ramo {b} uguale al blocco e a hidden_states[{b + 1}]",
                  FV.uguali(feat, uscite[b][g]) and FV.uguali(feat, aux[b]))
    return zero


def errore_perturbazione(zero, prova, dest, img):
    """Prima proprietà violata. x0 è l'ingresso, x[j+1] è l'uscita del blocco j dopo la reiniezione."""
    a, b = zero["x"], prova["x"]
    if dest == "ingresso":
        i = 0
    else:
        if not FV.uguali(zero["emb"], prova["emb"]):
            return "embedding cambiato"
        for t in range(dest + 1):
            if not FV.uguali(a[t], b[t]):
                return f"x{t} cambiato prima della reiniezione"
        if not FV.uguali(zero["grezze"][dest], prova["grezze"][dest]):
            return f"uscita grezza del blocco {dest} cambiata"
        i = dest + 1
    if not FV.uguali(a[i][~img], b[i][~img]) or torch.equal(a[i][img], b[i][img]):
        return f"x{i} deve cambiare solo nelle posizioni immagine"
    # La cattura ha già verificato x0 e ogni altro tap nei due forward.
    for sito, tap in FV.SITI_MUDD.items():
        for t in tap[1:]:
            if torch.equal(a[t], b[t]):
                return f"MUDD {sito}, x{t} invariato"
    if torch.equal(zero["logits"], prova["logits"]):
        return "logit invariati"
    return ""


def verifica_fusione(x, model, uno):
    """Una sola immagine e tutti i rami attivi. Servono solo le uscite dei proiettori e gli embedding."""
    moduli = model.projector_modules()
    moduli["embedding"] = model.language_model.get_input_embeddings()
    uscite = {k: [] for k in moduli}
    fusi = [b for b, _ in FV.VARIANTI[x][1]]
    with torch.no_grad(), FV.perturbato(model, fusi, sigma=0.1), ExitStack() as hooks:
        for k, modulo in moduli.items():
            hooks.enter_context(modulo.register_forward_hook(lambda m, a, o, k=k: uscite[k].append(o)))
        model.eval()
        model(**uno)
    emb = uscite["embedding"][0][uno["input_ids"] == IMAGE_PAD_ID]
    p = uscite["principale"][0].float()
    somma, ogni_passo = p, p.to(emb.dtype).float()
    for b in fusi:
        ramo = uscite[str(b)][0].float()
        somma = somma + ramo
        ogni_passo = (ogni_passo + ramo).to(emb.dtype).float()
    check(f"{x}: fusione del principale e dei rami {fusi} in FP32, un solo arrotondamento a BF16",
          all(len(v) == 1 for v in uscite.values()) and emb.dtype == torch.bfloat16
          and torch.equal(emb, somma.to(emb.dtype)) and not torch.equal(emb, ogni_passo.to(emb.dtype))
          and not torch.equal(emb, p.to(emb.dtype)))


def test_passo_zero_e_mudd():
    batch, ex1, ex2 = FV.lotto_diagnostico()
    check("lotto: griglia rettangolare, padding e una riga con due immagini",
          batch["spatial_shapes"].tolist() == [[4, 6], [2, 4], [4, 4]] and len(ex1) != len(ex2) and len(ex2.grids) == 2,
          batch["spatial_shapes"].tolist())
    img = batch["input_ids"] == IMAGE_PAD_ID
    n_img = int(img.sum())
    uno = {k: v for k, v in trainer.collate([ex1]).items() if torch.is_tensor(v) and k != "labels"}
    riferimenti = []
    for x, (_, rami) in FV.VARIANTI.items():
        with FV.adapter_attivo(FV.variante(x)) as model:
            prima = FV.adapter_cpu(model)
            zero = traccia_iniziale(x, model, batch, riferimenti)
            train = FV.logit_su(model, batch, "train")
            if not rami:  # A precede B e C, D precede E e F
                base, rif, train_rif = x, zero, train
            else:
                FV.verifica_passo_zero(check, f"{x} al passo zero rispetto a {base}", rif, zero)
                check(f"{x}: logit uguali a {base} in addestramento", FV.uguali(train, train_rif))
            del train
            attese = [(d, n_img) for _, d in rami if d != "ingresso"]
            check(f"{x}: una reiniezione per blocco assegnato in valutazione e addestramento",
                  model.reinjection_log == attese * 2)
            for b, dest in rami:
                caso = f"{x}: ramo {b}, inserimento {dest}"
                with FV.perturbato(model, [b]):
                    prova = FV.cattura(model, batch, caso)
                errore = errore_perturbazione(zero, prova, dest, img)
                check(caso, not errore, errore)
                if (x, b) == ("C", 8):
                    check("C: ramo 8 rifiutato come fusione e dopo il blocco 1",
                          all(errore_perturbazione(zero, prova, d, img) for d in ("ingresso", 1)))
                if (x, b) == ("E", 24):
                    check("E: ramo 24 rifiutato come reiniezione dopo il blocco 2",
                          bool(errore_perturbazione(zero, prova, 2, img)))
                del prova
            del zero
            if x in ("B", "E"):
                verifica_fusione(x, model, uno)
            check(f"{x}: adapter invariato dopo le perturbazioni", FV.stessi_tensori(model.adapter_state_dict(), prima))


def test_testo_cache_e_residui():
    testo, prompt = FV.prompt_generazione()
    violetto = FV.logit_su_lm(testo)
    for x in FV.VARIANTI:
        with FV.adapter_attivo(FV.variante(x)) as model:
            check(f"{x}: solo testo, logit uguali a Violetto senza hook",
                  FV.uguali(FV.logit_su(model, testo, "eval"), violetto))
            FV.verifica_cache(check, x, model, prompt, sigma=0.02, nuovi=6)
    check("hook tolti: Violetto da solo di nuovo uguale a prima", FV.uguali(FV.logit_su_lm(testo), violetto))
    with FV.adapter_attivo(FV.variante("C")) as m:
        m._armed = {0: ((torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long)), torch.zeros(1, 64))}
        check("residuo armato e non consumato: errore e stato ripulito",
              FV.raises(m._check_consumed, RuntimeError) and not m._armed)
        stub = FV.lotto_diagnostico()[0]
        stub["input_ids"] = stub["input_ids"].masked_fill(stub["input_ids"] == IMAGE_PAD_ID, 1000)
        check("token <|image_pad|> diversi dalle feature: errore", FV.raises(lambda: m(**stub), ValueError))


# ---------------------------------------------------------------- trainer

def test_config_f1_4():
    def chiavi_diverse(*config):
        return sorted(k for k in set().union(*config)
                      if len({json.dumps(c.get(k), sort_keys=True) for c in config}) > 1)

    ricetta = trainer.carica_config(RICETTA)
    cfgs = {x: config_registrata(x) for x in FV.VARIANTI}
    cfgs2 = {x: config_registrata(x, serie=2) for x in FV.VARIANTI}
    check("config F1/4 registrate delle sei varianti nelle due serie valide, col blocco e i rami della variante",
          all(c["formato"] == trainer.FORMATO_F1_4 and c["vision_feature_block"] == FV.VARIANTI[x][0]
              and c["rami_ausiliari"] == FV.rami(x) for cs in (cfgs, cfgs2) for x, c in cs.items()))
    check("config F1/4: NorMuon sulle due matrici del principale e di ogni ramo",
          cfgs["F"]["ottimizzatore"]["normuon"]["tensori"] == trainer.matrici_adapter(FV.rami("F"))
          and len(cfgs["F"]["ottimizzatore"]["normuon"]["tensori"]) == 8
          and cfgs["A"]["ottimizzatore"]["normuon"]["tensori"] == ["projector.fc1.weight", "projector.fc2.weight"])
    diverse = chiavi_diverse(*cfgs.values())
    altri_ottimizzatore = {json.dumps({**c["ottimizzatore"], "normuon": {**c["ottimizzatore"]["normuon"],
                                                                         "tensori": None}}, sort_keys=True)
                           for c in cfgs.values()}
    check("config F1/4: diverse solo per blocco, rami, NorMuon (tensori) e pesi iniziali (digest e origine propri)",
          set(diverse) == {"vision_feature_block", "rami_ausiliari", "ottimizzatore", "inizializzazione"}
          and len(altri_ottimizzatore) == 1, diverse)
    check("config F1/4: serie 2 uguale alla serie 1 salvo la LayerNorm con γ e β e i pesi iniziali",
          all(chiavi_diverse(cfgs[x], cfgs2[x]) == ["inizializzazione", "projector_input_norm"]
              and cfgs[x]["projector_input_norm"] == "layernorm" and cfgs2[x]["projector_input_norm"] == AFF
              for x in FV.VARIANTI))
    c = cfgs["C"]
    bad = [{**c, "rami_ausiliari": [{"blocco_vit": 26, "inserimento": 0}]},
           {**c, "rami_ausiliari": [{"blocco_vit": 8, "inserimento": 48}]},
           {**c, "ottimizzatore": {**c["ottimizzatore"], "normuon": {**c["ottimizzatore"]["normuon"],
                                                                     "tensori": trainer.matrici_adapter(None)}}},
           {**c, "ottimizzatore": {**c["ottimizzatore"], "normuon": {**c["ottimizzatore"]["normuon"],
                                                                     "tensori": trainer.matrici_adapter(FV.rami("B"))[:-1]}}},
           {k: v for k, v in c.items() if k != "rami_ausiliari"},
           {**ricetta, "rami_ausiliari": FV.rami("B")}]
    check("config F1/4 rifiutate: blocco oltre il principale, inserimento fuori, NorMuon senza le matrici dei rami o con "
          "una mancante, campo assente; F1/3 col campo", all(FV.raises(lambda b=b: trainer.valida_config(b), ValueError)
                                                             for b in bad))


def test_gruppi_effettivi():
    model = FV.variante("C")
    model.set_trainable("f1")
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    cfg = config_registrata("C")
    opt, _, groups = trainer.costruisci_ottimizzatore(cfg, trainable, 10, "cpu")
    eff = trainer.gruppi_effettivi(opt, trainable, groups)
    muon, adam = opt.ottimizzatori["normuon"], opt.ottimizzatori["adamw"]
    check("gruppi effettivi: ogni tensore una volta, NorMuon sulle sei matrici, AdamW sul resto",
          eff["una_volta"] and eff["per_ottimizzatore"] == {"normuon": 6, "adamw": 7}
          and sorted(n for n, o in groups.items() if o == "normuon") == sorted(trainer.matrici_adapter(FV.rami("C"))), eff)
    check("gruppi della serie 1: un solo gruppo AdamW, nessuna norm appresa",
          len(adam.param_groups) == 1 and eff["norm_apprese"] == {})
    p0 = adam.param_groups[0]["params"][0]
    adam.param_groups[0]["params"].append(muon.param_groups[0]["params"][0])
    check("gruppi effettivi: tensore in due ottimizzatori rifiutato",
          FV.raises(lambda: trainer.gruppi_effettivi(opt, trainable, groups), RuntimeError))
    adam.param_groups[0]["params"].pop()
    adam.param_groups[0]["params"].remove(p0)
    check("gruppi effettivi: tensore mancante rifiutato",
          FV.raises(lambda: trainer.gruppi_effettivi(opt, trainable, groups), RuntimeError))
    adam.param_groups[0]["params"].insert(0, p0)
    adam.param_groups[0]["params"].append(torch.nn.Parameter(torch.zeros(2)))
    check("gruppi effettivi: tensore estraneo rifiutato",
          FV.raises(lambda: trainer.gruppi_effettivi(opt, trainable, groups), RuntimeError))
    adam.param_groups[0]["params"].pop()
    sbagliati = {**groups, "projector.fc1.weight": "adamw"}
    check("gruppi effettivi: tensore nell'ottimizzatore sbagliato rifiutato",
          FV.raises(lambda: trainer.gruppi_effettivi(opt, trainable, sbagliati), RuntimeError))
    model.remove_hooks()


# ---------------------------------------------------------------- LayerNorm appresa (serie 2, scheda §19)

def nomi_norm(x: str) -> list[str]:
    """γ e β (norm.weight, norm.bias) della LayerNorm appresa del principale e dei rami della variante."""
    return ["projector.norm.weight", "projector.norm.bias"] + [
        f"aux_projectors.{b}.norm.{t}" for b, _ in FV.VARIANTI[x][1] for t in ("weight", "bias")]


@torch.no_grad()
def verifica_effetto_norm(m, batch, base):
    principale = m.projector.norm
    ramo = m.aux_projectors["8"].norm
    try:
        principale.weight.mul_(2.0)
        g_cambia = not torch.equal(base, FV.logit_su(m, batch, "eval"))
        principale.weight.fill_(1.0)
        principale.bias.fill_(0.1)
        b_cambia = not torch.equal(base, FV.logit_su(m, batch, "eval"))
        principale.bias.zero_()
        ramo.weight.mul_(3.0)
        ramo.bias.fill_(0.5)
        ramo_zero = torch.equal(base, FV.logit_su(m, batch, "eval"))
        with FV.perturbato(m, [8], sigma=0.1):
            con = FV.logit_su(m, batch, "eval")
            ramo.weight.fill_(1.0)
            ramo.bias.zero_()
            senza = FV.logit_su(m, batch, "eval")
    finally:
        for norm in (principale, ramo):
            norm.weight.fill_(1.0)
            norm.bias.zero_()
    check("norm appresa: γ e β del principale entrano nel modello; quelli di un ramo contano solo con la seconda matrice "
          "non nulla", g_cambia and b_cambia and ramo_zero and not torch.equal(con, senza))


def test_norm_appresa():
    batch, _, _ = FV.lotto_diagnostico()

    def con_rami(m):
        with FV.perturbato(m, [b for b, _ in m.aux], sigma=0.1):
            return FV.logit_su(m, batch, "eval")

    for x in ("B", "C", "F"):
        with FV.adapter_attivo(FV.variante(x)) as old:
            sd_old = FV.adapter_cpu(old)
            logit_old = {m: FV.logit_su(old, batch, m) for m in ("eval", "train")}
            if x in ("B", "C"):
                logit_old["perturbati"] = con_rami(old)
        with FV.adapter_attivo(FV.variante(x, projector_input_norm=AFF)) as new:
            sd_new = FV.adapter_cpu(new)
            nomi = nomi_norm(x)
            check(f"norm appresa {x}: tensori della serie 1 uguali, più γ e β del principale e di ogni ramo",
                  sorted(set(sd_new) - set(sd_old)) == sorted(nomi) and set(sd_old) <= set(sd_new)
                  and all(FV.uguali(sd_new[k], sd_old[k]) for k in sd_old), sorted(set(sd_new) - set(sd_old)))
            check(f"norm appresa {x}: γ = 1 e β = 0 in float32, un elemento per canale dell'encoder (32)",
                  all(sd_new[n].dtype == torch.float32 and tuple(sd_new[n].shape) == (32,)
                      and bool((sd_new[n] == (1.0 if n.endswith("weight") else 0.0)).all()) for n in nomi))
            check(f"norm appresa {x}: i rami usano la norm del principale",
                  new.projector.input_norm == AFF and all(new.aux_projectors[str(b)].input_norm == AFF for b, _ in new.aux))
            base = FV.logit_su(new, batch, "eval")
            check(f"norm appresa {x}: logit uguali bit per bit alla norm senza parametri, in valutazione e in addestramento",
                  FV.uguali(logit_old["eval"], base) and FV.uguali(logit_old["train"], FV.logit_su(new, batch, "train")))
            if x in ("B", "C"):
                check(f"norm appresa {x}: con residui non nulli γ = 1 e β = 0 danno ancora gli stessi logit",
                      FV.uguali(logit_old["perturbati"], con_rami(new)))
            del logit_old
            if x == "C":
                verifica_effetto_norm(new, batch, base)
    check("norm appresa: i rami non accettano la norm assente",
          FV.raises(lambda: modeling.aux_projector(8, 8, 8, "rows", "none"), ValueError))


def test_trainer_norm(tmp: Path):
    """Fusione all'ingresso con norm per patch. Il caso reiniettato con block_norm è in test_f1_architetture_3."""
    cfg = config_registrata("E", serie=2, esempi_per_passo=2)
    model = FV.variante("E", projector_input_norm=AFF)
    prima = FV.adapter_cpu(model)
    out = trainer.addestra(model, FV.ProcessoreFinto(), *FV.scene_finte(4), cfg, tmp, "cpu")
    check("trainer E: fusione senza reiniezioni, backbone invariati",
          out["ok"] and not model.reinjection_log and out["congelati_identici"] == {"vision": True, "language_model": True})
    fermi = {f"aux_projectors.{b}.{m}.{t}" for b in (8, 16, 24) for m in ("fc1", "norm") for t in ("weight", "bias")}
    FV.controlla_primi_passi(check, "E", model.adapter_parameter_names(), fermi, dati.leggi_jsonl(tmp / "passi.jsonl"))
    dopo = FV.adapter_cpu(model)

    batch = FV.lotto_diagnostico()[0]
    logit = FV.logit_su(model, batch, "eval")
    model.remove_hooks()
    ck = trainer.ultimo_checkpoint(tmp)
    vl = json.loads((ck / modeling.ADAPTER_CONFIG).read_text())

    # Stessi rami, ma senza γ e β nella serie 1. Entrambi i rifiuti devono lasciare i pesi intatti.
    vecchio = FV.variante("E")
    vecchio.save_adapter(str(tmp / "vecchio"))
    stato = FV.adapter_cpu(vecchio)
    check("serie 1: checkpoint con norm appresa rifiutato senza toccare i pesi",
          FV.raises(lambda: vecchio.load_adapter(str(ck)), ValueError) and FV.stessi_tensori(vecchio.adapter_state_dict(), stato))
    vecchio.remove_hooks()
    nuovo = FV.variante("E", projector_input_norm=AFF)
    nuovo.load_adapter(str(ck))
    check("norm appresa: checkpoint ricaricato con la stessa norm, gli stessi pesi e logit",
          vl["projector_input_norm"] == AFF and FV.stessi_tensori(nuovo.adapter_state_dict(), dopo)
          and torch.equal(logit, FV.logit_su(nuovo, batch, "eval")))
    check("serie 2: adapter senza norm appresa rifiutato senza toccare i pesi",
          FV.raises(lambda: nuovo.load_adapter(str(tmp / "vecchio")), ValueError)
          and FV.stessi_tensori(nuovo.adapter_state_dict(), dopo))
    nuovo.load_adapter_state(prima, "iniziale")
    check("norm appresa: stato del modello con γ e β accettato; lo stesso senza un tensore rifiutato",
          FV.stessi_tensori(nuovo.adapter_state_dict(), prima)
          and FV.raises(lambda: nuovo.load_adapter_state({k: v for k, v in prima.items() if k != "projector.norm.bias"}),
                     ValueError))
    nuovo.remove_hooks()


def test_gruppi_norm():
    model = FV.variante("C", projector_input_norm=AFF)
    model.set_trainable("f1")
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    norms = set(nomi_norm("C"))
    for wd in (0.0, 0.1):  # la config registrata ha weight decay zero; 0.1 è la controprova
        cfg = config_registrata("C", serie=2, weight_decay=wd)
        opt, _, groups = trainer.costruisci_ottimizzatore(cfg, trainable, 10, "cpu")
        eff = trainer.gruppi_effettivi(opt, trainable, groups)
        adam = opt.ottimizzatori["adamw"]
        altri = [n for n, o in groups.items() if o == "adamw" and n not in norms]
        check(f"gruppi con γ e β (weight decay della config {wd}): NorMuon sulle sei matrici, AdamW sugli altri 13 "
              "tensori; γ e β in un gruppo AdamW senza weight decay, gli altri col weight decay della config",
              cfg["projector_input_norm"] == AFF and eff["una_volta"] and eff["per_ottimizzatore"] == {"normuon": 6, "adamw": 13}
              and sorted(eff["norm_apprese"]) == sorted(norms) and eff["norm_apprese_in_adamw_senza_weight_decay"]
              and len(adam.param_groups) == 2 and adam.param_groups[1]["weight_decay"] == 0.0
              and adam.param_groups[1]["lr"] == adam.param_groups[0]["lr"]
              and all(eff["weight_decay_per_tensore"][n] == wd for n in altri), eff["norm_apprese"])
    adam.param_groups[1]["weight_decay"] = 0.1
    check("gruppi con γ e β: weight decay non nullo su γ e β rifiutato",
          FV.raises(lambda: trainer.gruppi_effettivi(opt, trainable, groups), RuntimeError))
    adam.param_groups[1]["weight_decay"] = 0.0
    cfg_a = {**cfg, "ottimizzatore": {"tipo": "adamw"}}
    opt_a, _, groups_a = trainer.costruisci_ottimizzatore(cfg_a, trainable, 10, "cpu")
    eff_a = trainer.gruppi_effettivi(opt_a, trainable, groups_a)
    check("gruppi con γ e β, solo AdamW: due gruppi, γ e β senza weight decay",
          len(opt_a.param_groups) == 2 and eff_a["norm_apprese_in_adamw_senza_weight_decay"] and eff_a["una_volta"])
    model.remove_hooks()


# ---------------------------------------------------------------- pesi dei rami

def test_pesi_ausiliari():
    w = inizializzazione.pesi_ausiliario(16, 4608, 1280, 1280)
    b = 1 / math.sqrt(4608)
    b32 = float(torch.tensor(b, dtype=torch.float32))
    m = float(w["fc1.weight"].abs().max())
    check("rami: prima matrice entro il limite float32 (il ramo 16 lo tocca: oltre il limite in doppia precisione)",
          m <= b32 and m > b, (m, b, b32))
    again = inizializzazione.pesi_ausiliario(16, 4608, 1280, 1280)
    check("rami: stessi tensori dal seme, seconda matrice e bias a zero", all(torch.equal(w[k], again[k]) for k in w)
          and not w["fc2.weight"].any() and not w["fc2.bias"].any() and w["fc1.weight"].dtype == torch.float32)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    test_aux_spec()
    test_modello()
    test_config_f1_4()
    test_gruppi_effettivi()
    test_gruppi_norm()
    test_passo_zero_e_mudd()
    test_testo_cache_e_residui()
    test_pesi_ausiliari()
    test_norm_appresa()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for name, fn in (("ricarica", test_ricarica), ("trainer-norm", test_trainer_norm)):
            (tmp / name).mkdir()
            fn(tmp / name)
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
