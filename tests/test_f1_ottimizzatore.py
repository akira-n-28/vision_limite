#!/usr/bin/env python3
"""Test CPU dell'ottimizzatore nel trainer F1 (scripts/pilota1_addestramento.py, formato limite-vl-f1/2) con i modelli
e gli insiemi finti di tests/test_pilota1_addestramento.py. Controlla:
- config limite-vl-f1/2: blocchi ottimizzatore e inizializzazione con tutte e sole le chiavi, valori ammessi;
- gruppi per nome: AdamW su tutti e cinque i tensori; NorMuon solo su projector.fc1.weight e projector.fc2.weight e
  AdamW su bias e vision_token_embeds; ogni tensore esattamente una volta; nomi sconosciuti, tensori 1D e ripetizioni
  rifiutati; i formati precedenti restano in AdamW con lo stesso checkpoint;
- ramo NorMuon: learning rate per tensore dalla schedule, bias e delimitatori con gli stessi lr, betas, eps, weight
  decay e schedule del ramo AdamW, stessa sequenza di scene, statistica per colonna sulle matrici larghe;
- ripresa: stesso adapter e stessi stati di NorMuon e AdamW del run senza interruzioni, bit per bit su CPU;
- inizializzazione da un checkpoint: pesi uguali al file, ottimizzatore e schedule nuovi (passo 1 dopo il primo
  aggiornamento), distinta dalla ripresa che recupera gli stati;
- selezione nel formato 2 e ordine registrato dalla preparazione;
- cadenza delle statistiche per tensore (diagnostica_al_passo, esito noto): campo assente o 1 a ogni passo, 0 mai,
  3 ai passi assoluti 2, 5, 8, …, anche da un passo di ripresa che non è multiplo; il campo vale solo in limite-vl-f1/7.
  Il confronto delle tre modalità sul percorso della ricetta è in tests/test_ricetta.py (test_diagnostica), che usa
  stati_uguali di questo file.
Importa torch: in un job CPU o sul portatile."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import pilota1_addestramento as trainer  # noqa: E402
import test_pilota1_addestramento as tpa  # noqa: E402
from limite_vl import f1_dati, modeling, pilota1_dati as dati  # noqa: E402

FAILS: list[str] = []
CPU = torch.device("cpu")
MATRICI = ["projector.fc1.weight", "projector.fc2.weight"]


def stati_uguali(a, b) -> bool:
    """Uguaglianza esatta di stati annidati (ottimizzatore, schedule): tensori con torch.equal, il resto con ==."""
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(stati_uguali(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(stati_uguali(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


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


def config_f1_2(tipo: str = "adamw", **over) -> dict:
    base = {k: v for k, v in tpa.config().items() if k != "valuta_sviluppo_alla_fine"}
    cfg = {**base, "formato": trainer.FORMATO_F1_2, "epoche": 2, "esempi_per_passo": 5, "warmup_passi": 2,
           "checkpoint_ogni_passi": 2, "valuta_ai_passi": [], "valutazioni_intermedie": [], "valutazioni_finali": [],
           "ottimizzatore": {"tipo": "adamw"}, "inizializzazione": {"adapter_sha256": "0" * 64, "origine": "prova"}}
    if tipo == "normuon":
        cfg["ottimizzatore"] = {"tipo": "normuon", "normuon": {"tensori": list(MATRICI), "lr": 0.02, "momentum": 0.95,
                                                               "beta2": 0.9, "weight_decay": 0.0, "reduce": "auto",
                                                               "shape_lr_mult": False}}
    cfg.update(over)
    return cfg


def modello():
    m = tpa.stub_model("siglip2_vision_model")
    m.set_trainable("f1")
    return m


def addestrabili(m):
    return [(n, p) for n, p in m.named_parameters() if p.requires_grad]


def test_config():
    for tipo in ("adamw", "normuon"):
        check(f"config f1/2 {tipo} accettata", trainer.valida_config(config_f1_2(tipo)) == config_f1_2(tipo))
    nm = config_f1_2("normuon")
    bad = [
        {k: v for k, v in config_f1_2().items() if k != "ottimizzatore"},
        {k: v for k, v in config_f1_2().items() if k != "inizializzazione"},
        config_f1_2(ottimizzatore={"tipo": "sgd"}),
        config_f1_2(ottimizzatore={"tipo": "adamw", "normuon": {}}),
        config_f1_2(ottimizzatore={"tipo": "normuon"}),
        {**nm, "ottimizzatore": {"tipo": "normuon", "normuon": {**nm["ottimizzatore"]["normuon"], "extra": 1}}},
        {**nm, "ottimizzatore": {"tipo": "normuon", "normuon": {**nm["ottimizzatore"]["normuon"], "lr": 0}}},
        {**nm, "ottimizzatore": {"tipo": "normuon", "normuon": {**nm["ottimizzatore"]["normuon"], "reduce": "lunga"}}},
        {**nm, "ottimizzatore": {"tipo": "normuon", "normuon": {**nm["ottimizzatore"]["normuon"],
                                                                "tensori": MATRICI + MATRICI[:1]}}},
        config_f1_2(inizializzazione={"adapter_sha256": "x" * 64, "origine": "prova"}),
        config_f1_2(inizializzazione={"adapter_sha256": "0" * 64}),
    ]
    check("config f1/2 con blocchi mancanti, chiavi in più o valori non ammessi rifiutata",
          all(raises(lambda c=c: trainer.valida_config(c), ValueError) for c in bad))
    check("config dei formati precedenti invariata (senza ottimizzatore né inizializzazione)",
          trainer.valida_config(tpa.config()) == tpa.config()
          and raises(lambda: trainer.valida_config({**tpa.config(), "ottimizzatore": {"tipo": "adamw"}}), ValueError))


def test_gruppi():
    m = modello()
    tr = addestrabili(m)
    names = [n for n, _ in tr]
    a = trainer.gruppi_ottimizzatore(config_f1_2("adamw"), tr)
    b = trainer.gruppi_ottimizzatore(config_f1_2("normuon"), tr)
    old = trainer.gruppi_ottimizzatore(tpa.config(), tr)
    check("gruppi: cinque tensori addestrabili, ciascuno una volta", sorted(names) == sorted(
        ["vision_token_embeds", "projector.fc1.weight", "projector.fc1.bias", "projector.fc2.weight", "projector.fc2.bias"])
          and sorted(a) == sorted(names) == sorted(b), names)
    check("gruppi: ramo A tutto AdamW; formato precedente tutto AdamW", set(a.values()) == {"adamw"} and old == a)
    check("gruppi: ramo B NorMuon solo sulle due matrici del proiettore, AdamW su bias e delimitatori",
          sorted(n for n, o in b.items() if o == "normuon") == sorted(MATRICI)
          and sorted(n for n, o in b.items() if o == "adamw") == ["projector.fc1.bias", "projector.fc2.bias",
                                                                  "vision_token_embeds"], b)
    shapes = {n: tuple(p.shape) for n, p in tr}
    check("gruppi: vision_token_embeds è bidimensionale (2 righe, i due delimitatori)",
          len(shapes["vision_token_embeds"]) == 2 and shapes["vision_token_embeds"][0] == 2, shapes)
    for label, tens in (("nome sconosciuto", MATRICI + ["projector.fc3.weight"]), ("tensore 1D", MATRICI + ["projector.fc1.bias"])):
        cfg = config_f1_2("normuon")
        cfg["ottimizzatore"]["normuon"]["tensori"] = tens
        check(f"gruppi: {label} in NorMuon rifiutato", raises(lambda c=cfg: trainer.gruppi_ottimizzatore(c, tr), RuntimeError))
    opt, sched, groups = trainer.costruisci_ottimizzatore(config_f1_2("normuon"), tr, 10, CPU)
    desc = trainer.descrivi_gruppi(opt, tr, groups)
    by = {d["tensore"]: d for d in desc}
    check("ottimizzatore B: NorMuon e AdamW composti, uno stato per parte",
          isinstance(opt, trainer.OttimizzatoreComposto) and set(opt.ottimizzatori) == {"normuon", "adamw"}
          and isinstance(sched, trainer.ScheduleComposto))
    check("ottimizzatore B: iperparametri dei gruppi (momentum 0,95, beta2 0,9, weight decay 0, reduce auto)",
          all(by[n]["iperparametri"]["momentum"] == 0.95 and by[n]["iperparametri"]["beta2"] == 0.9
              and by[n]["iperparametri"]["weight_decay"] == 0.0 and by[n]["iperparametri"]["reduce"] == "auto" for n in MATRICI))
    opt_a, sched_a, _ = trainer.costruisci_ottimizzatore(config_f1_2("adamw"), tr, 10, CPU)
    desc_a = {d["tensore"]: d for d in trainer.descrivi_gruppi(opt_a, tr, a)}
    same_keys = ("lr", "betas", "eps", "weight_decay", "initial_lr")
    check("ottimizzatore: bias e delimitatori con gli stessi lr, betas, eps e weight decay nei due rami",
          all({k: by[n]["iperparametri"][k] for k in same_keys} == {k: desc_a[n]["iperparametri"][k] for k in same_keys}
              for n in ("projector.fc1.bias", "projector.fc2.bias", "vision_token_embeds")))
    check("ottimizzatore A: torch.optim.AdamW e LambdaLR, come nei run precedenti",
          type(opt_a) is torch.optim.AdamW and isinstance(sched_a, torch.optim.lr_scheduler.LambdaLR))


def test_rami(scenes, pngs, tmp: Path) -> dict:
    proc = tpa.FakeProcessor("rows")
    runs = {}
    for tipo in ("adamw", "normuon"):
        cfg = config_f1_2(tipo)
        d = tmp / f"ramo-{tipo}"
        d.mkdir()
        m = modello()
        out = trainer.addestra(m, proc, scenes, pngs, cfg, d, CPU, log=lambda s: None)
        runs[tipo] = {"out": out, "passi": dati.leggi_jsonl(d / "passi.jsonl"), "dir": d, "model": m, "cfg": cfg}
        check(f"ramo {tipo}: run completo, scene consumate e congelati verificati", out["ok"] and out["completo"])
    pa, pb = runs["adamw"]["passi"], runs["normuon"]["passi"]
    total = len(pa)
    f = trainer.lr_lambda(runs["normuon"]["cfg"], total)
    check("ramo NorMuon: lr delle matrici = 0,02 × schedule, ai lotti di ogni passo",
          all(abs(r["lr_tensori"][n] - 0.02 * f(r["passo"])) < 1e-12 for r in pb for n in MATRICI))
    check("rami: bias e delimitatori con lo stesso lr a ogni passo nei due rami",
          all(ra["lr_tensori"][n] == rb["lr_tensori"][n] for ra, rb in zip(pa, pb)
              for n in ("projector.fc1.bias", "projector.fc2.bias", "vision_token_embeds")))
    check("rami: stessa sequenza di scene e stessi esempi per passo",
          runs["adamw"]["out"]["consumati"]["sha256_sequenza"] == runs["normuon"]["out"]["consumati"]["sha256_sequenza"]
          and [r["esempi"] for r in pa] == [r["esempi"] for r in pb])
    check("rami: ||ΔW||/||W|| registrato e positivo per ogni tensore e passo",
          all(v is not None and v > 0 for r in pa + pb for v in r["aggiornamento_relativo_tensori"].values()))
    st = torch.load(trainer.ultimo_checkpoint(runs["normuon"]["dir"]) / "stato.pt", weights_only=True)["ottimizzatore"]
    nm = st["composto"]["normuon"]["state"]
    tr = addestrabili(runs["normuon"]["model"])
    shapes = {n: tuple(p.shape) for n, p in tr}
    lengths = sorted(v["nu"].numel() for v in nm.values())
    check("ramo NorMuon: statistica per colonna sulle matrici larghe del proiettore finto",
          lengths == sorted(shapes[n][1] for n in MATRICI) and all(shapes[n][0] < shapes[n][1] for n in MATRICI),
          {"nu": lengths, "forme": {n: shapes[n] for n in MATRICI}})
    sa = torch.load(trainer.ultimo_checkpoint(runs["adamw"]["dir"]) / "stato.pt", weights_only=True)["ottimizzatore"]
    check("ramo AdamW: checkpoint nel formato dei run precedenti (stato di torch.optim.AdamW)",
          set(sa) == {"state", "param_groups"} and "composto" not in sa)
    return runs


def test_ripresa(scenes, pngs, tmp: Path, ref: dict):
    proc = tpa.FakeProcessor("rows")
    cfg = config_f1_2("normuon")
    run = tmp / "normuon-interrotto"
    run.mkdir()

    def stop(step):
        if step == 2:
            raise trainer.InterruzioneSimulata("dopo il passo 2")

    interrupted = raises(lambda: trainer.addestra(modello(), proc, scenes, pngs, cfg, run, CPU, log=lambda s: None,
                                                  dopo_passo=stop), trainer.InterruzioneSimulata)
    resumed = modello()
    out = trainer.addestra(resumed, proc, scenes, pngs, cfg, run, CPU, log=lambda s: None, riprendi=True)
    same_w = all(torch.equal(resumed.adapter_state_dict()[k], ref["model"].adapter_state_dict()[k])
                 for k in ref["model"].adapter_state_dict())
    s1 = torch.load(trainer.ultimo_checkpoint(run) / "stato.pt", weights_only=True)["ottimizzatore"]["composto"]
    s0 = torch.load(trainer.ultimo_checkpoint(ref["dir"]) / "stato.pt", weights_only=True)["ottimizzatore"]["composto"]
    eq = stati_uguali
    check("ripresa NorMuon: dal passo 2, stesso adapter del run senza interruzioni (bit per bit)",
          interrupted and out["passo_iniziale"] == 2 and out["ok"] and same_w)
    check("ripresa NorMuon: stessi stati finali di NorMuon (B, nu, passo) e di AdamW",
          eq(s1["normuon"]["state"], s0["normuon"]["state"]) and eq(s1["adamw"]["state"], s0["adamw"]["state"]))
    bad = {"ottimizzatore": {"state": {}, "param_groups": []}}
    opt, _, _ = trainer.costruisci_ottimizzatore(cfg, addestrabili(modello()), 10, CPU)
    check("ripresa: uno stato di un solo ottimizzatore non si carica nel ramo composto",
          raises(lambda: opt.load_state_dict(bad["ottimizzatore"]), ValueError))


def test_inizializzazione(scenes, pngs, tmp: Path, src_run: Path):
    proc = tpa.FakeProcessor("rows")
    src = trainer.ultimo_checkpoint(src_run)
    sha = hashlib.sha256((src / modeling.ADAPTER_WEIGHTS).read_bytes()).hexdigest()
    cfg = config_f1_2("normuon", inizializzazione={"adapter_sha256": sha, "origine": "run finto"})
    info = trainer.verifica_inizializzazione(cfg, src, projector_hidden=32)
    check("inizializzazione: sha256 e vl_config del checkpoint verificati, impronta dei tensori del file",
          info["adapter_sha256"] == sha and len(info["impronta_tensori"]) == 64)
    check("inizializzazione: sha256 diverso rifiutato", raises(lambda: trainer.verifica_inizializzazione(
        config_f1_2("normuon", inizializzazione={"adapter_sha256": "1" * 64, "origine": "x"}), src, 32), ValueError))
    src_state = torch.load(src / "stato.pt", weights_only=True)
    m = modello()
    m.load_adapter(str(src))
    run = tmp / "continuazione"
    run.mkdir()
    out = trainer.addestra(m, proc, scenes, pngs, cfg, run, CPU, log=lambda s: None, max_passi=1)
    st = torch.load(trainer.ultimo_checkpoint(run) / "stato.pt", weights_only=True)
    steps_adam = {int(v["step"]) for v in st["ottimizzatore"]["composto"]["adamw"]["state"].values()}
    steps_muon = {int(v["step"]) for v in st["ottimizzatore"]["composto"]["normuon"]["state"].values()}
    check("inizializzazione: tensori addestrabili all'avvio uguali al file del checkpoint",
          out["impronta_addestrabili_iniziale"] == info["impronta_tensori"])
    check("inizializzazione: ottimizzatore e schedule nuovi (un passo eseguito, lr del passo 0)",
          steps_adam == {1} and steps_muon == {1} and src_state["passo"] > 1 and st["passo"] == 1
          and dati.leggi_jsonl(run / "passi.jsonl")[0]["lr_tensori"][MATRICI[0]] == 0.02 * trainer.lr_lambda(cfg, out["passi_totali"])(0),
          {"adamw": steps_adam, "normuon": steps_muon, "passo_sorgente": src_state["passo"]})
    m2 = modello()  # pesi casuali: la ripresa deve caricare l'adapter e gli stati del run, non quelli iniziali
    out2 = trainer.addestra(m2, proc, scenes, pngs, cfg, run, CPU, log=lambda s: None, riprendi=True, max_passi=1)
    st2 = torch.load(trainer.ultimo_checkpoint(run) / "stato.pt", weights_only=True)
    steps2 = {int(v["step"]) for v in st2["ottimizzatore"]["composto"]["adamw"]["state"].values()}
    check("ripresa della continuazione: dal passo 1 con gli stati salvati (AdamW al passo 2), non dall'inizializzazione",
          out2["passo_iniziale"] == 1 and steps2 == {2} and out2["impronta_addestrabili_iniziale"] != info["impronta_tensori"])


def test_selezione_e_ordine(tmp: Path):
    rows = []
    for i, (orig, coppia, var, comp) in enumerate((("pilota1-31880", "p-0", "a", "coord/quadrant"),
                                                    ("pilota1-31880", "p-0", "b", "coord/quadrant"),
                                                    ("lettere-1", "l-0", "a", "coord/pair_lr"),
                                                    ("lettere-1", "l-0", "b", "coord/pair_lr"),
                                                    ("f1-proiettore-1", None, None, "shapes/count"))):
        rows.append({"scena": f"s{i}", "origine": orig, "coppia": coppia, "variante": var, "famiglia": comp.split("/")[0],
                     "compito": comp, "capacita": trainer.f1_dati.f1_mix.CAPACITA_DI[comp], "domanda": "q", "risposta": "r",
                     "opzioni": [], "membro": f"s{i}.png", "sha256": f"{i:064x}", "dimensioni": [32, 32]})
    path = tmp / "selezione2.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    scenes, counts = f1_dati.scene_selezione(path)
    check("selezione formato 2: origini, coppie e conteggi", counts["formato"] == 2 and counts["coppie"] == {
        "lettere-1": 1, "pilota1-31880": 1} and counts["per_origine"]["f1-proiettore-1"] == 1, counts)
    bad = tmp / "selezione2-bad.jsonl"
    rows[4] = {**rows[4], "coppia": "x-0", "variante": "a"}
    bad.write_text("".join(json.dumps(r) + "\n" for r in rows))
    check("selezione formato 2: scena del mix ampio con coppia rifiutata", raises(lambda: f1_dati.scene_selezione(bad), ValueError))
    cfg = config_f1_2()
    rec = {"seme": cfg["seme"], "epoche": cfg["epoche"], "esempi_per_passo": cfg["esempi_per_passo"],
           "sha256_flusso": f1_dati.flusso_sha256(scenes, cfg["seme"], cfg["epoche"])}
    d = tmp / "dati-ordine"
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({"ordine": rec}))
    check("ordine registrato uguale a quello del trainer", f1_dati.verifica_ordine(d, scenes, cfg)["verificato"])
    (d / "manifest.json").write_text(json.dumps({"ordine": {**rec, "sha256_flusso": "0" * 64}}))
    check("ordine diverso rifiutato", raises(lambda: f1_dati.verifica_ordine(d, scenes, cfg), ValueError))
    check("ordine con un altro seme rifiutato", raises(lambda: f1_dati.verifica_ordine(d, scenes, {**cfg, "seme": 1}), ValueError))


def test_cadenza():
    passi = range(12)
    al = lambda ogni, da=0: [k for k in range(da, 12) if trainer.diagnostica_al_passo(ogni, k)]  # noqa: E731
    check("cadenza: campo assente = 1, a ogni passo come nei run registrati",
          trainer.diagnostica_tensori(config_f1_2()) == 1 and al(1) == list(passi))
    check("cadenza: 0 mai", al(0) == [] and trainer.diagnostica_tensori({trainer.DIAGNOSTICA_TENSORI: 0}) == 0)
    check("cadenza: 3 dopo 3, 6, 9, 12 passi completati (passi 2, 5, 8, 11)", al(3) == [2, 5, 8, 11], al(3))
    check("cadenza: da una ripresa al passo 4 restano i passi assoluti 5, 8, 11 (non 6, 9 di una cadenza da zero)",
          al(3, 4) == [5, 8, 11], al(3, 4))
    check("cadenza: il campo vale solo in limite-vl-f1/7 (rifiutato in una config f1/2)",
          raises(lambda: trainer.valida_config({**config_f1_2(), trainer.DIAGNOSTICA_TENSORI: 3}), ValueError))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as dd:
        tmp = Path(dd)
        sets = tpa.fake_sets(tmp)
        scenes, _ = dati.scene_addestramento(sets / "coppie.jsonl", coppie_per_compito=tpa.PAIRS)
        pngs = dati.carica_png(sets / "png/addestramento.tar", scenes)
        test_config()
        test_cadenza()
        test_gruppi()
        runs = test_rami(scenes, pngs, tmp)
        test_ripresa(scenes, pngs, tmp, runs["normuon"])
        test_inizializzazione(scenes, pngs, tmp, runs["adamw"]["dir"])
        test_selezione_e_ordine(tmp)
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
