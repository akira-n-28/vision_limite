"""Verifica della reiniezione riscalata sul modello vero (docs/SCHEDA_PILOTA_1.md §21).

Nei punti di reiniezione dei rami (VLConfig.aux_reinjection "rms", modeling.reinjection_sum) lo stato delle posizioni
immagine diventa h + rms(h).detach() · r, con RMS e somma in FP32 e un solo arrotondamento al dtype dello stato; la
somma diretta storica è h + r. `verifica_formula` confronta lo stato scritto dal modello con le due formule calcolate
qui in modo indipendente.

Modulo senza riga di comando: serve ai test (reiniezione e residui con l'encoder BF16 e i proiettori PF32 e PBF16 in
tests/test_f1_efficienza.py) e si prova su CPU coi modelli piccoli in tests/test_f1_reiniezione_rms.py.

L'esperimento storico fra somma diretta e riscalata in C e F è concluso: esito nella scheda, §21.6 (job 32144-32146),
con le rettifiche del §22.9. I sottocomandi `configura` (config f1-architetture-2-rms-{C,F}.json dalle config della
serie 2) e `confronto` (regola registrata del §21.4: d = NLL_diretta − NLL_RMS fra la diagnosi diretta 32131 e quella
sui checkpoint RMS, bootstrap stratificato e decisione, coi controlli del collaudo 32145) si leggono alla revisione
f6bc4c7, per esempio con `git show f6bc4c7:scripts/f1_reiniezione_rms.py`. Il collaudo GPU di 12 passi (`collaudo`, job
32145) e i launcher slurm/f1_reiniezione_rms_*.sbatch sono ritirati: si leggono alla revisione 3a7b6b1; il collaudo
finto su CPU, con diagnosi e confronto, alla revisione 5410c38.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


# ---------------------------------------------------------------- prove sul modello vero (provate su CPU)

def verifica_formula(model, batch: dict) -> dict:
    """Un forward senza gradiente in eval() con i residui armati dal modello (catturati dopo l'hook degli embedding) e
    l'uscita di ogni blocco di reiniezione prima e dopo l'hook del modello. Per blocco: stato scritto nelle posizioni
    immagine uguale bit per bit a bf16(h + rms(h) · r) (modalità rms) o bf16(h + r) (diretta), calcolati qui in modo
    indipendente; posizioni fuori dalle immagini invariate; misure di RMS e di elementi cambiati, anche per la somma
    diretta degli stessi residui (ipotetica)."""
    import torch

    from limite_vl.processing import IMAGE_PAD_ID

    cat: dict = {"armati": None, "prima": {}, "dopo": {}}
    hooks = [model.language_model.get_input_embeddings().register_forward_hook(
        lambda m, a, o: cat.__setitem__("armati", {k: ((w[0].clone(), w[1].clone()), r.detach().clone())
                                                   for k, (w, r) in model._armed.items()}))]
    layers = model.language_model.model.layers
    rein = sorted(d for _, d in model.aux if d != "ingresso")
    for d in rein:
        hooks.append(layers[d].register_forward_hook(
            lambda m, a, o, d=d: cat["prima"].__setitem__(d, o[0].detach().clone()), prepend=True))
        hooks.append(layers[d].register_forward_hook(lambda m, a, o, d=d: cat["dopo"].__setitem__(d, o[0].detach().clone())))
    try:
        if any(m.training for m in model.modules()):
            model.eval()
        with torch.no_grad():
            model(**{k: v for k, v in batch.items() if k != "labels"})
    finally:
        for h in hooks:
            h.remove()
    img = batch["input_ids"] == IMAGE_PAD_ID
    where = img.nonzero(as_tuple=True)
    modo = model.config.aux_reinjection
    out = {"modalita": modo, "blocchi": {}}
    ok = cat["armati"] is not None and sorted(cat["armati"]) == rein
    for d in rein:
        (rows, cols), r = cat["armati"][d]
        prima, dopo = cat["prima"][d], cat["dopo"][d]
        h = prima[rows, cols]
        h32, r32 = h.float(), r.float()
        scala = h32.pow(2).mean(dim=-1, keepdim=True).sqrt()
        agg = scala * r32 if modo == "rms" else r32
        attesa = (h32 + agg).to(h.dtype)
        diretta = (h32 + r32).to(h.dtype)
        scritto = dopo[rows, cols]
        fuori = ~img
        cambiati = scritto != h
        rms = lambda t: float(t.float().pow(2).mean().sqrt()) if t.numel() else 0.0  # noqa: E731
        blocco = {"posizioni": int(rows.numel()), "posizioni_come_la_maschera": bool(torch.equal(rows, where[0])
                                                                                    and torch.equal(cols, where[1])),
                  "stato_scritto_uguale_alla_formula": bool(torch.equal(scritto, attesa)),
                  "fuori_dalle_immagini_invariato": bool(torch.equal(dopo[fuori], prima[fuori])),
                  "rms_stato": rms(h32), "rms_ramo": rms(r32), "rms_aggiornamento": rms(agg),
                  "scala_mediana": float(scala.median()), "scala_min": float(scala.min()), "scala_max": float(scala.max()),
                  "frazione_elementi_cambiati": int(cambiati.sum()) / cambiati.numel(),
                  "rms_scritta": rms(scritto.float() - h32),
                  "frazione_elementi_cambiati_somma_diretta": int((diretta != h).sum()) / cambiati.numel(),
                  "diverso_dalla_somma_diretta": not bool(torch.equal(scritto, diretta))}
        blocco["quota_scritta"] = blocco["rms_scritta"] / blocco["rms_aggiornamento"] if blocco["rms_aggiornamento"] else None
        ok = ok and blocco["posizioni_come_la_maschera"] and blocco["stato_scritto_uguale_alla_formula"] \
            and blocco["fuori_dalle_immagini_invariato"]
        out["blocchi"][str(d)] = blocco
    out["ok"] = bool(ok)
    return out
