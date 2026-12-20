"""Diagnostica condivisa della norm dei rami DeepStack dopo il 2×2 (serie 3, scheda del pilota, §23).

Normalizzazione dei rami (VLConfig.aux_norm_order "post-shuffle", trainer limite-vl-f1/6 con `norma_rami`): in ogni ramo
le quattro patch del blocco 2×2 (hidden_states[k + 1], grezze) si concatenano riga per riga, poi una LayerNorm affine
standard sui 4.608 canali del vettore (block_norm, 4.608 γ e 4.608 β propri del ramo), poi l'MLP 4.608 → 1.280 → 1.280.
Il principale resta con LayerNorm(1.152) per patch prima del 2×2. Reiniezione h + rms(h).detach() · r, RMS e somma in
FP32. C: principale 24, rami 8 e 16 dopo i blocchi 0 e 1 del decoder; F: principale 26, rami 8, 16, 24 dopo 0, 1, 2.

Modulo senza riga di comando. Le funzioni servono agli script dell'encoder BF16 e dell'efficienza e ai test di BF16,
efficienza e precisione mista: ordine delle patch e calcolo indipendente dell'ingresso della prima matrice (norm per
patch o dopo il 2×2), struttura delle norm, dtype dei residui, ricarica delle predizioni e diagnosi del primo token
diverso nella generazione. Si provano su CPU coi modelli piccoli in tests/test_f1_architetture_3.py.

I sottocomandi storici `inizializza` (pesi iniziali di C3 e F3 convertiti da quelli del passo zero del job 32112) e
`configura` (config di C3 e F3 dalle f1-architetture-2-rms) si leggono alla revisione e70b5d6, per esempio con
`git show e70b5d6:scripts/f1_architetture_3.py`. Il collaudo GPU di 12 passi (`collaudo`, job 32193) e i launcher
slurm/f1_architetture_3_*.sbatch sono ritirati: si leggono alla revisione 3a7b6b1; il collaudo finto su CPU alla
revisione 5410c38. I sottocomandi storici `verifica` e `punteggio` e le simulazioni del confronto si leggono alla
revisione 5947968.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from limite_vl import f1_selezione_3 as S3  # noqa: E402

VISION_DIM = 1152  # canali di SigLIP2 SO400M: γ e β per patch del principale, 4·VISION_DIM per block_norm dei rami
SEME_PATCH = 20261205  # quattro patch distinguibili
SEME_GAMMA_BETA = 20261206  # γ e β casuali della prova indipendente
TOLLERANZA_PATCH = 1e-4  # |Δ| massima / max(1, max |atteso|) fra l'ingresso di fc1 e il calcolo float64
SCARTO_DISCRIMINANTE = 0.1  # le alternative sbagliate devono scostarsi almeno di tanto (stessa misura relativa)
RIGHE_RICARICA = 8  # ingressi per pacchetto nella ricarica dei checkpoint storici
CANDIDATI_DISACCORDO = 20  # token candidati esaminati al primo token diverso


# ---------------------------------------------------------------- ingresso della prima matrice: calcolo indipendente

def indici_blocchi(rows: int, cols: int, ordine: str = "righe") -> list[list[int]]:
    """Per ogni token (blocco 2×2, blocchi riga per riga) gli indici delle sue quattro patch nelle feature riga per
    riga, con l'aritmetica esplicita: "righe" = alto a sinistra, alto a destra, basso a sinistra, basso a destra (il
    2×2 del proiettore); "colonne" = alto a sinistra, basso a sinistra, alto a destra, basso a destra (alternativa
    sbagliata della prova)."""
    out = []
    for bi in range(rows // 2):
        for bj in range(cols // 2):
            a, b = (2 * bi) * cols + 2 * bj, (2 * bi) * cols + 2 * bj + 1
            c, d = (2 * bi + 1) * cols + 2 * bj, (2 * bi + 1) * cols + 2 * bj + 1
            out.append([a, b, c, d] if ordine == "righe" else [a, c, b, d])
    return out


def ingresso_atteso(features, spatial_shapes, modo: str, gamma=None, beta=None, eps: float = 1e-6,
                    ordine: str = "righe"):
    """Ingresso della prima matrice in float64 su CPU, senza view né permute del proiettore: per immagine le quattro
    patch di ogni blocco concatenate (indici_blocchi), poi
    - "congiunta": media e varianza (distorta) sui 4·C canali del vettore, (v − μ)/sqrt(σ² + eps)·γ + β con γ, β di 4·C;
    - "per_patch": media e varianza su ciascuna patch di C canali, ·γ + β di C elementi, poi la concatenazione;
    - "nessuna": il vettore concatenato grezzo."""
    import torch

    f = features.detach().to("cpu", torch.float64)
    g = None if gamma is None else gamma.detach().to("cpu", torch.float64)
    b = None if beta is None else beta.detach().to("cpu", torch.float64)
    righe = []
    for i, (rows, cols) in enumerate(spatial_shapes.tolist()):
        idx = torch.tensor(indici_blocchi(int(rows), int(cols), ordine), dtype=torch.long)
        p = f[i][idx]  # (token, 4, C)
        if modo == "per_patch":
            mu = p.mean(-1, keepdim=True)
            var = ((p - mu) ** 2).mean(-1, keepdim=True)
            p = (p - mu) / torch.sqrt(var + eps)
            if g is not None:
                p = p * g + b
        v = p.reshape(p.shape[0], -1)
        if modo == "congiunta":
            mu = v.mean(-1, keepdim=True)
            var = ((v - mu) ** 2).mean(-1, keepdim=True)
            v = (v - mu) / torch.sqrt(var + eps)
            if g is not None:
                v = v * g + b
        elif modo not in ("per_patch", "nessuna"):
            raise ValueError(f"modo {modo!r}")
        righe.append(v)
    return torch.cat(righe)


def scarto(x, atteso) -> float:
    """max |x − atteso| / max(1, max |atteso|), in float64."""
    import torch

    x = x.detach().to("cpu", torch.float64)
    if tuple(x.shape) != tuple(atteso.shape):
        return float("inf")
    return float((x - atteso).abs().max() / max(1.0, float(atteso.abs().max())))


def cattura_fc1(proiettore, features, spatial_shapes):
    """Ingresso della prima matrice (pre-hook su fc1) in un forward senza gradiente del proiettore."""
    import torch

    preso = []
    h = proiettore.fc1.register_forward_pre_hook(lambda m, a: preso.append(a[0].detach().clone()))
    try:
        with torch.no_grad():
            proiettore(features, spatial_shapes)
    finally:
        h.remove()
    return preso[0]


def modo_atteso(proiettore) -> tuple[str, object, object]:
    """Calcolo indipendente atteso per il proiettore: congiunta coi γ, β di block_norm (dopo il 2×2), per patch coi γ,
    β della norm per patch (affine) o senza (layernorm), nessuna."""
    if proiettore.block_norm is not None:
        return "congiunta", proiettore.block_norm.weight, proiettore.block_norm.bias
    if proiettore.input_norm == "none":
        return "nessuna", None, None
    if proiettore.norm is not None:
        return "per_patch", proiettore.norm.weight, proiettore.norm.bias
    return "per_patch", None, None


def patch_distinguibili(vision_dim: int, device, seme: int = SEME_PATCH):
    """Due lotti di feature (N, P, C) float32 con patch ben distinguibili: ogni patch ha media e scala proprie che
    dipendono dalla sua posizione (riga, colonna), più rumore N(0, 1) dal generatore CPU col seme dato.
    - "griglia_2x2": un'immagine di quattro patch, medie −3, −1, 1, 3 e scale 0,5, 1, 2, 4 (alto a sinistra, alto a
      destra, basso a sinistra, basso a destra);
    - "griglie_4x6_e_2x2": un'immagine 4×6 e una 2×2 con padding (le patch di padding valgono 1.000: non devono
      entrare)."""
    import torch

    g = torch.Generator(device="cpu").manual_seed(seme)
    out = {}
    medie, scale = (-3.0, -1.0, 1.0, 3.0), (0.5, 1.0, 2.0, 4.0)
    f = torch.stack([medie[k] + scale[k] * torch.randn(vision_dim, generator=g) for k in range(4)])[None]
    out["griglia_2x2"] = (f.to(device), torch.tensor([[2, 2]], dtype=torch.long, device=device))
    righe = []
    for rows, cols in ((4, 6), (2, 2)):
        pos = [(r, c) for r in range(rows) for c in range(cols)]
        righe.append(torch.stack([(r - c * 0.7) + (0.5 + 0.3 * ((r * cols + c) % 5)) * torch.randn(vision_dim, generator=g)
                                  for r, c in pos]))
    pad = torch.full((24, vision_dim), 1000.0)
    pad[: righe[1].shape[0]] = righe[1]
    out["griglie_4x6_e_2x2"] = (torch.stack([righe[0], pad]).to(device),
                                torch.tensor([[4, 6], [2, 2]], dtype=torch.long, device=device))
    return out


def gamma_beta_casuali(proiettore, seme: int = SEME_GAMMA_BETA):
    """Copia del proiettore con γ = 1 + 0,5·N(0, 1) e β = N(0, 1) nella sua norm (block_norm o per patch)."""
    import torch

    copia = copy.deepcopy(proiettore)
    _, gamma, beta = modo_atteso(copia)
    if gamma is None:
        return copia
    g = torch.Generator(device="cpu").manual_seed(seme)
    with torch.no_grad():
        gamma.copy_((1 + 0.5 * torch.randn(gamma.shape, generator=g)).to(gamma.device, gamma.dtype))
        beta.copy_(torch.randn(beta.shape, generator=g).to(beta.device, beta.dtype))
    return copia


def prova_quattro_patch(proiettore, device, casuali: bool = True) -> dict:
    """Ingresso della prima matrice del proiettore contro il calcolo indipendente in float64 (ingresso_atteso nel modo
    del proiettore, modo_atteso) sulle patch distinguibili, coi γ e β del modulo e (casuali=True) con γ e β casuali;
    le alternative sbagliate (l'altra norm, l'ordine per colonne, nessuna norm) devono scostarsi di almeno
    SCARTO_DISCRIMINANTE."""
    import torch

    from limite_vl.modeling import PROJECTOR_NORM_EPS

    vision_dim = proiettore.fc1.in_features // 4
    lotti = patch_distinguibili(vision_dim, device)
    casi = {"modulo": proiettore}
    if casuali:
        casi["gamma_beta_casuali"] = gamma_beta_casuali(proiettore)
    out = {"modo": modo_atteso(proiettore)[0], "tolleranza": TOLLERANZA_PATCH, "soglia_alternative": SCARTO_DISCRIMINANTE,
           "casi": {}}
    ok = True
    for nome_caso, pr in casi.items():
        modo, gamma, beta = modo_atteso(pr)
        for nome_lotto, (feat, shapes) in lotti.items():
            preso = cattura_fc1(pr, feat, shapes)
            atteso = ingresso_atteso(feat, shapes, modo, gamma, beta, PROJECTOR_NORM_EPS)
            alt_norm = "per_patch" if modo == "congiunta" else "congiunta"
            # per l'alternativa con l'altra norm γ e β si ignorano (forme diverse): conta la statistica
            alternative = {
                f"norm_{alt_norm}": scarto(preso, ingresso_atteso(feat, shapes, alt_norm, None, None, PROJECTOR_NORM_EPS)),
                "ordine_per_colonne": scarto(preso, ingresso_atteso(feat, shapes, modo, gamma, beta, PROJECTOR_NORM_EPS,
                                                                    ordine="colonne")),
                "nessuna_norm": scarto(preso, ingresso_atteso(feat, shapes, "nessuna"))}
            if modo == "nessuna":
                alternative.pop("nessuna_norm")
            r = {"token": list(preso.shape), "dtype": str(preso.dtype), "scarto": scarto(preso, atteso),
                 "alternative": alternative,
                 "token_attesi": sum((int(a) // 2) * (int(b) // 2) for a, b in shapes.tolist())}
            r["uguale_al_calcolo_indipendente"] = r["scarto"] <= TOLLERANZA_PATCH and preso.dtype == torch.float32 \
                and preso.shape[0] == r["token_attesi"]
            r["alternative_distinte"] = all(v >= SCARTO_DISCRIMINANTE for v in alternative.values())
            ok = ok and r["uguale_al_calcolo_indipendente"] and r["alternative_distinte"]
            out["casi"][f"{nome_caso}|{nome_lotto}"] = r
        if nome_caso != "modulo":
            del pr
    out["ok"] = bool(ok)
    return out


def ingresso_fc1_reale(model, batch: dict) -> dict:
    """Sul percorso reale: in un forward senza gradiente in eval() le feature e le griglie che arrivano a ogni ramo
    (pre-hook sul ramo) e l'ingresso della sua prima matrice (pre-hook su fc1); per ramo e gruppo, ingresso uguale al
    calcolo indipendente (ingresso_atteso nel modo del ramo, coi suoi γ e β)."""
    import torch

    from limite_vl.modeling import PROJECTOR_NORM_EPS

    cat = {b: {"in": [], "fc1": []} for b, _ in model.aux}
    hooks = []
    for b, _ in model.aux:
        pr = model.aux_projectors[str(b)]
        hooks.append(pr.register_forward_pre_hook(
            lambda m, a, b=b: cat[b]["in"].append((a[0].detach().clone(), a[1].detach().clone()))))
        hooks.append(pr.fc1.register_forward_pre_hook(lambda m, a, b=b: cat[b]["fc1"].append(a[0].detach().clone())))
    try:
        if any(m.training for m in model.modules()):
            model.eval()
        with torch.no_grad():
            model(**{k: v for k, v in batch.items() if k != "labels"})
    finally:
        for h in hooks:
            h.remove()
    out = {"rami": {}}
    ok = bool(model.aux)
    for b, _ in model.aux:
        pr = model.aux_projectors[str(b)]
        modo, gamma, beta = modo_atteso(pr)
        gruppi = []
        for (feat, shapes), preso in zip(cat[b]["in"], cat[b]["fc1"]):
            atteso = ingresso_atteso(feat, shapes, modo, gamma, beta, PROJECTOR_NORM_EPS)
            gruppi.append({"griglie": shapes.tolist(), "token": int(preso.shape[0]), "scarto": scarto(preso, atteso),
                           "dtype_feature": str(feat.dtype), "dtype_ingresso": str(preso.dtype),
                           "scarto_per_patch": scarto(preso, ingresso_atteso(feat, shapes, "per_patch", None, None,
                                                                             PROJECTOR_NORM_EPS))
                           if modo == "congiunta" else None})
        r = {"modo": modo, "gruppi": gruppi,
             "ok": bool(gruppi) and len(cat[b]["in"]) == len(cat[b]["fc1"])
             and all(g["scarto"] <= TOLLERANZA_PATCH and g["dtype_ingresso"] == "torch.float32" for g in gruppi)}
        ok = ok and r["ok"]
        out["rami"][str(b)] = r
    out["ok"] = bool(ok)
    return out


def dtype_residui(model, batch: dict) -> dict:
    """dtype dei residui armati dai rami reiniettati (catturati dopo l'hook degli embedding) in un forward senza
    gradiente: float32 attesi (somma in FP32 con un solo arrotondamento)."""
    import torch

    preso = {}
    h = model.language_model.get_input_embeddings().register_forward_hook(
        lambda m, a, o: preso.update({k: str(r.dtype) for k, (_, r) in model._armed.items()}))
    try:
        with torch.no_grad():
            model(**{k: v for k, v in batch.items() if k != "labels"})
    finally:
        h.remove()
    return preso


def struttura_norm(model) -> dict:
    """Norm del principale e dei rami del modello: ordine, elementi di γ e β, presenza della norm per patch."""
    out = {"principale": {"ordine": model.projector.norm_order, "input_norm": model.projector.input_norm,
                          "elementi_norm_per_patch": None if model.projector.norm is None else model.projector.norm.weight.numel(),
                          "block_norm": model.projector.block_norm is not None},
           "rami": {}, "aux_norm_order": model.config.aux_norm_order}
    for b, _ in model.aux:
        pr = model.aux_projectors[str(b)]
        out["rami"][str(b)] = {"ordine": pr.norm_order, "input_norm": pr.input_norm,
                               "elementi_norm_per_patch": None if pr.norm is None else pr.norm.weight.numel(),
                               "elementi_block_norm": None if pr.block_norm is None else pr.block_norm.weight.numel(),
                               "eps_block_norm": None if pr.block_norm is None else pr.block_norm.eps,
                               "dtype_block_norm": None if pr.block_norm is None else str(pr.block_norm.weight.dtype)}
    return out


def struttura_attesa(s: dict, ordine: str, vision_dim: int | None = None) -> bool:
    """Principale con la norm per patch affine (C elementi) prima del 2×2; rami nell'ordine dato: post-shuffle con
    block_norm di 4·C elementi, eps 1e-6, float32 e senza norm per patch; pre-shuffle con la norm per patch affine."""
    vision_dim = vision_dim or VISION_DIM
    p = s["principale"]
    ok = p["ordine"] == "pre-shuffle" and p["input_norm"] == "layernorm-affine" and p["elementi_norm_per_patch"] == vision_dim \
        and not p["block_norm"] and s["aux_norm_order"] == ordine and bool(s["rami"])
    for r in s["rami"].values():
        if ordine == "post-shuffle":
            ok = ok and r["ordine"] == ordine and r["input_norm"] == "none" and r["elementi_norm_per_patch"] is None \
                and r["elementi_block_norm"] == 4 * vision_dim and r["eps_block_norm"] == 1e-6 \
                and r["dtype_block_norm"] == "torch.float32"
        else:
            ok = ok and r["ordine"] == ordine and r["input_norm"] == "layernorm-affine" \
                and r["elementi_norm_per_patch"] == vision_dim and r["elementi_block_norm"] is None
    return bool(ok)


# ---------------------------------------------------------------- ricarica dei checkpoint storici

def primo_token_diverso(tokenizer, token: list[int], testo: str) -> int | None:
    """Passo della generazione in cui l'uscita rigenerata si stacca da quella registrata:
    - il primo k in cui il testo decodificato dei token fino a k non è più un prefisso del testo registrato;
    - se tutto il testo rigenerato è un prefisso del registrato (anche uguale), il passo dell'EOS rigenerato, dove il
      registrato ha continuato o si è fermato diversamente;
    - None se la generazione rigenerata ha raggiunto il limite senza staccarsi: nessun passo in cui un quasi-pareggio
      spieghi il disaccordo."""
    from limite_vl.processing import EOS_ID

    corpo = token[: token.index(EOS_ID)] if EOS_ID in token else token
    for k in range(len(corpo)):
        if not testo.startswith(tokenizer.decode(corpo[: k + 1], skip_special_tokens=False)):
            return k
    return len(corpo) if EOS_ID in token else None


def distanza_al_disaccordo(model, processor, riga: dict, immagine: bytes, cfg: dict, registrata: dict, device) -> dict:
    """Generazione greedy con i logit a batch 1 (come le predizioni dei run); al primo token il cui testo si stacca da
    quello registrato, distanza fra i primi due logit e candidati: quasi-pareggio se ≤ QUASI_PAREGGIO."""
    import torch

    from limite_vl import pilota1_dati as dati
    from limite_vl.generation import left_pad
    from limite_vl.processing import EOS_ID

    ex = dati.esempio(processor, immagine, riga["domanda"], None, cfg["contratto"])
    batch = {k: v.to(device) for k, v in left_pad([ex]).items()}
    model.eval()
    with torch.no_grad():
        gen = model.generate(batch["input_ids"], attention_mask=batch["attention_mask"],
                             pixel_values=batch.get("pixel_values"), pixel_attention_mask=batch.get("pixel_attention_mask"),
                             spatial_shapes=batch.get("spatial_shapes"), max_new_tokens=cfg["max_nuovi_token"],
                             do_sample=False, use_cache=True, pad_token_id=EOS_ID, output_logits=True,
                             return_dict_in_generate=True)
    token = gen.sequences[0, batch["input_ids"].shape[1]:].tolist()
    k = primo_token_diverso(processor.tokenizer, token, registrata["testo"])
    out = {"token": token, "passo_diverso": k}
    if k is not None and k < len(gen.logits):
        lg = gen.logits[k][0].float()
        top = lg.topk(CANDIDATI_DISACCORDO)
        out.update({"distanza_primi_due": float(top.values[0] - top.values[1]),
                    "candidati": [[int(i), float(v)] for v, i in zip(top.values.tolist(), top.indices.tolist())]})
        out["quasi_pareggio"] = out["distanza_primi_due"] <= S3.QUASI_PAREGGIO
    else:
        out["quasi_pareggio"] = False
    return out


def ricarica_predizioni(model, processor, cfg: dict, pacchetti: dict, predizioni_dir: Path, passo: int, device) -> dict:
    """Le prime RIGHE_RICARICA righe di ogni pacchetto rigenerate come nel run (trainer.predici, batch e token della
    config) contro predizioni/<pacchetto>-passo-<passo>.jsonl: testo, EOS e token generati uguali, oppure un
    quasi-pareggio al primo token diverso."""
    import pilota1_addestramento as trainer
    from limite_vl import pilota1_dati as dati

    out = {"pacchetti": {}, "righe": 0, "uguali": 0, "diverse": [], "batch": cfg["generazione_batch"],
           "max_nuovi_token": cfg["max_nuovi_token"]}
    for nome, (rows, images) in pacchetti.items():
        scelte = rows[:RIGHE_RICARICA]
        reg = {r["id"]: r for r in dati.leggi_jsonl(predizioni_dir / f"{nome}-passo-{passo:06d}.jsonl")}
        preds = trainer.predici(model, processor, scelte, images, cfg, device)
        uguali = 0
        for r, p in zip(scelte, preds):
            q = reg.get(r["id"])
            same = q is not None and (p["testo"], p["eos"], p["token_generati"]) == (q["testo"], q["eos"], q["token_generati"])
            uguali += same
            if not same:
                d = distanza_al_disaccordo(model, processor, r, images[r["immagine"]], cfg, q or {"testo": ""}, device)
                out["diverse"].append({"pacchetto": nome, "id": r["id"], "rigenerata": p, "registrata": q,
                                       "passo_diverso": d["passo_diverso"], "distanza_primi_due": d.get("distanza_primi_due"),
                                       "candidati": d.get("candidati", [])[:5], "quasi_pareggio": d["quasi_pareggio"]})
        out["pacchetti"][nome] = {"righe": len(scelte), "uguali": uguali, "id": [r["id"] for r in scelte]}
        out["righe"] += len(scelte)
        out["uguali"] += uguali
    out["ok"] = out["righe"] == RIGHE_RICARICA * len(pacchetti) and all(d["quasi_pareggio"] for d in out["diverse"])
    return out
