#!/usr/bin/env python3
"""Norm dei rami DeepStack dopo il 2×2 in C e F (docs/SCHEDA_PILOTA_1.md §23; incarico di Davide del 2026-12-05):
pesi iniziali, config, verifica e punteggio della serie f1-architetture-3. Varianti, riferimenti storici, confronti e
regola sono registrati in limite_vl.f1_selezione_3.

Default nuovo dei rami (VLConfig.aux_norm_order "post-shuffle", trainer limite-vl-f1/6 con `norma_rami`): in ogni ramo
le quattro patch del blocco 2×2 (hidden_states[k + 1], grezze) si concatenano riga per riga, poi una LayerNorm affine
standard sui 4.608 canali del vettore (block_norm, 4.608 γ e 4.608 β propri del ramo), poi l'MLP 4.608 → 1.280 → 1.280.
Il principale resta con LayerNorm(1.152) per patch prima del 2×2. Reiniezione h + rms(h).detach() · r, RMS e somma in
FP32. C: principale 24, rami 8 e 16 dopo i blocchi 0 e 1 del decoder; F: principale 26, rami 8, 16, 24 dopo 0, 1, 2.

Sottocomandi:
- `inizializza --configs config/runs --precedenti outputs/f1-architetture-2/iniziale --out
  outputs/f1-architetture-3/iniziale` (CPU): per C e F i pesi iniziali del passo zero del job 32112, verificati con
  gli sha256 registrati; tensori compatibili (stesso nome e stessa forma) copiati e riletti con lo stesso digest per
  tensore; γ = 1 e β = 0 della norm per patch dei rami (1.152 elementi) tolti dopo averne verificato i valori; γ = 1 e
  β = 0 di block_norm (4.608 elementi, float32) aggiunti per ogni ramo; nomi e forme uguali all'adapter del modello della
  serie 3; vl_config.json con aux_reinjection "rms" e aux_norm_order "post-shuffle". Record in DIR.json.
- `configura --configs config/runs --record DIR.json --out config/runs` (Mac): config/runs/f1-architetture-3-{C,F}.json,
  uguali a f1-architetture-2-rms-{C,F}.json salvo `formato` (limite-vl-f1/6), `norma_rami` ("post-shuffle") e
  `inizializzazione` (sha256 del record).
- `verifica --dati D --chiave K --chiave-pilota P --storici outputs/f1-architetture-2/run --punteggio-32171 FILE --out
  DIR` (CPU, prima dei run): predizioni e checkpoint storici con gli sha256 registrati; punteggi, IC95 delle varianti
  C e F e F − C del job 32171 riprodotti esattamente col codice del punteggio nuovo; repliche dei punteggi di
  bootstrap_componenti uguali a f1_selezione.bootstrap; regola fra le finaliste su tre scenari a esito noto.
- `punteggio --runs outputs/f1-architetture-3/run --storici outputs/f1-architetture-2/run --dati D --chiave K
  --chiave-pilota P --latenza FILE --tsv-32109 FILE --punteggio-32171 FILE --out DIR` (CPU, dopo i run e la latenza):
  controlli di validità, punteggi delle quattro varianti, confronti C3 − C2, F3 − F2, F3 − C3 (F2 − C2 descrittivo) con
  IC95 appaiati, pagine e coordinate per componente, PlotQA e UniMER (con le uscite senza EOS a 32 token), passi 500 e
  2.000, descrittive, costi e regola del §22.4 fra C3 e F3. Esce con 1 se il confronto non è valido.

Solo in job SLURM, salvo `configura`; le funzioni, con modelli piccoli, si provano su CPU in
tests/test_f1_architetture_3.py. Il collaudo GPU di 12 passi (`collaudo`, job 32193) e i launcher
slurm/f1_architetture_3_*.sbatch sono ritirati: si leggono alla revisione 3a7b6b1, per esempio con
`git show 3a7b6b1:scripts/f1_architetture_3.py`; il collaudo finto su CPU alla revisione 5410c38.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from limite_vl import f1_selezione as S  # noqa: E402
from limite_vl import f1_selezione_3 as S3  # noqa: E402
from limite_vl import f1_valutazione as V  # noqa: E402
from limite_vl import provenance  # noqa: E402

import f1_architetture as FA  # noqa: E402

VARIANTI = ("C", "F")  # lettere della serie; nel punteggio C3, F3 (nuove) e C2, F2 (storiche)
VISION_DIM = 1152  # canali di SigLIP2 SO400M: γ e β per patch del principale, 4·VISION_DIM per block_norm dei rami
SEME_PATCH = 20261205  # quattro patch distinguibili
SEME_GAMMA_BETA = 20261206  # γ e β casuali della prova indipendente
TOLLERANZA_PATCH = 1e-4  # |Δ| massima / max(1, max |atteso|) fra l'ingresso di fc1 e il calcolo float64
SCARTO_DISCRIMINANTE = 0.1  # le alternative sbagliate devono scostarsi almeno di tanto (stessa misura relativa)
RIGHE_RICARICA = 8  # ingressi per pacchetto nella ricarica dei checkpoint storici
CANDIDATI_DISACCORDO = 20  # token candidati esaminati al primo token diverso


def storica(x: str) -> str:
    return f"{x}2"


def nuova(x: str) -> str:
    return f"{x}3"


def nome_config(x: str) -> str:
    return Path(S3.CONFIG[nuova(x)]).name


def rami_di(x: str) -> list[int]:
    return [b for b, _ in FA.VARIANTI[x][1]]


def nomi_block_norm(x: str) -> list[str]:
    return [f"aux_projectors.{b}.block_norm.{t}" for b in rami_di(x) for t in ("weight", "bias")]


def nomi_norm_patch_rami(x: str) -> list[str]:
    return [f"aux_projectors.{b}.norm.{t}" for b in rami_di(x) for t in ("weight", "bias")]


def nomi_norm_apprese(x: str) -> list[str]:
    """γ e β in AdamW senza weight decay nella serie 3: principale (per patch) e block_norm dei rami."""
    return ["projector.norm.weight", "projector.norm.bias"] + nomi_block_norm(x)


# ---------------------------------------------------------------- pesi iniziali

def stato_nuovo(vecchio: dict, x: str, elementi: int) -> tuple[dict, dict]:
    """Stato della serie 3 da quello del 32112: i tensori compatibili restano gli stessi oggetti; γ = 1 e β = 0 della
    norm per patch dei rami tolti (ValueError se non valgono 1 e 0 o mancano); block_norm.weight = 1 e block_norm.bias
    = 0 (float32, `elementi`) aggiunti per ogni ramo. Restituisce (stato, {"tolti": ..., "aggiunti": ...})."""
    import torch

    tolti = nomi_norm_patch_rami(x)
    mancanti = sorted(set(tolti) - set(vecchio))
    if mancanti:
        raise ValueError(f"norm per patch dei rami assenti: {mancanti}")
    gia = sorted(set(nomi_block_norm(x)) & set(vecchio))
    if gia:
        raise ValueError(f"block_norm già presente: {gia}")
    for n in tolti:
        t = vecchio[n]
        atteso = 1.0 if n.endswith(".weight") else 0.0
        if t.dtype != torch.float32 or t.dim() != 1 or not bool((t == atteso).all()):
            raise ValueError(f"{n}: non è {atteso} float32 (pesi iniziali del passo zero)")
    out = {k: v for k, v in vecchio.items() if k not in set(tolti)}
    for n in nomi_block_norm(x):
        out[n] = (torch.ones if n.endswith(".weight") else torch.zeros)(elementi, dtype=torch.float32)
    return out, {"tolti": tolti, "aggiunti": nomi_block_norm(x)}


def dimensioni(stato: dict, x: str) -> dict[str, int]:
    """Larghezze dell'adapter lette dallo stato del 32112: canali dell'encoder (γ del principale), del decoder
    (delimitatori), strato nascosto del principale e dei rami."""
    b = rami_di(x)[0]
    return {"vision_dim": int(stato["projector.norm.weight"].numel()), "text_dim": int(stato["vision_token_embeds"].shape[1]),
            "hidden": int(stato["projector.fc1.weight"].shape[0]),
            "aux_hidden": int(stato[f"aux_projectors.{b}.fc1.weight"].shape[0])}


def forme_attese(x: str, vision_dim: int = VISION_DIM, text_dim: int = 1280, hidden: int = FA.PROIETTORE_NASCOSTO,
                 aux_hidden: int = FA.AUSILIARIO_NASCOSTO) -> dict[str, tuple[list[int], str]]:
    """Nomi, forme e dtype dei tensori dell'adapter del modello della serie 3 per la variante, dai moduli del proiettore
    e dei rami costruiti da soli (senza encoder e decoder): principale con la norm per patch affine, rami con
    aux_norm_order "post-shuffle", delimitatori (2, text_dim)."""
    import torch

    from limite_vl import modeling

    out = {}
    proj = modeling.PixelShuffleProjector(vision_dim, text_dim, hidden, input_norm="layernorm-affine")
    out.update({f"projector.{k}": (list(v.shape), str(v.dtype)) for k, v in proj.state_dict().items()})
    for b in rami_di(x):
        ramo = modeling.aux_projector(vision_dim, text_dim, aux_hidden, "rows", "layernorm-affine", S3.NORMA_RAMI)
        out.update({f"aux_projectors.{b}.{k}": (list(v.shape), str(v.dtype)) for k, v in ramo.state_dict().items()})
    out["vision_token_embeds"] = ([2, text_dim], str(torch.float32))
    return out


def config_nuova(cfg_storica: dict, sha: str, origine: str) -> dict:
    """Config limite-vl-f1/6 della serie 3 dalla config storica (limite-vl-f1/5, reiniezione "rms"): stesse chiavi e
    stessi valori salvo formato, norma_rami ("post-shuffle") e inizializzazione."""
    import pilota1_addestramento as trainer

    if cfg_storica["formato"] != trainer.FORMATO_F1_5 or cfg_storica.get("reiniezione") != "rms":
        raise ValueError(f"config storica attesa in {trainer.FORMATO_F1_5} con reiniezione rms")
    cfg = copy.deepcopy(cfg_storica)
    cfg["formato"] = trainer.FORMATO_F1_6
    cfg["inizializzazione"] = {"adapter_sha256": sha, "origine": origine}
    cfg["norma_rami"] = S3.NORMA_RAMI
    return trainer.valida_config(cfg)


def digest_tensore(t) -> str:
    """sha256 dei byte del tensore (contiguo, su CPU), con dtype e forma in testa."""
    import hashlib

    import torch

    data = t.detach().to("cpu").contiguous().reshape(-1)
    h = hashlib.sha256(f"{data.dtype}|{list(t.shape)}|".encode())
    if data.numel():
        h.update(data.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def cmd_inizializza(args) -> int:
    import torch
    from safetensors.torch import load_file, save_file

    import f1_livello as FL
    import pilota1_addestramento as trainer
    from limite_vl.modeling import ADAPTER_CONFIG, ADAPTER_WEIGHTS

    t0 = time.time()
    record = args.out.parent / f"{args.out.name}.json"
    provenance.refuse_existing(args.out, record)
    res: dict = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT), "serie": S3.SERIE,
                 "versioni": {"torch": torch.__version__}, "precedenti": str(args.precedenti),
                 "regola": "tensori dei pesi iniziali del 32112 con nome e forma compatibili copiati (digest per tensore "
                           "uguale dopo la rilettura); norm per patch dei rami (γ = 1, β = 0, 1.152 elementi) tolta; "
                           "block_norm dei rami γ = 1, β = 0, 4.608 elementi float32; vl_config.json del 32112 con "
                           "aux_reinjection rms e aux_norm_order post-shuffle", "varianti": {}}
    controlli: dict[str, bool] = {}
    try:
        for x in VARIANTI:
            v_st = storica(x)
            f_st = args.configs / Path(S3.CONFIG[v_st]).name
            cfg_st = trainer.carica_config(f_st)
            controlli[f"{x}_config_storica_registrata"] = provenance.sha256_file(f_st) == S3.CONFIG_SHA256[v_st]
            ver_st = trainer.verifica_inizializzazione(cfg_st, args.precedenti / x)
            controlli[f"{x}_pesi_del_32112_registrati"] = ver_st["adapter_sha256"] == S3.INIZIALE_SHA256[v_st]
            vecchio = load_file(str(args.precedenti / x / ADAPTER_WEIGHTS))
            elementi = S3.ELEMENTI_NORM_RAMI[S3.NORMA_RAMI]
            voluto, cambi = stato_nuovo(vecchio, x, elementi)
            (args.out / x).mkdir(parents=True)
            save_file({k: v.contiguous().cpu() for k, v in voluto.items()}, str(args.out / x / ADAPTER_WEIGHTS))
            vl_st = json.loads((args.precedenti / x / ADAPTER_CONFIG).read_text(encoding="utf-8"))
            vl = {**vl_st, "aux_reinjection": "rms", "aux_norm_order": S3.NORMA_RAMI}
            (args.out / x / ADAPTER_CONFIG).write_text(json.dumps(vl, indent=1) + "\n")
            sha = provenance.sha256_file(args.out / x / ADAPTER_WEIGHTS)
            riletto = load_file(str(args.out / x / ADAPTER_WEIGHTS))
            for f in (args.out / x / ADAPTER_WEIGHTS, args.out / x / ADAPTER_CONFIG):
                os.chmod(f, 0o444)
            cfg_n = config_nuova(cfg_st, sha, "verifica")
            ver = trainer.verifica_inizializzazione(cfg_n, args.out / x)
            copiati = sorted(set(vecchio) - set(cambi["tolti"]))
            dig = {k: {"32112": digest_tensore(vecchio[k]), "nuovo": digest_tensore(riletto[k])} for k in copiati}
            forme = {k: (list(v.shape), str(v.dtype)) for k, v in riletto.items()}
            dim = dimensioni(vecchio, x)
            attese = forme_attese(x, **dim)
            gb_ok = all(tuple(riletto[n].shape) == (elementi,) and riletto[n].dtype == torch.float32
                        and bool((riletto[n] == (1.0 if n.endswith(".weight") else 0.0)).all())
                        and not bool(torch.signbit(riletto[n]).any()) for n in cambi["aggiunti"])
            controlli.update({
                f"{x}_tensori_compatibili_copiati_con_lo_stesso_digest": bool(copiati) and all(
                    d["32112"] == d["nuovo"] for d in dig.values()) and all(FL.uguali(riletto[k], vecchio[k]) for k in copiati),
                f"{x}_tolta_solo_la_norm_per_patch_dei_rami_che_valeva_1_e_0": sorted(set(vecchio) - set(riletto))
                == sorted(cambi["tolti"]),
                f"{x}_aggiunti_solo_gamma_1_e_beta_0_di_block_norm_da_4608": sorted(set(riletto) - set(vecchio))
                == sorted(cambi["aggiunti"]) and gb_ok,
                f"{x}_principale_con_la_norm_per_patch_invariata": all(
                    k in copiati for k in ("projector.norm.weight", "projector.norm.bias")),
                f"{x}_nomi_e_forme_uguali_all_adapter_della_serie_3": forme == attese,
                f"{x}_larghezze_di_siglip2_e_violetto": dim == {"vision_dim": VISION_DIM, "text_dim": 1280,
                                                                 "hidden": FA.PROIETTORE_NASCOSTO,
                                                                 "aux_hidden": FA.AUSILIARIO_NASCOSTO}
                and elementi == 4 * VISION_DIM,
                f"{x}_riletto_uguale_allo_stato_voluto": FL.adapter_uguali(riletto, voluto),
                f"{x}_vl_config_diverso_solo_in_reiniezione_e_norma_rami": set(FL.chiavi_diverse(
                    {"a": vl_st, "b": vl})) <= {"aux_reinjection", "aux_norm_order"}
                and vl_st.get("aux_norm_order", S3.NORMA_RAMI_STORICA) == S3.NORMA_RAMI_STORICA
                and vl_st.get("aux_reinjection", "diretta") == "diretta",
                f"{x}_verifica_inizializzazione_del_trainer": ver["adapter_sha256"] == sha
                and ver["norma_rami"] == {"pesi_iniziali": S3.NORMA_RAMI, "config": S3.NORMA_RAMI},
            })
            res["varianti"][x] = {
                "cartella": str(args.out / x), "adapter_sha256": sha,
                "vl_config_sha256": provenance.sha256_file(args.out / x / ADAPTER_CONFIG), "vl_config": vl,
                "precedente": {"cartella": str(args.precedenti / x), "adapter_sha256": ver_st["adapter_sha256"],
                               "config": str(f_st), "config_sha256": provenance.sha256_file(f_st)},
                "tolti": cambi["tolti"], "aggiunti": cambi["aggiunti"], "elementi_block_norm": elementi,
                "digest_tensori_copiati": dig, "impronta_tensori": ver["impronta_tensori"],
                "dimensioni": dim, "parametri": sum(v.numel() for v in voluto.values()),
                "parametri_32112": sum(v.numel() for v in vecchio.values())}
    except Exception as exc:  # noqa: BLE001 - l'errore va nel record
        res["errore"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    res["controlli"] = controlli
    res["durata_s"] = round(time.time() - t0, 1)
    res["esito"] = "conforme" if controlli and all(controlli.values()) and "errore" not in res else "non conforme"
    provenance.write_new_json(record, res)
    print(json.dumps({"sha256": {x: v["adapter_sha256"] for x, v in res["varianti"].items()}, "controlli": controlli,
                      "errore": res.get("errore")}, ensure_ascii=False, indent=1))
    print(f"ESITO: {res['esito']} ({res['durata_s']} s) -> {record}", flush=True)
    return 0 if res["esito"] == "conforme" else 1


def origine(x: str, record: dict) -> str:
    v = record["varianti"][x]
    commit = (record.get("codice") or {}).get("commit", "")[:7]
    return (f"outputs/{S3.SERIE}/iniziale/{x} (job {record.get('job_id')}, commit {commit}, sola lettura): pesi iniziali "
            f"del passo zero outputs/{S3.SERIE_STORICA}/iniziale/{x} (job 32112, {v['precedente']['adapter_sha256'][:8]}…) "
            f"coi tensori compatibili copiati; norm per patch dei rami tolta; block_norm dei rami γ = 1 e β = 0 "
            f"(float32, {v['elementi_block_norm']} elementi)")


def cmd_configura(args) -> int:
    import f1_livello as FL
    import pilota1_addestramento as trainer

    record = json.loads(args.record.read_text(encoding="utf-8"))
    if record.get("esito") != "conforme" or record.get("serie") != S3.SERIE:
        raise ValueError(f"{args.record}: esito {record.get('esito')!r}, serie {record.get('serie')!r}")
    paths = {x: args.out / nome_config(x) for x in VARIANTI}
    provenance.refuse_existing(*paths.values())
    for x, path in paths.items():
        st = trainer.carica_config(args.configs / Path(S3.CONFIG[storica(x)]).name)
        cfg = config_nuova(st, record["varianti"][x]["adapter_sha256"], origine(x, record))
        diverse = FL.chiavi_diverse({"storica": st, "nuova": cfg})
        if diverse != sorted(S3.CAMPI_DIVERSI):
            raise ValueError(f"{x}: la config nuova differisce dalla storica in {diverse}")
        path.write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{path}: sha256 {provenance.sha256_file(path)}")
    return 0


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


# ---------------------------------------------------------------- punteggio (CPU, con le chiavi)

FORMATO_LATENZA = "f1-architetture-3-latenza/1"
F_C_22_10 = {  # F − C del rapporto 32162-32171 (analisi.py), punti arrotondati a un decimale: stima e IC95
    "primario": (0.4, -1.3, 2.2), "geometria": (-5.6, -7.4, -3.7), "pagine": (6.8, 2.9, 10.9),
    "sensibilita_esposizioni": (-2.6, -4.0, -1.2)}
COORDINATE_22_10 = {"C2": (123, 150), "F2": (89, 150)}


CAMPIONE_LATENZA_SHA256 = "fede23cf0e41e74ba51b81bbba3fc5b2f87efc77f4f83ab30e88fd1c511256bc"
CLASSE_VISTA = "stessa immagine e stessa domanda"


def ordine_registrato(dati: Path) -> list[tuple[int, str]]:
    lines = (dati / "ordine.tsv").read_text(encoding="utf-8").splitlines()
    head = lines[0].split("\t")
    ip, isc = head.index("passo"), head.index("scena")
    return [(int(x.split("\t")[ip]), x.split("\t")[isc]) for x in lines[1:] if x]


def consumati(run: Path) -> list[tuple[int, str]]:
    path = run / "consumati.tsv"
    if not path.is_file():
        return []
    return [(int(a), b) for a, b in (x.split("\t") for x in path.read_text(encoding="utf-8").splitlines()[1:] if x)]


def esiti_tutti(run: Path) -> list[dict]:
    import f1_continuazione_punteggio as fcp

    return [json.loads(f.read_text(encoding="utf-8")) for f in sorted(run.glob("esito-*.json"), key=fcp._job)]


def costi(run: Path) -> dict:
    import f1_continuazione_punteggio as fcp

    es = esiti_tutti(run)
    c = fcp.costo(run)
    mem_val = [r.get("memoria_picco_byte", 0) for r in (V.leggi(run / "valutazioni.jsonl") if (run / "valutazioni.jsonl").is_file() else [])]
    sec_val = sum(r.get("secondi", 0) or 0 for r in (V.leggi(run / "valutazioni.jsonl") if (run / "valutazioni.jsonl").is_file() else []))
    return {**c, "ore_gpu": round(sum(e.get("durata_s", 0) for e in es) / 3600, 3), "tentativi": len(es),
            "ore_valutazioni": round(sec_val / 3600, 3),
            "memoria_picco_valutazioni_gib": round(max(mem_val) / 2**30, 2) if mem_val else None}


def ids_visti_32109(tsv: Path) -> tuple[set[str], dict]:
    lines = tsv.read_text(encoding="utf-8").splitlines()
    head = lines[0].split("\t")
    righe = [dict(zip(head, x.split("\t"))) for x in lines[1:] if x]
    classi = Counter(r["classe"] for r in righe)
    return {r["id"] for r in righe if r["classe"] == CLASSE_VISTA}, {"righe": len(righe), "classi": dict(classi),
                                                                      "sha256": provenance.sha256_file(tsv)}


def addestramento_visto(s: dict, keys: dict, ids_visti: set[str]) -> dict | None:
    preds = s.get("_preds", {}).get("f1-addestramento-campione")
    if preds is None:
        return None
    key = keys["f1-addestramento-campione"]
    vis = [k for k in key if k["id"] in ids_visti]
    altri = [k for k in key if k["id"] not in ids_visti]
    pv, pa = V.punteggio_f1(vis, preds, sottoinsieme=False), V.punteggio_f1(altri, preds, sottoinsieme=False)
    tot = lambda r: {"n": sum(v["n"] for v in r["per_compito"].values()),  # noqa: E731
                     "corrette": sum(v["corrette"] for v in r["per_compito"].values())}
    return {"visti_106": {**tot(pv), "media_compiti": pv["media_compiti"], "per_famiglia": pv["per_famiglia"]},
            "altri_80": {**tot(pa), "media_compiti": pa["media_compiti"]}}


def valuta_varianti(paths: dict[str, Path], keys: dict) -> dict:
    return {v: V.valuta_run(q, keys) for v, q in paths.items()}


def predizioni_storiche_registrate(storici: Path) -> dict:
    """sha256 delle predizioni dei run storici contro PREDIZIONI_STORICHE_SHA256 (tutti i file, nessuno in più)."""
    out = {}
    for v, attesi in S3.PREDIZIONI_STORICHE_SHA256.items():
        d = storici / S3.LETTERA[v] / "predizioni"
        trovati = {f.name: provenance.sha256_file(f) for f in sorted(d.glob("*.jsonl"))}
        out[v] = {"file": len(trovati), "diversi": sorted(k for k in set(trovati) | set(attesi)
                                                           if trovati.get(k) != attesi.get(k)),
                  "ok": trovati == attesi}
    return out


def riproduzione_32171(valutati: dict, keys: dict, strutt: dict, rif: dict) -> tuple[dict, dict]:
    """Punteggi di C2 e F2 al passo 3.605, IC95 delle due varianti e bootstrap_componenti contro il punteggio 32171 e
    f1_selezione.bootstrap; F2 − C2 contro il §22.10; coppie coords del pilota. Restituisce anche le stime esatte."""
    import numpy as np

    fin = S3.PASSO_FINALE
    stime, cont = {}, {}
    for v in S3.STORICHE:
        stime[v], cont[v] = V.stime_passo(valutati[v][fin], keys, strutt)
    rep = S.bootstrap(cont)
    rep3, comp = S3.bootstrap_componenti(cont)
    diff = S.differenze(stime, rep, confronti=S3.CONFRONTI_DESCRITTIVI)["F2-C2"]
    out = {
        "punteggi_uguali_al_32171": all(float(stime[v][k]) == rif["passi"][S3.LETTERA[v]][str(fin)]["punteggi"][k]
                                        for v in S3.STORICHE for k in S.PUNTEGGI),
        "ic95_uguali_al_32171": all([float(x) for x in np.percentile(rep[v][k], [2.5, 97.5])]
                                    == rif["ic95_varianti"][S3.LETTERA[v]][k] for v in S3.STORICHE for k in S.PUNTEGGI),
        "repliche_di_bootstrap_componenti_uguali_a_f1_selezione": all(
            np.array_equal(rep[v][k], rep3[v][k]) for v in S3.STORICHE for k in S.PUNTEGGI),
        "f2_meno_c2_come_nel_22_10": all(
            (round(100 * diff[k]["differenza"], 1), round(100 * diff[k]["ic95"][0], 1), round(100 * diff[k]["ic95"][1], 1))
            == F_C_22_10[k] for k in F_C_22_10),
        "coordinate_123_e_89_su_150": all((cont[v][S3.COORDINATE]["totale_c"], cont[v][S3.COORDINATE]["totale_n"])
                                          == COORDINATE_22_10[v] for v in S3.STORICHE),
    }
    out["ok"] = all(out.values())
    out["f2_meno_c2"] = diff
    out["stime"] = {v: {k: float(x) for k, x in stime[v].items()} for v in S3.STORICHE}
    return out, stime


def scenari_regola(stime_storiche: dict) -> dict:
    """La regola fra le finaliste su tre scenari a esito noto, con le stime storiche rinominate: (1) le stime del §22
    (F riferimento, C esclusa per le pagine) -> F3; (2) C3 con le pagine di F3 (ammessa) e più veloce oltre la
    variabilità -> C3; (3) come (2) ma alla pari sulla latenza -> C3 per meno parametri visivi attivi."""
    par = {"C3": 412335696, "F3": 450356208}
    base = {"C3": dict(stime_storiche["C2"]), "F3": dict(stime_storiche["F2"])}
    sc1 = S3.scelta_finaliste(base, {"C3": {"ttft": 0.071, "ampiezza": 0.0003}, "F3": {"ttft": 0.074, "ampiezza": 0.0009}},
                              par)
    s2 = {"C3": {**base["C3"], "pagine": base["F3"]["pagine"]}, "F3": base["F3"]}
    sc2 = S3.scelta_finaliste(s2, {"C3": {"ttft": 0.071, "ampiezza": 0.0003}, "F3": {"ttft": 0.074, "ampiezza": 0.0009}}, par)
    sc3 = S3.scelta_finaliste(s2, {"C3": {"ttft": 0.0742, "ampiezza": 0.0003}, "F3": {"ttft": 0.0740, "ampiezza": 0.0009}},
                              par)
    out = {"scenario_1_F3_per_le_pagine_di_C3": sc1["scelta"] == "F3" and sc1["ammesse"] == ["F3"]
           and list(sc1["escluse"]) == ["C3"] and any(m.startswith("pagine") for m in sc1["escluse"]["C3"]),
           "scenario_2_C3_piu_veloce": sc2["scelta"] == "C3" and sc2["pari_latenza"] == ["C3"],
           "scenario_3_pari_C3_meno_parametri": sc3["scelta"] == "C3" and sc3["pari_latenza"] == ["C3", "F3"]
           and sc3["piu_veloce"] == "F3"}
    out["ok"] = all(out.values())
    return out


def cmd_verifica(args) -> int:
    """Prima dei run (CPU): config, pesi iniziali, dati, ID, latenza, storici registrati e riproduzione del 32171."""
    import f1_livello as FL
    import pilota1_addestramento as trainer
    from limite_vl import f1_dati
    from limite_vl import pilota1_dati as dati

    res = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT), "criterio": S3.CRITERIO}
    c: dict = {"config_e_pesi_iniziali_registrati": S3.registrate()}
    cfgs = {}
    for x in VARIANTI:
        v, vs = nuova(x), storica(x)
        f, fs = ROOT / S3.CONFIG[v], ROOT / S3.CONFIG[vs]
        cfg, cfg_s = trainer.carica_config(f), trainer.carica_config(fs)
        cfgs[v] = cfg
        c[f"config_sha256_{v}"] = provenance.sha256_file(f) == S3.CONFIG_SHA256[v]
        c[f"config_sha256_{vs}"] = provenance.sha256_file(fs) == S3.CONFIG_SHA256[vs]
        c[f"config_diversa_dalla_storica_solo_nei_campi_registrati_{x}"] = FL.chiavi_diverse(
            {"s": cfg_s, "n": cfg}) == sorted(S3.CAMPI_DIVERSI)
        arch = (cfg["vision_feature_block"], tuple((r["blocco_vit"], r["inserimento"]) for r in cfg["rami_ausiliari"]),
                cfg["reiniezione"], cfg["norma_rami"])
        c[f"architettura_{v}"] = arch == S3.ARCHITETTURA[v]
        ini = trainer.verifica_inizializzazione(cfg, args.iniziale / x)
        c[f"pesi_iniziali_{v}"] = ini["adapter_sha256"] == S3.INIZIALE_SHA256[v] == cfg["inizializzazione"]["adapter_sha256"]
        res.setdefault("iniziale", {})[v] = {k: ini[k] for k in ("cartella", "adapter_sha256", "reiniezione", "norma_rami",
                                                                 "impronta_tensori")}
        c[f"cartella_del_run_assente_{v}"] = not (args.runs / x).exists()
    a = cfgs["C3"]
    c["ricetta_comune"] = (a["seme"] == 0 and a["epoche"] == 1 and a["esempi_per_passo"] == 16 and a["generazione_batch"] == 1
                           and a["max_nuovi_token"] == 32 and a["vision_precision"] == "fp32"
                           and a["projector_input_norm"] == "layernorm-affine" and a["risoluzione"] == "nativa"
                           and a["valuta_ai_passi"] == list(S.PASSI_DESCRITTIVI))
    c["config_nuove_diverse_solo_nell_architettura"] = set(FL.chiavi_diverse(cfgs)) <= set(S.CAMPI_ARCHITETTURA)
    # dati, ordine, passi
    packs = sorted({p for p in a["valutazioni_intermedie"] + a["valutazioni_finali"] if p in f1_dati.PACCHETTI_F1})
    names = ["selezione.jsonl", "png/addestramento.tar"] + [y for p in packs for y in f1_dati.file_pacchetto(p)]
    res["dati_f1"] = f1_dati.verifica_file(args.dati, names)
    scenes, _ = f1_dati.scene_selezione(args.dati / "selezione.jsonl")
    res["ordine"] = f1_dati.verifica_ordine(args.dati, scenes, a)
    lotti = dati.lotti(dati.ordine(scenes, a["seme"], a["epoche"]), a["esempi_per_passo"])
    attese = [(i, s) for i, b in enumerate(lotti) for s in b]
    c["esposizioni_57676_passi_3605"] = len(scenes) == S.ESPOSIZIONI and len(lotti) == S.PASSO_FINALE
    c["ordine_tsv_uguale_ai_lotti_del_trainer"] = ordine_registrato(args.dati) == attese
    for x in VARIANTI:
        c[f"consumati_del_run_storico_uguali_all_ordine_{x}"] = (consumati(args.storici / x) == attese
                                                                and provenance.sha256_file(args.storici / x / "consumati.tsv")
                                                                == S3.CONSUMATI_STORICI_SHA256)
    res["insiemi"] = trainer.verifica_file_insiemi(args.insiemi, trainer.PILOTA_VALUTAZIONE)
    keys = V.carica_chiavi(args.chiave, args.chiave_pilota)
    for p in sorted(set(a["valutazioni_intermedie"] + a["valutazioni_finali"])):
        ingressi = (args.insiemi / "valutazione/sviluppo/ingressi.jsonl" if p in f1_dati.PACCHETTI_PILOTA
                    else args.dati / f1_dati.file_pacchetto(p)[0])
        got = [r["id"] for r in dati.ingressi_valutazione(ingressi)]
        c[f"id_uguali_alla_chiave_{p}"] = sorted(got) == sorted(k["id"] for k in keys[p]) and len(set(got)) == len(got)
    strutt = S.struttura(keys)
    # latenza
    camp = json.loads(args.campione_latenza.read_text(encoding="utf-8"))
    c["campione_latenza_registrato"] = provenance.sha256_file(args.campione_latenza) == CAMPIONE_LATENZA_SHA256
    trovati = 0
    for p in sorted({e["pacchetto"] for e in camp["elenco"]}):
        rows = {r["id"]: r for r in dati.ingressi_valutazione(args.dati / f1_dati.file_pacchetto(p)[0])}
        sel = [e for e in camp["elenco"] if e["pacchetto"] == p]
        imgs = dati.immagini_tar(args.dati / f1_dati.file_pacchetto(p)[1], {rows[e["id"]]["immagine"] for e in sel})
        trovati += sum(dati.sha256_bytes(imgs[rows[e["id"]]["immagine"]]) == e["sha256"] for e in sel)
    c["ingressi_latenza_40_con_sha256"] = len(camp["elenco"]) == 40 and trovati == 40
    # storici registrati e riproduzione
    pred = predizioni_storiche_registrate(args.storici)
    res["predizioni_storiche"] = pred
    for v, r in pred.items():
        c[f"predizioni_storiche_registrate_{v}"] = r["ok"]
        ck = args.storici / S3.LETTERA[v] / "checkpoint" / f"passo-{S3.PASSO_FINALE:06d}" / "vl_adapter.safetensors"
        c[f"checkpoint_finale_storico_registrato_{v}"] = provenance.sha256_file(ck) == S3.CHECKPOINT_STORICO_SHA256[v]
    c["punteggio_32171_registrato"] = provenance.sha256_file(args.punteggio_32171) == S3.PUNTEGGIO_32171_SHA256
    rif = json.loads(args.punteggio_32171.read_text(encoding="utf-8"))
    valutati = valuta_varianti({v: args.storici / S3.LETTERA[v] for v in S3.STORICHE}, keys)
    rip, stime_storiche = riproduzione_32171(valutati, keys, strutt, rif)
    res["riproduzione_32171"] = rip
    c.update({f"riproduzione_{k}": rip[k] for k in rip if isinstance(rip[k], bool) and k != "ok"})
    sc = scenari_regola(stime_storiche)
    res["scenari_regola"] = sc
    c.update({f"regola_{k}": sc[k] for k in sc if k != "ok"})
    res["controlli"] = c
    res["esito"] = "conforme" if all(c.values()) else "non conforme"
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    provenance.write_new_json(args.out / "verifica.json", res)
    for k, ok in c.items():
        print(("ok   " if ok else "FAIL ") + k, flush=True)
    print(f"ESITO: {res['esito']} ({sum(c.values())}/{len(c)}) -> {args.out / 'verifica.json'}", flush=True)
    return 0 if res["esito"] == "conforme" else 1


def architettura_checkpoint(run: Path, passo: int) -> tuple | None:
    p = run / "checkpoint" / f"passo-{passo:06d}" / "vl_config.json"
    if not p.is_file():
        return None
    vl = json.loads(p.read_text(encoding="utf-8"))
    rami = tuple((int(r["blocco_vit"]), r["inserimento"]) for r in (vl.get("vision_aux") or []))
    return (vl.get("vision_feature_block"), rami, vl.get("aux_reinjection", "diretta"),
            vl.get("aux_norm_order", "pre-shuffle"))


def controlli_run(paths: dict[str, Path], valutati: dict, dati: Path, latenza: dict, storici: Path) -> tuple[dict, dict]:
    """Validità: run nuovi (config e pesi registrati, tentativo completato, valutazioni complete, pesi verificati al
    passo 0, congelati identici e con le impronte dei run storici, ordine effettivo uguale a ordine.tsv e ai consumati
    storici, stessa sequenza, architettura e norma nel checkpoint finale, stesso commit), storici (predizioni,
    checkpoint e config registrati), latenza (formato, esito, checkpoint finali e GPU)."""
    import f1_continuazione_punteggio as fcp

    controlli, info = {}, {"per_variante": {}}
    ordine = ordine_registrato(dati)
    passi_dati = json.loads((dati / "manifest.json").read_text(encoding="utf-8"))["ordine"]["passi"]
    commit, sequenze = {}, {}
    for v in S3.NUOVE:
        run = paths[v]
        cfg_file = ROOT / S3.CONFIG[v]
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8")) if (run / "config.json").is_file() else None
        tent = fcp.esito_completato(run)
        tot = (tent["scelto"] or {}).get("passi_totali")
        attesi = fcp.pacchetti_attesi(run, tot) if cfg else {}
        manca = fcp.mancanze(attesi, valutati[v])
        es = esiti_tutti(run)
        add = [e.get("addestramento") or {} for e in es]
        primo = next((a for a in add if a.get("passo_iniziale") == 0), {})
        scelto = fcp.esito_scelto(run, tent).get("addestramento") or {}
        con_imp = [a for a in add if a.get("congelati_identici") and a.get("impronta_congelati")]
        sequenze[v] = (scelto.get("consumati") or {}).get("sha256_sequenza")
        mans = {t["job"]: json.loads((run / f"manifest-{t['job']}.json").read_text(encoding="utf-8"))
                for t in tent["tentativi_con_esito"] if (run / f"manifest-{t['job']}.json").is_file()}
        commit[v] = sorted({(m.get("codice") or {}).get("commit") for m in mans.values()} - {None})
        ck = architettura_checkpoint(run, S3.PASSO_FINALE)
        imp_ok = bool(con_imp) and all(
            all(a["congelati_identici"].values()) and all(a["impronta_congelati"][k][t] == S3.IMPRONTE_CONGELATI[k]
                                                          for k in S3.IMPRONTE_CONGELATI for t in ("prima", "dopo"))
            for a in con_imp)
        cv = {
            "config_registrata": provenance.sha256_file(cfg_file) == S3.CONFIG_SHA256[v]
                                 and cfg == json.loads(cfg_file.read_text(encoding="utf-8")),
            "pesi_iniziali_registrati": (cfg or {}).get("inizializzazione", {}).get("adapter_sha256") == S3.INIZIALE_SHA256[v],
            "tentativo_completato": tent["valido"] and tot == S3.PASSO_FINALE,
            "valutazioni_complete": bool(attesi) and not manca,
            "pesi_iniziali_verificati_al_passo_0": primo.get("inizializzazione_verificata") is True,
            "congelati_identici_e_con_le_impronte_dei_run_storici": imp_ok,
            "ordine_effettivo_uguale_a_ordine_tsv_e_ai_consumati_storici": consumati(run) == ordine
                and len(ordine) == S3.ESPOSIZIONI
                and provenance.sha256_file(run / "consumati.tsv") == S3.CONSUMATI_STORICI_SHA256,
            "sequenza_registrata": sequenze[v] == S3.SEQUENZA_SHA256,
            "passo_finale_dei_dati": passi_dati == S3.PASSO_FINALE,
            "architettura_e_norma_nel_checkpoint_finale": ck == S3.ARCHITETTURA[v],
        }
        for k, ok in cv.items():
            controlli[f"{k}_{v}"] = ok
        info["per_variante"][v] = {"tentativi": tent, "mancanze": manca, "commit": commit[v], "checkpoint_finale": ck,
                                   "sequenza": sequenze[v], "gpu": {str(j): m.get("gpu") for j, m in mans.items()},
                                   "nodo": {str(j): m.get("nodo") for j, m in mans.items()},
                                   "codice": {str(j): m.get("codice") for j, m in mans.items()}}
    controlli["stesso_commit_nei_due_run"] = all(len(x) == 1 for x in commit.values()) and len(
        {x[0] for x in commit.values() if x}) == 1
    pred = predizioni_storiche_registrate(storici)
    for v in S3.STORICHE:
        run = paths[v]
        ck = run / "checkpoint" / f"passo-{S3.PASSO_FINALE:06d}" / "vl_adapter.safetensors"
        controlli[f"predizioni_registrate_{v}"] = pred[v]["ok"]
        controlli[f"checkpoint_finale_registrato_{v}"] = provenance.sha256_file(ck) == S3.CHECKPOINT_STORICO_SHA256[v]
        controlli[f"config_registrata_{v}"] = (provenance.sha256_file(ROOT / S3.CONFIG[v]) == S3.CONFIG_SHA256[v]
                                               and json.loads((run / "config.json").read_text(encoding="utf-8"))
                                               == json.loads((ROOT / S3.CONFIG[v]).read_text(encoding="utf-8")))
        controlli[f"architettura_nel_checkpoint_finale_{v}"] = architettura_checkpoint(run, S3.PASSO_FINALE) == S3.ARCHITETTURA[v]
    lat_ok = (latenza.get("formato") == FORMATO_LATENZA and latenza.get("esito") == "conforme"
              and sorted(latenza.get("varianti", {})) == sorted(S3.VARIANTI) and bool(latenza.get("gpu")))
    ck_ok = lat_ok and all(
        latenza["varianti"][v].get("checkpoint") == str(paths[v] / "checkpoint" / f"passo-{S3.PASSO_FINALE:06d}")
        and latenza["varianti"][v].get("adapter_sha256") == provenance.sha256_file(
            paths[v] / "checkpoint" / f"passo-{S3.PASSO_FINALE:06d}" / "vl_adapter.safetensors") for v in S3.VARIANTI)
    controlli["latenza_conforme_sui_checkpoint_finali_stessa_gpu"] = bool(ck_ok)
    info.update({"passi_dati": passi_dati, "predizioni_storiche": pred})
    return controlli, info


def righe_passi(valutati: dict, keys: dict, strutt: dict, ids_visti: set[str]) -> dict:
    """Come il punteggio del §22: per variante e passo, completezza, punteggi e componenti, sviluppo v4, elenco,
    pacchetti multimodali, coppie a domanda identica e training visto."""
    from limite_vl import f1_dati

    passi = {}
    for v in S3.VARIANTI:
        for step, s in valutati[v].items():
            row = {"completezza": s["completezza"], "incompleti": s["incompleti"]}
            if V.ha_primario(s):
                st, cont = V.stime_passo(s, keys, strutt)
                row["punteggi"] = {k: float(x) for k, x in st.items()}
                row["componenti"] = {n: {"corrette": c["totale_c"], "n": c["totale_n"], "grappoli": len(c["n"])}
                                     for n, c in cont.items()}
            for n in ("f1-sviluppo", "f1-sviluppo-campione"):
                if n in s:
                    row[n] = {"media_compiti": s[n]["media_compiti"], "per_famiglia": s[n]["per_famiglia"],
                              "per_compito": s[n]["per_compito"]}
            if "elenco-sviluppo" in s:
                row["elenco"] = V.pubblico(s["elenco-sviluppo"])
            for p in f1_dati.PACCHETTI_MM:
                if p in s:
                    row[p] = {k: s[p][k] for k in s[p] if k.startswith("per_") and k != "per_id"}
            row["coppie_domanda_identica"] = V.coppie_domanda_identica(s, keys)
            vis = addestramento_visto(s, keys, ids_visti)
            if vis:
                row["addestramento_visto"] = vis
            passi.setdefault(v, {})[str(step)] = row
    return passi


def supplemento_senza_eos(valutati: dict, keys: dict) -> dict:
    """PlotQA e UniMER al passo finale: corrette, n, uscite senza EOS e uscite senza EOS con MAX_NUOVI_TOKEN token
    (limite raggiunto), per variante e sorgente."""
    fin = S3.PASSO_FINALE
    sorgente = {k["id"]: k["sorgente"] for k in keys["supplemento-32090"]}
    out = {}
    for v in S3.VARIANTI:
        preds = valutati[v][fin]["_preds"]["supplemento-32090"]
        esiti = {x["id"]: x["esito"] for x in valutati[v][fin]["supplemento-32090"]["per_id"]}
        row = {}
        for src, n in S.SORGENTI.items():
            sel = [p for p in preds if sorgente[p["id"]] == src]
            row[src] = {"corrette": sum(esiti[p["id"]] == "corretto" for p in sel), "n": len(sel), "attesi": n,
                        "senza_eos": sum(not p["eos"] for p in sel),
                        "senza_eos_al_limite_di_32_token": sum(not p["eos"] and p["token_generati"] == S3.MAX_NUOVI_TOKEN
                                                               for p in sel),
                        "id_al_limite": sorted(p["id"] for p in sel if not p["eos"] and p["token_generati"] == S3.MAX_NUOVI_TOKEN)}
        out[v] = row
    return out


def per_id_finale(valutati: dict, keys: dict) -> list[dict]:
    """Esito per ID delle quattro varianti al passo finale nei pacchetti del primario, del supplemento e dello sviluppo
    v4, con testo, EOS e token generati del supplemento."""
    from limite_vl import f1_correttore, f1_dati

    fin = S3.PASSO_FINALE
    rows = []
    cor = {v: V.corretti(valutati[v][fin], keys) for v in S3.VARIANTI}
    sup = {v: {p["id"]: p for p in valutati[v][fin]["_preds"]["supplemento-32090"]} for v in S3.VARIANTI}
    for p in ("pilota-sviluppo", "lettere-sviluppo") + f1_dati.PACCHETTI_MM:
        for k in keys[p]:
            r = {"pacchetto": p, "id": k["id"], "compito": k["compito"], "coppia": k.get("coppia"),
                 "variante_coppia": k.get("variante"), "famiglia": k.get("famiglia") or k.get("sorgente"),
                 "stile": k.get("stile"), **{v: cor[v][p][k["id"]] for v in S3.VARIANTI}}
            if p == "supplemento-32090":
                r["uscite"] = {v: {x: sup[v][k["id"]][x] for x in ("testo", "eos", "token_generati")} for v in S3.VARIANTI}
            rows.append(r)
    texts = {v: {q["id"]: q["testo"] for q in valutati[v][fin]["_preds"]["f1-sviluppo"]} for v in S3.VARIANTI}
    for k in keys["f1-sviluppo"]:
        rows.append({"pacchetto": "f1-sviluppo", "id": k["id"], "compito": k["compito"],
                     **{v: int(f1_correttore.valuta(k["compito"], texts[v].get(k["id"]), k["risposta"],
                                                    k.get("opzioni"))["esito"] == "corretto") for v in S3.VARIANTI}})
    return rows


def cmd_punteggio(args) -> int:
    import numpy as np

    keys = V.carica_chiavi(args.chiave, args.chiave_pilota)
    strutt = S.struttura(keys)
    paths = {**{nuova(x): args.runs / x for x in VARIANTI}, **{storica(x): args.storici / x for x in VARIANTI}}
    valutati = valuta_varianti(paths, keys)
    latenza = json.loads(args.latenza.read_text(encoding="utf-8"))
    controlli, info = controlli_run(paths, valutati, args.dati, latenza, args.storici)
    rif = json.loads(args.punteggio_32171.read_text(encoding="utf-8"))
    controlli["punteggio_32171_registrato"] = provenance.sha256_file(args.punteggio_32171) == S3.PUNTEGGIO_32171_SHA256
    ids_visti, tsv_info = ids_visti_32109(args.tsv_32109)
    res = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT), "criterio": S3.CRITERIO,
           "runs": {v: str(q) for v, q in paths.items()}, **info,
           "latenza_file": {"file": str(args.latenza), "sha256": provenance.sha256_file(args.latenza),
                            "job_id": latenza.get("job_id"), "gpu": latenza.get("gpu")},
           "tsv_32109": tsv_info, "costi": {v: costi(q) for v, q in paths.items()},
           "passi": righe_passi(valutati, keys, strutt, ids_visti)}
    fin = S3.PASSO_FINALE
    completi = all(fin in valutati[v] and V.ha_primario(valutati[v][fin]) for v in S3.VARIANTI)
    controlli["primario_completo_al_passo_finale"] = completi
    if completi:
        rip, _ = riproduzione_32171(valutati, keys, strutt, rif)
        res["riproduzione_32171"] = rip
        controlli["riproduzione_del_32171"] = rip["ok"]
    validi = all(controlli.values())
    res["controlli"], res["validi"] = controlli, validi
    if validi:
        stime, cont = {}, {}
        for v in S3.VARIANTI:
            stime[v], cont[v] = V.stime_passo(valutati[v][fin], keys, strutt)
        rep, comp = S3.bootstrap_componenti(cont)
        tutti = S3.CONFRONTI + S3.CONFRONTI_DESCRITTIVI
        res["confronti"] = S.differenze(stime, rep, confronti=tutti)
        res["ic95_varianti"] = {v: {k: [float(x) for x in np.percentile(rep[v][k], [2.5, 97.5])] for k in S.PUNTEGGI}
                                for v in S3.VARIANTI}
        res["componenti"] = {n: {v: [cont[v][n]["totale_c"], cont[v][n]["totale_n"]] for v in S3.VARIANTI} for n in strutt}
        res["confronti_componenti"] = S3.differenze_componenti(cont, comp, tutti)
        res["pagine_e_coordinate"] = {k: {n: row[n] for n in (S3.COORDINATE,) + S3.PAGINE if n in row}
                                      for k, row in res["confronti_componenti"].items()}
        res["pagine_assenti"] = [n for n in S3.PAGINE if n not in strutt]
        st_stile = {v: S3.per_stile(S3.tassi_esatti(cont[v])) for v in S3.VARIANTI}
        rep_stile = {v: S3.per_stile(comp[v]) for v in S3.VARIANTI}
        res["per_stile"] = {v: {k: float(x) for k, x in st_stile[v].items()} for v in S3.VARIANTI}
        res["confronti_per_stile"] = S3.differenze_stile(st_stile, rep_stile, tutti)
        res["supplemento"] = supplemento_senza_eos(valutati, keys)
        lettura = {}
        for step in S.PASSI_DESCRITTIVI:
            if all(step in valutati[v] and V.ha_primario(valutati[v][step]) for v in S3.VARIANTI):
                st, ct = {}, {}
                for v in S3.VARIANTI:
                    st[v], ct[v] = V.stime_passo(valutati[v][step], keys, strutt)
                lettura[str(step)] = {"punteggi": {v: {k: float(x) for k, x in st[v].items()} for v in S3.VARIANTI},
                                      "confronti": S.differenze(st, S.bootstrap(ct), confronti=tutti)}
        res["letture_intermedie"] = lettura
        lat = {v: {"ttft": latenza["sintesi"][v]["ttft_s"]["mediana"], "ampiezza": latenza["sintesi"][v]["ttft_s"]["ampiezza"],
                   "prefill": latenza["sintesi"][v]["prefill_s"]["mediana"]} for v in S3.VARIANTI}
        par = {v: int(latenza["varianti"][v]["parametri_visivi_attivi"]) for v in S3.VARIANTI}
        res["latenza"] = {"misure": lat, "parametri_visivi_attivi": par,
                          "storiche_32170": S3.LATENZA_32170}
        res["decisione"] = S3.scelta_finaliste(stime, lat, par)
        res["per_id"] = per_id_finale(valutati, keys)
    else:
        res["decisione"] = {"esito": "nessuna decisione: run, valutazioni, latenza o riproduzione non conformi",
                            "scelta": None, "controlli_falliti": sorted(k for k, v in controlli.items() if not v)}
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    per_id = res.pop("per_id", None)
    if per_id:
        with open(args.out / "per_id.jsonl", "x", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in per_id)
    provenance.write_new_json(args.out / "punteggi.json", res)
    (args.out / "TABELLA.md").write_text(tabella(res, latenza), encoding="utf-8")
    print(tabella(res, latenza), flush=True)
    return 0 if validi else 1


def tabella(res: dict, latenza: dict) -> str:
    pct = lambda x: "–" if x is None else f"{100 * x:.2f}"  # noqa: E731
    pts = lambda x: f"{100 * x:+.2f}"  # noqa: E731
    fin = str(S3.PASSO_FINALE)
    falliti = sorted(k for k, v in res["controlli"].items() if not v)
    lines = ["# Norm dei rami dopo il 2×2 in C e F: punteggio e regola", "",
             f"Validi: {res['validi']}; controlli falliti: {falliti or 'nessuno'}", "",
             "| Variante | Primario | Geometria | Grafici | Formule | Pagine | Sensibilità | PlotQA | UniMER | "
             "Parametri visivi attivi | s/passo | Ore GPU | Prefill (s) | TTFT (s) |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for v in S3.VARIANTI:
        p = (res["passi"].get(v, {}).get(fin) or {}).get("punteggi") or {}
        c = res["costi"][v]
        lv = (latenza.get("varianti") or {}).get(v, {})
        sv = (latenza.get("sintesi") or {}).get(v, {})
        lines.append(f"| {v} | " + " | ".join(pct(p.get(k)) for k in S.PUNTEGGI)
                     + f" | {lv.get('parametri_visivi_attivi', '–')} | {c.get('secondi_mediana', float('nan')):.3f} | "
                       f"{c.get('ore_gpu')} | {(sv.get('prefill_s') or {}).get('mediana', float('nan')):.4f} | "
                       f"{(sv.get('ttft_s') or {}).get('mediana', float('nan')):.4f} |")
    if res.get("confronti"):
        lines += ["", "## Differenze appaiate al passo 3.605 (punti, IC95 bootstrap registrato)", "",
                  "| Confronto | " + " | ".join(S.PUNTEGGI) + " |", "| --- |" + " ---: |" * len(S.PUNTEGGI)]
        for k, row in res["confronti"].items():
            lines.append(f"| {k} | " + " | ".join(f"{pts(row[x]['differenza'])} [{pts(row[x]['ic95'][0])}; "
                                                  f"{pts(row[x]['ic95'][1])}]" for x in S.PUNTEGGI) + " |")
        lines += ["", "## Pagine e coordinate per componente", "",
                  "| Confronto | Componente | X | Y | Differenza | IC95 | IC95 solo componente |",
                  "| --- | --- | ---: | ---: | ---: | --- | --- |"]
        for k, row in res["pagine_e_coordinate"].items():
            x, y = k.split("-")
            for n, d in row.items():
                lines.append(f"| {k} | {n} | {d[x][0]}/{d[x][1]} | {d[y][0]}/{d[y][1]} | {pts(d['differenza'])} | "
                             f"[{pts(d['ic95'][0])}; {pts(d['ic95'][1])}] | [{pts(d['ic95_solo_componente'][0])}; "
                             f"{pts(d['ic95_solo_componente'][1])}] |")
        lines += ["", "## PlotQA e UniMER al passo 3.605", "",
                  "| Variante | PlotQA | senza EOS (32 token) | UniMER | senza EOS (32 token) |", "| --- | ---: | ---: | ---: | ---: |"]
        for v, row in res["supplemento"].items():
            pq, um = row["plotqa"], row["unimer"]
            lines.append(f"| {v} | {pq['corrette']}/{pq['n']} | {pq['senza_eos']} ({pq['senza_eos_al_limite_di_32_token']}) | "
                         f"{um['corrette']}/{um['n']} | {um['senza_eos']} ({um['senza_eos_al_limite_di_32_token']}) |")
    d = res["decisione"]
    lines += ["", f"Decisione (§22.4 fra C3 e F3): {d.get('motivo') or d.get('esito')}"]
    if d.get("scelta"):
        lines += [f"- riferimento {d['riferimento']}; ammesse {', '.join(d['ammesse'])}; escluse "
                  + ("; ".join(f"{v} ({', '.join(m)})" for v, m in d["escluse"].items()) or "nessuna"),
                  f"- più veloce {d['piu_veloce']}; alla pari sulla latenza {', '.join(d['pari_latenza'])}; scelta {d['scelta']}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inizializza", help="pesi iniziali della serie 3 dal 32112 (CPU)")
    for name in ("configs", "precedenti", "out"):
        i.add_argument(f"--{name}", type=Path, required=True)
    q = sub.add_parser("configura", help="config della serie 3 (Mac)")
    for name in ("configs", "record", "out"):
        q.add_argument(f"--{name}", type=Path, required=True)
    v = sub.add_parser("verifica", help="prima dei run (CPU, chiavi)")
    for name in ("dati", "chiave", "chiave-pilota", "insiemi", "iniziale", "runs", "storici", "campione-latenza",
                 "punteggio-32171", "out"):
        v.add_argument(f"--{name}", type=Path, required=True)
    p = sub.add_parser("punteggio", help="dopo i run e la latenza (CPU, chiavi)")
    for name in ("runs", "storici", "dati", "chiave", "chiave-pilota", "latenza", "tsv-32109", "punteggio-32171", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd in ("verifica", "punteggio"):
        if not os.environ.get("SLURM_JOB_ID"):
            sys.exit("verifica e punteggio vanno eseguiti in un job SLURM")
        if "riservato" in str(args.chiave_pilota):
            sys.exit("solo sviluppo")
    return {"inizializza": cmd_inizializza, "configura": cmd_configura, "verifica": cmd_verifica,
            "punteggio": cmd_punteggio}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
