#!/usr/bin/env python3
"""Diagnosi di sola inferenza dei rami ausiliari delle sei architetture F1 (docs/SCHEDA_PILOTA_1.md §20): quanto i rami
di B, C, E e F incidono sulle predizioni dopo i 12 passi del collaudo 32113 (serie f1-architetture-2), per decidere fra
somma diretta e collaudo di un residuo riscalato in C e F (rapporto f1-architetture-32110-32113, §9).

Sottocomandi:
- campione (CPU): campione di sviluppo con seme fisso (SEME_CAMPIONE) e strati fissi (STRATI): geometria v4 per famiglia,
  grafici, formule e pagine con stili noti e con lo stile nuovo, PlotQA (compreso il grafico con più patch) e UniMER,
  dai pacchetti di data/f1/mm-1 con le chiavi di data/f1/mm-1-chiave, file verificati sul manifest della preparazione.
  Il riservato resta chiuso: si leggono solo pacchetti di sviluppo e si escludono righe che nominano il riservato.
  -> campione.json, da registrare in un commit prima della diagnosi.
- diagnosi (CPU): per ciascun checkpoint del passo 12 (B, C, E, F) e per ogni esempio del campione registrato, lo stesso
  forward completo senza cache, in eval(), a batch 1 (nessun padding), con gli stessi token, la stessa precisione e la
  risposta di riferimento come continuazione fissa, in queste condizioni:
    tutti_accesi, ripetizione (controllo: lo stesso forward di nuovo), spento_<blocco> per ciascun ramo (gli altri
    accesi), tutti_spenti (resta il principale del checkpoint).
  Un ramo si spegne sostituendo la sua uscita con zeri, quindi il contributo nel punto della somma è +0; pesi, principale
  e passata del ViT restano quelli del checkpoint. Misure, sulle sole posizioni immagine:
    - RMS del contributo del ramo e dello stato nel punto della somma (fusione: uscita del principale prima della somma
      degli ausiliari; reiniezione: uscita del blocco del decoder prima della somma) e loro rapporto, per esempio;
    - sopravvivenza all'arrotondamento nel dtype del decoder: frazione degli elementi che cambiano e RMS della
      differenza scritta nello stato (fusione: bf16(principale + tutti i fusi) contro bf16(principale + gli altri fusi);
      reiniezione: uscita del blocco dopo la somma contro quella prima);
    - effetto sui logit delle posizioni che predicono i token della risposta (dal primo all'<|endoftext|>) rispetto a
      tutti_accesi: |Δ logit|, KL, top-1 cambiati, loss media per token e sua variazione col verso.
  Controlli strutturali: campione e checkpoint verificati, interruttore che agisce solo nel punto della somma (stesso
  residuo prodotto, nulla scritto dal ramo spento, stessi stati prima del punto), una reiniezione per blocco e forward,
  pesi dell'adapter, dell'encoder e del decoder invariati. Nessun ottimizzatore, nessun aggiornamento dei pesi.
  -> esempi.jsonl (un record per variante ed esempio) e diagnosi.json (riassunto).
  Con --serie f1-architetture-2-rms (scheda §21) le varianti sono C e F con la reiniezione riscalata, h + rms(h) · r:
  nel punto di reiniezione si registrano anche l'RMS dell'aggiornamento dopo la scala e la quota scritta rispetto a
  esso; con --riproduci-diretto COLLAUDO32113 ogni record riporta anche la NLL a tutti i rami accesi del checkpoint a
  somma diretta della stessa variante, riottenuta nello stesso job (controllo della NLL del 32131).

Uso (Lagrange, in job CPU; i launcher ritirati slurm/f1_architetture_diagnosi*.sbatch e
slurm/f1_reiniezione_rms_diagnosi.sbatch si leggono alla revisione 3a7b6b1):
  python scripts/f1_architetture_diagnosi.py campione --dati data/f1/mm-1 --chiavi data/f1/mm-1-chiave --out OUT
  python scripts/f1_architetture_diagnosi.py diagnosi --configs config/runs --collaudo COLLAUDO --campione FILE \
      --dati data/f1/mm-1 --chiavi data/f1/mm-1-chiave --out OUT
  python scripts/f1_architetture_diagnosi.py diagnosi --serie f1-architetture-2-rms --varianti C F \
      --collaudo COLLAUDO_RMS --riproduci-diretto COLLAUDO32113 ...
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from limite_vl import provenance  # noqa: E402

import f1_architetture as FA  # noqa: E402

VARIANTI_DIAGNOSI = ("B", "C", "E", "F")
SERIE_RMS = "f1-architetture-2-rms"  # reiniezione riscalata in C e F (scheda §21; scripts/f1_reiniezione_rms.py)
SERIE_DIAGNOSI = {FA.NOME_LN: ("diretta", VARIANTI_DIAGNOSI), SERIE_RMS: ("rms", ("C", "F"))}
PASSO_DIAGNOSI = 12
SEME_CAMPIONE = 20261204
# (strato, pacchetto, campo della chiave, valore, esempi)
STRATI = (
    ("geometria/coord", "f1-sviluppo-campione", "famiglia", "coord", 2),
    ("geometria/function", "f1-sviluppo-campione", "famiglia", "function", 2),
    ("geometria/polygon", "f1-sviluppo-campione", "famiglia", "polygon", 2),
    ("geometria/shapes", "f1-sviluppo-campione", "famiglia", "shapes", 2),
    ("grafici/stili-noti", "mm-sviluppo", "famiglia", "grafici", 4),
    ("formule/stili-noti", "mm-sviluppo", "famiglia", "formule", 4),
    ("pagine/stili-noti", "mm-sviluppo", "famiglia", "pagine", 4),
    ("grafici/stile-nuovo", "mm-sviluppo-stile-nuovo", "famiglia", "grafici", 4),
    ("formule/stile-nuovo", "mm-sviluppo-stile-nuovo", "famiglia", "formule", 4),
    ("pagine/stile-nuovo", "mm-sviluppo-stile-nuovo", "famiglia", "pagine", 4),
    ("plotqa", "supplemento-32090", "sorgente", "plotqa", 4),
    ("unimer", "supplemento-32090", "sorgente", "unimer", 4),
)
STRATO_LUNGO = "plotqa"  # lo strato include un grafico col massimo di patch del pacchetto (a pari merito vince l'id
# maggiore; 40×76 come PQ4VC delle latenze del collaudo)
CAMPI_CAMPIONE = ("strato", "pacchetto", "id", "immagine", "sha256", "scena", "coppia", "compito", "famiglia", "stile",
                  "condizione", "sorgente", "griglia")
CONDIZIONI_BASE = ("tutti_accesi", "ripetizione")


def riservato(riga: dict) -> bool:
    return any("riservato" in str(riga.get(k) or "") for k in ("id", "scena", "coppia", "sorgente", "immagine"))


def scegli_strato(righe: list[dict], k: int, rng: random.Random, primo: dict | None = None) -> list[dict]:
    """k righe da uno strato: ordine per id, rimescolato col generatore dello strato, poi scelta golosa che preferisce
    il compito meno rappresentato e poi lo stile meno rappresentato fra le righe già scelte, senza due righe della stessa
    coppia; `primo` entra per primo (il grafico più lungo di PlotQA)."""
    pool = sorted(righe, key=lambda r: r["id"])
    rng.shuffle(pool)
    rango = {r["id"]: i for i, r in enumerate(pool)}
    scelte = [primo] if primo is not None else []
    while len(scelte) < k:
        coppie = {r.get("coppia") or r["id"] for r in scelte}
        prese = {r["id"] for r in scelte}
        cand = [r for r in pool if r["id"] not in prese and (r.get("coppia") or r["id"]) not in coppie]
        if not cand:
            raise ValueError(f"strato con {len(righe)} righe: impossibile sceglierne {k} di coppie diverse")
        compiti = [r["compito"] for r in scelte]
        stili = [r.get("stile") for r in scelte]
        scelte.append(min(cand, key=lambda r: (compiti.count(r["compito"]), stili.count(r.get("stile")), rango[r["id"]])))
    return scelte


def scegli_campione(chiavi: dict[str, list[dict]], griglie: dict[str, dict[str, tuple[int, int]]],
                    seme: int | None = None, strati=None) -> list[dict]:
    """Campione degli strati: righe delle chiavi (pacchetto -> righe), griglie in patch delle immagini (pacchetto ->
    id -> (righe, colonne), almeno per lo strato lungo). Un generatore per strato, random.Random("<seme>:<strato>"),
    quindi uno strato non dipende dagli altri."""
    seme = SEME_CAMPIONE if seme is None else seme
    out: list[dict] = []
    for nome, pacchetto, campo, valore, k in STRATI if strati is None else strati:
        righe = [r for r in chiavi[pacchetto] if r.get(campo) == valore and not riservato(r)]
        primo = None
        if nome == STRATO_LUNGO:
            g = griglie[pacchetto]
            primo = max(righe, key=lambda r: (g[r["id"]][0] * g[r["id"]][1], r["id"]))
        for r in scegli_strato(righe, k, random.Random(f"{seme}:{nome}"), primo):
            out.append({"strato": nome, "pacchetto": pacchetto, **{c: r.get(c) for c in CAMPI_CAMPIONE[2:-1]},
                        "griglia": list(griglie.get(pacchetto, {}).get(r["id"], ())) or None})
    ids = [(e["pacchetto"], e["id"]) for e in out]
    if len(set(ids)) != len(ids):
        raise ValueError("campione con righe ripetute")
    return out


# ---------------------------------------------------------------- dati

def pacchetti_campione(strati=None) -> list[str]:
    return sorted({s[1] for s in (STRATI if strati is None else strati)})


def leggi_pacchetto(nome: str, dati: Path, chiavi: Path) -> dict:
    """Ingressi, chiave e identità di un pacchetto di sviluppo del mix: ingressi e immagini verificati sul manifest della
    preparazione, chiave su manifest["file_chiave"]; ogni riga della chiave ha un ingresso con la stessa immagine e la
    stessa domanda."""
    from limite_vl import f1_dati
    from limite_vl import pilota1_dati as D

    if nome not in f1_dati.PACCHETTI_F1 or "riservato" in nome:
        raise ValueError(f"pacchetto {nome!r}")
    ingressi, tar = f1_dati.file_pacchetto(nome)
    ident = f1_dati.verifica_file(dati, (ingressi, tar))
    manifest = json.loads((dati / "manifest.json").read_text(encoding="utf-8"))
    registrate = {f["file"]: f["sha256"] for f in manifest.get("file_chiave", ())}
    file_chiave = chiavi / nome / "chiave.jsonl"
    digest = provenance.sha256_file(file_chiave)
    if registrate.get(f"{nome}/chiave.jsonl") != digest:
        raise ValueError(f"{file_chiave}: sha256 {digest[:16]} diverso da file_chiave del manifest")
    rows = D.ingressi_valutazione(dati / ingressi)
    key = D.leggi_jsonl(file_chiave)
    per_id = {r["id"]: r for r in rows}
    diverse = [k["id"] for k in key if k["id"] not in per_id or per_id[k["id"]]["immagine"] != k["immagine"]
               or per_id[k["id"]]["domanda"] != k["domanda"]]
    if diverse or len(key) != len(rows):
        raise ValueError(f"{nome}: chiave e ingressi diversi ({len(key)} contro {len(rows)} righe, {diverse[:5]})")
    return {"ingressi": rows, "chiave": key, "tar": dati / tar,
            "identita": {**ident, "chiave": {"file": str(file_chiave), "sha256": digest}}}


def cmd_campione(args) -> int:
    from limite_vl import pilota1_dati as D

    t0 = time.time()
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    pacchetti = {p: leggi_pacchetto(p, args.dati, args.chiavi) for p in pacchetti_campione()}
    lungo = next(s for s in STRATI if s[0] == STRATO_LUNGO)
    righe_lunghe = [r for r in pacchetti[lungo[1]]["chiave"] if r.get(lungo[2]) == lungo[3]]
    imm = D.immagini_tar(pacchetti[lungo[1]]["tar"], {r["immagine"] for r in righe_lunghe})
    griglie = {p: {} for p in pacchetti}
    griglie[lungo[1]] = {r["id"]: FA.patch_png(imm[r["immagine"]]) for r in righe_lunghe}
    elenco = scegli_campione({p: v["chiave"] for p, v in pacchetti.items()}, griglie)
    controlli = {}
    for p, v in pacchetti.items():
        scelte = [e for e in elenco if e["pacchetto"] == p]
        imgs = D.immagini_tar(v["tar"], {e["immagine"] for e in scelte})
        for e in scelte:
            data = imgs[e["immagine"]]
            controlli.setdefault("sha256_immagini_uguali_alla_chiave", True)
            controlli["sha256_immagini_uguali_alla_chiave"] &= D.sha256_bytes(data) == e["sha256"]
            e["griglia"] = list(FA.patch_png(data))
    conteggi = {s[0]: sum(e["strato"] == s[0] for e in elenco) for s in STRATI}
    controlli["conteggi_degli_strati"] = conteggi == {s[0]: s[4] for s in STRATI}
    controlli["nessuna_riga_del_riservato"] = not any(riservato(e) for e in elenco)
    per_id = {(p, r["id"]): r for p, v in pacchetti.items() for r in v["chiave"]}
    controlli["risposte_di_riferimento_testuali_non_vuote"] = all(
        isinstance(per_id[e["pacchetto"], e["id"]].get("risposta"), str) and per_id[e["pacchetto"], e["id"]]["risposta"].strip()
        for e in elenco)
    controlli["grafico_piu_lungo_di_plotqa_incluso"] = any(
        e["strato"] == STRATO_LUNGO and tuple(e["griglia"]) == max(griglie[lungo[1]].values(), key=lambda g: g[0] * g[1])
        for e in elenco)
    res = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT), "seme": SEME_CAMPIONE,
           "regola": {"strati": [dict(zip(("strato", "pacchetto", "campo", "valore", "esempi"), s)) for s in STRATI],
                      "strato_lungo": STRATO_LUNGO, "funzione": "scripts/f1_architetture_diagnosi.py:scegli_campione"},
           "pacchetti": {p: v["identita"] for p, v in pacchetti.items()}, "conteggi": conteggi, "esempi": len(elenco),
           "elenco": elenco, "controlli": controlli,
           "esito": "conforme" if all(controlli.values()) else "non conforme", "durata_s": round(time.time() - t0, 1)}
    provenance.write_new_json(args.out / "campione.json", res)
    print(f"ESITO: {res['esito']} ({len(elenco)} esempi, {res['durata_s']} s) -> {args.out / 'campione.json'}", flush=True)
    return 0 if res["esito"] == "conforme" else 1


# ---------------------------------------------------------------- strumenti di misura

class Strumenti:
    """Hook di misura su un modello già costruito, per un forward. Spegne i rami di `spenti` sostituendo la loro uscita
    con zeri (contributo +0 nel punto della somma, stessi pesi e stessa passata del ViT) e registra: uscita del
    principale, uscita di ogni ramo prima dello spegnimento, embedding scritto (dopo l'hook degli embedding del modello)
    e, per ogni blocco di reiniezione, l'uscita del blocco prima e dopo gli hook del modello."""

    def __init__(self, model, spenti=()):
        self.model, self.spenti = model, set(spenti)
        self.cat: dict = {"principale": [], "rami": {b: [] for b, _ in model.aux}, "emb": None, "prima": {}, "dopo": {}}
        self.hooks: list = []

    def __enter__(self):
        import torch

        from limite_vl.modeling import AUX_INPUT

        m, cat = self.model, self.cat
        self.hooks.append(m.projector.register_forward_hook(lambda mod, a, o: cat["principale"].append(o.detach().clone())))
        for b, _ in m.aux:
            def ramo(mod, a, o, b=b):
                cat["rami"][b].append(o.detach().clone())
                return torch.zeros_like(o) if b in self.spenti else None
            self.hooks.append(m.aux_projectors[str(b)].register_forward_hook(ramo))
        self.hooks.append(m.language_model.get_input_embeddings().register_forward_hook(
            lambda mod, a, o: cat.__setitem__("emb", o.detach().clone())))
        layers = m.language_model.model.layers
        for _, d in m.aux:
            if d != AUX_INPUT:
                self.hooks.append(layers[d].register_forward_hook(
                    lambda mod, a, o, d=d: cat["prima"].__setitem__(d, o[0].detach().clone()), prepend=True))
                self.hooks.append(layers[d].register_forward_hook(
                    lambda mod, a, o, d=d: cat["dopo"].__setitem__(d, o[0].detach().clone())))
        return self

    def __exit__(self, *exc):
        for h in self.hooks:
            h.remove()
        self.hooks = []
        return False


def unico(pezzi: list, nome: str):
    if len(pezzi) != 1:
        raise RuntimeError(f"{nome}: {len(pezzi)} chiamate nel forward, attesa una (un'immagine per esempio)")
    return pezzi[0]


def somma_fusi(principale, rami: dict, fusi: list[int]):
    """La somma di encode_visual: principale più i rami fusi, in float32, nell'ordine dei rami del modello."""
    f = principale
    for b in fusi:
        f = f + rami[b]
    return f


def rms(t) -> float:
    return float(t.float().pow(2).mean().sqrt()) if t.numel() else 0.0


def forward_misurato(model, batch: dict, pos, spenti=()) -> dict:
    """Un forward senza gradiente in eval() con gli strumenti: logit float32 delle posizioni `pos` (riga 0), stato finale
    in quelle posizioni, catture e reiniezioni applicate."""
    import torch

    if any(m.training for m in model.modules()):  # eval() di Violetto ricalcola i pesi scalati: solo se serve
        model.eval()
    model.reinjection_log.clear()
    with torch.no_grad(), Strumenti(model, spenti) as s:
        out = model(**batch)
        hidden = out.hidden_states[:, pos]
        logits = model.logits(hidden).float()[0]
    return {"logit": logits, "stato_finale": hidden[0].float(), "cat": s.cat, "reiniezioni": list(model.reinjection_log)}


def aggiornamento(stato, r, modo: str):
    """Ciò che la reiniezione aggiunge allo stato (float32) prima dell'arrotondamento: r nella somma diretta,
    rms(stato) · r lungo i canali di ogni token nella modalità "rms". Riscritto qui, indipendente da
    modeling.reinjection_sum, per ricostruire la somma."""
    s = stato.float()
    if modo == "rms":
        return s.pow(2).mean(dim=-1, keepdim=True).sqrt() * r.float()
    if modo != "diretta":
        raise ValueError(modo)
    return r.float()


def misure_somma(model, cat: dict, img, dtype) -> dict:
    """Per ramo, nel forward con tutti i rami accesi: RMS del contributo e dello stato nel punto della somma, rapporto,
    elementi e posizioni che cambiano dopo l'arrotondamento al dtype del decoder, RMS della differenza scritta e sua
    quota del contributo; coerente = la ricostruzione coincide bit per bit con lo stato scritto dal modello. Nella
    reiniezione il contributo è l'aggiornamento (aggiornamento(): r, oppure rms(h) · r in modalità "rms"): rms_ramo è
    l'uscita grezza del ramo, rms_aggiornamento ciò che si somma, quota_scritta = rms_scritta / rms_aggiornamento."""
    import torch

    from limite_vl.modeling import AUX_INPUT

    p = unico(cat["principale"], "proiettore principale").float()
    rami = {b: unico(cat["rami"][b], f"ramo {b}").float() for b, _ in model.aux}
    fusi = [b for b, d in model.aux if d == AUX_INPUT]
    modo = model.config.aux_reinjection
    emb_img = cat["emb"][img]
    out = {}
    for b, d in model.aux:
        r = rami[b]
        if d == AUX_INPUT:
            stato = p
            agg = r
            con = somma_fusi(p, rami, fusi).to(dtype)
            senza = somma_fusi(p, rami, [c for c in fusi if c != b]).to(dtype)
            coerente = bool(torch.equal(con, emb_img))
        else:
            senza, con = cat["prima"][d][img], cat["dopo"][d][img]
            stato = senza.float()
            agg = aggiornamento(stato, r, modo)
            coerente = bool(torch.equal(con, (stato + agg).to(dtype)))
        cambiati = con != senza
        diff = con.float() - senza.float()
        r_rms, a_rms, s_rms, w_rms = rms(r), rms(agg), rms(stato), rms(diff)
        out[str(b)] = {"inserimento": d, "modalita": "fusione" if d == AUX_INPUT else modo, "posizioni": int(r.shape[0]),
                       "rms_ramo": r_rms, "rms_aggiornamento": a_rms, "rms_stato": s_rms,
                       "rapporto": r_rms / s_rms if s_rms else None,
                       "rapporto_aggiornamento": a_rms / s_rms if s_rms else None,
                       "elementi": int(cambiati.numel()), "elementi_cambiati": int(cambiati.sum()),
                       "frazione_elementi_cambiati": int(cambiati.sum()) / cambiati.numel(),
                       "posizioni_con_cambiamenti": int(cambiati.any(-1).sum()),
                       "elementi_cambiati_con_stato_nullo": int((cambiati & (senza == 0)).sum()), "rms_scritta": w_rms,
                       "quota_scritta": w_rms / a_rms if a_rms else None, "coerente": coerente}
    return out


def confronta_logit(rif, alt, target, stato_rif, stato_alt) -> dict:
    """alt contro rif sulle posizioni della risposta: Δ = alt − rif. delta_loss > 0: la condizione alt peggiora la loss
    rispetto a rif (spegnere il ramo fa male, cioè il ramo aiuta in quell'esempio)."""
    import torch
    import torch.nn.functional as F

    d = alt - rif
    lp_r, lp_a = F.log_softmax(rif, -1), F.log_softmax(alt, -1)
    nll_r = -lp_r.gather(-1, target[:, None])[:, 0]
    nll_a = -lp_a.gather(-1, target[:, None])[:, 0]
    kl = (lp_r.exp() * (lp_r - lp_a)).sum(-1).clamp(min=0)
    ds = stato_alt - stato_rif
    return {"uguali": bool(torch.equal(rif, alt)), "max_abs": float(d.abs().max()), "rms": rms(d),
            "posizioni": int(d.shape[0]), "posizioni_cambiate": int((d != 0).any(-1).sum()),
            "top1_cambiati": int((rif.argmax(-1) != alt.argmax(-1)).sum()),
            "corretti_rif": int((rif.argmax(-1) == target).sum()), "corretti": int((alt.argmax(-1) == target).sum()),
            "loss_rif": float(nll_r.mean()), "loss": float(nll_a.mean()), "delta_loss": float((nll_a - nll_r).mean()),
            "max_abs_delta_nll": float((nll_a - nll_r).abs().max()), "kl_medio": float(kl.mean()),
            "kl_max": float(kl.max()), "stato_finale_relativo": rms(ds) / rms(stato_rif) if rms(stato_rif) else None}


def condizioni(model) -> list[tuple[str, frozenset]]:
    rami = [b for b, _ in model.aux]
    return ([(c, frozenset()) for c in CONDIZIONI_BASE] + [(f"spento_{b}", frozenset({b})) for b in rami]
            + [("tutti_spenti", frozenset(rami))])


def misura_esempio(model, batch: dict, dtype) -> dict:
    """Tutte le condizioni su un esempio (batch a una riga, senza labels nel forward): misure nel punto della somma,
    confronti dei logit con tutti_accesi e controlli dell'interruttore."""
    import torch

    from limite_vl.modeling import AUX_INPUT
    from limite_vl.processing import IGNORE, IMAGE_PAD_ID

    labels = batch["labels"][0]
    pos = (labels[1:] != IGNORE).nonzero()[:, 0]
    target = labels[pos + 1]
    ingresso = {k: v for k, v in batch.items() if k != "labels"}
    img = batch["input_ids"] == IMAGE_PAD_ID
    rein = sorted(d for _, d in model.aux if d != AUX_INPUT)
    fusi = [b for b, d in model.aux if d == AUX_INPUT]
    runs = {nome: forward_misurato(model, ingresso, pos, spenti) for nome, spenti in condizioni(model)}
    on = runs["tutti_accesi"]
    rec: dict = {"token": int(batch["input_ids"].shape[1]), "token_immagine": int(img.sum()), "token_risposta": int(pos.numel()),
                 "padding": 0, "somma": misure_somma(model, on["cat"], img, dtype), "condizioni": {}, "controlli": {}}
    ctrl = rec["controlli"]
    ctrl["una_reiniezione_per_blocco_e_forward"] = all(sorted(l for l, _ in r["reiniezioni"]) == rein for r in runs.values())
    ctrl["ricostruzione_della_somma_coerente"] = all(v["coerente"] for v in rec["somma"].values())
    for nome, spenti in condizioni(model):
        if nome == "tutti_accesi":
            continue
        r = runs[nome]
        rec["condizioni"][nome] = confronta_logit(on["logit"], r["logit"], target, on["stato_finale"], r["stato_finale"])
        c = r["cat"]
        # stessa passata: stesso principale e stesso residuo prodotto da ogni ramo, anche da quelli spenti
        ok = torch.equal(unico(c["principale"], "principale"), unico(on["cat"]["principale"], "principale")) and all(
            torch.equal(unico(c["rami"][b], f"ramo {b}"), unico(on["cat"]["rami"][b], f"ramo {b}")) for b, _ in model.aux)
        p = unico(c["principale"], "principale").float()
        rami = {b: unico(c["rami"][b], f"ramo {b}").float() for b, _ in model.aux}
        attesa = somma_fusi(p, rami, [b for b in fusi if b not in spenti]).to(dtype)
        ok = ok and torch.equal(c["emb"][img], attesa)  # embedding scritto: principale e soli fusi accesi
        if not any(b in spenti for b in fusi):
            ok = ok and torch.equal(c["emb"], on["cat"]["emb"])  # nessun fuso spento: stesso ingresso del decoder
        for b, d in model.aux:
            if d == AUX_INPUT:
                continue
            prima, dopo = c["prima"][d][img], c["dopo"][d][img]
            if b in spenti:
                ok = ok and torch.equal(prima, dopo)  # il ramo spento non scrive nulla
            else:
                ok = ok and torch.equal(dopo, (prima.float() + aggiornamento(prima, rami[b], model.config.aux_reinjection))
                                        .to(dtype))
            primo_cambio = min([dd for bb, dd in model.aux if bb in spenti and dd != AUX_INPUT], default=None)
            if not any(bb in spenti for bb in fusi) and (primo_cambio is None or d <= primo_cambio):
                ok = ok and torch.equal(c["prima"][d], on["cat"]["prima"][d])  # stato prima del punto invariato
        ctrl[f"interruttore_{nome}"] = bool(ok)
    rip = rec["condizioni"]["ripetizione"]
    rec["ripetizione_identica"] = rip["uguali"] and rip["max_abs"] == 0.0
    return rec


# ---------------------------------------------------------------- riassunto

def quantili(valori: list[float]) -> dict:
    import numpy as np

    v = [x for x in valori if x is not None]
    if not v:
        return {"n": 0}
    a = np.asarray(v, dtype=np.float64)
    q25, q50, q75 = np.percentile(a, [25, 50, 75])
    return {"n": len(v), "mediana": float(q50), "q25": float(q25), "q75": float(q75), "min": float(a.min()),
            "max": float(a.max()), "media": float(a.mean())}


def riassumi_condizione(recs: list[dict], nome: str) -> dict:
    """Effetto di una condizione sui logit nel campione: Δ loss (media, quantili, verso), esempio dominante, top-1."""
    righe = [(r["id"], r["condizioni"][nome]) for r in recs]
    dl = [c["delta_loss"] for _, c in righe]
    tot = sum(abs(x) for x in dl)
    dom_id, dom = max(righe, key=lambda ic: abs(ic[1]["delta_loss"]))
    return {"delta_loss": quantili(dl),
            "esempi_peggiorano_spegnendo": sum(x > 0 for x in dl), "esempi_migliorano_spegnendo": sum(x < 0 for x in dl),
            "esempi_invariati": sum(x == 0 for x in dl),
            "esempi_con_logit_diversi": sum(not c["uguali"] for _, c in righe),
            "posizioni_cambiate": sum(c["posizioni_cambiate"] for _, c in righe),
            "posizioni": sum(c["posizioni"] for _, c in righe),
            "top1_cambiati": sum(c["top1_cambiati"] for _, c in righe),
            "corretti_rif": sum(c["corretti_rif"] for _, c in righe), "corretti": sum(c["corretti"] for _, c in righe),
            "max_abs_logit": quantili([c["max_abs"] for _, c in righe]), "rms_logit": quantili([c["rms"] for _, c in righe]),
            "kl_medio": quantili([c["kl_medio"] for _, c in righe]),
            "stato_finale_relativo": quantili([c["stato_finale_relativo"] for _, c in righe]),
            "esempio_dominante": {"id": dom_id, "delta_loss": dom["delta_loss"],
                                  "quota_della_somma_dei_moduli": abs(dom["delta_loss"]) / tot if tot else None},
            "delta_loss_media_senza_dominante": (sum(dl) - dom["delta_loss"]) / (len(dl) - 1) if len(dl) > 1 else None}


def riassumi_variante(recs: list[dict]) -> dict:
    rami = sorted(recs[0]["somma"], key=int)
    somma = {}
    for b in rami:
        vals = [r["somma"][b] for r in recs]
        somma[b] = {"inserimento": vals[0]["inserimento"],
                    "modalita": vals[0].get("modalita"),
                    **{k: quantili([v.get(k) for v in vals]) for k in ("rms_ramo", "rms_aggiornamento", "rms_stato",
                                                                       "rapporto", "rapporto_aggiornamento",
                                                                       "frazione_elementi_cambiati", "rms_scritta",
                                                                       "quota_scritta")},
                    "esempi_senza_alcun_elemento_cambiato": sum(v["frazione_elementi_cambiati"] == 0 for v in vals)}
    return {"esempi": len(recs), "somma": somma,
            "condizioni": {n: riassumi_condizione(recs, n) for n in recs[0]["condizioni"]},
            "ripetizione_identica_in_tutti": all(r["ripetizione_identica"] for r in recs),
            "secondi_per_esempio": quantili([r["secondi"] for r in recs])}


# ---------------------------------------------------------------- diagnosi

def verifica_campione(campione: dict, pacchetti: dict) -> dict:
    """Le righe registrate esistono ancora con gli stessi campi nella chiave (stessi file del manifest)."""
    errori = []
    for e in campione["elenco"]:
        key = {r["id"]: r for r in pacchetti[e["pacchetto"]]["chiave"]}.get(e["id"])
        if key is None or any(key.get(c) != e[c] for c in CAMPI_CAMPIONE[2:-1]) or riservato(e):
            errori.append(e["id"])
    ident = all(pacchetti[p]["identita"]["file"] == v["file"] and pacchetti[p]["identita"]["chiave"]["sha256"]
                == v["chiave"]["sha256"] for p, v in campione["pacchetti"].items())
    return {"righe_uguali_alla_chiave": not errori, "errori": errori, "file_uguali_al_campione": ident}


def impronta_adapter(model) -> str:
    """Impronta sintetica dei tensori dell'adapter (principale, delimitatori, rami), per controllare che la diagnosi non
    li modifichi."""
    import hashlib

    import torch

    import pilota1_addestramento as trainer

    return trainer.impronta_sintetica({k: hashlib.sha256(v.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8)
                                                         .numpy().tobytes()).hexdigest()
                                       for k, v in model.adapter_state_dict().items()})


def nll_tutti_accesi(model, batch: dict) -> float:
    """NLL media sui token della risposta (EOS incluso) con tutti i rami accesi: lo stesso forward e la stessa
    funzione (confronta_logit, loss_rif) di misura_esempio."""
    from limite_vl.processing import IGNORE

    labels = batch["labels"][0]
    pos = (labels[1:] != IGNORE).nonzero()[:, 0]
    target = labels[pos + 1]
    on = forward_misurato(model, {k: v for k, v in batch.items() if k != "labels"}, pos)
    return confronta_logit(on["logit"], on["logit"], target, on["stato_finale"], on["stato_finale"])["loss_rif"]


def cartella_checkpoint(collaudo: Path, x: str, passo: int) -> Path:
    return collaudo / "trainer" / x / "checkpoint" / f"passo-{passo:06d}"


def cmd_diagnosi(args, device=None) -> int:
    import torch

    import pilota1_addestramento as trainer
    from limite_vl import pilota1_dati as D
    from limite_vl.modeling import ADAPTER_CONFIG, ADAPTER_WEIGHTS

    t0 = time.time()
    device = torch.device("cpu") if device is None else torch.device(device)
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    serie = getattr(args, "serie", None) or FA.NOME_LN
    modo, ammesse = SERIE_DIAGNOSI[serie]
    varianti = tuple(args.varianti or ammesse)
    if not set(varianti) <= set(ammesse):
        raise ValueError(f"serie {serie}: varianti ammesse {ammesse}, richieste {varianti}")
    diretto = getattr(args, "riproduci_diretto", None)
    res: dict = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT),
                 "versioni": {"torch": torch.__version__}, "dispositivo": str(device), "thread": torch.get_num_threads(),
                 "serie": serie, "modalita_reiniezione": modo, "passo": args.passo, "varianti": list(varianti),
                 "riproduzione_diretta": str(diretto) if diretto else None,
                 "convenzioni": {"delta_loss": "loss media per token della condizione − tutti_accesi; > 0 = spegnere "
                                               "il ramo peggiora, cioè il ramo aiuta in quell'esempio",
                                 "spegnimento": "uscita del ramo sostituita da zeri: contributo +0 nel punto della somma",
                                 "posizioni_della_risposta": "da quella che predice il primo token a quella che predice "
                                                             "<|endoftext|>", "batch": 1, "padding": 0}}
    controlli: dict[str, bool] = {}
    try:
        cfgs = {x: trainer.carica_config(args.configs / FA.nome_config(x, serie)) for x in varianti}
        res["config"] = {x: {"file": str(args.configs / FA.nome_config(x, serie)),
                             "sha256": provenance.sha256_file(args.configs / FA.nome_config(x, serie))} for x in varianti}
        controlli["config_della_serie_2" if serie == FA.NOME_LN else "config_della_serie_rms"] = all(
            c["projector_input_norm"] == FA.NORM_SERIE[FA.NOME_LN] and c["rami_ausiliari"] == FA.rami_json(x)
            and c["vision_feature_block"] == FA.VARIANTI[x][0] and c.get("reiniezione", "diretta") == modo
            for x, c in cfgs.items())
        cfgs_d = {}
        if diretto:  # config della serie 2 e checkpoint del collaudo a somma diretta, per la NLL riottenuta
            cfgs_d = {x: trainer.carica_config(args.configs / FA.nome_config(x, FA.NOME_LN)) for x in varianti}
            ck_d = {x: cartella_checkpoint(diretto, x, args.passo) for x in varianti}
            res["checkpoint_diretti"] = {x: {"cartella": str(d), "vl_adapter_sha256": provenance.sha256_file(d / ADAPTER_WEIGHTS)}
                                         for x, d in ck_d.items()}
        contratti = {c["contratto"] for c in cfgs.values()}
        if len(contratti) != 1:
            raise ValueError(f"contratti diversi: {contratti}")
        contratto = contratti.pop()
        ck = {x: cartella_checkpoint(args.collaudo, x, args.passo) for x in varianti}
        res["checkpoint"] = {}
        for x, d in ck.items():
            ultimo = (d.parent / "ULTIMO").read_text(encoding="utf-8").strip()
            vc = json.loads((d / ADAPTER_CONFIG).read_text(encoding="utf-8"))
            res["checkpoint"][x] = {"cartella": str(d), "ultimo": ultimo,
                                    "vl_adapter_sha256": provenance.sha256_file(d / ADAPTER_WEIGHTS),
                                    "vl_config_sha256": provenance.sha256_file(d / ADAPTER_CONFIG),
                                    "vl_config_rami": vc.get("vision_aux"), "vl_config_norm": vc.get("projector_input_norm"),
                                    "vl_config_blocco": vc.get("vision_feature_block"),
                                    "vl_config_reiniezione": vc.get("aux_reinjection", "diretta")}
            controlli[f"{x}_checkpoint_del_passo_{args.passo}_ultimo_e_della_variante"] = (
                ultimo == d.name and vc.get("vision_aux") == FA.rami_json(x)
                and vc.get("projector_input_norm") == FA.NORM_SERIE[FA.NOME_LN]
                and vc.get("vision_feature_block") == FA.VARIANTI[x][0]
                and vc.get("aux_reinjection", "diretta") == modo)

        campione = json.loads(args.campione.read_text(encoding="utf-8"))
        pacchetti = {p: leggi_pacchetto(p, args.dati, args.chiavi) for p in campione["pacchetti"]}
        ver = verifica_campione(campione, pacchetti)
        res["campione"] = {"file": str(args.campione), "sha256": provenance.sha256_file(args.campione),
                           "job": campione.get("job_id"), "seme": campione.get("seme"), "esempi": len(campione["elenco"]),
                           "conteggi": campione.get("conteggi"), "verifica": ver}
        controlli["campione_registrato_conforme_e_uguale_alle_chiavi"] = (
            campione.get("esito") == "conforme" and ver["righe_uguali_alla_chiave"] and ver["file_uguali_al_campione"])
        immagini: dict[tuple[str, str], bytes] = {}
        for p, v in pacchetti.items():
            scelte = [e for e in campione["elenco"] if e["pacchetto"] == p]
            imgs = D.immagini_tar(v["tar"], {e["immagine"] for e in scelte})
            for e in scelte:
                immagini[p, e["id"]] = imgs[e["immagine"]]
        controlli["immagini_uguali_alla_chiave"] = all(D.sha256_bytes(immagini[e["pacchetto"], e["id"]]) == e["sha256"]
                                                       for e in campione["elenco"])
        per_id = {(p, r["id"]): r for p, v in pacchetti.items() for r in v["chiave"]}

        # encoder e decoder una volta (dal checkpoint della prima variante), poi un modello per variante sugli stessi
        model0, processor, info = trainer.modello_reale(cfgs[varianti[0]], device, adapter=ck[varianti[0]])
        lm, vision = model0.language_model, model0.vision
        model0.remove_hooks()
        del model0
        res["modello"] = info
        percorsi = (info.get("violetto", "-"), info.get("snapshot_encoder", "-"))
        dtype = next(lm.parameters()).dtype
        res["dtype_decoder"] = str(dtype)
        backbone = {k: trainer.impronta_sintetica(trainer.impronta(m)) for k, m in (("vision", vision), ("language_model", lm))}

        esempi = []
        for e in campione["elenco"]:
            k = per_id[e["pacchetto"], e["id"]]
            ex = D.esempio(processor, immagini[e["pacchetto"], e["id"]], k["domanda"], k["risposta"], contratto)
            esempi.append((e, FA.lotto_su(trainer.collate([ex]), device)))

        res["per_variante"] = {}
        with open(args.out / "esempi.jsonl", "w", encoding="utf-8") as fh:
            for x in varianti:
                riprodotte = {}
                if diretto:  # NLL a tutti i rami accesi del checkpoint a somma diretta, stesso percorso
                    m_d = FA.costruisci(cfgs_d[x], lm, vision, device, adapter=ck_d[x], controlla_blocco=True,
                                        percorsi=percorsi)
                    controlli[f"{x}_riproduzione_sul_modello_a_somma_diretta"] = m_d.config.aux_reinjection == "diretta"
                    for e, batch in esempi:
                        riprodotte[e["pacchetto"], e["id"]] = nll_tutti_accesi(m_d, batch)
                    m_d.remove_hooks()
                    del m_d
                model = FA.costruisci(cfgs[x], lm, vision, device, adapter=ck[x], controlla_blocco=True, percorsi=percorsi)
                controlli[f"{x}_modello_con_la_reiniezione_della_serie"] = model.config.aux_reinjection == modo
                adapter_prima = impronta_adapter(model)
                recs = []
                for i, (e, batch) in enumerate(esempi):
                    t1 = time.time()
                    rec = {"variante": x, "id": e["id"], "pacchetto": e["pacchetto"], "strato": e["strato"],
                           "griglia": e["griglia"], **misura_esempio(model, batch, dtype)}
                    if diretto:
                        rec["riproduzione_diretta"] = {"loss": riprodotte[e["pacchetto"], e["id"]],
                                                       "checkpoint": str(ck_d[x])}
                    rec["secondi"] = round(time.time() - t1, 2)
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    recs.append(rec)
                    tl = rec["condizioni"]["tutti_spenti"]
                    print(f"{x} {i + 1}/{len(esempi)} {e['id']} {e['strato']}: token {rec['token']}, Δloss tutti spenti "
                          f"{tl['delta_loss']:+.3e}, max|Δlogit| {tl['max_abs']:.3e}, {rec['secondi']} s", flush=True)
                adapter_dopo = impronta_adapter(model)
                model.remove_hooks()
                del model
                pv = riassumi_variante(recs)
                pv["principale"], pv["rami_ausiliari"] = FA.VARIANTI[x][0], FA.rami_json(x)
                res["per_variante"][x] = pv
                controlli[f"{x}_interruttore_solo_nel_punto_della_somma"] = all(
                    all(v for k, v in r["controlli"].items() if k.startswith("interruttore_")) for r in recs)
                controlli[f"{x}_ricostruzione_della_somma_coerente"] = all(
                    r["controlli"]["ricostruzione_della_somma_coerente"] for r in recs)
                controlli[f"{x}_una_reiniezione_per_blocco_e_forward"] = all(
                    r["controlli"]["una_reiniezione_per_blocco_e_forward"] for r in recs)
                pv["impronta_adapter"] = adapter_prima
                controlli[f"{x}_adapter_invariato"] = adapter_prima == adapter_dopo
        dopo = {k: trainer.impronta_sintetica(trainer.impronta(m)) for k, m in (("vision", vision), ("language_model", lm))}
        controlli["encoder_e_decoder_invariati"] = dopo == backbone
    except Exception as exc:  # noqa: BLE001 - l'errore va nel record
        import traceback

        res["errore"] = f"{type(exc).__name__}: {exc}"
        res["traceback"] = traceback.format_exc()
        print(res["traceback"], flush=True)
    res["controlli"] = controlli
    res["durata_s"] = round(time.time() - t0, 1)
    res["esito"] = "conforme" if controlli and all(controlli.values()) and "errore" not in res else "non conforme"
    provenance.write_new_json(args.out / "diagnosi.json", res)
    print(f"ESITO: {res['esito']} ({res['durata_s']} s) -> {args.out}", flush=True)
    if res["esito"] != "conforme":
        print("controlli falliti:", [k for k, v in controlli.items() if not v], flush=True)
    return 0 if res["esito"] == "conforme" else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("campione", help="campione di sviluppo con seme fisso (CPU)")
    c.add_argument("--dati", type=Path, required=True, help="data/f1/mm-1")
    c.add_argument("--chiavi", type=Path, required=True, help="data/f1/mm-1-chiave")
    c.add_argument("--out", type=Path, required=True)
    d = sub.add_parser("diagnosi", help="diagnosi dei rami sui checkpoint del collaudo (CPU)")
    d.add_argument("--configs", type=Path, required=True, help="config/runs")
    d.add_argument("--collaudo", type=Path, required=True, help="outputs/f1-architetture-2/collaudo-32113")
    d.add_argument("--campione", type=Path, required=True, help="campione registrato (config/diagnosi/...)")
    d.add_argument("--dati", type=Path, required=True)
    d.add_argument("--chiavi", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--passo", type=int, default=PASSO_DIAGNOSI)
    d.add_argument("--serie", default=FA.NOME_LN, choices=sorted(SERIE_DIAGNOSI))
    d.add_argument("--varianti", nargs="+", default=None, choices=list(VARIANTI_DIAGNOSI),
                   help="default: tutte quelle della serie (B, C, E, F; C e F per la serie RMS)")
    d.add_argument("--riproduci-diretto", type=Path, default=None,
                   help="collaudo a somma diretta (32113): NLL a tutti i rami accesi dei suoi checkpoint nello stesso job")
    args = ap.parse_args(argv)
    return {"campione": cmd_campione, "diagnosi": cmd_diagnosi}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
