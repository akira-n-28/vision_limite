"""Funzioni diagnostiche condivise delle sei architetture F1 A–F (docs/SCHEDA_PILOTA_1.md §§18-19), senza riga di
comando.

Varianti (config/runs/f1-architetture-1-<X>.json; f1-architetture-2-<X>.json con la LayerNorm per patch con γ e β
appresi; blocchi indicizzati da zero):
- A: principale 24 da solo;
- B: principale 24 con gli ausiliari 8 e 16 sommati all'ingresso;
- C: principale 24 all'ingresso, ausiliario 8 dopo il blocco 0 del decoder e 16 dopo il blocco 1;
- D: principale 26 da solo;
- E: principale 26 con gli ausiliari 8, 16 e 24 sommati all'ingresso;
- F: principale 26 all'ingresso, ausiliari 8, 16 e 24 dopo i blocchi 0, 1 e 2 del decoder.
Ausiliari: uscita del blocco (hidden_states[k + 1]), LayerNorm per patch, 2×2, MLP con GELU, seconda matrice e bias
d'uscita a zero all'inizio, somma sulle sole posizioni immagine (limite_vl.modeling, VLConfig.vision_aux).

Contenuto: modello di una variante su encoder e decoder condivisi (costruisci); catture di un forward e confronto di due
tracce (x0, blocchi del decoder, tap del MUDD, logit), coerenza del MUDD ed estrazione in una passata del ViT;
perturbazione delle seconde matrici dei rami e suoi esiti attesi; logit e parità della generazione con la cache contro
il forward completo; analisi dei registri del trainer per passo (gradienti e aggiornamenti dei rami, γ e β, schedule);
esempi del lotto diagnostico. Le usano scripts/f1_architetture_diagnosi.py e i test, che le provano su CPU coi modelli
piccoli (tests/test_f1_architetture.py e le suite della diagnosi, della reiniezione riscalata e della serie 3).

Le dodici config delle serie 1 e 2 e i loro pesi iniziali restano registrati; i nuovi adapter iniziali si preparano
dalla ricetta col percorso comune (src/limite_vl/inizializzazione.py). I sottocomandi storici `inizializza` (adapter
iniziali delle sei varianti dai pesi del job 32045), `estendi` (pesi iniziali della serie 2 da quelli della serie 1, con
γ = 1 e β = 0), `configura` (le config delle due serie dalla ricetta) e `scala` (ampiezza degli stati nei punti della
somma di A e D, scheda §18.5, job 32111) si leggono alla revisione 8fff3c1, per esempio con
`git show 8fff3c1:scripts/f1_architetture.py`. Il collaudo GPU breve delle due serie (`collaudo`, job 32110 e 32113) e i
launcher slurm/f1_architetture_*.sbatch sono ritirati: si leggono alla revisione 3a7b6b1.
"""
from __future__ import annotations

import math
import sys
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

NOME = "f1-architetture-1"
NOME_LN = "f1-architetture-2"  # ricetta del 2026-12-04: LayerNorm per patch con γ e β appresi (scheda §19)
NORM_SERIE = {NOME: "layernorm", NOME_LN: "layernorm-affine"}
# variante -> (blocco del principale, rami ausiliari (blocco, inserimento))
VARIANTI = {
    "A": (24, ()),
    "B": (24, ((8, "ingresso"), (16, "ingresso"))),
    "C": (24, ((8, 0), (16, 1))),
    "D": (26, ()),
    "E": (26, ((8, "ingresso"), (16, "ingresso"), (24, "ingresso"))),
    "F": (26, ((8, 0), (16, 1), (24, 2))),
}
RIFERIMENTO = {"A": "A", "B": "A", "C": "A", "D": "D", "E": "D", "F": "D"}
PASSI = 3605
SITI_MUDD = {24: (0, 12, 24), 47: (0, 23, 47)}
SIGMA_PERTURBAZIONE = 0.02
SIGMA_CACHE = 0.1  # residui ben diversi da zero nel controllo della cache
SEME_PERTURBAZIONE = 7
TOLLERANZA_CACHE = 1.0  # |Δ logit| massima (logit dopo il softcap, 0..23; in bf16 l'ulp vale 0,125 sopra 16) fra cache e
# forward completo; si registra anche la stessa misura senza residui (termine di confronto numerico)
NUOVI_TOKEN_CACHE = 8
DOMANDA_TESTO = "What is 2 + 3?"


def rami_json(x: str) -> list[dict]:
    return [{"blocco_vit": b, "inserimento": d} for b, d in VARIANTI[x][1]]


def nome_config(x: str, serie: str = NOME) -> str:
    return f"{serie}-{x}.json"


# ---------------------------------------------------------------- modello di una variante

def costruisci(cfg: dict, lm, vision, device, adapter: Path | None = None, controlla_blocco: bool = True,
               percorsi: tuple[str, str] = ("-", "-")):
    """Modello della variante su encoder e decoder già caricati (condivisi), col seme della config come
    modello_reale; con adapter, load_adapter."""
    import torch

    import pilota1_addestramento as trainer
    from limite_vl.modeling import LimiteVLForConditionalGeneration

    torch.manual_seed(cfg["seme"])
    model = LimiteVLForConditionalGeneration(trainer.vl_config(cfg, *percorsi), lm, vision).to(device)
    trainer.controlla_modello(cfg, model)
    if adapter is not None:
        model.load_adapter(str(adapter), check_block=controlla_blocco)
    return model


# ---------------------------------------------------------------- catture e confronti (provati su CPU)

def imposta_modo(model, modo: str) -> None:
    if modo == "train":
        model.train()
        model.vision.eval()
    elif modo == "eval":
        model.eval()
    else:
        raise ValueError(modo)


def cattura(model, batch: dict, modo: str = "eval") -> dict:
    """Un forward senza gradiente con le catture su CPU: ingressi dell'encoder per gruppo, blocchi del ViT eseguiti,
    uscite dei blocchi dei rami e del principale, ingresso e uscita del proiettore e dei rami, embedding, per ogni
    blocco del decoder ingresso, uscita grezza (prima degli hook del modello) e uscita (dopo la reiniezione), tap
    ricevuti dal MUDD per sito, stati finali, logit (float32) e loss."""
    import torch

    from limite_vl.processing import IMAGE_PAD_ID

    imposta_modo(model, modo)
    dec = model.language_model.model
    vit = model.vision.encoder.layers
    blocchi_vit = sorted({b for b, _ in model.aux} | {model.vision_blocks - 1 if model.feature_block() is None
                                                      else model.feature_block()})
    cat: dict = {"ingressi": [], "blocchi_vit": [], "uscite_vit": {b: [] for b in blocchi_vit}, "proiettore_in": [],
                 "proiettore_out": [], "aux_in": {b: [] for b, _ in model.aux}, "aux_out": {b: [] for b, _ in model.aux},
                 "dec_in": {}, "dec_raw": {}, "dec_post": {}, "mudd": {}}

    def cpu(t):
        return t.detach().cpu().clone()

    hooks = [model.vision.register_forward_pre_hook(
        lambda m, a, k: cat["ingressi"].append({n: cpu(v) for n, v in k.items() if torch.is_tensor(v)}), with_kwargs=True)]
    for i, layer in enumerate(vit):
        def su_vit(m, a, o, i=i):
            cat["blocchi_vit"].append(i)
            if i in cat["uscite_vit"]:
                cat["uscite_vit"][i].append(cpu(o[0] if isinstance(o, tuple) else o))
        hooks.append(layer.register_forward_hook(su_vit))
    def su_proiettore(m, a, o):  # None: l'uscita resta quella del modulo
        cat["proiettore_in"].append(cpu(a[0]))
        cat["proiettore_out"].append(cpu(o))

    hooks.append(model.projector.register_forward_hook(su_proiettore))
    for b, _ in model.aux:
        def su_ramo(m, a, o, b=b):
            cat["aux_in"][b].append(cpu(a[0]))
            cat["aux_out"][b].append(cpu(o))
        hooks.append(model.aux_projectors[str(b)].register_forward_hook(su_ramo))
    hooks.append(model.language_model.get_input_embeddings().register_forward_hook(
        lambda m, a, o: cat.__setitem__("emb", cpu(o))))
    for i, layer in enumerate(dec.layers):
        hooks.append(layer.register_forward_pre_hook(lambda m, a, i=i: cat["dec_in"].__setitem__(i, cpu(a[0]))))
        hooks.append(layer.register_forward_hook(lambda m, a, o, i=i: cat["dec_raw"].__setitem__(i, cpu(o[0])),
                                                 prepend=True))
        hooks.append(layer.register_forward_hook(lambda m, a, o, i=i: cat["dec_post"].__setitem__(i, cpu(o[0]))))
    mudd = dec.mudd
    saved = {k: mudd.__dict__[k] for k in ("forward", "forward_pair") if k in mudd.__dict__}
    orig_forward, orig_pair = mudd.forward, mudd.forward_pair

    def registra(taps, layer_idx):
        if layer_idx not in cat["mudd"]:
            cat["mudd"][layer_idx] = [cpu(t) for t in taps]

    def forward(taps, current, layer_idx, **kw):
        registra(taps, layer_idx)
        return orig_forward(taps, current, layer_idx, **kw)

    def forward_pair(taps, current, layer_idx):
        registra(taps, layer_idx)
        return orig_pair(taps, current, layer_idx)

    mudd.forward, mudd.forward_pair = forward, forward_pair
    try:
        with torch.no_grad():
            out = model(**batch)
            logits = model.logits(out.hidden_states).float().cpu()
    finally:
        for h in hooks:
            h.remove()
        for k in ("forward", "forward_pair"):
            if k in saved:
                setattr(mudd, k, saved[k])
            else:
                mudd.__dict__.pop(k, None)
    cat.update(stati=cpu(out.hidden_states), logits=logits, loss=None if out.loss is None else cpu(out.loss),
               img_mask=(batch["input_ids"] == IMAGE_PAD_ID).cpu())
    return cat


def differenze(a, b, img) -> dict:
    """Uguaglianza bit per bit e differenze massime su posizioni immagine e testo di due tensori (B, T, ...)."""
    import torch

    ok = tuple(a.shape) == tuple(b.shape)
    if not ok:
        return {"uguali": False, "forme": [list(a.shape), list(b.shape)]}
    d = (a.float() - b.float()).abs_()
    diverse = (a != b).reshape(*a.shape[:2], -1).any(-1)
    norm = float(a.float().norm())
    return {"uguali": bool(torch.equal(a, b)),
            "max_immagine": float(d[img].max()) if bool(img.any()) else 0.0,
            "max_testo": float(d[~img].max()) if bool((~img).any()) else 0.0,
            "posizioni_immagine_diverse": int((diverse & img).sum()), "posizioni_testo_diverse": int((diverse & ~img).sum()),
            "relativa": float(d.norm()) / norm if norm else 0.0}


def confronta_tracce(rif: dict, nuova: dict) -> dict:
    """Stessi ingressi in due modelli (o lo stesso con una perturbazione): differenze in x0, per blocco del decoder
    (ingresso, uscita grezza, uscita), nei tap del MUDD per sito e nei logit; primo blocco con l'uscita diversa."""
    img = rif["img_mask"]
    n = len(rif["dec_in"])
    blocchi = {i: {"ingresso": differenze(rif["dec_in"][i], nuova["dec_in"][i], img),
                   "uscita_grezza": differenze(rif["dec_raw"][i], nuova["dec_raw"][i], img),
                   "uscita": differenze(rif["dec_post"][i], nuova["dec_post"][i], img)} for i in range(n)}
    mudd = {str(s): {f"x{t}": differenze(a, b, img) for t, a, b in zip(SITI_MUDD.get(s, range(len(rif["mudd"][s]))),
                                                                        rif["mudd"][s], nuova["mudd"][s])}
            for s in sorted(rif["mudd"])}
    return {"x0": blocchi[0]["ingresso"], "embedding": differenze(rif["emb"], nuova["emb"], img),
            "prima_uscita_diversa": next((i for i in range(n) if not blocchi[i]["uscita"]["uguali"]), None),
            "prima_uscita_grezza_diversa": next((i for i in range(n) if not blocchi[i]["uscita_grezza"]["uguali"]), None),
            "mudd": mudd, "logit": differenze(rif["logits"], nuova["logits"], img), "blocchi": blocchi}


def coerenza_mudd(cat: dict) -> dict:
    """Tap ricevuti dal MUDD uguali agli stati del decoder: sito 24 = [ingresso del blocco 0, uscita del blocco 11,
    uscita del blocco 23], sito 47 = [ingresso del blocco 0, uscita del blocco 22, uscita del blocco 46]."""
    import torch

    out = {}
    for site, taps in SITI_MUDD.items():
        if site not in cat["mudd"]:
            out[str(site)] = False
            continue
        want = [cat["dec_in"][0] if t == 0 else cat["dec_post"][t - 1] for t in taps]
        out[str(site)] = len(cat["mudd"][site]) == len(want) and all(torch.equal(a, b) for a, b in zip(cat["mudd"][site], want))
    out["siti"] = sorted(cat["mudd"])
    out["ok"] = all(v for k, v in out.items() if k != "siti") and out["siti"] == sorted(SITI_MUDD)
    return out


def estrazione_una_passata(model, cat: dict) -> dict:
    """Le feature richieste vengono da una passata: blocchi 0..principale eseguiti una volta per gruppo; ingresso di
    ogni ramo uguale a hidden_states[k + 1] dell'encoder intero e all'uscita catturata del blocco k; ingresso del
    proiettore uguale a post_layernorm(hidden_states[principale + 1]) (= last_hidden_state per l'ultimo blocco)."""
    import torch

    import f1_livello as FL

    n = model.vision_blocks
    main = n - 1 if model.feature_block() is None else model.feature_block()
    gruppi = len(cat["ingressi"])
    norm = model.vision.post_layernorm
    tf32 = model.config.vision_precision == "tf32"
    eq_aux, eq_aux_cat, eq_main, eq_last = [], [], [], []
    for g, ingressi in enumerate(cat["ingressi"]):
        ref = FL.encoder_intero(model.vision, ingressi, tf32)
        hs = ref.hidden_states
        for b, _ in model.aux:
            eq_aux.append(FL.uguali(hs[b + 1].cpu(), cat["aux_in"][b][g]))
            eq_aux_cat.append(FL.uguali(cat["uscite_vit"][b][g], cat["aux_in"][b][g]))
        with torch.no_grad():
            eq_main.append(FL.uguali(norm(hs[main + 1]).cpu(), cat["proiettore_in"][g]))
            eq_last.append(FL.uguali(norm(hs[n]).cpu(), ref.last_hidden_state.cpu()))
        del ref, hs
    out = {"principale": main, "rami": [b for b, _ in model.aux], "gruppi": gruppi,
           "blocchi_eseguiti_una_volta_0_fino_al_principale": cat["blocchi_vit"] == list(range(main + 1)) * gruppi,
           "ingresso_dei_rami_uguale_hidden_states_k_piu_1": all(eq_aux) if model.aux else True,
           "ingresso_dei_rami_uguale_uscita_catturata_del_blocco": all(eq_aux_cat) if model.aux else True,
           "ingresso_del_principale_uguale_post_layernorm": all(eq_main),
           "post_layernorm_ultimo_uguale_last_hidden_state": all(eq_last),
           "encoder_intero_dopo_il_forward": len(model.vision.encoder.layers) == n,
           "rami_in_ogni_gruppo": all(len(cat["aux_in"][b]) == gruppi for b, _ in model.aux)}
    out["ok"] = all(v for v in out.values() if isinstance(v, bool))
    return out


@contextmanager
def perturbato(model, blocchi, sigma: float = SIGMA_PERTURBAZIONE, seme: int = SEME_PERTURBAZIONE):
    """Seconda matrice dei rami dati N(0, σ²) (generatore CPU col seme seme·100 + blocco), poi i valori di prima."""
    import torch

    saved = {}
    with torch.no_grad():
        for b in blocchi:
            w = model.aux_projectors[str(b)].fc2.weight
            saved[b] = w.detach().clone()
            g = torch.Generator(device="cpu").manual_seed(seme * 100 + b)
            w.copy_((torch.randn(tuple(w.shape), generator=g, dtype=torch.float32) * sigma).to(w.device, w.dtype))
    try:
        yield
    finally:
        with torch.no_grad():
            for b, w0 in saved.items():
                model.aux_projectors[str(b)].fc2.weight.copy_(w0)


def esito_perturbazione(model, blocco: int, inserimento, conf: dict) -> dict:
    """Controlli sulla traccia di una perturbazione del ramo del blocco dato rispetto alla stessa variante senza."""
    nb = len(conf["blocchi"])
    if inserimento == "ingresso":
        out = {"x0_cambia": not conf["x0"]["uguali"],
               "x0_cambia_solo_nelle_posizioni_immagine": conf["x0"]["posizioni_testo_diverse"] == 0
                                                         and conf["x0"]["posizioni_immagine_diverse"] > 0,
               "mudd_riceve_x0_diverso": all(not conf["mudd"][s]["x0"]["uguali"] for s in conf["mudd"])}
    else:
        j = inserimento
        out = {"x0_uguale": conf["x0"]["uguali"] and conf["embedding"]["uguali"],
               "uscite_precedenti_uguali": all(conf["blocchi"][i]["uscita"]["uguali"] for i in range(j)),
               "prima_differenza_dopo_il_blocco_assegnato": conf["prima_uscita_diversa"] == j,
               "uscita_grezza_del_blocco_assegnato_uguale": conf["blocchi"][j]["uscita_grezza"]["uguali"],
               "differenza_solo_nelle_posizioni_immagine_al_blocco_assegnato":
                   conf["blocchi"][j]["uscita"]["posizioni_testo_diverse"] == 0
                   and conf["blocchi"][j]["uscita"]["posizioni_immagine_diverse"] > 0,
               "mudd_riceve_x0_uguale": all(conf["mudd"][s]["x0"]["uguali"] for s in conf["mudd"]),
               "mudd_riceve_stati_diversi_dopo_l_inserimento": all(
                   not conf["mudd"][s][t]["uguali"] for s in conf["mudd"] for t in conf["mudd"][s] if t != "x0")}
    out["logit_cambiano"] = not conf["logit"]["uguali"]
    out["ok"] = all(out.values())
    out["blocchi_decoder"] = nb
    return out


def sintesi_traccia(conf: dict) -> dict:
    """Le differenze da riportare: x0, prima uscita diversa, tap del MUDD, logit (senza il dettaglio per blocco)."""
    keys = ("max_immagine", "max_testo", "posizioni_immagine_diverse", "posizioni_testo_diverse", "relativa", "uguali")
    short = lambda d: {k: d.get(k) for k in keys}  # noqa: E731
    return {"x0": short(conf["x0"]), "prima_uscita_diversa": conf["prima_uscita_diversa"],
            "prima_uscita_grezza_diversa": conf["prima_uscita_grezza_diversa"],
            "uscite_dei_primi_blocchi": {str(i): short(conf["blocchi"][i]["uscita"]) for i in range(min(4, len(conf["blocchi"])))},
            "mudd": {s: {t: short(d) for t, d in v.items()} for s, v in conf["mudd"].items()}, "logit": short(conf["logit"])}


def lotto_su(batch: dict, device) -> dict:
    import torch

    return {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}


def logit_su(model, batch: dict, modo: str):
    """Logit float32 su CPU di un forward senza gradiente."""
    import torch

    imposta_modo(model, modo)
    with torch.no_grad():
        return model.logits(model(**batch).hidden_states).float().cpu()


def parita_cache(model, esempio, device, nuovi: int = NUOVI_TOKEN_CACHE, tolleranza: float = TOLLERANZA_CACHE) -> dict:
    """Generazione greedy con la cache (nuovi token, EOS soppresso) contro il forward completo senza cache sulla
    sequenza generata: logit grezzi di ogni passo, token di massimo logit (EOS escluso) uguali nei due percorsi salvo
    quasi-pareggi (scarto fra i primi due logit del forward completo entro il doppio della differenza massima),
    reiniezioni registrate in ciascuno dei due (blocco, token immagine)."""
    import torch

    from limite_vl.generation import left_pad
    from limite_vl.processing import EOS_ID, IMAGE_PAD_ID

    batch = {k: v.to(device) for k, v in left_pad([esempio]).items()}
    model.eval()
    model.reinjection_log.clear()
    with torch.no_grad():
        gen = model.generate(batch["input_ids"], attention_mask=batch["attention_mask"],
                             pixel_values=batch.get("pixel_values"), pixel_attention_mask=batch.get("pixel_attention_mask"),
                             spatial_shapes=batch.get("spatial_shapes"), max_new_tokens=nuovi, min_new_tokens=nuovi,
                             do_sample=False, use_cache=True, pad_token_id=EOS_ID, output_logits=True,
                             return_dict_in_generate=True)
    log_gen = list(model.reinjection_log)
    prompt = batch["input_ids"].shape[1]
    seq = gen.sequences
    passi = torch.stack(gen.logits, 1)[0].float().cpu()
    model.reinjection_log.clear()
    with torch.no_grad():
        out = model(input_ids=seq, pixel_values=batch.get("pixel_values"),
                    pixel_attention_mask=batch.get("pixel_attention_mask"), spatial_shapes=batch.get("spatial_shapes"))
        full = model.logits(out.hidden_states)[0, prompt - 1: prompt - 1 + passi.shape[0]].float().cpu()
    log_full = list(model.reinjection_log)
    d = (passi - full).abs()
    dmax = float(d.max())
    masked, masked_cache = full.clone(), passi.clone()
    masked[:, EOS_ID] = float("-inf")
    masked_cache[:, EOS_ID] = float("-inf")
    top2 = masked.topk(2, dim=-1).values
    gap = (top2[:, 0] - top2[:, 1]).tolist()
    argmax, argmax_cache = masked.argmax(-1).tolist(), masked_cache.argmax(-1).tolist()
    diversi = [i for i, (a, b) in enumerate(zip(argmax_cache, argmax)) if a != b]
    pareggi = [i for i in diversi if gap[i] <= 2 * dmax]
    return {"token_prompt": prompt, "passi": int(passi.shape[0]), "diff_max": dmax, "diff_media": float(d.mean()),
            "token_diversi": diversi, "token_diversi_quasi_pareggi": pareggi,
            "token_uguali_salvo_quasi_pareggi": set(diversi) == set(pareggi),
            "entro_tolleranza": dmax <= tolleranza, "tolleranza": tolleranza,
            "token_immagine_prompt": int((batch["input_ids"] == IMAGE_PAD_ID).sum()),
            "reiniezioni_generazione": [list(x) for x in log_gen], "reiniezioni_forward": [list(x) for x in log_full],
            "sequenza": seq[0].tolist(), "logit_cache": passi}


def analisi_passi(passi: list[dict], cfg: dict, rami: list[int], totale: int = PASSI) -> dict:
    """Dai registri del trainer: gradiente (prima del clipping) e aggiornamento delle due matrici e dei due bias di ogni
    ramo e del principale per passo; attese del primo passo (gradiente nullo sulla prima matrice e sul primo bias,
    non nullo sulla seconda e sul bias d'uscita, seconda aggiornata, prima ferma) e del secondo (gradiente sulla prima
    dopo il primo aggiornamento della seconda); learning rate di ogni tensore uguale alla schedule su `totale` passi.
    Con γ e β (serie 2, o block_norm dopo il 2×2 con norma_rami "post-shuffle"): nei rami gradiente nullo e nessun
    aggiornamento al primo passo, gradiente non nullo al secondo
    e almeno un aggiornamento effettivo (il valore float32 cambia) entro i passi, col primo passo registrato; nel
    principale gradiente e aggiornamento a ogni passo."""
    import pilota1_addestramento as trainer

    lam = trainer.lr_lambda(cfg, totale)
    base = {"normuon": cfg["ottimizzatore"]["normuon"]["lr"], "adamw": cfg["lr"]}
    muon = set(cfg["ottimizzatore"]["normuon"]["tensori"])
    g = lambda k, n: passi[k]["norme_gradiente_tensori"][n]  # noqa: E731
    u = lambda k, n: passi[k]["norma_aggiornamento_tensori"][n]  # noqa: E731
    tabella = {}
    presenti = set(passi[0]["norme_gradiente_tensori"])
    norme = trainer.norm_adapter(sorted(presenti))  # γ e β (serie 2), assenti nella serie 1
    nomi = ["projector.fc1.weight", "projector.fc2.weight"]
    for b in rami:
        nomi += [f"aux_projectors.{b}.{t}" for t in ("fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias")]
    for n in nomi + norme:
        tabella[n] = {"gradiente": [g(k, n) for k in range(len(passi))], "aggiornamento": [u(k, n) for k in range(len(passi))]}
    primo = lambda f, n: next((k for k in range(len(passi)) if f(k, n) > 0), None)  # noqa: E731
    attese, primi = {}, {}
    for b in rami:
        p = f"aux_projectors.{b}"
        attese[str(b)] = {
            "passo_0_gradiente_nullo_prima_matrice_e_primo_bias": g(0, f"{p}.fc1.weight") == 0.0 and g(0, f"{p}.fc1.bias") == 0.0,
            "passo_0_gradiente_non_nullo_seconda_matrice_e_bias": g(0, f"{p}.fc2.weight") > 0 and g(0, f"{p}.fc2.bias") > 0,
            "passo_0_seconda_matrice_aggiornata_prima_ferma": u(0, f"{p}.fc2.weight") > 0 and u(0, f"{p}.fc1.weight") == 0.0
                                                              and u(0, f"{p}.fc1.bias") == 0.0,
            "passo_1_gradiente_arriva_alla_prima_matrice": len(passi) > 1 and g(1, f"{p}.fc1.weight") > 0
                                                           and g(1, f"{p}.fc1.bias") > 0,
            "passo_1_prima_matrice_aggiornata": len(passi) > 1 and u(1, f"{p}.fc1.weight") > 0,
            "aggiornamenti_successivi_di_entrambe": all(u(k, f"{p}.fc1.weight") > 0 and u(k, f"{p}.fc2.weight") > 0
                                                        for k in range(1, len(passi)))}
        # γ e β del ramo: norm per patch (serie 2) o norm dopo il 2×2 (block_norm, norma_rami "post-shuffle", §23)
        gb = next(((f"{p}.{m}.weight", f"{p}.{m}.bias") for m in ("norm", "block_norm") if f"{p}.{m}.weight" in presenti),
                  (f"{p}.norm.weight", f"{p}.norm.bias"))
        if gb[0] in presenti:  # γ e β del ramo: fermi finché la seconda matrice è zero, poi il gradiente arriva
            attese[str(b)].update({
                "passo_0_gradiente_nullo_su_gamma_e_beta": all(g(0, n) == 0.0 for n in gb),
                "passo_0_gamma_e_beta_fermi": all(u(0, n) == 0.0 for n in gb),
                "passo_1_gradiente_arriva_a_gamma_e_beta": len(passi) > 1 and all(g(1, n) > 0 for n in gb),
                "gamma_e_beta_aggiornati_entro_i_passi": all(primo(u, n) is not None for n in gb)})
            primi[str(b)] = {n: {"gradiente": primo(g, n), "aggiornamento": primo(u, n)} for n in gb}
        attese[str(b)]["ok"] = all(attese[str(b)].values())
    principale = all(g(k, n) > 0 and u(k, n) > 0 for k in range(len(passi)) for n in nomi[:2])
    gb = ("projector.norm.weight", "projector.norm.bias")
    principale_norm = None
    if gb[0] in presenti:  # γ e β del principale: gradiente e aggiornamento effettivo a ogni passo
        principale_norm = all(g(k, n) > 0 and u(k, n) > 0 for k in range(len(passi)) for n in gb)
        primi["principale"] = {n: {"gradiente": primo(g, n), "aggiornamento": primo(u, n)} for n in gb}
    lr_ok = all(math.isclose(r["lr_tensori"][n], base["normuon" if n in muon else "adamw"] * lam(r["passo"]),
                             rel_tol=1e-12, abs_tol=0.0) for r in passi for n in r["lr_tensori"])
    out = {"tabella": tabella, "rami": attese, "principale_gradiente_e_aggiornamento_a_ogni_passo": principale,
           "norm_apprese": norme, "principale_gamma_e_beta_a_ogni_passo": principale_norm,
           "primi_passi_gamma_e_beta": primi,
           "lr_dalla_schedule_su_tutti_i_passi": lr_ok, "lr_primo_passo": passi[0]["lr_tensori"],
           "loss": [r["loss"] for r in passi], "norma_gradiente_globale": [r["norma_gradiente"] for r in passi]}
    out["ok"] = (principale and lr_ok and all(v["ok"] for v in attese.values()) and all(math.isfinite(x) for x in out["loss"])
                 and principale_norm is not False)
    return out


# ---------------------------------------------------------------- esempi e lotto diagnostico

def esempio_due_immagini(processor, png1: bytes, png2: bytes, domanda: str, risposta: str | None, contratto: str):
    from limite_vl import pilota1_dati as dati
    from limite_vl.processing import exact_patches, image_to_patches

    pats = []
    for data in (png1, png2):
        im = dati.immagine(data)
        pats.append(image_to_patches(im, exact_patches(im.height, im.width), processor.patch_order))
    user = {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": domanda}]}
    if risposta is None:
        return processor.encode([user], pats, add_generation_prompt=True, prefill=dati.CONTRATTI[contratto])
    return processor.encode([user, {"role": "assistant", "content": risposta, "prefill": dati.CONTRATTI[contratto]}], pats)


def esempio_testo(processor, domanda: str, contratto: str):
    from limite_vl import pilota1_dati as dati

    return processor.encode([{"role": "user", "content": domanda}], [], add_generation_prompt=True,
                            prefill=dati.CONTRATTI[contratto])


def patch_png(data: bytes) -> tuple[int, int]:
    from limite_vl import pilota1_dati as dati

    im = dati.immagine(data)
    return im.height // 16, im.width // 16


def logit_su_lm(lm, batch: dict):
    """Logit float32 su CPU di Violetto da solo (senza hook del modello VL), in valutazione."""
    import torch

    lm.eval()
    with torch.no_grad():
        out = lm.model(input_ids=batch["input_ids"], use_cache=False, return_dict=True)
        return lm._softcapped_logits(out.last_hidden_state).float().cpu()
