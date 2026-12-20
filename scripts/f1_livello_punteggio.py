#!/usr/bin/env python3
"""Punteggio del confronto F1 fra livelli di SigLIP2, ultimo (A, blocco 26), penultimo (B, 25) e terzultimo (C, 24)
(docs/SCHEDA_PILOTA_1.md §15), dopo i tre run, in un job CPU. Le chiavi si aprono solo qui; il riservato non si apre.
Metriche e controlli sugli ID sono quelli del punteggio 31993 (scripts/f1_zero_punteggio.py e
f1_continuazione_punteggio.py), oggi in limite_vl.f1_valutazione.

**Criterio di scelta** (`CRITERIO`, registrato prima dei tre run):
- primario, per B e per C: media sui tre compiti del pilota (quadrant, coords, intersections) della quota di coppie di
  sviluppo con entrambe le risposte corrette (150 coppie per compito) a fine F1, passo 3.605; ramo − A sulle stesse
  coppie, con l'intervallo MOVER (Zou e Donner 2008) dalle differenze appaiate di Newcombe (1998, metodo 10) per
  compito, al 95%;
- tenuta, per B e per C: media dei 31 compiti v4 sullo sviluppo F1 completo (2.608 scene) a fine F1; il limite
  inferiore dell'IC95 di ramo − A deve stare sopra −MARGINE_TENUTA;
- candidato: un ramo col primario almeno MARGINE, IC95 sopra 0 e tenuta superata;
- regola: senza candidati si conserva A come riferimento operativo, con l'esito di ciascun ramo («A migliore» se l'IC95
  del primario sta sotto 0, «non supera la tenuta», «inconcludente» negli altri casi, compreso un vantaggio con IC95
  sopra 0 ma sotto MARGINE); con un candidato si sceglie quello; con due, quello col primario maggiore (a parità la
  tenuta maggiore, poi B), e la scelta è «per stima puntuale» se l'IC95 di C − B comprende 0;
- molteplicità: due confronti con lo stesso riferimento, ciascuno al 95%. La probabilità di lasciare A quando nessun
  livello è migliore è nominalmente al più 5% (due limiti unilaterali al 2,5%, Bonferroni), contro il 2,5% di un
  confronto solo; il margine aggiunge protezione. Gli intervalli simultanei di Bonferroni (97,5% ciascuno) sono una
  sensibilità;
- nessun criterio di costo: B e C eseguono uno e due blocchi dell'encoder in meno con lo stesso proiettore. Tempo GPU e
  memoria sono descrittivi, con la GPU di ogni run;
- sensibilità, senza peso nella regola: per ogni confronto il test esatto di randomizzazione stratificato per compito
  sulle coppie discordanti (H0: il livello non cambia l'esito di nessuna coppia), McNemar esatto per compito e gli
  intervalli simultanei;
- descrittivi: compiti uno per uno, C − B, lettere (coppie), elenco delle etichette, letture ai passi 500 e 2.000, A
  rispetto al run 31992 (stessa ricetta e stesso proiettore iniziale, delimitatori copiati da Violetto).
Un solo seme per ramo: gli intervalli riguardano questi tre modelli rispetto al campione di coppie di sviluppo e non
comprendono la variabilità fra semi né il non determinismo della GPU; MARGINE protegge da differenze piccole di quel tipo.

**Validità:** tentativo completato e coerente per ogni run, ID completi nei pacchetti prescritti dalla config, config
uguali salvo vision_feature_block (26, 25 e 24), blocco della config nel vl_config.json del checkpoint finale, stessa
sequenza di scene, passo finale uguale ai passi registrati nel manifest dei dati, pesi iniziali verificati al passo 0 in
tutti con lo stesso sha256, collaudo conforme sulle stesse config e gli stessi pesi iniziali, stesso commit del collaudo
nei tre run.

`punteggio --ultimo RA --penultimo RB --terzultimo RC --dati Z --chiave ZK --chiave-pilota K --collaudo FILE
[--riferimento-31992 R] --out DIR`
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import f1_continuazione_punteggio as fcp  # noqa: E402
import f1_livello as fl  # noqa: E402
import f1_zero_punteggio as fz  # noqa: E402
from limite_vl import f1_valutazione as V  # noqa: E402
from limite_vl import pilota1_confronto as cf  # noqa: E402
from limite_vl import provenance  # noqa: E402
from limite_vl import valutazione_run as R  # noqa: E402

MARGINE, MARGINE_TENUTA = 0.03, 0.03
Z_BONFERRONI = 2.241402727604947  # quantile 1 − 0,05/4 della normale: IC al 97,5% per ciascuno dei due confronti con A
BLOCCHI, RAMI, NUOVI, LETTERE = fl.BLOCCHI, fl.RAMI, fl.NUOVI, fl.LETTERE
CRITERIO = {
    "rami": {LETTERE[r]: f"{r} (blocco {b})" for r, b in BLOCCHI.items()},
    "primario": "per B (penultimo) e C (terzultimo), ramo − A (ultimo): media dei tre compiti del pilota della quota di "
                "coppie di sviluppo con entrambe le risposte corrette a fine F1, sulle stesse coppie; IC95 MOVER da "
                "Newcombe appaiato (metodo 10)",
    "margine": MARGINE,
    "tenuta": "media dei 31 compiti v4 sullo sviluppo F1 completo a fine F1, limite inferiore dell'IC95 di ramo − A sopra "
              "−margine_tenuta",
    "margine_tenuta": MARGINE_TENUTA,
    "candidato": "primario ≥ margine con IC95 > 0 e tenuta superata",
    "regola": ["nessun candidato: si conserva A (ultimo) come riferimento operativo; per ramo l'esito è «A migliore» "
               "(IC95 del primario < 0), «non supera la tenuta» o «inconcludente»",
               "un candidato: quel ramo",
               "due candidati: quello col primario maggiore (a parità la tenuta maggiore, poi B); scelta «per stima "
               "puntuale» se l'IC95 di C − B comprende 0"],
    "molteplicita": "due confronti con lo stesso riferimento, IC95 ciascuno: probabilità nominale di lasciare A quando "
                    "nessun livello è migliore al più 5% (Bonferroni su due limiti unilaterali al 2,5%); intervalli "
                    "simultanei di Bonferroni al 97,5% come sensibilità",
    "costo": "nessun criterio: tempo GPU e memoria descrittivi",
    "sensibilita": "per ogni confronto randomizzazione esatta stratificata per compito, McNemar esatto per compito e "
                   "intervallo simultaneo di Bonferroni; senza peso nella regola",
    "descrittivi": "compiti uno per uno, C − B, lettere, elenco, letture ai passi 500 e 2.000, tempi, A rispetto al 31992",
    "solo_sviluppo": True,
}


# ---------------------------------------------------------------- decisione e sensibilità

def differenza_esatta(per_compito: dict) -> Fraction:
    """Media dei compiti di (solo il primo corretto − solo il secondo)/n, in forma esatta: la differenza del primario."""
    return sum((Fraction(r["solo_a"] - r["solo_b"], r["n"]) for r in per_compito.values()), Fraction(0)) / len(per_compito)


def stato_ramo(primario: dict, tenuta: dict) -> dict:
    d, (lo, hi) = primario["differenza"], primario["ic95"]
    prim_ok = d >= MARGINE and lo > 0
    ten_ok = tenuta["ic95"][0] > -MARGINE_TENUTA
    if prim_ok and ten_ok:
        stato = "candidato"
    elif hi < 0:
        stato = "A migliore"
    elif prim_ok:
        stato = "non supera la tenuta"
    else:
        stato = "inconcludente"
    return {"stato": stato, "primario": {"differenza": d, "ic95": [lo, hi]}, "primario_superato": prim_ok,
            "tenuta": {"differenza": tenuta["differenza"], "ic95": tenuta["ic95"]}, "tenuta_superata": ten_ok}


def decisione(contrasti: dict, validi: bool, c_meno_b: dict | None = None) -> dict:
    """contrasti[r] = {"primario": media, "tenuta": media, "per_compito": righe di appaiato} per r in NUOVI, come r − A;
    c_meno_b: media del primario di C − B."""
    if not validi:
        return {"esito": "nessuna decisione: run o valutazioni non conformi", "scelta": None, "criterio": CRITERIO}
    per = {r: stato_ramo(contrasti[r]["primario"], contrasti[r]["tenuta"]) for r in NUOVI}
    cand = [r for r in NUOVI if per[r]["stato"] == "candidato"]
    separati = None
    if not cand:
        scelta = "ultimo"
        esito = ("nessun livello supera A: si conserva A (ultimo) come riferimento operativo ("
                 + "; ".join(f"{LETTERE[r]}: {per[r]['stato']}" for r in NUOVI) + ")")
    elif len(cand) == 1:
        scelta = cand[0]
        esito = f"{LETTERE[scelta]} ({scelta})"
    else:
        esatta = {r: differenza_esatta(contrasti[r]["per_compito"]) for r in cand}
        scelta = max(cand, key=lambda r: (esatta[r], contrasti[r]["tenuta"]["differenza"], r == "penultimo"))
        separati = c_meno_b is not None and (c_meno_b["ic95"][0] > 0 or c_meno_b["ic95"][1] < 0)
        esito = (f"{LETTERE[scelta]} ({scelta}): B e C superano A; "
                 + ("l'IC95 di C − B esclude 0" if separati else "scelta per stima puntuale, l'IC95 di C − B comprende 0"))
    return {"esito": esito, "scelta": scelta, "rami": per, "candidati": cand,
            "c_meno_b": None if c_meno_b is None else {"differenza": c_meno_b["differenza"], "ic95": c_meno_b["ic95"]},
            "b_e_c_separati": separati, "criterio": CRITERIO}


def primario_simultaneo(X: dict, A: dict, z: float = Z_BONFERRONI) -> dict:
    """X − A sul primario con l'intervallo simultaneo di Bonferroni dei due confronti con A (97,5% ciascuno):
    Newcombe (metodo 10) per compito e MOVER con lo stesso z."""
    xx, xa = fcp.coppie_pilota(X["_pilota"]), fcp.coppie_pilota(A["_pilota"])
    per = {}
    for t in sorted(xa):
        units = sorted(xa[t])
        if sorted(xx.get(t, {})) != units:
            raise ValueError(f"{t}: unità diverse fra i due run")
        d = cf.differenza_appaiata([xx[t][u] for u in units], [xa[t][u] for u in units], z=z)
        per[t] = {"differenza": d["differenza"], "ic95": d["ic95"]}
    m = cf.differenza_media(list(per.values()))
    return {"differenza": m["differenza"], "ic_simultaneo": m["ic95"], "livello_per_confronto": 0.975, "z": z,
            "per_compito": {t: {"differenza": v["differenza"], "ic_simultaneo": v["ic95"]} for t, v in per.items()},
            "metodo": "Newcombe (metodo 10) e MOVER con z al livello 1 − 0,05/2 per confronto (Bonferroni, due confronti)"}


def test_esatto_stratificato(per_compito: dict) -> dict:
    """p bilaterale esatto della media delle differenze appaiate (primo − secondo) sotto H0: in ogni compito ciascuna
    coppia discordante favorisce l'uno o l'altro ramo con probabilità 1/2, indipendentemente (randomizzazione dei due
    esiti dentro la coppia, stratificata per compito e condizionata alle coppie discordanti). per_compito: righe di
    f1_continuazione_punteggio.appaiato, con n, solo_a (solo il primo corretto) e solo_b (solo il secondo)."""
    w = Fraction(1, len(per_compito))
    dist = {Fraction(0): Fraction(1)}
    obs = Fraction(0)
    discordanti = {}
    for t, r in sorted(per_compito.items()):
        n, b, c = r["n"], r["solo_a"], r["solo_b"]
        m = b + c
        discordanti[t] = m
        obs += w * Fraction(b - c, n)
        step: dict[Fraction, Fraction] = {}
        for k in range(m + 1):
            v = w * Fraction(2 * k - m, n)
            step[v] = step.get(v, Fraction(0)) + Fraction(math.comb(m, k), 2 ** m)
        new: dict[Fraction, Fraction] = {}
        for x, px in dist.items():
            for v, pv in step.items():
                new[x + v] = new.get(x + v, Fraction(0)) + px * pv
        dist = new
    p = sum((px for x, px in dist.items() if abs(x) >= abs(obs)), Fraction(0))
    return {"differenza": float(obs), "p_bilaterale": float(min(Fraction(1), p)), "coppie_discordanti": discordanti,
            "metodo": "randomizzazione esatta stratificata per compito, condizionata alle coppie discordanti"}


# ---------------------------------------------------------------- validità

def blocco_finale(run: Path, passo: int | None) -> int | None:
    if passo is None:
        return None
    path = run / "checkpoint" / f"passo-{passo:06d}" / "vl_config.json"
    return json.loads(path.read_text(encoding="utf-8")).get("vision_feature_block") if path.is_file() else None


def commit_del_run(run: Path, scelta: dict) -> str | None:
    if not scelta["scelto"]:
        return None
    path = run / f"manifest-{scelta['scelto']['job']}.json"
    return (json.loads(path.read_text(encoding="utf-8")).get("codice") or {}).get("commit") if path.is_file() else None


def gpu_del_run(run: Path, scelta: dict) -> dict:
    """Nodo e GPU dei manifest di tutti i tentativi (tempi e memoria dipendono dalla GPU assegnata)."""
    out = {}
    for t in scelta["tentativi_con_esito"]:
        path = run / f"manifest-{t['job']}.json"
        if path.is_file():
            m = json.loads(path.read_text(encoding="utf-8"))
            out[str(t["job"])] = {"nodo": m.get("nodo"), "gpu": m.get("gpu")}
    return out


def controlli_validita(paths: dict[str, Path], runs: dict, dati_dir: Path, collaudo: dict) -> tuple[dict, dict]:
    tentativi = {r: R.esito_completato(q) for r, q in paths.items()}
    cfg = {r: json.loads((q / "config.json").read_text(encoding="utf-8")) for r, q in paths.items()}
    attesi = {r: R.pacchetti_attesi(cfg[r], (tentativi[r]["scelto"] or {}).get("passi_totali")) for r in paths}
    manca = {r: R.mancanze(attesi[r], runs[r]) for r in paths}
    diverse = fl.chiavi_diverse(cfg)
    esiti = {r: R.esito_scelto(q, tentativi[r]) for r, q in paths.items()}
    add = {r: e.get("addestramento") or {} for r, e in esiti.items()}
    seq = {r: (a.get("consumati") or {}).get("sha256_sequenza") for r, a in add.items()}
    finale = {r: (tentativi[r]["scelto"] or {}).get("passi_totali") for r in paths}
    passi_dati = json.loads((dati_dir / "manifest.json").read_text(encoding="utf-8"))["ordine"]["passi"]
    first = {r: next((t for t in tentativi[r]["tentativi_con_esito"] if t["passo_iniziale"] == 0), None) for r in paths}
    init_ok = {}
    for r, q in paths.items():
        e0 = json.loads((q / first[r]["file"]).read_text(encoding="utf-8")) if first[r] else {}
        init_ok[r] = (e0.get("addestramento") or {}).get("inizializzazione_verificata") is True
    blocchi = {r: blocco_finale(q, finale[r]) for r, q in paths.items()}
    commit = {r: commit_del_run(q, tentativi[r]) for r, q in paths.items()}
    col_cfg = {r: ((collaudo.get("config") or {}).get(r) or {}).get("contenuto") for r in paths}
    col_ini = (collaudo.get("inizializzazione") or {}).get("adapter_sha256")
    controlli = {}
    for r in RAMI:
        controlli[f"tentativo_completato_{r}"] = tentativi[r]["valido"]
        controlli[f"valutazioni_complete_{r}"] = not manca[r]
    controlli.update({
        "config_uguali_salvo_blocco": diverse == ["vision_feature_block"],
        "blocchi_26_25_24_nelle_config": {r: cfg[r].get("vision_feature_block") for r in RAMI} == BLOCCHI,
        "blocco_nel_checkpoint_finale": blocchi == BLOCCHI,
        "stessa_sequenza_di_scene": bool(seq["ultimo"]) and len(set(seq.values())) == 1,
        "stesso_passo_finale_dei_dati": set(finale.values()) == {passi_dati},
        "pesi_iniziali_verificati_al_passo_0": all(init_ok.values())
                                               and len({json.dumps(cfg[r].get("inizializzazione"), sort_keys=True)
                                                        for r in RAMI}) == 1,
        "collaudo_conforme_sulle_stesse_config": collaudo.get("esito") == "conforme"
                                                 and all(col_cfg[r] == cfg[r] for r in RAMI)
                                                 and col_ini == (cfg["ultimo"].get("inizializzazione") or {}).get("adapter_sha256"),
        "stesso_commit_del_collaudo": bool(commit["ultimo"])
                                      and set(commit.values()) == {(collaudo.get("codice") or {}).get("commit")}})
    info = {"tentativi": tentativi, "pacchetti_attesi": {r: {str(k): v for k, v in a.items()} for r, a in attesi.items()},
            "mancanze": manca, "config_diverse": diverse, "sequenze": seq, "passi_finali": finale, "passi_dati": passi_dati,
            "inizializzazione_verificata": init_ok, "blocchi_nei_checkpoint_finali": blocchi, "commit": commit}
    return controlli, info


# ---------------------------------------------------------------- punteggio

def cmd_punteggio(args) -> int:
    keys = V.carica_chiavi(args.chiave, args.chiave_pilota, fz.PACCHETTI_CHIAVE)
    paths = {r: getattr(args, r) for r in RAMI}
    runs = {r: V.valuta_run(q, keys) for r, q in paths.items()}
    collaudo = json.loads(args.collaudo.read_text(encoding="utf-8"))
    controlli, info = controlli_validita(paths, runs, args.dati, collaudo)
    validi = all(controlli.values())
    res = {"job_id": os.environ.get("SLURM_JOB_ID"), "codice": provenance.code_identity(ROOT), "criterio": CRITERIO,
           "run": {r: str(q) for r, q in paths.items()}, "controlli": controlli, "validi": validi, **info,
           "collaudo": {"file": str(args.collaudo), "sha256": provenance.sha256_file(args.collaudo),
                        "job_id": collaudo.get("job_id"), "esito": collaudo.get("esito")},
           "costo_stessa_gpu": {**{k: v for k, v in (collaudo.get("costo_stessa_gpu") or {}).items() if k != "secondi"},
                                "gpu": collaudo.get("gpu"), "job_collaudo": collaudo.get("job_id")},
           "passi": V.pubblico(runs),
           "tempi_dei_run": {r: {**R.costo(q), "gpu": gpu_del_run(q, info["tentativi"][r]),
                                 "durata_s_tentativo_scelto": R.esito_scelto(q, info["tentativi"][r]).get("durata_s")}
                             for r, q in paths.items()}}
    finale = info["passi_dati"]
    if validi:
        A = runs["ultimo"][finale]
        conf = {r: fz.confronto(runs[r][finale], A) for r in NUOVI}
        c_b = fz.confronto(runs["terzultimo"][finale], runs["penultimo"][finale])
        res["confronti_fine"] = {**{f"{r}_meno_ultimo": V.pubblico(conf[r]) for r in NUOVI},
                                 "terzultimo_meno_penultimo": V.pubblico(c_b)}
        res["sensibilita_primario"] = {
            **{f"{r}_meno_ultimo": {"randomizzazione_esatta": test_esatto_stratificato(conf[r]["pilota"]["per_compito"]),
                                    "bonferroni": primario_simultaneo(runs[r][finale], A)} for r in NUOVI},
            "terzultimo_meno_penultimo": {"randomizzazione_esatta": test_esatto_stratificato(c_b["pilota"]["per_compito"])}}
        lettura = {}
        for step in sorted(set.intersection(*(set(runs[r]) for r in RAMI))):
            if step != finale:
                lettura[str(step)] = {f"{r}_meno_ultimo": V.pubblico(fz.confronto(runs[r][step], runs["ultimo"][step]))
                                      for r in NUOVI}
        res["letture_intermedie"] = lettura
        res["decisione"] = decisione({r: {"primario": conf[r]["pilota"]["media"], "tenuta": conf[r]["tenuta"]["media"],
                                          "per_compito": conf[r]["pilota"]["per_compito"]} for r in NUOVI},
                                     validi, c_b["pilota"]["media"])
    else:
        res["decisione"] = {"esito": "nessuna decisione: run o valutazioni non conformi", "scelta": None,
                            "controlli_falliti": sorted(k for k, v in controlli.items() if not v)}
    if args.riferimento_31992:
        rp = V.predizioni_per_passo(args.riferimento_31992).get(finale, {})
        ref = V.valuta_passo(rp, keys)
        res["contesto_31992"] = {"run": str(args.riferimento_31992), "passo": finale, "punteggi": V.pubblico(ref)}
        if validi and not ref["incompleti"]:
            res["contesto_31992"]["ultimo_meno_31992"] = V.pubblico(fz.confronto(runs["ultimo"][finale], ref))
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    provenance.write_new_json(args.out / "punteggi.json", res)
    (args.out / "TABELLA.md").write_text(tabella(res), encoding="utf-8")
    print(tabella(res), flush=True)
    return 0 if validi else 1


def tabella(res: dict) -> str:
    pct = lambda x: "–" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    pts = lambda x: f"{100 * x:+.1f}"  # noqa: E731
    ic = lambda v: f"[{pts(v[0])}; {pts(v[1])}]"  # noqa: E731
    lines = ["# Confronto F1 fra livelli di SigLIP2: ultimo (A), penultimo (B) e terzultimo (C)", "",
             f"Controlli: {res['controlli']}", "",
             "| Ramo | Passo | quadrant | coords | intersections | sviluppo v4 | lettere (coppie) | elenco, sequenza | elenco, lettere trovate |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    rows = [(f"{LETTERE[r]} {r} ({BLOCCHI[r]})", step, out) for r in RAMI
            for step, out in sorted(res["passi"].get(r, {}).items(), key=lambda x: int(x[0]))]
    if "contesto_31992" in res:
        rows.append(("31992 (delimitatori di Violetto)", str(res["contesto_31992"]["passo"]), res["contesto_31992"]["punteggi"]))
    for r, step, out in rows:
        pil = (out.get("pilota-sviluppo") or {}).get("per_compito", {})
        f1 = out.get("f1-sviluppo") or out.get("f1-sviluppo-campione") or {}
        le = (out.get("lettere-sviluppo") or {}).get("totale", {})
        el = (out.get("elenco-sviluppo") or {}).get("totale", {})
        cells = [pct(pil[t]["quota"]) if t in pil else "–" for t in ("quadrant", "coords", "intersections")]
        lines.append(f"| {r} | {step} | " + " | ".join(cells) + f" | {pct((f1.get('media_compiti') or {}).get('quota'))} | "
                     + (f"{le.get('coppie_corrette')}/{le.get('coppie')}" if le else "–") + " | "
                     + (f"{el['sequenza_esatta']}/{el['immagini']}" if el else "–") + " | "
                     + (pct(el.get("richiamo_lettere")) if el else "–") + " |")
    conf = res.get("confronti_fine")
    if conf:
        for r in NUOVI:
            c, s = conf[f"{r}_meno_ultimo"], res["sensibilita_primario"][f"{r}_meno_ultimo"]
            m, t, x = c["pilota"]["media"], c["tenuta"]["media"], LETTERE[r]
            lines += ["", f"Primario {x} − A ({r}): {pts(m['differenza'])} punti {ic(m['ic95'])}"]
            for task, row in c["pilota"]["per_compito"].items():
                lines.append(f"- {task}: {pts(row['differenza'])} punti {ic(row['ic95'])}, solo {x} {row['solo_a']}, "
                             f"solo A {row['solo_b']}, McNemar p = {row['mcnemar_p']:.3g}")
            lines += [f"Sensibilità {x} − A: randomizzazione esatta p = {s['randomizzazione_esatta']['p_bilaterale']:.3g}, "
                      f"intervallo simultaneo di Bonferroni (97,5%) {ic(s['bonferroni']['ic_simultaneo'])}",
                      f"Tenuta {x} − A: {pts(t['differenza'])} punti {ic(t['ic95'])}"]
        cb_all = conf["terzultimo_meno_penultimo"]
        cb, tb = cb_all["pilota"]["media"], cb_all["tenuta"]["media"]
        p_cb = res["sensibilita_primario"]["terzultimo_meno_penultimo"]["randomizzazione_esatta"]["p_bilaterale"]
        lines += ["", f"Confronto diretto C − B (24 − 25, descrittivo): {pts(cb['differenza'])} punti {ic(cb['ic95'])}, "
                      f"randomizzazione esatta p = {p_cb:.3g}"]
        for task, row in cb_all["pilota"]["per_compito"].items():
            lines.append(f"- {task}: {pts(row['differenza'])} punti {ic(row['ic95'])}, solo C {row['solo_a']}, "
                         f"solo B {row['solo_b']}, McNemar p = {row['mcnemar_p']:.3g}")
        lines.append(f"Tenuta C − B: {pts(tb['differenza'])} punti {ic(tb['ic95'])}")
    lines += ["", "Costo misurato"]
    cs = res.get("costo_stessa_gpu") or {}
    if cs.get("secondi_per_passo_mediana"):
        med, rap, mem = cs["secondi_per_passo_mediana"], cs.get("rapporto_con_ultimo") or {}, cs.get("memoria_passo_gib_mediana") or {}
        lines.append(f"- stessa GPU (collaudo {cs.get('job_collaudo')}, {(cs.get('gpu') or {}).get('nome', '?')}), forward e "
                     "backward: " + ", ".join(f"{LETTERE[r]} {med[r]:.3f} s (×{rap.get(r, float('nan')):.3f}, "
                                              f"{mem.get(r)} GiB)" for r in RAMI if r in med))
    for r, c in res["tempi_dei_run"].items():
        gpus = sorted({(g.get("gpu") or {}).get("nome") or "?" for g in c["gpu"].values()})
        dur = c.get("durata_s_tentativo_scelto")
        lines.append(f"- run {LETTERE[r]} {r}: {c['secondi_mediana']:.3f} s per passo (mediana), "
                     + (f"{dur / 3600:.2f} h di training, " if dur else "")
                     + f"picco {c['memoria_picco_gib']} GiB, GPU {', '.join(gpus)}")
    lines += ["", f"Decisione: {res['decisione']['esito']}"]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("punteggio")
    p.add_argument("--ultimo", type=Path, required=True)
    p.add_argument("--penultimo", type=Path, required=True)
    p.add_argument("--terzultimo", type=Path, required=True)
    p.add_argument("--dati", type=Path, required=True, help="data/f1/zero-1 (passi registrati)")
    p.add_argument("--chiave", type=Path, required=True, help="data/f1/zero-1-chiave")
    p.add_argument("--chiave-pilota", type=Path, required=True)
    p.add_argument("--collaudo", type=Path, required=True, help="collaudo.json del job di collaudo")
    p.add_argument("--riferimento-31992", type=Path, help="run 31992, contesto descrittivo")
    p.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("f1_livello_punteggio.py va eseguito in un job SLURM")
    if "riservato" in str(args.chiave_pilota / "sviluppo"):
        sys.exit("solo sviluppo")
    return cmd_punteggio(args)


if __name__ == "__main__":
    sys.exit(main())
