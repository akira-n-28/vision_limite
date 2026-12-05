#!/usr/bin/env python3
"""Test CPU del punteggio e della regola di scelta delle sei architetture F1 (limite_vl.f1_selezione,
scripts/f1_architetture_punteggio.py; docs/SCHEDA_PILOTA_1.md §22), su chiavi, run e latenze finti:
- struttura dei componenti: coppie del pilota e delle lettere, istanze multimodali con tutte le loro domande, esempi del
  supplemento; errori con una coppia senza variante, un'istanza con due compiti, una sorgente in più;
- punteggio primario esatto (frazioni) e sensibilità 60/15/15/10, media dei soli compiti presenti nello stile;
- regola: riferimento, ammissione coi margini (estremi inclusi), la più veloce fra le ammesse, parità entro la
  variabilità con meno parametri e poi primario maggiore;
- sintesi della latenza: mediana delle ripetizioni, media sugli ingressi, mediana e ampiezza dei giri;
- bootstrap: riproducibile col seme, differenza nulla fra varianti uguali, coppie e istanze ricampionate intere;
- ordine dei giri della latenza (rotazione);
- punteggio di punta a punta su sei run finti da 3.605 passi: valido con la scelta attesa; non valido con un ID mancante
  al passo 2.000, un ordine effettivo diverso, una config diversa, impronte dei congelati diverse, un commit diverso,
  una latenza su un altro checkpoint.
Solo libreria standard, numpy e il codice del progetto (nessun torch)."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from argparse import Namespace
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import f1_architetture_latenza as LAT  # noqa: E402
import f1_architetture_punteggio as P  # noqa: E402
import test_f1_continuazione_punteggio as tcp  # noqa: E402
import test_pilota1_correttore as tcorr  # noqa: E402
from limite_vl import f1_selezione as S  # noqa: E402
from limite_vl import provenance  # noqa: E402

FAILS: list[str] = []
scrivi = tcp.scrivi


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


# ---------------------------------------------------------------- chiavi finte

def mm_chiave(pacchetto: str, senza: tuple[str, ...] = ()) -> list[dict]:
    """Per ogni compito multimodale 3 istanze singole e 2 coppie (stessa domanda), risposte numeriche."""
    rows = []
    for f, compiti in S.COMPITI_MM.items():
        for t in compiti:
            if t in senza:
                continue
            tag = f"{pacchetto[-5:]}-{t.replace('/', '-')}"
            for i in range(3):
                rows.append({"id": f"{tag}-s{i}", "coppia": f"{tag}-s{i}", "variante": None, "compito": t, "famiglia": f,
                             "domanda": f"q {tag} {i}", "tipo_risposta": "numero", "risposta": str(i + 2), "opzioni": None,
                             "contesto": [], "tolleranza_relativa": None, "stile": pacchetto})
            for c in range(2):
                for v, ans in (("a", "5"), ("b", "7")):
                    rows.append({"id": f"{tag}-c{c}{v}", "coppia": f"{tag}-c{c}", "variante": v, "compito": t, "famiglia": f,
                                 "domanda": f"q {tag} coppia {c}", "tipo_risposta": "numero", "risposta": ans,
                                 "opzioni": None, "contesto": [], "tolleranza_relativa": None, "stile": pacchetto})
    return rows


def supplemento_chiave() -> list[dict]:
    rows = []
    for s, n in S.SORGENTI.items():
        for i in range(n):
            t = f"{s}/{'valore' if i % 2 else 'altro'}"
            rows.append({"id": f"{s}{i:03d}", "coppia": f"sup-{s}{i}", "variante": None, "compito": t, "sorgente": s,
                         "domanda": f"q {s} {i}", "tipo_risposta": "numero", "risposta": str(10 + i), "opzioni": None,
                         "contesto": [], "tolleranza_relativa": None})
    return rows


def lettere_chiave() -> list[dict]:
    rows = []
    for t, opts in (("coord/quadrant", ["first", "second", "third", "fourth"]), ("coord/pair_lr", ["left", "right"]),
                    ("coord/pair_ud", ["above", "below"])):
        for c in range(S.COPPIE_LETTERE):
            for v, ans in (("a", opts[0]), ("b", opts[1])):
                rows.append({"id": f"L{t[-2:]}{c:02d}{v}", "coppia": f"{t}-{c}", "compito": t, "variante": v, "risposta": ans,
                             "opzioni": opts, "domanda": f"lettere {t} {c}"})
    return rows


def chiavi_complete(root: Path) -> tuple[Path, Path]:
    ck, pk, _ = tcp.chiavi_finte(root)
    scrivi(ck / "lettere-sviluppo/chiave.jsonl", lettere_chiave())
    scrivi(ck / "elenco-sviluppo/chiave.jsonl", [
        {"id": "E1", "coppia": "c1", "origine": "lettere-sviluppo", "risposta": "A, B", "punti": 2},
        {"id": "E2", "coppia": "c1", "origine": "lettere-sviluppo", "risposta": "B, A", "punti": 2},
        {"id": "E3", "coppia": "s3", "origine": "f1-sviluppo", "risposta": "C, D, E", "punti": 3}])
    scrivi(ck / "mm-sviluppo/chiave.jsonl", mm_chiave("mm-sviluppo"))
    scrivi(ck / "mm-sviluppo-stile-nuovo/chiave.jsonl", mm_chiave("mm-sviluppo-stile-nuovo", senza=("pagine/campo",)))
    scrivi(ck / "supplemento-32090/chiave.jsonl", supplemento_chiave())
    return ck, pk


# ---------------------------------------------------------------- test unitari

def test_struttura(keys: dict):
    st = S.struttura(keys)
    pil = st["geometria|pilota-sviluppo|quadrant"]
    check("struttura: 150 coppie del pilota per compito, due ID per grappolo",
          pil["tipo"] == "coppie" and len(pil["grappoli"]) == 150 and all(len(g) == 2 for g in pil["grappoli"]))
    let = st["geometria|lettere-sviluppo|coord/pair_lr"]
    check("struttura: 30 coppie delle lettere per compito", len(let["grappoli"]) == 30)
    g = st["grafici|mm-sviluppo|grafici/valore"]
    check("struttura: istanze multimodali con tutte le loro domande (3 singole e 2 coppie)",
          g["tipo"] == "esempi" and sorted(len(x) for x in g["grappoli"]) == [1, 1, 1, 2, 2])
    check("struttura: compito assente dallo stile nuovo non inventato",
          "pagine|mm-sviluppo-stile-nuovo|pagine/campo" not in st and "pagine|mm-sviluppo|pagine/campo" in st)
    check("struttura: supplemento per sorgente e compito, un esempio per grappolo",
          sum(len(v["grappoli"]) for n, v in st.items() if n.startswith("supplemento|plotqa|")) == 64
          and all(len(x) == 1 for n, v in st.items() if n.startswith("supplemento|") for x in v["grappoli"]))
    rotta = {**keys, "pilota-sviluppo": [k for k in keys["pilota-sviluppo"] if not (k["coppia"].endswith("0003")
                                                                                     and k["variante"] == "b")]}
    check("struttura: coppia senza variante b rifiutata", raises(lambda: S.struttura(rotta), ValueError))
    mm = [dict(k) for k in keys["mm-sviluppo"]]
    gem = [k for k in mm if k["variante"] == "b"][0]
    gem["compito"] = "grafici/serie" if gem["compito"] != "grafici/serie" else "grafici/valore"
    gem["famiglia"] = "grafici"
    check("struttura: istanza con due compiti rifiutata", raises(lambda: S.struttura({**keys, "mm-sviluppo": mm}), ValueError))
    sup = keys["supplemento-32090"] + [{**keys["supplemento-32090"][0], "id": "X", "sorgente": "altra"}]
    check("struttura: sorgente in più rifiutata", raises(lambda: S.struttura({**keys, "supplemento-32090": sup}), ValueError))


def tot_perfetti(keys: dict) -> dict:
    st = S.struttura(keys)
    corr = {p: {k["id"]: 1 for k in keys[p]} for p in ("pilota-sviluppo", "lettere-sviluppo", "mm-sviluppo",
                                                         "mm-sviluppo-stile-nuovo", "supplemento-32090")}
    return st, corr


def test_punteggi(keys: dict):
    st, corr = tot_perfetti(keys)
    s = S.punteggi(S.totali(S.conteggi(st, corr)))
    check("punteggi: tutto corretto = 1 esatto", all(s[k] == 1 for k in S.PUNTEGGI), {k: str(v) for k, v in s.items()})
    c2 = {p: dict(v) for p, v in corr.items()}
    # pilota coords: una sola variante sbagliata in 30 coppie -> tasso 120/150
    sbagliate = sorted({k["coppia"] for k in keys["pilota-sviluppo"] if k["compito"] == "coords"})[:30]
    for k in keys["pilota-sviluppo"]:
        if k["coppia"] in sbagliate and k["variante"] == "a":
            c2["pilota-sviluppo"][k["id"]] = 0
    # pagine/campo esiste solo negli stili noti: a zero -> pagine noti 2/3, nuovo 1 -> pagine 5/6
    for k in keys["mm-sviluppo"]:
        if k["compito"] == "pagine/campo":
            c2["mm-sviluppo"][k["id"]] = 0
    # formule/dettaglio nello stile nuovo: 1 risposta su 7 sbagliata -> 6/7; formule = 0,5 + 0,5 · (1 + 6/7)/2
    k0 = [k for k in keys["mm-sviluppo-stile-nuovo"] if k["compito"] == "formule/dettaglio"][0]
    c2["mm-sviluppo-stile-nuovo"][k0["id"]] = 0
    # unimer: 3 sbagliate su 60
    for k in [k for k in keys["supplemento-32090"] if k["sorgente"] == "unimer"][:3]:
        c2["supplemento-32090"][k["id"]] = 0
    s = S.punteggi(S.totali(S.conteggi(st, c2)))
    geo = 1 - Fraction(1, 6) * Fraction(30, 150)
    form = Fraction(1, 2) + Fraction(1, 2) * (1 + Fraction(6, 7)) / 2
    pag = Fraction(1, 2) * Fraction(2, 3) + Fraction(1, 2)
    check("punteggi: geometria = media dei sei tassi di coppie", s["geometria"] == geo, str(s["geometria"]))
    check("punteggi: formule con le istanze e lo stile a metà peso", s["formule"] == form, str(s["formule"]))
    check("punteggi: pagine con la media dei soli compiti presenti nello stile", s["pagine"] == pag, str(s["pagine"]))
    check("punteggi: primario 0,25 per famiglia", s["primario"] == (geo + 1 + form + pag) / 4)
    check("punteggi: sensibilità 60/15/15/10",
          s["sensibilita_esposizioni"] == Fraction(60, 100) * geo + Fraction(15, 100) * (1 + form) + Fraction(10, 100) * pag)
    check("punteggi: UniMER 57/60 fuori dal primario, PlotQA 1", s["unimer"] == Fraction(57, 60) and s["plotqa"] == 1)


def stime(primario, geo=1.0, gra=1.0, form=1.0, pag=1.0) -> dict:
    return {"primario": Fraction(primario).limit_denominator(10**6), "geometria": Fraction(geo).limit_denominator(10**6),
            "grafici": Fraction(gra).limit_denominator(10**6), "formule": Fraction(form).limit_denominator(10**6),
            "pagine": Fraction(pag).limit_denominator(10**6), "sensibilita_esposizioni": Fraction(0), "plotqa": Fraction(0),
            "unimer": Fraction(0)}


def test_regola():
    lat = lambda **kw: {v: {"ttft": kw.get(v, (0.2, 0.001))[0], "ampiezza": kw.get(v, (0.2, 0.001))[1]}  # noqa: E731
                        for v in S.VARIANTI}
    par = {"A": 10, "B": 20, "C": 20, "D": 11, "E": 30, "F": 30}
    st = {"A": stime(0.60), "B": stime(0.62), "C": stime(0.59, geo=0.5), "D": stime(0.50), "E": stime(0.59), "F": stime(0.59)}
    r = S.scelta(st, lat(B=(0.25, 0.001), E=(0.19, 0.001)), par)
    check("regola: riferimento = primario maggiore", r["riferimento"] == "B")
    check("regola: ammessa entro 3 punti, esclusa oltre (D) e con una famiglia oltre −5 (C)",
          r["ammesse"] == ["A", "B", "E", "F"] and set(r["escluse"]) == {"C", "D"}, r["escluse"])
    check("regola: fra le ammesse la più veloce al primo token (E)", r["scelta"] == "E" and r["pari_latenza"] == ["E"])
    st2 = {**st, "A": stime(0.59)}  # esattamente −3 punti: ammessa
    r2 = S.scelta(st2, lat(B=(0.25, 0.001)), par)
    check("regola: estremo −3 punti incluso", "A" in r2["ammesse"])
    st3 = {**st, "A": stime(0.60, gra=0.95)}  # esattamente −5 nella famiglia: ammessa
    check("regola: estremo −5 punti nella famiglia incluso", "A" in S.scelta(st3, lat(), par)["ammesse"])
    r4 = S.scelta(st, lat(A=(0.2005, 0.001), B=(0.25, 0.001), E=(0.2, 0.0002), F=(0.2, 0.0002)), par)
    check("regola: alla pari entro la variabilità sceglie meno parametri visivi (A)",
          r4["scelta"] == "A" and set(r4["pari_latenza"]) == {"A", "E", "F"}, r4["pari_latenza"])
    st5 = {**st, "E": stime(0.595)}
    r5 = S.scelta(st5, lat(A=(0.3, 0.001), B=(0.3, 0.001), E=(0.2, 0.001), F=(0.2, 0.001)), par)
    check("regola: a parità di latenza e parametri il primario maggiore (E su F)", r5["scelta"] == "E")
    check("graduatoria: ordine del primario", S.graduatoria(st)[:2] == ["B", "A"])


def test_latenza():
    righe = []
    for v, base in (("A", 0.100), ("B", 0.120)):
        for g in range(5):
            for i, x in enumerate(("i1", "i2")):
                for r, d in enumerate((0.0, 0.004, -0.002)):
                    righe.append({"variante": v, "giro": g, "id": x, "ripetizione": r,
                                  "ttft_s": base + 0.01 * i + d + 0.001 * g, "prefill_s": base / 2})
    s = S.riassumi_latenza(righe, {"i1": "grafici", "i2": "formule"})
    # mediana delle ripetizioni = base + 0,01 i + 0,001 g; media sugli ingressi = base + 0,005 + 0,001 g
    check("latenza: mediana dei giri", abs(s["A"]["ttft_s"]["mediana"] - 0.107) < 1e-12, s["A"]["ttft_s"])
    check("latenza: ampiezza = massimo − minimo dei giri", abs(s["A"]["ttft_s"]["ampiezza"] - 0.004) < 1e-12)
    check("latenza: per famiglia", abs(s["B"]["ttft_s"]["per_famiglia"]["formule"] - 0.132) < 1e-12)
    check("latenza: rotazione delle varianti nei giri", LAT.ordine_giro(0) == list("ABCDEF")
          and LAT.ordine_giro(2) == list("CDEFAB") and LAT.ordine_giro(6) == list("ABCDEF"))
    rotte = [r for r in righe if not (r["variante"] == "A" and r["giro"] == 3 and r["id"] == "i2")]
    check("latenza: ingressi mancanti in un giro rifiutati", raises(lambda: S.riassumi_latenza(rotte), ValueError))


def test_bootstrap(keys: dict):
    st, corr = tot_perfetti(keys)
    c = {p: dict(v) for p, v in corr.items()}
    for k in keys["pilota-sviluppo"][::3]:
        c["pilota-sviluppo"][k["id"]] = 0
    for k in keys["mm-sviluppo"][::4]:
        c["mm-sviluppo"][k["id"]] = 0
    cont = {"A": S.conteggi(st, corr), "B": S.conteggi(st, c), "C": S.conteggi(st, c)}
    r1, r2 = S.bootstrap(cont, repliche=300), S.bootstrap(cont, repliche=300)
    check("bootstrap: riproducibile col seme", all((r1[v][k] == r2[v][k]).all() for v in cont for k in S.PUNTEGGI))
    stm = {v: S.punteggi(S.totali(cont[v])) for v in cont}
    d = S.differenze(stm, r1, confronti=(("C", "B"), ("B", "A")))
    check("bootstrap: differenza nulla fra varianti uguali", d["C-B"]["primario"]["ic95"] == [0.0, 0.0]
          and d["C-B"]["primario"]["differenza"] == 0.0)
    check("bootstrap: B − A negativo con IC95 sotto zero", d["B-A"]["primario"]["ic95"][1] < 0
          and d["B-A"]["primario"]["differenza"] < 0, d["B-A"]["primario"])
    # le istanze si ricampionano intere: nel componente con coppie di 2 domande e singole il denominatore varia,
    # nelle coppie del pilota resta 150
    import numpy as np
    rng = np.random.default_rng(1)
    n = np.asarray(cont["A"]["grafici|mm-sviluppo|grafici/valore"]["n"])
    check("bootstrap: istanze multimodali intere (denominatore fra 5 e 10)", sorted(n.tolist()) == [1, 1, 1, 2, 2]
          and set(n[rng.integers(0, 5, (200, 5))].sum(axis=1).tolist()) <= set(range(5, 11)))
    check("bootstrap: coppie del pilota come unità (n = 1 per coppia)",
          set(cont["A"]["geometria|pilota-sviluppo|coords"]["n"]) == {1})


# ---------------------------------------------------------------- punta a punta

ORDINE = [(i // 16, f"scena-{i:05d}") for i in range(S.ESPOSIZIONI)]


def dati_finti(root: Path) -> Path:
    d = root / "dati"
    d.mkdir()
    with open(d / "ordine.tsv", "w", encoding="utf-8") as fh:
        fh.write("passo\tposizione\tscena\tsha256_png\n")
        for i, (p, s) in enumerate(ORDINE):
            fh.write(f"{p}\t{i % 16}\t{s}\t{'0' * 64}\n")
    (d / "manifest.json").write_text(json.dumps({"ordine": {"passi": S.PASSO_FINALE,
                                                            "ordine_tsv_sha256": provenance.sha256_file(d / "ordine.tsv")}}))
    return d


def predizioni_con_errori(key: list[dict], sbagliati: set[str]) -> list[dict]:
    return [{"id": k["id"], "testo": "nessuna" if k["id"] in sbagliati else k["risposta"], "eos": True, "token_generati": 2}
            for k in key]


def run_architettura(base: Path, x: str, keys: dict, errori: dict, commit: str = "c" * 40, impronta: str = "v",
                     ordine=None, cfg_extra: dict | None = None, mancante: tuple | None = None) -> Path:
    d = base / x
    job = 34000 + "ABCDEF".index(x)
    e = tcp.esito(job, True, True, S.PASSO_FINALE, S.PASSO_FINALE)
    e["durata_s"] = 3600.0
    e["addestramento"].update({"inizializzazione_verificata": True,
                               "congelati_identici": {"vision": True, "language_model": True},
                               "impronta_congelati": {"vision": {"prima": impronta, "dopo": impronta},
                                                      "language_model": {"prima": "l", "dopo": "l"}}})
    tcp.run_finto(d, S.PASSO_FINALE, [(job, e)], [(0, S.PASSO_FINALE)])
    cfg = json.loads((ROOT / S.CONFIG[x]).read_text(encoding="utf-8"))
    cfg.update(cfg_extra or {})
    (d / "config.json").write_text(json.dumps(cfg))
    (d / f"manifest-{job}.json").write_text(json.dumps({"codice": {"commit": commit}, "nodo": "nodo1",
                                                        "gpu": {"nome": "GPU finta", "uuid": "GPU-1"}}))
    with open(d / "consumati.tsv", "w", encoding="utf-8") as fh:
        fh.write("passo\tscena\n")
        for p, s in (ordine or ORDINE):
            fh.write(f"{p}\t{s}\n")
    ck = d / "checkpoint" / f"passo-{S.PASSO_FINALE:06d}"
    ck.mkdir(parents=True)
    b, rami, modo = S.ARCHITETTURA[x]
    (ck / "vl_config.json").write_text(json.dumps({"vision_feature_block": b, "aux_reinjection": modo,
                                                   "vision_aux": [{"blocco_vit": k, "inserimento": i} for k, i in rami] or None}))
    (ck / "vl_adapter.safetensors").write_bytes(f"pesi {x}".encode())
    for step, names in ((500, cfg["valutazioni_intermedie"]), (2000, cfg["valutazioni_intermedie"]),
                        (S.PASSO_FINALE, cfg["valutazioni_finali"])):
        for n in names:
            key = keys[n]
            rows = predizioni_con_errori(key, errori.get(n, set()) if step == S.PASSO_FINALE else set())
            if mancante == (step, n):
                rows = rows[1:]
            scrivi(d / f"predizioni/{n}-passo-{step:06d}.jsonl", rows)
    return d


def latenza_finta(path: Path, runs: Path, ttft: dict, ampiezza: float = 0.001, adapter_di: dict | None = None) -> Path:
    var = {}
    for v in S.VARIANTI:
        ck = runs / v / "checkpoint" / f"passo-{S.PASSO_FINALE:06d}"
        var[v] = {"checkpoint": str(ck), "adapter_sha256": (adapter_di or {}).get(v) or provenance.sha256_file(ck / "vl_adapter.safetensors"),
                  "parametri_visivi_attivi": {"A": 100, "B": 130, "C": 130, "D": 110, "E": 150, "F": 150}[v]}
    sint = {v: {"ttft_s": {"mediana": ttft[v], "ampiezza": ampiezza}, "prefill_s": {"mediana": ttft[v] - 0.01, "ampiezza": ampiezza}}
            for v in S.VARIANTI}
    path.write_text(json.dumps({"formato": P.FORMATO_LATENZA, "esito": "conforme", "job_id": "34100",
                                "gpu": {"nome": "GPU finta", "uuid": "GPU-1"}, "varianti": var, "sintesi": sint}))
    return path


def tsv_finto(path: Path, keys: dict) -> Path:
    ids = [k["id"] for k in keys["f1-addestramento-campione"]]
    lines = ["id\tsha256\tclasse"] + [f"{i}\t{'0' * 64}\t{P.CLASSE_VISTA if j < 10 else 'immagine assente'}"
                                     for j, i in enumerate(ids)]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_punta_a_punta(tmp: Path):
    ck, pk = chiavi_complete(tmp)
    keys = P.carica_chiavi(ck, pk)
    dati = dati_finti(tmp)
    tsv = tsv_finto(tmp / "campione.tsv", keys)
    gra_nuovo = {k["id"] for k in keys["mm-sviluppo-stile-nuovo"] if k["compito"] == "grafici/valore"}
    pil_coppie = sorted({k["coppia"] for k in keys["pilota-sviluppo"] if k["compito"] == "intersections"})
    errori = {"A": {}, "B": {"mm-sviluppo-stile-nuovo": gra_nuovo},  # grafici 5/6: primario −1/24, escluso (oltre −3)
              "C": {"pilota-sviluppo": {k["id"] for k in keys["pilota-sviluppo"] if k["coppia"] in pil_coppie[:3]}},
              "D": {}, "E": {"supplemento-32090": {"plotqa000"}}, "F": {}}

    def fa(nome: str, latenze: dict, **mod) -> tuple[int, dict]:
        runs = tmp / nome / "run"
        for x in S.VARIANTI:
            run_architettura(runs, x, keys, errori[x], **mod.get(x, {}))
        lat = latenza_finta(tmp / nome / "latenza.json", runs, latenze, adapter_di=mod.get("adapter_di"))
        out = tmp / nome / "punteggio"
        code = P.cmd_punteggio(Namespace(runs=runs, dati=dati, chiave=ck, chiave_pilota=pk, latenza=lat, tsv_32109=tsv,
                                         out=out))
        return code, json.loads((out / "punteggi.json").read_text())

    ttft = {"A": 0.150, "B": 0.149, "C": 0.152, "D": 0.160, "E": 0.165, "F": 0.170}
    code, r = fa("valido", ttft)
    falliti = sorted(k for k, v in r["controlli"].items() if not v)
    check("punta a punta: valido", code == 0 and r["validi"], falliti)
    d = r.get("decisione", {})
    check("punta a punta: riferimento A (pari con D, F a 1; meno parametri), B esclusa, scelta A",
          d.get("riferimento") == "A" and "B" not in d.get("ammesse", []) and d.get("scelta") == "A", d)
    check("punta a punta: C ammessa (geometria −1/300) ma più lenta",
          "C" in d.get("ammesse", []) and d.get("piu_veloce") == "A")
    check("punta a punta: punteggi intermedi ai passi 500 e 2.000",
          set(r.get("letture_intermedie", {})) == {"500", "2000"}
          and r["letture_intermedie"]["500"]["punteggi"]["B"]["primario"] == 1.0)
    check("punta a punta: PlotQA di E 63/64", abs(r["passi"]["E"][str(S.PASSO_FINALE)]["punteggi"]["plotqa"] - 63 / 64) < 1e-12)
    check("punta a punta: confronti principali", sorted(r.get("confronti", {})) == sorted(f"{a}-{b}" for a, b in S.CONFRONTI))
    check("punta a punta: per_id e TABELLA scritti", (tmp / "valido/punteggio/per_id.jsonl").is_file()
          and "Decisione" in (tmp / "valido/punteggio/TABELLA.md").read_text())
    vis = r["passi"]["A"][str(S.PASSO_FINALE)].get("addestramento_visto", {})
    check("punta a punta: esempi del training visti (dal TSV)", vis.get("visti_106", {}).get("n") == 10, vis)
    cdi = r["passi"]["A"][str(S.PASSO_FINALE)]["coppie_domanda_identica"]
    check("punta a punta: controllo visivo sulle coppie a domanda identica",
          cdi["mm-sviluppo"]["grafici|grafici/valore"]["coppie"] == 2
          and cdi["mm-sviluppo"]["grafici|grafici/valore"]["corretta_meno_scambiata"] == 1.0
          and "pilota-sviluppo" in cdi and "lettere-sviluppo" in cdi)
    code2, r2 = fa("veloce-c", {**ttft, "C": 0.140})
    check("punta a punta: C più veloce oltre la variabilità diventa la scelta", code2 == 0 and r2["decisione"]["scelta"] == "C")

    casi = {
        "ID mancante al passo 2000": ({"D": {"mancante": (2000, "mm-sviluppo")}}, "valutazioni_complete_D"),
        "ordine effettivo diverso": ({"E": {"ordine": ORDINE[:16] + list(reversed(ORDINE[16:32])) + ORDINE[32:]}},
                                     "ordine_effettivo_uguale_a_ordine_tsv_E"),
        "config diversa": ({"F": {"cfg_extra": {"lr": 0.002}}}, "config_registrata_F"),
        "impronte dei congelati diverse": ({"B": {"impronta": "w"}}, "impronte_dei_congelati_uguali_nei_sei_run"),
        "commit diverso": ({"C": {"commit": "d" * 40}}, "stesso_commit_nei_sei_run"),
        "latenza su un altro checkpoint": ({"adapter_di": {"A": "0" * 64}}, "latenza_conforme_sui_checkpoint_finali_stessa_gpu"),
    }
    for i, (nome, (mod, chiave)) in enumerate(casi.items()):
        code, r = fa(f"caso{i}", ttft, **mod)
        check(f"punta a punta: non valido con {nome}", code == 1 and not r["validi"] and r["controlli"].get(chiave) is False
              and r["decisione"]["scelta"] is None, sorted(k for k, v in r["controlli"].items() if not v))


def test_caso_noto(tmp: Path):
    ck, pk = chiavi_complete(tmp)
    keys = P.carica_chiavi(ck, pk)
    r = P.caso_noto(keys, S.struttura(keys), tmp / "caso")
    check("caso noto della verifica sulle chiavi finte", r["ok"], r["controlli"])


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        ck, pk = chiavi_complete(Path(td))
        keys = P.carica_chiavi(ck, pk)
        test_struttura(keys)
        test_punteggi(keys)
        test_bootstrap(keys)
    test_regola()
    test_latenza()
    for fn in (test_caso_noto, test_punta_a_punta):
        with tempfile.TemporaryDirectory() as td:
            fn(Path(td))
    print(f"\n{len(FAILS)} falliti" if FAILS else "\ntutti i controlli superati")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
