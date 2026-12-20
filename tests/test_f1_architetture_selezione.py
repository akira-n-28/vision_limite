#!/usr/bin/env python3
"""Test CPU del punteggio condiviso dei pacchetti F1 (limite_vl.f1_selezione e limite_vl.f1_valutazione; esempi del
training visti secondo il TSV del 32109 con scripts/f1_architetture_3.py), su chiavi e predizioni finte:
- struttura dei componenti: coppie del pilota e delle lettere, istanze multimodali con tutte le loro domande, esempi del
  supplemento; errori con una coppia senza variante, un'istanza con due compiti, una sorgente in più;
- punteggio primario esatto (frazioni) e sensibilità 60/15/15/10, media dei soli compiti presenti nello stile;
- regola: riferimento, ammissione coi margini (estremi inclusi), la più veloce fra le ammesse, parità entro la
  variabilità con meno parametri e poi primario maggiore;
- sintesi della latenza: mediana delle ripetizioni, media sugli ingressi, mediana e ampiezza dei giri;
- bootstrap: riproducibile col seme, differenza nulla fra varianti uguali, coppie e istanze ricampionate intere;
- ordine dei giri della latenza (rotazione);
- un passo valutato da predizioni con errori in posizioni note: ogni file di predizioni aperto una volta, con lo
  sha256 dei byte letti; risposte sbagliate per ID, famiglie, primario e sensibilità esatti, PlotQA 63/64 e UniMER
  fuori dal primario, coppie a domanda identica con l'immagine scambiata ricavata, esempi del training visti secondo
  il TSV e gli altri; un pacchetto con un ID mancante, duplicato o inatteso resta senza punteggio e il primario non
  si calcola.
Chiavi finte (chiavi_complete), predizioni con errori, dati e TSV finti, ORDINE e stime servono anche a
tests/test_f1_architetture_3.py, test_f1_encoder_bf16.py e test_f1_efficienza.py. La simulazione dei sei run A–F da
3.605 passi per la CLI ritirata (punta a punta, caso noto) si legge alla revisione 795316a.
Solo libreria standard, numpy e il codice del progetto (nessun torch)."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import f1_architetture_3 as FA3  # noqa: E402
import f1_architetture_latenza as LAT  # noqa: E402
import test_f1_continuazione_punteggio as tcp  # noqa: E402
from limite_vl import f1_selezione as S  # noqa: E402
from limite_vl import f1_valutazione as V  # noqa: E402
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


# ---------------------------------------------------------------- predizioni, dati e TSV finti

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


def tsv_finto(path: Path, keys: dict) -> Path:
    ids = [k["id"] for k in keys["f1-addestramento-campione"]]
    lines = ["id\tsha256\tclasse"] + [f"{i}\t{'0' * 64}\t{FA3.CLASSE_VISTA if j < 10 else 'immagine assente'}"
                                     for j, i in enumerate(ids)]
    path.write_text("\n".join(lines) + "\n")
    return path


# ---------------------------------------------------------------- un passo valutato dalle predizioni

PACCHETTI = ("pilota-sviluppo", "lettere-sviluppo", "mm-sviluppo", "mm-sviluppo-stile-nuovo", "supplemento-32090",
             "f1-addestramento-campione")


def scrivi_passo(d: Path, righe: dict[str, list[dict]]) -> dict[str, Path]:
    for p, rows in righe.items():
        scrivi(d / f"{p}.jsonl", rows)
    return {p: d / f"{p}.jsonl" for p in righe}


def aperture(f, cartella: Path):
    """Risultato di f() e file aperti sotto `cartella` durante la chiamata (evento di audit «open»)."""
    aperti, attivo = [], [True]
    sys.addaudithook(lambda ev, a: aperti.append(str(a[0])) if attivo[0] and ev == "open" else None)
    try:
        return f(), [x for x in aperti if x.startswith(str(cartella))]
    finally:
        attivo[0] = False


def test_valutazione(tmp: Path):
    ck, pk = chiavi_complete(tmp)
    keys = V.carica_chiavi(ck, pk)
    strutt = S.struttura(keys)
    cella = {k["id"] for k in keys["mm-sviluppo-stile-nuovo"] if k["compito"] == "pagine/cella"}
    errori = {"pilota-sviluppo": {k["id"] for k in keys["pilota-sviluppo"]  # coords: 149 coppie su 150
                                  if k["coppia"] == "prova-coords-0000" and k["variante"] == "a"},
              "lettere-sviluppo": {"Llr00b"},  # pair_lr: 29 coppie su 30
              "mm-sviluppo": {"luppo-grafici-valore-c0b"},  # risponde 5, il gold della variante a: valore 6/7
              "mm-sviluppo-stile-nuovo": {"nuovo-formule-dettaglio-s0"} | cella,  # dettaglio 6/7, cella 0
              "supplemento-32090": {"plotqa000", "unimer000", "unimer001"},
              "f1-addestramento-campione": {"Fsha0", "Fpol0"}}  # uno dei 10 visti nel TSV, uno degli altri 8
    righe = {p: predizioni_con_errori(keys[p], errori[p]) for p in PACCHETTI}
    for r in righe["mm-sviluppo"]:
        if r["id"] == "luppo-grafici-valore-c0b":
            r["testo"] = "5"
    passo = scrivi_passo(tmp / "passo", righe)
    s, aperti = aperture(lambda: V.valuta_passo(passo, keys), tmp / "passo")
    check("valutazione: ogni file di predizioni aperto una volta, sha256 registrato dei byte letti",
          sorted(aperti) == sorted(str(q) for q in passo.values())
          and all(s["file"][p] == {"file": str(q), "sha256": hashlib.sha256(q.read_bytes()).hexdigest()}
                  for p, q in passo.items()), f"{len(aperti)} aperture per {len(passo)} file")
    check("valutazione: pacchetti completi, primario e supplemento calcolabili",
          not s["incompleti"] and V.ha_primario(s), s["incompleti"])
    cor = V.corretti(s, keys)
    check("valutazione: ID di ogni pacchetto, risposte sbagliate uguali agli errori scelti",
          sorted(cor) == sorted(PACCHETTI[:5]) and all(sorted(cor[p]) == sorted(k["id"] for k in keys[p])
                                                       and {i for i, x in cor[p].items() if not x} == errori[p] for p in cor))
    st, cont = V.stime_passo(s, keys, strutt)
    geo = 1 - (Fraction(1, 150) + Fraction(1, 30)) / 6  # media dei sei tassi di coppie
    gra = (Fraction(20, 21) + 1) / 2  # stili noti (6/7 + 1 + 1) / 3, stile nuovo 1
    form = (1 + Fraction(13, 14)) / 2  # stili noti 1, stile nuovo (1 + 6/7) / 2
    pag = (1 + Fraction(1, 2)) / 2  # stili noti 1, stile nuovo (0 + 1) / 2
    check("valutazione: famiglie esatte dalle predizioni",
          (st["geometria"], st["grafici"], st["formule"], st["pagine"]) == (geo, gra, form, pag),
          {k: str(st[k]) for k in S.FAMIGLIE})
    check("valutazione: primario 0,25 per famiglia e sensibilità 60/15/15/10, senza il supplemento",
          st["primario"] == (geo + gra + form + pag) / 4 and st["sensibilita_esposizioni"]
          == Fraction(60, 100) * geo + Fraction(15, 100) * (gra + form) + Fraction(10, 100) * pag)
    check("valutazione: PlotQA 63/64 e UniMER 58/60 a parte; coordinate 149/150 nei componenti",
          st["plotqa"] == Fraction(63, 64) and st["unimer"] == Fraction(58, 60)
          and (cont["geometria|pilota-sviluppo|coords"]["totale_c"], cont["geometria|pilota-sviluppo|coords"]["totale_n"])
          == (149, 150), {k: str(st[k]) for k in ("plotqa", "unimer")})
    cdi = V.coppie_domanda_identica(s, keys)
    val, serie = cdi["mm-sviluppo"]["grafici|grafici/valore"], cdi["mm-sviluppo"]["grafici|grafici/serie"]
    check("coppie a domanda identica: b risponde col gold di a, scambiata ricavata corretta per a, un cambio su due",
          (val["coppie"], val["coppie_corrette"], val["corrette"], val["scambiate_corrette"], val["cambi"]) == (2, 1, 3, 1, 1)
          and val["accuratezza_variante"] == {"a": 1.0, "b": 0.5} and val["corretta_meno_scambiata"] == 0.5, val)
    check("coppie a domanda identica: senza errori corretta − scambiata 1 e un cambio per coppia; compito tutto "
          "sbagliato 0", serie["corretta_meno_scambiata"] == 1.0 and serie["quota_cambi"] == 1.0
          and cdi["mm-sviluppo-stile-nuovo"]["pagine|pagine/cella"]["corretta_meno_scambiata"] == 0)
    lr = cdi["lettere-sviluppo"]["coord/pair_lr"]
    check("coppie a domanda identica: lettere (29 coppie su 30) e pilota con l'immagine scambiata ricavata",
          lr["coppie_corrette"] == 29 and lr["corretta_meno_scambiata"] == 59 / 60
          and cdi["pilota-sviluppo"]["coords"]["coppie_corrette"] == 149
          and all(v["immagine_scambiata"] is not None for v in cdi["pilota-sviluppo"].values()), lr)
    visti, info = FA3.ids_visti_32109(tsv_finto(tmp / "campione.tsv", keys))
    vis = FA3.addestramento_visto(s, keys, visti)
    check("esempi del training: 10 visti nel TSV con 9 corrette, 8 altri con 7",
          info["righe"] == 18 and info["classi"] == {FA3.CLASSE_VISTA: 10, "immagine assente": 8}
          and (vis["visti_106"]["n"], vis["visti_106"]["corrette"], vis["altri_80"]["n"], vis["altri_80"]["corrette"])
          == (10, 9, 8, 7), vis)
    difetti = {"mm-sviluppo": ("mancanti", "mancante", lambda r: r[1:]),
               "supplemento-32090": ("duplicati", "duplicato", lambda r: r + r[:1]),
               "lettere-sviluppo": ("inattesi", "inatteso", lambda r: r + [{**r[0], "id": "inatteso"}])}
    for i, (p, (campo, difetto, guasta)) in enumerate(difetti.items()):
        si = V.valuta_passo(scrivi_passo(tmp / f"incompleto-{i}", {**righe, p: guasta(righe[p])}), keys)
        check(f"pacchetto incompleto ({p}, un ID {difetto}): senza punteggio, primario non calcolato",
              si["incompleti"] == [p] and si["completezza"][p][campo] == 1 and p not in si and not V.ha_primario(si),
              si["incompleti"])


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        ck, pk = chiavi_complete(Path(td))
        keys = V.carica_chiavi(ck, pk)
        test_struttura(keys)
        test_punteggi(keys)
        test_bootstrap(keys)
    test_regola()
    test_latenza()
    with tempfile.TemporaryDirectory() as td:
        test_valutazione(Path(td))
    print(f"\n{len(FAILS)} falliti" if FAILS else "\ntutti i controlli superati")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
