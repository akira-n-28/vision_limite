#!/usr/bin/env python3
"""Collaudo del pilota di algebra dal grafico (limite_vl.algebra_grafico, _verifica, _correttore; scheda §28), con casi
dall'esito noto fissati prima di vedere le predizioni:
- controllo noto: f(x) = (x − 1)² − 4 e g(x) = 2x − 1 danno somma 4 e prodotto −2; con la pendenza 1 la somma è 3 e il
  prodotto resta −2; un solo fatto cambiato (l'ordinata di B), stessa domanda e gold diverso;
- identità della geometria: invariante per lettere, nomi, colori e stile; uguale per punti diversi sulle stesse formule;
  confrontabile con pilota1.instance_digest delle specifiche di synth (int dove intero, float 0.5 e 0.25);
- verifica indipendente: premesse e gold ricostruiti dal solo layout disegnato uguali a quelli del generatore; un
  marcatore spostato cambia le premesse ricostruite e il confronto lo segnala; una lettera tolta rende la figura non
  ricostruibile;
- correttore: forme esatte equivalenti accettate, risposte errate, uscite senza risposta finale, soluzione corretta più
  breve della derivazione registrata;
- composizione del lotto con una validazione finta: deterministica, controllo alla base 0, quote rispettate, varianti
  che cambiano il gold del loro compito; chiavi conservate all'accettazione ed esportate, che rigenerano le istanze
  anche quando la validazione scarta tentativi (la posizione nell'insieme non è la chiave, scheda §28.10);
- corrispondenza fra config, manifest dell'inferenza e predizioni prima del punteggio, su dati finti: ogni alterazione
  (digest o contenuto della config, lotto, condizioni, ID, budget per riga, generazione incoerente col budget, sha256
  delle predizioni) è segnalata;
- con i dati autentici (pacchetto sviluppo-1, inferenza 32730 e punteggio 32731, se presenti; obbligatori con
  LIMITE_ALGEBRA_DATI=1): il punteggio riproduce i conteggi e le righe del 32731; copie con gli stessi ID ma digest della
  config incompatibile, budget per riga alterato, generazione troncata o budget diverso in tutta l'inferenza sono
  rifiutate senza scrivere nulla; gli abbinamenti della condizione neutra_trascritta sono conformi e uno scambio di testi
  o d'immagine è segnalato;
- `<think>` aperto (§28.11): prefill e prefisso del correttore, il <think> aperto fuori dai contratti di addestramento;
  prompt di C3 dei due contratti preparati come quello di generazione del trainer, salvo il prefill; risposte
  dall'esito noto valutate dopo «<think>» (conta il testo dopo l'ultimo </think>, un ragionamento non chiuso resta
  senza risposta finale); config registrata con lotto, ID, budget e correttori della misura chiusa; lettura secondaria
  del ragionamento. Coi dati autentici (anche inferenza 32771 e punteggio 32772): il codice generalizzato riproduce il
  punteggio del 32772; ingressi uguali a quelli del 32771; punteggio completo su un'inferenza finta dall'esito noto;
  rifiuto di un'inferenza col <think> aperto attribuita alla config chiusa e di prompt registrati col prefill vuoto;
- `genera` con un modello finto: testo e token generati fino al primo EOS, token grezzi, arresto, sincronizzazioni.
Il rendering usa matplotlib (in un job CPU o sul portatile)."""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import algebra_grafico as S  # noqa: E402  (scripts/algebra_grafico.py)
from limite_vl import algebra_grafico as G  # noqa: E402
from limite_vl import algebra_grafico_correttore as C  # noqa: E402
from limite_vl import algebra_grafico_verifica as VF  # noqa: E402
from limite_vl import pilota1, provenance, synth  # noqa: E402
from limite_vl.processing import EOS_ID  # noqa: E402

FAILS = []
STILE = {"lw": 1.8, "font": 15, "font_family": "DejaVu Sans", "width": 576, "height": 576}


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


def controllo(**kw) -> G.Istanza:
    args = {"V": (1, -4), "P": (4, 5), "A": (0, -1), "B": (2, 3), "nome_parabola": "f", "lettere": ("V", "P", "A", "B"),
            "stile": dict(STILE)}
    args.update(kw)
    return G.Istanza(**args)


def test_controllo():
    k = controllo()
    check("controllo: a, h, k, m, c", (k.a, k.h, k.k, k.m, k.c) == (1, 1, -4, 2, -1), (k.a, k.h, k.k, k.m, k.c))
    check("controllo: somma 4, prodotto -2", (k.somma(), k.prodotto()) == (4, -2), (k.somma(), k.prodotto()))
    check("controllo: ammesso dai vincoli", G.problemi_matematici(k) == [], G.problemi_matematici(k))
    v = G.controfattuale(k, "pendenza", 1)
    check("controllo con pendenza 1: m = 1, c = -1", (v.m, v.c) == (1, -1), (v.m, v.c))
    check("controllo con pendenza 1: somma 3, prodotto -2", (v.somma(), v.prodotto()) == (3, -2), (v.somma(), v.prodotto()))
    check("controfattuale: un solo fatto cambiato", G.fatti_cambiati(k, v) == ["retta_2.y"], G.fatti_cambiati(k, v))
    check("controfattuale: stessa domanda algebrica, gold diverso",
          G.domanda(k, "somma") == G.domanda(v, "somma") and G.gold(k, "somma") != G.gold(v, "somma"))
    check("controfattuale: stessa domanda di lettura su B, gold diverso",
          G.domanda(k, "lettura", "retta_2") == G.domanda(v, "lettura", "retta_2") == "What are the coordinates of point B?"
          and (G.gold(k, "lettura", "retta_2"), G.gold(v, "lettura", "retta_2")) == ("(2, 3)", "(2, 1)"))
    check("prodotto invariato dalla pendenza", G.gold(k, "prodotto") == G.gold(v, "prodotto") == "-2")
    check("controllo: due intersezioni, una fuori dalla figura", G.finestra(k) == "una_fuori" and G.finestra(v) == "dentro",
          (G.finestra(k), G.finestra(v)))
    check("CONTROLLO del lotto uguale al controllo noto",
          (G.CONTROLLO["V"], G.CONTROLLO["P"], G.CONTROLLO["A"], G.CONTROLLO["B"], G.CONTROLLO["nuovo"])
          == ((1, -4), (4, 5), (0, -1), (2, 3), 1))
    prem = G.premesse(k)
    check("premesse: punti e ruoli, senza equazioni né risposta",
          prem == "f is a parabola with vertex V(1, -4) that also passes through P(4, 5). g is a line through A(0, -1) "
                  "and B(2, 3)." and "=" not in prem and "^" not in prem, prem)
    q = G.domanda(k, "somma")
    check("domanda: funzioni su tutti i reali, intersezioni anche fuori dalla figura",
          "all real x" in q and "outside the plotted area" in q and q.startswith("What is the sum of the x-coordinates"), q)


def test_identita():
    k = controllo()
    k2 = controllo(nome_parabola="g", lettere=("K", "M", "N", "Q"),
                   stile={"lw": 1.1, "font": 13, "font_family": "DejaVu Serif", "width": 512, "height": 640})
    check("identità: invariante per nomi, lettere e stile",
          G.digest_geometria(k) == G.digest_geometria(k2) and G.digest_problema(k) == G.digest_problema(k2))
    k3 = controllo(P=(-2, 5), B=(3, 5))  # stesse formule, altri punti segnati
    check("identità: stesse formule con altri punti -> stessa geometria, problema diverso",
          G.digest_geometria(k) == G.digest_geometria(k3) and G.digest_problema(k) != G.digest_problema(k3))
    spec = {"family": "function", "curves": [{"kind": "parabola", "name": "f", "a": 1, "h": 1, "k": -4},
                                             {"kind": "line", "name": "g", "a": 2, "b": -1}]}
    check("identità: uguale a pilota1.instance_digest della specifica synth", G.digest_geometria(k) == pilota1.instance_digest(spec))
    half = G.Istanza(V=(0, 1), P=(2, 3), A=(0, -3), B=(2, -2), stile=dict(STILE))  # a = 1/2, m = 1/2
    spec_half = {"family": "function", "curves": [{"kind": "parabola", "name": "f", "a": 0.5, "h": 0, "k": 1},
                                                  {"kind": "line", "name": "g", "a": 0.5, "b": -3}]}
    check("identità: coefficienti 1/2 come float 0.5 di synth", G.digest_geometria(half) == pilota1.instance_digest(spec_half))
    third = G.Istanza(V=(0, 1), P=(3, 2), A=(0, -3), B=(3, -2), stile=dict(STILE))  # a = 1/9, m = 1/3
    check("identità: coefficienti non binari in forma «p/q», mai uguali a synth",
          G.geometria(third)["curves"] == [["line", "1/3", -3], ["parabola", "1/9", 0, 1]], G.geometria(third))
    spec = G.specifica(k2)
    check("specifica: rilettura uguale", G.da_specifica(spec) == k2 and G.da_specifica(spec).stile == k2.stile)
    bad = copy.deepcopy(spec)
    bad["coefficienti"]["m"] = "3"
    try:
        G.da_specifica(bad)
        check("specifica: coefficienti incoerenti rifiutati", False)
    except ValueError:
        check("specifica: coefficienti incoerenti rifiutati", True)


def test_verifica():
    import numpy as np

    k = controllo()
    image, layout = G.rendi(k)
    check("resa: dimensioni dello stile", image.size == (576, 576), image.size)
    pr = VF.ricostruisci(layout)
    want = {"vertice": ("V", (1, -4)), "parabola": ("P", (4, 5)), "retta": [("A", (0, -1)), ("B", (2, 3))],
            "nome_parabola": "f", "nome_retta": "g"}
    check("verifica: premesse ricostruite dal layout", VF.confronta(pr, want) == [], VF.confronta(pr, want))
    wrong = {**want, "retta": [("A", (0, -1)), ("B", (2, 1))]}
    check("verifica: premesse diverse da quelle attese segnalate", len(VF.confronta(pr, wrong)) == 1, VF.confronta(pr, wrong))
    g = VF.gold_da_premesse(pr)
    check("verifica: gold dal disegno 4 e -2", (g["somma"], g["prodotto"]) == (4, -2), (g["somma"], g["prodotto"]))
    check("verifica: numeri della soluzione", VF.verifica_soluzione(G.soluzione(k)["valori"], pr) == [])
    check("verifica: marcatori visibili nei pixel", VF.raster(np.asarray(image), layout) == [], VF.raster(np.asarray(image), layout))
    check("verifica: il layout non contiene i coefficienti",
          not any(key in layout for key in ("spec", "coefficienti", "curves")) and "a" not in layout, sorted(layout))
    # un marcatore spostato di un'unità verso l'alto: B letto in (2, 4), gold diversi, confronto che lo segnala
    moved = copy.deepcopy(layout)
    ux = layout["transform"]["ux"]
    for it in moved["items"]:
        if it.get("gid") == "point:B":
            it["bbox"] = [it["bbox"][0], it["bbox"][1] - ux, it["bbox"][2], it["bbox"][3] - ux]
    try:
        pr2 = VF.ricostruisci(moved)
        check("verifica: marcatore spostato fuori dalla retta non ricostruibile", False, pr2)
    except VF.NonRicostruibile as e:
        check("verifica: marcatore spostato fuori dalla retta non ricostruibile", "non su un solo grafico" in str(e), e)
    nolabel = copy.deepcopy(layout)
    nolabel["items"] = [it for it in nolabel["items"] if it.get("gid") != "label:A"]
    try:
        VF.ricostruisci(nolabel)
        check("verifica: lettera mancante -> non ricostruibile", False)
    except VF.NonRicostruibile:
        check("verifica: lettera mancante -> non ricostruibile", True)
    v = G.controfattuale(k, "pendenza", 1)
    image_v, layout_v = G.rendi(v)
    gv = VF.gold_da_premesse(VF.ricostruisci(layout_v))
    check("verifica: variante con pendenza 1, gold dal disegno 3 e -2", (gv["somma"], gv["prodotto"]) == (3, -2))
    check("variante: stessa dimensione della base (stessa immagine neutra)", image_v.size == image.size)


def test_correttore():
    cases = [  # (compito, testo, gold, esito, motivo che inizia con)
        ("somma", "\\boxed{4}", "4", "corretto", ""),
        ("somma", "4", "4", "corretto", ""),
        ("somma", "The sum is 4.", "4", "corretto", ""),
        ("somma", "x_1 + x_2 = 4", "4", "corretto", ""),
        ("somma", "By Vieta on x^2 - 4x - 2 = 0 the sum is \\boxed{4}.", "4", "corretto", ""),  # più breve della soluzione
        ("somma", "Long derivation\n\nSo $x_1+x_2 = -\\frac{b}{a} = \\boxed{4}$", "4", "corretto", ""),
        ("somma", "\\boxed{\\frac{8}{2}}", "4", "corretto", ""),
        ("somma", "\\boxed{4.0}", "4", "corretto", ""),
        ("prodotto", "\\boxed{−2}", "-2", "corretto", ""),
        ("somma", "\\boxed{-\\dfrac{7}{2}}", "-7/2", "corretto", ""),
        ("somma", "\\boxed{\\frac{-7}{2}}", "-7/2", "corretto", ""),
        ("somma", "\\boxed{-3.5}", "-7/2", "corretto", ""),
        ("somma", "$\\boxed{-7/2}$", "-7/2", "corretto", ""),
        ("somma", "\\boxed{x_1+x_2=\\frac{13}{2}}", "13/2", "corretto", ""),
        ("somma", "</think>\n\\boxed{4}", "4", "corretto", ""),
        ("somma", "<think>\\boxed{3}</think>\\boxed{4}", "4", "corretto", ""),
        ("somma", "\\boxed{5}", "4", "errato", "diversa"),
        ("prodotto", "\\boxed{2}", "-2", "errato", "diversa"),
        ("somma", "\\boxed{3.49}", "7/2", "errato", "diversa"),
        ("somma", "\\boxed{4} then \\boxed{3}", "4", "errato", "diversa"),
        ("somma", "To find the sum we first expand f(x) = (x-1)^2 - 4\nand then", "4", "non interpretabile",
         C.SENZA_RISPOSTA),
        ("somma", "<think>Let me", "4", "non interpretabile", C.SENZA_RISPOSTA),
        ("somma", "\\boxed{4", "4", "non interpretabile", C.SENZA_RISPOSTA),
        ("somma", "", "4", "non interpretabile", C.SENZA_RISPOSTA),
        ("somma", "\\boxed{}", "4", "non interpretabile", C.SENZA_RISPOSTA),
        ("somma", "\\boxed{2+\\sqrt{6} + 2 - \\sqrt{6}}", "4", "non interpretabile", C.FORMATO),
        ("somma", "\\boxed{4, -2}", "4", "non interpretabile", C.FORMATO),
        ("somma", "The answer: four", "4", "non interpretabile", C.FORMATO),
        ("lettura", "(0, -1)", "(0, -1)", "corretto", ""),
        ("lettura", "\\boxed{(0, −1)}", "(0, -1)", "corretto", ""),
        ("lettura", "(-1, 0)", "(0, -1)", "errato", "coordinate invertite"),
        ("lettura", "<think>", "(0, -1)", "non interpretabile", C.SENZA_RISPOSTA),
        ("lettura", "(2, 5)", "(1, 5)", "errato", "diversa"),
        ("lettura", "We are given D(1, 5).", "(1, 5)", "corretto", ""),  # una riga sola: regola del pilota 1
        # derivazioni troncate (prova 32728): la prima riga ripete le premesse
        ("lettura", "We are given a parabola \\(f\\) with vertex \\(D(1,5)\\) and passing through point \\(Q(3,-3)\\).\n"
                    "We are also given a line", "(1, 5)", "non interpretabile", C.SENZA_RISPOSTA),
        ("lettura", "Point D is given as D(1, 5).\nBut wait, perhaps the problem", "(1, 5)", "non interpretabile",
         C.SENZA_RISPOSTA),
        ("lettura", "We are given:\n\n- Point B has coordinates \\((-6,0)\\).", "(1, 5)", "non interpretabile",
         C.SENZA_RISPOSTA),
        ("lettura", "Reasoning, so \\boxed{(1, 5)}.</think>The vertex of \\(f\\) is\n\\(D(1,5)\\), given", "(1, 5)",
         "non interpretabile", C.SENZA_RISPOSTA),
        # risposta in testa o in \boxed
        ("lettura", "(1, 5)\n\nThe vertex is given in the statement.", "(1, 5)", "corretto", ""),
        ("lettura", "D = (1, 5)\nsince D is the vertex.", "(1, 5)", "corretto", ""),
        ("lettura", "\\(D(1, -5)\\)\nThis is stated.", "(1, -5)", "corretto", ""),
        ("lettura", "(x, y) = (1, 5)\nas given.", "(1, 5)", "corretto", ""),
        ("lettura", "x = 1, y = 5\nas given.", "(1, 5)", "corretto", ""),
        ("lettura", "**(1, 5)**\nas given.", "(1, 5)", "corretto", ""),
        ("lettura", "D is the vertex.\nSo the coordinates are \\boxed{(1, 5)}.", "(1, 5)", "corretto", ""),
        ("lettura", "(2, 5)\nbecause", "(1, 5)", "errato", "diversa"),
    ]
    bad = []
    for task, text, gold, outcome, why in cases:
        r = C.valuta(task, text, gold)
        if r["esito"] != outcome or not r["motivo"].startswith(why):
            bad.append((task, text, r["esito"], r["motivo"]))
    check(f"correttore: {len(cases)} casi dall'esito noto", not bad, bad)
    check("correttore: predizione mancante", C.valuta("somma", None, "4")["esito"] == "mancante")
    check("correttore: gold razionali", C.valore_atteso("somma", "-7/2") == Fraction(-7, 2))


def test_componi():
    plan = G.Piano(basi=6, controfattuali=((0, "pendenza"), (2, "pendenza"), (1, "apertura"), (3, "vertice")),
                   finestre={"dentro": 3, "una_fuori": 3}, max_meta=2, prova=2, tentativi=50000)
    a = G.componi(lambda ist: [], piano=plan)
    b = G.componi(lambda ist: [], piano=plan)
    same = ([G.specifica(x) for x in a["basi"]] == [G.specifica(x) for x in b["basi"]]
            and {i: G.specifica(v) for i, (_, v) in a["varianti"].items()} == {i: G.specifica(v) for i, (_, v) in b["varianti"].items()})
    check("composizione: deterministica", same)
    k = a["basi"][0]
    check("composizione: controllo alla base 0", (k.V, k.P, k.A, k.B) == ((1, -4), (4, 5), (0, -1), (2, 3)))
    check("composizione: varianti dove previste", sorted(a["varianti"]) == [0, 1, 2, 3], sorted(a["varianti"]))
    ok = all(G.gold(v, G.compito_base(i)) != G.gold(a["basi"][i], G.compito_base(i))
             and len(G.fatti_cambiati(a["basi"][i], v)) == 1 for i, (_, v) in a["varianti"].items())
    check("composizione: ogni variante cambia un solo fatto e il gold del suo compito", ok)
    check("composizione: quote delle finestre", a["finestre"] == {"dentro": 3, "una_fuori": 3}, a["finestre"])
    digests = [G.digest_geometria(x) for x in a["basi"] + [v for _, v in a["varianti"].values()] + a["prova"]]
    check("composizione: geometrie distinte fra lotto e prova", len(set(digests)) == len(digests))
    check("composizione: istanze ammesse dai vincoli",
          all(G.problemi_matematici(x) == [] for x in a["basi"] + a["prova"]))
    excluded = {G.digest_geometria(a["basi"][1])}
    c = G.componi(lambda ist: [], escluse=excluded, piano=plan)
    check("composizione: geometria esclusa non usata", excluded.isdisjoint(G.digest_geometria(x) for x in c["basi"][1:]))
    c0 = G.componi(lambda ist: [], escluse={G.digest_geometria(k)}, piano=plan)
    check("composizione: il controllo entra anche se la sua geometria è esclusa", c0["basi"][0].V == (1, -4))
    # chiavi: una validazione finta che scarta circa metà dei tentativi, così le chiavi accettate non sono le posizioni
    def scarta_meta(ist):  # dipende anche dallo stile, così il controllo trova uno stile valido
        return ["scartata dal finto"] if G.sha256_testo(G.canonico(G.specifica(ist)))[0] in "01234567" else []

    d = G.componi(scarta_meta, piano=plan)
    cf = dict(plan.controfattuali)
    check("chiavi: una per base e una per istanza di prova",
          len(d["chiavi_basi"]) == len(d["basi"]) and len(d["chiavi_prova"]) == len(d["prova"]) == plan.prova)
    check("chiavi: controllo alla base 0, stile dalla sua chiave",
          d["chiavi_basi"][0] == "controllo"
          and G.stile(synth.rng_for(f"{G.FAMIGLIA}/{d['chiave_stile_controllo']}")) == d["basi"][0].stile,
          d["chiave_stile_controllo"])
    check("chiavi: ogni base rigenerata dalla sua chiave (asse_y per la pendenza)",
          all(G.specifica(G.campiona(key, asse_y=True if cf.get(i) == "pendenza" else None)) == G.specifica(d["basi"][i])
              for i, key in enumerate(d["chiavi_basi"]) if i), d["chiavi_basi"])
    check("chiavi: ogni istanza di prova rigenerata dalla sua chiave",
          all(G.specifica(G.campiona(key)) == G.specifica(x) for key, x in zip(d["chiavi_prova"], d["prova"])),
          d["chiavi_prova"])
    check("chiavi: la prova ha chiavi del flusso diverse dalle posizioni (il caso del job 32727)",
          all(re.fullmatch(r"prova-\d{5}", key) for key in d["chiavi_prova"])
          and any(key != f"prova-{i:05d}" for i, key in enumerate(d["chiavi_prova"])), d["chiavi_prova"])
    rows = S.righe_istanze(d, "ag1-prova", prova=True)
    check("esportazione: la prova porta la chiave conservata e la chiave rigenera l'istanza esportata",
          [r["chiave_generatore"] for r in rows] == d["chiavi_prova"]
          and all(G.specifica(G.campiona(r["chiave_generatore"])) == G.specifica(r["ist"]) for r in rows))
    lot = S.righe_istanze(d, "ag1", prova=False)
    want = {}
    for i, key in enumerate(d["chiavi_basi"]):
        want[f"ag1-{i:02d}"] = key
        if i in d["varianti"]:
            want[f"ag1-{i:02d}v"] = f"{key}/{d['varianti'][i][0]}"
    check("esportazione: basi con la loro chiave, varianti con la chiave della base e il tipo",
          {r["istanza"]: r["chiave_generatore"] for r in lot} == want, {r["istanza"]: r["chiave_generatore"] for r in lot})


# ---------------------------------------------------------------- corrispondenza prima del punteggio

def inferenza_finta() -> tuple[dict, dict, list[dict], dict]:
    """Config, manifest, predizioni e budget attesi coerenti: ID A (lettura) e B (somma) nelle tre condizioni; B
    trascritta arriva al limite, le altre chiudono con EOS."""
    cfg = {"pacchetto": "p", "digest_lotto": "L", "contratto": S.CONTRATTO,
           "max_nuovi_token": {"lettura": 4, "somma": 6, "prodotto": 6}, "correttori": {"c.py": "h"},
           "condizioni": list(S.CONDIZIONI)}
    compiti = {"A": "lettura", "B": "somma"}
    attese = {(i, c): cfg["max_nuovi_token"][t] for i, t in compiti.items() for c in S.CONDIZIONI}
    preds = []
    for (i, c), mx in attese.items():
        if (i, c) == ("B", "trascritta"):
            preds.append({"id": i, "condizione": c, "max_nuovi_token": mx, "token_ids": [7] * mx, "token_generati": mx,
                          "eos": False, "arresto": "limite"})
        else:
            preds.append({"id": i, "condizione": c, "max_nuovi_token": mx, "token_ids": [7, 8, EOS_ID], "token_generati": 2,
                          "eos": True, "arresto": "eos"})
    inf = {"config": {"file": "cfg.json", "sha256": "S", **copy.deepcopy(cfg)}, "digest_lotto_verificato": True,
           "generazioni": len(preds),
           "prompt_effettivi": {"figura/somma": {"finisce_col_prefill": True,
                                                 "prompt": "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think></think>"}},
           "checkpoint_invariato": True}
    return cfg, inf, preds, attese


def test_corrispondenza():
    cfg, inf, preds, attese = inferenza_finta()
    bad, summary = S.corrispondenza_inferenza(cfg, "S", inf, preds, attese, "P")
    check("corrispondenza: dati coerenti accettati", bad == [] and summary["problemi"] == 0, bad)

    def problemi(cfg_sha="S", preds_sha="P", **mod):
        c, i, p, a = inferenza_finta()
        for f in mod.values():
            f(c, i, p, a)
        return S.corrispondenza_inferenza(c, cfg_sha, i, p, a, preds_sha)[0]

    def setp(k, cond, **kv):
        def f(c, i, p, a):
            next(r for r in p if (r["id"], r["condizione"]) == (k, cond)).update(kv)
        return f

    cases = [
        ("digest della config diverso", problemi(cfg_sha="T"), "digest della configurazione"),
        ("contenuto della config diverso (budget dell'inferenza)",
         problemi(m=lambda c, i, p, a: i["config"]["max_nuovi_token"].update(somma=5)), "contenuto della configurazione"),
        ("lotto non verificato", problemi(m=lambda c, i, p, a: i.update(digest_lotto_verificato=False)), "digest del lotto"),
        ("budget per riga alterato", problemi(m=setp("B", "figura", max_nuovi_token=5)), "budget per riga"),
        ("arresto al limite con meno token del budget",
         problemi(m=setp("B", "trascritta", token_ids=[7] * 4, token_generati=4)), "generazione effettiva incoerente"),
        ("EOS con token_generati sbagliati", problemi(m=setp("A", "neutra", token_generati=3)),
         "generazione effettiva incoerente"),
        ("ID mancante", problemi(m=lambda c, i, p, a: p.pop(0)), "ID:"),
        ("condizione in più", problemi(m=lambda c, i, p, a: p.append({**p[0], "condizione": "altra"})),
         "condizioni nelle predizioni"),
        ("sha256 delle predizioni diverso da quello del manifest",
         problemi(m=lambda c, i, p, a: i.update(predizioni_sha256="Q")), "sha256 delle predizioni"),
        ("checkpoint cambiato", problemi(m=lambda c, i, p, a: i.update(checkpoint_invariato=False)), "checkpoint"),
        ("prompt registrato chiuso da un altro prefill (<think> aperto) col contratto del prefill vuoto",
         problemi(m=lambda c, i, p, a: i["prompt_effettivi"]["figura/somma"].update(
             prompt="<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think>")), "non chiusi dal prefill"),
    ]
    bad_cases = [(name, got) for name, got, want in cases if not any(want in x for x in got)]
    check(f"corrispondenza: {len(cases)} alterazioni segnalate", not bad_cases, bad_cases)
    check("corrispondenza: sha256 delle predizioni non registrato (job 32730) accettato e riportato",
          summary["predizioni_sha256_nel_manifest"] == "non registrato")


# ---------------------------------------------------------------- <think> aperto (§28.11)

def test_think():
    from PIL import Image

    from limite_vl import pilota1_dati as D

    check("think: prefill «<think></think>» (il contratto di addestramento) e «<think>», senza a capo; il <think> "
          "aperto non è un contratto di addestramento",
          S.PREFILL == {S.CONTRATTO: "<think></think>", S.CONTRATTO_THINK: "<think>"}
          and D.CONTRATTI == {S.CONTRATTO: "<think></think>"}
          and S.PREFISSO_CORRETTORE == {S.CONTRATTO: "", S.CONTRATTO_THINK: "<think>"})
    visti = []

    class Registra:  # interfaccia di LimiteVLProcessor.encode: registra la chiamata
        def encode(self, messages, images, **kw):
            visti.append((messages, [im.size for im in images], kw))

    png = synth.png_bytes(Image.new("RGB", (96, 64), "white"))
    for c in (S.CONTRATTO, S.CONTRATTO_THINK):
        S.esempio_c3(Registra(), png, "q", c)
    D.esempio(Registra(), png, "q", None, S.CONTRATTO)
    user = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "q"}]}]
    check("think: prompt di C3 dei due contratti come il prompt di generazione del trainer (stessi messaggi, immagine "
          "96×64 alla risoluzione nativa, 24 patch); cambia solo il prefill",
          visti == [(user, [(96, 64)], {"max_patches": 24, "add_generation_prompt": True, "prefill": p})
                    for p in ("<think></think>", "<think>", "<think></think>")], visti)
    try:
        D.esempio(Registra(), png, "q", "13/2", S.CONTRATTO_THINK)
        rifiutato = False
    except KeyError:
        rifiutato = True
    check("think: il <think> aperto rifiutato come contratto di un esempio di addestramento", rifiutato)
    k = {"istanza": "x", "compito": "somma", "coppia": None, "variante": None, "domanda": "q", "risposta": "13/2"}

    def esito(testo, prefisso="<think>"):
        p = {"id": "A", "condizione": S.CONDIZIONE_THINK, "testo": testo, "arresto": "eos", "token_generati": 1,
             "token_prompt": 1, "tempo_s": 0.1, "ttft_s": 0.05}
        r = S.riga_punteggio(p, k, prefisso)
        return r["esito"], r["motivo"], r["testo"] == testo

    casi = [  # (testo generato dopo il prefill, prefisso, esito atteso, parola attesa nel motivo)
        ("Solve the system.</think>The sum is \\boxed{\\frac{13}{2}}.", "<think>", "corretto", ""),
        ("x</think>\\boxed{1} then again</think>\\boxed{6.5}", "<think>", "corretto", ""),
        ("</think>13/2", "<think>", "corretto", ""),
        ("</think>7", "<think>", "errato", "diversa"),
        ("The roots give \\boxed{13/2}", "<think>", "non interpretabile", "ragionamento non chiuso"),
        ("13/2", "<think>", "non interpretabile", "ragionamento non chiuso"),
        ("13/2", "", "corretto", ""),  # prefill vuoto: il testo generato si valuta da solo, come nel 32772
        ("Solve.</think>\\boxed{13/2}", "", "corretto", ""),
    ]
    bad = []
    for testo, pre, want, why in casi:
        e, m, kept = esito(testo, pre)
        if e != want or why not in m or not kept:
            bad.append((testo, pre, e, m))
    check(f"think: {len(casi)} risposte dall'esito noto col prefisso del correttore", not bad, bad)
    chiuso = "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think></think>"
    check("think: un prompt archiviato chiuso dal prefill vuoto diventa quello col <think> aperto, gli altri no",
          S.col_prefill(chiuso, S.CONTRATTO_THINK) == chiuso[: -len("</think>")]
          and S.col_prefill(chiuso, S.CONTRATTO) == chiuso and S.col_prefill(chiuso + "x", S.CONTRATTO_THINK) is None)
    cfg = S.carica_config_nt(ROOT / S.CONFIG_THINK)
    chiusa = S.carica_config_nt(ROOT / S.CONFIG_NT)
    check("think: config registrata con stessi lotto, ID, regola degli ingressi, budget e correttori della misura chiusa",
          cfg["misura"] == S.CONDIZIONE_THINK and cfg["contratto"] == S.CONTRATTO_THINK
          and all(cfg[x] == chiusa[x] for x in ("pacchetto", "digest_lotto", "max_nuovi_token", "correttori"))
          and all(cfg["ingressi"][x] == chiusa["ingressi"][x] for x in ("testo", "immagine", "id"))
          and cfg["max_nuovi_token"] == {"somma": 3072, "prodotto": 3072}
          and cfg["riferimento"]["neutra_trascritta"]["config_sha256"] == provenance.sha256_file(ROOT / S.CONFIG_NT))
    preds = [
        {"id": "A", "testo": "a</think>\\boxed{13/2}", "token_ids": [5, S.THINK_END_ID, 6, EOS_ID], "token_generati": 3,
         "arresto": "eos"},
        {"id": "B", "testo": "\\boxed{13/2}", "token_ids": [5, EOS_ID], "token_generati": 1, "arresto": "eos"},
        {"id": "C", "testo": "b</think>c</think>7", "token_ids": [5, S.THINK_END_ID, 6, S.THINK_END_ID, 7, EOS_ID],
         "token_generati": 5, "arresto": "eos"},
        {"id": "D", "testo": "ragionamento lungo", "token_ids": [5] * 8, "token_generati": 8, "arresto": "limite"},
    ]
    d = S.diagnosi_think(preds, {i: k for i in "ABCD"})
    check("think: lettura secondaria del ragionamento (chiusure, token prima e dopo, testo non chiuso)",
          d["ragionamento_chiuso"] == "2/4" and d["non_chiusi_per_arresto"] == {"eos": 1, "limite": 1}
          and d["chiusure_multiple"] == 1 and d["chiusure_col_token"] == 2
          and d["token_prima_della_chiusura"]["somma"] == 2 and d["token_dopo_l_ultima_chiusura"]["somma"] == 2
          and d["lettura_secondaria"] == {"non_chiusi": 2, "corretti_leggendo_il_testo_non_chiuso": 1, "id": ["B"]}, d)


def test_genera():
    """genera, batch 1, con un modello finto sulla CPU e le sincronizzazioni CUDA contate al posto di eseguirle."""
    import torch

    class Modello:
        def __init__(self, nuovi):
            self.nuovi = nuovi

        def generate(self, input_ids, max_new_tokens, stopping_criteria, **kw):
            for t in self.nuovi[:max_new_tokens]:  # come generate: un passo per token, arresto dopo l'EOS
                input_ids = torch.cat([input_ids, torch.tensor([[t]])], 1)
                stopping_criteria[0](input_ids, None)
                if t == EOS_ID:
                    break
            return input_ids

    class Tok:
        def decode(self, ids, skip_special_tokens=True):
            return "|".join(str(i) for i in ids if not (skip_special_tokens and i >= EOS_ID))

    batch = {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.ones(1, 3, dtype=torch.long)}
    sync = []
    prima = torch.cuda.synchronize
    torch.cuda.synchronize = lambda *a: sync.append(1)
    try:
        res = [S.genera(Modello(n), batch, False, 4, Tok()) for n in
               ([EOS_ID], [5, S.THINK_END_ID, 6, EOS_ID], [7, 7, 7, 7, 7, 7])]
    finally:
        torch.cuda.synchronize = prima
    campi = ("testo", "token_ids", "eos", "arresto", "token_generati", "token_prompt", "passi")
    attesi = [("", [EOS_ID], True, "eos", 0, 3, 1),
              (f"5|{S.THINK_END_ID}|6", [5, S.THINK_END_ID, 6, EOS_ID], True, "eos", 3, 3, 4),
              ("7|7|7|7", [7, 7, 7, 7], False, "limite", 4, 3, 4)]
    check("genera: testo e token_generati fino al primo EOS escluso (token speciali compresi), token_ids grezzi con "
          "l'EOS, arresto per EOS o al limite; due sincronizzazioni più una per passo",
          [tuple(r[k] for k in campi) for r in res] == attesi
          and all(set(r) == set(campi) | {"tempo_s", "ttft_s"} for r in res)
          and len(sync) == sum(2 + r["passi"] for r in res), (res, len(sync)))


# ---------------------------------------------------------------- dati autentici del job 32730

def dati_32730() -> dict | None:
    out_root = Path(os.environ.get("OUTPUT_ROOT", ROOT / "outputs"))
    paths = {"pacchetto": ROOT / S.PACCHETTO, "inferenza": out_root / "algebra-grafico" / "inferenza-32730",
             "punteggio": out_root / "algebra-grafico" / "punteggio-32731",
             "inferenza_nt": out_root / "algebra-grafico" / "neutra-trascritta-32771",
             "punteggio_nt": out_root / "algebra-grafico" / "punteggio-nt-32772",
             "inferenza_think": out_root / "algebra-grafico" / "neutra-trascritta-think-32774",
             "punteggio_think": out_root / "algebra-grafico" / "punteggio-think-32775"}
    if all(p.exists() for p in paths.values()):
        return paths
    if os.environ.get("LIMITE_ALGEBRA_DATI") == "1":
        check("dati autentici del 32730 presenti", False, {k: str(v) for k, v in paths.items()})
    else:
        print("salto: dati autentici del 32730 non presenti " + str({k: str(v) for k, v in paths.items()}))
    return None


def rifiuto(argv: list[str], out: Path) -> str | None:
    """Messaggio del rifiuto (SystemExit con testo) di un punteggio, None se il punteggio è stato scritto."""
    try:
        S.main(argv)
    except SystemExit as e:
        return str(e.code) if not out.exists() else f"rifiutato ma con output scritto in {out}: {e.code}"
    return None


def test_punteggio_32730():
    paths = dati_32730()
    if paths is None:
        return
    os.environ.setdefault("SLURM_JOB_ID", "test")
    base = Path(tempfile.mkdtemp(prefix="algebra-grafico-", dir=os.environ.get("LIMITE_TEST_DIR") or None))
    try:
        cfg = "config/algebra_grafico/sviluppo-1.json"
        out = base / "autentici"
        rc = S.main(["punteggio", "--config", cfg, "--inferenza", str(paths["inferenza"]), "--out", str(out)])
        new = json.loads((out / "punteggio.json").read_text(encoding="utf-8"))
        old = json.loads((paths["punteggio"] / "punteggio.json").read_text(encoding="utf-8"))
        parts = ("tabella", "principale", "coppie", "costo", "digest_lotto", "max_nuovi_token")
        check("dati 32730: il punteggio riproduce conteggi, coppie e costo del 32731",
              rc == 0 and all(new[k] == old[k] for k in parts), [k for k in parts if new.get(k) != old.get(k)])
        check("dati 32730: righe per ID uguali a quelle del 32731",
              provenance.sha256_file(out / "per_id.jsonl") == provenance.sha256_file(paths["punteggio"] / "per_id.jsonl"))
        check("dati 32730: corrispondenza registrata nel punteggio",
              new["corrispondenza"]["problemi"] == 0 and new["corrispondenza"]["righe"] == 192, new.get("corrispondenza"))
        inf = json.loads((paths["inferenza"] / "inferenza.json").read_text(encoding="utf-8"))
        preds = S.leggi_jsonl(paths["inferenza"] / "predizioni.jsonl")
        key = {k["id"]: k for k in S.leggi_jsonl(paths["pacchetto"] / "chiave.jsonl")}

        def copia(name, inf_mod=None, preds_mod=None) -> Path:
            d = base / name
            d.mkdir()
            i, p = copy.deepcopy(inf), copy.deepcopy(preds)
            if inf_mod:
                inf_mod(i)
            if preds_mod:
                preds_mod(p)
            (d / "inferenza.json").write_text(json.dumps(i, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            with open(d / "predizioni.jsonl", "w", encoding="utf-8") as fh:
                for r in p:
                    fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
            return d

        algebra = [r for r in preds if key[r["id"]]["compito"] != "lettura"]
        limite = next(r for r in algebra if r["arresto"] == "limite")

        def una_riga(p, **kv):
            next(r for r in p if (r["id"], r["condizione"]) == (algebra[0]["id"], algebra[0]["condizione"])).update(kv)

        def tronca(p):
            r = next(r for r in p if (r["id"], r["condizione"]) == (limite["id"], limite["condizione"]))
            r.update(token_ids=r["token_ids"][:2048], token_generati=2048)

        def budget_2048(i):
            i["config"]["max_nuovi_token"] = {"lettura": 64, "somma": 2048, "prodotto": 2048}
            i["config"]["sha256"] = provenance.sha256_text("config con budget 2048")

        def righe_2048(p):
            for r in p:
                if key[r["id"]]["compito"] != "lettura":
                    r["max_nuovi_token"] = 2048

        casi = [
            ("digest della configurazione",
             copia("config", inf_mod=lambda i: i["config"].update(sha256=provenance.sha256_text("altra config")))),
            ("budget per riga", copia("budget-riga", preds_mod=lambda p: una_riga(p, max_nuovi_token=2048))),
            ("generazione effettiva incoerente", copia("troncata", preds_mod=tronca)),
            ("budget per riga", copia("budget-2048", inf_mod=budget_2048, preds_mod=righe_2048)),
        ]
        for want, d in casi:
            o = base / f"{d.name}-punteggio"
            msg = rifiuto(["punteggio", "--config", cfg, "--inferenza", str(d), "--out", str(o)], o)
            check(f"dati 32730, copia «{d.name}» con gli stessi ID: rifiuto esplicito senza output",
                  msg is not None and msg.startswith("punteggio rifiutato") and want in msg and not o.exists(),
                  (msg or "nessun rifiuto")[:600])
        # condizione neutra_trascritta: abbinamenti e digest sui dati autentici, scambi segnalati
        cfg_nt = S.carica_config_nt(ROOT / S.CONFIG_NT)
        rows = S.ingressi_nt(paths["pacchetto"], list(S.ids_nt(cfg_nt)))
        bad, det = S.abbinamenti_nt(paths["pacchetto"], rows, cfg_nt)
        check("neutra_trascritta: 32 abbinamenti conformi e digest registrato",
              not bad and len(det) == 32 and S.digest_ingressi_nt(paths["pacchetto"], rows) == cfg_nt["ingressi"]["digest"],
              bad[:2])
        swapped = copy.deepcopy(rows)
        j = next(n for n, r in enumerate(swapped) if key[r["id"]]["istanza"] != key[swapped[0]["id"]]["istanza"])
        swapped[0]["testo"], swapped[j]["testo"] = swapped[j]["testo"], swapped[0]["testo"]
        bad_s, _ = S.abbinamenti_nt(paths["pacchetto"], swapped, cfg_nt)
        figura = copy.deepcopy(rows)
        figura[1]["immagine"] = key[figura[1]["id"]]["immagine"]
        bad_f, _ = S.abbinamenti_nt(paths["pacchetto"], figura, cfg_nt)
        check("neutra_trascritta: testi scambiati fra due istanze segnalati", len(bad_s) == 2, len(bad_s))
        check("neutra_trascritta: la figura al posto della bianca segnalata", len(bad_f) == 1, len(bad_f))
    finally:
        shutil.rmtree(base, ignore_errors=True)


def inferenza_think_finta(paths: dict, d: Path, key: dict, prompt_aperti: bool = True) -> tuple[Path, dict]:
    """Copia dell'inferenza 32771 rinominata neutra_trascritta_think, con la config, il digest degli ingressi e (se
    `prompt_aperti`) i prompt col <think> aperto; quattro righe riscritte con esito noto. Restituisce cartella e righe
    riscritte per ID: chiusa con la risposta giusta (A), non chiusa con la risposta giusta (B), chiusa subito con la
    risposta giusta (C), al limite senza chiusura (D)."""
    inf = json.loads((paths["inferenza_nt"] / "inferenza.json").read_text(encoding="utf-8"))
    preds = S.leggi_jsonl(paths["inferenza_nt"] / "predizioni.jsonl")
    cfg_path = ROOT / S.CONFIG_THINK
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    inf["config"] = {"file": S.CONFIG_THINK, "sha256": provenance.sha256_file(cfg_path), **cfg}
    inf["ingressi"] = {**inf["ingressi"], "digest": cfg["ingressi"]["digest"]}
    inf["prompt_effettivi"] = {k.replace(S.CONDIZIONE_NT, S.CONDIZIONE_THINK):
                               {**v, "prompt": S.col_prefill(v["prompt"], S.CONTRATTO_THINK) if prompt_aperti else v["prompt"]}
                               for k, v in inf["prompt_effettivi"].items()}
    for p in preds:
        p["condizione"] = S.CONDIZIONE_THINK
    scelti = {}
    for tag, p in zip("ABCD", [p for p in preds if p["id"] != "YMCVK"]):  # YMCVK: l'unica giusta nel 32771
        g = key[p["id"]]["risposta"]
        if tag == "A":
            p.update(testo=f"Solve the system.</think>The sum is \\boxed{{{g}}}.", token_ids=[11, 12, S.THINK_END_ID, 13, EOS_ID],
                     token_generati=4, eos=True, arresto="eos")
        elif tag == "B":
            p.update(testo=f"The result is \\boxed{{{g}}}", token_ids=[11, 12, 13, EOS_ID], token_generati=3, eos=True,
                     arresto="eos")
        elif tag == "C":
            p.update(testo=f"</think>{g}", token_ids=[S.THINK_END_ID, 13, EOS_ID], token_generati=2, eos=True, arresto="eos")
        else:
            p.update(testo="x" * 50, token_ids=[7] * p["max_nuovi_token"], token_generati=p["max_nuovi_token"], eos=False,
                     arresto="limite")
        scelti[tag] = p["id"]
    d.mkdir()
    with open(d / "predizioni.jsonl", "w", encoding="utf-8") as fh:
        for r in preds:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    inf.update(predizioni_sha256=provenance.sha256_file(d / "predizioni.jsonl"), al_limite={S.CONDIZIONE_THINK: 1})
    (d / "inferenza.json").write_text(json.dumps(inf, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return d, scelti


def test_think_dati():
    """<think> aperto sui dati autentici: il codice generalizzato riproduce il punteggio del 32772 per la misura chiusa;
    ingressi e riferimento della config registrata; percorso completo del punteggio su un'inferenza finta dall'esito
    noto; rifiuti di un'inferenza col <think> aperto attribuita alla config chiusa e di prompt col prefill vuoto."""
    paths = dati_32730()
    if paths is None:
        return
    os.environ.setdefault("SLURM_JOB_ID", "test")
    base = Path(tempfile.mkdtemp(prefix="algebra-grafico-think-", dir=os.environ.get("LIMITE_TEST_DIR") or None))
    try:
        key = {k["id"]: k for k in S.leggi_jsonl(paths["pacchetto"] / "chiave.jsonl")}
        out = base / "chiusa"
        rc = S.main(["nt-punteggio", "--config", S.CONFIG_NT, "--inferenza", str(paths["inferenza_nt"]), "--out", str(out)])
        same = [f for f in ("per_id.jsonl", "predizioni_per_id.tsv", "tabelle.md")
                if (out / f).read_bytes() == (paths["punteggio_nt"] / f).read_bytes()]
        new = json.loads((out / "punteggio.json").read_text(encoding="utf-8"))
        old = json.loads((paths["punteggio_nt"] / "punteggio.json").read_text(encoding="utf-8"))
        varia = {"job_id", "codice", "inferenza", "riferimento"}
        diff = [k for k in old if k not in varia and new.get(k) != old[k]] + sorted(set(new) ^ set(old))
        diff += [k for k in ("inferenza", "riferimento")
                 if {x: v for x, v in new[k].items() if x != "cartella"} != {x: v for x, v in old[k].items() if x != "cartella"}]
        check("think, dati 32771: il codice generalizzato riproduce il punteggio del 32772 (righe, TSV e tabelle "
              "identiche; punteggio.json uguale salvo job, codice e cartelle)", rc == 0 and len(same) == 3 and not diff,
              (same, diff))
        cfg = S.carica_config_nt(ROOT / S.CONFIG_THINK)
        rows = S.ingressi_nt(paths["pacchetto"], list(S.ids_nt(cfg)), S.CONDIZIONE_THINK)
        ref = S.riferimento_nt(cfg)
        bad, _ = S.abbinamenti_nt(paths["pacchetto"], rows, cfg)
        check("think: 32 abbinamenti conformi, digest registrato e stessi ingressi del job 32771",
              not bad and len(rows) == 32 and list(ref["precedenti"]) == [S.CONDIZIONE_NT]
              and S.digest_ingressi_nt(paths["pacchetto"], rows) == cfg["ingressi"]["digest"]
              and S.ingressi_come_precedenti(rows, ref) == {S.CONDIZIONE_NT: []}, bad[:2])
        scambiati = copy.deepcopy(rows)
        scambiati[0]["testo"], scambiati[1]["testo"] = scambiati[1]["testo"], scambiati[0]["testo"]
        check("think: un testo scambiato rispetto al job 32771 segnalato",
              len(S.ingressi_come_precedenti(scambiati, ref)[S.CONDIZIONE_NT]) == 1)
        d, scelti = inferenza_think_finta(paths, base / "think", key)
        out = base / "think-punteggio"
        rc = S.main(["nt-punteggio", "--config", S.CONFIG_THINK, "--inferenza", str(d), "--out", str(out)])
        res = json.loads((out / "punteggio.json").read_text(encoding="utf-8"))
        righe = {(r["id"], r["condizione"]): r for r in S.leggi_jsonl(out / "per_id.jsonl")}
        T, N = S.CONDIZIONE_THINK, S.CONDIZIONE_NT
        tab, conf, rag = res["tabella"]["algebra/" + T], res["confronti"]["algebra"][f"{T}_contro_{N}"], res["ragionamento"]
        esiti = {t: righe[(i, T)]["esito"] for t, i in scelti.items()}
        check("think, inferenza finta: esiti noti col prefisso <think> (chiusa giusta e chiusa subito giuste, non chiusa e "
              "al limite senza risposta finale; le 28 righe del 32771 senza chiusura senza risposta finale)",
              rc == 0 and esiti == {"A": "corretto", "B": "non interpretabile", "C": "corretto", "D": "non interpretabile"}
              and tab["corretti"] == 2 and tab["esiti"] == {"corretto": 2, "non interpretabile": 30} and tab["al_limite"] == 1,
              (esiti, tab))
        check("think, inferenza finta: confronto appaiato con neutra_trascritta e riferimenti ricalcolati",
              conf["entrambe"] == 0 and conf[f"solo_{T}"] == 2 and conf[f"solo_{N}"] == 1 and conf[f"id_solo_{N}"] == ["YMCVK"]
              and res["riferimento"]["esiti_uguali_al_32731"] == "96/96"
              and res["riferimento_32771"]["esiti_uguali_al_32772"] == "128/128"
              and res["tabella"]["algebra/" + N]["corretti"] == 1 and res["corrispondenza"]["problemi"] == 0
              and res["prefisso_correttore"] == {T: "<think>", N: "", "figura": "", "neutra": "", "trascritta": ""},
              (conf, res.get("riferimento_32771"), res["corrispondenza"]))
        check("think, inferenza finta: lettura secondaria del ragionamento",
              rag["ragionamento_chiuso"] == "2/32" and rag["non_chiusi_per_arresto"] == {"eos": 29, "limite": 1}
              and rag["lettura_secondaria"]["id"] == sorted([scelti["B"], "YMCVK"]), {k: v for k, v in rag.items() if k != "per_id"})
        o = base / "think-con-config-chiusa"
        msg = rifiuto(["nt-punteggio", "--config", S.CONFIG_NT, "--inferenza", str(d), "--out", str(o)], o)
        check("think: inferenza col <think> aperto attribuita alla config chiusa rifiutata senza output",
              msg is not None and msg.startswith("punteggio rifiutato") and "digest della configurazione" in msg
              and not o.exists(), (msg or "nessun rifiuto")[:600])
        d2, _ = inferenza_think_finta(paths, base / "think-prompt-chiusi", key, prompt_aperti=False)
        o = base / "think-prompt-chiusi-punteggio"
        msg = rifiuto(["nt-punteggio", "--config", S.CONFIG_THINK, "--inferenza", str(d2), "--out", str(o)], o)
        check("think: prompt registrati col prefill vuoto rifiutati per la config col <think> aperto",
              msg is not None and "non chiusi dal prefill" in msg and not o.exists(), (msg or "nessun rifiuto")[:600])
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_trascritta_think():
    """Config di trascritta_think registrata prima della misura (§28.12): uguale a quella di neutra_trascritta_think su
    lotto, contratto, prefill, budget, correttori e ID, senza immagine, con le misure precedenti fra i riferimenti;
    ordine delle condizioni e confronti appaiati; rifiuti di config non valide e di una riga di solo testo con
    un'immagine."""
    tt_path, th_path = ROOT / S.CONFIG_TT, ROOT / S.CONFIG_THINK
    tt = S.carica_config_nt(tt_path)
    th = json.loads(th_path.read_text(encoding="utf-8"))
    campi = ("pacchetto", "digest_lotto", "contratto", "prefill", "prefisso_correttore", "max_nuovi_token", "correttori")
    check("trascritta_think: config uguale a quella di neutra_trascritta_think su lotto, contratto, prefill, prefisso del "
          "correttore, budget, correttori e ID; testo della trascritta senza immagine; misura e condizioni proprie",
          all(tt[k] == th[k] for k in campi) and tt["ingressi"]["id"] == th["ingressi"]["id"]
          and tt["ingressi"]["testo"] == "trascritta" and tt["ingressi"]["immagine"] is None
          and tt["misura"] == S.CONDIZIONE_TT and tt["condizioni"] == [S.CONDIZIONE_TT]
          and tt["ingressi"]["digest"] != th["ingressi"]["digest"], [k for k in campi if tt[k] != th[k]])
    base_rif = {k: v for k, v in th["riferimento"].items() if k not in S.MISURE_NT}
    check("trascritta_think: riferimenti del 32730/32731 e del 32771/32772 uguali a quelli di neutra_trascritta_think; "
          "riferimento del 32774/32775 con la config di neutra_trascritta_think e il suo sha256",
          {k: v for k, v in tt["riferimento"].items() if k not in S.MISURE_NT} == base_rif
          and tt["riferimento"][S.CONDIZIONE_NT] == th["riferimento"][S.CONDIZIONE_NT]
          and tt["riferimento"][S.CONDIZIONE_THINK]["config"] == S.CONFIG_THINK
          and tt["riferimento"][S.CONDIZIONE_THINK]["config_sha256"] == provenance.sha256_file(th_path)
          and set(tt["riferimento"][S.CONDIZIONE_THINK]) == S.CAMPI_PRECEDENTE)
    tutte, ordine, altre = S.condizioni_nt(S.CONDIZIONE_TT)
    check("trascritta_think: Violetto col <think> aperto; righe, tabelle e confronti appaiati (stesso testo e modello col "
          "prefill vuoto; stesso testo e prefill con l'immagine neutra in C3)",
          S.MISURE_NT[S.CONDIZIONE_TT] == S.CONTRATTO_THINK and S.CONDIZIONE_TT in S.CONDIZIONI_VIOLETTO
          and tutte == (S.CONDIZIONE_TT, S.CONDIZIONE_THINK, S.CONDIZIONE_NT) + S.CONDIZIONI
          and ordine[:2] == (S.CONDIZIONE_TT, "trascritta") and set(ordine) == set(tutte)
          and altre == ("trascritta", S.CONDIZIONE_THINK), (tutte, ordine, altre))
    base = Path(tempfile.mkdtemp(prefix="algebra-grafico-tt-", dir=os.environ.get("LIMITE_TEST_DIR") or None))
    try:
        rifiuti = {}
        for nome, muta in (("immagine neutra", lambda c: c["ingressi"].update(immagine="neutra")),
                           ("senza la chiave immagine", lambda c: c["ingressi"].pop("immagine")),
                           ("senza il riferimento del 32774", lambda c: c["riferimento"].pop(S.CONDIZIONE_THINK)),
                           ("riferimento del 32774 incompleto",
                            lambda c: c["riferimento"][S.CONDIZIONE_THINK].pop("per_id_sha256")),
                           ("prefill chiuso", lambda c: c.update(prefill=S.PREFILL[S.CONTRATTO])),
                           ("contratto chiuso", lambda c: c.update(contratto=S.CONTRATTO))):
            c = json.loads(tt_path.read_text(encoding="utf-8"))
            muta(c)
            f = base / f"config-{len(rifiuti)}.json"
            f.write_text(json.dumps(c), encoding="utf-8")
            try:
                S.carica_config_nt(f)
                rifiuti[nome] = None
            except SystemExit as e:
                rifiuti[nome] = str(e.code)
        check("trascritta_think: config con un'immagine, senza regola dell'immagine, senza riferimento del 32774 o con "
              "riferimento incompleto, col prefill o col contratto chiusi rifiutate", all(rifiuti.values()), rifiuti)
    finally:
        shutil.rmtree(base, ignore_errors=True)
    try:
        S.lotto_modello({}, ROOT, {"id": "X", "condizione": S.CONDIZIONE_TT, "immagine": "x.png", "testo": "t"}, None,
                        S.CONTRATTO_THINK)
        msg = None
    except ValueError as e:
        msg = str(e)
    check("trascritta_think: una riga di solo testo con un'immagine rifiutata prima della generazione",
          msg is not None and "solo testo" in msg, msg)


def inferenza_tt_finta(paths: dict, d: Path, key: dict, prompt_aperti: bool = True) -> tuple[Path, dict]:
    """Inferenza finta di trascritta_think dalle righe trascritta del 32730 sulle 32 domande algebriche, con la config,
    il digest degli ingressi e (se `prompt_aperti`) i prompt della trascritta col <think> aperto. Le righe non scelte
    hanno il loro testo del 32730 dopo un ragionamento chiuso («Work.</think>»), quindi l'esito del 32731 (corretto);
    quattro righe riscritte con esito noto: chiusa con la risposta giusta (A), non chiusa con la risposta giusta (B),
    chiusa con una risposta sbagliata (C), al limite senza chiusura (D)."""
    inf = json.loads((paths["inferenza"] / "inferenza.json").read_text(encoding="utf-8"))
    cfg_path = ROOT / S.CONFIG_TT
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    want = S.ids_nt(cfg)
    preds = sorted((p for p in S.leggi_jsonl(paths["inferenza"] / "predizioni.jsonl")
                    if p["condizione"] == "trascritta" and p["id"] in want), key=lambda p: key[p["id"]]["posizione"])
    inf["config"] = {"file": S.CONFIG_TT, "sha256": provenance.sha256_file(cfg_path), **cfg}
    inf["ingressi"] = {"digest": cfg["ingressi"]["digest"], "righe": len(preds),
                       "per_compito": dict(Counter(want[p["id"]] for p in preds))}
    inf["prompt_effettivi"] = {
        f"{S.CONDIZIONE_TT}/{k.split('/')[1]}": {**v, "prompt": S.col_prefill(v["prompt"], S.CONTRATTO_THINK)
                                                  if prompt_aperti else v["prompt"]}
        for k, v in inf["prompt_effettivi"].items() if k.split("/")[0] == "trascritta" and k.split("/")[1] in G.ALGEBRICI}
    scelti = {}
    for n, p in enumerate(preds):
        p["condizione"] = S.CONDIZIONE_TT
        g = key[p["id"]]["risposta"]
        tag = "ABCD"[n] if n < 4 else None
        if tag == "A":
            p.update(testo=f"Solve the system.</think>The sum is \\boxed{{{g}}}.", token_ids=[11, 12, S.THINK_END_ID, 13, EOS_ID],
                     token_generati=4, eos=True, arresto="eos")
        elif tag == "B":
            p.update(testo=f"The result is \\boxed{{{g}}}", token_ids=[11, 12, 13, EOS_ID], token_generati=3, eos=True,
                     arresto="eos")
        elif tag == "C":
            p.update(testo="Work.</think>\\boxed{12345}", token_ids=[11, S.THINK_END_ID, 13, EOS_ID], token_generati=3,
                     eos=True, arresto="eos")
        elif tag == "D":
            p.update(testo="x" * 50, token_ids=[7] * p["max_nuovi_token"], token_generati=p["max_nuovi_token"], eos=False,
                     arresto="limite")
        else:
            p["testo"] = "Work.</think>" + p["testo"]
        if tag:
            scelti[tag] = p["id"]
    d.mkdir()
    with open(d / "predizioni.jsonl", "w", encoding="utf-8") as fh:
        for r in preds:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    inf.update(predizioni_sha256=provenance.sha256_file(d / "predizioni.jsonl"), generazioni=len(preds),
               al_limite={S.CONDIZIONE_TT: sum(not p["eos"] for p in preds)})
    (d / "inferenza.json").write_text(json.dumps(inf, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return d, scelti


def test_trascritta_think_dati():
    """trascritta_think sui dati autentici: il codice generalizzato riproduce il punteggio del 32775; ingressi senza
    immagine con gli stessi testi del 32771 e del 32774; percorso completo del punteggio su un'inferenza finta dall'esito
    noto, col quadro 2×2; rifiuti di un'inferenza di Violetto attribuita alla config di C3 e di prompt col prefill
    vuoto."""
    paths = dati_32730()
    if paths is None:
        return
    os.environ.setdefault("SLURM_JOB_ID", "test")
    base = Path(tempfile.mkdtemp(prefix="algebra-grafico-tt-dati-", dir=os.environ.get("LIMITE_TEST_DIR") or None))
    try:
        key = {k["id"]: k for k in S.leggi_jsonl(paths["pacchetto"] / "chiave.jsonl")}
        out = base / "think-rifatto"
        rc = S.main(["nt-punteggio", "--config", S.CONFIG_THINK, "--inferenza", str(paths["inferenza_think"]),
                     "--out", str(out)])
        same = [f for f in ("per_id.jsonl", "predizioni_per_id.tsv", "tabelle.md")
                if (out / f).read_bytes() == (paths["punteggio_think"] / f).read_bytes()]
        new = json.loads((out / "punteggio.json").read_text(encoding="utf-8"))
        old = json.loads((paths["punteggio_think"] / "punteggio.json").read_text(encoding="utf-8"))
        cartelle = ("inferenza", "riferimento", "riferimento_32771")
        diff = [k for k in old if k not in {"job_id", "codice", *cartelle} and new.get(k) != old[k]]
        diff += sorted(set(new) ^ set(old))
        diff += [k for k in cartelle
                 if {x: v for x, v in new[k].items() if x != "cartella"} != {x: v for x, v in old[k].items() if x != "cartella"}]
        check("trascritta_think, dati 32774: il codice generalizzato riproduce il punteggio del 32775 (righe, TSV e tabelle "
              "identiche; punteggio.json uguale salvo job, codice e cartelle)", rc == 0 and len(same) == 3 and not diff,
              (same, diff))
        cfg = S.carica_config_nt(ROOT / S.CONFIG_TT)
        rows = S.ingressi_nt(paths["pacchetto"], list(S.ids_nt(cfg)), S.CONDIZIONE_TT)
        ref = S.riferimento_nt(cfg)
        bad, det = S.abbinamenti_nt(paths["pacchetto"], rows, cfg)
        check("trascritta_think: 32 abbinamenti conformi senza immagine, digest registrato, stessi testi del 32771 e del "
              "32774", not bad and len(rows) == 32 and all(r["immagine"] is None for r in rows)
              and all(d["senza_immagine"] for d in det) and list(ref["precedenti"]) == [S.CONDIZIONE_NT, S.CONDIZIONE_THINK]
              and S.digest_ingressi_nt(paths["pacchetto"], rows) == cfg["ingressi"]["digest"]
              and S.ingressi_come_precedenti(rows, ref) == {S.CONDIZIONE_NT: [], S.CONDIZIONE_THINK: []}, bad[:2])
        scambiati = copy.deepcopy(rows)
        scambiati[0]["testo"], scambiati[1]["testo"] = scambiati[1]["testo"], scambiati[0]["testo"]
        diverse = S.ingressi_come_precedenti(scambiati, ref)
        check("trascritta_think: un testo scambiato segnalato rispetto al 32771 e al 32774",
              [len(v) for v in diverse.values()] == [1, 1], diverse)
        d, scelti = inferenza_tt_finta(paths, base / "tt", key)
        out = base / "tt-punteggio"
        rc = S.main(["nt-punteggio", "--config", S.CONFIG_TT, "--inferenza", str(d), "--out", str(out)])
        res = json.loads((out / "punteggio.json").read_text(encoding="utf-8"))
        righe = {(r["id"], r["condizione"]): r for r in S.leggi_jsonl(out / "per_id.jsonl")}
        TT, TH, N = S.CONDIZIONE_TT, S.CONDIZIONE_THINK, S.CONDIZIONE_NT
        tab = res["tabella"]["algebra/" + TT]
        esiti = {t: righe[(i, TT)]["esito"] for t, i in scelti.items()}
        limite_32731 = sum(r["condizione"] == "trascritta" and r["arresto"] == "limite" and r["id"] in S.ids_nt(cfg)
                           and r["id"] not in scelti.values() for r in S.leggi_jsonl(paths["punteggio"] / "per_id.jsonl"))
        check("trascritta_think, inferenza finta: esiti noti col prefisso <think> (chiusa giusta, non chiusa, chiusa "
              "sbagliata, al limite); le altre 28 righe col testo del 32730 dopo la chiusura corrette come nel 32731, "
              "con le loro righe al limite (KCJAM)",
              rc == 0 and esiti == {"A": "corretto", "B": "non interpretabile", "C": "errato", "D": "non interpretabile"}
              and tab["corretti"] == 29 and tab["esiti"] == {"corretto": 29, "errato": 1, "non interpretabile": 2}
              and limite_32731 == 1 and tab["al_limite"] == 1 + limite_32731 and len(righe) == 32 * 6,
              (esiti, tab, limite_32731))
        ca = res["confronti"]["algebra"]
        c_tr, c_th = ca[f"{TT}_contro_trascritta"], ca[f"{TT}_contro_{TH}"]
        check("trascritta_think, inferenza finta: confronti appaiati con la trascritta (32730) e con "
              "neutra_trascritta_think (32774)",
              (c_tr["entrambe"], c_tr[f"solo_{TT}"], c_tr["solo_trascritta"], c_tr["nessuna"]) == (29, 0, 3, 0)
              and c_tr["id_solo_trascritta"] == sorted(scelti[t] for t in "BCD")
              and (c_th["entrambe"], c_th[f"solo_{TT}"], c_th[f"solo_{TH}"], c_th["nessuna"]) == (0, 29, 0, 3), (c_tr, c_th))
        check("trascritta_think, inferenza finta: misure precedenti rilette dai grezzi con gli esiti dei loro punteggi e "
              "prefisso del correttore per condizione",
              res["riferimento"]["esiti_uguali_al_32731"] == "96/96"
              and res["riferimento_32771"]["esiti_uguali_al_32772"] == "128/128"
              and res["riferimento_32774"]["esiti_uguali_al_32775"] == "160/160"
              and res["corrispondenza"]["problemi"] == 0
              and res["prefisso_correttore"] == {TT: "<think>", TH: "<think>", N: "", "figura": "", "neutra": "",
                                                 "trascritta": ""},
              {k: res.get(k) for k in ("riferimento_32771", "riferimento_32774", "corrispondenza")})
        coppie = defaultdict(dict)
        for i, t in S.ids_nt(cfg).items():
            if key[i]["coppia"]:
                coppie[key[i]["coppia"]][key[i]["variante"]] = i
        persi = {scelti[t] for t in "BCD"}
        attese = sum(v["a"] not in persi and v["b"] not in persi for v in coppie.values())
        md = (out / "tabelle.md").read_text(encoding="utf-8")
        check("trascritta_think, inferenza finta: coppie con entrambe corrette, quadro 2×2 e lettura del ragionamento",
              res["coppie"][TT]["entrambe_corrette"] == f"{attese}/{len(coppie)}"
              and res["coppie"]["trascritta"]["entrambe_corrette"] == f"{len(coppie)}/{len(coppie)}"
              and "| algebra | 32/32 | 29/32 | 1/32 | 0/32 |" in md
              and res["ragionamento"]["ragionamento_chiuso"] == "30/32"
              and res["ragionamento"]["non_chiusi_per_arresto"] == {"eos": 1, "limite": 1}
              and res["ragionamento"]["lettura_secondaria"]["id"] == [scelti["B"]],
              (res["coppie"][TT], {k: v for k, v in res["ragionamento"].items() if k != "per_id"}))
        o = base / "tt-con-config-di-c3"
        msg = rifiuto(["nt-punteggio", "--config", S.CONFIG_THINK, "--inferenza", str(d), "--out", str(o)], o)
        check("trascritta_think: inferenza di Violetto attribuita alla config di neutra_trascritta_think rifiutata senza "
              "output", msg is not None and msg.startswith("punteggio rifiutato") and "digest della configurazione" in msg
              and not o.exists(), (msg or "nessun rifiuto")[:600])
        d2, _ = inferenza_tt_finta(paths, base / "tt-prompt-chiusi", key, prompt_aperti=False)
        o = base / "tt-prompt-chiusi-punteggio"
        msg = rifiuto(["nt-punteggio", "--config", S.CONFIG_TT, "--inferenza", str(d2), "--out", str(o)], o)
        check("trascritta_think: prompt registrati col prefill vuoto rifiutati per la config col <think> aperto",
              msg is not None and "non chiusi dal prefill" in msg and not o.exists(), (msg or "nessun rifiuto")[:600])
    finally:
        shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    test_controllo()
    test_identita()
    test_verifica()
    test_correttore()
    test_componi()
    test_corrispondenza()
    test_think()
    test_genera()
    test_trascritta_think()
    test_punteggio_32730()
    test_think_dati()
    test_trascritta_think_dati()
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
