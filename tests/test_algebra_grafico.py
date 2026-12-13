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
  che cambiano il gold del loro compito.
Il rendering usa matplotlib (in un job CPU o sul portatile)."""
from __future__ import annotations

import copy
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from limite_vl import algebra_grafico as G  # noqa: E402
from limite_vl import algebra_grafico_correttore as C  # noqa: E402
from limite_vl import algebra_grafico_verifica as VF  # noqa: E402
from limite_vl import pilota1  # noqa: E402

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


if __name__ == "__main__":
    test_controllo()
    test_identita()
    test_verifica()
    test_correttore()
    test_componi()
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
