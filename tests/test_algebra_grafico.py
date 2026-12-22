#!/usr/bin/env python3
"""Algebra dal grafico su istanze piccole, configurazioni registrate e generazioni simulate."""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
import sys
import tempfile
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
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
