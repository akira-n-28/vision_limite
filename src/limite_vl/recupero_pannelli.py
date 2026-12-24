"""Pannelli fissati prima dell'inferenza. Nessuna chiave nei campi inviati al processor."""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import groupby

from . import algebra_grafico as G, mm_punteggio
from .recupero_c3 import TIPI, SEME, esigi, impronta, verifica_coppia

T, NT = "trascritta", "neutra_trascritta"
LIMITI = {"figura": 512, "parziale": 512, "invarianza": 512, "ordinata": 64,
          T: 3072, NT: 3072, "mm-sviluppo": 32}
CONTEGGI = {"figura": 128, "parziale": 64, "invarianza": 32, "ordinata": 128, T: 32, NT: 32}


def parziali(i, ruolo):
    x, y = i.punti()[ruolo]
    etichetta = i.lettera(ruolo)
    token = etichetta + G.punto_testo(x, y)
    pre = G.premesse(i)
    esigi(pre.count(token) == 1, "premessa non univoca")
    return pre.replace(token, f"{etichetta}({x}, ?)")


def coppia(a, b, tipo, indice):
    verifica_coppia(a, b, tipo)
    op = TIPI[tipo]
    ruolo = G.RUOLO_SPOSTATO[tipo]
    par = parziali(a, ruolo)
    esigi(par == parziali(b, ruolo) and par.count("?") == 1, "fuga ordinata")
    for i in (a, b):
        domanda = G.domanda(i, op)
        casi = {"figura": (domanda, G.gold(i, op)),
                "ordinata": (f"What is the y-coordinate of point {i.lettera(ruolo)}?", str(i.punti()[ruolo][1]))}
        if indice < 16:
            casi["parziale"] = (par + "\n" + domanda, G.gold(i, op))
            if tipo == "pendenza":
                casi["invarianza"] = (G.domanda(i, "prodotto"), G.gold(i, "prodotto"))
        yield casi


def procedure():
    """Otto sistemi non singolari e otto equazioni con frazioni, controllo per sostituzione."""
    for j in range(1, 9):
        a, b = 2+j, 3*j-7
        x = Fraction(b + 2*j, a+2)
        y = j-x
        esigi(a+2 != 0 and a*x-2*y == b and x+y == j, "sistema")
        yield "sistema", f"For real x and y, {a}x - 2y = {b} and x + y = {j}. What is x?", str(x)
        n, m = j+2, j+3
        x = Fraction(n * (2*j-9), m) - j
        esigi(n*m != 0 and (x+j)/n == Fraction(2*j-9, m), "frazione")
        yield "frazione", f"Solve (x + {j})/{n} = {2*j-9}/{m} over the reals. What is x?", str(x)


def pannelli(righe, tecnico):
    """Restituisce coppie (ingresso, chiave). Stesso ID appaiato per T/NT."""
    out = []
    def aggiungi(fam, tipo, membro, cond, domanda, gold, png):
        ident = impronta([SEME, fam, membro, T if cond == NT else cond])[:20]
        inp = dict(id=ident, condizione=cond, testo=domanda, immagine=png, limite=LIMITI[cond])
        key = dict(id=ident, condizione=cond, famiglia=fam, tipo=tipo, membro=membro, gold=gold,
                   ingresso=impronta(inp))
        out.append((inp, key))

    def testo(fam, tipo, domanda, gold, bianco):
        aggiungi(fam, tipo, 0, T, domanda, gold, None)
        aggiungi(fam, tipo, 0, NT, domanda, gold, bianco)

    subset = [r for r in righe if r["split"] in (("cal",) if tecnico else ("fig", "testo"))]
    for fam, gruppo in groupby(subset, lambda r: r["famiglia"]):
        rows = list(gruppo)
        r = rows[0]
        if r["tipo"] in TIPI:
            a, b = (G.da_specifica(x["specifica"]) for x in rows)
            casi = list(coppia(a, b, r["tipo"], r["indice"]))
            for cond, (dom, risposta) in casi[0].items():
                q, gold = casi[1][cond]
                esigi(dom == q and ((risposta == gold) == (cond == "invarianza")), cond)
                for j, g in enumerate((risposta, gold)):
                    aggiungi(fam, r["tipo"], j, cond, dom, g, rows[j]["png"] + ".png")
    trascritte = subset[:8] if tecnico else [r for r in subset if r["split"] == "testo"]
    for j, r in enumerate(trascritte):
        i = G.da_specifica(r["specifica"])
        op = G.compito_base(j)
        # Anche per le due coppie tecniche ogni problema trascritto ha un ID proprio.
        testo(r["geometria"], op, G.premesse(i) + "\n" + G.domanda(i, op), G.gold(i, op),
              f"bianco-{i.stile['width']}x{i.stile['height']}.png")
    if not tecnico:
        for tipo, domanda, gold in procedure():
            testo(impronta(domanda), tipo, domanda, gold, "bianco-576x576.png")
    esigi(Counter(i["condizione"] for i, _ in out) == (
        {"figura": 4, "ordinata": 4, "invarianza": 2, "parziale": 4, T: 8, NT: 8}
        if tecnico else CONTEGGI), "conteggi pannelli")
    esigi(len({(i["id"], i["condizione"]) for i, _ in out}) == len(out), "ID ripetuto")
    esigi(len({i["testo"] for i, _ in out if i["condizione"] == T}) == len(trascritte)+(0 if tecnico else 16),
          "trascrizioni ripetute")
    return sorted(out, key=lambda pair: impronta(pair[0]))


def conservazione(chiave):
    """Selezione deterministica per famiglia, prima coppie poi singole."""
    mm_punteggio.verifica_chiave(chiave)
    gruppi = defaultdict(list)
    for k in chiave:
        gruppi[k["famiglia"], k["coppia"]].append(k)
    per_fam = defaultdict(list)
    for (fam, ident), gruppo in gruppi.items():
        esigi(len(gruppo) == 1 or (len(gruppo) == 2 and {k["variante"] for k in gruppo} == {"a", "b"}),
              "coppia mm-1")
        per_fam[fam].append((-len(gruppo), impronta([SEME, ident]), gruppo))
    presi = []
    for j, fam in enumerate(sorted(per_fam)):
        n, resto = divmod(64, len(per_fam))
        mancano = n + int(j < resto)
        for _, _, gruppo in sorted(per_fam[fam]):
            if len(gruppo) <= mancano:
                presi.extend(gruppo)
                mancano -= len(gruppo)
        esigi(mancano == 0, "quota mm-1")
    mm_punteggio.verifica_chiave(presi)
    return {k["id"] for k in presi}
