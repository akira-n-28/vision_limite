"""Config registrata di C3, bootstrap per componente e confronti per stile (scheda del pilota, §23).

C3: principale 24, rami 8 e 16 reiniettati dopo i blocchi 0 e 1 del decoder con h + rms(h).detach() · r; LayerNorm
affine per patch prima del 2×2 nel principale, norm dei rami dopo il 2×2 (norma_rami "post-shuffle": LayerNorm affine
sui 4.608 canali del blocco, γ e β di 4.608 elementi per ramo).

L'encoder BF16 legge la config registrata di C3 (CONFIG, CONFIG_SHA256). L'encoder BF16 e i proiettori usano
`bootstrap_componenti` per ricampionare gli stessi grappoli di `f1_selezione.bootstrap` e ottenere anche i tassi per
componente e per stile. Le costanti della preparazione dei pesi iniziali e delle config di C3 e F3 (config e pesi di
partenza C2 e F2, impronte dei pesi del 32191, campi diversi dalle config storiche) si leggono alla revisione e70b5d6.

Solo libreria standard, più numpy nel bootstrap.
"""
from __future__ import annotations

from fractions import Fraction

from . import f1_selezione as S

NORMA_RAMI = "post-shuffle"
# Config registrata di C3 (job 32191, §23.2; run 32194).
CONFIG = {"C3": "config/runs/f1-architetture-3-C.json"}
CONFIG_SHA256 = {"C3": "77482bbc3bd54a3dfa961e48b543f41b65ef74449051298a8522e2cfe9e7f5b2"}

COORDINATE = S.nome("geometria", "pilota-sviluppo", "coords")
QUASI_PAREGGIO = 0.125  # distanza fra i primi due logit sotto cui un disaccordo bf16 col generate() è ammesso


# ---------------------------------------------------------------- bootstrap con i componenti

def bootstrap_componenti(cont: dict[str, dict[str, dict]], repliche: int = S.REPLICHE,
                         seme: int = S.SEME_BOOTSTRAP) -> tuple[dict, dict]:
    """Come f1_selezione.bootstrap (stesso generatore, stesso ordine dei componenti e delle estrazioni, quindi le stesse
    repliche dei punteggi), più i tassi di ogni componente per replica. Restituisce ({variante: {punteggio: array}},
    {variante: {componente: array}})."""
    import numpy as np

    varianti = sorted(cont)
    nomi = sorted(cont[varianti[0]])
    if any(sorted(cont[v]) != nomi for v in varianti):
        raise ValueError("componenti diversi fra le varianti")
    rng = np.random.default_rng(seme)
    tot = {v: {} for v in varianti}
    comp = {v: {} for v in varianti}
    for n in nomi:
        nn = np.asarray(cont[varianti[0]][n]["n"])
        if any(cont[v][n]["n"] != cont[varianti[0]][n]["n"] for v in varianti):
            raise ValueError(f"{n}: grappoli diversi fra le varianti")
        idx = rng.integers(0, len(nn), size=(repliche, len(nn)))
        n_rep = nn[idx].sum(axis=1).astype(float)
        for v in varianti:
            c_rep = np.asarray(cont[v][n]["c"])[idx].sum(axis=1).astype(float)
            tot[v][n] = (c_rep, n_rep)
            comp[v][n] = c_rep / n_rep
    return {v: S.punteggi(tot[v]) for v in varianti}, comp


def tassi_esatti(cont_v: dict[str, dict]) -> dict:
    """Tasso esatto (Fraction) di ogni componente di una variante."""
    return {n: Fraction(c["totale_c"], c["totale_n"]) for n, c in cont_v.items()}


def per_stile(tassi: dict) -> dict:
    """Per famiglia multimodale e stile, la media dei tassi dei compiti presenti (Fraction con i tassi esatti, array con
    le repliche di bootstrap_componenti): le due metà del punteggio di famiglia."""
    out = {}
    for f, compiti in S.COMPITI_MM.items():
        for p, stile in S.STILI.items():
            q = [tassi[S.nome(f, p, t)] for t in compiti if S.nome(f, p, t) in tassi]
            out[f"{f}|{stile}"] = sum(q[1:], q[0]) / len(q)
    return out


def ic_componente(cont: dict[str, dict], nome_comp: str, x: str, y: str, repliche: int = S.REPLICHE,
                  seme: int = S.SEME_BOOTSTRAP) -> list[float]:
    """IC95 della differenza X − Y del solo componente col generatore ripartito dal seme (metodo delle tabelle per
    componente del rapporto 32162-32171, analisi.py): confrontabile con quelle tabelle."""
    import numpy as np

    rng = np.random.default_rng(seme)
    n = np.asarray(cont[x][nome_comp]["n"])
    cx, cy = np.asarray(cont[x][nome_comp]["c"]), np.asarray(cont[y][nome_comp]["c"])
    idx = rng.integers(0, len(n), size=(repliche, len(n)))
    d = (cx[idx].sum(1) - cy[idx].sum(1)) / n[idx].sum(1)
    return [float(v) for v in np.percentile(d, [2.5, 97.5])]


def differenze_componenti(cont: dict[str, dict], rep_comp: dict[str, dict], confronti, nomi=None) -> dict:
    """Per confronto X−Y e componente: conteggi, differenza dei tassi esatti, IC95 percentile appaiato e quota di
    repliche sopra zero (stesse repliche del bootstrap dei punteggi), più l'IC95 del solo componente (ic_componente)."""
    import numpy as np

    nomi = sorted(nomi or next(iter(cont.values())))
    out = {}
    for x, y in confronti:
        row = {}
        for n in nomi:
            cx, cy = cont[x][n], cont[y][n]
            d = rep_comp[x][n] - rep_comp[y][n]
            lo, hi = np.percentile(d, [2.5, 97.5])
            row[n] = {x: [cx["totale_c"], cx["totale_n"]], y: [cy["totale_c"], cy["totale_n"]],
                      "differenza": float(Fraction(cx["totale_c"], cx["totale_n"]) - Fraction(cy["totale_c"], cy["totale_n"])),
                      "ic95": [float(lo), float(hi)], "quota_repliche_sopra_zero": float((d > 0).mean()),
                      "ic95_solo_componente": ic_componente(cont, n, x, y)}
        out[f"{x}-{y}"] = row
    return out


def differenze_stile(stime_stile: dict[str, dict], rep_stile: dict[str, dict], confronti) -> dict:
    import numpy as np

    out = {}
    for x, y in confronti:
        row = {}
        for k in stime_stile[x]:
            d = rep_stile[x][k] - rep_stile[y][k]
            lo, hi = np.percentile(d, [2.5, 97.5])
            row[k] = {"differenza": float(stime_stile[x][k] - stime_stile[y][k]), "ic95": [float(lo), float(hi)],
                      "quota_repliche_sopra_zero": float((d > 0).mean())}
        out[f"{x}-{y}"] = row
    return out
