"""Preparazione e latenza della serie 3, bootstrap per componente e confronti per stile (scheda del pilota, §23).

**Varianti** (blocchi indicizzati da zero):
- C3: principale 24, rami 8 e 16 reiniettati dopo i blocchi 0 e 1 del decoder con h + rms(h).detach() · r, norm dei
  rami dopo il 2×2 (norma_rami "post-shuffle": LayerNorm affine sui 4.608 canali del blocco, γ e β di 4.608 elementi
  per ramo); F3: principale 26, rami 8, 16 e 24 dopo i blocchi 0, 1 e 2, stessa somma e stessa norm dei rami.
- C2 e F2: le C ed F storiche del §22 (job 32166 e 32169, serie f1-architetture-2), con la LayerNorm per patch prima
  del 2×2 nei rami (1.152 elementi di γ e β per ramo, "pre-shuffle").
Il principale ha in tutte la LayerNorm affine per patch prima del 2×2. Le config nuove sono quelle storiche salvo
`formato`, `norma_rami` e `inizializzazione` (CAMPI_DIVERSI); i pesi iniziali sono quelli del job 32112 coi tensori
compatibili copiati e γ = 1, β = 0 nuovi per la norm dei rami.

La latenza si misura nella stessa rotazione per C3, F3 e i due riferimenti storici C2 e F2.
L'encoder BF16 e i proiettori usano `bootstrap_componenti` per ricampionare gli stessi grappoli di
`f1_selezione.bootstrap` e ottenere anche i tassi per componente e per stile.

Solo libreria standard, più numpy nel bootstrap.
"""
from __future__ import annotations

from fractions import Fraction

from . import f1_selezione as S

SERIE = "f1-architetture-3"
SERIE_STORICA = "f1-architetture-2"
NUOVE = ("C3", "F3")
STORICHE = ("C2", "F2")
VARIANTI = NUOVE + STORICHE
NORMA_RAMI = "post-shuffle"
NORMA_RAMI_STORICA = "pre-shuffle"
CONFIG = {"C3": f"config/runs/{SERIE}-C.json", "F3": f"config/runs/{SERIE}-F.json",
          "C2": S.CONFIG["C"], "F2": S.CONFIG["F"]}
# Config e pesi iniziali di C3 e F3 (job 32191, §23.2) e delle varianti di partenza C2 e F2 (pesi del 32112).
CONFIG_SHA256 = {"C3": "77482bbc3bd54a3dfa961e48b543f41b65ef74449051298a8522e2cfe9e7f5b2",
                 "F3": "fe46699c22989458590e47bf76532ff38fdc2e8187a4dc508f21897526a4aa8a",
                 "C2": S.CONFIG_SHA256["C"], "F2": S.CONFIG_SHA256["F"]}
INIZIALE_SHA256 = {"C3": "3fe9a1ae9ca74a28ec52511cfc73e00642f1e7cb6c06d26f6a7a5ccd7ac76e0e",
                   "F3": "a9fd68c6331e446d5c3a4003ca075c7eb7a481a6af8d422ce1bff195f02579aa",
                   "C2": "5f35772539095f026e1162cd9892a736d258021cf0e58801a38791079987d947",
                   "F2": "84b3c1b15097b628eb1992eadd7a0db283d6a5dea312c071032ed60b59a6cf61"}
ARCHITETTURA = {  # blocco principale, rami (blocco, inserimento), somma della reiniezione, ordine della norm dei rami
    "C3": (24, ((8, 0), (16, 1)), "rms", NORMA_RAMI), "F3": (26, ((8, 0), (16, 1), (24, 2)), "rms", NORMA_RAMI),
    "C2": (24, ((8, 0), (16, 1)), "rms", NORMA_RAMI_STORICA),
    "F2": (26, ((8, 0), (16, 1), (24, 2)), "rms", NORMA_RAMI_STORICA)}
CAMPI_DIVERSI = ("formato", "inizializzazione", "norma_rami")  # config nuova contro la storica della stessa variante
ELEMENTI_NORM_RAMI = 4608  # elementi di γ e di β per ramo post-shuffle
PASSO_FINALE = 3605

CHECKPOINT_STORICO_SHA256 = {  # vl_adapter.safetensors al passo 3.605 (latenza 32170)
    "C2": "099d0f0000a5e63b7083443b1703404d1f18d02dd90b1e488a844dda8a38503a",
    "F2": "332e666e46f53c4ac8b362766b06d4593f5eabc52d5814c5976a06295717aca9"}
GPU_32162_32171 = "23fa2f27-82fd-0d5c-540f-29ab2bef077a"

COORDINATE = S.nome("geometria", "pilota-sviluppo", "coords")
MAX_NUOVI_TOKEN = 32  # limite della generazione: un'uscita senza EOS con 32 token l'ha raggiunto
QUASI_PAREGGIO = 0.125  # distanza fra i primi due logit sotto cui un disaccordo bf16 col generate() è ammesso

LATENZA = {**S.LATENZA,
           "modelli": "i due checkpoint finali nuovi (C3, F3, passo 3.605) e, come riferimento descrittivo nella stessa "
                      "rotazione, i due finali storici (C2 del 32166, F2 del 32169), caricati insieme nello stesso job "
                      "sulla stessa H100",
           "ordine": "nel giro k le varianti nell'ordine C3, F3, C2, F2 ruotato di k posizioni; dentro la variante gli "
                     "ingressi nell'ordine del campione, ciascuno ripetuto `ripetizioni` volte di fila",
           "controllo": "il primo token di ogni misura cronometrata (l'argmax calcolato dentro il tempo misurato) è "
                        "uguale a quello di generate() con un token nuovo sullo stesso ingresso, salvo quasi-pareggi "
                        "bf16 (distanza fra i primi due logit della misura ≤ 0,125, calcolata dopo la fine del tempo)",
           "regola": "solo C3 e F3; C2 e F2 non entrano nella regola"}


def registrate() -> bool:
    """Config e pesi iniziali nuovi registrati (sha256 non nulli)."""
    return all(CONFIG_SHA256[v] and INIZIALE_SHA256[v] for v in NUOVE)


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
