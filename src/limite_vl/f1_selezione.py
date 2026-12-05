"""Scelta fra le sei architetture F1 (docs/SCHEDA_PILOTA_1.md §22): punteggio primario per famiglia, differenze
appaiate con bootstrap a grappoli, sintesi della latenza e regola di scelta, registrati prima dei sei run.

**Varianti** (blocchi indicizzati da zero; config in config/runs/, impronte in CONFIG_SHA256):
- A: principale 24 da solo; B: 24 con 8 e 16 fusi all'ingresso; C: 24 con 8 e 16 reiniettati dopo i blocchi 0 e 1
  del decoder, somma riscalata ("rms");
- D: principale 26 da solo; E: 26 con 8, 16 e 24 fusi all'ingresso; F: 26 con 8, 16 e 24 reiniettati dopo i blocchi
  0, 1 e 2, somma riscalata.

**Componenti.** Un componente è un tasso su grappoli di uno strato:
- `coppie`: un grappolo è una coppia (le due varianti con la stessa domanda), corretto se entrambe le risposte lo sono;
- `esempi`: un grappolo è un'istanza con tutte le sue domande nello strato; il tasso è risposte corrette / risposte.
Nomi: `geometria|pilota-sviluppo|<compito>` e `geometria|lettere-sviluppo|<compito>` (coppie);
`<famiglia>|<pacchetto>|<compito>` per grafici, formule e pagine in mm-sviluppo (stili noti) e
mm-sviluppo-stile-nuovo (stile nuovo) (esempi); `supplemento|<sorgente>|<compito>` per PlotQA e UniMER (esempi).

**Punteggio** (`punteggi`, sulle risposte generate dal checkpoint finale, greedy a batch 1):
- geometria: media dei sei tassi di coppie (quadrant, coords, intersections del pilota; i tre compiti delle lettere
  scambiate);
- grafici, formule, pagine: per famiglia e stile la media delle accuratezze dei compiti presenti nello stile, poi
  0,5 · stili noti + 0,5 · stile nuovo;
- primario: 0,25 per famiglia; sensibilità: pesi delle esposizioni di training 0,60 / 0,15 / 0,15 / 0,10;
- PlotQA e UniMER: accuratezza sui loro esempi, fuori dal primario.
Le stime puntuali sono frazioni esatte (Fraction): i confronti con i margini non dipendono dall'arrotondamento.

**Bootstrap** (`bootstrap`): per ogni componente, in ordine di nome, si estraggono con reinserimento i suoi grappoli
(numpy.random.default_rng(SEME_BOOTSTRAP), REPLICHE ricampionamenti; indici uguali per tutte le varianti, quindi le
differenze sono appaiate). IC95 percentile (numpy.percentile, interpolazione lineare) della differenza fra varianti.

**Latenza** (`riassumi_latenza`): per variante e giro, la media sugli ingressi della mediana delle ripetizioni; la
latenza della variante è la mediana dei giri, la sua variabilità l'ampiezza (massimo − minimo) dei valori dei giri.
Si riportano separati tempo di prefill e tempo fino al primo token (TTFT).

**Regola** (`scelta`):
1. riferimento: la variante col primario maggiore;
2. ammesse: primario ≥ riferimento − MARGINE_COMPLESSIVO e, in ciascuna famiglia, punteggio ≥ quello del riferimento
   − MARGINE_FAMIGLIA (estremi inclusi);
3. fra le ammesse la più veloce al primo token; le ammesse la cui differenza dalla più veloce rientra nella
   variabilità delle misure ripetute (|ΔTTFT| ≤ massimo fra le due ampiezze) sono alla pari;
4. fra le pari, meno parametri visivi attivi; poi primario maggiore; poi la lettera.

Solo libreria standard, più numpy nel bootstrap.
"""
from __future__ import annotations

import statistics
from collections import defaultdict
from fractions import Fraction

VARIANTI = ("A", "B", "C", "D", "E", "F")
CONFIG = {"A": "config/runs/f1-architetture-2-A.json", "B": "config/runs/f1-architetture-2-B.json",
          "C": "config/runs/f1-architetture-2-rms-C.json", "D": "config/runs/f1-architetture-2-D.json",
          "E": "config/runs/f1-architetture-2-E.json", "F": "config/runs/f1-architetture-2-rms-F.json"}
CONFIG_SHA256 = {
    "A": "9f78c69d9a3b8f90c31f78cd23f7e061ef6ce10b7befef50da27f8df2b9e956a",
    "B": "96a194f5918770e7e94179fb6e8cca87f95e4a14290dff11109adefe045e4aec",
    "C": "4825817eefdb82a5b1b6c65fe37f9b62776e6d93fa46f61b387a88c7d09ca53f",
    "D": "75b488c4ae790a88cc5b30940e7a43ea9ac24b217d17ed77e3809658544421ad",
    "E": "0e5c3157bc906ff7c65bf2559d27303e16edaec6266fa94b4d29e981519eef6c",
    "F": "ef4527a3847c4f8df884fc4acc762ad927524d939a6989d9f108a6cf9df96838"}
# Pesi iniziali del job 32112 (outputs/f1-architetture-2/iniziale/<X>/vl_adapter.safetensors).
_INI_AD = "6da1709621b2f39a8142ae96ca4378f3ff69dd862f9a0fb2ac92a2bcfcd4831b"
_INI_BC = "5f35772539095f026e1162cd9892a736d258021cf0e58801a38791079987d947"
_INI_EF = "84b3c1b15097b628eb1992eadd7a0db283d6a5dea312c071032ed60b59a6cf61"
INIZIALE_SHA256 = {"A": _INI_AD, "B": _INI_BC, "C": _INI_BC, "D": _INI_AD, "E": _INI_EF, "F": _INI_EF}
ARCHITETTURA = {  # blocco principale, rami ausiliari (blocco, inserimento), somma nei punti di reiniezione
    "A": (24, (), "diretta"), "B": (24, ((8, "ingresso"), (16, "ingresso")), "diretta"),
    "C": (24, ((8, 0), (16, 1)), "rms"), "D": (26, (), "diretta"),
    "E": (26, ((8, "ingresso"), (16, "ingresso"), (24, "ingresso")), "diretta"),
    "F": (26, ((8, 0), (16, 1), (24, 2)), "rms")}
# Campi in cui le config possono differire: l'architettura e i pesi iniziali che ne dipendono.
CAMPI_ARCHITETTURA = ("formato", "vision_feature_block", "rami_ausiliari", "reiniezione", "inizializzazione",
                      "ottimizzatore")
PASSO_FINALE, PASSI_DESCRITTIVI = 3605, (500, 2000)
ESPOSIZIONI = 57676

FAMIGLIE = ("geometria", "grafici", "formule", "pagine")
PESI = {"primario": {"geometria": Fraction(1, 4), "grafici": Fraction(1, 4), "formule": Fraction(1, 4),
                     "pagine": Fraction(1, 4)},
        "sensibilita_esposizioni": {"geometria": Fraction(60, 100), "grafici": Fraction(15, 100),
                                    "formule": Fraction(15, 100), "pagine": Fraction(10, 100)}}
COMPITI_PILOTA = ("quadrant", "coords", "intersections")
COPPIE_PILOTA = 150
COMPITI_LETTERE = ("coord/quadrant", "coord/pair_lr", "coord/pair_ud")
COPPIE_LETTERE = 30
COMPITI_MM = {"grafici": ("grafici/valore", "grafici/serie", "grafici/confronto"),
              "formule": ("formule/trascrizione", "formule/dettaglio"),
              "pagine": ("pagine/cella", "pagine/unita", "pagine/campo")}
STILI = {"mm-sviluppo": "stili noti", "mm-sviluppo-stile-nuovo": "stile nuovo"}
PESO_STILE = Fraction(1, 2)
SORGENTI = {"plotqa": 64, "unimer": 60}
MARGINE_COMPLESSIVO, MARGINE_FAMIGLIA = Fraction(3, 100), Fraction(5, 100)
CONFRONTI = (("B", "A"), ("C", "A"), ("E", "D"), ("F", "D"), ("B", "C"), ("E", "F"), ("A", "D"))
REPLICHE, SEME_BOOTSTRAP = 10000, 20261206
PUNTEGGI = ("primario",) + FAMIGLIE + ("sensibilita_esposizioni", "plotqa", "unimer")

# Latenza (scripts/f1_architetture_latenza.py), registrata prima dei run.
LATENZA = {
    "ingressi": "i 40 esempi di config/diagnosi/f1-architetture-2-rami-campione.json (job 32127, sha256 fede23cf…): "
                "geometria v4 2 per famiglia, grafici, formule e pagine 4 per stile noto e 4 per stile nuovo, 4 PlotQA "
                "(compresi i due grafici da 40×76 patch) e 4 UniMER; byte dei PNG e domande dei pacchetti, sha256 "
                "controllati",
    "modelli": "i sei checkpoint finali (passo 3.605), caricati insieme nello stesso job, sulla stessa H100",
    "batch": 1, "riscaldamento": 3, "giri": 5, "ripetizioni": 5,
    "ordine": "nel giro k le varianti nell'ordine A-F ruotato di k posizioni; dentro la variante gli ingressi "
              "nell'ordine del campione, ciascuno ripetuto `ripetizioni` volte di fila",
    "ttft": "dal PNG in memoria e dal testo della domanda (decodifica, patch, token) al primo token greedy sulla CPU: "
            "processore, copia sulla GPU, forward con la cache (encoder, proiettori, decoder), logit dell'ultima "
            "posizione, argmax e .item()",
    "prefill": "dal lotto già sulla GPU (sincronizzato) alla fine del forward con la cache e dei logit dell'ultima "
               "posizione (sincronizzato)",
    "sintesi": "per variante e giro la media sui 40 ingressi della mediana delle ripetizioni; latenza = mediana dei "
               "giri; variabilità = massimo − minimo dei giri",
    "parita": "|TTFT_X − TTFT_più veloce| ≤ massimo fra le due variabilità",
    "parametri_visivi_attivi": "parametri di SigLIP2 eseguiti (embedding, blocchi 0..principale, post_layernorm) più "
                               "tutti quelli dell'adapter (proiettori con γ e β, rami, delimitatori)",
    "controllo": "il primo token misurato è uguale a quello di generate() con un token nuovo su ogni ingresso"}

CRITERIO = {
    "varianti": {v: {"config": CONFIG[v], "config_sha256": CONFIG_SHA256[v], "blocco": ARCHITETTURA[v][0],
                     "rami": [list(r) for r in ARCHITETTURA[v][1]], "reiniezione": ARCHITETTURA[v][2]}
                 for v in VARIANTI},
    "risposte": "generate dal checkpoint finale al passo 3.605, greedy a batch 1, al più 32 token; passi 500 e 2.000 "
                "solo per l'andamento",
    "primario": "0,25 per famiglia: geometria (media dei sei tassi di coppie corrette: quadrant, coords, "
                "intersections del pilota, 150 coppie ciascuno; i tre compiti delle lettere scambiate, 30 coppie "
                "ciascuno), grafici, formule, pagine (per famiglia e stile la media delle accuratezze per compito, poi "
                "0,5 stili noti mm-sviluppo + 0,5 stile nuovo mm-sviluppo-stile-nuovo)",
    "sensibilita": "graduatoria coi pesi delle esposizioni di training 0,60 / 0,15 / 0,15 / 0,10",
    "a_parte": "PlotQA (64) e UniMER (60) coi correttori collaudati; 31 compiti dello sviluppo v4; elenco delle "
               "lettere (insieme corretto e ordine esatto); coppie a domanda identica (quota di cambi e immagine "
               "scambiata ricavata); 106 esempi del training con immagine e domanda viste (TSV del 32109)",
    "regola": ["riferimento: primario maggiore",
               "ammesse: primario ≥ riferimento − 3 punti e, in ogni famiglia, ≥ riferimento − 5 punti",
               "fra le ammesse la latenza al primo token più bassa",
               "differenza entro la variabilità delle misure ripetute: meno parametri visivi attivi, poi primario "
               "maggiore"],
    "margine_complessivo": float(MARGINE_COMPLESSIVO), "margine_famiglia": float(MARGINE_FAMIGLIA),
    "confronti": [f"{a}−{b}" for a, b in CONFRONTI],
    "bootstrap": {"repliche": REPLICHE, "seme": SEME_BOOTSTRAP,
                  "unita": "coppia (pilota, lettere), istanza con tutte le sue domande (multimodali), esempio "
                           "(supplemento)",
                  "strati": "compito e pacchetto (stile)", "intervallo": "percentile al 95%, appaiato"},
    "latenza": LATENZA,
    "solo_sviluppo": True,
}


# ---------------------------------------------------------------- struttura dei componenti

def nome(gruppo: str, pacchetto: str, compito: str) -> str:
    return f"{gruppo}|{pacchetto}|{compito}"


def struttura(chiavi: dict[str, list[dict]]) -> dict[str, dict]:
    """Componenti dalle chiavi: {nome: {"tipo": "coppie"|"esempi", "pacchetto", "grappoli": [[id, ...], ...]}}, coi
    grappoli in ordine di identificativo. Errore se una coppia non ha due varianti, se un'istanza ha domande di più
    compiti o se un compito o una sorgente non sono quelli attesi."""
    out: dict[str, dict] = {}

    def coppie(pacchetto: str, compiti: tuple[str, ...], attese: int, gruppo: str) -> None:
        by: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
        for k in chiavi[pacchetto]:
            by[(k["compito"], k["coppia"])].append((k["variante"], k["id"]))
        trovati = sorted({t for t, _ in by})
        if trovati != sorted(compiti):
            raise ValueError(f"{pacchetto}: compiti {trovati}, attesi {sorted(compiti)}")
        for t in compiti:
            gr = []
            for (tt, c), membri in sorted(by.items()):
                if tt != t:
                    continue
                if sorted(v for v, _ in membri) != ["a", "b"]:
                    raise ValueError(f"{pacchetto}: coppia {c} con varianti {sorted(v for v, _ in membri)}")
                gr.append([i for _, i in sorted(membri)])
            if len(gr) != attese:
                raise ValueError(f"{pacchetto}/{t}: {len(gr)} coppie, attese {attese}")
            out[nome(gruppo, pacchetto, t)] = {"tipo": "coppie", "pacchetto": pacchetto, "grappoli": gr}

    coppie("pilota-sviluppo", COMPITI_PILOTA, COPPIE_PILOTA, "geometria")
    coppie("lettere-sviluppo", COMPITI_LETTERE, COPPIE_LETTERE, "geometria")
    for pacchetto in STILI:
        ist: dict[str, list[dict]] = defaultdict(list)
        for k in chiavi[pacchetto]:
            ist[k["coppia"]].append(k)
        strati: dict[str, list[list[str]]] = defaultdict(list)
        for c, ks in sorted(ist.items()):
            compiti, fams = {k["compito"] for k in ks}, {k["famiglia"] for k in ks}
            if len(compiti) != 1 or len(fams) != 1:
                raise ValueError(f"{pacchetto}: istanza {c} con compiti {sorted(compiti)} e famiglie {sorted(fams)}")
            f, t = fams.pop(), compiti.pop()
            if f not in COMPITI_MM or t not in COMPITI_MM[f]:
                raise ValueError(f"{pacchetto}: istanza {c} con famiglia {f!r} e compito {t!r}")
            strati[nome(f, pacchetto, t)].append(sorted(k["id"] for k in ks))
        for n, gr in strati.items():
            out[n] = {"tipo": "esempi", "pacchetto": pacchetto, "grappoli": gr}
    sup: dict[str, list[list[str]]] = defaultdict(list)
    for k in chiavi["supplemento-32090"]:
        if k["sorgente"] not in SORGENTI:
            raise ValueError(f"supplemento: sorgente {k['sorgente']!r}")
        sup[nome("supplemento", k["sorgente"], k["compito"])].append([k["id"]])
    conta = {s: sum(len(g) for n, g in sup.items() if n.split("|")[1] == s) for s in SORGENTI}
    if conta != SORGENTI:
        raise ValueError(f"supplemento: esempi per sorgente {conta}, attesi {SORGENTI}")
    for n, gr in sup.items():
        out[n] = {"tipo": "esempi", "pacchetto": "supplemento-32090", "grappoli": sorted(gr)}
    return dict(sorted(out.items()))


def conteggi(strutt: dict[str, dict], corretti: dict[str, dict[str, int]]) -> dict[str, dict]:
    """Per componente: per grappolo (n, c) e totali, dalle risposte corrette per pacchetto e ID (0/1). Errore se manca
    un ID."""
    out = {}
    for n, comp in strutt.items():
        cor = corretti[comp["pacchetto"]]
        nn, cc = [], []
        for g in comp["grappoli"]:
            vals = [cor[i] for i in g]
            if comp["tipo"] == "coppie":
                nn.append(1)
                cc.append(int(all(vals)))
            else:
                nn.append(len(vals))
                cc.append(sum(vals))
        out[n] = {"n": nn, "c": cc, "totale_n": sum(nn), "totale_c": sum(cc)}
    return out


# ---------------------------------------------------------------- punteggi

def _media(xs: list):
    return sum(xs[1:], xs[0]) / len(xs)


def punteggi(tot: dict[str, tuple]) -> dict:
    """Punteggi da {componente: (corrette, n)}: interi danno frazioni esatte, array numpy danno array (bootstrap)."""
    esatto = all(isinstance(c, int) and isinstance(m, int) for c, m in tot.values())
    w = (lambda p: p) if esatto else float  # pesi frazionari con gli interi, float con gli array del bootstrap

    def q(n: str):
        c, m = tot[n]
        return Fraction(c, m) if esatto else c / m

    geo = [q(nome("geometria", "pilota-sviluppo", t)) for t in COMPITI_PILOTA]
    geo += [q(nome("geometria", "lettere-sviluppo", t)) for t in COMPITI_LETTERE]
    out = {"geometria": _media(geo)}
    for f, compiti in COMPITI_MM.items():
        per_stile = []
        for p in STILI:
            presenti = [nome(f, p, t) for t in compiti if nome(f, p, t) in tot]
            if not presenti:
                raise ValueError(f"{f}: nessun compito in {p}")
            per_stile.append(_media([q(n) for n in presenti]))
        out[f] = w(PESO_STILE) * per_stile[0] + w(1 - PESO_STILE) * per_stile[1]
    for chiave, pesi in PESI.items():
        out[chiave] = sum((w(pesi[f]) * out[f] for f in FAMIGLIE[1:]), w(pesi[FAMIGLIE[0]]) * out[FAMIGLIE[0]])
    for s in SORGENTI:
        comps = [n for n in tot if n.startswith(f"supplemento|{s}|")]
        if not comps:
            raise ValueError(f"supplemento: nessun componente di {s}")
        c = sum((tot[n][0] for n in comps[1:]), tot[comps[0]][0])
        m = sum((tot[n][1] for n in comps[1:]), tot[comps[0]][1])
        out[s] = Fraction(c, m) if esatto else c / m
    return out


def totali(cont: dict[str, dict]) -> dict[str, tuple[int, int]]:
    return {n: (v["totale_c"], v["totale_n"]) for n, v in cont.items()}


# ---------------------------------------------------------------- bootstrap

def bootstrap(cont: dict[str, dict[str, dict]], repliche: int = REPLICHE, seme: int = SEME_BOOTSTRAP) -> dict:
    """cont[variante] = conteggi(...) sulla stessa struttura. Restituisce {variante: {punteggio: array (repliche,)}},
    con gli stessi grappoli estratti per tutte le varianti."""
    import numpy as np

    varianti = sorted(cont)
    nomi = sorted(cont[varianti[0]])
    if any(sorted(cont[v]) != nomi for v in varianti):
        raise ValueError("componenti diversi fra le varianti")
    rng = np.random.default_rng(seme)
    tot = {v: {} for v in varianti}
    for n in nomi:
        nn = np.asarray(cont[varianti[0]][n]["n"])
        if any(cont[v][n]["n"] != cont[varianti[0]][n]["n"] for v in varianti):
            raise ValueError(f"{n}: grappoli diversi fra le varianti")
        idx = rng.integers(0, len(nn), size=(repliche, len(nn)))
        n_rep = nn[idx].sum(axis=1).astype(float)
        for v in varianti:
            tot[v][n] = (np.asarray(cont[v][n]["c"])[idx].sum(axis=1).astype(float), n_rep)
    return {v: punteggi(tot[v]) for v in varianti}


def differenze(stime: dict[str, dict], rep: dict[str, dict], confronti=CONFRONTI) -> dict:
    """Per confronto X−Y e punteggio: differenza delle stime puntuali, IC95 percentile delle differenze appaiate,
    quota di repliche con differenza > 0."""
    import numpy as np

    out = {}
    for x, y in confronti:
        row = {}
        for k in PUNTEGGI:
            d = rep[x][k] - rep[y][k]
            lo, hi = np.percentile(d, [2.5, 97.5])
            row[k] = {"differenza": float(stime[x][k] - stime[y][k]), "ic95": [float(lo), float(hi)],
                      "quota_repliche_sopra_zero": float((d > 0).mean())}
        out[f"{x}-{y}"] = row
    return out


# ---------------------------------------------------------------- latenza

def riassumi_latenza(righe: list[dict], famiglia_di: dict[str, str] | None = None) -> dict:
    """righe: {variante, giro, id, ripetizione, ttft_s, prefill_s}. Per variante: valori per giro (media sugli
    ingressi della mediana delle ripetizioni), mediana dei giri e ampiezza; anche per famiglia degli ingressi."""
    by: dict[tuple, list[dict]] = defaultdict(list)
    for r in righe:
        by[(r["variante"], r["giro"], r["id"])].append(r)
    out = {}
    for v in sorted({r["variante"] for r in righe}):
        giri = sorted({g for (vv, g, _) in by if vv == v})
        ids = sorted({i for (vv, _, i) in by if vv == v})
        res = {"giri": len(giri), "ingressi": len(ids)}
        for misura in ("ttft_s", "prefill_s"):
            per_giro = []
            for g in giri:
                if sorted(i for (vv, gg, i) in by if vv == v and gg == g) != ids:
                    raise ValueError(f"{v}: ingressi diversi nel giro {g}")
                per_giro.append(statistics.fmean(statistics.median(x[misura] for x in by[(v, g, i)]) for i in ids))
            res[misura] = {"per_giro": per_giro, "mediana": statistics.median(per_giro),
                           "ampiezza": max(per_giro) - min(per_giro)}
            if famiglia_di:
                fam = {}
                for f in sorted({famiglia_di[i] for i in ids}):
                    sel = [i for i in ids if famiglia_di[i] == f]
                    fam[f] = statistics.median(statistics.fmean(statistics.median(x[misura] for x in by[(v, g, i)])
                                                                for i in sel) for g in giri)
                res[misura]["per_famiglia"] = fam
        out[v] = res
    return out


# ---------------------------------------------------------------- regola

def scelta(stime: dict[str, dict], latenza: dict[str, dict], parametri_attivi: dict[str, int]) -> dict:
    """Regola registrata: stime[v] coi punteggi (Fraction), latenza[v] = {"ttft": mediana, "ampiezza": ...},
    parametri_attivi[v]. Restituisce riferimento, ammesse coi motivi, pari e scelta, con la motivazione."""
    varianti = sorted(stime)
    ref = max(varianti, key=lambda v: (stime[v]["primario"], -parametri_attivi[v], -ord(v)))
    ammesse, escluse = [], {}
    for v in varianti:
        motivi = []
        if stime[v]["primario"] < stime[ref]["primario"] - MARGINE_COMPLESSIVO:
            motivi.append(f"primario {float(stime[v]['primario'] - stime[ref]['primario']) * 100:+.2f} punti dal "
                          "riferimento, oltre −3")
        for f in FAMIGLIE:
            if stime[v][f] < stime[ref][f] - MARGINE_FAMIGLIA:
                motivi.append(f"{f} {float(stime[v][f] - stime[ref][f]) * 100:+.2f} punti dal riferimento, oltre −5")
        if motivi:
            escluse[v] = motivi
        else:
            ammesse.append(v)
    veloce = min(ammesse, key=lambda v: (latenza[v]["ttft"], v))
    pari = [v for v in ammesse
            if abs(latenza[v]["ttft"] - latenza[veloce]["ttft"]) <= max(latenza[v]["ampiezza"], latenza[veloce]["ampiezza"])]
    scelta_v = min(pari, key=lambda v: (parametri_attivi[v], -stime[v]["primario"], v))
    if len(pari) == 1:
        motivo = f"{scelta_v}: la più veloce al primo token fra le ammesse, oltre la variabilità delle misure ripetute"
    else:
        motivo = (f"{scelta_v}: fra le ammesse alla pari sulla latenza ({', '.join(pari)}) ha meno parametri visivi "
                  "attivi" + ("" if sum(parametri_attivi[v] == parametri_attivi[scelta_v] for v in pari) == 1
                              else ", a parità il primario maggiore"))
    return {"riferimento": ref, "ammesse": ammesse, "escluse": escluse, "piu_veloce": veloce, "pari_latenza": pari,
            "scelta": scelta_v, "motivo": motivo,
            "stime": {v: {k: float(stime[v][k]) for k in PUNTEGGI if k in stime[v]} for v in varianti},
            "latenza": {v: latenza[v] for v in varianti}, "parametri_visivi_attivi": parametri_attivi}


def graduatoria(stime: dict[str, dict], chiave: str = "primario") -> list[str]:
    return sorted(stime, key=lambda v: (-stime[v][chiave], v))
