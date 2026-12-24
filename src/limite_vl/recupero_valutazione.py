"""Verifica della provenienza e esiti appaiati. I limiti non cambiano la correzione."""
from __future__ import annotations

from collections import defaultdict

from . import algebra_grafico_correttore as correttore, mm_punteggio, riferimento_c3 as R
from .recupero_c3 import esigi, impronta
from .recupero_pannelli import LIMITI, NT, T


def identita(nome, cfg, dichiarato, file_sha, tensori_file, tensori_caricati, sha_i):
    """Il chiamante misura entrambe le impronte dei tensori, per nome, dopo il caricamento."""
    esigi(dichiarato == file_sha and tensori_file == tensori_caricati, "adapter o digest scambiato")
    if nome == "R":
        esigi(file_sha == R.ADAPTER_SHA256 and R.sha256_config(cfg) == R.CONFIG_VALUTAZIONE_SHA256, "R")
    elif nome == "I":
        esigi(file_sha == sha_i and cfg["inizializzazione"]["adapter_sha256"] == sha_i, "I")
    else:
        esigi(nome in ("A", "B", "C") and file_sha not in (sha_i, R.ADAPTER_SHA256), "adapter storico")
    return dict(nome=nome, adapter=file_sha, tensori=tensori_caricati, config=R.sha256_config(cfg))


def valida_predizione(pred, ingresso, key, modello, prompt, tokenizer):
    from .generation import decode_until_eos
    from .processing import EOS_ID

    for k in ("id", "condizione"):
        esigi(pred[k] == ingresso[k] == key[k], k)
    cond = ingresso["condizione"]
    esigi(pred["modello"] == modello and pred["ingresso"] == key["ingresso"] == impronta(ingresso), "provenienza")
    esigi(pred["prompt_ids"] == prompt and pred["token_prompt"] == len(prompt)
          and prompt[-2:] == [151665, 151666], "prompt")
    tokens = pred["token_ids"]
    limite = LIMITI[cond]
    esigi(ingresso["limite"] == limite and 0 < len(tokens) <= limite and EOS_ID not in tokens[:-1], "token")
    testo, eos, n = decode_until_eos(tokenizer, tokens)
    esigi((eos or n == limite) and (testo, eos, n, "eos" if eos else "limite") ==
          tuple(pred[k] for k in ("testo", "eos", "token_generati", "arresto")), "testo/arresto")
    return giudica(key, testo, not eos)


def giudica(key, testo, limite):
    cond = key["condizione"]
    if cond == "mm-sviluppo":
        voto = mm_punteggio.giudica(key["originale"], testo)
    else:
        # Lo stesso correttore razionale per entrambi i compiti e per la sola ordinata.
        # La lettura (x,y) del pilota resta invariata.
        voto = correttore.valuta("prodotto" if cond == "invarianza" else "somma", testo, key["gold"])
    return {**key, "punteggio": voto, "ok": voto["esito"] == "corretto", "limite": limite}


def famiglie(esiti):
    gruppi = defaultdict(list)
    for r in esiti:
        if r["condizione"] in ("figura", "parziale", "invarianza", "ordinata"):
            gruppi[r["condizione"], r["famiglia"]].append(r)
    out = []
    for (cond, fam), rows in sorted(gruppi.items()):
        esigi(len(rows) == 2 and {r["membro"] for r in rows} == {0, 1} and
              len({r["tipo"] for r in rows}) == 1, "famiglia incompleta")
        a, b = sorted(rows, key=lambda x: x["membro"])
        valori = [r["punteggio"]["valore"] for r in (a, b)]
        out.append(dict(condizione=cond, famiglia=fam, tipo=a["tipo"], ids=[a["id"], b["id"]],
                        entrambe=a["ok"] and b["ok"], limite=a["limite"] or b["limite"],
                        cambiata=None if None in valori else valori[0] != valori[1]))
    return out


def confronti(per_modello, cond="figura"):
    """Righe per bootstrap appaiato. Un solo pannello alla volta."""
    gruppi = {}
    for nome in ("A", "B", "C", "R"):
        righe = [r for r in per_modello[nome] if r["condizione"] == cond]
        index = {(r["tipo"], r["famiglia"], tuple(r["ids"])): int(r["entrambe"]) for r in righe}
        esigi(index and len(index) == len(righe) and (not gruppi or index.keys() == gruppi["A"].keys()), "abbinamenti")
        gruppi[nome] = index
    return [dict(tipo=k[0], famiglia=k[1], condizione=cond, ids=k[2],
                 differenze={a+"-"+b: gruppi[a][k]-gruppi[b][k]
                             for a, b in ("CA", "BA", "CB", "AR", "BR", "CR")})
            for k in sorted(gruppi["A"])]


def conservati(t, nt):
    def indice(rows, cond):
        sub = [r for r in rows if r["condizione"] == cond]
        idx = {r["id"]: r for r in sub}
        esigi(len(sub) == len(idx), "duplicati")
        return idx
    a, b = indice(t, T), indice(nt, NT)
    esigi(a.keys() == b.keys() and all(a[i]["gold"] == b[i]["gold"] for i in a), "abbinamento T/NT")
    return [dict(id=i, tipo=a[i]["tipo"], successo_T=a[i]["ok"], successo_NT=b[i]["ok"],
                 conservato=b[i]["ok"] if a[i]["ok"] else None) for i in sorted(a)]


def indice_esatto(rows, attesi):
    """Il secondo elenco proviene dal pannello con impronta congelata, mai da un altro modello."""
    def indice(rs):
        d = {(r["id"], r["condizione"]): r for r in rs}
        esigi(len(rs) == len(d), "ID e condizione duplicati")
        return d
    dati = indice(rows)
    esigi(dati.keys() == indice(attesi).keys(), "pannello incompleto o inatteso")
    return dati


def esiti_mm(chiavi, predizioni):
    """Il correttore mm-1 riceve soltanto il formato nativo."""
    ridotte = [{k: p[k] for k in ("id", "testo", "eos", "token_generati")} for p in predizioni]
    rep = mm_punteggio.punteggio("mm-sviluppo", chiavi, ridotte)
    esigi(rep["valido"], "mm-1 incompleto")
    return rep


def quota_conservati(righe):
    n = sum(r["successo_T"] for r in righe)
    k = sum(r["conservato"] is True for r in righe)
    return dict(numeratore=k, denominatore=n, quota=k/n if n else None)


def piano_analisi(istanze, chiavi):
    """Ricostruzione esatta dai punti. Il valore considerato è quello del membro modificato."""
    from .algebra_grafico import da_specifica
    from .recupero_c3 import TIPI

    train = [da_specifica(r["specifica"]) for r in istanze if r["split"] == "train"]
    esigi(len(train) == 1024, "geometrie")
    visti = {"pendenza": {i.m for i in train}, "apertura": {i.a for i in train}}
    ids = {(r["famiglia"], r["membro"]): r["id"] for r in chiavi if r["condizione"] == "figura"}
    strati = {}
    for r in istanze:
        if r["split"] == "fig" and r["membro"] == 1:
            i = da_specifica(r["specifica"])
            t, f = r["tipo"], r["famiglia"]
            x = i.m if t == "pendenza" else i.a
            strati[f] = dict(tipo=t, valore=str(x), nuovo=x not in visti[t], ids=[ids[f, j] for j in (0, 1)])
    campione = []
    for tipo in TIPI:
        for nuovo in (False, True):
            gruppo = sorted(f for f, r in strati.items() if r["tipo"] == tipo and r["nuovo"] == nuovo)
            n = 22 if tipo == "pendenza" else 7
            esigi(len(gruppo) == (n if nuovo else 32-n), "novità")
            campione.extend(dict(famiglia=f, **strati[f]) for f in gruppo[:2])
    return dict(primario="figura, entrambe corrette, C-A in punti percentuali", strati=strati,
                campione=campione, seme=20261224, repliche=20000, generatore="numpy.random.Generator(PCG64)",
                ordine="pendenza poi apertura, famiglie lessicografiche, una matrice 20000 x 32 per tipo",
                quantili="np.quantile, 0.025 e 0.975, linear")


def primario(famiglie_modelli):
    """Ricampiona righe intere (entrambi i membri e tutti i modelli) entro tipo."""
    import numpy as np

    rng = np.random.Generator(np.random.PCG64(20261224))
    esiti = []
    repliche = np.zeros((20000, 4), dtype=np.int64)
    modelli = "ABCR"
    for tipo in ("pendenza", "apertura"):
        gruppo = [r for r in confronti(famiglie_modelli) if r["tipo"] == tipo]
        esigi(len(gruppo) == 32, "strato del primario")
        valori = {m: {x["famiglia"]: int(x["entrambe"]) for x in famiglie_modelli[m]
                      if x["condizione"] == "figura"} for m in modelli}
        blocco = [[valori[m][r["famiglia"]] for m in modelli] for r in gruppo]
        esiti.extend(blocco)
        repliche += np.asarray(blocco)[rng.integers(32, size=(20000, 32))].sum(axis=1)
    tabella = [[sum(a == i and c == j for a, _, c, _ in esiti) for j in (0, 1)] for i in (0, 1)]
    delta = (repliche[:, 2] - repliche[:, 0]) * (100/64)
    return dict(successi={m: sum(r[j] for r in esiti) for j, m in enumerate(modelli)},
                righe_A_colonne_C_01=tabella, C_meno_A_pp=100*(tabella[0][1]-tabella[1][0])/64,
                ic95_pp=np.quantile(delta, [.025, .975], method="linear").tolist(), numpy=np.__version__)
