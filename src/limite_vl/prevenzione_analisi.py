"""Ricalcolo da esiti per ID. Popolazioni dei due primari separate e indici comuni entro ciascuna."""
from collections import Counter, defaultdict
from statistics import median

import numpy as np

from . import prevenzione as A
from .prevenzione_finale import TESTO, DINAMICHE
from .recupero_c3 import esigi, impronta, TIPI

CONTRASTI = {"VT-S": (-1,0,0,1), "V-T": (0,1,-1,0), "V-S": (-1,1,0,0), "T-S": (-1,0,1,0),
             "VT-V": (0,-1,0,1), "VT-T": (0,0,-1,1), "VT-V-T+S": (1,-1,-1,1)}


def gruppi(rows, *campi):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[c] for c in campi)].append(r)
    for chiave in sorted(out):
        yield dict(zip(campi, chiave)), out[chiave]


def novita(geometrie, chiavi, lunghi):
    train = [A.G.da_specifica(x["specifica"]) for x in geometrie]
    esigi(len(train) == len({x["geometria"] for x in geometrie}) == 4096, "geometrie")
    visti = dict(pendenza={i.m for i in train}, apertura={i.a for i in train})
    out = []
    for chiave, membri in gruppi(chiavi, "tipo", "famiglia"):
        a, b = sorted(membri, key=lambda x:x["membro"])
        i, j = (A.estrai(x["fatti"]) for x in (a, b))
        tipo = chiave["tipo"]
        u, v = (i.m, j.m) if tipo == "pendenza" else (i.a, j.a)
        esigi((a["id"] in lunghi) == (b["id"] in lunghi), "coppia lunga")
        out.append(dict(chiave, ids=[a["id"], b["id"]], lunga=a["id"] in lunghi,
                        prima=str(u), dopo=str(v), base_nuova=u not in visti[tipo], nuova=v not in visti[tipo],
                        solo_modificata=u in visti[tipo] and v not in visti[tipo]))
    esigi(len(out) == 64 and sum(x["lunga"] for x in out) == 32, "popolazioni")
    return out


def coppie(voti, strati):
    for chiave, rows in gruppi([x for x in voti if x["pannello"] != "trasferimento"],
                              "pannello", "braccio", "condizione", "tipo", "famiglia"):
        a, b = sorted(rows, key=lambda x:x["membro"])
        mm = a["pannello"] == "mm"
        esigi([a["membro"],b["membro"]] == (["a","b"] if mm else [0,1]), "membri")
        vals = [x.get("valore") for x in (a, b)]
        ids = [a["id"],b["id"]]
        extra = {}
        if not mm:
            s = strati[a["famiglia"]]
            esigi(ids == s["ids"], "abbinamenti")
            extra = {n:s[n] for n in ("nuova", "solo_modificata", "lunga")}
        yield dict(chiave, ids=ids, valori=vals, successi=[a["corretto"],b["corretto"]],
                   entrambe=a["corretto"] and b["corretto"], entrambe_eos=a["corretto_eos"] and b["corretto_eos"],
                   coperte=all(not r["astensione"] for r in rows),
                   uguali=None if None in vals else vals[0] == vals[1], **extra)


def bootstrap(dati, seme=A.SEME):
    """dati[v][(tipo, famiglia, ID base, ID variante)] = (numeratore, denominatore)."""
    chiavi = sorted(dati["S"])
    esigi(chiavi and all(sorted(dati[v]) == chiavi for v in A.VARIANTI), "indici comuni")
    rng = np.random.default_rng(seme)
    campioni = []
    for tipo in TIPI:
        sel = [j for j,k in enumerate(chiavi) if k[0] == tipo]
        esigi(len(sel)*2 == len(chiavi), "strati")
        campioni.append(rng.choice(sel, size=(10000,len(sel))))
    indici = np.concatenate(campioni, axis=1)
    mat = np.array([[dati[v][k] for v in A.VARIANTI] for k in chiavi], dtype=np.int64)
    esigi((mat[:, :, 1] == mat[:, 0:1, 1]).all() and (mat[:,:,0] <= mat[:,:,1]).all(), "denominatori comuni")
    somme = np.concatenate((mat.sum(0)[None, :, :], mat[indici].sum(1)))
    den = somme[:, 0, 1]
    righe = []
    for nome, pesi in CONTRASTI.items():
        num = somme[:,:,0] @ np.asarray(pesi)
        ok = den[1:] != 0
        rep = 100*num[1:][ok]/den[1:][ok]
        intervallo = np.quantile(rep, [.025,.975], method="linear").tolist() if len(rep) else [None,None]
        righe.append(dict(contrasto=nome, principale=nome in ("VT-S","V-T"), famiglie=len(chiavi),
                          stima_pp=float(100*num[0]/den[0]) if den[0] else None, ic95_pp=intervallo,
                          indefinite=int(10000-len(rep)), quota_indefinite=(10000-len(rep))/10000))
    return dict(ordine=chiavi, seme=seme, indici=impronta(indici.tolist()), contrasti=righe)


def primari(voti, pairs):
    a = [r for r in voti if r["pannello"] == "finale"]
    rif = {r["id"]:r["corretto"] for r in a if r["condizione"] == TESTO and r["braccio"] == "S"}
    esigi(len(rif) == 64, "riferimento lungo")
    risultati, campioni = [], {}
    for c, n in (("ordinata", 64), ("bianco", 32)):
        dati = {}
        for v in ("I", *A.VARIANTI):
            rows = [r for r in pairs if r["pannello"] == "finale" and r["braccio"] == v and r["condizione"] == c]
            d = {}
            for r in rows:
                k = (r["tipo"],r["famiglia"],*r["ids"])
                if c == "bianco":
                    successi = [rif[i] for i in r["ids"]]
                    d[k] = (sum(x and y for x,y in zip(successi,r["successi"])), sum(successi))
                else:
                    d[k] = (int(r["entrambe"]),1)
            esigi(len(d) == n == len(rows) and (not dati or dati["I"].keys() == d.keys()), "primario")
            dati[v] = d
            num, den = map(sum,zip(*d.values()))
            risultati.append(dict(esito=c, braccio=v, numeratore=num, denominatore=den, quota=num/den if den else None))
        campioni[c] = bootstrap(dati)
    return dict(primari=risultati, bootstrap=campioni)


def confronti(voti):
    idx = {(r["pannello"],r["id"],r["braccio"],r["condizione"]): r for r in voti}
    esigi(len(idx) == len(voti), "identità logiche")
    for x in voti:
        p, i, v, c = (x[n] for n in ("pannello","id","braccio","condizione"))
        if p == "mm":
            continue
        basi = []
        if c in ("bianco","coerente","irrilevante","integrata",*DINAMICHE):
            basi.append(("S", TESTO))
        if v != "I" and c in ("ordinata","estrazione","bianco"):
            basi.append(("I", c))
        if c in ("coerente","irrilevante"):
            basi.append((v, "bianco"))
        if c == "irrilevante":
            basi.append((v, "coerente"))
        if c in DINAMICHE:
            basi.append((v, "integrata"))
        if c == "parziale":
            basi.append((v, "estratta"))
        for b, cond in basi:
            y = idx[p,i,b,cond]
            prima, dopo = y["corretto"], x["corretto"]
            yield dict(pannello=p, id=i, braccio=v, condizione=c, tipo=x["tipo"], famiglia=x["famiglia"],
                       riferimento=TESTO if cond == TESTO else b+"/"+cond, prima=prima, dopo=dopo,
                       comune=prima and dopo, guadagno=dopo and not prima, perdita=prima and not dopo)


def percorsi(voti):
    idx = {(r["id"],r["braccio"],r["condizione"]): r for r in voti if r["pannello"] == "finale"}
    for (i,v,c), x in idx.items():
        if c not in DINAMICHE:
            continue
        lettura = idx[i,v,"estrazione" if c == "estratta" else "ordinata"]
        yield dict(id=i, tipo=x["tipo"], famiglia=x["famiglia"], braccio=v, condizione=c,
                   fedele=lettura["corretto"], simbolico=x.get("simbolico"), coerente=x.get("coerente"),
                   implicata=x.get("implicata"), corretto=x["corretto"], astensione=x["astensione"],
                   integrata=idx[i,v,"integrata"]["corretto"], esatta=idx[i,v,TESTO]["corretto"],
                   secondi_esperimento=lettura["secondi"]+(x.get("secondi") or 0),
                   secondi_autonomi=lettura["secondi"]+x["secondi_autonomi"])


def riepilogo(voti):
    for campi in [("pannello", "braccio", "condizione", "tipo"), ("pannello", "braccio", "condizione")]:
        for k, rows in gruppi(voti, *campi):
            if k["pannello"] == "mm" and "tipo" not in k:
                continue
            g = [r for r in rows if not r["astensione"]]
            lung = [r["lunghezza"] for r in g]
            yield dict(k, totale=len(rows), copertura=len(g), astensioni=Counter(r["astensione"] for r in rows
                       if r["astensione"]), fisiche=sum(not r["riuso"] for r in g), rinvii=sum(bool(r["riuso"]) for r in g),
                       secondi=sum(r.get("secondi") or 0 for r in g), secondi_autonomi=sum(r["secondi_autonomi"] for r in g),
                       mediana=median(lung) if lung else None, **{n:sum(r.get(n,0) for r in rows) for n in
                       ("corretto","corretto_eos","immediato","entro_quattro","contenuto_breve","limite_raggiunto",
                        "ripetizioni","lunghezza","passi")})
