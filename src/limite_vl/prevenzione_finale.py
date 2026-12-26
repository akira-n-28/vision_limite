"""Protocollo finale C3. Il calendario si costruisce dai soli ingressi visibili."""
from collections import Counter, defaultdict

from . import prevenzione as A, prevenzione_traiettoria as Q
from .recupero_c3 import esigi, impronta, TIPI
from .recupero_valutazione import esiti_mm

TESTO = Q.TESTO
PANNELLI = ("finale", "trasferimento", "mm")
PRODUTTORI = dict(I="32191", S="33504", V="33503", T="33505", VT="33502")
BLOCCHI = ("rif", *PRODUTTORI)
DINAMICHE = ("estratta", "parziale")
LIMITI = Q.LIMITI | dict(coerente=3072, irrilevante=3072, invarianza=3072, mm=32)
QUOTE = {
    "finale": dict.fromkeys(Q.BREVI, 128) | dict.fromkeys(Q.SOLUZIONI, 64)
              | dict(coerente=16, irrilevante=16, invarianza=32),
    "trasferimento": {TESTO: 32, "bianco": 32},
    "mm": {"mm": 128},
}


def ingressi(visibili):
    esigi(set(visibili) == set(PANNELLI), "pannelli")
    rows = {}
    for p in PANNELLI:
        for r in visibili[p]:
            i = r["id"]
            esigi(i not in rows, "ID duplicato")
            if p == "finale":
                esigi(impronta([A.SEME, r["png"]])[:24] == i, "identità grafico")
                casi = r["casi"]
                esigi(set(Q.BREVI) <= casi.keys() and casi["estrazione"] == A.LETTURA, "letture")
                if "integrata" in casi:
                    Q.dipendenze(casi)
                    esigi(("coerente" in casi) == ("irrilevante" in casi)
                          and all(casi[c] == casi[TESTO] for c in ("coerente", "irrilevante") if c in casi),
                          "testo di contesto")
                    if "invarianza" in casi:
                        esigi(casi["invarianza"] == A.G.domanda(None, "prodotto")
                              and casi["integrata"] == A.G.domanda(None, "somma"), "domanda invariante")
                else:
                    esigi(set(casi) == set(Q.BREVI), "lunga inattesa")
            elif p == "trasferimento":
                esigi(i == impronta([A.SEME, r["testo"]])[:24], "identità testo")
                casi = {TESTO: r["testo"], "bianco": r["testo"]}
            else:
                casi = {"mm": r["domanda"]}
            rows[i] = dict(r, pannello=p, casi=casi)
        esigi(Counter(c for r in rows.values() if r["pannello"] == p for c in r["casi"]) == QUOTE[p], p)
    esigi(len(rows) == 288, "ID")
    return rows


def immagine(r, c):
    if c == TESTO or c in DINAMICHE:
        return None
    if c in ("bianco", "irrilevante"):
        return r[c]
    return r["immagine"] if c == "mm" else "png/" + r["png"] + ".png"


def programma(rows):
    # Le 96 generazioni fisiche comuni occupano le 96 celle di S.
    piano = []
    ordine = sorted(rows.values(), key=lambda r: impronta([A.SEME, r["id"]]))
    for blocco in BLOCCHI:
        v = "S" if blocco == "rif" else blocco
        for r in ordine:
            for c, limite in LIMITI.items():
                if c not in r["casi"] or (v == "I" and c not in (*Q.BREVI, "bianco")):
                    continue
                if v == "S" and (c == TESTO) != (blocco == "rif"):
                    continue
                img = immagine(r, c)
                fonte = r["casi"][c]["da"] if c in DINAMICHE else None
                piano.append(dict(pannello=r["pannello"], blocco=blocco, braccio=v, passo=0 if v == "I" else 8192,
                                  modello=v if img else TESTO, id=r["id"], png=r.get("png"), immagine=img,
                                  condizione=c, limite=limite, da=fonte, caso=impronta(r["casi"][c])))
    esigi(Counter(a["blocco"] for a in piano) == dict(rif=96, I=352, S=736, V=832, T=832, VT=832)
          and sum(a["limite"] for a in piano if a["condizione"] != TESTO or a["blocco"] == "rif") == 5054464,
          "dimensionamento")
    return piano


def copertura(attese, records):
    esigi(len(records) == len(attese) and all(a == r["richiesta"] for a, r in zip(attese, records, strict=True)),
          "copertura del piano")


def verifica_chiavi(rows, chiavi, istanze, immagini):
    """Solo in correzione. Ricrea ciascuna coppia dalla specifica riservata alla correzione."""
    k = {x["id"]: x for p in PANNELLI for x in chiavi[p]}
    esigi(k.keys() == rows.keys() and sum(map(len, chiavi.values())) == len(rows), "ID chiavi")
    for p in PANNELLI:
        esigi(all(rows[x["id"]]["pannello"] == p for x in chiavi[p]), "pannello chiave")
    fam = defaultdict(list)
    for x in istanze:
        if x["split"] == "finale":
            fam[x["famiglia"]].append(x)
    esigi(len(fam) == 64, "famiglie")
    membri = []
    for gruppo in fam.values():
        a, b = sorted(gruppo, key=lambda x: x["membro"])
        esigi((a["membro"], b["membro"]) == (0, 1) and a["tipo"] == b["tipo"] in TIPI
              and a["indice"] == b["indice"], "membri")
        for r, x in A.pannello([a, b]):
            i = r["id"]
            esigi(k[i] == x and all(rows[i][n] == v for n, v in r.items()), "chiave o ingresso scambiato")
            membri.append(i)
    esigi(len(set(membri)) == 128 and Counter(x["tipo"] for x in chiavi["finale"]) ==
          {"pendenza": 64, "apertura": 64}, "popolazione")
    for c, n in [("integrata", 32), ("coerente", 8)]:
        esigi(Counter(k[i]["tipo"] for i in membri if c in rows[i]["casi"]) == dict.fromkeys(TIPI, n), c)
    for j in range(8):
        for tipo, q, gold in A.procedure(j):
            i = impronta([A.SEME, q])[:24]
            lato = 512 + 32*(j % 4)
            esigi(k[i] == dict(id=i, tipo=tipo, gold=gold, trattenuto=tipo == "combinatoria")
                  and rows[i]["bianco"] == f"bianco/{lato}x{lato}.png", "chiave trasferimento")
    for x in chiavi["mm"]:
        r = rows[x["id"]]
        esigi(all(r[n] == x[n] for n in ("domanda", "immagine"))
              and x["sha256"] == immagini[r["immagine"]]["sha256"], "chiave mm")
    esigi(Counter(x["famiglia"] for x in chiavi["mm"]) == dict(formule=44, grafici=42, pagine=42)
          and len({(x["famiglia"], x["coppia"]) for x in chiavi["mm"]}) == 64, "famiglie mm")
    return k


def correggi_singola(r, k):
    a = r["richiesta"]
    if a["pannello"] == "trasferimento":
        # Stesso correttore razionale scalare di prevenzione_esito.giudica.
        x = Q.correggi(r, dict(k, operazione="somma", famiglia=None, membro=None))
        return dict(x, operazione="scalare", trattenuto=k["trattenuto"])
    esigi(a["pannello"] == "finale", "algebra")
    if a["condizione"] == "invarianza":
        esigi(k["tipo"] == "pendenza" and k["operazione"] == "somma", "coppia invariante")
        k = dict(k, gold=k["prodotto"], operazione="prodotto")
    return Q.correggi(r, k)


def correggi(records, chiavi, k):
    rapporti = {}
    mm = {}
    for v in A.VARIANTI:
        pred = [dict(r["g"], id=r["richiesta"]["id"]) for r in records
                if r["richiesta"]["braccio"] == v and r["richiesta"]["pannello"] == "mm"]
        rep = rapporti[v] = esiti_mm(chiavi["mm"], pred)
        esigi(rep["chiave"] == dict(righe=128, coppie=64), "sviluppo mm")
        mm[v] = {x["id"]: x for x in rep["per_id"]}
    voti = []
    for r in records:
        a = r["richiesta"]
        i = a["id"]
        if a["pannello"] == "mm":
            m = mm[a["braccio"]][i]
            ok = m["esito"] == "corretto"
            x = dict(a, **Q.arresto(r), tipo=m["famiglia"], famiglia=m["coppia"], membro=m["variante"],
                     compito=m["compito"], corretto=ok, corretto_eos=ok and r["g"]["eos"], esito=m["esito"],
                     valore=m["letta"], motivo=m["motivo"], gold=k[i]["risposta"], riuso=None, astensione=None)
        else:
            x = correggi_singola(r, k[i])
        x.update(secondi_autonomi=r["g"]["tempo_s"] if r["g"] else 0, job=r["job"])
        voti.append(x)
    return voti, rapporti
