"""Calendario chiuso e correzione della sola traiettoria C3. Nessun accesso ai file."""
from collections import Counter, defaultdict

from . import prevenzione as A
from .recupero_c3 import esigi, impronta

TAPPE = (64, 256, 512, 1024, 2048, 4096, 8192)
LUNGHE = (0, 1024, 4096, 8192)
TESTO = "Violetto_testo"
BREVI = ("ordinata", "estrazione")
SOLUZIONI = ("integrata", TESTO, "bianco", "estratta", "parziale")
VISIVE = (*BREVI, "integrata", "bianco")
LIMITI = dict(ordinata=64, estrazione=128, **dict.fromkeys(SOLUZIONI, 3072))


def dipendenze(casi):
    esigi(casi["bianco"] == casi[TESTO] and casi["parziale"]["premesse"].count("?") == 1
          and casi["parziale"]["domanda"] == casi["estratta"]["domanda"] == casi["integrata"]
          and casi["estratta"]["da"] == "estrazione" and casi["parziale"]["da"] == "ordinata",
          "dipendenze")


def programma(ingressi):
    esigi(len(ingressi) == len({r["id"] for r in ingressi}) == len({r["png"] for r in ingressi}) == 16,
          "16 ingressi distinti")
    for r in ingressi:
        casi = r["casi"]
        esigi(casi["estrazione"] == A.LETTURA and set(casi) in (set(BREVI), set(LIMITI)), "casi")
        if "integrata" in casi:
            dipendenze(casi)
    piano = [dict(braccio=v, passo=p, id=r["id"], png=r["png"], condizione=c, limite=LIMITI[c])
             for v in ("I", *A.VARIANTI) for p in ((0,) if v == "I" else TAPPE) for r in ingressi
             for c in (*BREVI, *SOLUZIONI) if c in r["casi"] and (c in BREVI or p in LUNGHE)]
    esigi(Counter(x["condizione"] for x in piano) ==
          dict.fromkeys(BREVI, 464) | dict.fromkeys(SOLUZIONI, 52), "copertura")
    return piano


def copertura(attesi, righe, checkpoint):
    esigi(len(attesi) == len(righe) > 0, "numero richieste")
    for a, r in zip(attesi, righe, strict=True):
        esigi(a == r["richiesta"] and r["checkpoint"] == checkpoint, "chiave o checkpoint scambiato")


def prepara(r, condizione, precedenti):
    """I soli dati dinamici provengono dai due record dello stesso PNG appena prodotti."""
    caso = r["casi"][condizione]
    if isinstance(caso, str):
        return dict(prompt=caso)
    fonte = precedenti[caso["da"]]
    esigi(fonte["richiesta"]["id"] == r["id"] and fonte["richiesta"]["png"] == r["png"]
          and fonte["richiesta"]["condizione"] == caso["da"], "lettura estranea")
    letta = fonte["g"]["testo"]
    try:
        if condizione == "parziale":
            testo, sol = A.completa(caso["premesse"], letta, caso["domanda"])
        else:
            testo, sol = A.ingresso(letta, caso["domanda"])
        # La tupla dei cinque coefficienti viene scritta come array JSON.
        # Mantieni la stessa rappresentazione anche nel confronto dopo la rilettura.
        return dict(prompt=testo, soluzione=dict(sol, curve=list(sol["curve"])), fonte=impronta(fonte))
    except (ValueError, ZeroDivisionError) as err:
        return dict(astensione=str(err), fonte=impronta(fonte))


def riutilizza(richiesta, ingresso, originale, job):
    esigi(richiesta["condizione"] == TESTO and richiesta["passo"] in LUNGHE[1:]
          and originale["richiesta"] == dict(richiesta, braccio="I", passo=0)
          and ingresso == originale["ingresso"] and not originale["riuso"] and originale["g"],
          "riuso non identico")
    return dict(job=job, id=richiesta["id"], condizione=TESTO, originale=impronta(originale))


def estrazione(testo, k):
    esito = dict(grammatica=False, lettere=None, nomi=None, punti=None, fedele=False, equivalente=None)
    try:
        i = A.estrai(testo)
    except (ValueError, ZeroDivisionError):
        pass
    else:
        v = A.estrai(k["fatti"])
        esito.update(grammatica=True, lettere=i.lettere == v.lettere, nomi=i.nome_parabola == v.nome_parabola,
                     punti=i.punti() == v.punti(), fedele=i == v)
    v = A.valuta(testo, k["operazione"], k["fatti"])
    return esito | {n: v[n] for n in ("sufficiente", "implicata", "simbolico", "astensione")} | {
        "equivalente": v.get("equivalente")}


def arresto(r):
    g = r["g"]
    return dict(eos=g["eos"], limite_raggiunto=not g["eos"], immediato=g["eos"] and g["passi"] == 1,
                entro_quattro=g["eos"] and g["passi"] <= 4, contenuto_breve=g["eos"] and g["token_generati"] <= 4,
                ripetizioni=r["ripetizioni_8grammi"], lunghezza=g["token_generati"], passi=g["passi"],
                p_eos=g["p_eos"], rango_eos=g["rango_eos"], secondi=None if r["riuso"] else g["tempo_s"])


def correggi(r, k):
    a, g = r["richiesta"], r["g"]
    c = a["condizione"]
    esigi(a["id"] == k["id"], "chiave")
    base = dict(**a, **{n: k[n] for n in ("tipo", "famiglia", "membro", "operazione")},
                riuso=r["riuso"], astensione=r["ingresso"].get("astensione"))
    if g is None:
        esigi(c in ("estratta", "parziale") and base["astensione"], "assenza ingiustificata")
        return dict(**base, corretto=False, corretto_eos=False, gold=k["gold"], valore=None)
    base.update(arresto(r))
    if c == "estrazione":
        x = estrazione(g["testo"], k)
        base.update(estrazione=x, corretto=x["fedele"])
    else:
        gold = k["ordinata" if c == "ordinata" else "gold"]
        voto = A.correttore.valuta(k["operazione"], g["testo"], gold)
        base.update(corretto=voto["esito"] == "corretto", valore=voto["valore"], gold=gold,
                    esito=voto["esito"], motivo=voto["motivo"])
        if c in ("estratta", "parziale"):
            implicata = r["ingresso"]["soluzione"][k["operazione"]]
            base.update(implicata=implicata, coerente=voto["valore"] == implicata, simbolico=implicata == gold)
    return dict(**base, corretto_eos=base["corretto"] and g["eos"])


def sintesi(righe):
    casi = defaultdict(dict)
    coppie = defaultdict(list)
    for r in righe:
        c = r["condizione"]
        esigi(r["id"] not in casi[c], "duplicato")
        casi[c][r["id"]] = r
        if c == "ordinata":
            coppie[r["famiglia"]].append(r["corretto"])
    esigi(all(len(x) == 2 for x in coppie.values()), "coppia")
    out = dict(coppie=len(coppie), entrambe=sum(map(all, coppie.values())))
    for c, m in casi.items():
        out[c] = dict(totale=len(m), astensioni=sum(bool(r["astensione"]) for r in m.values()),
                      **{n: sum(bool(r.get(n)) for r in m.values()) for n in
                         ("corretto", "corretto_eos", "immediato", "entro_quattro", "contenuto_breve", "limite_raggiunto")})
    if TESTO in casi:
        rif = {i for i, r in casi[TESTO].items() if r["corretto"]}
        comuni = sum(casi["bianco"][i]["corretto"] for i in rif)
        out.update(comuni=comuni, riferimento=len(rif), mantenuti=comuni / len(rif) if rif else None)
    return out
