"""Diagnosi a pesi fissi. Selezione, disegno appaiato e confine della sonda."""
from collections import defaultdict
from itertools import product
from fractions import Fraction

from . import prevenzione as A, recupero_c3 as C
from .recupero_c3 import G, esigi, impronta

INDICI = dict(pendenza=[0,1,2,4,5,6,8,10,12,13,14,15,17,23,24,25,26,27,29,31],
              apertura=[0,1,2,8,10,11,14,17,20,22,23,24,26,28])
LUNGHE = {"pendenza-01", "pendenza-05", "apertura-00", "apertura-24"}
BLOCCHI = ("rif", "I", "S", "V", "T", "VT")
COMPITI = ("lettura", "algebra")
STANDARD = {"512": [512,512], "640": [640,640], "verticale": [512,640], "orizzontale": [640,512]}
QUADRATI = ("512", "640")


def pannello(storico, esclusi):
    gruppi = defaultdict(list)
    for r in storico:
        if r["split"] == "fig":
            gruppi[r["tipo"], r["indice"]].append(r)
    esigi(set(gruppi) == set(product(INDICI, range(32))), "64 famiglie fig")
    usati = set()
    for r in esclusi:
        i = G.da_specifica(r["specifica"])
        esigi(r["geometria"] == G.digest_geometria(i) and r["problema"] == G.digest_problema(i), "metadati")
        usati.update(C.indici(i) | {"f/"+r["famiglia"], "png/"+r["png"]})
    chiavi, visibili, selezione = {}, {}, []
    for tipo in INDICI:
        scelti = []
        for j in range(32):
            nome = f"{tipo}-{j:02}"
            rr = sorted(gruppi[tipo,j], key=lambda r: r["membro"])
            ist = C.verifica_famiglia(rr, usati)
            fam = rr[0]["famiglia"]
            esigi("f/"+fam not in usati, "famiglia già vista")
            usati.add("f/"+fam)
            dati = list(A.pannello(rr))
            op = C.TIPI[tipo]
            y, gold = [[k[c] for _,k in dati] for c in ("ordinata", "gold")]
            a, b = gold
            criteri = dict(segno_y=(y[0][0] == "-") == (y[1][0] == "-"),
                           segno=(a[0] == "-") == (b[0] == "-"),
                           interi=all(Fraction(v).denominator == 1 for v in gold),
                           distinti=a != b, senza_prefisso=not (a.startswith(b) or b.startswith(a)))
            selezione.append(dict(nome=nome, famiglia=fam, **criteri, inclusa=all(criteri.values())))
            if not all(criteri.values()):
                continue
            scelti.append(j)
            dims = dati[0][0]["dimensioni"]
            valori = dict(lettura=y, algebra=gold)
            chiavi[nome] = dict(famiglia=fam, tipo=tipo, indice=j, operazione=op, valori=valori,
                                cifre={k:[len(v.lstrip("-")) for v in vv] for k,vv in valori.items()})
            testi = {}
            for m, i, (x,k) in zip("AB", ist, dati, strict=True):
                esigi(A.risolvi(i)[op] == k["gold"] and dims == x["dimensioni"], "soluzione o griglia")
                for q, domanda in zip(COMPITI, [x["casi"]["ordinata"], G.domanda(i, op)], strict=True):
                    prompt, sol = A.ingresso(k["fatti"], domanda)
                    fatti, richiesta = prompt.split("\n")
                    canonica = A.estrai(fatti)
                    coord = {canonica.lettera(r):tuple(xy) for r,xy in canonica.punti().items()}
                    esigi(richiesta == domanda and sol[op] == k["gold"] and
                          coord == {i.lettera(r):tuple(xy) for r,xy in i.punti().items()}, "testo")
                    testi[q+m] = prompt
            for q in COMPITI:
                diff = [(x,z) for x,z in zip(testi[q+"A"], testi[q+"B"], strict=True) if x != z]
                esigi(diff == [(y[0][-1], y[1][-1])], "cifra")
            visibili[nome] = dict(dimensioni=dims, png=[r["png"] for r in rr], testi=testi)
        esigi(scelti == INDICI[tipo], f"selezione {tipo} {scelti}")
    esigi({n for n,x in visibili.items() if x["dimensioni"] in STANDARD.values()} ==
          {"pendenza-13","apertura-20"}, "coincidenze")
    return visibili, chiavi, selezione


def contesti(v):
    if v == "rif":
        return [("testo","puro")]
    celle = [("000", c) for c in STANDARD] if v == "I" else []
    return celle + [("001", c) for c in QUADRATI] + [("completo", c) for c in (*STANDARD,"nativo","A","B")]


def immagine(x, c):
    if c == "puro":
        return None
    if c in ("A","B"):
        return "png/"+x["png"]["AB".index(c)]+".png"
    w,h = x["dimensioni"] if c == "nativo" else STANDARD[c]
    return f"bianco/{w}x{h}.png"


def matrice(visibili):
    rows = []
    for v in BLOCCHI:
        for nome,x in visibili.items():
            for q,(assetto,c),m in product(COMPITI, contesti(v), "AB"):
                lungo = nome in LUNGHE and q == "algebra" and (
                    v == "rif" or (c in QUADRATI and assetto in ("000","completo")))
                rows.append(dict(blocco=v, nome=nome, compito=q, membro=m, assetto=assetto, contesto=c,
                                 immagine=immagine(x,c), limite=3072 if lungo else 8))
    copertura(rows)
    return rows


def copertura(rows):
    """Enumerazione indipendente del prodotto, incluse le 104 richieste lunghe."""
    base = {("rif","testo","puro")}
    quad = set(product(BLOCCHI[1:], ["completo"], ["512","640"])) | {("I","000","512"), ("I","000","640")}
    extra = set(product(BLOCCHI[1:], ["001"], ["512","640"]))
    extra.update(product(BLOCCHI[1:], ["completo"], ["verticale","orizzontale","nativo","A","B"]))
    extra.update([("I","000","verticale"),("I","000","orizzontale")])
    nomi = {f"{t}-{j:02}" for t in INDICI for j in INDICI[t]}
    attese = {(n,q,m,v,s,c): 3072 if q=="algebra" and n in LUNGHE and (v,s,c) in base|quad else 8
              for n,q,m,(v,s,c) in product(nomi, COMPITI, "AB", base|quad|extra)}
    eff = {tuple(r[k] for k in ("nome","compito","membro","blocco","assetto","contesto")):r["limite"]
           for r in rows}
    esigi(len(rows) == len(eff) == 6800 and eff == attese and list(eff.values()).count(3072) == 104, "copertura")


def contrasto(tok, ingressi, q, valori):
    """Un'unica posizione del prompt e massimo prefisso comune delle risposte, orientati A,B."""
    a,b = ingressi

    def dec(ids):
        return tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def enc(text):
        return tok(text, add_special_tokens=False)["input_ids"]

    forme = [v if q == "lettura" else "\\boxed{"+v+"}" for v in valori]
    candidati = list(map(enc, forme))
    res = dict(candidati=candidati, allineata=False)

    def manca(motivo):
        return dict(res, motivo=motivo)

    for x in ingressi:
        ids = x["ids"]
        esigi(x["testo"] in dec(ids), "prompt decodificato")
        for f,t in zip(forme, candidati, strict=True):
            esigi(dec(t) == f, "continuazione")
            if enc(dec(ids)+f) != ids+t:
                return manca("confine prompt")
    if len(a["ids"]) != len(b["ids"]):
        return manca("lunghezze diverse")
    esigi(a["maschera"] == b["maschera"] and a["posizioni"] == b["posizioni"], "maschere e posizioni")
    diff = [j for j,(u,v) in enumerate(zip(a["ids"],b["ids"],strict=True)) if u != v]
    if len(diff) != 1 or any(not dec([x["ids"][diff[0]]]).isdigit() for x in ingressi):
        return manca("posizione non isolata")
    esigi(all(a[k] == b[k] for k in a if k not in ("ids","testo","tensori")), "immagine a testo variabile")
    esigi(all(a["tensori"][k] == b["tensori"][k] for k in a["tensori"] if k != "input_ids"), "tensori")
    j = next((i for i,(u,v) in enumerate(zip(*candidati)) if u != v), None)
    if j is None:
        return manca("prefisso token")
    storia, token = candidati[0][:j], [t[j] for t in candidati]
    if any(not dec([i]).isdigit() or i == 151643 for i in token):
        return manca("token non numerico")
    return dict(res, allineata=True, posizione=diff[0], storia=storia, prefisso=dec(storia),
                cifre=sum(c.isdigit() for c in dec(storia)), token=token, shift=len(a["ids"])+j-1)


def identita(r, ingresso, ck, template, sonda):
    """Impronta del contratto fisico, senza il nome logico del bianco."""
    return impronta([r["blocco"], r["assetto"], ingresso, ck, template, r["limite"], sonda])


def rinvio(r, ref):
    esigi(r["contesto"] == "nativo" and ref["contesto"] in STANDARD and ref["riuso"] is None
          and r["assetto"] == "completo" and r["immagine"] == ref["immagine"]
          and all(r[k] == ref[k] for k in ("blocco","nome","membro","compito","assetto","limite",
                                            "ingresso","identita")), "riuso incompatibile")
    return ref["ordine"]
