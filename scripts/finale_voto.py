"""Criteri di sviluppo successivi al 33754. Lettura cieca, poi confronto con le chiavi."""
from collections import Counter
from fractions import Fraction as Q
import math
import re

import continuazioni_intermedia as I
from limite_vl import prevenzione as V, prevenzione_diagnosi as D
from limite_vl.recupero_c3 import esigi, impronta

VERSIONE = "esterno-passaggi-1"
EOS = 151643
N = r"[+-]?[0-9]{1,12}"
FRAZ = r"([+-]?)\\d?frac\s*\{\s*("+N+r")\s*\}\s*\{\s*("+N+r")\s*\}"
NUM = rf"(?:{FRAZ}|{N}(?:\s*/\s*{N})?)"
TAG = re.compile(r"<\s*/?\s*think|<\||�", re.I)


def numero(s):
    """Frazione semplice, fino a 12 cifre per intero. Mai formule o approssimazioni."""
    s = re.sub(r"\\(?:,|!|;|:|quad\b| )", " ", s.replace("−", "-")).strip()
    esigi(len(s) <= 128, "lunghezza razionale")
    m = re.fullmatch(FRAZ, s)
    if m:
        return (-1 if m[1] == "-" else 1)*Q(int(m[2]), int(m[3]))
    esigi(re.fullmatch(rf"{N}(?:\s*/\s*{N})?", s), "sintassi razionale")
    return Q(*map(int, s.split("/")))


def regioni(t):
    m = re.fullmatch(r"\s*<think>(.*?)</think>(.*)", t, re.S)
    dentro, fuori = m.groups() if m else ("", t)
    return dentro.strip(), fuori.strip(), bool(TAG.search(dentro) or TAG.search(fuori))


def riquadro(s):
    esigi(s.count("\\boxed") == 1 and not re.search(r"\\(?:fbox|framebox|bbox)", s),
          "nessun riquadro esterno" if "\\boxed" not in s else "più riquadri")
    a, b = s.split("\\boxed")
    b = b.lstrip()
    esigi(b.startswith("{"), "apertura assente")
    livello = 0
    for j, char in enumerate(b[:194]):
        livello += int(char == "{")-int(char == "}")
        esigi(0 <= livello <= 3, "profondità")
        if not livello:
            esigi(not b[j+1:].lstrip().startswith("}"), "chiusura in eccesso")
            return numero(b[1:j]), a, b[j+1:]
    raise ValueError("chiusura assente")


def coerenza(prima, dopo, q, domanda):
    # La sentinella conserva la posizione del box, anche dentro una frase.
    s = re.sub(r"\\[\[\]()!,:;]|\$|\*\*|\\(?:quad|qquad)\b", " ", prima+" @ "+dopo)
    s = re.sub(r"\s+", " ", s.replace("−", "-")).strip()
    indizi = [r"(?:final |correct |actual |true |revised )?(?:answer|result|conclusion|risultato|risposta)",
              r"(?:larger|greater|largest)(?: of the two)?(?: real)? root[s]?",
              r"(?:sum|product|total|probability|count)(?=\s*(?:is\b|equals\b|:|=))", r"there are(?=\s*[+\-\d\\])",
              r"correction|actually|instead|i meant|rather|rettifica|in fact|corrected answer"]
    if re.search(r"\bfind x\b", domanda, re.I):
        indizi.append(r"(?<![\d\w])x(?=\s*=)")
    lead = r"(?i)\b(?:"+"|".join(indizi)+r")\b\s*(?:(?:should be|must be|is|equals|=|:|,)\s*)?"
    vals, dubbio = [], False
    for m in re.finditer(lead, s):
        tail = s[m.end():]
        if tail.startswith("@") or re.match(r"P(?:\([^)]{1,100}\))?\s*=",tail):
            continue
        n = re.match(NUM+r"(?![\d/])", tail)
        if n and not re.match(r"\s*(?:[-+*=^/]|\\(?:cdot|times|div)|\.\d)", tail[n.end():]):
            try:
                vals.append(numero(n[0]))
            except (ValueError, ZeroDivisionError):
                dubbio = True
        elif re.search(r"(?:\bis|=|:|should be|correction|actually)\s*[, ]*$", m[0], re.I):
            if not re.match(r"\w+\s*=|(?:given|found|obtained|computed|calculated|as follows)\b", tail, re.I):
                dubbio = True
    post = s.split("@", 1)[1].strip(" .!,")
    # Dati dell'intervallo e unità possono seguire un box inserito nella frase.
    if post and not re.fullmatch(r"(?i)(?:integers?|numbers?|multiples?) (?:between|from) [^.!?]+", post):
        if not vals or re.search(r"(?i)\b(?:or|not|wrong|incorrect|maybe)\b", post):
            dubbio = True
    if re.search(r"(?i)(?:\bnot|\bor|[≠])\s*@|@\s*(?:or\b|≠)|(?:answer|result)\s*(?:is|=)\s*(?:not|either)\b", s):
        dubbio = True
    if any(v != q for v in vals):
        return "conflitto", vals
    return ("indeterminata" if dubbio else "ripetizione" if vals else "unica"), vals


def lettura(t, domanda):
    dentro, fuori, ambiguo = regioni(t)
    z = dict(interno=dentro, esterno=fuori, riquadro=None, conclusione="assente",
             motivo_esterno=None, prosa=[])
    try:
        esigi(not ambiguo, "tag ambiguo o illeggibile")
        q, a, b = riquadro(fuori)
        stato, vals = coerenza(a, b, q, domanda)
        z.update(riquadro=str(q), conclusione=stato, prosa=list(map(str, vals)))
        if stato in ("conflitto", "indeterminata"):
            z["motivo_esterno"] = stato
    except (ValueError, ZeroDivisionError) as err:
        z.update(motivo_esterno=str(err), conclusione="indeterminata" if ambiguo or "\\boxed" in fuori else "assente")
    return z


class Trascrizione:
    """Solo riscontro offline. Sul nodo si impone la decodifica autentica."""
    def __init__(self, g):
        self.g = g

    def decode(self, tokens, skip_special_tokens):
        ids = self.g["token_ids"]
        esigi(not skip_special_tokens and tokens == (ids[:-1] if ids[-1] == EOS else ids), "trascrizione")
        return self.g["testo"]


def osserva(tok, g, domanda, limite, breve=False):
    ids = g["token_ids"]
    esigi(0 < len(ids) <= limite and all(type(n) is int and n >= 0 for n in ids), "token")
    t, eos, n = I.decode_until_eos(tok, ids)
    esigi(g["testo"] == t and g["eos"] is eos and len(ids) == g["passi"] == n+int(eos)
          and n == g["token_generati"] and (eos or n == limite)
          and g["arresto"] == ("eos" if eos else "limite"), "arresto o decodifica")
    return dict(testo=t, eos=eos, passi=len(ids), arresto=g["arresto"],
                **({} if breve else lettura(t, domanda)))


def anonime(casi):
    return sorted([dict(domanda=d, testo=o["esterno"], motivo=o["motivo_esterno"])
                   for d, o in casi if o.get("motivo_esterno")], key=impronta)


def fatti(t):
    try:
        return V.estrai(t)
    except (ValueError, ZeroDivisionError):
        return None


def campi(x, y):
    if not x or not y:
        return {}
    return dict(coordinate=sorted(x.punti().values()) == sorted(y.punti().values()),
                ruoli=x.punti() == y.punti(), nomi=x.nome_parabola == y.nome_parabola,
                etichette=x.lettere == y.lettere)


def segno(x):
    return "esatto" if x else "errato"


def estrai_righe(t, pattern, scalare=False):
    valori = []
    for m in re.finditer(pattern, t, re.M | re.I):
        q = D.leggi(m[1], scalare)
        valori.append(q)
    return valori


def differenze(t, campo, i, stadi, legami, dati):
    # Controllo aritmetico intrinseco e controllo distinto rispetto ai punti.
    a = campo == "a"
    righe = [r for r in t.splitlines() if "minus" in r and re.search(rf"\b{campo} =", r)]
    nomi = [campo+"_differenze", campo+"_rapporto", campo]
    for k in nomi:
        stadi[k] = "non interpretabile" if righe else "assente"
    if len(righe) != 1:
        return
    schema = (r"([A-Z]) minus ([A-Z]): dx = # - \(#\) = #, dy = # - \(#\) = #, "+
              (r"dx\^2 = \(#\)\^2 = #, " if a else "")+campo+
              r" = \(#\)/\(#\), gcd = #, "+campo+r" = ("+N+r"(?:/\d{1,12})?)\.")
    m = re.fullmatch(schema.replace("#", "("+N+")"), righe[0])
    if not m:
        return
    x2,x1,dx,y2,y1,dy,*resto,u,v,g = map(int, m.groups()[2:-1])
    dati[campo+"_operandi"] = list(m.groups())
    diff = (dx,dy) == (x2-x1,y2-y1) and resto == ([dx,dx*dx] if a else [])
    rapporto = (u,v,g) == (dy,dx*dx if a else dx,math.gcd(u,v)) and v != 0
    legami[nomi[0]], legami[nomi[1]] = segno(diff), segno(rapporto)
    try:
        q = Q(m.groups()[-1])
    except ZeroDivisionError:
        stadi[campo] = "errato"
        return
    dati[campo] = str(q)
    legami[campo] = segno(v != 0 and q*v == u)
    if not i:
        return
    p, b = (i.V, i.P) if a else (i.A, i.B)
    if not a and x2 < x1:
        p, b = b, p
    stadi[nomi[0]] = segno(diff and (x1,y1) == p and (x2,y2) == b)
    vero = i.a if a else i.m
    stadi[nomi[1]] = segno(rapporto and u == v*vero)
    stadi[campo] = segno(q == vero)
    try:
        I.B.controlla_passaggio(righe[0], tuple(map(int,p)), tuple(map(int,b)), (m[2],m[1]), a)
        dati[campo+"_schema_v2"] = True
    except ValueError:
        dati[campo+"_schema_v2"] = False


def grafico(t, riferimento, op, box, premessa=None):
    """Una regione. Nessuna selezione tra equazioni concorrenti in base alla chiave."""
    s, c, valori = {}, {}, {}
    prima = t.strip().split("\n",1)[0]
    x = fatti(prima)
    i = fatti(riferimento)
    esigi(i is not None, "riferimento grafico")
    s["fatti"] = D.stato(bool(re.search("parabola with vertex|line through", t)), x, x == i)
    valori["campi"] = campi(x, i)
    for k in ("a","m"):
        differenze(t, k, i, s, c, valori)
    try:
        lette = D.funzioni(x or fatti(premessa or "")) if (x or premessa) else {}
    except (ValueError, ZeroDivisionError, AttributeError):
        lette = {}
    vere = D.funzioni(i)
    scritte = {}
    def verifica(k, lista, atteso, precedente=None, normalizza=False):
        v = lista[0] if len(lista) == 1 else None
        def eq(z):
            return (D.normalizza(v) is not None and D.normalizza(v) == D.normalizza(z)) if normalizza else v == z
        s[k] = D.stato(lista, v is not None, v is not None and eq(atteso))
        if v is not None:
            valori[k] = list(map(str,v)) if isinstance(v,tuple) else str(v)
            if precedente is not None:
                c[k] = segno(eq(precedente))
        return v
    for nome in ("f","g"):
        vv = estrai_righe(t, rf"(?:^|,\s*so\s+){nome}\(x\)\s*=\s*([^\n,]+)")
        p = verifica(nome, vv, vere[nome], lette.get(nome))
        if p:
            scritte[nome] = p
    verifica("espansione", estrai_righe(t,r"^Expanded parabola:\s*([^\n]+)"),
                   vere[i.nome_parabola], scritte.get(x.nome_parabola if x else i.nome_parabola))
    vero = i.differenza()
    da_fg = None
    if len(scritte) == 2:
        da_fg = tuple(u-v for u,v in zip(scritte["f"], scritte["g"]))
    sub = verifica("sottrazione", estrai_righe(t, r"^Subtracting the line:\s*([^\n]+)"), vero, da_fg, True)
    p = verifica("polinomio", estrai_righe(t, r"(?:gives\s+|^)([^=\n,]*x[^=\n,]*)\s*=\s*0(?:\s*[,.\n]|$)"),
                 vero, sub or da_fg, True)
    if p and da_fg:
        c["polinomio_dalle_funzioni"] = segno(D.normalizza(p) is not None and D.normalizza(p)==D.normalizza(da_fg))
    dd = estrai_righe(t,r"\bdiscriminant\s*=?\s*([^<>=,\n]+)",True)
    atteso = D.delta(vero)*(p[0]/vero[0])**2 if p and p[0] else D.delta(vero)
    verifica("discriminante", dd, atteso, D.delta(p) if p else None)
    if p:
        valori["delta_polinomio"] = str(D.delta(p))
    for k, en, j in (("somma","sum",1),("prodotto","product",2)):
        dato = (-1 if j == 1 else 1)*vero[j]/vero[0]
        implicato = (-1 if j == 1 else 1)*p[j]/p[0] if p and p[0] else None
        if implicato is not None:
            valori["implica_"+k] = str(implicato)
            s["implica_"+k] = segno(implicato == dato)
        righe = re.findall(rf"(?i)\b{en}\s*=\s*([^\n]+)", t)
        parti = [r.split("=") for r in righe]
        esp = verifica("viete_"+k, [D.leggi(r[0],True) for r in parti], dato, implicato)
        esposto = verifica("esposto_"+k, [D.leggi(r[1],True) if len(r)==2 else None for r in parti if len(r)>1],
                           dato, esp)
        if op == k and box is not None:
            verifica("conclusione", [Q(box)], dato, esposto if esposto is not None else esp)
            if implicato is not None:
                c["box_da_equazione"] = segno(Q(box)==implicato)
    return dict(stadi=s, coerenza=c, valori=valori)


def quadratica(t, domanda, box):
    m = re.search(r"x\^2 - (\d+)x \+ (\d+) = 0", domanda)
    esigi(m, "quadratica testuale")
    somma, prodotto = map(int,m.groups())
    rad = math.isqrt(somma**2-4*prodotto)
    esigi(rad**2 == somma**2-4*prodotto and (somma+rad)%2 == 0, "radici")
    s,c,dati = {},{},{}
    for k, op, atteso in (("somma",r"\+",somma),("prodotto",r"(?:\*|×|\\times|\\cdot)",prodotto)):
        matches = re.findall(rf"(?<![\d./])({N})\s*{op}\s*({N})\s*=\s*({N})(?![\d/])", t)
        # Solo la coppia di relazioni del formato testuale, non i conti nel discriminante.
        if not re.search(r"\(x\s*-\s*\d+\)\s*\(x\s*-\s*\d+\)|\b(?:sum|product)\b",t,re.I):
            matches = []
        if len(matches) == 1:
            a,b,z = map(int,matches[0])
            v = a+b if k=="somma" else a*b
            dati[k] = [a,b,z]
            c[k] = segno(v==z)
            s[k] = segno(v==atteso and z==atteso)
        else:
            s[k] = D.stato(matches,False,False)
    coppie = re.findall(r"\(x\s*-\s*(\d{1,12})\)\s*\(x\s*-\s*(\d{1,12})\)\s*=\s*0",t)
    radici = [re.findall(rf"x_\{{?{j}\}}?\s*=\s*[^,\n]*?=\s*({N})\s*(?=[.,\n]|$)",t) for j in (1,2)]
    if all(len(x)==1 for x in radici):
        coppie.append(tuple(x[0] for x in radici))
    if len(coppie)==1:
        a,b = map(int,coppie[0])
        dati["radici"] = [a,b]
        s.update(somma_radici=segno(a+b==somma), prodotto_radici=segno(a*b==prodotto))
        if box is not None:
            c["radice"] = segno(Q(box)==max(a,b))
    else:
        s["somma_radici"] = s["prodotto_radici"] = D.stato(coppie,False,False)
    s["radice"] = D.stato(box,box is not None,box==str((somma+rad)//2))
    return dict(stadi=s,coerenza=c,valori=dati)


def valuta(tok, g, o, r):
    breve = I.K.breve(r["compito"])
    if breve:
        v = I.K.voto_v2(tok,g["token_ids"],r)
        if r["compito"] == "algebra/estrazione":
            v["campi"] = campi(fatti(o["testo"]),fatti(r["risposta"]))
        return v
    v = I.voto(tok,g["token_ids"],g["arresto"],r)
    box = o["riquadro"]
    ok = box == str(I.K.razionale(r["risposta"][7:-1]))
    v.update({k:o[k] for k in ("riquadro","conclusione","motivo_esterno","prosa")})
    v.update(esterno=o["eos"] and ok, univoco=o["eos"] and ok and o["conclusione"] in ("unica","ripetizione"),
             visibile_limite=box is not None and not o["eos"], diagnosi={})
    for zona in ("interno","esterno"):
        if r.get("riferimento"):
            z = grafico(o[zona], r["riferimento"], r["op"], box, r.get("premessa"))
        elif r["compito"]=="testo/quadratica":
            z = quadratica(o[zona],r["domanda"],box)
        else:
            continue
        v["diagnosi"][zona] = z
    return v


def intermedia(d,b,ingressi,grezzi,storico,proc=None,out=None):
    """Solo rilettura di prodotti certificati. Nessun caricamento di modelli."""
    rows = I.leggi(ingressi/"ingressi.jsonl")
    coppie = I.leggi_json(ingressi/"intermedia.json")["coppie"]
    g = I.leggi(grezzi/"grezzi.jsonl")
    key = lambda a:(a["cella"],a["condizione"],a["id"])
    prima = I.leggi(storico/"esiti.jsonl")
    idx = {key(a):a for a in prima}
    ctx = I.fisiche(rows,sorted(set(a["cella"] for a in prima)))
    esigi(len(ctx)==len(idx)==len(prima)==len(g)==256 and set(map(key,g))==set(idx)==set(ctx), "copertura")
    letture = {}
    for a in g:
        y = a["g"]
        r = ctx[key(a)]
        if proc:
            import batteria_inferenza as F
            F.valida(proc,y,3072,a["prompt"]["lunghezza"])
        tok = proc.tokenizer if proc else Trascrizione(y)
        esigi(r["prompt"][a["cella"].split("-")[1]] == a["prompt"], "prompt intermedia")
        letture[key(a)] = osserva(tok,y,r["domanda"],3072)
    if out:
        I.scrivi(out/"dubbi-1024.jsonl",anonime((ctx[k]["domanda"],o) for k,o in letture.items()))
    keys = I.chiavi(d,b,rows)
    esiti, vecchi = [], []
    for a in g:
        n,c,i = k = key(a)
        y = a["g"]
        tok = proc.tokenizer if proc else Trascrizione(y)
        ref = keys[c,i]
        if c=="somma":
            ref = dict(ref,riferimento=ref["reasoning_content"].splitlines()[0],op="somma")
        v = valuta(tok,y,letture[k],ref)
        old = dict(cella=n,id=i,condizione=c,compito=ref["compito"],famiglia=ref.get("famiglia"),
                   gold=ref["risposta"],passi=y["passi"],secondi=y["tempo_s"],**I.voto(tok,y["token_ids"],y["arresto"],ref))
        esigi(old==idx[k],f"voti storici {k}")
        vecchi.append(old)
        esiti.append({**old,**v})
    esigi(I.confronti(vecchi,coppie,rows)==I.leggi(storico/"confronti.jsonl"),"coppie storiche")
    if out:
        I.scrivi(out/"esiti-1024.jsonl",esiti)
    testi = [e for e in esiti if e["condizione"]=="puro"]
    fig = [e for e in esiti if e["condizione"]=="somma"]
    giuste = [e for e in fig if e["corretto"]]
    diag = {key(e):e["diagnosi"]["interno"] for e in giuste}
    p = {k for k,z in diag.items() if z["stadi"]["polinomio"]=="errato"}
    delta = {k for k,z in diag.items() if z["coerenza"].get("discriminante")=="errato"}
    somme = [k for k,z in diag.items() if z["stadi"].get("implica_somma")!="esatto"]
    n = Counter(e["cella"] for e in testi if e["esterno"])
    ordine = [I.PURO]+[f"scienza-{v}-R{j}" for v in ("c3","memoria","diretto") for j in (1,2)]
    conti = [sum(e["passi"] for e in esiti),sum(e["eos"] for e in esiti),len(testi),
             sum(e["matematico"] for e in testi),sum(n.values()),
             sum(e["esterno"] and not e["matematico"] and not e["corretto"] for e in testi),
             *[n[k] for k in ordine],len(fig),len(giuste),len(delta),len(p),len(p&delta),len(p|delta),len(somme)]
    esigi(all(e["matematico"]==e["corretto"] for e in fig) and
          conti==[100515,250,112,60,98,38,16,12,14,15,14,15,12,144,107,70,14,12,72,0],
          f"riscontri {conti} somme {somme} esterni {[(key(e),e['riquadro']) for e in testi if not e['esterno']]}")
    return dict(criteri=VERSIONE,conti=conti,univoche=sum(e["univoco"] for e in testi),
                conclusioni=dict(Counter(e["conclusione"] for e in testi)),autentico=proc is not None)
