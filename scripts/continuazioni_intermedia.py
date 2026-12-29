"""Pannelli ciechi e voto separato per l'unica intermedia a 1024."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

import continuazioni_dati as B
from continuazioni_contratto import A,C,G,K,P,carica,esigi,leggi,leggi_json,scrivi,pixel
from limite_vl.generation import decode_until_eos

TESTI = ("sistema","quadratica","conteggio","urne")


def indicizza(rows,ids=None):
    idx = {r["id"]:r for r in rows}
    esigi(len(idx)==len(rows) and (ids is None or set(idx)==set(ids)), "ID mancanti o duplicati")
    return idx


def pannelli(b):
    esigi(P.sha256_file(b/"batteria.json")==A.SCI["batteria"],"batteria")
    coppie = leggi_json(b/"batteria.json")["diagnostica"]
    s = b/"sviluppo"
    vis = indicizza(leggi(s/"somma.jsonl"))
    figure = []
    for a,z in coppie:
        esigi(vis[a]["domanda"]==vis[z]["domanda"] and vis[a]["png"]!=vis[z]["png"],"coppia")
        figure.extend(dict(vis[i],condizione="somma",compito="algebra/figura") for i in (a,z))
    tutte = leggi(s/"testo.jsonl")+leggi(s/"supplemento.jsonl")
    indicizza(tutte)
    def ordine(r):
        return sha256(("360dec1|intermedia|"+r["id"]).encode()).hexdigest()
    testi = [dict(r,condizione="puro") for t in TESTI for r in
             sorted((r for r in tutte if r["compito"]=="testo/"+t),key=ordine)[:4]]
    esigi(len(coppie)==8 and len(figure)==len(testi)==16 and len(indicizza(figure+testi))==32 and
          all(set(r)=={"domanda","compito","id","png","condizione"} for r in figure+testi),"pannello")
    return coppie,figure+testi


def distrattori(vis,coppie,fam,vecchi):
    idx = indicizza(vis)
    f = {i:x["famiglia"] for x in fam for i in x["ids"]}
    usi = Counter()
    out = []
    for r in vecchi:
        i = r["id"]
        a = idx[i]
        q = a["senza_figura"]["somma"]
        esigi(q==r["domanda"] and q.splitlines(),"origine distrattore")
        def costo(v):
            return v["dimensioni"]!=a["dimensioni"],usi[v["id"]],A.seme3("donatore",i,v["id"])
        b = min((v for v in vis if f[i]!=f[v["id"]] and a["png"]!=v["png"] and
                 v["senza_figura"]["somma"].splitlines()[0]!=q.splitlines()[0]),key=costo)
        usi[b["id"]] += 1
        out.append(dict(id=i,domanda=q,png=b["png"],donatore=b["id"],storico=r["png"],
                        famiglia=f[i],altra=f[b["id"]],eccezione_dimensioni=a["dimensioni"]!=b["dimensioni"],
                        uso=usi[b["id"]]))
    indicizza(out,[i for g in coppie for i in g])
    return out


def richiesta(d,r,proc):
    im = carica(d,r)
    e = K.prompt_v2(proc,r["domanda"],r["compito"],im)
    pixel(e,im)
    esigi(not K.breve(r["compito"]) and (im is None)==(r["condizione"]=="puro") and
          (e.labels==-100).all(),"prefill o modalità")
    return e,dict(input=C.impronta(e.input_ids.tolist()),lunghezza=len(e),png=r["png"],
                  griglie=[list(x) for x in e.grids],banca=e.memory_start)


def congela(d,b,out,procs):
    coppie,rows = pannelli(b)
    ds = distrattori(leggi(d/"visibili.jsonl"),coppie,leggi(d/"famiglie.jsonl"),
                     leggi(b/"sviluppo/distrattore.jsonl"))
    scrivi(out/"distrattori.jsonl",ds)
    for r in rows:
        r["prompt"] = {via:richiesta(d,r,p)[1] for via,p in procs.items()}
        if not r["png"]:
            esigi(len({s["input"] for s in r["prompt"].values()})==1,"prompt puro")
    scrivi(out/"ingressi.jsonl",rows)
    P.write_new_json(out/"intermedia.json",dict(coppie=coppie,regole=A.SCI["intermedia"],
        parser=P.sha256_file(Path(__file__)),v2=P.sha256_file(Path(K.__file__)),massimo=3072,
        input=P.sha256_file(out/"ingressi.jsonl"),passo=1024,unita="entrambe le somme a EOS per voto"))
    # Si riscontra anche la separazione delle chiavi senza consegnarle al generatore.
    chiavi(d,b,rows)


def chiavi(d,b,rows):
    idx = indicizza(rows)
    ris = {}
    txt = leggi(b/"chiavi/testo.jsonl")+leggi(b/"chiavi/supplemento.jsonl")
    for i,r in indicizza(txt).items():
        if i in idx:
            esigi(all(r[k]==idx[i][k] for k in ("png","compito","domanda")) and idx[i]["condizione"]=="puro",
                  "chiave testuale")
            B.identita(r)
            ris["puro",i] = r
    spec = {h:(g["famiglia"],s) for g in leggi(d/"famiglie.jsonl")
            for h,s in zip(g["png"],g["specifiche"],strict=True)}
    for i,r in indicizza(leggi(b/"chiavi/algebra.jsonl")).items():
        if i not in idx:
            continue
        v = idx[i]
        fam,s = spec[v["png"]]
        ist = G.da_specifica(s)
        g = dict(specifiche=[s],famiglia=C.famiglia([ist]),png=[v["png"]])
        x = next(x for j in (0,1) for x in B.algebra(g,j,1)
                 if x["compito"]=="algebra/figura" and x["meta"]["op"]=="somma")
        esigi(v["condizione"]=="somma" and x["domanda"]==v["domanda"] and r["famiglia"]==fam and
              x["risposta"]==B.box(r["gold"]["somma"]) and G.premesse(ist)==r["fatti"],"chiave somma")
        ris["somma",i] = dict(x,id=i,famiglia=fam)
    esigi(set(ris)=={(r["condizione"],r["id"]) for r in rows},"copertura chiavi")
    return ris


def conclusione(s):
    """Grammatica finita. Nessun accesso al riferimento."""
    m = re.fullmatch(r"\s*(?:<think>((?:(?!</?think).)*)</think>\s*)?(.*)",s,re.S)
    esterno = m[2].strip()
    esigi(not re.search(r"<\s*/?\s*think|<\||�",esterno,re.I) and
          not re.search(r"<\s*/?\s*think",m[1] or "",re.I),"tag ambiguo o testo illeggibile")
    esigi(esterno.count("\\boxed")==1 and "\\fbox" not in esterno,"numero di conclusioni")
    prima,corpo = esterno.split("\\boxed")
    # Solo chiusura del delimitatore abbinato e punteggiatura dopo il risultato.
    prima = prima.rstrip()
    chiusura = ""
    for sx,dx in (("\\[","\\]"),("\\(","\\)"),("$$","$$"),("$","$")):
        if prima.endswith(sx):
            chiusura = dx
            prima = prima[:-len(sx)].rstrip()
            break
    num = r"[+-]?[0-9]{1,12}"
    q = re.fullmatch(r"\s*\{\s*("+num+r"(?:/[0-9]{1,12})?|[+-]?\\d?frac\{"+num+
                     r"\}\{[0-9]{1,12}\})\s*\}\s*"+re.escape(chiusura)+r"\s*[.!]?",corpo)
    esigi(q,"riquadro o coda non determinabile")
    esigi(not re.search(r"(?i)\b(?:answer|result|solution|sum|total|therefore|thus|hence|finally|conclude|equals)"
                        r"\b[^.!?\n]*\d|(?:^|[.!?\n])\s*[\$\\(\[]*[+-]?\d+\s*[\$\\)\]]*[.!?]?(?:\s|$)",
                        prima) and not re.search(r"(?:=|:)\s*[\$\\(\[]*[+-]?\d+[\$\\)\]]*\s*[.,]?\s*$",prima),
          "conclusione concorrente")
    return K.razionale(q[1]),m[1]


def voto(tok,tokens,stop,r):
    s,eos,n = decode_until_eos(tok,tokens)
    esigi(len(tokens)==n+int(eos) and stop==("eos" if eos else "limite"),"arresto incoerente")
    v = K.voto_v2(tok,tokens,r)
    v.update(matematico=False,leggibile=False,valore=None,motivo=None)
    try:
        x,rag = conclusione(s)
        v.update(leggibile=True,valore=str(x),matematico=eos and x==K.razionale(r["risposta"][7:-1]))
        if rag:
            # La diagnostica interna non cambia nessuno dei due voti.
            linee = rag.strip().splitlines()
            rif = r["reasoning_content"].splitlines()
            if r["compito"]=="algebra/figura" and linee:
                try:
                    v["fatti"] = K.confronto_breve("algebra/estrazione",linee[0],rif[0])
                except (ValueError,ZeroDivisionError):
                    v["fatti"] = None
            if linee==rif:
                v["passaggi"] = "verificati"
            elif len(linee)==len(rif) and all(re.sub(r"[+-]?\d+","#",a)==re.sub(r"[+-]?\d+","#",b)
                                              for a,b in zip(linee,rif)):
                v["passaggi"] = "discordanti dal calcolo verificato"
    except (ValueError,ZeroDivisionError) as e:
        v["motivo"] = str(e)
    v["solo_formato"] = v["matematico"] and not v["corretto"]
    return v
