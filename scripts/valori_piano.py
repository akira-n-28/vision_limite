"""Sottoinsieme chiuso del 33537. Solo le fasi CPU aprono chiavi e risposte."""
from collections import Counter
import json

import sensibilita_piano as D
from sensibilita_piano import B, F, G, I, OUT, P, S, T, esigi, impronta

SHA = "d6beb61f2ff98cbbd1aa046d1a58ff61d6bddab0"
INDICI = {"33537": "d48623cb53e044f0685cd205f7f76bdbbded75eb170b0cb7151a925c3bd3a63e",
          "33544": "7cd45a2ab64370080f4fefd861ba0029065dd0d059795fdad9d0555d1dc7daa9"}
JOBS = dict(rif="33538", I="33539", T="33542", VT="33543")
ORDINI = {"pendenza-01": (214,226,4420,5644), "pendenza-05": (370,382,4528,5752),
          "apertura-00": (1202,1214,5104,6328), "apertura-24": (1774,1786,5500,6724)}
REPLICHE = (214,373,1214,1789)
CAMPI = "ordine blocco nome compito membro assetto contesto immagine ingresso".split()


def seleziona(piano, vis):
    esigi(set(ORDINI) == S.LUNGHE, "famiglie")
    scelti = []
    for j,a in enumerate(piano):
        v,n,c,s = (a[k] for k in ("blocco","nome","contesto","assetto"))
        if n not in ORDINI or a["compito"] != "algebra" or v not in JOBS:
            continue
        if not ((v == "rif" and (s,c) == ("testo","puro")) or
                (v == "I" and s in ("000","completo") and c in S.QUADRATI) or
                (v in ("T","VT") and s == "completo" and c in ("A","B"))):
            continue
        esigi(j == a["ordine"] and a["riuso"] is None and a["limite"] == (8 if v in ("T","VT") else 3072)
              and a["immagine"] == S.immagine(vis[n],c), "ordine o PNG")
        scelti.append(a)
    for n,basi in ORDINI.items():
        attesi = [(v,s,c,m,i+2*l+k)
                  for i,(v,s) in zip(basi,[("I","000"),("I","completo"),("T","completo"),("VT","completo")])
                  for l,c in enumerate(S.QUADRATI if v=="I" else "AB") for k,m in enumerate("AB")]
        r = [a for a in scelti if a["nome"] == n]
        esigi([(a["blocco"],a["assetto"],a["contesto"],a["membro"],a["ordine"]) for a in r[2:]] == attesi
              and [(a["blocco"],a["membro"]) for a in r[:2]] == [("rif","A"),("rif","B")], "membro o ordine")
    return scelti


def storico(out=OUT):
    def indice(job, sha):
        i = json.loads(B.verificati(out/job/"indice.json",sha))
        esigi(i["job"] == job and i["codice"]["commit"] == SHA and i["protocollo"] == F.U.CRITERI, job)
        return i

    def dati(idx, nome):
        raw = B.verificati(out/idx["job"]/nome,idx["file"][nome])
        return [json.loads(l) for l in raw.splitlines()] if nome.endswith(".jsonl") else json.loads(raw)

    pre,cpu = [indice(j,h) for j,h in INDICI.items()]
    piano,rr = dati(pre,"piano.jsonl"),dati(cpu,"record.jsonl")
    esigi(pre["template"] == F.TEMPLATE and pre["matrice"] == D.MATRICE and impronta(pre["pesi"]) == D.PESI
          and cpu["pre"] == "33537" and pre["piano"] == impronta(piano) and cpu["digest"] == impronta(rr)
          and [r["richiesta"] for r in rr] == piano, "registro CPU")
    S.copertura(piano)
    vis,k,info,xx = [dati(pre,n+".json") for n in ("visibili","chiavi","immagini","ingressi")]
    scelti = seleziona(piano,vis)
    origini = {}
    for v,j in JOBS.items():
        src = cpu["fonti"][v]
        idx = indice(j,src["indice"])
        avvio = dati(idx,"avvio.json")
        blocco = [r for r in rr if r["richiesta"]["blocco"] == v]
        esigi(j == src["job"] and idx["blocco"] == v and idx["pre"] == "33537"
              and idx["digest"] == src["digest"] == impronta(blocco)
              and avvio["sha"] == SHA and avvio["indice"] == INDICI["33537"]
              and avvio["prima"] == idx["dopo"] and avvio["checkpoint"] == pre["pesi"][v], "produttore")
        origini[v] = dict(src, pesi=idx["dopo"])
        for l,r in enumerate(blocco):
            if r["richiesta"] in scelti:
                esigi(r["job"] == j and f"record/{l:04}-{impronta(r)}.json" in idx["file"], "record produttore")
    vis = {n:dict(vis[n],testi={q:t for q,t in vis[n]["testi"].items() if q.startswith("algebra")})
           for n in ORDINI}
    info = {a["immagine"]:info[a["immagine"]] for a in scelti if a["immagine"]}
    for c in S.QUADRATI:
        nome = S.immagine({},c)
        esigi(info[nome]["sha256"] == pre["file"][nome], "bianco")
    xx = {a["ingresso"]:xx[a["ingresso"]] for a in scelti}
    fonti = dict(sha=SHA, indici=INDICI, produttori=origini, piano=pre["piano"], digest=cpu["digest"],
                 file_piano=pre["file"]["piano.jsonl"], file_record=cpu["file"]["record.jsonl"],
                 istanze=pre["sorgenti"]["33400/istanze.jsonl"])
    return (scelti, vis, info, xx, {n:k[n] for n in ORDINI}, [rr[a["ordine"]] for a in scelti],
            {v:pre["pesi"][v] for v in JOBS}, fonti)


def immagini(info):
    png = {}
    for nome,d in info.items():
        base = D.BASE if nome.startswith("png/") else OUT/"33537"
        raw = png[nome] = B.verificati(base/nome,d["sha256"])
        esigi(I.immagine(nome,raw) == d, "PNG")
    return png


def controlla_ingressi(scelti, vis, xx, tok=None):
    tab = {}
    for a in scelti:
        n,c,m = (a[k] for k in ("nome","contesto","membro"))
        x = xx[a["ingresso"]]
        esigi(impronta(x) == a["ingresso"] and x["immagine"] == a["immagine"] == S.immagine(vis[n],c)
              and x["testo"] == vis[n]["testi"]["algebra"+m] and tab.setdefault((n,c,m),x) == x, "ingresso")
        if c in S.QUADRATI:
            esigi(x["token_visivi"] == {"512":256,"640":400}[c], "patch")
    for n in ORDINI:
        for c in ("puro",*S.QUADRATI,"A","B"):
            a,b = [tab[n,c,m] for m in "AB"]
            def uguali(x):
                return {k:d for k,d in x["tensori"].items() if k != "input_ids"}
            def diff(l,r):
                return [(i,j) for i,j in zip(l,r,strict=True) if i != j]
            z = diff(a["ids"],b["ids"])
            t = diff(a["testo"],b["testo"])
            esigi(len(z) == len(t) == 1 and uguali(a) == uguali(b) and a["sha256"] == b["sha256"]
                  and a["posizioni"] == b["posizioni"], "contrasto testo")
            if tok:
                esigi(tuple(tok.decode([i]) for i in z[0]) == t[0] and all(x["testo"] in tok.decode(x["ids"])
                      for x in (a,b)), "cifra")
        for m in "AB":
            a,b = [tab[n,c,m] for c in "AB"]
            esigi(a["ids"] == b["ids"] and a["dimensioni"] == b["dimensioni"] == vis[n]["dimensioni"]
                  and a["pixel"] != b["pixel"] and a["sha256"] != b["sha256"]
                  and [a["sha256"],b["sha256"]] == vis[n]["png"]
                  and all(a["tensori"][k] == v for k,v in b["tensori"].items() if k != "pixel_values"), "croce PNG")


def identita(a, ck):
    return impronta([a["ingresso"],ck,F.TEMPLATE,a["assetto"],a["politica"],a["limite"]])


def matrice(scelti, pesi, storici, degenere):
    piano = []
    for a,r in zip(scelti,storici,strict=True):
        v = a["blocco"]
        esigi(r["richiesta"] == a and r["job"] == JOBS[v], "riferimento")
        modi = [("zero","scienza",3072)]
        if v == "rif":
            modi = [("puro","riferimento",3072)]
        if v == "I":
            modi = [("zero","riuso",3072), ("zero","replica",3072 if a["ordine"] in REPLICHE else 10)]
            if not degenere:
                modi.append(("token","scienza",3072))
        for pol,uso,lim in modi:
            q = {k:a[k] for k in CAMPI}
            q.update(politica=pol, uso=uso, limite=lim, storico=impronta(r), produttore=r["job"])
            q["identita"] = identita(q,pesi[v])
            piano.append(q)
    esigi(Counter(a["uso"] for a in piano) == dict(riferimento=8,riuso=32,replica=32,
          scienza=32 if degenere else 64), "dimensione")
    return piano


def esecuzione(piano, v):
    rows = [a for a in piano if a["blocco"] == v and a["uso"] in ("scienza","replica")]
    if v == "I":
        # Alterna prima e dopo per famiglia e membro. 214 e 1214 prima, 373 e 1789 dopo.
        def fase(a):
            if a["uso"] == "scienza":
                return 1
            return 0 if a["membro"] == "A" else 2
        rows.sort(key=fase)
    return rows


def ricostruisci(proc):
    scelti,vis,info,xx,k,rr,pesi,fonti = storico()
    esigi(G.template(proc) == F.TEMPLATE and {v:F.checkpoint(v) for v in JOBS} == pesi, "pesi")
    orig = D.I.R.ORIGINE["istanze.jsonl"]
    raw = B.verificati(D.BASE/"istanze.jsonl",orig)
    dati = [json.loads(l) for l in raw.splitlines()]
    for n in ORDINI:
        chiave = k[n]
        coppia = sorted([d for d in dati if d["split"] == "fig" and d["famiglia"] == chiave["famiglia"]],
                        key=lambda r:r["membro"])
        esigi(orig == fonti["istanze"] and [d["png"] for d in coppia] == vis[n]["png"], "fig 33400")
        for m,(_,y) in zip("AB",S.A.pannello(coppia),strict=True):
            i = S.A.estrai(y["fatti"])
            op = chiave["operazione"]
            domanda = vis[n]["testi"]["algebra"+m].split("\n")[1]
            esigi(S.A.ingresso(y["fatti"],domanda)[0] == vis[n]["testi"]["algebra"+m]
                  and y["ordinata"] == chiave["valori"]["lettura"]["AB".index(m)]
                  and y["gold"] == S.A.risolvi(i)[op] == chiave["valori"]["algebra"]["AB".index(m)], "fatti")
    png = immagini(info)
    controlla_ingressi(scelti,vis,xx,proc.tokenizer)
    for a in scelti:
        esigi(D.codifica(proc,a,vis,png,info)[1] == xx[a["ingresso"]], "ricodifica")
    return scelti, dict(visibili=vis,immagini=info,ingressi=xx), k,rr,pesi,fonti
