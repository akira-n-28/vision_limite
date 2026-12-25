"""Selezioni annidate, espansione con riserve già chiuse e fattori esatti."""
from __future__ import annotations

import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from itertools import groupby

from prevenzione_riserve import (A, C, D, F, G, MM, P, W, configurazione, controlla, esigi, leggi,
                                 scrivi, sigilla, storiche)
from limite_vl import algebra_grafico_correttore as K, recupero_valutazione as V

COMPITI = ("lettura", "estrazione", "figura", "premesse")
QUOTE = dict(geometria=1024, grafici=352, formule=352, pagine=320)


def strato(r):
    return r["famiglia"] if r["famiglia"] in ("grafici", "formule", "pagine") else "geometria"


def componenti(rows):
    # Chiusura transitiva, come in f1_mm: più domande sullo stesso PNG e coppie.
    parent = {}
    def radice(k):
        parent.setdefault(k, k)
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    for r in rows:
        a = radice(r["sha256"])
        if r["coppia"]:
            parent[a] = radice("c/"+r["coppia"])
    gruppi = defaultdict(list)
    for r in rows:
        gruppi[radice(r["sha256"])].append(r)
    return list(gruppi.values())


def annidate(rows, quote=QUOTE, blocchi=16):
    gruppi = defaultdict(list)
    for g in componenti(rows):
        esigi(len({strato(r) for r in g}) == 1, "gruppo eterogeneo")
        gruppi[strato(g[0])].append(g)
    for lista in gruppi.values():
        lista.sort(key=lambda g: C.impronta([A.SEME, sorted(x["scena"] for x in g)]))
    for _ in range(blocchi):
        for fam, n in quote.items():
            resti = []
            while n and gruppi[fam]:
                g = gruppi[fam].pop()
                if len(g) <= n:
                    yield from g
                    n -= len(g)
                else:
                    resti.append(g)
            gruppi[fam].extend(reversed(resti))
            esigi(not n, f"quota {fam}")


def seleziona(out, ris):
    man = F.leggi_manifest(MM, W.ricetta.carica(D.RIF)["corpus"]["manifest_sha256"])
    F.verifica_file(MM, ["selezione.jsonl","png/addestramento.tar"], man)
    rows, _ = F.scene_selezione(MM/"selezione.jsonl")
    esigi(len(rows) == 57676 and sum(strato(r)=="pagine" for r in rows) == 5768, "mm-1")
    dev = {r["sha256"] for s in ("mm", "mm-tecnica") for r in leggi(ris/"chiavi"/(s+".jsonl"))}
    esigi(not dev.intersection(r["sha256"] for r in rows), "sviluppo mm")
    sel = list(annidate(rows))
    esigi(len(set(r["scena"] for r in sel)) == len(sel) == 32768, "ID mm")
    scrivi(out/"mm.jsonl", sel)
    info = {}
    for n in (4096,8192,16384,32768):
        subset = sel[:n]
        freq = Counter(r["sha256"] for r in subset)
        info[n] = dict(strati=Counter(map(strato,subset)), immagini=len(freq), riusi=n-len(freq),
                       gruppi=len(componenti(subset)), coppie=Counter(r["origine"] for r in subset if r["variante"]=="a"),
                       sha=C.impronta([r["scena"] for r in subset]))
    return info


def distribuzione(rows):
    t = defaultdict(Counter)
    for r in rows:
        i = G.da_specifica(r["specifica"])
        for k, v in dict(parabole=(i.h,i.k,i.a), rette=(i.m,i.c), vertici=i.V, somma_termini=(i.h,i.m,i.a),
                         prodotto_termini=(i.h,i.k-i.c,i.a), stile=i.stile, colori=G.colori(i.stile),
                         ruolo=i.nome_parabola, finestra=r["finestra"], griglia=(i.stile["width"],i.stile["height"]),
                         forma_s=(i.h,i.m/i.a), forma_p=(i.h*i.h,(i.k-i.c)/i.a)).items():
            t[k][G.canonico(v) if k == "stile" else str(v)] += 1
        for ruolo, lettera in zip(G.RUOLI,i.lettere):
            t[ruolo+"_lettere"][lettera] += 1
        for op, val in r["gold"].items():
            x = Fraction(val)
            segno = (x>0)-(x<0)
            t[op][val] += 1
            t[op+"_segno"][str(segno)] += 1
            t[op+"_den"][str(x.denominator)] += 1
            t[op+"_h_segno"][f"{i.h}/{segno}"] += 1
            t[op+"_larghezza_segno"][f"{i.stile['width']}/{segno}"] += 1
    return t


def calendario(rows):
    """Strati adiacenti con operazioni opposte. Stesse letture nei due ordini."""
    def chiave(r):
        i = G.da_specifica(r["specifica"])
        return (i.stile["font_family"], G.colori(i.stile), (i.h>0)-(i.h<0), i.nome_parabola,
                i.stile["width"], i.stile["height"], C.impronta([A.SEME,r["geometria"]]))
    esigi(len(rows)%2 == 0, "blocco dispari")
    for start in range(0,len(rows),512):
        blocco = sorted(rows[start:start+512], key=chiave)
        for j in range(0,len(blocco),2):
            coppia = blocco[j:j+2]
            bit = int(C.impronta([A.SEME,"ordine",coppia[0]["geometria"]]),16)%2
            for b, r in enumerate(coppia):
                yield r, j//2, bit^b


def segmenti(i):
    f = G.premesse(i)
    pezzi = {"F": f}
    for op in G.ALGEBRICI:
        risposte = C.risposte(i,op)
        C.verifica_risposte(i,op,risposte)
        q = risposte["A"]
        d = risposte["C"].removeprefix(f+"\n").removesuffix(q)
        esigi(f+"\n"+d+q == risposte["C"] and A.risolvi(i)[op] == G.gold(i,op), "F D Q")
        pezzi[op] = dict(D=d,Q=q)
    return pezzi


def viste(r, turno, bit):
    i = G.da_specifica(r["specifica"])
    seg = segmenti(i)
    for p in (0,1):
        op = G.ALGEBRICI[bit^p]
        ruolo = G.RUOLI[(turno+p*(1+turno//8%3))%4]
        sola = bool((turno//4+p)%2)
        q = G.domanda(i,op)
        let = G.domanda(i,"lettura",ruolo)
        gold = G.gold(i,"lettura",ruolo)
        esigi(K.valuta("lettura",gold,gold)["esito"] == "corretto","coordinate")
        y = str(i.punti()[ruolo][1])
        esigi(V.giudica(dict(condizione="ordinata",gold=y),y,False)["ok"],"ordinata")
        if sola:
            let, gold = f"What is the y-coordinate of point {i.lettera(ruolo)}?", y
        f, d, fine = seg["F"], seg[op]["D"], seg[op]["Q"]
        for tipo in COMPITI:
            scena = "pv-"+C.impronta([A.SEME,r["geometria"],p,tipo])[:24]
            lett = tipo=="lettura"
            figura = tipo=="figura"
            solve = tipo in ("figura","premesse")
            domanda = {"lettura":let,"estrazione":A.LETTURA,"figura":q,"premesse":f+"\n"+q}[tipo]
            target = {}
            parti = {}
            for v in A.VARIANTI:
                parti[v] = ({"L":gold} if lett else {"F":f} if not solve else
                            {**({"F":f+"\n"} if figura else {}),
                             **({"D":d} if ("V" if figura else "T") in v else {}),"Q":fine})
                target[v] = "".join(parti[v].values())
            yield dict(scena=scena, origine="prevenzione-c3", coppia=None, variante=None, famiglia=G.FAMIGLIA,
                       compito="algebra/"+tipo, capacita="algebra dal grafico", domanda=domanda, opzioni=None,
                       membro=scena+".png", sha256=r["png"], dimensioni=[i.stile["width"],i.stile["height"]],
                       passaggio=p+1, target=target, parti=parti, meta=dict(fonte=r["split"], famiglia=r["famiglia"],
                       geometria=r["geometria"], operazione=op if solve else None,
                       problema=C.impronta([r["problema"], op]) if solve else None,
                       ruolo=ruolo if lett else None, sola_y=sola if lett else None))


def verifica_viste(rows):
    esigi(len(rows)==8 and len({r["scena"] for r in rows})==8 and len({r["sha256"] for r in rows})==1, "otto")
    operazioni, ruoli = set(), set()
    for p in (1,2):
        l,e,a,b = [r for r in rows if r["passaggio"]==p]
        esigi([r["compito"] for r in (l,e,a,b)] == ["algebra/"+c for c in COMPITI], "tipi")
        ruoli.add(l["meta"]["ruolo"])
        op = a["meta"]["operazione"]
        esigi(op == b["meta"]["operazione"] and a["meta"]["problema"]==b["meta"]["problema"]
              and f"the {G.OPERAZIONE[op]} of" in a["domanda"], "operazione nelle viste")
        operazioni.add(op)
        f = e["target"]["S"]
        q = b["target"]["S"]
        d = a["parti"]["V"]["D"]
        esigi(b["domanda"] == f+"\n"+a["domanda"] and
              [a["target"][v] for v in A.VARIANTI] == [f+"\n"+s+q for s in ("",d,"",d)] and
              [b["target"][v] for v in A.VARIANTI] == [q,q,d+q,d+q], "matrice")
    esigi(operazioni==set(G.ALGEBRICI), "operazione ripetuta")
    esigi(len(ruoli)==2, "punto ripetuto")
    esigi(rows[1]["target"]==rows[5]["target"], "estrazione")


def produzione(out, ris):
    out.mkdir(parents=True)
    (out/"png").mkdir()
    cfg = configurazione()
    frozen = controlla(ris)
    rows, usati, idx = storiche()
    for _, gruppo in groupby(leggi(ris/"chiavi/istanze.jsonl"),lambda r:r["famiglia"]):
        C.verifica_famiglia(list(gruppo),usati)
    esigi(C.impronta(sorted(usati)) == frozen["esclusioni"], "riserve")
    mm = seleziona(out, ris)
    storico = usati.copy()
    stats = []
    prima = distribuzione(rows)
    P.write_new_json(out/"distribuzione-1024.json",prima)
    sonda = False
    with ProcessPoolExecutor(max_workers=int(os.environ["SLURM_CPUS_PER_TASK"])) as pool:
        for n, limite in cfg["blocchi"]:
            if n>4096 and not sonda:
                break
            t = time.process_time()
            nuovi, stat = D.genera(out,pool,(f"train-{n}","singola",n-len(rows),512),storico,usati,idx,
                                   seme=A.SEME,limite=limite,massimo=True)
            rows.extend(nuovi)
            dist = distribuzione(rows)
            P.write_new_json(out/f"distribuzione-{n}.json",dist)
            extra = {k:len(set(d)-set(prima[k])) for k,d in dist.items()}
            resa = len(nuovi)/max(1,stat["tentativi"])
            stat.update(totale=len(rows), resa=resa, nuovi=extra, distinti={k:len(v) for k,v in dist.items()},
                        cpu_padre=time.process_time()-t, byte_png=sum((out/"png"/(r["png"]+".png")).stat().st_size
                                                                    for r in nuovi))
            stats.append(stat)
            lim = cfg["sonda"]
            sonda = (resa >= lim["resa_min"] and extra["parabole"] >= lim["nuove_parabole_min"] and
                     min(extra[k] for k in ("somma_termini","prodotto_termini")) >= lim["nuovi_termini_min"])
            prima = dist
            if len(rows)<n:
                break
    n = min(4096, len(rows)//256*256)
    scrivi(out/"geometrie.jsonl",rows)
    scrivi(out/"calendario.jsonl",[dict(g=r["geometria"],turno=j,bit=b) for r,j,b in calendario(rows[:n])])
    for r,j,b in calendario(rows[:n]):
        verifica_viste(list(viste(r,j,b)))
    sigilla(out, riserve=P.sha256_file(ris/"indice.json"), mm=mm, blocchi=stats, piano=n,
            totale=len(rows), disponibili_solamente=len(rows)-n)
