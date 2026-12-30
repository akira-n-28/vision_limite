"""Replay R1. Assegnazione comune cieca, verificabile dai prodotti leggeri."""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json

import finale_piano as L
from finale_piano import G, I, P, esigi, impronta, leggi, leggi_json

CONFIG = Path("config/replay_immagini.json")
CFG = leggi_json(CONFIG)
MICRO = tuple(map(tuple, CFG["micro"]))
VIE = L.VIE
PROD = dict(zip(VIE, ("33749", "33750", "33751")))
STORICO = leggi_json(Path("config/continuazioni_finale.json"))


def ordine(spazio, identita):
    s = f"{CFG['assegnazioni']}|{spazio}|{identita}"
    return sha256(s.encode()).digest(), identita


def caso(r):
    t = r["compito"].removeprefix("testo/")
    return t + ("/"+r["meta"]["analisi"]["caso"] if t in ("statistica","cammini") else "")


def posizioni(lotti):
    """Prima soluzione ammissibile in ordine hash. Potatura per disponibilità residua."""
    nomi = sorted(CFG["quote"])
    quote = tuple(CFG["quote"][k] for k in nomi)
    esigi(len(lotti)==64 and Counter(caso(r) for b in lotti for r in b[6:])==
          {k:2*v for k,v in CFG["quote"].items()}, "strati del blocco")
    perm = sorted(range(64), key=lambda i: ordine("testi/lotti", lotti[i][6]["id"]))
    scelte = [sorted((6,7),key=lambda j:ordine("testi/posizione",lotti[i][j]["id"])) for i in perm]
    tipi = [{j:nomi.index(caso(lotti[i][j])) for j in (6,7)} for i in perm]
    limiti = [Counter() for _ in range(65)]
    for i in reversed(range(64)):
        limiti[i] = limiti[i+1]+Counter(set(tipi[i].values()))

    @lru_cache(None)
    def cerca(i, restano, sinistra):
        if not 0 <= sinistra <= 64-i or any(n>limiti[i][k] for k,n in enumerate(restano)):
            return None
        if i==64:
            return ()
        for j in scelte[i]:
            k = tipi[i][j]
            if restano[k]:
                nuovi = list(restano)
                nuovi[k] -= 1
                coda = cerca(i+1,tuple(nuovi),sinistra-(j==6))
                if coda is not None:
                    return (j,)+coda
        return None

    seq = cerca(0,quote,32)
    cerca.cache_clear()
    esigi(seq is not None,"bilancio impossibile da "+lotti[0][6]["id"])
    return [j for i,j in sorted(zip(perm,seq))]


def donatori(lotti, geo):
    train = {g["famiglia"]:g["png"][0] for g in geo}
    esigi(len(geo)==len(train)==len(set(train.values()))==1024 and all(len(g["png"])==1 for g in geo)
          and {(r["famiglia"],r["png"]) for b in lotti for r in b if r["fonte"]=="algebra"}==
          set(train.items()),"inventario PNG train")
    risultato, scambi = [], []
    for p in (0,1):
        proibiti = [{r["famiglia"] for r in b[:6]} for b in lotti[1024*p:1024*(p+1)]]
        fam = sorted(train, key=lambda x:ordine(f"donatori/{p}",x))
        for i in range(1024):
            if fam[i] in proibiti[i]:
                j = next(j for j in range(1024) if fam[j] not in proibiti[i] and fam[i] not in proibiti[j])
                fam[i],fam[j] = fam[j],fam[i]
                scambi.append([p,i,j])
        esigi(len(set(fam))==1024 and all(f not in proibiti[i] for i,f in enumerate(fam)), "collisione")
        risultato.extend((f,train[f]) for f in fam)
    return risultato,scambi


def assegna(lotti,geo):
    esigi(len(lotti)==2048 and len({r["id"] for b in lotti for r in b})==16384 and
          all(len(b)==8 and all((r["fonte"]=="testo")==(j>=6)==(r["png"] is None)
              and r["compito"].startswith("testo/")==(j>=6) for j,r in enumerate(b)) for b in lotti),
          "ruoli canonici")
    scelte = sum((posizioni(lotti[i:i+64]) for i in range(0,2048,64)),[])
    don,scambi = donatori(lotti,geo)
    return list(zip(scelte,don)),scambi


def manifesto(lotti, scelte):
    righe = []
    for i,(b,(pos,(f,h))) in enumerate(zip(lotti,scelte,strict=True)):
        for j,r in enumerate(b):
            png = h if pos==j else r["png"]
            modo = "estranea" if pos==j else "puro" if j>=6 else "ordinaria"
            righe.append(dict(lotto=i,pos=j,id=r["id"],origine=r["origine"],contenuto=r["contenuto"],
                              fonte=r["fonte"],compito=r["compito"],condizione=modo,
                              donatore=f if j==pos else None,png=png,
                              vista=impronta([r["domanda"],r["compito"],png])))
    return righe


def abbina(pan, compiti, strati):
    gruppi = defaultdict(list)
    for i in sorted(set(pan["T64"]+pan["S32"])-set(pan["T16"])):
        gruppi[compiti[i]].append(i)
    esigi({k:len(v) for k,v in gruppi.items()}==dict(sistema=12,quadratica=12,conteggio=28,
          scorte=8,resto=8,urne=12),"procedure 80")
    figure = defaultdict(list)
    for coppia in pan["F64"]:
        if coppia not in pan["P16"]:
            figure[strati[coppia[0]]].append(coppia)
    esigi(len(figure)==4 and all(len(x)==12 for x in figure.values()),"strati F48")
    for s in figure:
        figure[s].sort(key=lambda c:ordine("sviluppo/figure","/".join(c)))
    out = []
    for n,t in enumerate(sorted(gruppi)):
        testi = sorted(gruppi[t],key=lambda i:ordine("sviluppo/testi",i))[:8]
        coppie = [c for s in sorted(figure) for c in figure[s][2*n:2*n+2]]
        coppie.sort(key=lambda c:ordine("sviluppo/abbinamento","/".join(c)))
        for i,c in zip(testi,coppie,strict=True):
            out.append(dict(id=i,procedura=t,membri=c,strato=strati[c[0]]))
    return out


def sviluppo(b,d,inter,pan):
    dati, originali, tab = L.popolazione(b,d,inter)
    esigi(pan==originali,"pannelli 33762")
    tipi = {i:x["compito"][6:] for (k,i),x in dati.items() if k=="puro"}
    strati = {i:g["tipo"]+"/"+g["parte"] for i,(g,x) in tab.items()}
    coppie = abbina(pan,tipi,strati)
    esigi(coppie==abbina(dict(reversed(list(pan.items()))),dict(reversed(list(tipi.items()))),strati)
          and len({a["id"] for a in coppie})==len({tuple(a["membri"]) for a in coppie})==48,"abbinamenti")
    condizioni = ("puro","somma","prodotto","altri","punti","coerente","distrattore")
    usi = [dict(x) for (k,i),x in dati.items() if k in condizioni]
    for a in coppie:
        i = a["id"]
        u,v = a["membri"]
        x,y = (dati["somma",j] for j in (u,v))
        w,h = tab[u][1].stile["width"],tab[u][1].stile["height"]
        esigi((w,h)==(tab[v][1].stile["width"],tab[v][1].stile["height"]) and
              x["domanda"]==y["domanda"] and x["png"]!=y["png"],"coppia visiva")
        for k,png in [("neutra",dict(bianco=[w,h])),("estranea-0",x["png"]),("estranea-1",y["png"])]:
            usi.append(dict(dati["puro",i],condizione=k,png=png))
    for r in usi:
        r["uso"] = r["condizione"]+"/"+r["id"]
        r["firma"] = impronta([r[k] for k in ("domanda","compito","png","limite")])
    usi.sort(key=lambda r:ordine("sviluppo/ordine",r["uso"]))
    esigi(len({r["uso"] for r in usi})==len(usi)==504 and
          sum(r["condizione"] in condizioni for r in usi)==360, "denominatori")
    # Solo dopo aver chiuso il piano, controllo dei valori. Nessun gold nelle richieste.
    alg = L.indicizza(leggi(b/"chiavi/algebra.jsonl"),tab)
    esigi(alg==L.indicizza(leggi(d/"chiavi.jsonl")),"chiavi visive")
    for u,v in pan["F64"]:
        x,y = alg[u]["gold"],alg[v]["gold"]
        esigi(x["somma"]!=y["somma"] and (x["prodotto"]!=y["prodotto"])==(tab[u][0]["tipo"]=="apertura"),
              "somme e prodotti")
    chiavi = {x["id"]:k for k in ("testo","supplemento","altri","algebra")
              for x in leggi(b/f"chiavi/{k}.jsonl")}
    refs = [dict(uso=r["uso"],id=r["id"],file=f"33736/chiavi/{chiavi[r['id']]}.jsonl",
                 op="prodotto" if r["condizione"]=="prodotto" else "somma" if r["id"] in alg else None)
            for r in usi]
    return coppie,usi,refs


def autentica(b,d,inter,bat):
    esigi(P.sha256_file(Path("config/continuazioni_finale.json"))==CFG["finale"] and
          P.sha256_file(Path("scripts/finale_voto.py"))==CFG["voto"],"contratto storico")
    hashes = {**leggi_json(Path("config/continuazioni_scienza.json"))["indici"],**STORICO["origini"],
              "33766":CFG["33766"]}
    for fine,inizio,sha in ((bat/"33766",33762,CFG["batteria"]),(d.parent/"33752",33746,STORICO["training"])):
        esigi(P.sha256_file(fine/"indice.json")==hashes[fine.name],"indice "+fine.name)
        prev = leggi_json(fine/"indice.json")["precedenti"]
        for j in range(inizio,int(fine.name)+1):
            k = str(j)
            if k!=fine.name:
                esigi(hashes.setdefault(k,prev[k])==prev[k],"catena "+k)
            p = fine.parent/k/"indice.json"
            esigi(P.sha256_file(p)==hashes[k],"indice "+k)
            a = leggi_json(p)
            esigi(a["ok"] and a["job"]==k and a["sha"]==sha and
                  a["precedenti"]=={str(n):hashes[str(n)] for n in range(inizio,j)},"produttore "+k)
    for radice,nomi in (
        (b,["batteria.json"]+["sviluppo/"+k+".jsonl" for k in ("somma","prodotto","estrazione","ordinata",
             "altri","testo","supplemento","testo-interferenza","supplemento-interferenza",*L.PUNTI)]
             +["chiavi/"+k+".jsonl" for k in ("testo","supplemento","altri","algebra")]),
        (d,["geometrie.jsonl","famiglie.jsonl","visibili.jsonl","chiavi.jsonl","future.json","ce.jsonl"]),
        (inter,["piano.jsonl","contratto.json","ingressi.jsonl","distrattori.jsonl","per-id.jsonl","lotti.jsonl"]),
        (bat/"33762",["pannelli.json","stati.json","politica.json","statiche.jsonl"])):
        p = radice/"indice.json"
        esigi(P.sha256_file(p)==hashes[radice.name],"provenienza "+str(p))
        files = leggi_json(p)["files"]
        for k in nomi:
            f = radice/k
            esigi(f.resolve()==f.absolute() and P.sha256_file(f)==files[k]["sha256"],"origine "+str(f))
    esigi(P.sha256_file(inter/"piano.jsonl")==CFG["piano"] and P.sha256_file(d/"future.json")==CFG["future"]
          and len(set(leggi_json(d/"future.json")))==132794,"esclusioni o piano")


def bilanci(lotti,scelte,geo,per_id):
    vecchi = {r["id"]:r for r in per_id if r["via"]=="c3"}
    figure = {g["famiglia"]:G.da_specifica(g["specifiche"][0]) for g in geo}
    aggregati = defaultdict(Counter)
    for i,(b,(pos,(f,h))) in enumerate(zip(lotti,scelte,strict=True)):
        for j in (6,7):
            r = b[j]
            m = vecchi[r["id"]]
            chiave = (i//64,caso(r),"nuova" if "chiave" in r["meta"] else "vecchia",j,j==pos)
            c = aggregati[chiave]
            c.update(righe=1,token=m["utili"],lunghezza=m["lunghezza"],quota=m["quota_lotto"])
            if j==pos:
                valore = Fraction(r["risposta"].removeprefix("\\boxed{").removesuffix("}"))
                for op in ("somma","prodotto"):
                    c[op] += int(valore==Fraction(G.gold(figure[f],op)))
    return [dict(blocco=k[0],caso=k[1],origine=k[2],pos=k[3],trattato=k[4],**c)
            for k,c in sorted(aggregati.items())]


def prepara(b,d,inter,bat,out):
    autentica(b,d,inter,bat)
    lotti,geo = leggi(inter/"piano.jsonl"),leggi(d/"geometrie.jsonl")
    scelte,scambi = assegna(lotti,geo)
    cieco = [[{k:r[k] for k in reversed(list(r)) if k not in ("risposta","reasoning_content","domanda",
               "contenuto")} for r in b] for b in lotti]
    esigi((scelte,scambi)==assegna(cieco,[dict(png=g["png"],famiglia=g["famiglia"]) for g in reversed(geo)]),
          "dipendenza da risposte o ordine")
    viste = manifesto(lotti,scelte)
    coppie,usi,refs = sviluppo(b,d,inter,leggi_json(bat/"33762/pannelli.json"))
    bil = bilanci(lotti,scelte,geo,leggi(inter/"per-id.jsonl"))
    firme = {}
    for nome,rows in [("viste",viste),("associazioni",[r for r in viste if r["donatore"]]),
                      ("abbinamenti",coppie),("sviluppo",usi),("riferimenti",refs),("bilanci",bil)]:
        path = out/(nome+".jsonl")
        I.scrivi(path,rows)
        firme[nome] = P.sha256_file(path)
    esigi(firme==CFG["firme"],"manifesti diversi dal Mac")
    stats = dict(versione=CFG["versione"],firme=firme,scambi=scambi,esclusioni=CFG["future"],usi=504,
                 riusabili=360,nuove=1944,brevi=3*56,lunghe=1944-3*56,
                 trattati=sum(r["token"] for r in bil if r["trattato"]),
                 coincidenze={k:sum(r.get(k,0) for r in bil) for k in ("somma","prodotto")})
    P.write_new_json(out/"manifesto.json",stats)
    return stats


if __name__=="__main__":
    import sys
    p,t,b,out = map(lambda x:Path(x).resolve(),sys.argv[1:])
    out.mkdir()
    print(json.dumps(prepara(p/"33736",t/"33746",t/"33747",b,out),indent=2))
