"""Ricalcolo dello sviluppo storico. Le cardinalità di questi archivi restano locali."""
from collections import Counter
from pathlib import Path

import soluzione_job as J
from matrice_ricette import Z, P, esigi, leggi, leggi_json
from matrice_pannello import G, C, repertori, valore, scrivi
from matrice_esiti import diagnostica, voto, separata

B = J.B


def riscontro(arch,out,proc=None):
    ledger = b"".join(Path("runs/ledger.tsv").read_bytes().splitlines(True)[:1912])
    pre,fin,mv,sv = [arch(j).parent for j in ("33485","33521","33618","33588")]
    p,lib,old = Z.piano(pre,fin,mv,sv,ledger)
    esigi(p["firma"] == Z.FIRMA and C.impronta(p)==C.impronta(leggi_json(arch("33628")/"piano.json")), "piano")
    lotti = leggi_json(arch("33628")/"contratti.json")
    orig = leggi_json(arch("33618")/"ingressi.json")
    if proc:
        esigi(C.impronta(B.contratti(proc,p,lib,old))==C.impronta(lotti),"contratti")
        J.chiusura(list(map(str,range(33628,33634))),proc,p,lotti,old)
    letture = []
    for c,(_,j,_) in Z.CELLE.items():
        for i,x in orig.items():
            for t,lim in (("ordinata",64),("estrazione",128)):
                if t not in x:
                    continue
                r = lib[c][i,t]
                esigi(r["limite"]==lim and r["passo"]==8192 and r["modo"]=="greedy" and
                      all(r[k]==x[t][k] for k in ("prompt","sha256","immagine","forma")),t)
                Z.E.arresto(r["g"],lim)
                if proc:
                    B.decodifica(proc,r["g"],lim)
                    B.figura(proc,x[t])
                letture.append(dict(cella=c,id=i,compito=t,job=j,digest=C.impronta(r),limite=lim))
    esigi(len(letture)==512,"letture")
    scrivi(out/"letture-storiche.jsonl",letture)
    freq = repertori(pre)
    fonte = leggi_json(arch("33631")/"riuso.json")["fonti"]
    nuovi = {r["id"]:r for r in leggi(arch("33631")/"libere.jsonl")}
    lotti_puri = lotti["distinti"]
    for k,r in nuovi.items():
        esigi(r["richiesta"]==B.richiesta("puro",k,lotti_puri[k]["ingresso"]["ids"]), k)
    voti = {(r["cella"],r["id"]):r for r in leggi(arch("33633")/"voti.jsonl")}
    rows,stat,confronto = [],{},[]
    for c,j in zip(Z.CELLE,("33629","33630")):
        file = leggi(arch(j)/"libere.jsonl")
        Z.E.copertura([B.richiesta(c,i,x["prompt"]) for i,x in p["libere"].items()],file)
        esigi(leggi_json(arch(j)/("carico-"+c+".json"))["adapter"]==p["pesi"][c]["adapter"],c)
        fisiche = {x["id"]:x for x in file}
        tab = {}
        for r in p["indice"]:
            if r["cella"]!=c:
                continue
            i,h = r["id"],r["fisica"]
            k = p["chiavi"][i]
            t = k["tipo"]
            g = fisiche[i]["g"]
            estr = lib[c][i,"estrazione"]["g"]
            seconda = None if not h else old[i]["g"] if fonte[h]=="33522" else nuovi[h]["g"]
            if h:
                esigi(estr["eos"] and lotti_puri[h]["ingresso"]["prompt"]==r["testo"] and
                      fonte[h] in ("33522","33631") and
                      (fonte[h]!="33522" or old[i]["ingresso"]==lotti_puri[h]["ingresso"]), "rinvio")
            v = voti[c,i]
            esigi(v["fonte"]==fonte.get(h) and v["fisica"]==h and
                  all(B.voto(x,k)==v["voti"][s] for s,x in
                      (("integrata",g),("separata",seconda),("storico",old[i]["g"]))), "voto storico")
            a = G.da_specifica(k["specifica"])
            d = diagnostica(g["testo"],a,k["operazione"])
            op,gold = k["operazione"],k["gold"]
            nuovo = dict(integrata=voto(g,op,gold),storico=voto(old[i]["g"],op,gold),
                         separata=separata(estr,seconda,p["libere"][i]["domanda"],op,gold))
            sol = p["simbolico"][c+i]
            esigi(nuovo["separata"]["simbolico"]==bool(sol and sol[op]==gold),"simbolico")
            for via,x in nuovo.items():
                prima = v["voti"][via]
                campi = ("valore","successo","esito","leggibile","corretto","corretto_al_limite")
                confronto.append(dict(cella=c,id=i,via=via,operazione=op,storico=prima,matrice=x,
                                      scarti=[n for n in campi if n in prima and prima[n]!=x[n]]))
            tab[i] = dict(cella=c,id=i,tipo=t,famiglia=k["famiglia"],membro=k["membro"],
                          operazione=k["operazione"],valore=str(valore(a,t)),presente=valore(a,t) in freq[t],
                          integrata=v["voti"]["integrata"]["successo"],separata=v["voti"]["separata"]["successo"],
                          simbolica=bool(sol and sol[k["operazione"]]==k["gold"]),fonte=fonte.get(h),fisica=h,
                          job=j,digest=C.impronta(fisiche[i]),lettura=r["lettura"],stadi=d,
                          passi_autonomi=estr["passi"]+(seconda["passi"] if seconda else 0))
        rows.extend(tab.values())
        conti = [sum(all(tab[i][s] for i in f["ids"]) for f in p["famiglie"])
                 for s in ("integrata","separata","simbolica")]
        novita = []
        for pres in (True,False):
            sub = [x for x in tab.values() if x["membro"]==1 and x["presente"]==pres]
            ap = [x for x in sub if x["tipo"]=="apertura"]
            novita.append([len(sub),sum(x["integrata"] for x in sub),len(ap),
                           sum(x["stadi"]["prima"]["a"]=="esatto" for x in ap)])
        stat[c] = dict(coppie=conti,modificati=novita,rinvii=Counter(str(x["fonte"]) for x in tab.values()))
        print(c,stat[c])
        esigi(conti==([13,28,29] if c=="rc" else [19,25,26]) and
              novita==[[16,14 if c=="rc" else 16,11,11],[16,3 if c=="rc" else 5,5,0]],"scarto")
    P.write_new_json(out/"storico.json",stat)
    scrivi(out/"storico.jsonl",rows)
    scrivi(out/"confronto.jsonl",confronto)
