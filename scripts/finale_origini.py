"""Autenticazione selettiva dei prodotti usati, senza aprire altri split."""
from pathlib import Path
import shutil

import batteria_inferenza as F
import calibrazione_job as H
import continuazioni_contratto as T
import finale_chiavi as A
import finale_modelli as M
import finale_piano as L
import finale_voto as V
from finale_piano import I,P,esigi,impronta,leggi,leggi_json
from finale_registro import CFG,previsione

ROOT = F.ROOT
D,B,INTER = (ROOT/k for k in ("33746","33736","33747"))


def indici(root=ROOT):
    hashes = {**leggi_json(Path("config/continuazioni_scienza.json"))["indici"],**CFG["origini"]}
    out = {}
    for j in ("33752","33741",*list(hashes)):
        p = root/j/"indice.json"
        esigi(p.resolve()==p and P.sha256_file(p)==hashes[j],"indice "+j)
        ix = leggi_json(p)
        esigi(ix["ok"] is True and ix["job"]==j,"esito "+j)
        for k,h in ix["precedenti"].items():
            esigi(hashes.setdefault(k,h)==h,"anello "+k)
        out[j] = ix
    for j in map(str,range(33746,33755)):
        p = root/j/"indice.json"
        esigi(p.resolve()==p and P.sha256_file(p)==hashes[j],"catena "+j)
        x = out[j] = leggi_json(p)
        esigi(x["ok"] and x["job"]==j and x["sha"]==CFG["training"] and
              x["precedenti"]=={str(k):hashes[str(k)] for k in range(33746,int(j))},"precedenti "+j)
    for j in ("33738","33739","33740"):
        esigi(P.sha256_file(root/j/"indice.json")==hashes[j],"preparazione "+j)
    return out


def autentica():
    ix = indici()
    def file(j,n):
        f = ROOT/j/n
        esigi(f.resolve()==f and P.file_entry(f)==ix[j]["files"][n],"prodotto "+str(f))
    for j in ("33736","33747","33748","33752","33753","33754"):
        for n in ix[j]["files"]:
            if n not in ("sviluppo/senza-prefill.jsonl",):
                file(j,n)
    for n in ("geometrie.jsonl","visibili.jsonl","famiglie.jsonl","chiavi.jsonl"):
        file("33746",n)
    for j in ("33746","33747","33748","33752","33753","33754"):
        print("Origine",j,CFG["origini"][j],flush=True)
    file("33643","matrice.json")
    esigi(P.sha256_file(H.CPU/"indice.json")==H.INDICE and
          P.file_entry(H.CPU/"integrita.json")==leggi_json(H.CPU/"indice.json")["files"]["integrita.json"],
          "genitori 33655")
    M.ST.confronto(leggi_json(H.CPU/"integrita.json"),M.CS.I.integrita(),"genitori")
    amm = leggi_json(ROOT/"33748/ammissione.json")
    esigi(amm["ammesso"] and amm["sha"]==CFG["training"] and amm["genitori"]==H.INDICE,"ammissione")
    cert = ix["33752"]["stats"]
    esigi(sum(map(len,cert["celle"].values()))==21,"21 stati")
    lotti = leggi(INTER/"piano.jsonl")
    pn = M.S.Piano(2026122903,1,8,1,tuple(tuple(r["id"] for r in g) for g in lotti))
    h_png = {r["png"] for g in lotti for r in g if r["png"]}
    h_png.update(r["png"] for k in ("somma","altri") for r in leggi(B/"sviluppo"/(k+".jsonl")))
    for h in sorted(h_png):
        file("33746","png/"+h+".png")
        esigi(ix["33746"]["files"]["png/"+h+".png"]["sha256"]==h,"PNG")
    for nome,val in cert["celle"].items():
        _,via,fase = nome.split("-")
        j = dict(c3="33749",memoria="33750",diretto="33751")[via]
        run = M.CS.ROOT/nome
        a = ix[j]["stats"][fase]
        esigi(a["firme"]==val and leggi_json(run/"ricetta.json")["vincoli"]==amm["vincoli"],"ricetta")
        for n in ("ricetta.json","config.json","consumati.tsv","passi.jsonl","piano.json","piano.tsv",
                  "checkpoint/passo-002048/continuazione.json"):
            esigi(P.sha256_file(run/n)==a["file"][n],"stato "+nome+"/"+n)
        d = M.ST.destinazione(run,2048)
        m = leggi_json(d/"continuazione.json")
        M.ST.verifica_prefisso(d,m,pn,256)
        esigi(m["extra"]["padre"]==M.CS.I.genitori()[via+"-esplicita"],"genitore")
    stati = M.inventario(M.CS.ROOT,cert,True)
    esigi(impronta(stati)==CFG["stati"],"inventario diverso")
    return stati


def processori(out):
    x = leggi_json(INTER/"contratto.json")
    procs = T.processori(out,x)
    esigi(leggi_json(out/"contratto.json")==x and x["versione"]==2,"contratto v2")
    return procs


def ammetti(out):
    esigi(shutil.disk_usage(ROOT).free>(32<<30),"spazio")
    stati = autentica()
    procs = processori(out)
    old = V.intermedia(D,B,INTER,ROOT/"33753",ROOT/"33754",procs["c3"],out)
    esigi(old["criteri"]==CFG["criteri"],"versione")
    print("Rilettura 33753",old,flush=True)
    tracce = A.verifica_derivazioni(INTER/"piano.jsonl")
    dati,pan,tab = L.popolazione(B,D,INTER)
    previste = L.logiche(dati,pan)
    esigi(impronta(previste)==CFG["piano"],"divergenza dal Mac")
    I.scrivi(out/"logiche.jsonl",previste)
    P.write_new_json(out/"pannelli.json",pan)
    P.write_new_json(out/"stati.json",stati)
    refs,info = A.riferimenti(B,D,dati,pan,tab)
    esigi(impronta(info)==CFG["trasferimento"] and len(refs)==len(dati),"chiavi")
    P.write_new_json(out/"trasferimento.json",info)
    pol = leggi_json(ROOT/"33753/politica.json")
    P.write_new_json(out/"politica.json",pol)
    old_prompt = {(r["condizione"],r["id"]):r["prompt"] for r in leggi(INTER/"ingressi.jsonl")}
    statiche = L.contratti([r for r in previste if r["condizione"] not in L.SECONDE],
                            procs,D,F.contesto(),stati,impronta(pol),old_prompt)
    nucleo = L.ordina(statiche,True)
    altre = L.ordina(statiche,False)
    esigi(len(statiche)==7632 and len(nucleo)==5952 and sum(r["blocco"]==0 for r in nucleo)==688,
          "nucleo")
    # Stessi token e stesso lotto dei grezzi. Nessun riuso di risposte dell'intermedia.
    idx = {r["uso"]:r for r in nucleo}
    for a in leggi(ROOT/"33753/grezzi.jsonl"):
        k = "/".join([a["cella"].removeprefix("scienza-"),a["condizione"],a["id"]])
        esigi(idx[k]["contratto"]["lotto"]==a["lotto"],"parità intermedia")
    I.scrivi(out/"statiche.jsonl",statiche)
    I.scrivi(out/"ordine.jsonl",nucleo)
    p = previsione(nucleo,[],[],dict(token=0,risposte=0),CFG["minuti"][1]*60)
    esigi(p["compatibile"],"preventivo nucleo")
    return dict(ammesso=True,intermedia=old,derivazioni=tracce,statiche=len(statiche),nucleo=len(nucleo),
                diagnosi_statiche=len(altre),seconde_massime=576,stati=impronta(stati),previsione=p,
                piano=impronta(previste),massimo=8208)
