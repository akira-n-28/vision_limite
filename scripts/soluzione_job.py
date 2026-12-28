"""Sei job seriali di inferenza. Nessuna modalità di addestramento o ripresa."""
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import torch
import sviluppo_job as J
import soluzione_libera as B
import soluzione_sonde as Q
from soluzione_piano import A, C, E, P, ROOT, Z, leggi, leggi_json, esigi
from soluzione_libera import D

OPS = ["mv-sol-cpu","mv-sol-rc","mv-sol-re","mv-sol-puro","mv-sol-sonde","mv-sol-fine"]
FILE = [{"piano.json","contratti.json","riferimenti.json"},
        *[{"carico-"+c+".json","libere.jsonl","prenotazioni.jsonl","profilo.json"} for c in D.CELLE],
        {"libere.jsonl","prenotazioni.jsonl","profilo.json","ambiente.json","riuso.json"},
        {"sonde.jsonl","carico-rc.json","carico-re.json","prenotazioni.jsonl"},
        {"voti.jsonl","copertura.json"}]


def inventario(out,n):
    files = J.prodotti(out)
    esigi(set(files)==FILE[n],"indice incompleto")
    return files


def legami(sha,ids):
    links = J.legami(sha,ids,ops=OPS,firma=D.FIRMA,ledger=D.LEDGER,righe=1912,limite="soluzione-8192")
    for n,j in enumerate(ids):
        esigi(set(leggi_json(ROOT/j/"indice.json")["files"])==FILE[n],"predecessore incompleto")
    return links


def verifica(op,out,ids):
    sha = J.ambiente(op,out,ids,OPS)
    esigi(os.environ["CONFIG_PATH"]=="scripts/soluzione_piano.py" and os.getenv("SLURM_RESTART_COUNT","0")=="0"
          and sha!=D.BASE and os.environ["SOL_FIRMA"]==D.FIRMA,"firma, revisione o replay")
    P.refuse_existing(out)
    links = legami(sha,ids)
    A.assenti()
    return sha,links


def rileggi(d,proc,attese):
    lib = leggi(d/"libere.jsonl")
    E.copertura(attese,lib)
    pren = leggi(d/"prenotazioni.jsonl")
    esigi(pren==[dict(chiave=list(D.L.identita(r)),limite=3072,massimo=3072*(j+1))
                 for j,r in enumerate(attese)],"prenotazioni")
    for r in lib:
        B.decodifica(proc,r["g"],3072)
        esigi(r["g"]["token_prompt"]==len(r["prompt"]),"prompt")
    return {r["id"]:r["g"] for r in lib}


def chiusura(ids,proc,p,lotti,old):
    integrate = {}
    for c,j in zip(D.CELLE,ids[1:3],strict=True):
        req = [B.richiesta(c,i,x["prompt"]) for i,x in p["libere"].items()]
        integrate[c] = rileggi(ROOT/j,proc,req)
    d = ROOT/ids[3]
    riuso = leggi_json(d/"riuso.json")
    completo = riuso["completo"]
    esigi(completo==bool(leggi_json(d/"ambiente.json")["differenze"]),"deroga riuso")
    dist = lotti["distinti"]
    ks = B.programma(dist,completo)
    nuovi = rileggi(d,proc,[B.richiesta("puro",k,dist[k]["ingresso"]["ids"]) for k in ks])
    for i,k in zip(D.SENT,ks[:2],strict=True):
        esigi(completo or nuovi[k]["token_ids"]==old[i]["g"]["token_ids"],"sentinella")
    origini = {k:d.name if completo or not x["storico"] else "33522" for k,x in dist.items()}
    esigi(riuso["fonti"]==origini,"provenienza")
    return integrate,nuovi,origini


def punteggi(out,ids,proc,p,refs,lib,old,integrate,nuovi,fonti):
    d = ROOT/ids[4]
    sonde = leggi(d/"sonde.jsonl")
    esigi([(x["cella"],x["id"]) for x in sonde]==[(c,i) for c in D.CELLE for i in refs],"sonde")
    costi = dict(integrate=128,pure=len(nuovi),politiche=0,condizioni=0,tecnici=0,
                 greedy=sum(g["passi"] for t in [*integrate.values(),nuovi] for g in t.values()),
                 ricostruzioni=0,imposti=0)
    politiche = {}
    for x,pren in zip(sonde,leggi(d/"prenotazioni.jsonl"),strict=True):
        c,i,t = x["cella"],x["id"],x["t"]
        g = integrate[c][i]
        y = politiche[c,i] = x["politica"]
        B.decodifica(proc,y,3072)
        esigi(Q.taglio(g["token_ids"],lambda z:proc.tokenizer.decode(z,skip_special_tokens=False))==(t,x["motivo"])
              and pren==dict(cella=c,id=i,t=t,limite=3072-t if t else 0,condizioni=8 if t else 4),"taglio")
        if t:
            esigi(y["token_ids"]==g["token_ids"][:t]+x["autonomo"]["rami"]["10"]["nuovi"],"continuazione")
            costi["politiche"]+=1
            costi["greedy"]+=y["passi"]-t
        else:
            esigi(y==g and x["autonomo"] is None,"eredità")
        for nome in (["riferimento","autonomo"] if t else ["riferimento"]):
            s = x[nome]
            ref = refs[i][c]
            a = nome=="autonomo"
            prefix = g["token_ids"][:t] if a else ref["prefisso"]
            target = [g["token_ids"][t]] if a else [r["token"] for r in ref["intervalli"]]
            esigi(s["prefisso"]==prefix and list(s["rami"])==D.REGOLE["rami"] and
                  list(s["tecnici"])==(["00","11"] if i in D.SENT else []),"origine")
            for blocco in ("rami","tecnici"):
                for r,z in s[blocco].items():
                    esigi(z["target"]==target and z["t"]==len(prefix) and len(z["logp"])==len(target),"imposizione")
                    Q.verifica_traccia(z["offset_bit"],len(p["libere"][i]["prompt"]),len(prefix),r)
                    costi["condizioni" if blocco=="rami" else "tecnici"]+=1
                    costi["ricostruzioni"]+=len(prefix)
                    costi["imposti"]+=len(target)
    esigi(costi["greedy"]<=731136 and costi["condizioni"]<=256 and costi["politiche"]<=32
          and costi["pure"]<=78,"tetti")
    with (out/"voti.jsonl").open("x") as f:
        for r in p["indice"]:
            c,i,k = r["cella"],r["id"],r["fisica"]
            storico = old[i]["g"]
            puro = None if not k else storico if fonti[k]=="33522" else nuovi[k]
            estr = lib[c][i,"estrazione"]["g"]
            g = integrate[c][i]
            sol = p["chiavi"][i]
            voti = dict(integrata=g,separata=puro,storico=storico)
            if r["sonda"]:
                voti.update(politica=politiche[c,i],**{n:lib[c][i,n]["g"] for n in ("coerente","bianco")})
            esigi(not puro or estr["eos"],"prima chiamata")
            Z.registra(f,dict(cella=c,id=i,fonte=fonti.get(k),fisica=k,lettura=r["lettura"],
                voti={n:B.voto(v,sol) for n,v in voti.items()},
                costi={n:{key:v[key] for key in ("token_prompt","passi","tempo_s","ttft_s","eos")}
                       for n,v in dict(integrata=g,estrazione=estr,pura=puro).items() if v}))
    P.write_new_json(out/"copertura.json",costi)


@torch.no_grad()
def main(op,out,ids):
    inizio = time.monotonic()
    sha,links = verifica(op,out,ids)
    torch.manual_seed(20261225)
    print(op,out,sha,links,sys.executable,sys.version,torch.__version__,torch.version.cuda,flush=True)
    proc = B.processore()
    p,lib,old = D.piano(ROOT,ROOT,ROOT,ROOT,A.guardia.git("show","HEAD:runs/ledger.tsv"))
    esigi(p["firma"]==D.FIRMA,"piano Mac")
    cpu = ROOT/ids[0] if ids else out
    if not ids or op==OPS[-1]:
        B.certifica(p)
        lotti = B.contratti(proc,p,lib,old)
        refs = {r["id"]:Q.segmenti(proc.tokenizer,p["chiavi"][r["id"]]) for r in p["indice"]
                if r["sonda"] and r["cella"]=="rc"}
        esigi(len(refs)==16,"riferimenti")
    else:
        lotti = leggi_json(cpu/"contratti.json")
        refs = leggi_json(cpu/"riferimenti.json")
    dati = {"piano":p,"contratti":lotti,"riferimenti":refs}
    if ids:
        for n,v in dati.items():
            esigi(C.impronta(v)==C.impronta(leggi_json(cpu/(n+".json"))),n)
    out.mkdir()
    if not ids:
        for n,v in dati.items():
            P.write_new_json(out/(n+".json"),v)
    elif op in OPS[1:3]:
        c = op[-2:]
        B.integrata(out,proc,c,p["pesi"][c],p["libere"])
    elif op==OPS[3]:
        B.puro(out,proc,lotti["distinti"],old)
    else:
        integrate,nuovi,fonti = chiusura(ids,proc,p,lotti,old)
        if op==OPS[4]:
            Q.sonde(out,proc,p,refs,integrate)
        else:
            punteggi(out,ids,proc,p,refs,lib,old,integrate,nuovi,fonti)
    esigi(legami(sha,ids)==links,"mutazione")
    A.assenti()
    files = inventario(out,len(ids))
    P.write_new_json(out/"indice.json",dict(op=op,sha=sha,job=out.name,ok=True,precedenti=links,
                     piano=D.FIRMA,storico=D.FINE,files=files,secondi=time.monotonic()-inizio))
    print("indice",out,P.sha256_file(out/"indice.json"),flush=True)


if __name__=="__main__":
    main(sys.argv[1],Path(sys.argv[2]),sys.argv[3:])
