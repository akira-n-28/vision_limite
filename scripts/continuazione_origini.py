"""Attestazione a 4096 e verifica della continuità dopo l'avanzamento di ULTIMO."""
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys

import sviluppo_job as J
from sviluppo_job import A, L, P, S, U, CELLE, esigi, leggi_json

STORICO = "9a31a726715700f0c4e9367f08332c9786da5bcf"
CHIUSURA = "472313c70e7d35b62c1fdc72dc92a4f847506497ab8e43bf33e5b6b703e4ae9c"
BASE = "a7ddbc5d3da9646f2ddf7a914dc12f67d1be54f1"
CONTINUA = "d2210fce385ff778b5b78f80e3db4e68e6f719ec"
FINE = "6713a434c18c45aca3819d585100430932d85bf41272a5527651540e1cc96457"
STORICO_LEDGER = "489d9ffb18d8a31c31a3d855a0b57f1fa1922117f8f95550c140a02bcb48f2b2"
LEDGER = "a882b4c905d8c02fe1d3d9ee8bed3cfedf9b85b8d572a7968403608b3548336c"
INIZIO, LIMITE = U.CONFINI[-2:]
PROD = dict(zip(CELLE,map(str,range(33599,33603))))
OPS = ["mv-ct-cpu",*["mv-ct-t-"+c for c in CELLE],*["mv-ct-v-"+c for c in CELLE],"mv-ct-fine"]
PRECEDENTE = "59223127c302e0c29e262315b107a6dfb63305d1dbacbd12d3f97e945e0bd30f"
PRIMI = dict(zip(CELLE,map(str,range(33589,33593))))
APPEND = {"passi.jsonl","consumati.tsv","tentativi.jsonl"}


def storico(root,base,ct=None):
    ct = ct or root
    esigi(sha256(base).hexdigest()==LEDGER,"ledger dopo 33608")
    righe = base.splitlines(keepends=True)
    fallito = righe.pop().decode().split("\t")
    esigi(fallito[1:4]==["33608","mv-cp-cpu","failed"],"tentativo CPU")
    esigi(len(righe)==1901 and sha256(b"".join(righe)).hexdigest()==STORICO_LEDGER and
          sha256(b"".join(righe[:1891])).hexdigest()==PRECEDENTE,"ledger storico")
    catena(root,33587,J.OPS,STORICO,L.FIRMA,1024,CHIUSURA,righe[-21:-10])
    catena(ct,33598,OPS,CONTINUA,L.FIRMA_4096,4096,FINE,righe[-10:])
    for c in CELLE:
        prima = leggi_json(root/PRIMI[c]/"produzione.json")
        dopo = leggi_json(ct/PROD[c]/"produzione.json")
        arch = ct/"33598"/c
        esigi(leggi_json(arch/"origine.json")==prima and
              (arch/"prima/checkpoint/ULTIMO").read_bytes()==b"passo-001024\n","archivio "+c)
        for n,f in prima["registri"].items():
            esigi(P.sha256_file(arch/"prima"/n)==f["sha256"],n)
        for x,j,rev,tappe in ((prima,PRIMI[c],STORICO,S.TAPPE),(dopo,PROD[c],CONTINUA,U.TAPPE_COMPLETE)):
            esigi(x["job"]==j and x["cella"]==c and x["sha"]==rev and x["ricetta"]==S.SHA[c]
                  and set(x["checkpoint"])==set(map(str,tappe)),"produttore "+j)
        esigi(all(dopo["checkpoint"][k]==v for k,v in prima["checkpoint"].items()),"eredità")


def catena(root,primo,ops,sha,firma,limite,chiusura,righe):
    links = {}
    for i,(op,row) in enumerate(zip(ops,righe,strict=True)):
        j = str(primo+i)
        d = root/j
        ix = d/"indice.json"
        digest = P.sha256_file(ix)
        x = leggi_json(ix)
        esigi(ix.resolve()==ix and x["job"]==j and x["op"]==op and x["sha"]==sha and x["ok"] is True
              and x["piano"]==firma and x["precedenti"]==links and row.decode().rstrip("\n").split("\t")[1:]==
              [j,op,"ok",f"sviluppo {limite} {sha} indice {digest} (uscita 0)"],"catena "+j)
        for n,f in x["files"].items():
            p = d/n
            esigi(p.resolve()==p and P.file_entry(p)==dict(f,path=str(p)) and
                  f["path"]==str(J.ROOT/j/n),str(p))
        links[j] = digest
    esigi(digest==chiusura,"chiusura "+j)


def argomenti(c,path,limite,caricata,sha,dest):
    esigi(type(limite) is int and limite==LIMITE and dest==J.destinazione(c),"limite o destinazione")
    J.identita_ricetta(c,path,caricata,sha)
    esigi(path.resolve()==Path.cwd()/path and sha not in (BASE,STORICO,CONTINUA),"alias o revisione")


def struttura(run,tappe):
    ck = run/"checkpoint"
    dirs = [ck/f"passo-{k:06d}" for k in tappe]
    esigi(run.resolve()==run and ck.is_dir() and set(ck.iterdir())=={*dirs,ck/"ULTIMO"}
          and (ck/"ULTIMO").read_bytes()==(dirs[-1].name+"\n").encode(),"ULTIMO o coda")
    esigi((run/"predizioni").is_dir() and not any((run/"predizioni").iterdir()),"predizioni interne")
    for d in dirs:
        esigi({p.name for p in d.iterdir()}=={"identita.json","vl_config.json",S.PESI_FILE,"stato.pt"},
              "file checkpoint")
    esigi(all(p.resolve()==p and (p.is_dir() or p.stat().st_nlink==1) for p in run.rglob("*")),"alias run")


def origine(root,c):
    run = J.destinazione(c)
    struttura(run,U.TAPPE_COMPLETE)
    x = leggi_json(root/PROD[c]/"produzione.json")
    prima = leggi_json(root/PRIMI[c]/"produzione.json")
    prefissi(run,root/"33598"/c/"prima",prima,PROD[c])
    esigi(x==U.produzione(root,root/"33598",c,PROD[c],revisione=CONTINUA,origine=prima),"origine "+c)
    return x


def prefissi(run,copia,x,nuovo=None):
    ultimo = max(map(int,x["checkpoint"]))
    extra = {f"manifest-{nuovo}.json",f"esito-{nuovo}.json"} if nuovo else set()
    esigi({p.name for p in run.iterdir()}=={"checkpoint","predizioni",*x["registri"],*extra} and
          (copia/"checkpoint/ULTIMO").read_bytes()==f"passo-{ultimo:06d}\n".encode(),"inventario")
    for n,f in x["registri"].items():
        b = (copia/n).read_bytes()
        a = (run/n).read_bytes()
        esigi(sha256(b).hexdigest()==f["sha256"] and
              (a.startswith(b) if nuovo and n in APPEND else a==b),n)


def attestazione(root,cpu,c,sha):
    run = J.destinazione(c)
    rep = leggi_json(cpu/c/f"verifica-{cpu.name}.json")
    ref = S.certificato(root/"33587",c)
    esigi(rep["esito"]=="conforme" and rep["uscita"]==0 and not rep["cuda_inizializzata"] and
          rep["job_id"]==cpu.name and rep["codice"]["commit"]==sha and
          rep["destinazione"]==U.ripresa(run,INIZIO) and P.sha256_file(cpu/c/"piano.tsv")==S.D.PIANO and
          all(rep[k]==ref[k] for k in ("config","ricetta","percorsi","piano","inizializzazione","dati_f1","pesi")),
          "CLI ripresa "+c)
    x = leggi_json(root/PROD[c]/"produzione.json")
    esigi(leggi_json(cpu/c/"origine.json")==x,"indice origine")
    esigi(leggi_json(cpu/c/"permesso.json")==permesso(x,c,sha,cpu.name),"permesso")
    return x


def permesso(x,c,sha,job):
    start,end,attempt = U.tratto(x)
    esigi((start,end)==(INIZIO,LIMITE) and x["job"]==PROD[c] and x["cella"]==c and
          x["ricetta"]==S.SHA[c] and x["sha"]==CONTINUA,"provenienza")
    return dict(inizio=start,limite=end,tentativo=attempt,sha=sha,cella=c,cpu=job,produttore=PROD[c],
                chiusura=FINE,ricetta=S.SHA[c],destinazione=str(J.destinazione(c)),
                origine=P.sha256_file(J.ROOT/PROD[c]/"produzione.json"))


def certifica(root,cpu,sha):
    esigi(shutil.disk_usage(root).free>=8*1024**3,"spazio checkpoint")
    S.confronta_prefisso(root,root/"33587")
    S.D.verifica(root,33487,"VT/manifest.json","VT/selezione.jsonl","VT/"+S.D.TAR)
    S.autentica(root,"33551","Esplicita/manifest.json","Esplicita/selezione.jsonl","Esplicita/"+S.D.TAR)
    A.scrivi(cpu/"esteso.jsonl",S.prefisso(root,root,LIMITE)[0])
    for c in CELLE:
        run = J.destinazione(c)
        path = S.file_ricetta(c)
        argomenti(c,path,LIMITE,S.T.carica_ricetta(path),sha,run)
        x = origine(root,c)
        subprocess.run([sys.executable,"-B","scripts/pilota1_addestramento.py","ricetta",str(path),
                        "--verifica","--out",str(cpu/c)],check=True)
        copia = cpu/c/"prima"
        (copia/"checkpoint").mkdir(parents=True)
        for n in [*x["registri"],"checkpoint/ULTIMO"]:
            shutil.copyfile(run/n,copia/n)
        prefissi(run,copia,x)
        P.write_new_json(cpu/c/"origine.json",x)
        P.write_new_json(cpu/c/"permesso.json",permesso(x,c,sha,cpu.name))
        attestazione(root,cpu,c,sha)
        print("Origine certificata",c,PROD[c],x["checkpoint"][str(INIZIO)]["adapter"],flush=True)


def produzione(root,cpu,c,job,sha):
    run = J.destinazione(c)
    struttura(run,U.EPOCA)
    x = attestazione(root,cpu,c,sha)
    prefissi(run,cpu/c/"prima",x,job)
    return U.produzione(root,cpu,c,job,revisione=sha,origine=x)
