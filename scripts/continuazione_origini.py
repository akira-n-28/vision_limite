"""Attestazione a 1024 e verifica della continuità dopo l'avanzamento di ULTIMO."""
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys

import sviluppo_job as J
from sviluppo_job import A, L, P, S, U, CELLE, esigi, leggi_json

STORICO = "9a31a726715700f0c4e9367f08332c9786da5bcf"
CHIUSURA = "472313c70e7d35b62c1fdc72dc92a4f847506497ab8e43bf33e5b6b703e4ae9c"
BASE = "3912bb9a4d770007f21b2b7385ddd066b41a35dd"
LEDGER = "59223127c302e0c29e262315b107a6dfb63305d1dbacbd12d3f97e945e0bd30f"
PROD = dict(zip(CELLE,map(str,range(33589,33593))))
APPEND = {"passi.jsonl","consumati.tsv","tentativi.jsonl"}


def storico(root,base):
    esigi(sha256(base).hexdigest()==LEDGER and len(base.splitlines())==1891 and
          P.sha256_file(root/"33597/indice.json")==CHIUSURA,"chiusura 33597")
    links = {}
    for j,op,row in zip(map(str,range(33587,33598)),J.OPS,base.decode().splitlines()[-11:],strict=True):
        d = root/j
        ix = d/"indice.json"
        digest = P.sha256_file(ix)
        x = leggi_json(ix)
        esigi(ix.resolve()==ix and x["job"]==j and x["op"]==op and x["sha"]==STORICO and x["ok"] is True
              and x["piano"]==L.FIRMA and x["precedenti"]==links and row.split("\t")[1:]==
              [j,op,"ok",f"sviluppo 1024 {STORICO} indice {digest} (uscita 0)"],"catena "+j)
        for n,f in x["files"].items():
            p = d/n
            esigi(p.resolve()==p and P.file_entry(p)==dict(f,path=str(p)) and
                  f["path"]==str(J.ROOT/j/n),str(p))
        links[j] = digest
    return links


def argomenti(c,path,limite,caricata,sha,dest):
    esigi(type(limite) is int and limite==4096 and dest==J.destinazione(c),"limite o destinazione")
    J.argomenti(c,path,1024,caricata,sha,nuova=False)
    esigi(path.resolve()==Path.cwd()/path and sha not in (BASE,STORICO),"alias o revisione")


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
    struttura(run,S.TAPPE)
    x = leggi_json(root/PROD[c]/"produzione.json")
    esigi({p.name for p in run.iterdir()}=={"checkpoint","predizioni",*x["registri"]} and
          x==U.produzione(root,root/"33587",c,PROD[c],revisione=STORICO),"origine "+c)
    return x


def prefissi(run,copia,x,nuovo=None):
    extra = {f"manifest-{nuovo}.json",f"esito-{nuovo}.json"} if nuovo else set()
    esigi({p.name for p in run.iterdir()}=={"checkpoint","predizioni",*x["registri"],*extra} and
          (copia/"checkpoint/ULTIMO").read_bytes()==b"passo-001024\n","inventario")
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
          rep["destinazione"]==U.ripresa(run) and P.sha256_file(cpu/c/"piano.tsv")==S.D.PIANO and
          all(rep[k]==ref[k] for k in ("config","ricetta","percorsi","piano","inizializzazione","dati_f1","pesi")),
          "CLI ripresa "+c)
    x = leggi_json(root/PROD[c]/"produzione.json")
    esigi(leggi_json(cpu/c/"origine.json")==x,"indice origine")
    return x


def certifica(root,cpu,sha):
    esigi(shutil.disk_usage(root).free>=8*1024**3,"spazio checkpoint")
    S.confronta_prefisso(root,root/"33587")
    S.D.verifica(root,33487,"VT/manifest.json","VT/selezione.jsonl","VT/"+S.D.TAR)
    S.autentica(root,"33551","Esplicita/manifest.json","Esplicita/selezione.jsonl","Esplicita/"+S.D.TAR)
    A.scrivi(cpu/"esteso.jsonl",S.prefisso(root,root,4096)[0])
    for c in CELLE:
        run = J.destinazione(c)
        path = S.file_ricetta(c)
        argomenti(c,path,4096,S.T.carica_ricetta(path),sha,run)
        x = origine(root,c)
        subprocess.run([sys.executable,"-B","scripts/pilota1_addestramento.py","ricetta",str(path),
                        "--verifica","--out",str(cpu/c)],check=True)
        copia = cpu/c/"prima"
        (copia/"checkpoint").mkdir(parents=True)
        for n in [*x["registri"],"checkpoint/ULTIMO"]:
            shutil.copyfile(run/n,copia/n)
        prefissi(run,copia,x)
        P.write_new_json(cpu/c/"origine.json",x)
        attestazione(root,cpu,c,sha)
        print("Origine certificata",c,PROD[c],x["checkpoint"]["1024"]["adapter"],flush=True)


def produzione(root,cpu,c,job,sha):
    run = J.destinazione(c)
    struttura(run,U.TAPPE_COMPLETE)
    x = attestazione(root,cpu,c,sha)
    prefissi(run,cpu/c/"prima",x,job)
    return U.produzione(root,cpu,c,job,revisione=sha,origine=x)
