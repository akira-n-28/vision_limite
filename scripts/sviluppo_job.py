"""Catena chiusa per il pilota 1024. Nessuna ripresa implicita."""
import hashlib
import os
from pathlib import Path
import re
import shutil
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import sviluppo_prefisso as S
import sviluppo_piano as L
import sviluppo_produzione as U
import sviluppo_sonde as Z
import sviluppo_esiti as E
from sviluppo_prefisso import A, P, esigi, leggi_json, CELLE

ROOT = Path("/home/lebone/vision_limite/outputs/recupero-c3")
LEDGER = "ad434bd90d1e2cff011a68dd0ac4b72271e0c20678ebdd1b362ee5696b64654a"
TRAIN = ["mv-sv-t-"+c for c in CELLE]
VAL = ["mv-sv-v-"+c for c in CELLE]
OPS = ["mv-sv-cpu","mv-sv-zero",*TRAIN,*VAL,"mv-sv-fine"]


def destinazione(c):
    return ROOT.parent/"runs"/S.nome(c)


def identita_ricetta(c,path,caricata,sha):
    r,cfg,digest = caricata
    dest = destinazione(c)
    esigi(re.fullmatch("[0-9a-f]{40}",sha)
          and path==S.file_ricetta(c) and not path.is_symlink() and digest==P.sha256_file(path)==S.SHA[c]
          and r["nome"]==dest.name and cfg["scala_lettori"]==S.scala(c)
          and cfg["inizializzazione"]["adapter_sha256"]==S.PESI
          and S.ricetta.percorsi(r,dict(OUTPUT_ROOT=str(ROOT.parent)))["destinazione"]==dest
          and S.T.carica_ricetta(path)==caricata, "identità ricetta o limite")


def argomenti(c,path,limite,caricata,sha):
    identita_ricetta(c,path,caricata,sha)
    esigi(type(limite) is int and limite==1024,"limite")
    dest = destinazione(c)
    esigi(dest.resolve()==dest and not dest.exists() and not dest.is_symlink(),"ripresa non autorizzata")


def legami(sha,ids,*,ops=OPS,firma=L.FIRMA,ledger=LEDGER,righe=1880,limite=1024):
    A.guardia.verifica(sha,ids)
    base = A.guardia.git("show","HEAD:runs/ledger.tsv")
    esigi(hashlib.sha256(base).hexdigest()==ledger and len(base.splitlines())==righe,"ledger")
    rows = Path("runs/ledger.tsv").read_bytes()[len(base):].decode().splitlines()
    links = {}
    for i,j in enumerate(ids):
        d = ROOT/j
        ix = d/"indice.json"
        digest = P.sha256_file(ix)
        note = f"sviluppo {limite} {sha} indice {digest} (uscita 0)"
        esigi(rows[i].split("\t")[1:]==[j,ops[i],"ok",note],"nota ledger "+j)
        x = leggi_json(ix)
        esigi(ix.resolve()==ix and x["ok"] is True and x["job"]==j and x["op"]==ops[i]
              and x["sha"]==sha and x["piano"]==firma and x["precedenti"]==links,"catena")
        esigi(x["files"]==prodotti(d),"prodotti "+j)
        links[j] = digest
    return links


def prodotti(d):
    result = {}
    for p in sorted(d.rglob("*")):
        esigi(p.resolve()==p,"alias")
        if p.is_file() and p!=d/"indice.json":
            result[str(p.relative_to(d))] = P.file_entry(p)
    return result


def ambiente(op,out,ids,ops):
    e = os.environ
    sha = e["C3_SHA"]
    esigi(op in ops and e["SLURM_JOB_NAME"]==op and len(ids)==ops.index(op) and
          re.fullmatch("[0-9a-f]{40}",sha) and e["SEED"]=="20261225" and
          out==ROOT/e["SLURM_JOB_ID"] and out.resolve()==out and Path(e["OUTPUT_ROOT"])==ROOT.parent and
          len(set([*ids,out.name]))==len(ids)+1 and all(re.fullmatch("[1-9][0-9]*",x) for x in [*ids,out.name])
          and e["HF_HUB_OFFLINE"]==e["TRANSFORMERS_OFFLINE"]=="1","job")
    gpu = op not in (ops[0],ops[-1])
    esigi(bool(e.get("SLURM_JOB_GPUS"))==gpu,"GPU")
    if gpu:
        esigi(torch.cuda.device_count()==1 and "H100 NVL" in torch.cuda.get_device_name(),"H100 NVL")
        print(A.caricamento.gpu(),flush=True)
    return sha


def verifica(op,out,ids):
    sha = ambiente(op,out,ids,OPS)
    links = legami(sha,ids)
    A.assenti()
    S.celle(ROOT)
    if ids:
        S.zero(ROOT)
        S.confronta_prefisso(ROOT,ROOT/ids[0])
        cpu = ROOT/ids[0]
        esigi(leggi_json(cpu/"disegno.json")["firma"]==L.FIRMA,"firma CPU")
        for c in CELLE:
            S.certificato(cpu,c)
    print(op,out.name,sha,links,sys.executable,sys.version,torch.__version__,torch.version.cuda,flush=True)
    return sha,links


def prima(path,limite,caricata,job):
    e = os.environ
    op = e["SLURM_JOB_NAME"]
    esigi(op in TRAIN and job==e["SLURM_JOB_ID"],"training")
    c = op[-2:]
    ids = e["SV_PRIOR"].split(":")
    out = ROOT/job
    argomenti(c,path,limite,caricata,e["C3_SHA"])
    sha,links = verifica(op,out,ids)
    esigi(leggi_json(ROOT/ids[1]/(S.scala(c)+".json"))["basi"]==U.basi(ROOT),"zero")
    esigi(L.disegno(ROOT,ROOT,ROOT)[-1]==L.FIRMA,"disegno")
    out.mkdir()
    P.write_new_json(out/"avvio.json",dict(cella=c,sha=sha,precedenti=links,ricetta=S.SHA[c],
                     aggiornamenti_massimi=1024,esposizioni_massime=8192))


def autenticata(cpu,c,job):
    x = leggi_json(ROOT/job/"produzione.json")
    esigi(x["job"]==job and x["cella"]==c and x["ricetta"]==S.SHA[c] and
          x==U.produzione(ROOT,cpu,c,job),"produttore o supervisione")
    return x


def main(op,out,ids):
    start = time.monotonic()
    sha,links = verifica(op,out,ids)
    torch.manual_seed(0)
    if op in TRAIN:
        c = op[-2:]
        esigi(leggi_json(out/"avvio.json")==dict(cella=c,sha=sha,precedenti=links,ricetta=S.SHA[c],
              aggiornamenti_massimi=1024,esposizioni_massime=8192),"avvio")
        P.write_new_json(out/"produzione.json",U.produzione(ROOT,ROOT/ids[0],c,out.name))
    else:
        out.mkdir()
        cpu = ROOT/ids[0] if ids else out
        if not ids:
            esigi(shutil.disk_usage(ROOT).free>=8*1024**3,"spazio")
            for c in CELLE:
                argomenti(c,S.file_ricetta(c),1024,S.T.carica_ricetta(S.file_ricetta(c)),sha)
            S.riprendi_cpu(ROOT,out)
        disegno = L.prepara(ROOT,cpu,crea=not ids)
        print("disegno",L.FIRMA,"secondi preparazione",time.monotonic()-start,flush=True)
        if op==OPS[1]:
            Z.esegui(out,disegno,"puro",attese=U.basi(ROOT))
        elif op in VAL:
            c = op[-2:]
            x = autenticata(cpu,c,ids[2+CELLE.index(c)])
            Z.esegui(out,disegno,c,zero=ROOT/ids[1],produzione=x)
        elif op==OPS[-1]:
            for i,c in enumerate(CELLE):
                autenticata(cpu,c,ids[2+i])
            E.punteggio(ROOT,out,disegno,[ROOT/ids[1],*[ROOT/j for j in ids[6:]]])
    esigi(legami(sha,ids)==links,"mutazione")
    A.assenti()
    P.write_new_json(out/"indice.json",dict(job=out.name,op=op,sha=sha,ok=True,precedenti=links,
                     piano=L.FIRMA,files=prodotti(out),secondi=time.monotonic()-start))
    print("indice",out,P.sha256_file(out/"indice.json"),flush=True)


if __name__=="__main__":
    main(sys.argv[1],Path(sys.argv[2]),sys.argv[3:])
