"""Catena autonoma, un solo tentativo per cella, dipendenze e provenienza bloccanti."""
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import torch

import continuazione_origini as O
from sviluppo_job import A, E, L, P, ROOT, S, U, Z, CELLE, esigi, leggi_json, ambiente, legami, prodotti

TRAIN = ["mv-ct-t-"+c for c in CELLE]
VAL = ["mv-ct-v-"+c for c in CELLE]
OPS = ["mv-ct-cpu",*TRAIN,*VAL,"mv-ct-fine"]


def catena(sha,ids):
    return legami(sha,ids,ops=OPS,firma=L.FIRMA_4096,ledger=O.LEDGER,righe=1891,limite=4096)


def verifica(op,out,ids):
    sha = ambiente(op,out,ids,OPS)
    links = catena(sha,ids)
    base = A.guardia.git("show","HEAD:runs/ledger.tsv")
    O.storico(ROOT,base)
    A.assenti()
    S.celle(ROOT)
    S.zero(ROOT)
    if ids:
        cpu = ROOT/ids[0]
        esigi(leggi_json(cpu/"disegno.json")["firma"]==L.FIRMA_4096 and
              S.leggi(cpu/"esteso.jsonl")==S.prefisso(ROOT,ROOT,4096)[0],"piano CPU")
        for c in CELLE:
            O.attestazione(ROOT,cpu,c,sha)
    print(op,out,sha,links,sys.executable,sys.version,torch.__version__,torch.version.cuda,flush=True)
    return sha,links


def prima(path,limite,caricata,job,dest,sotto_lock):
    e = os.environ
    op = e["SLURM_JOB_NAME"]
    esigi(op in TRAIN and job==e["SLURM_JOB_ID"],"operazione")
    c = op[-2:]
    ids = e["SV_PRIOR"].split(":")
    out = ROOT/job
    O.argomenti(c,path,limite,caricata,e["C3_SHA"],dest)
    sha,links = verifica(op,out,ids)
    cpu = ROOT/ids[0]
    x = O.origine(ROOT,c)
    O.prefissi(dest,cpu/c/"prima",x)
    esigi(x==O.attestazione(ROOT,cpu,c,sha) and not out.exists() and not out.is_symlink(),"avvio")
    if sotto_lock:
        out.mkdir()
        P.write_new_json(out/"avvio.json",dict(cella=c,sha=sha,precedenti=links,ricetta=S.SHA[c],
                         produttore=x["job"],inizio=1024,limite=4096,impronta=S.T.impronta_file_adapter(
                         dest/"checkpoint/passo-001024"/S.PESI_FILE)))
    return S.leggi(cpu/"esteso.jsonl")


def conclusione(job):
    ids = os.environ["SV_PRIOR"].split(":")
    main(os.environ["SLURM_JOB_NAME"],ROOT/job,ids)


def autenticata(cpu,c,ids,sha):
    job = ids[1+CELLE.index(c)]
    x = O.produzione(ROOT,cpu,c,job,sha)
    esigi(x==leggi_json(ROOT/job/"produzione.json"),"produttore "+c)
    return x


def main(op,out,ids):
    start = time.monotonic()
    sha,links = verifica(op,out,ids)
    cpu = ROOT/ids[0] if ids else out
    torch.manual_seed(0)
    if op in TRAIN:
        c = op[-2:]
        x = O.produzione(ROOT,cpu,c,out.name,sha)
        avvio = leggi_json(out/"avvio.json")
        esigi(avvio["precedenti"]==links and avvio["sha"]==sha and avvio["cella"]==c and
              avvio["produttore"]==O.PROD[c] and avvio["ricetta"]==x["ricetta"],"avvio")
        P.write_new_json(out/"produzione.json",x)
    else:
        out.mkdir()
        if not ids:
            O.certifica(ROOT,cpu,sha)
        disegno = L.prepara(ROOT,cpu,crea=not ids,continua=True)
        print("Piano",L.FIRMA_4096,time.monotonic()-start,flush=True)
        if not ids:
            E.riuso(ROOT,disegno[3],U.basi(ROOT))
        elif op in VAL:
            c = op[-2:]
            x = autenticata(cpu,c,ids,sha)
            Z.esegui(out,disegno,c,zero=ROOT/"33588",produzione=x)
        else:
            for c in CELLE:
                autenticata(cpu,c,ids,sha)
            E.chiudi(ROOT,out,disegno,[ROOT/j for j in ids[5:]],U.basi(ROOT))
    esigi(catena(sha,ids)==links,"mutazione")
    A.assenti()
    P.write_new_json(out/"indice.json",dict(job=out.name,op=op,sha=sha,ok=True,precedenti=links,
                     piano=L.FIRMA_4096,storico=O.CHIUSURA,files=prodotti(out),secondi=time.monotonic()-start))
    print("indice",out,P.sha256_file(out/"indice.json"),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="prima":
        path = Path(sys.argv[2])
        esigi(sys.argv[3:]==["--fino-al-passo","4096","--continua-4096"],"CLI")
        r = S.T.carica_ricetta(path)
        prima(path,4096,r,os.environ["SLURM_JOB_ID"],S.ricetta.percorsi(r[0])["destinazione"],False)
    else:
        main(sys.argv[1],Path(sys.argv[2]),sys.argv[3:])
