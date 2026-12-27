"""Catena autonoma, un solo tentativo per cella, dipendenze e provenienza bloccanti."""
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import torch

import continuazione_origini as O
from sviluppo_job import A, E, L, P, ROOT, S, U, Z, CELLE, esigi, leggi_json, ambiente, legami, prodotti

TRAIN = ["mv-cp-t-"+c for c in CELLE]
VAL = ["mv-cp-v-"+c for c in CELLE]
OPS = ["mv-cp-cpu",*TRAIN,*VAL,"mv-cp-fine"]


def catena(sha,ids):
    return legami(sha,ids,ops=OPS,firma=L.FIRMA_8192,ledger=O.LEDGER,righe=1901,limite=O.LIMITE)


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
        esigi(leggi_json(cpu/"disegno.json")["firma"]==L.FIRMA_8192 and
              S.leggi(cpu/"esteso.jsonl")==S.prefisso(ROOT,ROOT,O.LIMITE)[0],"piano CPU")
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
    permesso = leggi_json(cpu/c/"permesso.json")
    esigi(permesso["limite"]==limite,"limite del certificato")
    if sotto_lock:
        out.mkdir()
        P.write_new_json(out/"avvio.json",dict(permesso,precedenti=links,job=job,operazione=op,
                         impronta=S.T.impronta_file_adapter(dest/f"checkpoint/passo-{O.INIZIO:06d}"/S.PESI_FILE)))
    return Ripresa(permesso,S.leggi(cpu/"esteso.jsonl"))


class Ripresa:
    def __init__(self,permesso,lotti):
        self.inizio = permesso["inizio"]
        self.limite = permesso["limite"]
        self.tentativo = permesso["tentativo"]
        self.cella = permesso["cella"]
        self.lotti = lotti

    def __call__(self,step,names,examples,labels):
        esigi(self.inizio<=step<self.limite,"passo")
        x = self.lotti[step]
        esigi(list(names)==x["ids"],"ordine")
        S.controlla_label(examples,labels,x[self.cella[1]])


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
        esito = leggi_json(O.J.destinazione(c)/f"esito-{out.name}.json")
        esigi(avvio==dict(leggi_json(cpu/c/"permesso.json"),precedenti=links,job=out.name,operazione=op,
              impronta=esito["addestramento"]["impronta_addestrabili_iniziale"]),"avvio")
        P.write_new_json(out/"produzione.json",x)
    else:
        out.mkdir()
        if not ids:
            O.certifica(ROOT,cpu,sha)
        disegno = L.prepara(ROOT,cpu,crea=not ids,continua=True)
        print("Piano",L.FIRMA_8192,time.monotonic()-start,flush=True)
        if not ids:
            E.riuso(ROOT,disegno[3],U.basi(ROOT),ROOT)
        elif op in VAL:
            c = op[-2:]
            x = autenticata(cpu,c,ids,sha)
            Z.esegui(out,disegno,c,zero=ROOT/"33588",produzione=x)
        else:
            for c in CELLE:
                x = autenticata(cpu,c,ids,sha)
                valutazione = ROOT/ids[5+CELLE.index(c)]
                esigi(leggi_json(valutazione/"avvio-valutazione.json")==
                      {k:x["checkpoint"][k] for k in ("4096","8192")},"selezione valutata")
            E.chiudi(ROOT,out,disegno,[ROOT/j for j in ids[5:]],U.basi(ROOT))
    esigi(catena(sha,ids)==links,"mutazione")
    A.assenti()
    P.write_new_json(out/"indice.json",dict(job=out.name,op=op,sha=sha,ok=True,precedenti=links,
                     piano=L.FIRMA_8192,storico=O.FINE,files=prodotti(out),secondi=time.monotonic()-start))
    print("indice",out,P.sha256_file(out/"indice.json"),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="prima":
        path = Path(sys.argv[2])
        esigi(sys.argv[3:]==["--fino-al-passo",str(O.LIMITE),"--continua"],"CLI")
        r = S.T.carica_ricetta(path)
        prima(path,O.LIMITE,r,os.environ["SLURM_JOB_ID"],S.ricetta.percorsi(r[0])["destinazione"],False)
    else:
        main(sys.argv[1],Path(sys.argv[2]),sys.argv[3:])
