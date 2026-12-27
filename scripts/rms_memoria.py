"""Catena offline dedicata alla calibrazione RMS. Nessuna destinazione scientifica."""
import hashlib
import os
from pathlib import Path
import re
import sys
import time

import torch

import rms_piano as R
import rms_rampa as V
from rms_piano import A, G, P, esigi, firma, leggi_json

OPERAZIONI = ("mv-rms-cpu","mv-rms-fisso","mv-rms-compatta","mv-rms-esplicita")
LEDGER = "8a00e3f88851b875ddd9512a7957f1af3c579e8f537bcb033c9bc99f05e962d6"
ROOT = Path("/home/lebone/vision_limite/outputs/recupero-c3")


def argomenti(op,out,ids,env):
    sha = env["C3_SHA"]
    esigi(op in OPERAZIONI and env["SLURM_JOB_NAME"]==op and len(ids)==OPERAZIONI.index(op)
          and re.fullmatch("[0-9a-f]{40}",sha) and env["SEED"]=="20261225", "operazione")
    esigi(all(re.fullmatch("[1-9][0-9]*",j) for j in [*ids,out.name]) and
          len(set([*ids,out.name]))==len(ids)+1 and out==ROOT/env["SLURM_JOB_ID"]
          and out.resolve()==out, "destinazione o dipendenze")
    esigi(bool(env.get("SLURM_JOB_GPUS"))==bool(ids) and all(
          env[k]=="1" for k in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE")), "risorse")
    return sha


def controlla(sha, ids):
    A.guardia.verifica(sha,ids)
    base = A.guardia.git("show","HEAD:runs/ledger.tsv")
    esigi(hashlib.sha256(base).hexdigest()==LEDGER and len(base.splitlines())==1875,"ledger iniziale")
    rows = Path("runs/ledger.tsv").read_bytes()[len(base):].decode().splitlines()
    ref = None
    links = {}
    for i,j in enumerate(ids):
        folder = ROOT/j
        op = OPERAZIONI[i]
        note = " ".join(["recupero C3",sha,"scripts/rms_memoria.py",op,str(folder),*ids[:i],"(uscita 0)"])
        esigi(rows[i].split("\t")[1:]==[j,op,"ok",note],"riga ledger")
        path = folder/"indice.json"
        esigi(path.resolve()==path, "percorso indice")
        idx = leggi_json(path)
        if i==0:
            ref = idx["piano"]
        esigi(idx["precedenti"]==links and idx["piano"]==ref and idx["ok"] is True and
              idx["storico"]=={**{k:v[2] for k,v in R.S.D.CATENA.items()},**R.INDICI}, "legami")
        esigi(set(idx["files"])=={p.name for p in folder.iterdir()}-{"indice.json"}
              and all((folder/n).resolve()==folder/n and Path(n).name==n for n in idx["files"]), "percorsi")
        links[j] = A.controlla_job(ROOT,j,op,sha)
        esigi(firma(leggi_json(folder/"piano.json"))==ref,"piano del produttore")
        count = idx["contatori"]
        cells = 2 if i>=2 else 0
        esigi(count["update"]==count["backward"]==416*cells and count["greedy"]==24*cells
              and count["decode"]<=count["prenotati"]==384*cells, "conto precedente")
        if i==1:
            for sup in A.SUP:
                for mode in R.SCALE[sup]:
                    x = leggi_json(folder/f"{sup}-{mode}.json")
                    esigi(x["stato"]["file"]["sha256"]==R.S.D.STREAM[sup] and len(x["righe"])==12
                          and x["passo"]==16 and (x["scala"],x["supervisione"])==(mode,sup)
                          and all(mode=="rms" or row["sha"]==row["chiusi"] for row in x["righe"]), "fisso")
        if i==2:
            for mode in R.SCALE["compatta"]:
                esigi(len(A.leggi(folder/f"passi-{mode}.jsonl"))==416 and
                      leggi_json(folder/f"ripristino-{mode}.json")["stato"]==
                      leggi_json(folder/"iniziale.json")["stato"], "ripristino compatta")
    return links,ref


def main(op,out,ids):
    start = time.monotonic()
    sha = argomenti(op,out,ids,os.environ)
    links,ref = controlla(sha,ids)
    A.assenti()
    out.mkdir()
    if ids:
        esigi(torch.cuda.device_count()==1 and "H100 NVL" in torch.cuda.get_device_name(), "H100 NVL")
        print(A.caricamento.gpu())
    print(op,out.name,sha,links,sys.executable,sys.version,torch.__version__,torch.version.cuda,
          A.L.D.pilota.versioni_librerie(),flush=True)
    torch.manual_seed(0)
    proc = A.caricamento.processore("siglip2",list(A.memoria.SITI))
    plan,assets = R.prepara(ROOT,proc)
    digest = firma(plan)
    esigi(not ids or digest==ref, "divergenza CPU")
    P.write_new_json(out/"piano.json",plan)
    esigi(leggi_json(out/"piano.json")==plan, "rilettura piano")
    print("piano",digest,flush=True)
    t = time.monotonic()
    sup = op.split("-")[-1] if len(ids)>=2 else None
    with (out/"prenotazioni.jsonl").open("x") as stream:
        reg = V.Registro(stream,sup)
        if op==OPERAZIONI[1]:
            V.Q.fisso(ROOT,out,plan,assets[2],reg)
        elif sup:
            V.coppia(ROOT,out,sup,plan,assets,reg)
        reg.salva()
    end = time.monotonic()
    esigi(controlla(sha,ids)==(links,ref) and firma(plan)==digest, "mutazione")
    A.assenti()
    files = {f.name:P.file_entry(f) for f in sorted(out.iterdir())}
    P.write_new_json(out/"indice.json",dict(op=op,job=out.name,sha=sha,ok=True,precedenti=links,files=files,
                     piano=digest,storico=plan["storico"],contatori=reg.totali(),preparazione=t-start,
                     esecuzione=end-t,chiusura=time.monotonic()-end,secondi=time.monotonic()-start))
    print("indice",out,P.sha256_file(out/"indice.json"),reg.totali(),flush=True)


if __name__=="__main__":
    main(sys.argv[1],Path(sys.argv[2]),sys.argv[3:])
