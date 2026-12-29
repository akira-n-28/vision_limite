"""Regia offline di verifica. Ogni tentativo GPU è un processo del trainer comune."""
from collections import Counter
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import torch
import transformers

import pilota1_addestramento as T
import calibrazione_trainer as C
from calibrazione_trainer import ROOT, I, P, S, ST, D, GIB, leggi_json, leggi, esigi
from matrice_catena import checkout
import sviluppo_job as J

OPS = ["mv-bw-origini", "mv-bw-diagnosi", "mv-bw-integrita"]
DURATE = [18, 30, 18]
LEDGER = "0f6e55b0765f31f337ad380644fe7dff789e120b13a1afad2aeba514a103b49b"
PIANO = "82b0aa2291f0af413326c5ff8565d9a65c97122af742c2c5f3b0ed97aa362007"


def controlla_job(via=None):
    e = os.environ
    op, sha, job = e["SLURM_JOB_NAME"], e["C3_SHA"], e["SLURM_JOB_ID"]
    ids = e["TR_PRIOR"].split(":")[1:]
    i = OPS.index(op)
    gpu = i == 1
    esigi(via is None, "via")
    esigi(Path.cwd()==ROOT.parents[1] and e["OUTPUT_ROOT"]==str(ROOT.parent) and
          e["RUN_PYTHON"]==sys.executable and e["HF_HUB_OFFLINE"]==e["TRANSFORMERS_OFFLINE"]=="1"
          and len(ids)==i and len(set(ids+[job]))==i+1 and all(j.isdigit() for j in ids+[job]), "ambiente")
    checkout()
    links = J.legami(sha, ids, ops=OPS, firma=PIANO, ledger=LEDGER, righe=1946, limite="backward-57d61b9")
    line = subprocess.check_output(["scontrol","show","job","-o",job], text=True)
    dati = dict(v.split("=",1) for v in line.split() if "=" in v)
    limiti = dict(Comment=sha,Partition="mat",Account="castelnuovo",QOS="castelnuovo_qos",
                  JobName=op,TimeLimit=f"00:{DURATE[i]}:00",Restarts="0",Requeue="0",WorkDir=str(Path.cwd()))
    tres = dict(t.split("=") for t in dati["AllocTRES"].split(","))
    esigi(all(dati[k]==v for k,v in limiti.items()) and tres["cpu"]=="8" and tres["mem"]=="96G" and
          int(tres.get("gres/gpu",0))==int(gpu) and int(e["SLURM_CPUS_PER_TASK"])==8, "assegnazione")
    if gpu:
        esigi(torch.cuda.device_count()==1 and "H100 NVL" in torch.cuda.get_device_name(), "GPU")
    if not gpu:
        esigi(not e.get("SLURM_JOB_GPUS") and not torch.cuda.is_initialized(), "job CPU")
    return links, dict(limiti, AllocTRES=dati["AllocTRES"])


def riserva(out, stime):
    # La stessa allocazione diventa stato.pt con rename sullo stesso volume.
    totale = sum(stime.values())
    esigi(totale < 136*GIB and shutil.disk_usage(ROOT).free > totale+4*GIB, "spazio")
    P.write_new_json(out/"stima.json", stime)
    for nome, n in stime.items():
        path = ROOT/nome
        with path.open("xb") as f:
            os.posix_fallocate(f.fileno(), 0, n)
            os.fsync(f.fileno())
        s = path.stat()
        print("riserva", path, n, s.st_blocks*512, flush=True)
        esigi(s.st_size == n and s.st_blocks*512 >= n, "riserva non fisica")
    return C.dimensione(ROOT)


CPU = J.ROOT/"33655"
INDICE = "ad86d2c09c533a1b554d78085eb0ca5cd2a22d4fac68a4cd57fe2a9f20659eb4"
STORICO = ROOT.parent/"tecnica-9e18747"
FINALE = "9121515bf52ece47bad09fdd7586414f516e6e4059eb539c9a82cbaceb868ff5"
CELLE = [("diretto","R2",8),("memoria","R0",4),("c3","R2",8),("memoria","R1",4),("memoria","R2",8)]
PREFISSI = [("diretto","R1",4),("c3","R1",4)]


def indice():
    ix = J.ROOT/"33672/indice.json"
    ST.controlla(ix)
    esigi(P.sha256_file(ix)==FINALE,"33672")
    x = leggi_json(ix)
    esigi(x["sha"]=="13cd32fd070155d38cb1f866dd332de3eb81deb8" and x["job"]=="33672"
          and x["ok"] and x["piano"]==PIANO,"produttore")
    return x["stats"]


def origine(via,fase,step,pn):
    dati = indice()[via][fase]
    run = STORICO/f"tecnica-{via}-{fase}"
    ck = ST.destinazione(run,step)
    h = dati["firme"][str(step)]
    for n,sha in dati["file"].items():
        ST.controlla(run/n)
        esigi(P.sha256_file(run/n)==sha,n)
    esigi(pn.identita()["sha256_piano_tsv"]==PIANO==dati["file"]["piano.tsv"] and
          P.sha256_file(ck/"continuazione.json")==h,"piano o manifesto")
    m = leggi_json(ck/"continuazione.json")
    esigi((via,fase,step)==(m["via"],m["fase"],m["passo"]) and m["file"]==ST.metadati(run)
          and m["prefisso"]==P.sha256_text(ST.prefisso(pn,fase,step)),"identità")
    C.controlla_registri(run,pn,fase,dati["fisici"]+4*int(fase=="R2"))
    righe = (run/"passi.jsonl").read_bytes().splitlines(keepends=True)
    esigi(P.sha256_text(b"".join(righe[:step-4*int(fase=="R2")]).decode())==m["extra"]["passi"],"passi")
    if (via,fase,step) in CELLE:
        a = leggi_json(run/"riferimento.json")
        b = leggi_json(run/"parita-negativa.json")
        esigi(b["passo"]==step+1 and b["riferimento"]==dati["file"]["riferimento.json"]
              and b["diversi"] and m["firma"]==a["prima"]==b["prova"]["prima"], "arresto storico")
        for n in ("micro","ingressi","lr","loss","ids"):
            ST.confronto(a[n],b["prova"][n],n)
        esigi([r["token_supervisionati"] for r in a["micro"]]==
              ([362,63,20,410] if step==8 else [99,58,326,374]),"t/T")
    return ck,h


def controllo():
    esigi(P.sha256_file(CPU/"indice.json")==INDICE and J.prodotti(CPU)==leggi_json(CPU/"indice.json")["files"],
          "origine 33655")
    ST.confronto(leggi_json(CPU/"integrita.json"),I.integrita(),"genitori")
    origini = {}
    for via,fase,step in CELLE+PREFISSI:
        path = STORICO/f"tecnica-{via}-{fase}/ricetta.json"
        prep = T.prepara_ricetta(path)
        ck,h = origine(via,fase,step,prep["piano"])
        x = ST.verifica(ck,h)
        ST.confronto(prep["padre"],x["extra"]["padre"],"padre")
        origini[ck.parents[1].name] = dict(passo=step,manifesto=h,stato=x["sha256"],byte=x["byte"])
        print(ck,origini[ck.parents[1].name],flush=True)
    esigi(not torch.cuda.is_initialized(),"CPU")
    return dict(origini=origini,indice=FINALE,ingresso=INDICE)


def figlio(out,via,fase,tipo):
    import backward_lotto as L
    controlla_job()
    step = next(s for v,f,s in CELLE if (via,fase)==(v,f))
    prep = T.prepara_ricetta(STORICO/f"tecnica-{via}-{fase}/ricetta.json")
    ck,h = origine(via,fase,step,prep["piano"])
    try:
        risultato = L.diagnosi(T,prep,ck,h,out,tipo)
    except RuntimeError as errore:
        if not any(k in str(errore) for k in ("deterministic implementation","CUBLAS_WORKSPACE_CONFIG")):
            raise
        print("Rifiuto determinismo",str(errore),flush=True)
        risultato = dict(ok=False,errore=str(errore))
    P.write_new_json(out/f"{via}-{fase}-{tipo}.json",risultato)


def diagnosi(out):
    def esegui(cella,tipo):
        via,fase,_ = cella
        cmd = [sys.executable,"-u","-B",__file__,via,fase,tipo]
        print(cmd,flush=True)
        subprocess.run(cmd,check=True)
        return leggi_json(out/f"{via}-{fase}-{tipo}.json")
    stats = {}
    for c in CELLE[:2]:
        stats["-".join(c[:2])] = esegui(c,"base")
    for c in CELLE[:2]:
        esegui(c,"lettura")
    for c in CELLE[2:]:
        richieste = ["memoria-R0"] if c[0]=="memoria" else []
        if c[1]=="R2":
            richieste.append("diretto-R2")
        if all(stats[n]["ok"] for n in richieste):
            stats["-".join(c[:2])] = esegui(c,"trasferimento")
    return stats


def main():
    start = time.perf_counter()
    op,sha = os.environ["SLURM_JOB_NAME"],os.environ["C3_SHA"]
    out = J.ROOT/os.environ["SLURM_JOB_ID"]
    links,risorse = controlla_job()
    if len(sys.argv)>1:
        esigi(op==OPS[1] and out.is_dir(),"figlio")
        figlio(out,*sys.argv[1:])
        return
    out.mkdir()
    ambiente = dict(nodo=platform.node(),python=platform.python_version(),torch=str(torch.__version__),
                    transformers=transformers.__version__,cuda=torch.version.cuda,interprete=sys.executable)
    print(sha,op,risorse,ambiente,flush=True)
    esigi(ambiente["torch"]=="2.11.0+cu129" and ambiente["transformers"]=="5.6.2","build")
    if op==OPS[0]:
        ROOT.mkdir()
        stats = controllo()
        P.write_new_json(ROOT/"piano.json",dict(stats,sha=sha,piano=PIANO,limiti=C.LIMITI))
    else:
        C.dimensione(ROOT)
        base = leggi_json(J.ROOT/next(iter(links))/"indice.json")["stats"]
        ST.confronto(leggi_json(ROOT/"piano.json"),dict(base,sha=sha,piano=PIANO,limiti=C.LIMITI),"permesso")
        if op==OPS[1]:
            with C.ricetta.esclusiva(ROOT,out.name):
                stats = diagnosi(out)
        else:
            stats = controllo()
            ST.confronto(base,stats,"integrità finale")
            conto = Counter()
            for e in leggi(ROOT/"operazioni.jsonl"):
                esigi(e["job"]==list(links)[1] and e["n"]>0,"operazione")
                conto[e["tipo"]] += e["n"]
            esigi(not conto["aggiornamenti"] and all(n<=C.LIMITI[k] for k,n in conto.items()),"tetti")
            stats.update(operazioni=conto,byte=C.dimensione(ROOT))
    print("Esiti",stats,flush=True)
    esigi(controlla_job()==(links,risorse),"mutazione")
    P.write_new_json(out/"indice.json",dict(job=out.name,op=op,sha=sha,ok=True,precedenti=links,
        piano=PIANO,slurm=risorse,files=J.prodotti(out),stats=stats,ambiente=ambiente,
        secondi=time.perf_counter()-start))


if __name__=="__main__":
    main()
