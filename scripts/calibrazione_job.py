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
import backward_lotto as L
import r2_numeri as N
import r2_posizioni as R

from continuazioni_job import OPS,DURATE,LEDGER,PIANO,RIGHE
VIE = ("diretto","c3","memoria")
REGIMI = ("R0","R1","R2")
CPU = J.ROOT/"33655"
INDICE = "ad86d2c09c533a1b554d78085eb0ca5cd2a22d4fac68a4cd57fe2a9f20659eb4"


def controlla_job(via=None):
    e = os.environ
    op, sha, job = e["SLURM_JOB_NAME"], e["C3_SHA"], e["SLURM_JOB_ID"]
    ids = e["TR_PRIOR"].split(":")[1:]
    i = OPS.index(op)
    gpu = i in (3,4,5)
    esigi(e["SEED"]=="2026122902" and e["CONFIG_PATH"]=="config/continuazioni_v2.json","configurazione")
    esigi(i>=2 and (via is None or gpu and via["via"]==VIE[i-3]), "fase non autorizzata")
    esigi(Path.cwd()==ROOT.parents[1] and e["OUTPUT_ROOT"]==str(ROOT.parent) and
          e["RUN_PYTHON"]==sys.executable and e["HF_HUB_OFFLINE"]==e["TRANSFORMERS_OFFLINE"]=="1"
          and len(ids)==i and len(set(ids+[job]))==i+1 and all(j.isdigit() for j in ids+[job]), "ambiente")
    checkout()
    esigi(J.A.guardia.git("rev-parse","HEAD^{tree}").decode().strip()==e["R2_TREE"],"albero")
    links = J.legami(sha, ids, ops=OPS, firma=PIANO, ledger=LEDGER, righe=RIGHE, limite="preparazione-8471fb9")
    line = subprocess.check_output(["scontrol","show","job","-o",job], text=True)
    dati = dict(v.split("=",1) for v in line.split() if "=" in v)
    limiti = dict(Comment=sha,Partition="mat",Account="castelnuovo",QOS="castelnuovo_qos",
                  JobName=op,TimeLimit=f"{DURATE[i]//60:02}:{DURATE[i]%60:02}:00",Restarts="0",Requeue="0",WorkDir=str(Path.cwd()))
    tres = dict(t.split("=") for t in dati["AllocTRES"].split(","))
    esigi(all(dati[k]==v for k,v in limiti.items()) and tres["cpu"]=="8" and tres["mem"]=="96G" and
          int(tres.get("gres/gpu",0))==int(gpu) and int(e["SLURM_CPUS_PER_TASK"])==8, "assegnazione")
    if gpu:
        esigi(torch.cuda.device_count()==1 and "H100 NVL" in torch.cuda.get_device_name(), "GPU")
    if not gpu:
        esigi(not e.get("SLURM_JOB_GPUS") and not torch.cuda.is_initialized(), "job CPU")
    if via is not None:
        ammessi(links)
        ST.confronto(via,ricetta(via["via"],via["fase"],vincoli(links)),"permesso GPU")
    return links, dict(limiti, AllocTRES=dati["AllocTRES"])


def riserva(out, stime,root=ROOT):
    # La stessa allocazione diventa stato.pt con rename sullo stesso volume.
    totale = sum(stime.values())
    esigi(totale+C.dimensione(root) < 210*GIB and shutil.disk_usage(root).free > totale+4*GIB, "spazio")
    P.write_new_json(out/"stima.json", stime)
    for nome, n in stime.items():
        path = root/nome
        with path.open("xb") as f:
            os.posix_fallocate(f.fileno(), 0, n)
            os.fsync(f.fileno())
        s = path.stat()
        print("riserva", path, n, s.st_blocks*512, flush=True)
        esigi(s.st_size == n and s.st_blocks*512 >= n, "riserva non fisica")
    return C.dimensione(root)


def locale(prova,forma):
    esigi(prova["forma"]==list(forma) and prova["dtype"]=="torch.bfloat16" and
          prova["nodo"]=="BilineareBackward" and len(prova["prove"])==6 and
          all(v==prova["prove"][0] and len(v["dx"])==len(v["fp32"])==64 for v in prova["prove"])
          and all(len(prova[k])==64 for k in ("x","dy","forward","padding")),"prove locali")
    e = prova["errori"]
    esigi(e["canali"]==1152 and e["elementi"]==1152*256 and e["max_g"]>0 and
          0<=e["riga"]<=1e-12 and 0<=e["rapporto"]<=1,"accuratezza")


def ammetti(x,ref,torre):
    if x.get("incompatibile"):
        return False
    ST.confronto(ref["prima"],x["prima"],"origine")
    ST.confronto(x["prima"],x["dopo"],"stato finale")
    for k in ("ingressi","lr","ids"):
        ST.confronto(ref[k],x[k],k)
    esigi(x["passo"]==(8 if torre else 4) and x["t"]==([362,63,20,410] if torre else [99,58,326,374])
          and len(x["prove"])==(2 if torre else 1),"prove del lotto")
    if torre:
        y = x["strumentata"]
        esigi(len(y["forme"])==6 and any("upsample_bilinear2d_aa" in n for n in y["operatori"])
              and not any("upsample" in n.lower() and "backward" in n.lower() for n in y["operatori"]),"grafo")
        for p,s in zip(y["locali"],N.REALI,strict=True):
            locale(p,s)
    for p in x["prove"]:
        esigi(p["strict"] and not p["warn"] and p["ingressi"]==ref["ingressi"] and
              p["pesi"]==[m["peso"] for m in ref["micro"]] and len(p["loss"])==4
              and list(p["gradienti"])==list(ref["gradienti"]) and p["rng"],"lotto incompleto")
    return not torre or (x["prove"][0]==x["prove"][1] and x["prove"][0]["norma_tabella"]>0
                         and bool(x["prove"][0]["gradienti"][R.TABELLA]))


def vincoli(links):
    a,b = list(links)[:2]
    x = leggi_json(J.ROOT/b/"selezione.json")
    esigi(x["lotti"]==I.C.scegli(x["schede"]) and len(set(x["lotti"]))==24,"selezione")
    return dict(dati=a,piano=b,indici={j:links[j] for j in (a,b)},flusso=x["piano"],
                contratto=x["contratto"],selezione=x["selezione"],lotti=x["lotti"])


def ricetta(via,fase,v):
    h = None
    if fase=="R2":
        padre = ROOT/f"tecnica-{via}-R1"
        ST.confronto(leggi_json(padre/"ricetta.json"),S.candidato(via,"R1",v),"R1 della stessa catena")
        ck = ST.destinazione(padre,4)
        h = P.sha256_file(ck/"continuazione.json")
        esito, = padre.glob("esito-*-0-4.json")
        esigi(leggi_json(esito)["checkpoint"]==h and ST.ultimo(padre)[0]==ST.destinazione(padre,24),"bivio")
    return S.candidato(via,fase,v,h)


def storici():
    esigi(P.sha256_file(CPU/"indice.json")==INDICE and J.prodotti(CPU)==leggi_json(CPU/"indice.json")["files"],
          "origine 33655")
    ST.confronto(leggi_json(CPU/"integrita.json"),I.integrita(),"genitori")
    f = J.ROOT/"33690/comune.json"
    esigi(P.sha256_file(f.parent/"indice.json")=="9659154c77f90ab8cb2179b73c5faa208078a12f24051562bed9f637363bf4d9"
          and P.file_entry(f)==leggi_json(f.parent/"indice.json")["files"]["comune.json"],"33690")
    storico = set()
    for prova in leggi_json(f)["prove"]:
        forma = tuple(prova["forma"])
        locale(prova,forma)
        storico.add(forma)
    esigi(len(storico)==46,"copertura storica")
    return storico


def decisione(out,sha):
    """I permessi dipendono sia dalla catena che dai prodotti materiali."""
    f = out/"ammissione.json"
    ST.controlla(f)
    x = leggi_json(f)
    esigi(x["sha"]==sha and x["calendario"]==S.COMPRESSO and x["soglie"]==S.SOGLIE and
          x["vie"]==list(VIE) and x["regimi"]==list(REGIMI) and x["griglie"] and
          x["spazio"]<210*GIB and x["genitori"]==INDICE,"ammissione")
    return x


def ammessi(links):
    out = J.ROOT/list(links)[2]
    x = decisione(out,os.environ["C3_SHA"])
    ST.confronto(x["vincoli"],vincoli(links),"indici ammessi")
    esigi(len(leggi_json(out/"stima.json"))==18 and x["spazio"]>=sum(leggi_json(out/"stima.json").values()),
          "prenotazioni")
    return x


def ammissione(out,links):
    esigi(not os.path.lexists(ROOT),"radice già presente")
    storico = storici()
    v = vincoli(links)
    a,b = J.ROOT/v["dati"],J.ROOT/v["piano"]
    import continuazioni_dati as B
    base,iniziali = B.A.pilota(J.ROOT)
    ST.confronto(B.verifica_v2(base,a,iniziali),leggi_json(a/"controlli.json"),"corpus")
    lotti = I.C.piano_v2(*(leggi(a/(n+".jsonl")) for n in ("geometrie","altri-train","testi-train")))
    esigi(lotti==leggi(b/"piano.jsonl"),"selezione riprodotta")
    identita = None
    for via in VIE:
        for fase in REGIMI[:2]:
            r = S.candidato(via,fase,v)
            path = out/(r["nome"]+".json")
            P.write_new_json(path,r)
            prep = T.prepara_ricetta(path)
            esigi(prep["rapporto"]["destinazione"]["stato"]=="nuova","destinazione")
            piano = prep["piano"].identita()
            if identita is None:
                identita = piano
            ST.confronto(identita,piano,"calibrazione comune")
    griglie = {tuple(g) for row in leggi(b/"per-id.jsonl") for g in row["griglie"]}
    with L.stretta():
        prove = [N.verifica(*N.ingressi(forma,"cpu",32),lambda *a:None) for forma in sorted(griglie-storico)]
    P.write_new_json(out/"griglie-cpu.json",prove)
    P.write_new_json(out/"scenario-cpu.json",dict(S.SCENARIO,
        lr=[dict(durata=n,salita=w,fattori=[T.lr_lambda(dict(schedule="coseno",warmup_passi=w),n)(i)
                                         for i in range(n+1)]) for n,w in [(1024,51),(896,45)]]))
    stime = leggi_json(CPU/"stima.json")
    esigi(len(stime)==18 and not torch.cuda.is_initialized(),"stime")
    ROOT.mkdir()
    x = dict(vincoli=v,genitori=INDICE,sha=os.environ["C3_SHA"],calendario=S.COMPRESSO,soglie=S.SOGLIE,
             griglie=sorted(griglie),spazio=riserva(out,stime),vie=list(VIE),regimi=list(REGIMI),piano=identita)
    P.write_new_json(out/"ammissione.json",x)
    return decisione(out,x["sha"])


def conto(ids):
    eventi = leggi(ROOT/"operazioni.jsonl") if (ROOT/"operazioni.jsonl").exists() else []
    totali = Counter()
    for r in eventi:
        esigi(r["job"] in ids[3:] and r["n"] in (1,2) and r["tipo"] in ("aggiornamenti","decode"),"contabilità")
        totali[r["tipo"]] += r["n"]
    esigi(all(n<=C.LIMITI[t] for t,n in totali.items()),"tetti")
    return dict(totali)


def comune(a,b,torre):
    """Firme integrali sulle coordinate condivise, misure distinte per fase."""
    ST.confronto(a["ingressi"],b["ingressi"],"lotto")
    if torre:
        for k in ("loss","micro"):
            ST.confronto(a[k],b[k],k)
    out = {}
    for fase in ("gradienti","tagli"):
        esigi(a[fase].keys()<b[fase].keys(),"insieme comune")
        out[fase] = [k for k in a[fase] if a[fase][k]!=b[fase][k]]
    x,y = a["dopo"]["stato"],b["dopo"]["stato"]
    for k in ("master","gruppi"):
        out[k] = [n for n in x[k] if x[k][n]!=y[k][n]]
    out["cast"] = [n for n in x["master"] if a["dopo"]["pesi"][n]!=b["dopo"]["pesi"][n]]
    out["norme"] = {k:[a["gruppi"][k]["norma"],b["gruppi"][k]["norma"]] for k in a["gruppi"]}
    if torre or not out["gradienti"]:
        esigi(not any(out[k] for k in ("gradienti","tagli","master","cast","gruppi")),"discordanza comuni")
    return out


def riepilogo(via,fase,v,pesante=False):
    r = ricetta(via,fase,v)
    run = ROOT/r["nome"]
    ST.confronto(leggi_json(run/"ricetta.json"),r,"ricetta")
    prep = I.leggi_v2(via,J.ROOT/v["dati"],J.ROOT/v["piano"])
    pn = prep["piano"]
    C.controlla_registri(run,pn,fase,24)
    inizio = 4 if fase=="R2" else 0
    meta = inizio+4
    def esito(a,b):
        f, = run.glob(f"esito-*-{a}-{b}.json")
        return leggi_json(f)
    init,rip,fine = esito(inizio,meta),esito(meta,24),esito(24,24)
    rif = leggi_json(run/"riferimento.json")
    ST.confronto(leggi_json(Path(rip["ripresa"]["path"])),rif,"parità")
    esigi(rip["parita_bit"]==meta+1 and rip["finestra"]>0 and
          rip["sha_riferimento"]==P.sha256_file(run/"riferimento.json"),"ripresa")
    firme = {}
    for passo,prima,dopo in [(meta,init,rip),(24,rip,fine)]:
        ck = ST.destinazione(run,passo)
        h = prima["checkpoint"]
        esigi(h==dopo["origine"]==P.sha256_file(ck/"continuazione.json"),"manifesto")
        x = ST.verifica(ck,h) if pesante else leggi_json(ck/"continuazione.json")
        ST.confronto(x["extra"]["imposti"],dopo["imposti"],"logit")
        esigi(x["prefisso"]==P.sha256_text(ST.prefisso(pn,fase,passo)) and
              x["extra"]["numerica"]==r["numerica"],"prefisso")
        firme[str(passo)] = dict(manifesto=h,stato=x["sha256"],byte=x["byte"])
    passi = leggi(run/"passi.jsonl")
    esigi(len(passi)==24-inizio and all(any(p["gruppi"][k]["norme"][3]>0 for p in passi)
          for k in init["ordine"]),"gruppo immobile")
    for p in passi:
        j = p["passo"]
        esigi(p["lotto"]==v["lotti"][j] and p["token_supervisionati"]==
              sum(prep["stats"][i]["utili"] for i in p["ids"]),"token")
        for k,g in p["gruppi"].items():
            torre = k=="siglip2"
            lr = r["addestramento"]["basi"][k][0] if k in ("violetto","siglip2") else (6e-4 if k=="normuon" else 5e-5)
            esigi(g["lr"]==lr*T.lr_lambda(dict(schedule="coseno",warmup_passi=4),20 if torre else 24)(
                  j-4 if torre else j),"LR applicato")
    return dict(firme=firme,passi=len(passi),secondi=rip["finestra"],parita=rip["parita_bit"],
                file={str(p.relative_to(run)):P.sha256_file(p) for p in run.rglob("*")
                      if p.is_file() and p.name!="stato.pt"})


def confronti(via):
    def apri(fase):
        f, = (ROOT/f"tecnica-{via}-{fase}").glob("esito-*-0-4.json" if fase!="R2" else "esito-*-4-8.json")
        return leggi_json(f)["apertura_gruppi"]
    r1 = leggi_json(ROOT/f"tecnica-{via}-R1/riferimento.json")
    r1["gruppi"] = leggi(ROOT/f"tecnica-{via}-R1/passi.jsonl")[4]["gruppi"]
    return dict(primo=comune(apri("R0"),apri("R1"),False),quinto=comune(r1,apri("R2"),True))


def completa(links,out):
    x = ammessi(links)
    ids = list(links)
    via = VIE[len(ids)-3]
    v = x["vincoli"]
    esigi(conto(ids).get("aggiornamenti",0)==71*(len(ids)-3),"avanzamento o reinvio")
    for nome,byte in leggi_json(J.ROOT/ids[2]/"stima.json").items():
        if nome.startswith("tecnica-"+via+"-"):
            ST.controlla(ROOT/nome)
            s = (ROOT/nome).stat()
            esigi(s.st_size==byte and s.st_blocks*512>=byte,"riserva "+nome)
    risultati = {}
    for fase in REGIMI:
        r = ricetta(via,fase,v)
        path = ROOT/(r["nome"]+".json")
        P.write_new_json(path,r)
        for n in [*r["addestramento"]["salvataggi"],24]:
            cmd = [sys.executable,"-u","-B","scripts/pilota1_addestramento.py","ricetta",str(path),
                   "--fino-al-passo",str(n)]
            print(cmd,flush=True)
            rc = subprocess.run(cmd).returncode
            esigi(rc==0,"arresto tecnico "+r["nome"]+" codice "+str(rc))
        risultati[fase] = riepilogo(via,fase,v)
        P.write_new_json(out/(fase+".json"),risultati[fase])
    risultati["confronti"] = confronti(via)
    risultati["operazioni"] = conto(ids+[out.name])
    esigi(risultati["operazioni"]["aggiornamenti"]==71*(len(ids)-2),"operazioni")
    return risultati


def finale(links):
    x = ammessi(links)
    storici()
    ids = list(links)
    totale = conto(ids)
    esigi(totale["aggiornamenti"]==213 and totale["decode"]<=1024,"budget")
    for via,job in zip(VIE,ids[3:],strict=True):
        stats = leggi_json(J.ROOT/job/"indice.json")["stats"]
        for fase in REGIMI:
            ST.confronto(stats[fase],riepilogo(via,fase,x["vincoli"],True),via+" "+fase)
        ST.confronto(stats["confronti"],confronti(via),"comuni")
    return dict(operazioni=totale,byte=C.dimensione(ROOT),ammissione=x)


def main():
    start = time.perf_counter()
    op,sha = os.environ["SLURM_JOB_NAME"],os.environ["C3_SHA"]
    out = J.ROOT/os.environ["SLURM_JOB_ID"]
    links,risorse = controlla_job()
    out.mkdir()
    ambiente = dict(albero=os.environ["R2_TREE"],metodo=R.sorgente(),nodo=platform.node(),python=platform.python_version(),
                    torch=str(torch.__version__),transformers=transformers.__version__,cuda=torch.version.cuda,
                    interprete=sys.executable)
    print(sha,op,risorse,ambiente,flush=True)
    esigi(ambiente["torch"]=="2.11.0+cu129" and ambiente["transformers"]=="5.6.2","build")
    with C.ricetta.esclusiva(ROOT,out.name):
        if op==OPS[2]:
            stats = ammissione(out,links)
        elif op==OPS[6]:
            stats = finale(links)
        else:
            stats = completa(links,out)
        C.dimensione(ROOT)
    esigi(controlla_job()==(links,risorse),"mutazione")
    P.write_new_json(out/"indice.json",dict(job=out.name,op=op,sha=sha,ok=True,precedenti=links,
        piano=PIANO,slurm=risorse,files=J.prodotti(out),stats=stats,ambiente=ambiente,
        secondi=time.perf_counter()-start))


if __name__=="__main__":
    main()
