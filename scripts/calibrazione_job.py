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
import r2_diagnosi as Q
import r2_numeri as N
import r2_posizioni as R

OPS = ["mv-r2-controllo","mv-r2-diagnosi","mv-r2-spazio","mv-r2-copie","mv-r2-finale"]
DURATE = [16,30,9,75,24]
LEDGER = "6dfab498610035a904587856201a9d1259cdfc0721f37aec738788d3ac17aea1"
PIANO = "82b0aa2291f0af413326c5ff8565d9a65c97122af742c2c5f3b0ed97aa362007"


def controlla_job(via=None):
    e = os.environ
    op, sha, job = e["SLURM_JOB_NAME"], e["C3_SHA"], e["SLURM_JOB_ID"]
    ids = e["TR_PRIOR"].split(":")[1:]
    i = OPS.index(op)
    gpu = i in (1,3)
    esigi(via is None or op==OPS[3], "fase non autorizzata")
    esigi(Path.cwd()==ROOT.parents[1] and e["OUTPUT_ROOT"]==str(ROOT.parent) and
          e["RUN_PYTHON"]==sys.executable and e["HF_HUB_OFFLINE"]==e["TRANSFORMERS_OFFLINE"]=="1"
          and len(ids)==i and len(set(ids+[job]))==i+1 and all(j.isdigit() for j in ids+[job]), "ambiente")
    checkout()
    esigi(J.A.guardia.git("rev-parse","HEAD^{tree}").decode().strip()==e["R2_TREE"],"albero")
    links = J.legami(sha, ids, ops=OPS, firma=PIANO, ledger=LEDGER, righe=1954, limite="r2-e0abdbb")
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
        permessi = ammessi(links)
        nome = via["via"]+"-"+via["fase"]
        esigi(nome in permessi and via["numerica"]==permessi[nome]["politica"],"cella non autorizzata")
        esigi(via==S.r2(via["via"]) and via["bivio"]==permessi[nome]["bivio"],"bivio non autorizzato")
    return links, dict(limiti, AllocTRES=dati["AllocTRES"])


def riserva(out, stime):
    # La stessa allocazione diventa stato.pt con rename sullo stesso volume.
    totale = sum(stime.values())
    esigi(totale+C.dimensione(ROOT) < 110*GIB and shutil.disk_usage(ROOT).free > totale+4*GIB, "spazio")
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
STRETTA = ROOT.parent/"tecnica-57d61b9"
RECENTE = "e1c062ff77b7026015d12e59fd109b803b1774ed805fc2b398bd7e9c1a639136"
CELLE = [(v,"R2",8) for v in S.BIVI]
PREFISSI = [(v,"R1",4) for v in S.BIVI]


def indice(memoria=False):
    j,h,rev = (("33680",RECENTE,"62a2c6c5ea8805547b5fcc443bdaa856e5b47131") if memoria else
               ("33672",FINALE,"13cd32fd070155d38cb1f866dd332de3eb81deb8"))
    ix = J.ROOT/j/"indice.json"
    ST.controlla(ix)
    esigi(P.sha256_file(ix)==h,j)
    x = leggi_json(ix)
    esigi(x["sha"]==rev and x["job"]==j and x["ok"] and x["piano"]==PIANO,"produttore")
    return x["stats"]


def genitore(via):
    base = STRETTA if via=="memoria" else STORICO
    return base/f"tecnica-{via}-R1"


def origine(via,fase,step,pn):
    esigi((via,fase,step) in CELLE+PREFISSI,"origine non prevista")
    dati = (indice(True)["celle"]["memoria-R1"] if (via,fase)==("memoria","R1") else indice()[via][fase])
    run = genitore(via) if fase=="R1" else STORICO/f"tecnica-{via}-R2"
    if fase=="R1":
        esigi(dati["firme"]["4"]==S.BIVI[via] and dati["fisici"]==24,"origine R1")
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
        path = (genitore(via) if fase=="R1" else STORICO/f"tecnica-{via}-R2")/"ricetta.json"
        prep = T.prepara_ricetta(path)
        ck,h = origine(via,fase,step,prep["piano"])
        x = ST.verifica(ck,h)
        ST.confronto(prep["padre"],x["extra"]["padre"],"padre")
        origini[ck.parents[1].name] = dict(passo=step,manifesto=h,stato=x["sha256"],byte=x["byte"])
        print(ck,origini[ck.parents[1].name],flush=True)
    esigi(not torch.cuda.is_initialized(),"CPU")
    return dict(origini=origini,indice=FINALE,memoria=RECENTE,ingresso=INDICE)


def prepara(out):
    esigi(not os.path.lexists(ROOT),"radice già presente")
    dati = controllo()
    for via in S.BIVI:
        r = S.r2(via)
        path = out/(r["nome"]+".json")
        P.write_new_json(path,r)
        prep = T.prepara_ricetta(path)
        esigi(prep["rapporto"]["destinazione"]["stato"]=="nuova" and
              prep["piano"].identita()["sha256_piano_tsv"]==PIANO,"destinazione")
        N.copertura(prep)
    with Q.L.stretta():
        prove = [N.verifica(*N.ingressi(forma,"cpu",32),lambda *a:None) for forma,_ in N.copertura(prep)]
    P.write_new_json(out/"griglie-cpu.json",prove)
    ROOT.mkdir()
    P.write_new_json(ROOT/"piano.json",prep["piano"].identita())
    return dati


def figlio(out,via,fase):
    esigi(via in S.BIVI and (fase=="R2" or fase=="R1" and via!="memoria"),"diagnosi")
    prep = T.prepara_ricetta(STORICO/f"tecnica-{via}-{fase}/ricetta.json")
    ck,h = origine(via,fase,8 if fase=="R2" else 4,prep["piano"])
    Q.diagnosi(T,prep,ck,h,out)


def conto(ids):
    eventi = leggi(ROOT/"operazioni.jsonl")
    totali = Counter()
    for r in eventi:
        i = 1 if r["tipo"] in ("interpolazione","backward") else 3
        esigi(r["job"]==ids[i] and r["n"]>0,"contabilità")
        totali[r["tipo"]] += r["n"]
    esigi(all(n<=C.LIMITI[t] for t,n in totali.items()),"tetti")
    return totali


def diagnosi(out):
    P.write_new_json(out/"comune.json",Q.comuni(I.selezione("diretto")))
    for v,f,_ in CELLE+PREFISSI:
        if (v,f)==("memoria","R1"):
            continue
        cmd = [sys.executable,"-u","-B",__file__,v,f]
        print(cmd,flush=True)
        subprocess.run(cmd,check=True)
    return dict(operazioni=conto(["",out.name]))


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


def decisione(out,sha):
    def prodotto(nome):
        f = out/(nome+".json")
        ST.controlla(f)
        prodotti[nome] = P.sha256_file(f)
        return leggi_json(f)
    prodotti,permessi,esiti = {},{},{}
    comune = prodotto("comune")
    esigi(comune["sorgente"]==R.SORGENTE and len(comune["tempi"])==2,"metodo")
    for p,(forma,_) in zip(comune["prove"],N.copertura(I.selezione("diretto")),strict=True):
        locale(p,forma)
    piani = {via:I.selezione(via)["piano"] for via in S.BIVI}
    for via in S.BIVI:
        nome = via+"-R2"
        ok = {}
        for fase,p in (("R2",8),("R1",4)):
            ck,h = origine(via,fase,p,piani[via])
            rif = ck.parents[1]/"riferimento.json"
            if fase=="R1" and via=="memoria":
                prodotti["memoria-R1"] = P.sha256_file(rif)
                ok[fase] = indice(True)["celle"]["memoria-R1"]["parita"] is True
                continue
            x = prodotto("tecnica-"+via+"-"+fase)
            esigi(x["manifesto"]==h,"origine del lotto")
            ok[fase] = ammetti(x,leggi_json(rif),fase=="R2")
        r = S.r2(via)
        esiti[nome] = dict(verifiche=ok,bivio=r["bivio"],politica=r["numerica"])
        if all(ok.values()):
            permessi[nome] = esiti[nome]
    return dict(sha=sha,piano=PIANO,prodotti=prodotti,esiti=esiti,permessi=permessi)


def spazio(out,diag,sha):
    d = decisione(diag,sha)
    ST.confronto(d,leggi_json(diag/"decisione.json"),"decisione")
    stime = leggi_json(CPU/"stima.json")
    esigi(P.sha256_file(CPU/"indice.json")==INDICE and
          J.prodotti(CPU)==leggi_json(CPU/"indice.json")["files"],"stime")
    prenotazioni = {k:v for k,v in stime.items() if any(k.startswith("tecnica-"+n+"-") for n in d["permessi"])}
    esigi(len(prenotazioni)==2*len(d["permessi"]),"numero riserve")
    for nome in d["permessi"]:
        stato = leggi_json(ST.destinazione(STORICO/("tecnica-"+nome),8)/"continuazione.json")
        for passo in (8,24):
            esigi(prenotazioni[f"tecnica-{nome}-{passo}.riserva"]>stato["byte"],"stima insufficiente")
    return dict(byte=riserva(out,prenotazioni),decisione=P.sha256_file(diag/"decisione.json"),permessi=d["permessi"])


def ammessi(links):
    ids = list(links)
    diag = J.ROOT/ids[1]
    d = decisione(diag,os.environ["C3_SHA"])
    ST.confronto(d,leggi_json(diag/"decisione.json"),"autorizzazione")
    validato = leggi_json(J.ROOT/ids[2]/"indice.json")["stats"]
    esigi(validato["decisione"]==P.sha256_file(diag/"decisione.json") and
          validato["permessi"]==d["permessi"],"ammissione")
    return d["permessi"]


def riepilogo(nome,pesante=False):
    via,fase = nome.split("-")
    run = ROOT/("tecnica-"+nome)
    ric = leggi_json(run/"ricetta.json")
    ST.confronto(ric,S.r2(via),"ricetta")
    pn = I.selezione(via)["piano"]
    meta = 8 if fase=="R2" else 4
    off = meta-4
    arresto = (run/"parita-negativa.json").exists()
    fine = meta if arresto else 24
    C.controlla_registri(run,pn,fase,fine)
    esiti = [leggi_json(f) for f in run.glob("esito-*.json")]
    init, = [e for e in esiti if e["inizio"]==off and e["limite"]==meta]
    def verifica(passo,h):
        ck = ST.destinazione(run,passo)
        esigi(P.sha256_file(ck/"continuazione.json")==h,"digest")
        x = ST.verifica(ck,h) if pesante else leggi_json(ck/"continuazione.json")
        ST.confronto(x["extra"]["numerica"],ric["numerica"],"politica")
        return x
    x = verifica(meta,init["checkpoint"])
    if off:
        genitore_r1 = genitore(via)
        padre = ST.destinazione(genitore_r1,4)/"continuazione.json"
        esigi(P.sha256_file(padre)==ric["bivio"]==init["origine"] and
              init["bivio"]==dict(firma=leggi_json(padre)["firma"],momenti_torre=0),"bivio")
    q = init["quinto"]
    rif5 = leggi_json(genitore(via)/"riferimento.json")
    esigi(q["ingressi"]==rif5["ingressi"] and set(q["gradienti"])==set(q["dopo"]["stato"]["master"])
          and q["gradienti"][R.TABELLA] and q["dopo"]["stato"]["passo"]==5,"quinto")
    ref = leggi_json(run/"riferimento.json")
    ST.confronto(x["firma"],ref["prima"],"origine riferimento")
    firme = {str(meta):init["checkpoint"]}
    passi = leggi(run/"passi.jsonl")
    esigi(passi[0]["gruppi"]==q["gruppi"] and passi[0]["coefficiente"]==q["coefficiente"]
          and passi[0]["loss"]==q["loss"] and passi[0]["microbatch"]==q["micro"],"misure al 5")
    if not arresto:
        esigi(sum(p["token_supervisionati"] for p in passi)==16706 and
              sum(p["esempi"] for p in passi)==160,"consumi R2")
        rip, = [e for e in esiti if e["inizio"]==meta and e["limite"]==24]
        rilettura, = [e for e in esiti if e["inizio"]==24 and e["limite"]==24]
        firme["24"] = rip["checkpoint"]
        y = verifica(24,rip["checkpoint"])
        file = Path(rip["ripresa"]["path"])
        esigi(file.parent==run and rip["ripresa"]==P.file_entry(file) and rip["parita_bit"]==meta+1 and
              rip["sha_riferimento"]==P.sha256_file(run/"riferimento.json"),"firme della ripresa")
        ST.confronto(leggi_json(file),ref,"parità")
        ST.confronto(x["extra"]["imposti"],rip["imposti"],"intermedio")
        ST.confronto(y["extra"]["imposti"],rilettura["imposti"],"finale")
        esigi(sum(p["token_supervisionati"] for p in passi[-12:])==9974 and rip["finestra"]>0
              and sum(p["esempi"] for p in passi[-12:])==96,"finestra")
        for k in init["ordine"]:
            esigi(any(p["gruppi"][k]["norme"][3]>0 for p in passi),"gruppo immobile")
    else:
        C.verifica_arresto(run,pn,fase,via,meta,init["job"])
    return dict(firme=firme,passo=fine,fisici=len(passi),parita=not arresto,
                file={str(p.relative_to(run)):P.sha256_file(p) for p in run.rglob("*")
                      if p.is_file() and p.name!="stato.pt"})


def completa(links):
    permessi = ammessi(links)
    ids = list(links)
    riserve = leggi_json(J.ROOT/ids[2]/"stima.json")
    for n,byte in riserve.items():
        ST.controlla(ROOT/n)
        s = (ROOT/n).stat()
        esigi(s.st_size==byte and s.st_blocks*512>=byte,"riserva "+n)
    esigi(not conto(ids)["aggiornamenti"],"nessun reinvio")
    ST.confronto(dict(conto(ids)),leggi_json(J.ROOT/ids[1]/"indice.json")["stats"]["operazioni"],"budget diagnosi")
    risultati = {}
    for via in S.BIVI:
        nome = via+"-R2"
        if nome not in permessi:
            continue
        r = S.r2(via)
        ST.confronto(r["numerica"],permessi[nome]["politica"],nome)
        path = ROOT/(r["nome"]+".json")
        P.write_new_json(path,r)
        def esegui(n):
            cmd = [sys.executable,"-u","-B","scripts/pilota1_addestramento.py","ricetta",str(path),
                   "--fino-al-passo",str(n)]
            print(cmd,flush=True)
            return subprocess.run(cmd).returncode
        esigi(esegui(r["addestramento"]["salvataggi"][0])==0,"riferimento")
        rc = esegui(24)
        if rc==3:
            C.verifica_arresto(ROOT/r["nome"],I.selezione(via)["piano"],"R2",via,
                               r["addestramento"]["salvataggi"][0],os.environ["SLURM_JOB_ID"])
        else:
            esigi(rc==0 and esegui(24)==0,"ripresa e rilettura")
        risultati[nome] = riepilogo(nome)
    return risultati


def finale(links):
    ids = list(links)
    stats = controllo()
    fatti = leggi_json(J.ROOT/ids[3]/"indice.json")["stats"]
    permessi = ammessi(links)
    esigi(set(fatti)==set(permessi),"celle")
    ST.confronto(stats,leggi_json(J.ROOT/ids[0]/"indice.json")["stats"],"origini finali")
    for nome,dati in fatti.items():
        ST.confronto(dati,riepilogo(nome,True),nome)
    tot = conto(ids)
    esigi(tot["decode"]==sum(56 if r["parita"] else 40 for r in fatti.values()),"token imposti")
    esigi(tot["aggiornamenti"]==sum(r["fisici"]+1+int(not r["parita"]) for r in fatti.values()),
          "aggiornamenti")
    return dict(stats,operazioni=tot,celle=fatti,byte=C.dimensione(ROOT),
                registro=P.file_entry(ROOT/"operazioni.jsonl"))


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
    ambiente = dict(albero=os.environ["R2_TREE"],metodo=R.sorgente(),nodo=platform.node(),python=platform.python_version(),torch=str(torch.__version__),
                    transformers=transformers.__version__,cuda=torch.version.cuda,interprete=sys.executable)
    print(sha,op,risorse,ambiente,flush=True)
    esigi(ambiente["torch"]=="2.11.0+cu129" and ambiente["transformers"]=="5.6.2","build")
    if op==OPS[0]:
        stats = prepara(out)
    else:
        C.dimensione(ROOT)
        ids = list(links)
        with C.ricetta.esclusiva(ROOT,out.name):
            if op==OPS[1]:
                stats = diagnosi(out)
                P.write_new_json(out/"decisione.json",decisione(out,sha))
            elif op==OPS[2]:
                stats = spazio(out,J.ROOT/ids[1],sha)
            elif op==OPS[3]:
                stats = completa(links)
            else:
                stats = finale(links)
    print("Esiti",list(stats),flush=True)
    esigi(controlla_job()==(links,risorse),"mutazione")
    P.write_new_json(out/"indice.json",dict(job=out.name,op=op,sha=sha,ok=True,precedenti=links,
        piano=PIANO,slurm=risorse,files=J.prodotti(out),stats=stats,ambiente=ambiente,
        secondi=time.perf_counter()-start))


if __name__=="__main__":
    main()
