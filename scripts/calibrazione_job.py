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

OPS = ["mv-bw-controllo","mv-bw-math","mv-bw-spazio","mv-bw-copie","mv-bw-finale"]
DURATE = [14,22,9,80,18]
LEDGER = "32992f3a3d44846c6075b300ac5771f83093f432581631bec5ff2a1571376354"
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
    links = J.legami(sha, ids, ops=OPS, firma=PIANO, ledger=LEDGER, righe=1949, limite="backward-57d61b9")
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
        if via["fase"]=="R2":
            atteso = permessi[nome]["bivio"]
            if nome=="memoria-R2":
                genitore = ROOT/"tecnica-memoria-R1"
                esito, = genitore.glob("esito-*-0-4.json")
                esigi(leggi_json(esito)["job"]==job and not (genitore/"parita-negativa.json").exists(),
                      "R1 non verificato")
                atteso = leggi_json(esito)["checkpoint"]
            esigi(via["bivio"]==atteso,"bivio non autorizzato")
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
    esigi(tipo=="math","alternativa")
    risultato = L.diagnosi(T,prep,ck,h,out,tipo)
    P.write_new_json(out/f"{via}-{fase}-{tipo}.json",risultato)


DIAGNOSI = "f7b04c13caad13cb0edd12566816a65579762a8fb39230aec93774635041895c"
REV = "8c4a65fce8761f76477d2d3bd8aec1dfc362744b"
ORIGINI = {"33673":"7036f8112718e0777a1f6a802acad278e85c162d43af30e8f29612fdf32d6f16",
           "33674":DIAGNOSI,"33675":"23b410aaf1df1efb04ccaa0dbfc8c45b9442e66ffe4d89d28e1e77b6de1baa0f"}
ORDINE = [("diretto","R2"),("c3","R2"),("memoria","R0"),("memoria","R1"),("memoria","R2")]


def pregresso():
    precedenti = {}
    for j,h in ORIGINI.items():
        d = J.ROOT/j
        ST.controlla(d/"indice.json")
        esigi(P.sha256_file(d/"indice.json")==h,"identità "+j)
        ix = leggi_json(d/"indice.json")
        esigi(ix["precedenti"]==precedenti and ix["sha"]==REV and ix["job"]==j
              and ix["piano"]==PIANO and ix["ok"] and ix["files"]==J.prodotti(d),"prodotti "+j)
        precedenti[j] = h
    return ix["stats"]


def verifica_stretta(d):
    import backward_sdpa as B
    def storico(nome,sito):
        base = d/("tecnica-"+nome+"-base")
        def file(s):
            return leggi_json(d/(base.name+"-"+s+".json"))
        prova = file(sito+"-esito")
        x = file(sito+"-originale")
        y = prova["stretta"]
        c = file("coppie")["coppie"][prova["coppia"]]["siti"][sito]
        esigi(c["fissi"] and c["discordi"]==["dq"] and x["stesso_kernel"] and x["stessa_uscita"]
              and B.variabile(x) and "aten::_cudnn_attention_backward" in x["operatori"][-1]["operatori"]
              and all(B.criterio(x["prove"],y["prove"]).values()) and not B.variabile(y)
              and prova["ok"] and prova["causa"],"riscontro "+sito)
    storico("diretto-R2","24")
    esigi("upsample_bilinear2d_aa_backward_out_cuda" in leggi_json(d/"diretto-R2-base.json")["errore"],
          "causa del rifiuto")
    for n in ("27","39"):
        storico("memoria-R0",n)
    for fase,tipo in (("R0","base"),("R1","trasferimento")):
        pref = f"tecnica-memoria-{fase}-{tipo}-"
        x = leggi_json(d/(pref+"stretta.json"))
        esigi(x["uguali"] and len(x["prove"])==2 and x["prove"][0]==x["prove"][1]
              and x["ambiente"]["strict"] and not x["ambiente"]["warn"] and x["ambiente"]["workspace"] is None
              and leggi_json(d/(pref+"origine.json"))["prima"]==leggi_json(d/(pref+"fine.json"))["firma"],
              "stretta "+fase)
    for nome in ("memoria-R0","diretto-R2"):
        ST.confronto(*(leggi_json(d/f"tecnica-{nome}-{m}-imposti.json") for m in ("base","lettura")),"rilettura")


def conto(ids):
    eventi = leggi(ROOT/"operazioni.jsonl")
    totali = Counter()
    for r in eventi:
        esigi(r["job"] in ["33674",*ids] and r["n"]>0,"contabilità")
        totali[r["tipo"]] += r["n"]
    esigi(all(n<=C.LIMITI[t] for t,n in totali.items()),"tetti")
    return totali


def ricetta(via,fase,bivio=None):
    if fase=="R2" and via!="memoria":
        bivio = indice()[via]["R1"]["firme"]["4"]
    return S.tecnica(via,fase,"math" if fase=="R2" else "stretta",bivio)


def prepara(out):
    stats = pregresso()
    verifica_stretta(J.ROOT/"33674")
    dati = controllo()
    ST.confronto(dati["origini"],stats["origini"],"stati")
    ST.confronto(conto([]),stats["operazioni"],"pregresso")
    esigi(P.sha256_file(ROOT/"operazioni.jsonl")=="1b0694df8c096f60b44b949933583440d1d33df4d33602dfdbf9591b176a565b","impronta operazioni")
    for via,fase in ORDINE:
        r = ricetta(via,fase,"0"*64 if fase=="R2" else None)
        f = out/(r["nome"]+".json")
        P.write_new_json(f,r)
        prep = T.prepara_ricetta(f)
        esigi(prep["rapporto"]["destinazione"]["stato"]=="nuova" and
              prep["piano"].identita()["sha256_piano_tsv"]==PIANO,"destinazione")
    return dati


def esegui_math(out):
    verifica_stretta(J.ROOT/"33674")
    risultati = {}
    for v,f in (("diretto","R2"),("memoria","R0"),("c3","R2"),("memoria","R2")):
        if v=="c3" or (v=="memoria" and f=="R2"):
            if not all(risultati["diretto-R2"]["locali"].values()):
                continue
            if v=="memoria" and not risultati["memoria-R0"]["ok"]:
                continue
        cmd = [sys.executable,"-u","-B",__file__,v,f,"math"]
        print(cmd,flush=True)
        subprocess.run(cmd,check=True)
        risultati[v+"-"+f] = leggi_json(out/f"{v}-{f}-math.json")
    return risultati


def decisione(out,sha):
    """Nessun trasferimento automatico da un caso locale a una cella."""
    import backward_sdpa as B
    verifica_stretta(J.ROOT/"33674")
    esiti = {}
    for v,f in (("diretto","R2"),("memoria","R0"),("c3","R2"),("memoria","R2")):
        nome = v+"-"+f
        pref = f"tecnica-{nome}-math-"
        def prodotto(n):
            return leggi_json(out/(pref+n+".json"))
        file = out/(nome+"-math.json")
        if not file.exists():
            continue
        r = leggi_json(file)
        esiti[nome] = r
        if not r["ok"]:
            continue
        x = prodotto("lotto")
        esigi(x["prove"][0]==x["prove"][1] and x["uguali"] and not x["diversi"] and
              x["attraversamenti"]==dict.fromkeys(r["siti"],8)
              and prodotto("origine")["prima"]==prodotto("fine")["firma"],"lotto "+nome)
        if nome in ("diretto-R2","memoria-R0"):
            for sito in (["24"] if v=="diretto" else ["27","39"]):
                a = leggi_json(J.ROOT/"33674"/f"tecnica-{nome}-base-{sito}-originale.json")
                b = prodotto(sito+"-math")["prova"]
                esigi(not B.variabile(b) and all(B.criterio(a["prove"],b["prove"]).values()),"accuratezza")
    permessi = {}
    esigi({"diretto-R2","memoria-R0"}<=set(esiti),"diagnosi mancante")
    for via,fase in ORDINE:
        nome = via+"-"+fase
        if fase=="R2":
            if not esiti.get(nome,{}).get("ok") or not esiti["diretto-R2"]["ok"]:
                continue
            if via=="memoria" and not esiti["memoria-R0"]["ok"]:
                continue
        r = ricetta(via,fase,"0"*64 if fase=="R2" else None)
        permessi[nome] = dict(politica=r["numerica"],bivio="nuovo R1 al 4" if nome=="memoria-R2" else r["bivio"],
                             origine=DIAGNOSI,dipende_da=["memoria-R1"] if nome=="memoria-R2" else [])
    return dict(sha=sha,piano=PIANO,diagnosi=DIAGNOSI,math=esiti,permessi=permessi)


def spazio(out,diag,sha):
    d = decisione(diag,sha)
    ST.confronto(d,leggi_json(diag/"decisione.json"),"decisione")
    stime = leggi_json(CPU/"stima.json")
    prenotazioni = {k:v for k,v in stime.items() if any(k.startswith("tecnica-"+n+"-") for n in d["permessi"])}
    esigi(len(prenotazioni)==2*len(d["permessi"])>0,"numero riserve")
    for via,fase in ORDINE:
        nome = via+"-"+fase
        if nome not in d["permessi"]:
            continue
        meta = 8 if fase=="R2" else 4
        stato = leggi_json(ST.destinazione(STORICO/("tecnica-"+nome),meta)/"continuazione.json")
        for passo in (meta,24):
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
    ST.confronto(ric,ricetta(via,fase,ric["bivio"]),"ricetta")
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
        genitore = (ROOT if via=="memoria" else STORICO)/f"tecnica-{via}-R1"
        padre = ST.destinazione(genitore,4)/"continuazione.json"
        esigi(P.sha256_file(padre)==ric["bivio"]==init["origine"] and
              init["bivio"]==dict(firma=leggi_json(padre)["firma"],momenti_torre=0),"bivio")
    ref = leggi_json(run/"riferimento.json")
    ST.confronto(x["firma"],ref["prima"],"origine riferimento")
    firme = {str(meta):init["checkpoint"]}
    passi = leggi(run/"passi.jsonl")
    if not arresto:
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
        esigi(ST.ultimo(run)==(ST.destinazione(run,meta),init["checkpoint"]),"arresto")
    return dict(firme=firme,passo=fine,fisici=len(passi),parita=not arresto,
                file={str(p.relative_to(run)):P.sha256_file(p) for p in run.rglob("*")
                      if p.is_file() and p.name!="stato.pt"})


def completa(links):
    pregresso()
    permessi = ammessi(links)
    ids = list(links)
    riserve = leggi_json(J.ROOT/ids[2]/"stima.json")
    for n,byte in riserve.items():
        ST.controlla(ROOT/n)
        s = (ROOT/n).stat()
        esigi(s.st_size==byte and s.st_blocks*512>=byte,"riserva "+n)
    esigi(not conto(ids)["aggiornamenti"],"nessun reinvio")
    risultati = {}
    for via,fase in ORDINE:
        nome = via+"-"+fase
        if nome not in permessi:
            continue
        bivio = None
        if nome=="memoria-R2":
            if not risultati.get("memoria-R1",{}).get("parita"):
                continue
            bivio = risultati["memoria-R1"]["firme"]["4"]
        r = ricetta(via,fase,bivio)
        ST.confronto(r["numerica"],permessi[nome]["politica"],nome)
        path = ROOT/(r["nome"]+".json")
        P.write_new_json(path,r)
        def esegui(n,sonda=False):
            env = dict(os.environ,BW_SONDA=r["nome"] if sonda else "")
            cmd = [sys.executable,"-u","-B","scripts/pilota1_addestramento.py","ricetta",str(path),
                   "--fino-al-passo",str(n)]
            print(cmd,"sonda",sonda,flush=True)
            return subprocess.run(cmd,env=env).returncode
        esigi(esegui(r["addestramento"]["salvataggi"][0])==0,"riferimento")
        rc = esegui(24)
        if rc==3:
            C.verifica_arresto(ROOT/r["nome"],I.selezione(via)["piano"],fase,via,
                               r["addestramento"]["salvataggi"][0],os.environ["SLURM_JOB_ID"])
        else:
            ultima = fase=="R2" or (fase=="R1" and "memoria-R2" not in permessi)
            esigi(rc==0 and esegui(24,ultima)==0,"ripresa e rilettura")
        risultati[nome] = riepilogo(nome)
    return risultati


def finale(links):
    pregresso()
    ids = list(links)
    stats = controllo()
    fatti = leggi_json(J.ROOT/ids[3]/"indice.json")["stats"]
    permessi = ammessi(links)
    esigi(set(fatti)<=set(permessi) and set(permessi)-set(fatti)<=
          ({"memoria-R2"} if not fatti["memoria-R1"]["parita"] else set()),"celle")
    for nome,dati in fatti.items():
        ST.confronto(dati,riepilogo(nome,True),nome)
    tot = conto(ids)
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
    ambiente = dict(nodo=platform.node(),python=platform.python_version(),torch=str(torch.__version__),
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
                stats = esegui_math(out)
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
