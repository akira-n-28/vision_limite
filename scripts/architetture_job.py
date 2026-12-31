"""Ammissione unica e catena Slurm chiusa sulle sole copie tecniche."""
from collections import Counter
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch

import architetture_ingresso as I
import architetture_orologi as L
import batteria_inferenza as F
import calibrazione_job as H
import continuazioni_job as J
import pilota1_addestramento as T
import replay_job as R
import r2_numeri as N
import r2_posizioni as Pos
from architetture_dati import leggi, leggi_json, scrivi, esigi, P
from limite_vl import (architetture as A, caricamento as M, innesti as B, master,
                       ricetta, stato_tecnico as ST)

ROOT = J.J.ROOT
BASE = ROOT.parent/A.RADICE
ORIGINE = ROOT/"34003"
ARCHIVIO = ROOT.parent/A.ARCHIVIO
SELEZIONE = ARCHIVIO/"selezione"
CFG = Path("config/architetture_tecnica.json")
COD = leggi_json(CFG)
GIB = 1 << 30
ENV = os.environ


def guardia():
    links,risorse = J.guardia(copie=COD)
    i = len(links)
    esigi(COD["radice"]==A.RADICE and COD["training"]==A.SEME_A and
          ENV["CUBLAS_WORKSPACE_CONFIG"]==":4096:8","configurazione")
    conto = dict(cpu=0,gpu=0)
    for j in range(i+1):
        sec = COD["minuti"][j]*60
        if j<i:
            job = list(links)[j]
            r = leggi_json(ROOT/job/"indice.json")
            predecessore(r)
            try:
                line = subprocess.check_output(["sacct","-nXP","-j",job,"--format=JobID,State,ElapsedRaw"],text=True)
            except (subprocess.CalledProcessError,FileNotFoundError):
                line = ""  # impegno integrale in assenza di consuntivo
            for x in line.splitlines():
                n,state,elapsed = x.strip().split("|")
                if n==job:
                    esigi(state in ("COMPLETED","RUNNING","COMPLETING"),"passato non positivo")
                    if state=="COMPLETED" and elapsed.isdigit():
                        sec = int(elapsed)
        conto["gpu" if j==1 else "cpu"] += sec
    esigi(conto["cpu"]<=7200 and conto["gpu"]<=7200,"allocazioni")
    return links,risorse,conto


def predecessore(r):
    esigi(r["ok"] is True and r["stats"]["ammesso"] is True and r["stats"]["formato"]==A.TECNICA
          and r["origine"]==COD["origine"] and r["stats"]["piano"]==COD["piano"]
          and r["radice"]==str(BASE/r["job"]) and r["stats"]["ricette"]==21,"identità predecessore")


def destinazione(root):
    esigi(root.resolve()==root and not os.path.lexists(root),"destinazione occupata o alias")


def autentica():
    ix = I.autentica(ORIGINE,COD["origine"],[], "45d34ab49a0f43d2f7d7088e9cb3a7f85f990627")
    esigi(ix["stats"]["ammesso"] is True and ix["stats"]["piano"]==COD["piano"] and
          ix["files"]["cieco.jsonl"]["sha256"]==COD["cieco"] and
          ix["files"]==J.J.prodotti(ORIGINE),"ammissione 34003")
    dati = leggi_json(ORIGINE/"materiali.json")
    sel = leggi_json(ORIGINE/"selezione.json")
    esigi(dati["piano.jsonl"]["sha256"]==COD["piano"] and J.J.prodotti(ARCHIVIO/"dati")==dati
          and J.J.prodotti(SELEZIONE)==sel["files"] and leggi_json(SELEZIONE/"stress.json")==sel["stress"],
          "archivio 34003")
    return ix


def storico(k):
    # Solo confronti diagnostici. Nessun checkpoint o indice del job fallito.
    f = {"zero":ROOT/"34004/M0.json","a1":ARCHIVIO/"copie/copia-Mxy-A/passi.jsonl"}[k]
    ST.controlla(f)
    esigi(P.sha256_file(f)==COD[k],"riferimento 34004 "+k)
    return leggi_json(f)


def sorgenti():
    d = ROOT/"33551"
    I.autentica(d,COD["iniziali"],[k+"-iniziale.json" for k in I.C.VIE])
    snapshots = M.pesi(A.specifica("C3","A")["modello"])
    for k in ("C3","Diretto","M0"):
        p = A.specifica(k,"A")
        ricetta.controlla_pesi(p,snapshots)
        via = p["via"]
        f = ricetta.risolvi(p["genitore"]["percorso"],ENV)
        x = leggi_json(d/(via+"-iniziale.json"))
        esigi(f.resolve()==f and [P.file_entry(a) for a in sorted(f.iterdir())]==x["file"] and
              x["semi"]==leggi_json(f/"inizializzazione.json") and x["semi"]["seme_principale"]==0 and
              x["semi"]["job_id"]=="33551","origine "+via)
        if via=="memoria":
            esigi(all(x["semi"]["semi_lettori"][str(i)]==2026122700+i for i in A.M.SITI),"semi")
    return snapshots


def modello(cfg,device):
    from memoria_gpu import tensore
    v = cfg["variante"]
    origine = {k:a for k,a in cfg.items() if k not in ("variante","scala_lettori",*A.M.OPZIONI)}
    via = origine["via"]
    fonte = A.specifica(dict(c3="C3",diretto="Diretto",memoria="M0")[via],"A")
    cartella = ricetta.risolvi(fonte["genitore"]["percorso"],ENV)
    origine["ottimizzatore"] = fonte["addestramento"]["ottimizzatore"]
    T.verifica_inizializzazione(origine,cartella)
    rif = leggi_json(ROOT/"33551"/(via+"-iniziale.json"))["inventario"]
    m,proc,_ = M.costruisci(dict(origine,seme=0),device,cartella)
    def invent(c):
        pesi = m.adapter_state_dict()
        gruppi = T.gruppi_ottimizzatore(c,list(pesi.items()))
        return {n:dict(forma=list(w.shape),sha256=tensore(w),gruppo=gruppi[n],dtype=str(w.dtype))
                for n,w in pesi.items()}
    ST.confronto(rif,invent(origine),"prima delle estensioni")
    nuovi = B.innesta(m,cfg)
    eff = invent(cfg)
    ST.confronto(rif,{n:t for n,t in eff.items() if n not in nuovi},"eredità "+v)
    for n in nuovi:
        u = n.endswith(".u.weight")
        esigi(eff[n]["forma"]==([256,10] if u else [1280]) and
              eff[n]["gruppo"]==("normuon" if u else "adamw"),"inventario "+n)
    m.set_projector_matmul("bf16")
    M.controlla_modello(cfg,m)
    B.semi(cfg["seme"])
    return m,proc,eff


def confronta_ricetta(r,origine):
    A.valida_tecnica(r)
    A.valida_tecnica(origine)
    delta = ricetta.differenze(r,origine)
    esigi(origine["cpu"]=="34003" and r["corpus"]["manifest_sha256"]==COD["piano"] and
          set(delta)=={"cpu","destinazione","numerica.polar_express"},"ricetta diversa dalla sorgente")
    return delta


def ricette(out,h):
    differenze_origine = {}
    cfg = {}
    common = {}
    for p in A.prospetti():
        v,f = p["variante"],p["tratto"]
        r = A.tecnica(v,f,out.name,h)
        file = out/(r["nome"]+".json")
        differenze_origine[file.name] = confronta_ricetta(r,leggi_json(ORIGINE/file.name))
        P.write_new_json(file,r)
        x,c,_ = T.carica_ricetta(file)
        esigi(x==r and not os.path.lexists(ricetta.percorsi(x)["destinazione"]),"lettore o destinazione")
        cfg[v,f] = c
    esigi(len(differenze_origine)==21,"copertura ricette")
    P.write_new_json(out/"origine-ricette.json",differenze_origine)
    delta = {}
    def differenze(x,y,p=""):
        if isinstance(x,dict) and isinstance(y,dict):
            return {k:v for a in sorted(set(x)|set(y)) for k,v in
                    differenze(x.get(a),y.get(a),p+"/"+a).items()}
        return {p:[x,y]} if x!=y else {}
    for (v,f),c in cfg.items():
        delta[v+"-"+f] = differenze(A.specifica("M0",f),A.specifica(v,f))
    P.write_new_json(out/"differenze.json",delta)
    for v in A.VIE:
        fase = "A" if v in A.PRECOCI else v[-1]
        m,proc,inv = modello(cfg[v,fase],"cpu")
        for n,t in inv.items():
            esigi(common.setdefault(n,t)==t,"tensore iniziale diverso "+n)
        reg = {}
        for f in A.FASI:
            if (v,f) not in cfg:
                continue
            c = cfg[v,f]
            A.M.verifica_scala(m,c)
            m.set_trainable(c["fase"])
            ix = master.inventario(m,c["fase"])
            attivi = [(n,p) for n,p in m.named_parameters() if p.requires_grad]
            # Meta per l'inventario dei gruppi delle basi BF16, senza allocare stati o fare step.
            param = [(n,p if p.dtype==torch.float32 else torch.nn.Parameter(torch.empty_like(
                p,dtype=torch.float32,device="meta"))) for n,p in attivi]
            opt,sch,g = T.costruisci_ottimizzatore(c,param,c["numerica"]["calendario"]["totale"],"cpu")
            T.gruppi_effettivi(opt,param,g)
            nm = opt.ottimizzatori["normuon"]
            esigi(nm.politica==A.politica(c)==A.RIDUZIONI_FP32, "politica "+v+f)
            nm.verifica_politica(nm.param_groups)
            cnt = Counter(g.values())
            esigi(cnt["violetto"]==599*int(f!="A") and cnt["siglip2"]==405*int(f=="C")
                  and all(t["gruppo"]==g[n] for n,t in inv.items()),"blocchi "+v+f)
            reg[f] = dict(inventario=ix,gruppi=g,conteggi=cnt)
            del opt,sch,param,attivi
        P.write_new_json(out/("inventario-"+v+".json"),dict(collegamenti=inv,tratti=reg))
        m.remove_hooks()
        del m,proc
        gc.collect()
    scrivi(out/"calendario.jsonl",list(L.intero(T)))


def stress(profili):
    campi = ("patch","celle","densita","token")
    picchi = {k:max(r[k] for r in profili) for k in campi}
    a = max(profili,key=lambda x:(x["attenzione"],-x["lotto"]))
    b = max((x for x in profili if x!=a),key=lambda x:(
        sum(x[k]/picchi[k] for k in campi),-x["lotto"]))
    return [a["lotto"],b["lotto"]]


def griglie(views,forme,out):
    d = ROOT/"33748"
    I.autentica(d,COD["griglie"],["ammissione.json","griglie-cpu.json"])
    ok = leggi_json(d/"ammissione.json")
    coperte = set(map(tuple,ok["griglie"]))
    esigi(ok["ammesso"] and len(coperte)==101 and
          all(tuple(x["forma"]) in coperte and len(x["prove"])==6 for x in leggi_json(d/"griglie-cpu.json")),
          "copertura certificata 33748")
    conti = Counter(tuple(forme[x["png"]]) for x in views[2048:] if x["png"])
    esigi(sum(conti.values())==12544,"forme")
    nuove = [N.verifica(*N.ingressi(s,"cpu",32),lambda *a:None) for s in sorted(conti.keys()-coperte)]
    P.write_new_json(out/"forme.json",dict(native=Pos.sorgente(),coperte=sorted(coperte),
                     effettive=sorted(conti.items()),nuove=nuove))


def verifica_lotti(out,ctx,*,diagnosi):
    """Rilegge i soli lotti autorizzati. Profili, righe e piano sono già sigillati."""
    procs = I.C.processori(out,storico=leggi_json(ROOT/"33747/contratto.json"))
    png = {p.name:p.read_bytes() for p in SELEZIONE.iterdir() if len(p.name)==64}
    risultati = {}
    for tipo in (["a"] if diagnosi else ["a","bc"]):
        piano = leggi(ARCHIVIO/"dati/piano.jsonl" if tipo=="a" else ROOT/"33747/piano.jsonl")
        for via in (["memoria"] if diagnosi else ["c3","memoria"]):
            chiave = tipo+"-"+via
            catalogo = leggi_json(SELEZIONE/(chiave+".json"))
            profili = leggi(ORIGINE/("profili-"+chiave+".jsonl"))
            righe = leggi(ORIGINE/("righe-"+chiave+".jsonl"))
            indici = set(range(2 if diagnosi else 16)) if tipo=="a" else {0,1,256,257}
            for f,g in ([("A",profili)] if tipo=="a" else [("B",profili[:256]),("C",profili[256:])]):
                attesi = leggi_json(SELEZIONE/"stress.json")[via+f]
                esigi(stress(g)==attesi,"stress")
                if not diagnosi:
                    indici.update(attesi)
            risultati[chiave] = {}
            for n in sorted(indici):
                b = catalogo[str(n)]
                esigi(b["records"]==piano[n],"lotto storico")
                _,rr,micro = I.lotto(procs[via],b["records"],png,ctx,n,viste=b["viste"],atteso=b["atteso"])
                esigi(json.loads(json.dumps(rr))==righe[8*n:8*n+8] and I.carichi(rr)==profili[n] and
                      [r["firma"] for r in rr]==b["firme"],"firme "+chiave+" "+str(n))
                risultati[chiave][str(n)] = dict(firme=b["firme"],micro=micro,profilo=profili[n])
    P.write_new_json(out/"lettore.json",risultati)


def riserve():
    # Dimensioni arrotondate in eccesso sui consuntivi R0, R1, R2.
    limiti = dict(A=GIB//2,B=14*GIB,C=19*GIB)
    casi = [(v,f,A.LIMITI[f]) for v in ("M0",*COD["stress"]) for f in "AB"]
    casi.extend([("Mxyg-B","B",1),("Mxyg-C","C",3)])
    return {f"{v}-{f}-{n}.riserva":limiti[f] for v,f,n in casi}


def ammetti(out,root):
    destinazione(BASE)
    esigi(shutil.disk_usage(ROOT).free>105*GIB,"spazio")
    root.mkdir(parents=True)
    (root/"copie").mkdir()
    ix = autentica()
    for k in ("zero","a1"):
        storico(k)
    P.write_new_json(out/"snapshot.json",sorgenti())
    I.riscontro(ROOT,ROOT,out)
    _,viste,forme,_ = I.catena(ROOT,ROOT)
    griglie(viste,forme,out)
    ctx = F.contesto()
    esigi(ctx==ix["stats"]["contesto"],"contesto")
    ricette(out,COD["piano"])
    verifica_lotti(out,ctx,diagnosi=True)
    for k in ["snapshot.json","contratto.json","riscontro-bc.json","griglie-bc.jsonl","calendario.jsonl",
              "forme.json","differenze.json",*("inventario-"+v+".json" for v in A.VIE)]:
        esigi(P.sha256_file(out/k)==ix["files"][k]["sha256"],"differenza da 34003 "+k)
    stime = {"diagnosi.riserva": GIB//16}
    esigi(sum(stime.values())+H.C.dimensione(root)<116*GIB,"quota")
    H.riserva(out,stime,root)
    return dict(piano=COD["piano"],ricette=21,contesto=ctx,riservato=sum(stime.values()))


def esegui(root,out,cpu,limiti):
    from datetime import datetime
    from architetture_copie import programma_ammesso,conto
    programma = programma_ammesso()
    massimo = sum(x[-1] for x in programma)
    esigi(massimo==COD["limiti"]["passi"],"numero passi")
    autentica()
    esigi(shutil.disk_usage(root).free>4*GIB,"margine transitorio")
    for nome,size in leggi_json(cpu/"stima.json").items():
        f = root/nome
        ST.controlla(f)
        esigi(f.stat().st_size==size and f.stat().st_blocks*512>=size,"riserva "+nome)
    ST.confronto(leggi_json(cpu/"snapshot.json"),sorgenti(),"origini prima delle copie")
    termine = datetime.fromisoformat(limiti["EndTime"]).timestamp()
    P.write_new_json(out/"programma.json",programma)
    for nome,v,f,modo,n in programma:
        esigi(time.time()+60+4*n<termine and conto(out).get("passi",0)+n<=massimo,"margine")
        cmd = [sys.executable,"-u","-B","scripts/pilota1_addestramento.py","ricetta",str(cpu/f"copia-{v}-{f}.json")]
        print("AI_CASO="+nome,*cmd,flush=True)
        p = subprocess.run(cmd,env=dict(ENV,AI_CASO=nome),timeout=max(1,termine-time.time()-40))
        H.C.appendi(out/"processi.jsonl",dict(nome=nome,cmd=cmd,ritorno=p.returncode,conto=conto(out)))
        if p.returncode:
            P.write_new_json(out/"arresto.json",dict(caso=nome,ritorno=p.returncode,conto=conto(out),
                files=J.J.prodotti(out),copie=J.J.prodotti(root/"copie")))
        p.check_returncode()
        esigi(leggi_json(out/(nome+".json"))["caso"]==nome,"copia incompleta")
    esigi(conto(out)["passi"]==massimo,"consuntivo")
    return dict(conto=conto(out),processi=len(programma),piano=COD["piano"])


def chiudi(root,out,cpu,gpu):
    from architetture_copie import casi,conto,confronti
    prodotti = {}
    esigi(J.J.prodotti(root/"selezione")==leggi_json(cpu/"selezione.json")["files"] and
          J.J.prodotti(root/"dati")==leggi_json(cpu/"materiali.json"),"immutabilità")
    verificati = 0
    for nome,v,f,modo,n in casi():
        report = leggi_json(gpu/(nome+".json"))
        if modo=="perturbazione":
            continue
        gruppi = 0
        for tratto,info in report["fasi"].items():
            run = root/"copie"/(f"copia-{v}-{tratto}" if modo=="prefisso" else nome)
            passi = leggi(run/"passi.jsonl")
            esigi(passi==leggi_json(gpu/(nome+"-"+tratto+"-passi.json")) and
                  P.sha256_file(run/"passi.jsonl")==info["passi"] and
                  P.sha256_file(run/"consumati.tsv")==info["prefisso"],"registri "+nome)
            r = A.valida_tecnica(leggi_json(run/"ricetta.json"))
            esigi(r==leggi_json(cpu/(r["nome"]+".json")) and r["variante"]==v and
                  r["tratto"]==tratto and len(passi)==info["fine"]-info["start"],"ricetta o passi")
            confronti(root,modo,v,tratto,passi)
            gruppi += len(passi)
        esigi(gruppi==n,"passi "+nome)
        verificati += gruppi
    for x in leggi(gpu/"salvataggi.jsonl"):
        v,f,n = x["variante"],x["tratto"],x["passo"]
        path = ST.destinazione(root/"copie"/f"copia-{v}-{f}",n)
        ck = ST.verifica(path,x["digest"])
        ident = f"{v}-{f}-{n}.riserva"
        esigi(ck["byte"]<=riserve()[ident] and not (root/ident).exists(),"riserva")
        prodotti[ident] = dict(file=str(path),byte=ck["byte"],sha256=ck["sha256"],indice=x["digest"])
    esigi(set(prodotti)==set(riserve()) and verificati==conto(gpu)["passi"]==151,"completezza")
    I.riscontro(ROOT,ROOT,out)
    P.write_new_json(out/"stati.json",prodotti)
    return dict(conto=conto(gpu),stati=len(prodotti),passi=verificati)


def main():
    t0 = time.monotonic()
    torch.use_deterministic_algorithms(True,warn_only=False)
    links,risorse,conto = guardia()
    i = len(links)
    out = ROOT/ENV["SLURM_JOB_ID"]
    esigi(out.resolve()==out and not os.path.lexists(out),"destinazione")
    out.mkdir()
    cpu = ROOT/next(iter(links)) if i else out
    root = BASE/cpu.name
    info = dict(job=out.name,op=ENV["SLURM_JOB_NAME"],sha=ENV["C3_SHA"],albero=ENV["R2_TREE"],
                origine=COD["origine"],radice=str(root),precedenti=links,slurm=risorse,piano=P.sha256_file(CFG),ledger=COD["ledger"],impegni=conto)
    P.write_new_json(out/"avvio.json",info)
    P.write_new_json(out/"protocollo.json",COD)
    ambiente = R.ambiente(i==1)
    if i==1:
        esigi(ambiente["torch"]=="2.11.0+cu129" and ambiente["cuda"]=="12.9" and
              ambiente["gpu"]["nome"]=="NVIDIA H100 NVL","ambiente 34004")
    P.write_new_json(out/"ambiente.json",ambiente)
    print(info,flush=True)
    with ricetta.esclusiva(BASE,out.name):
        if i==0:
            stats = ammetti(out,root)
        elif i==1:
            stats = esegui(root,out,cpu,risorse)
        else:
            raise ValueError("fase non ammessa")
        byte = H.C.dimensione(BASE,limite=120)
        for j in [*links,out.name]:
            for f in (ROOT/j,ROOT/(".tmp-"+j)):
                byte += H.C.dimensione(f,limite=3)
        esigi(byte<124*GIB,"spazio senza margine per i log")
    esigi(guardia()[:2]==(links,risorse),"mutazione")
    stats.update(ammesso=True,formato=A.TECNICA)
    P.write_new_json(out/"indice.json",dict(info,stats=stats,ok=True,byte=byte,files=J.J.prodotti(out),
                                           secondi=time.monotonic()-t0))
    print("indice",out,P.sha256_file(out/"indice.json"),flush=True)


if __name__=="__main__":
    main()
