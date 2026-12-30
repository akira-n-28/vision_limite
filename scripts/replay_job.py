"""Un'ammissione, tre copie a dose zero, tre R1 seriali, una verifica CPU. Nessun decode libero."""
from datetime import datetime
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import torch

import continuazioni_job as J
import continuazioni_regia as R
import finale_origini as O
import replay_ingresso as A
import replay_piano as L
import replay_verifica as V
from replay_piano import CFG,CONFIG,PROD,VIE,P,esigi,impronta,leggi,leggi_json
from continuazioni_regia import ARCHIVIO,CS,CT,GIB,H,I,S,ST,ricetta

ROOT = ARCHIVIO.parent/S.REPLAY
STORICO = CS.ROOT
D,B,INTER = O.D,O.B,O.INTER
ENV = os.environ


def ambiente(gpu):
    x = dict(python=platform.python_version(),torch=str(torch.__version__),transformers=J.transformers.__version__,
             pillow=J.PIL.__version__,numpy=J.numpy.__version__,agg=J.matplotlib.__version__,
             nodo=platform.node(),python_path=sys.executable)
    ref = leggi_json(ARCHIVIO/"33762/ambiente.json")
    esigi(x==ref,"ambiente")
    if gpu:
        esigi(torch.cuda.is_bf16_supported() and not torch.backends.cuda.matmul.allow_tf32,"BF16 o TF32")
        x.update(gpu=CT.caricamento.gpu(),cuda=torch.version.cuda,tf32=False)
    return x


def origini():
    ix = O.indici()
    def prodotto(j,n):
        f = ARCHIVIO/j/n
        esigi(f.resolve()==f and P.file_entry(f)==ix[j]["files"][n],"prodotto "+str(f))
    for j,n in [("33736","piano.jsonl"),("33736","contratto.json"),("33747","selezione.json"),
                ("33748","ammissione.json"),("33753","politica.json")]:
        prodotto(j,n)
    for via in VIE:
        prodotto("33748",f"scienza-{via}-R1.json")
    # I byte sono ricalcolati da leggi_v2 e ingresso. Qui si risale ai produttori.
    png = {r["png"] for g in leggi(INTER/"piano.jsonl") for r in g if r["png"]}
    png.update(r["png"] for k in ("somma","altri") for r in leggi(B/f"sviluppo/{k}.jsonl"))
    esigi(all(ix["33746"]["files"]["png/"+h+".png"]["sha256"]==h for h in png),"provenienza PNG")
    esigi(P.sha256_file(H.CPU/"indice.json")==H.INDICE,"certificato 33655")
    files = leggi_json(H.CPU/"indice.json")["files"]
    for n in ["integrita.json"]+[f"tecnica-{v}-R1-inizio.json" for v in VIE]:
        esigi(P.file_entry(H.CPU/n)==files[n],"base CPU "+n)
    ST.confronto(leggi_json(H.CPU/"integrita.json"),I.integrita(),"genitori e snapshots")
    old = leggi_json(ARCHIVIO/"33748/ammissione.json")
    esigi(old["ammesso"] and old["genitori"]==H.INDICE and old["sha"]==L.STORICO["training"]
          and old["vincoli"]==J.vincoli({k:L.STORICO["origini"][k] for k in ("33746","33747")}),"origine")
    return old


def ciechi(proc,ctx,out):
    base = ARCHIVIO/"33762"
    prev = {(r["dest"],r["condizione"],r["id"]):r for r in leggi(base/"statiche.jsonl")
            if r["dest"].endswith("-R1")}
    politica = leggi_json(base/"politica.json")
    stati = leggi_json(base/"stati.json")
    esigi(politica==leggi_json(ARCHIVIO/"33753/politica.json") and
          impronta(stati)==L.STORICO["stati"],"politica o stati")
    rows = leggi(out/"sviluppo.jsonl")
    nuovi = []
    for via in VIE:
        n = 0
        dest = via+"-R1"
        for r in rows:
            x = dict(r,dest=dest,uso=dest+"/"+r["uso"])
            _,sig = L.L.ingresso(proc[via],x,D,ctx)
            prima = prev.get((dest,r["condizione"],r["id"]))
            if prima:
                esigi(all(prima[k]==x[k] for k in ("domanda","compito","png","limite","uso"))
                      and sig==prima["contratto"] and
                      L.L.fisica(x,sig,stati,impronta(politica))==prima["fisica"],"richiesta storica")
                n += 1
            nuovi.append(dict(via=via,uso=r["uso"],contratto=sig,candidato=prima["fisica"] if prima else None))
        esigi(n==360,"potenziali riusi")
    L.I.scrivi(out/"firme-sviluppo.jsonl",nuovi)
    return dict(politica=impronta(politica),statiche=len(nuovi),riusi_potenziali=1080,libere=0)


def controprove(dati,proc):
    """Sole copie locali ai test. Nessuna alterazione dei file di produzione."""
    refusals = []
    def rifiuto(nome,fun):
        try:
            fun()
        except ValueError as exc:
            refusals.append([nome,str(exc)])
        else:
            raise ValueError("accettato "+nome)
    ids = dati["piano"].lotti[0]
    i, = [k for k in ids if dati["viste"][k]["donatore"]]
    h = dati["viste"][i]["png"]
    y = dati["record"][i]
    pure = I.esempi(proc,dati,0,ids,sonda=True)
    for nome,immagine in [("fuori train","0"*64),("duplicato",dati["record"][ids[0]]["png"])]:
        viste = dict(dati["viste"])
        viste[i] = dict(viste[i],png=immagine)
        rifiuto(nome,lambda:A.adatta(proc,dict(dati,viste=viste),0,pure))
    rifiuto("contenuto PNG",lambda:A.adatta(proc,dict(dati,pngs={h:dati["pngs"][h]+b"!"}),0,pure))
    for k,r in [("fonte",dict(y,fonte="algebra")),("target",dict(y,risposta=y["risposta"]+"0"))]:
        rifiuto(k,lambda:I.esempi(proc,dict(dati,record={**dati["record"],i:r}),0,ids))
    rifiuto("raggruppamento",lambda:A.adatta(proc,dict(dati,gruppi=[CFG["micro"][::-1]]),0,pure))
    return refusals


def ammetti(out):
    esigi(not os.path.lexists(ROOT),"destinazione occupata")
    old = origini()
    piano = L.prepara(B,D,INTER,ARCHIVIO,out)
    V.donatori(leggi(INTER/"piano.jsonl"),leggi(out/"viste.jsonl"),leggi(D/"geometrie.jsonl"))
    proc = O.processori(out)
    ctx = O.F.contesto()
    stats = dict(piano=piano,sviluppo=ciechi(proc,ctx,out),genitori=H.INDICE,config=P.sha256_file(CONFIG))
    stats["vie"] = {}
    stime,diff = {},{}
    for via in VIE:
        rr,cambi = A.ricette(ARCHIVIO,STORICO,out.name,via)
        diff.update(cambi)
        nome = f"scienza-{via}-R1"
        esigi(leggi_json(ARCHIVIO/f"33748/{nome}.json")==leggi_json(STORICO/nome/"ricetta.json"),
              "ricetta risolta "+via)
        for r in rr:
            f = out/(r["nome"]+".json")
            P.write_new_json(f,r)
            esigi(H.T.carica_ricetta(f)[0]==r,"lettore ricetta")
        prep = H.T.prepara_ricetta(f)
        esigi(prep["rapporto"]["destinazione"]["stato"]=="nuova" and
              prep["piano"].identita()==old["piano"] and prep["padre"]==
              leggi_json(ST.destinazione(STORICO/nome,2048)/"continuazione.json")["extra"]["padre"],"piano e padre")
        P.write_new_json(out/f"rifiuti-{via}.json",controprove(prep,proc[via]))
        stats["vie"][via] = A.verifica_via(proc[via],prep,ctx,out)
        for n in (256,1024,2048):
            stime[f'{r["nome"]}-{n}.riserva'] = old["stime"][f"{nome}-{n}.riserva"]
        del prep
    P.write_new_json(out/"differenze.json",diff)
    # Margine su tempi R1 osservati, separato da quello di pubblicazione e rilettura.
    stima = {v:2*sum(x["parete"] for x in leggi(STORICO/f"scienza-{v}-R1/passi.jsonl"))+1050 for v in VIE}
    libero = shutil.disk_usage(ARCHIVIO).free
    costo = dict(byte=sum(stime.values()),libero=libero,secondi=stima,parita=3*300,
                 ce=288,imposti=3*(16+48),allocazioni=CFG["minuti"])
    print("previsione",costo,flush=True)
    esigi(len(stime)==9 and costo["byte"]<135*GIB and libero>costo["byte"]+12*GIB and
          max(stima.values())<4200 and not torch.cuda.is_initialized(),"capienza o costo")
    ROOT.mkdir()
    stats.update(prenotati=H.riserva(out,stime,root=ROOT),stime=stime,previsione=costo,ammesso=True)
    P.write_new_json(out/"ammissione.json",stats)
    return stats


def autorizza(path,r,dest,job):
    links,_ = J.guardia(replay=CFG)
    i = len(links)
    a = r["replay"]
    cpu = ARCHIVIO/next(iter(links))
    esigi(job==ENV["SLURM_JOB_ID"] and a["job"]==cpu.name and
          ((i==1 and a["dose"]==0) or (2<=i<=4 and a["dose"]==1 and r["via"]==VIE[i-2])) and
          S.valida(r)==leggi_json(cpu/(r["nome"]+".json")) and
          dest==dest.resolve()==ROOT/r["nome"] and path==path.resolve()==ROOT/(r["nome"]+".json"),
          "autorità o destinazione")
    ST.controlla(path)
    esigi(not ricetta.file_esclusiva(dest).is_symlink() and not dest.is_symlink(),"alias")
    if dest.exists():
        esigi(a["dose"]==1 and not (dest/f"esito-{job}-2048-2048.json").exists()
              and (dest/f"esito-{job}-0-2048.json").is_file() and ST.ultimo(dest)[0]==ST.destinazione(dest,2048),
              "sola rilettura finale")
    if i>1:
        esigi(set(leggi_json(ARCHIVIO/list(links)[1]/"indice.json")["stats"]["confronti"])==set(VIE),
              "copie incomplete")


def conto(copie,training):
    x = CS.Spesa(ROOT)
    tot = x.verifica()
    esigi(x.fisici[True]==copie and x.fisici[False]==2048*training and
          x.totali["ce"]==96*training and x.totali["decode"]==16*copie+48*training,"contabilità")
    return dict(tot,copie=copie,utili=training*2048,libere=0)


def esegui(out,links):
    i = len(links)
    cpu = ARCHIVIO/next(iter(links))
    x = leggi_json(cpu/"ammissione.json")
    esigi(x==leggi_json(cpu/"indice.json")["stats"] and x["ammesso"],"ammissione")
    copia = i==1
    risultati = dict(confronti={})
    for k,via in enumerate(VIE if copia else [VIE[i-2]]):
        conto(k if copia else 3,0 if copia else i-2)
        prefisso = "parita" if copia else "replay"
        nome = f"{prefisso}-{via}-R1"
        run = ROOT/nome
        r = leggi_json(cpu/(nome+".json"))
        esigi(not os.path.lexists(run) and not os.path.lexists(ricetta.cartella_registrazione(run)),"nuovo run")
        if not copia:
            for n in (256,1024,2048):
                f = ROOT/f"{nome}-{n}.riserva"
                ST.controlla(f)
                esigi(f.stat().st_blocks*512>=f.stat().st_size==x["stime"][f.name],"prenotazione")
        path = ROOT/(nome+".json")
        P.write_new_json(path,r)
        cmd = [sys.executable,"-u","-B","scripts/pilota1_addestramento.py","ricetta",str(path),
               "--fino-al-passo","1" if copia else "2048"]
        for fase in (["parità"] if copia else ["training","rilettura"]):
            print(fase,cmd,flush=True)
            subprocess.run(cmd,check=True)
            if not copia:
                esigi(ST.ultimo(run)[0]==ST.destinazione(run,2048),"finale")
        risultati["confronti"][via] = V.confronto(via,STORICO,run,out.name,copia)
        if copia:
            esigi(len(leggi(run/"passi.jsonl"))==1,"aggiornamenti copia")
        else:
            risultati["R1"] = R.cella(links,via,"R1",replay=r)
        risultati["spesa"] = conto(k+1 if copia else 3,0 if copia else i-1)
        P.write_new_json(out/f"{via}.json",risultati["confronti"][via])
    return dict(risultati,ammesso=True)


def chiudi(out,links):
    origini()
    spesa = conto(3,3)
    cpu,parita,*jobs = list(links)
    arch = ARCHIVIO/cpu
    L.autentica(B,D,INTER,ARCHIVIO)
    piano = leggi(INTER/"piano.jsonl")
    viste = leggi(arch/"viste.jsonl")
    V.donatori(piano,viste,leggi(D/"geometrie.jsonl"))
    viste = {x["id"]:x for x in viste}
    righe = leggi(INTER/"per-id.jsonl")
    operazioni = leggi(ROOT/"operazioni.jsonl")
    mappa = {}
    for via,j in zip(VIE,jobs,strict=True):
        print("verifica",via,j,flush=True)
        rr,_ = A.ricette(ARCHIVIO,STORICO,cpu,via)
        for r,job in zip(rr,[parita,j],strict=True):
            run = ROOT/r["nome"]
            esigi(r==leggi_json(run/"ricetta.json")==leggi_json(arch/(r["nome"]+".json")),"ricetta")
            ref = leggi_json(ARCHIVIO/job/"indice.json")["stats"]
            ST.confronto(ref["confronti"][via],V.confronto(via,STORICO,run,job,job==parita),"confronto")
            esigi({z["job"] for z in operazioni if z["cella"]==run.name}=={job},"operazioni")
        ST.confronto(ref["R1"],R.cella(links,via,"R1",True,replay=r),"file e prefissi")
        per = {z["id"]:z for z in righe if z["via"]==via}
        misure = V.registro(arch,run,via,piano,per,viste,STORICO,operazioni)
        P.write_new_json(out/f"consumi-{via}.json",misure)
        mappa[via] = dict(V.stati(run,STORICO,via),job=j,stati=ref["R1"]["firme"])
    esigi(not list(ROOT.glob("*.riserva")),"prenotazioni residue")
    P.write_new_json(out/"caricamenti.json",mappa)
    return dict(ammesso=True,stati=9,finali=3,caricamenti=impronta(mappa),spesa=spesa)


def main():
    start = time.monotonic()
    links,risorse = J.guardia(replay=CFG)
    i = len(links)
    out = ARCHIVIO/ENV["SLURM_JOB_ID"]
    esigi(out.resolve()==out and not os.path.lexists(out),"destinazione")
    out.mkdir()
    info = dict(job=out.name,op=ENV["SLURM_JOB_NAME"],sha=ENV["C3_SHA"],albero=ENV["R2_TREE"],
                precedenti=links,slurm=risorse,piano=P.sha256_file(CONFIG),ledger=CFG["ledger"])
    P.write_new_json(out/"avvio.json",info)
    P.write_new_json(out/"protocollo.json",CFG)
    P.write_new_json(out/"ambiente.json",ambiente(i in (1,2,3,4)))
    ENV["RI_FINE"] = str(int(datetime.fromisoformat(risorse["EndTime"]).timestamp()))
    print(info,flush=True)
    with ricetta.esclusiva(ROOT,out.name):
        if i==0:
            stats = ammetti(out)
        elif i==5:
            stats = chiudi(out,links)
        else:
            stats = esegui(out,links)
        byte = CT.dimensione(ROOT,limite=140)
        for j in [*links,out.name]:
            for f in (ARCHIVIO/j,ARCHIVIO/(".tmp-"+j)):
                byte += CT.dimensione(f,limite=2)
        esigi(byte<143*GIB,"spazio senza margine per i log")
    esigi(J.guardia(replay=CFG)==(links,risorse),"mutazione")
    P.write_new_json(out/"indice.json",dict(info,stats=stats,ok=True,byte=byte,files=J.J.prodotti(out),
                                           secondi=time.monotonic()-start))
    print("indice",out,P.sha256_file(out/"indice.json"),flush=True)


if __name__=="__main__":
    main()
