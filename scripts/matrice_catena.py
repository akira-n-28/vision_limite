"""Due job CPU e quattro training seriali a prefisso. Il trainer detiene il lock fino al certificato."""
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import torch
import transformers
import matrice_ricette as R
import matrice_training as M
import sviluppo_job as J
from matrice_training import A, S, P, T, U, Z, ROOT, CELLE, esigi, leggi, leggi_json

LEDGER = "94755d039839c6eec9814bb7b32cc424619bd5cb228ad29ab5e1c6d10a2a5d3a"
TRAIN = dict(zip(("mv-mt-cc","mv-mt-de","mv-mt-ce","mv-mt-dc"),CELLE,strict=True))
OPS = ["mv-mt-cpu",*TRAIN,"mv-mt-fine"]
FIRMA = A.C.impronta([list(CELLE.items()),M.INDICI,LEDGER,8192])


def checkout():
    """Confronto dei byte di ogni blob anche con stat obsoleto o assume-unchanged."""
    git = A.guardia.git
    esigi(not git("diff","--cached","HEAD"),"indice Git")
    for record in git("ls-tree","-rz","HEAD").split(b"\0")[:-1]:
        info,n = record.split(b"\t",1)
        mode,kind,h = info.split()
        p = Path(os.fsdecode(n))
        esigi(kind==b"blob" and mode in (b"100644",b"100755") and p.resolve()==Path.cwd()/p and
              bool(p.stat().st_mode & 0o100)==(mode==b"100755"),str(p))
        if n!=b"runs/ledger.tsv":
            b = p.read_bytes()
            esigi(hashlib.sha1(b"blob %d\0"%len(b)+b).hexdigest()==h.decode(),str(p))
    for base in ("src","scripts"):
        esigi(not git("ls-files","--others","--",base,":(exclude)**/__pycache__/**",
                      ":(exclude)**/*.pyc"), "file estranei "+base)


def legami(sha,ids):
    checkout()
    return J.legami(sha,ids,ops=OPS,firma=FIRMA,ledger=LEDGER,righe=1922,limite="matrice-training")


def destinazioni(ids,sha):
    prodotti = dict(zip(CELLE,ids[1:]))
    for _,_,c in A.celle():
        d = M.run(c)
        esigi(d.resolve()==d and not os.path.lexists(M.ricetta.cartella_registrazione(d)), "alias o parziale")
        if c not in prodotti:
            esigi(not os.path.lexists(d), "destinazione presente "+c)
            continue
        j = prodotti[c]
        x = leggi_json(ROOT/j/"produzione.json")
        esigi(x["job"]==j and x["sha"]==sha and x["cella"]==c and x["ricetta"]==CELLE[c],"produttore")
        M.O.struttura(d,U.EPOCA)
        esigi(all(P.file_entry(d/n)==f for n,f in x["registri"].items()),"registri "+j)
        for k in U.EPOCA:
            ck = x["checkpoint"][str(k)]
            p = d/f"checkpoint/passo-{k:06d}/identita.json"
            esigi(ck["job"]==j and P.file_entry(p)==ck["identita"] and
                  all(P.sha256_file(d/n)==h for n,h in ck["file"].items()), "checkpoint "+j)


def risorse(op,job,sha):
    e = os.environ
    gpu = op in TRAIN
    cpu,gb,durata = (4,96,"01:15:00") if gpu else (8,64,"00:25:00" if op==OPS[0] else "00:20:00")
    campi = subprocess.check_output(["scontrol","show","job","-o",job],text=True).split()
    info = dict(c.split("=",1) for c in campi if "=" in c)
    attesi = dict(JobId=job,JobName=op,Account="castelnuovo",QOS="castelnuovo_qos",Partition="mat",
                  Requeue="0",Restarts="0",TimeLimit=durata,Comment=sha,WorkDir=str(ROOT.parents[1]))
    esigi(all(info[k]==v for k,v in attesi.items()) and int(e["SLURM_CPUS_PER_TASK"])==cpu
          and int(e["SLURM_CPUS_ON_NODE"])<=12 and int(e["SLURM_MEM_PER_NODE"])==gb*1024
          and e["SLURM_JOB_NODELIST"]=="lagrange0" and e.get("SLURM_RESTART_COUNT","0")=="0"
          and Path.cwd()==ROOT.parents[1] and
          Path(e["RUN_PYTHON"])==Path(sys.executable)==Path.cwd()/"venvs/current/bin/python", "assegnazione")
    tres = dict(t.split("=") for t in info["AllocTRES"].split(","))
    esigi(tres["mem"]==f"{gb}G" and int(tres["cpu"])==cpu and int(tres.get("gres/gpu",0))==int(gpu)
          and (torch.cuda.is_bf16_supported() if gpu else not torch.cuda.is_initialized()), "TRES")
    return dict(nodo=platform.node(),python=sys.executable,versioni=dict(python=platform.python_version(),
                torch=str(torch.__version__),cuda=torch.version.cuda,transformers=transformers.__version__),
                slurm={k:info[k] for k in (*attesi,"ReqTRES","AllocTRES")},gpu=A.caricamento.gpu() if gpu else None)


def controllo(op,out,ids):
    sha = J.ambiente(op,out,ids,OPS)
    ris = risorse(op,out.name,sha)
    links = legami(sha,ids)
    destinazioni(ids,sha)
    eq,lotti = M.autentica(ROOT)
    esigi(ris["versioni"]==eq["rc"]["ambiente"]["versioni"],"versioni")
    basi = M.memoria(eq)
    for c in CELLE:
        p = M.percorso(c)
        ref = leggi_json(ROOT/"33635"/c/"verifica-33635.json")
        M.identita(c,p,T.carica_ricetta(p),eq,ref)
        if ids:
            M.verifica_cpu(c,ROOT/ids[0],ids[0],sha,ref)
    P.refuse_existing(out)
    esigi(not out.is_symlink(),"alias job")
    out.mkdir()
    print(op,out,ris,links,flush=True)
    avvio = dict(job=out.name,op=op,sha=sha,precedenti=links,piano=FIRMA,origini=M.INDICI,
                 ledger=LEDGER,ambiente=ris,basi=basi,ricette=CELLE,limite=8192,cella=TRAIN.get(op))
    P.write_new_json(out/"avvio.json",avvio)
    return avvio,eq,lotti


def pubblica(out,avvio,start):
    ids = list(avvio["precedenti"])
    esigi(leggi_json(out/"avvio.json")==avvio and legami(avvio["sha"],ids)==avvio["precedenti"],"legami")
    eq,_ = M.autentica(ROOT)
    esigi(M.memoria(eq)==avvio["basi"],"basi RMS")
    if avvio["op"] in TRAIN:
        ids.append(out.name)
    else:
        esigi(not torch.cuda.is_initialized(),"CUDA nel job CPU")
    destinazioni(ids,avvio["sha"])
    P.write_new_json(out/"indice.json",dict(avvio,ok=True,files=J.prodotti(out),secondi=time.monotonic()-start))
    print("indice",out,P.sha256_file(out/"indice.json"),flush=True)


def iniziali(eq):
    for via in ("c3","diretto"):
        n = via+"-iniziale.json"
        S.autentica(ROOT,"33551",n)
        x = leggi_json(ROOT/"33551"/n)
        inv = eq["gruppi"][via]
        d = ROOT.parent/"iniziali"/f"mv-ini-{via}-33551"
        esigi(x["inventario"]==inv and all(P.file_entry(d/Path(f["path"]).name)==f for f in x["file"]),via)
        w = M.load_file(str(d/S.PESI_FILE))
        esigi(w.keys()==inv.keys() and T.impronta_file_adapter(d/S.PESI_FILE)==M.iniziale(inv)
              and all(list(t.shape)==inv[k]["forma"] and t.dtype==torch.float32 for k,t in w.items())
              and all(v==inv[k] for k,v in eq["gruppi"]["diretto"].items()),"iniziali")
        cfg = eq["celle"][via+"-compatta"]["config"]
        gruppi = T.gruppi_ottimizzatore(cfg,list(w.items()))
        esigi(gruppi=={k:v["gruppo"] for k,v in inv.items()},"gruppi CPU")


def prepara(out,sha,eq,lotti):
    v = os.statvfs(ROOT)
    spazio = dict(disponibili=v.f_bavail*v.f_frsize,inode=v.f_favail,checkpoint_GiB=7.43,
                  quota=shutil.which("quota"))
    if spazio["quota"]:
        spazio["riscontro"] = subprocess.check_output(["quota","-s"],text=True)
    P.write_new_json(out/"spazio.json",spazio)
    print(spazio,flush=True)
    esigi(spazio["disponibili"]>=12*1024**3 and spazio["inode"]>1000,"spazio per checkpoint, registri e temporanei")
    iniziali(eq)
    esigi(S.prefisso(ROOT,ROOT,8192)[0]==lotti,"piano Linux e geometrie")
    R.verifica_cpu(ROOT,out,ROOT/"33634",prefissi=CELLE)
    for c in CELLE:
        M.verifica_cpu(c,out,out.name,sha,leggi_json(ROOT/"33635"/c/"verifica-33635.json"))


def finale(out,ids,sha,eq,lotti,basi):
    iniziali(eq)
    tab = {}
    denom = {S.fonte(c).split("-")[1]:[p["denominatore"] for p in leggi(Z.destinazione(c)/"passi.jsonl")]
             for c in Z.CELLE}
    for c,j in zip(CELLE,ids[1:],strict=True):
        x = M.produzione(c,j,sha,ROOT/ids[0],eq,lotti,basi)
        esigi(x==leggi_json(ROOT/j/"produzione.json"),"certificato "+j)
        d = M.run(c)
        ds = [p["denominatore"] for p in leggi(d/"passi.jsonl")]
        esigi(ds==denom[x["supervisione"]],"denominatori")
        esigi((d/"consumati.tsv").read_bytes()==(M.run(next(iter(CELLE)))/"consumati.tsv").read_bytes(),"consumi")
        tab[d.name] = dict(x["checkpoint"]["8192"],via=x["via"],supervisione=x["supervisione"],
                           iniziale=x["iniziale"]["adapter_sha256"],basi=x["pesi"],
                           certificato=P.file_entry(ROOT/j/"produzione.json"))
    for c in Z.CELLE:
        x = eq[c]
        tab[Z.destinazione(c).name] = dict(x["finali"],via="memoria",supervisione=S.fonte(c).split("-")[1],
             sha=x["tratti"][-1]["codice"]["commit"],iniziale=x["ambiente"]["inizializzazione"]["adapter_sha256"],
             basi=x["ambiente"]["pesi"])
    P.write_new_json(out/"matrice.json",tab)


def cpu(op,out,ids):
    start = time.monotonic()
    esigi(op in (OPS[0],OPS[-1]),"job CPU")
    avvio,eq,lotti = controllo(op,out,ids)
    if ids:
        finale(out,ids,avvio["sha"],eq,lotti,avvio["basi"])
    else:
        prepara(out,avvio["sha"],eq,lotti)
    pubblica(out,avvio,start)


def campione(step,names,examples,b,righe,png):
    esigi("memory_layout" not in b and int(b["num_examples"])==8,"layout")
    for j,(n,e,r) in enumerate(zip(names,examples,righe,strict=True)):
        l,k,p = r["prefisso"],r["lunghezza"],r["patch"]
        ids = e.input_ids.tolist()
        prefix,target = ids[:l],ids[l:]
        esigi(r["id"]==n and step==r["passo"] and r["sha_png"]==hashlib.sha256(png[n]).hexdigest()
              and len(e)==k and len(target)==r["token"] and target[-1]==151643 and target.count(151643)==1
              and prefix[-2:]==[151665,151666] and A.C.impronta(prefix)==r["sha_prefisso"]
              and prefix.count(T.IMAGE_PAD_ID)==r["visivi"] and A.C.impronta(target)==r["sha_target"]
              and b["input_ids"][j].tolist()==ids+[151643]*r["padding"]
              and b["labels"][j].tolist()==[T.IGNORE]*l+target+[T.IGNORE]*r["padding"]
              and b["labels"][j,1:][l-1:k-1].tolist()==target
              and b["position_ids"][j].tolist()==list(range(r["larghezza"])), "target o coda "+n)
        pixels = b["pixel_values"][j]
        esigi(b["spatial_shapes"][j].tolist()==list(e.grids[0])==r["griglia"] and len(e.patches[0])==p
              and hashlib.sha256(pixels[:p].numpy()).hexdigest()==r["sha_patch"]
              and not pixels[p:].any() and len(pixels)==p+r["padding_patch"]
              and b["pixel_attention_mask"][j].tolist()==[1]*p+[0]*r["padding_patch"],"patch "+n)


class Controllo:
    def __init__(self,out,ids,avvio,eq,lotti,start):
        self.out,self.ids,self.avv,self.eq,self.lotti,self.start = out,ids,avvio,eq,lotti,start
        self.c = avvio["cella"]
        via,self.sup = self.c.split("-")
        self.inv = eq["gruppi"][via]
        self.ref = leggi_json(ROOT/ids[0]/self.c/f"verifica-{ids[0]}.json")
        self.campioni = {x["passo"]:x["righe"] for x in leggi(ROOT/"33635/campione.jsonl")
                         if not x["memoria"] and x["colonna"]==self.sup and x["passo"]<8}
        esigi(set(self.campioni)==set(range(8)) and lotti[0]["tipo"]=="mm" and lotti[0][self.sup[0]]==33,
              "campioni del primo ciclo")
        self.n = 0

    def preparazione(self,prep,limite):
        v = json.loads(json.dumps(prep["rapporto"]))
        esigi(limite==len(prep["piano"].lotti)==8192 and prep["cfg"]==self.ref["config"]
              and all(v[k]==self.ref[k] for k in v) and prep["percorsi"]["destinazione"]==M.run(self.c)
              and all(not p or p.resolve()==p for p in prep["percorsi"].values()), "preparazione")
        self.png = prep["png"]

    def modello(self,m):
        M.manifest(self.c,json.loads(json.dumps(m)),self.ref,self.out.name,self.avv["sha"],self.eq)
        esigi(m["codice"]==P.code_identity(Path.cwd()) and m["gpu"]==self.avv["ambiente"]["gpu"],"GPU o codice")

    def avvio(self,adapter,params,opt):
        nomi = {id(p):n for n,p in params}
        esigi(adapter==M.iniziale(self.inv) and all(t.device==torch.device("cuda",0) for n,t in params),
              "adapter caricato")
        self.ordine = [[nomi[id(p)] for p in g["params"]] for g in opt.param_groups]

    def zero(self,dettagli,eff,basi):
        esigi(basi==self.avv["basi"] and M.gruppi(self.ref["config"],self.inv,dettagli,eff)==self.ordine,
              "basi o gruppi")
        P.write_new_json(self.out/"zero.json",dict(iniziale=M.iniziale(self.inv),gruppi=self.ordine,
                         basi=basi,effettivi=eff,dettagli=dettagli))

    def lotto(self,step,names,examples,b):
        l = self.lotti[step]
        esigi(self.n==step==l["passo"] and list(names)==l["ids"],"ordine")
        S.controlla_label(examples,b["labels"],l[self.sup[0]])
        if step in self.campioni:
            campione(step,names,examples,b,self.campioni[step],self.png)
            P.write_new_json(self.out/f"lotto-{step}.json",dict(l,colonna=self.sup,righe=self.campioni[step]))
        self.n += 1

    def certifica(self):
        esigi(self.n==8192,"numero di aggiornamenti")
        x = M.produzione(self.c,self.out.name,self.avv["sha"],ROOT/self.ids[0],self.eq,self.lotti,self.avv["basi"])
        P.write_new_json(self.out/"produzione.json",x)
        pubblica(self.out,self.avv,self.start)


def richiesta(op,path,limite,caricata,job,dest,device,ids):
    c = TRAIN[op]
    esigi(os.environ["SLURM_JOB_ID"]==job and len(ids)==OPS.index(op) and path==M.percorso(c)
          and type(limite) is int and limite==8192 and dest==M.run(c) and not os.path.lexists(dest)
          and torch.device(device)==torch.device("cuda",0) and T.carica_ricetta(path)==caricata
          and caricata[2]==CELLE[c] and os.environ["CONFIG_PATH"]==str(path),"richiesta")


def prima(path,limite,caricata,job,dest,device):
    start = time.monotonic()
    op = os.environ["SLURM_JOB_NAME"]
    ids = os.environ["SV_PRIOR"].split(":")
    esigi(op in TRAIN,"training")
    richiesta(op,path,limite,caricata,job,dest,device,ids)
    out = ROOT/job
    return Controllo(out,ids,*controllo(op,out,ids),start)


if __name__=="__main__":
    cpu(sys.argv[1],Path(sys.argv[2]),sys.argv[3:])
