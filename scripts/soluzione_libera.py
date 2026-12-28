"""Lotti autentici, risposte fisiche e attribuzione alle due catene logiche."""
from contextlib import contextmanager, ExitStack
from pathlib import Path
import platform
import subprocess
import torch
import transformers

import soluzione_piano as D
from soluzione_piano import A, C, E, F, L, P, PR, PURO, ROOT, Z, esigi, leggi_json, leggi
from sviluppo_piano import G


def decodifica(proc,g,limite):
    E.arresto(g,limite)
    esigi(G.generation.decode_until_eos(proc.tokenizer,g["token_ids"])==
          (g["testo"],g["eos"],g["token_generati"]),"ridecodifica")


def testo(proc,q):
    b = G.generation.left_pad([G.pilota.esempio_violetto(proc,q,A.CONTRATTO)])
    t = b["input_ids"][0].tolist()
    esigi(set(b)=={"input_ids","attention_mask"} and b["attention_mask"].all() and
          t[-2:]==[151665,151666] and not set(t)&{151652,151653,151655},"testo puro")
    return b


def figura(proc,x):
    raw = (ROOT/"33485"/x["immagine"]).read_bytes()
    w,h = x["forma"]
    esigi(F.I.immagine(x["immagine"],raw,[w,h])["sha256"]==x["sha256"],"PNG")
    ex = A.dati.esempio(proc,raw,x["domanda"],None,A.CONTRATTO)
    b = G.generation.left_pad([ex])
    plain = testo(proc,x["domanda"])
    esigi(all(torch.equal(plain[k],b[k]) for k in plain) and ex.input_ids.tolist()==x["prompt"]
          and 0<=ex.memory_start<len(ex.input_ids) and b["memory_layout"].tolist()==[[ex.memory_start,-1,0]]
          and b["spatial_shapes"].tolist()==[[h//16,w//16]] and b["pixel_attention_mask"].all()
          and G.tensore(b["pixel_values"])==x["pixel"],"Memoria")
    return b


def processore():
    proc = A.caricamento.processore("siglip2",list(A.memoria.SITI))
    esigi(F.G.template(proc)==F.TEMPLATE and proc.patch_order==A.caricamento.ORDINE_PATCH["siglip2"]
          and proc.memory and A.CONTRATTO==F.TEMPLATE["contratto"],"template")
    return proc


def contratti(proc,p,libere,puro):
    ctx = leggi_json(A.caricamento.snapshot_violetto()/"config.json")["max_position_embeddings"]
    batch,distinti = {},{}
    for i,x in p["libere"].items():
        b = figura(proc,x)
        batch[i] = dict(layout=b["memory_layout"].tolist(),griglia=b["spatial_shapes"].tolist(),
                        impronte={n:G.tensore(t) for n,t in b.items()})
        esigi(len(x["prompt"])+3072<=ctx,"contesto")
        e = testo(proc,D.V.LETTURA)
        for c in D.CELLE:
            r = libere[c][i,"estrazione"]
            esigi(e["input_ids"].tolist()==[r["prompt"]],"richiesta originale")
            decodifica(proc,r["g"],128)
        y = puro[i]["ingresso"]
        esigi(testo(proc,y["prompt"])["input_ids"].tolist()==[y["ids"]],"prompt storico")
        decodifica(proc,puro[i]["g"],3072)
    for r in p["indice"]:
        k = r["fisica"]
        if not k:
            continue
        b = testo(proc,r["testo"])
        t = b["input_ids"][0].tolist()
        x = dict(prompt=r["testo"],ids=t,immagine=None,sha256=None,**F.TEMPLATE,
                 decoder_sha=F.DECODER,modello=PURO,limite=3072)
        esigi(len(t)+3072<=ctx and distinti.setdefault(k,dict(ingresso=x,id=r["id"],png=r["png"],
              maschera=b["attention_mask"][0].tolist(),candidato=r["candidato"]))["ingresso"]==x,"condivisione")
    esigi(len(distinti)==78,"fisiche")
    for x in distinti.values():
        a = dict(condizione="estratta",pannello="finale",id=x["id"],png=x["png"],
                 modello=PURO,limite=3072,immagine=None)
        x["storico"] = F.riuso(a,x["ingresso"],puro[x["id"]])
        esigi(bool(x["storico"])==x["candidato"],"contratto diverso")
    return dict(integrate=batch,distinti=distinti,contesto=ctx,patch=proc.patch_order)


def basi(c):
    return leggi_json(ROOT/D.CELLE[c][0]/"produzione.json")["basi"]


def decoder(lm):
    esigi(not lm.training and lm.head_precision_mode=="oracle_exact" and
          next(lm.parameters()).dtype==torch.bfloat16 and Z.impronta(lm)==F.DECODER and
          not any(t._forward_hooks or t._forward_pre_hooks for t in lm.modules()),"decoder puro")


def certifica(p):
    for c,ck in p["pesi"].items():
        D.verifica_file(c,ck,True)
        _,cfg,_ = D.S.T.carica_ricetta(D.S.file_ricetta(c))
        m,_,_ = A.caricamento.costruisci(cfg,"cpu",adapter=Path(ck["percorso"]))
        try:
            esigi(Z.basi(m)==basi(c) and G.impronta(m)==ck["adapter"],"basi CPU")
        finally:
            m.remove_hooks()
        del m
    decoder(A.caricamento.carica_violetto("cpu"))


def hook(m):
    return [(id(t),list(t._forward_hooks),list(t._forward_pre_hooks)) for t in m.modules()
            if t._forward_hooks or t._forward_pre_hooks]


@contextmanager
def memoria(c,ck,out):
    D.verifica_file(c,ck)
    with Z.modello(c,Path(ck["percorso"]),basi(c)) as (m,info):
        gates = {"readers."+s+".alpha":float(r.alpha.detach()) for s,r in m.readers.items()}
        h = hook(m)
        esigi(h and gates==ck["gate"] and info["adapter"]==ck["adapter"] and
              info==leggi_json(ROOT/D.CELLE[c][1]/"carico-8192.json"),"carico")
        P.write_new_json(out/("carico-"+c+".json"),dict(info,gate=gates,hook=len(h)))
        yield m
        esigi(hook(m)==h and m._bank is None and not m._pending_sites,"ripristino")
    esigi(not m._hooks,"hook residui")
    D.verifica_file(c,ck)


def genera(m,proc,b,reg,r):
    vis = "memory_layout" in b
    lm = m.language_model if vis else m
    prima = hook(m)
    passi = []
    def verifica(_,args,y):
        esigi(torch.isfinite(y.logits).all(),"logit non finito")
        passi.append(int(y.logits[0,-1].argmax()))
    def maschera(_,args):
        if passi:
            esigi(args[2].size(1)==1 and args[2].all() and m._bank.owner is m,"visibilità decode")
    torch.cuda.reset_peak_memory_stats()
    with ExitStack() as st:
        st.enter_context(lm.register_forward_hook(verifica))
        if vis:
            for reader in m.readers.values():
                st.enter_context(reader.register_forward_pre_hook(maschera))
        g = Z.libera(m,proc,b,r,reg)
    esigi(passi==g["token_ids"] and prima==hook(m),"greedy o hook")
    decodifica(proc,g,3072)
    print(r["cella"],r["id"],g["passi"],g["arresto"],flush=True)
    return g


def richiesta(c,i,t):
    return dict(cella=c,passo=0 if c=="puro" else 8192,compito=PURO if c=="puro" else "integrata",
                id=i,prompt=t,modo="greedy",limite=3072)


def esegui(out,proc,m,c,richieste,lotti):
    reg = Z.Registro(out,richieste,c)
    tempi = {}
    try:
        for r in richieste:
            i = r["id"]
            g = genera(m,proc,lotti(i),reg,r)
            tempi[i] = dict(G.memoria(),passi=g["passi"],ttft=g["ttft_s"],secondi=g["tempo_s"])
    finally:
        reg.f.close()
        reg.lib.close()
    reg.chiudi()
    E.copertura(richieste,leggi(out/"libere.jsonl"))
    P.write_new_json(out/"profilo.json",tempi)


def integrata(out,proc,c,ck,ingressi):
    with memoria(c,ck,out) as m:
        esegui(out,proc,m,c,[richiesta(c,i,x["prompt"]) for i,x in ingressi.items()],
                lambda i:figura(proc,ingressi[i]))


def ambiente():
    driver = subprocess.check_output(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],
                                     text=True).splitlines()
    a = dict(python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,
             gpu=torch.cuda.get_device_name(),driver=sorted(set(driver)),
             venv=Path("venvs/current").resolve().name)
    h = dict(python="3.12.3",torch="2.11.0+cu129",cuda="12.9",gpu="NVIDIA H100 NVL",
             driver=["570.211.01"],venv="build-31843")
    log = ROOT.parent/"logs/pf-gen-rif-33522.out"
    esigi(P.sha256_file(log)=="6ddeaccfd06a1db151bf566af10abfcc3cd30a66d1c3272c79d67bf2020808e0","ambiente 33522")
    return dict(storico=h,corrente=a,transformers=transformers.__version__,differenze=[n for n in h if h[n]!=a[n]])


def programma(distinti,completo):
    primi = [k for i in D.SENT for k,x in distinti.items() if x["id"]==i and x["storico"]]
    esigi(len(primi)==2,"sentinelle")
    altri = [k for k,x in distinti.items() if k not in primi and (completo or not x["storico"])]
    esigi(len(altri)==(76 if completo else 19),"budget puro")
    return primi+altri


def puro(out,proc,distinti,old):
    a = ambiente()
    completo = bool(a["differenze"])
    ks = programma(distinti,completo)
    P.write_new_json(out/"ambiente.json",a)
    lm = A.caricamento.carica_violetto("cuda")
    decoder(lm)
    confronti = {}
    def lotto(k):
        x = distinti[k]
        return testo(proc,x["ingresso"]["prompt"])
    req = [richiesta("puro",k,distinti[k]["ingresso"]["ids"]) for k in ks]
    reg = Z.Registro(out,req,"puro")
    profilo = {}
    for j,r in enumerate(req):
        k = r["id"]
        g = genera(lm,proc,lotto(k),reg,r)
        profilo[k] = G.memoria()
        if j<2:
            i = distinti[k]["id"]
            esigi(i==D.SENT[j],"ordine sentinelle")
            confronti[i] = {n:g[n]==old[i]["g"][n] for n in ("token_ids","eos","arresto","passi","testo")}
            esigi(completo or all(confronti[i].values()),"divergenza sentinella")
    reg.chiudi()
    decoder(lm)
    E.copertura(req,leggi(out/"libere.jsonl"))
    P.write_new_json(out/"profilo.json",profilo)
    P.write_new_json(out/"riuso.json",dict(completo=completo,sentinelle=confronti,
        fonti={k:out.name if completo or not x["storico"] else "33522" for k,x in distinti.items()}))


def voto(g,k):
    if g is None:
        return dict(successo=False,valore=None,astensione=True)
    E.arresto(g,3072)
    return E.correggi(g,k,"integrata",None)
