"""Riscontri R1 indipendenti dai contatori del trainer. Nessun caricamento per inferenza."""
from collections import Counter,defaultdict
import math

import torch

from limite_vl import stato_tecnico as ST
from replay_piano import CFG,PROD,esigi,impronta,leggi,leggi_json,P


def confronto(via,storico,run,job,copia):
    base = storico/f"scienza-{via}-R1"
    a,b = [leggi_json(p/"confronto-1.json") for p in (base,run)]
    prev = leggi_json(base/f"esito-{PROD[via]}-0-2048.json")
    att = leggi_json(run/f"esito-{job}-0-{1 if copia else 2048}.json")
    esigi(att["job"]==job and att["nome"]==run.name and att["inizio"]==0 and
          att["limite"]==(1 if copia else 2048),"cursore")
    for k in ("ordine","gruppi","campione","precisione","precisioni","imposti"):
        ST.confronto(prev[k],att[k],k)
    esigi(a.keys()==b.keys() and a["ids"]==b["ids"] and len(a["ingressi"])==4,"confronto incompleto")
    diff = [i for i,(u,v) in enumerate(zip(a["ingressi"],b["ingressi"],strict=True)) if u!=v]
    if copia:
        for k in ("ingressi","loss","micro","gradienti","norme","tagli","coefficiente","gruppi","dopo","ids"):
            ST.confronto(a[k],b[k],"primo aggiornamento "+k)
        esigi(a==b and ST.ultimo(run) is None,"parità o stato spurio")
    else:
        esigi(diff==att["micro_diverse"] and diff in ([0],[1]),"prima microcoppia")
        for i in set(range(4))-set(diff):
            ST.confronto(a["micro"][i],b["micro"][i],"micro non trattata")
    return dict(copia=copia,micro_diverse=diff,loss=[a["loss"],b["loss"]],
                storico=P.sha256_file(base/"confronto-1.json"),attuale=P.sha256_file(run/"confronto-1.json"),
                firme={k:impronta(b[k]) for k in b},sonde=impronta(att["imposti"]),
                ingressi=[impronta(x) for x in b["ingressi"]],rng=impronta(b["dopo"]["stato"]["rng"]))


def calendario(i):
    return (i+1)/102 if i<102 else (1+math.cos(math.pi*(i-102)/(2048-102)))/2


def verifica_passo(p,ids,righe):
    n = p["passo"]
    esigi(p["lotto"]==n and p["ids"]==ids and len(set(ids))==8 and
          [m["posizioni"] for m in p["microbatch"]]==[[0,6],[1,7],[2,3],[4,5]],"ordine micro")
    totale = sum(x["utili"] for x in righe)
    esigi(p["denominatore"]==p["token_supervisionati"]==p["token_con_label"]==totale>0 and
          sum(x["patch"] for x in righe)==p["patch_valide"],"token o patch")
    loss = 0.
    for m in p["microbatch"]:
        g = [righe[j] for j in m["posizioni"]]
        t = sum(x["utili"] for x in g)
        esigi(m["token_supervisionati"]==t and m["peso"]==t/totale and
              m["lunghezza"]==max(x["lunghezza"] for x in g) and
              all(x["padding"]==m["lunghezza"]-x["lunghezza"] for x in g),"peso o padding")
        loss += m["loss"]*(t/totale)
    esigi(math.isfinite(loss) and abs(loss-p["loss"])<1e-10 and
          {x["id"]:x["token"] for x in p["compiti"]}=={x["id"]:x["utili"] for x in righe}
          and abs(sum(x["somma_ce"] for x in p["compiti"])/totale-loss)<=1e-5*(1+abs(loss))
          and p["padding"]==sum(x["padding"] for x in righe) and
          p["token_totali"]==p["padding"]+sum(x["lunghezza"] for x in righe),"loss o costi")
    picchi = dict(adamw=5e-5,normuon=6e-4,violetto=1e-5)
    esigi(set(p["gruppi"])==picchi.keys() and set(p["coefficiente"])=={"collegamenti","violetto"},"gruppi")
    for k,g in p["gruppi"].items():
        esigi(not g["assenti"] and abs(g["lr"]/picchi[k]-calendario(n))<2e-15
              and math.isfinite(g["norma"]),"gradiente o calendario "+k)
    for x in p["coefficiente"].values():
        esigi(math.isfinite(x["norma"]) and abs(x["coefficiente"]-min(1.,1/(x["norma"]+1e-6)))<2e-6,
              "clipping separato")


def registro(cpu,run,via,plan,per_id,viste,storico,spesa):
    lotti = leggi(cpu/f"lotti-{via}.jsonl")
    ingressi = {x["id"]:x for x in leggi(cpu/f"righe-{via}.jsonl")}
    log = leggi(run/"passi.jsonl")
    addebiti = [x for x in spesa if x["tipo"]=="aggiornamenti" and x["cella"]==run.name]
    val = Counter()
    tot = defaultdict(Counter)
    train = {}
    esigi(len(log)==len(lotti)==len(plan)==len(addebiti)==2048 and len(ingressi)==16384,"avanzamento")
    for n,(b,p,a,f) in enumerate(zip(plan,log,addebiti,lotti,strict=True)):
        ids = [r["id"] for r in b]
        righe = [ingressi[i] for i in ids]
        esigi(p["passo"]==n==f["lotto"]==a["passo"]-1 and p["tentativo"]==a["tentativo"] and
              p["ingressi"]==f["trattato"] and
              [i for i in range(8) if f["trattato"][i]!=f["zero"][i]]==
              [i for i in range(8) if viste[ids[i]]["donatore"]],"tentativo o firme")
        verifica_passo(p,ids,righe)
        for j,(r,y) in enumerate(zip(b,righe,strict=True)):
            x = viste[r["id"]]
            ref = per_id[r["id"]]
            esigi((x["lotto"],x["pos"])==(n,j)==(y["lotto"],y["pos"]) and x["png"]==y["png"] and
                  x["condizione"]==y["condizione"] and ref["target"]==y["target"] and
                  y["utili"]==ref["utili"] and (x["donatore"] or y["input"]==ref["input"]),"riga di consumo")
            t = r["fonte"]=="testo"
            if t:
                train[r["origine"]] = (n+1,x["condizione"])
            val.update(token=y["utili"],testo=y["utili"]*t,immagini=int(bool(y["png"])),patch=y["patch"],
                       trattati=y["utili"]*bool(x["donatore"]),padding=y["padding"],padding_patch=y["padding_patch"])
            tot[n//256,y["procedura"],x["condizione"]].update(
                righe=1,token=y["utili"],quota=y["utili"]/p["denominatore"],patch=y["patch"],
                input=y["lunghezza"],padding=y["padding"],padding_patch=y["padding_patch"])
    esigi((len(train),val["token"],val["testo"],val["immagini"],val["patch"],val["trattati"])==
          (4096,1721734,380262,14336,16079064,190332),"totali")
    ce = {}
    ref = leggi_json(storico/f"scienza-{via}-R1/ce-1024.json")
    for n in (0,1024,2048):
        rows = leggi_json(run/f"ce-{n}.json")
        for x,y in zip(rows,ref,strict=True):
            esigi(all(x[k]==y[k] for k in ("id","split","compito","caso","input","token","consumo"))
                  and math.isfinite(x["nll"]) and abs(sum(r["nll"] for r in x["parti"].values())-x["nll"])<1e-8,
                  "CE pura")
            passo,via_train = train.get(x["id"],(None,None))
            visto = passo is not None and passo<=n
            esigi(x["consumo"]==passo and x["gia_visto"]==visto and x["assegnazione"]==via_train and
                  x["consumato"]==(via_train if visto else None),"consumo CE")
        ce[str(n)] = {}
        for k in ("train","controllo"):
            g = [r for r in rows if r["split"]==k]
            t = sum(r["token"] for r in g)
            esigi(len(g)==16 and t==(2559 if k=="train" else 2599),"campione CE")
            ce[str(n)][k] = dict(token=t,ce=sum(r["nll"] for r in g)/t,visti=sum(r["gia_visto"] for r in g),
                                 trattati=sum(r["consumato"]=="estranea" for r in g))
    return dict(totali=dict(val),ce=ce,passi=sum(r["parete"] for r in log),
                picco=max(r["memoria_picco_byte"] for r in log),previsioni=[r["previsione"] for r in log if "previsione" in r],
                finestre=[dict(finestra=k[0],procedura=k[1],condizione=k[2],**v) for k,v in sorted(tot.items())])


def pesi(d,m):
    """Il digest del file è già verificato da Stato. Ricontrollo CPU dei tensori e dei cast."""
    x = torch.load(d/"stato.pt",map_location="cpu",weights_only=True,mmap=True)
    ST.confronto(m["firma"]["stato"],ST.firma(x),"stato su disco")
    esigi(x["passo"]==m["passo"] and set(x["gruppi"])=={"normuon","adamw","violetto"},"ottimizzatori")
    for g in x["gruppi"].values():
        esigi(g["calendario"]["last_epoch"]==x["passo"] and all(int(v["step"])==x["passo"]
              for v in g["stati"].values()),"orologi")
        esigi(all(torch.isfinite(t).all() for s in g["stati"].values() for t in s.values() if torch.is_tensor(t)),
              "momenti non finiti")
    for k,t in x["master"].items():
        dtype = {"torch.float32":torch.float32,"torch.bfloat16":torch.bfloat16}[m["inventario"][k]["dtype"]]
        esigi(t.dtype==torch.float32 and torch.isfinite(t).all() and
              ST.firma(t.to(dtype))==m["firma"]["pesi"][k],"cast "+k)


def stati(run,storico,via):
    base = ST.destinazione(storico/f"scienza-{via}-R1",2048)
    originale = leggi_json(base/"continuazione.json")
    for n in (256,1024,2048):
        d = ST.destinazione(run,n)
        m = leggi_json(d/"continuazione.json")
        esigi(m["extra"]["padre"]==originale["extra"]["padre"] and m["inventario"]==originale["inventario"]
              and m["fissi"]==originale["fissi"] and len(m["fissi"])==437 and
              all(m["firma"]["pesi"][k]==h for k,h in m["fissi"].items()),"basi e congelamento")
        pesi(d,m)
        print("stato verificato",via,n,m["sha256"],flush=True)
    return dict(percorso=str(d),sha256=m["sha256"],manifesto=P.sha256_file(d/"continuazione.json"),
                padre=m["extra"]["padre"],ricetta=m["file"]["ricetta.json"],prefisso=m["prefisso"],
                pesi=impronta(m["firma"]["pesi"]),sonde=impronta(m["extra"]["imposti"]))


def donatori(piano,viste,geo):
    train = {g["famiglia"]:g["png"][0] for g in geo}
    esigi(len(train)==1024 and len(viste)==16384 and len(piano)==2048,"inventario")
    for p in (0,1):
        usi = []
        for blocco in range(16):
            casi,posizioni = Counter(),Counter()
            for n in range(1024*p+64*blocco,1024*p+64*(blocco+1)):
                b = piano[n]
                g = viste[8*n:8*n+8]
                esigi([x["id"] for x in g]==[r["id"] for r in b] and
                      [x["pos"] for x in g]==list(range(8)) and
                      [x["png"] for x in g[:6]]==[r["png"] for r in b[:6]],"ID o visivi")
                x, = [r for r in g if r["donatore"]]
                f,j = x["donatore"],x["pos"]
                esigi(j in (6,7) and g[13-j]["png"] is None and train[f]==x["png"] and
                      f not in {r["famiglia"] for r in b} and x["png"] not in [r["png"] for r in b],
                      "provenienza o collisione")
                r = b[j]
                t = r["compito"].split("/")[1]
                if "analisi" in r["meta"]:
                    t += "/"+r["meta"]["analisi"]["caso"]
                casi[t] += 1
                posizioni[j] += 1
                usi.append(f)
            esigi(casi==CFG["quote"] and posizioni=={6:32,7:32},"quote")
        esigi(len(usi)==1024 and set(usi)==set(train),"molteplicità")
