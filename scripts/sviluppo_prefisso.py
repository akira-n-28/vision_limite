"""Fonti immutabili del pilota. Lo stesso controllo del prefisso gira sul Mac e nei job."""
from collections import Counter
import hashlib
import math
from pathlib import Path
import shutil

from safetensors.torch import load_file
import torch

import memoria_cpu as A
from memoria_cpu import D, P, T, esigi, leggi, leggi_json, ricetta

SHA = {
    "oc": "6be06b67a6bcade74b082b6a49877bcf4212b36a9688545f5ba67d2adb7ce7b9",
    "rc": "1630d266126061f37ea804049864e23f53593e7ee0e48d6b833e447e2cb039f3",
    "re": "45722a4bd2903794f2070de062a21eb625dd4cc1f2fd78a8949721c75d7e49bb",
    "oe": "b021a813961ccdfb5fe526cd21b480857cdb3a3d524be7c5ec0aa34ceaaab8e1",
}
CELLE = tuple(SHA)
NOME = "mv-sviluppo-1024"
PREFISSO = "117a4575ac853f3a413ea4d278fae12022205cbbd8bee9b9bc35dc501bffa0b3"
PESI = "a6a4255be575b3b3a0de548a1caa5ee341435b9540b7c9c4db1518e34f3c4606"
PESI_FILE = "vl_adapter.safetensors"
TAPPE = (64, 256, 512, 1024)


def nome(c):
    esigi(c in CELLE, "cella")
    return NOME+"-"+c


def file_ricetta(c):
    return Path("config/runs")/(nome(c)+".json")


def scala(c):
    return "rms" if c[0]=="r" else "originale"


def fonte(c):
    return "memoria-"+("compatta" if c[1]=="c" else "esplicita")


def autentica(root, job, *nomi):
    d = root/job
    esigi(P.sha256_file(d/"indice.json")==A.CPU_OK[job], job)
    idx = leggi_json(d/"indice.json")
    esigi(idx["job"]==job and idx["ok"] is True and idx["sha"]==A.BASE_CPU
          and idx["precedenti"]==({} if job=="33551" else {"33551":A.CPU_OK["33551"]}), job)
    for n in nomi:
        f = idx["files"][n]
        p = d/n
        esigi(p.stat().st_size==f["bytes"] and P.sha256_file(p)==f["sha256"]
              and f["path"]==f"/home/lebone/vision_limite/outputs/recupero-c3/{job}/{n}", n)
    return idx


def celle(root):
    comune = None
    for c in CELLE:
        f = fonte(c)+".json"
        autentica(root, "33551", f)
        originale, cfg0, _ = T.carica_ricetta(root/"33551"/f)
        r, cfg, sha = T.carica_ricetta(file_ricetta(c))
        esigi(sha==SHA[c] and cfg==dict(cfg0,scala_lettori=scala(c),
              inizializzazione=cfg["inizializzazione"]), "config "+c)
        originale.update(nome=nome(c), scopo="Sviluppo Memoria, solo prefisso 1024 di 8192",
                         destinazione="${OUTPUT_ROOT}/runs/"+nome(c))
        m = originale["modello"]
        m["scala_lettori"] = scala(c)
        esigi(m["adapter_iniziale"]["sha256"]==PESI, "SHA iniziale")
        if scala(c)=="rms":
            m["adapter_iniziale"].update(percorso="${OUTPUT_ROOT}/mv-sviluppo-1024/zero-rms",
                origine="33551 seme 0, stessi byte e gate nulli, descrittore RMS (origine.json)")
        esigi(not ricetta.differenze(r,originale), "bozza "+c)
        if comune is None:
            comune = cfg0
        esigi(cfg0==comune, "supervisione")
    return comune


def lr(passo):
    """Indice zero del registro. Il primo punto del coseno è ancora il picco."""
    f = (passo+1)/410 if passo<410 else (1+math.cos(math.pi*((passo-410)/7782)))/2
    return {"normuon":.006*f, "adamw":.0005*f}


PREFIX = {
    1024:(PREFISSO,6889,2817,13,411313,510878),
    2048:("d56fd4656ba90b9814e23c9b1d613fd08750413f6ad9ec679cf17613f151f8aa",11950,3848,239,822466,1021319),
    3072:("a89c91ae6fd0b2debd65eabce4ee8df8916a102be7d3b54314f6d4a2f1686777",16186,4084,1285,1233156,1531285),
    4096:("a98d1a3ec8023084fc0e79fa022ade48134e37b0fce769d056bddf31df02b131",20136,4096,4096,1643859,2041423),
    5120:("f646bc9090eb59ecf5ee6406933f75c4bd134ba874834c780f0b4f6d687e9d6d",24206,4096,10,2054700,2551395),
    6144:("bf58f9f8f085f4f6d21fb3e4bcea126afa78cca5ea39d82fc2999df46ceb935d",28245,4096,266,2465880,3061848),
    7168:("7546b956f395ff62f6a0959dc273851d34a8c8d7cc9eee4de962f55dbe85b0f3",32241,4096,1309,2877257,3572772),
    8192:("31978a52c8f4ba35bcca23244022195f8a3ee4c02f9fbdacf1834181166bdfaa",36199,4096,4096,3288304,4083432),
}


def complementari(esposti):
    esigi(esposti[32767]["scena"]=="pv-78f7302bf76c8a28cff44f20" and
          esposti[32768]["scena"]=="pv-7c6498eacf2ddce5143aa69b" and
          len({x["png"] for x in esposti[32768:]})==20159,"confine del secondo passaggio")
    viste = {}
    for j in (1,2):
        parte = esposti[32768*(j-1):32768*j]
        esigi(Counter(x["compito"] for x in parte)==
              dict(mm=16384,lettura=4096,estrazione=4096,figura=4096,premesse=4096)
              and sum(x["fonte"]=="mm-1" for x in parte)==16384
              and sum(x["sola_y"] for x in parte if x["compito"]=="lettura")==2048,"metà")
        for x in parte:
            esigi(x["passaggio"]==j,"passaggio")
            if x["fonte"]!="mm-1":
                g = viste.setdefault(x["geometria"],{})
                g[j,x["compito"]] = x
    esigi(len(viste)==4096,"geometrie")
    for g in viste.values():
        a,b = g[1,"lettura"],g[2,"lettura"]
        esigi(len(g)==8 and len({v["png"] for v in g.values()})==1 and
              a["ruolo"]!=b["ruolo"] and a["sola_y"]!=b["sola_y"] and
              all({g[j,t]["operazione"] for j in (1,2)}=={"somma","prodotto"}
                  for t in ("figura","premesse")),"viste complementari")


def prefisso(root, dati, fine=1024):
    esigi(fine in PREFIX, "confine")
    D.verifica(dati,33487,"metadati.jsonl")
    meta = {r["scena"]:r for r in leggi(dati/"33487/metadati.jsonl")}
    esigi(len(meta)==65536,"ID metadati")
    lotti, esposti = [], []
    for c in ("oc","oe"):
        f = fonte(c)
        autentica(root,"33552",f+"/piano.tsv",f+".jsonl")
        p = root/"33552"/f/"piano.tsv"
        raw = p.read_bytes().splitlines(keepends=True)
        esigi(len(raw)==65537 and P.sha256_file(p)==D.PIANO and
              hashlib.sha256(b"".join(raw[:8193])).hexdigest()==PREFISSO, "TSV")
        prof = leggi(root/"33552"/(f+".jsonl"))
        esigi(len(prof)==8192, "label")
        for j,x in enumerate(prof[:fine]):
            coppie = [v.decode().rstrip("\n").split("\t") for v in raw[1+8*j:9+8*j]]
            ids = [v[1] for v in coppie]
            esigi(j==x["passo"] and x["segmenti"]["EOS"]==8 and
                  sum(x["segmenti"].values())==x["denominatore"] and
                  all(k==str(j) and meta[i]["compito"]==x["tipo"] and meta[i]["passaggio"]==1+j//4096
                      for k,i in coppie), "lotto")
            if c=="oc":
                esposti.extend(meta[i] for i in ids)
                lotti.append(dict(passo=j,ids=ids,tipo=x["tipo"],lr=lr(j)))
            esigi(lotti[j]["ids"]==ids, "ordine")
            lotti[j][c[1]] = x["denominatore"]
    for k,(digest,png,tot,complete,c,e) in PREFIX.items():
        if k>fine:
            break
        v = esposti[:8*k]
        g = Counter(r["geometria"] for r in v if r["fonte"]!="mm-1")
        esigi(hashlib.sha256(b"".join(raw[:1+8*k])).hexdigest()==digest and
              len({r["scena"] for r in v})==8*k and len({r["png"] for r in v})==png and
              len(g)==tot and Counter(g.values())[4 if k<=4096 else 8]==complete and
              [sum(b[t] for b in lotti[:k]) for t in "ce"]==[c,e], "prefisso "+str(k))
        if k==1024:
            esigi(Counter(r["fonte"] for r in v)=={"mm-1":4096,"train":996,"train-2048":1038,"train-4096":2062}
                  and Counter(g.values())=={1:1745,2:878,3:181,4:13}, "esposizioni")
        if k in (1024,4096):
            esigi(Counter(x["tipo"] for x in lotti[:k])==
                  dict(mm=k//2,lettura=k//8,estrazione=k//8,figura=k//8,premesse=k//8),"compiti")
        if k==4096:
            esigi(Counter(r["fonte"] for r in v)["mm-1"]==16384 and
                  len({(r["geometria"],r["compito"]) for r in v if r["fonte"]!="mm-1"})==16384,"viste")
    if fine==8192:
        complementari(esposti)
    return lotti, set(g)


def inventario(pesi, inv):
    esigi(len(pesi)==26 and pesi.keys()==inv.keys(), "nomi")
    for n,t in pesi.items():
        v = inv[n]
        esigi(t.dtype==torch.float32 and list(t.shape)==v["forma"] and
              hashlib.sha256(t.reshape(-1).numpy().tobytes()).hexdigest()==v["sha256"]
              and (not n.endswith(".alpha") or t.item()==0), n)


def zero(root, crea=False):
    autentica(root,"33551","memoria-iniziale.json")
    origine = leggi_json(root/"33551/memoria-iniziale.json")
    base = root.parent/"iniziali/mv-ini-memoria-33551"
    rms = root.parent/NOME/"zero-rms"
    for f in origine["file"]:
        esigi(P.file_entry(base/Path(f["path"]).name)==f, "origine del 33551")
    esigi(origine["semi"]["seme_principale"]==0 and P.sha256_file(base/PESI_FILE)==PESI, "seme")
    meta = dict(leggi_json(base/"vl_config.json"),scala_lettori="rms")
    link = dict(job="33551", sorgente=str(base), pesi=PESI, indice=A.CPU_OK["33551"],
                scala_lettori="rms", inizializzazione=origine["semi"], passo=0)
    if crea:
        rms.mkdir(parents=True)
        shutil.copyfile(base/PESI_FILE,rms/PESI_FILE)
        P.write_new_json(rms/"vl_config.json",meta)
        P.write_new_json(rms/"origine.json",link)
    esigi(leggi_json(rms/"origine.json")==link and leggi_json(rms/"vl_config.json")==meta
          and P.sha256_file(rms/PESI_FILE)==PESI, "descrittore RMS")
    for d in (base,rms):
        inventario(load_file(str(d/PESI_FILE)), origine["inventario"])
    for c in CELLE:
        r,cfg,_ = T.carica_ricetta(file_ricetta(c))
        d = ricetta.percorsi(r)["adapter_iniziale"]
        esigi(d==(rms if c[0]=="r" else base) and d.resolve()==d, "cartella iniziale")
        T.verifica_inizializzazione(cfg,d)
    return origine


def controlla_label(esempi, labels, attesi):
    esigi(len(esempi)==len(labels)==8 and int((labels[:,1:]!=T.IGNORE).sum())==attesi,"shift")
    for e,row in zip(esempi,labels):
        y = torch.as_tensor(e.labels)
        esigi(y[0]==T.IGNORE and y[-1]==151643 and torch.equal(y,row[:len(y)])
              and (row[len(y):]==T.IGNORE).all(), "collazione")


# Il job 33576 ha terminato le quattro CLI, poi ha rifiutato la firma aggregata.
# Si autenticano solo i prodotti completi controllati sul Mac, non l’esito del job.
PRIMO = "bff96c04219eb2d4f0d9682c92dbb884335f8349"
PROFILO = "648c113a8742b0b10016c815823142cd852bf3a7e1488915a7c9b66144989e73"
VERIFICHE = {
    "oc":"c75924a67fab898cf9596d71fe4a0dd40d812c723bbf82116e30d736153a5f1d",
    "rc":"d93dc0c5b4b408805b833d9f7285b02015e9ec2d8b3f32632b5f0e5187d5b334",
    "re":"c26aa55465d950f9c9c5465c6335f8542a417d8c3be984fb8a32a4b9c9930d63",
    "oe":"7ea8f70ef4b4c0f08f899da9aa2a4ba4509a7a78d5e37cd8940c45cee332bf1d",
}


def confronta_prefisso(root,out):
    p = out/"prefisso.jsonl"
    esigi(P.sha256_file(p)==PROFILO and leggi(p)==prefisso(root,root)[0],"LR nativi, ordine e label")


def riprendi_cpu(root,out):
    A.assenti()
    celle(root)
    zero(root)
    D.verifica(root,33487,"VT/manifest.json","VT/selezione.jsonl","VT/"+D.TAR)
    autentica(root,"33551","Esplicita/manifest.json","Esplicita/selezione.jsonl","Esplicita/"+D.TAR)
    src = root/"33576"
    confronta_prefisso(root,src)
    shutil.copyfile(src/"prefisso.jsonl",out/"prefisso.jsonl")
    for c in CELLE:
        (out/c).mkdir()
        for f in ("piano.tsv","verifica-33576.json"):
            shutil.copyfile(src/c/f,out/c/f)
        rep = certificato(out,c)
        r = ricetta.carica(file_ricetta(c))
        ricetta.controlla_pesi(r,A.caricamento.pesi(r["modello"]))
        esigi(rep["destinazione"]==dict(stato="nuova",cartella=str(ricetta.percorsi(r)["destinazione"])),
              "verifica destinazione")
    P.write_new_json(out/"origine-33576.json",dict(job="33576",sha=PRIMO,esito="failed",
                     verifiche=VERIFICHE,prefisso=PROFILO,piano=D.PIANO,certificazione=out.name))


def certificato(out,c):
    file = out/c/"verifica-33576.json"
    esigi(P.sha256_file(file)==VERIFICHE[c],"SHA verifica "+c)
    rep = leggi_json(file)
    esigi(rep["esito"]=="conforme" and not rep["cuda_inizializzata"] and rep["ricetta"]["sha256"]==SHA[c]
          and rep["codice"]["commit"]==PRIMO and rep["uscita"]==0 and str(rep["job_id"])=="33576"
          and P.sha256_file(out/c/"piano.tsv")==D.PIANO and rep["ricetta"]["contenuto"]==ricetta.carica(file_ricetta(c)),
          "verifica "+c)
    return rep
