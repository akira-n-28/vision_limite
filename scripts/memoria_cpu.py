"""Calibrazione tecnica 9b93999. CPU e contratti comuni ai job offline."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from multiprocessing import get_context
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import memoria_dati as D
import prevenzione_cpu as U
import prevenzione_piano as L
import prevenzione_guardia as guardia
import pilota1_addestramento as T
from memoria_dati import E, F, G, P, esigi, leggi, leggi_json, scrivi, verifica
from limite_vl import caricamento, memoria, piano, ricetta, recupero_c3 as C
from limite_vl import pilota1_dati as dati

VIE = ("c3","diretto","memoria")
SUP = ("compatta","esplicita")
ORDINE = {"c3":SUP,"diretto":SUP[::-1],"memoria":SUP}
RIF = Path("config/runs/prevenzione-c3-vt.json")
CONTRATTO = "f1-prefill-vuoto"
# La posizione in ciascuna coppia di lotti mm alterna le due serie.
CICLO = ("figura","mm","lettura","mm","premesse","mm","estrazione","mm")
CONTEGGI = {"c3":(30178816,6,13),"diretto":(15081984,2,5),"memoria":(30808068,18,8)}
SHA_E = "d8b9d1d04358c331b42aa6d2c6b28d409b476551248e9924665c42844215e2ef"


def celle():
    for via in VIE:
        for sup in ORDINE[via]:
            yield via,sup,via+"-"+sup


def assenti():
    for _,_,nome in celle():
        P.refuse_existing(Path(os.environ["OUTPUT_ROOT"])/"runs"/("mv-"+nome))


def rifiuta(fn):
    try:
        fn()
    except (ValueError,FileExistsError) as err:
        print("rifiuto atteso",str(err)[:160],flush=True)
        return
    raise RuntimeError("guardia inefficace")


def lotti_tecnici(root):
    ris = verifica(root,33485,"tecnica-singola.jsonl","tecnica-lunga.jsonl","mm-tecnica.jsonl")
    idx = verifica(root,33489,"lotti.json","ingressi.jsonl")
    verifica(root,33487,"metadati.jsonl")
    esigi(idx["riserve"]=="33485" and idx["pac"]=="33487" and idx["cpu"]=="33488","origine")
    base = root/"33485"
    rows = leggi(base/"tecnica-singola.jsonl")+leggi(base/"tecnica-lunga.jsonl")
    geos = {r["geometria"]:r for r in rows}
    mm = {r["id"]:r for r in leggi(base/"mm-tecnica.jsonl")}
    esigi(len(geos)==len(mm)==16 and all(r["split"]=="tecnica" for r in rows),"riserve")
    lib = {}
    for batch in leggi_json(root/"33489/lotti.json")["lotti"]:
        t,j = batch["tipo"],batch["forma"]
        solve = t in ("figura","premesse")
        if batch["v"]!=("VT" if solve else "S"):
            continue
        clean = []
        for pos,r in enumerate(batch["righe"]):
            s,sha = r["scena"],r["sha256"]
            y = r["target"][batch["v"]]
            esp,fam = y,None
            if t=="mm":
                x = mm[s]
                esigi(r["domanda"]==x["domanda"] and ris["file"]["mm-tecnica/"+x["immagine"]]==sha,"mm")
            else:
                x = geos[r["meta"]["geometria"]]
                fam = x["famiglia"]
                esigi(r["meta"]["fonte"]=="tecnica" and r["meta"]["famiglia"]==fam and
                      x["png"]==sha==ris["file"]["png/"+sha+".png"],"legame geometria")
                esigi(r==list(L.B.viste(x,pos,pos%2))[L.B.COMPITI.index(t)],"vista riserva")
                if solve:
                    i = G.da_specifica(x["specifica"])
                    esp = E.estendi(i,y)
                    E.verifica(i,r["meta"]["operazione"],t=="figura",y,esp)
            esigi(idx["file"]["png/"+sha+".png"]==sha,"PNG tecnico")
            clean.append(dict(scena=s,famiglia=fam,sha256=sha,domanda=r["domanda"],compatta=y,esplicita=esp))
        esigi(len(clean)==8 and (t,j) not in lib,"serie")
        lib[t,j] = clean
    allrows = sum(lib.values(),[])
    ids = {x["scena"] for x in allrows}
    png = {x["sha256"] for x in allrows}
    families = {x["famiglia"] for x in allrows if x["famiglia"]}
    train = leggi(root/"33487/metadati.jsonl")
    esigi(len(ids)==80 and len(png)==32 and len(families)==16
          and not any(x["scena"] in ids or x["png"] in png or x.get("famiglia") in families for x in train),
          "disgiunzione tecnica")
    out = []
    for cycle in range(3):
        for k,t in enumerate(CICLO):
            j = (cycle+(k//2 if t=="mm" else 0))%2
            out.append(dict(tipo=t,serie=j,righe=lib[t,j]))
    esigi(C.impronta(out)=="5025a5e5e745622ac643a067a2b27d0aa76c72adc894acfe1dda745e49a16099", "ordine Mac")
    return out


def autorizza(lotto, indice, impronte):
    esigi(0<=indice<24 and C.impronta(lotto)==impronte[indice],"origine estranea al lotto tecnico")


def guardie(lotti, impronte, foreign):
    for j,l in enumerate(lotti):
        autorizza(l,j,impronte)
    alterato = deepcopy(lotti[0])
    alterato["righe"][0] = foreign
    rifiuta(lambda:autorizza(alterato,0,impronte))


def bozza(via,nome,corpus,iniziale):
    r = ricetta.carica(RIF)
    r.update(nome=nome,scopo="Solo verifica e calibrazione tecnica 9b93999",
             destinazione="${OUTPUT_ROOT}/runs/"+nome,corpus=corpus)
    m = r["modello"]
    m["adapter_iniziale"] = iniziale
    if via!="c3":
        m.update(rami_ausiliari=[],reiniezione="diretta")
    if via=="memoria":
        m["memoria"] = list(memoria.SITI)
    r["addestramento"]["ottimizzatore"]["normuon"]["tensori"] = T.matrici_adapter(
        m["rami_ausiliari"],m.get("memoria",()))
    return r


def sorgenti(root):
    for j in D.INDICI:
        verifica(root,j)
    verifica(root,33487,"VT/manifest.json","VT/selezione.jsonl","VT/"+D.TAR)
    F.leggi_manifest(root/"33487/VT",D.VT)
    verifica(root,33488,"lotti-65536-VT.jsonl")
    cfg = ricetta.carica(RIF)
    ricetta.controlla_pesi(cfg,caricamento.pesi(cfg["modello"]))
    assenti()


def iniziali(out, manifest):
    from safetensors.torch import load_file
    common = {}
    for via in VIE:
        nome = "mv-ini-"+via+"-"+out.name
        r = bozza(via,nome,manifest["compatta"],dict(seme=0))
        file = out/(nome+".json")
        P.write_new_json(file,r)
        path = T.inizializza(file)
        rec,cfg,_ = T.carica_ricetta(path)
        ini = rec["modello"]["adapter_iniziale"]
        weights = load_file(str(path.parent/"vl_adapter.safetensors"))
        groups = T.gruppi_ottimizzatore(cfg,list(weights.items()))
        count = (sum(x.numel() for x in weights.values()),*map(list(groups.values()).count,("normuon","adamw")))
        esigi(count==CONTEGGI[via],count)
        inventory = {}
        for n,w in weights.items():
            sha = hashlib.sha256(w.reshape(-1).numpy().tobytes()).hexdigest()
            inventory[n] = dict(forma=list(w.shape),sha256=sha,gruppo=groups[n],dtype=str(w.dtype))
            if n.startswith("projector.") or n=="vision_token_embeds":
                esigi(common.setdefault(n,sha)==sha,"iniziali comuni")
            if n.startswith("aux_projectors.") and ".fc2." in n:
                esigi(not w.any(),"residuo iniziale")
        P.write_new_json(out/(via+"-iniziale.json"),dict(inventario=inventory,conteggi=count,
            file=[P.file_entry(p) for p in sorted(path.parent.iterdir())],semi=leggi_json(path.parent/"inizializzazione.json")))
        for sup in SUP:
            nome = via+"-"+sup
            r = bozza(via,"mv-"+nome,manifest[sup],ini)
            P.write_new_json(out/(nome+".json"),r)
            T.carica_ricetta(out/(nome+".json"))


def prepara(root,out):
    sorgenti(root)
    lotti = lotti_tecnici(root)
    impronte = list(map(C.impronta,lotti))
    guardie(lotti,impronte,leggi(root/"33487/metadati.jsonl")[0])
    rifiuta(lambda:P.refuse_existing(root/"33487/VT"))
    proc = caricamento.processore("siglip2",list(memoria.SITI))
    for l in (lotti[0],lotti[1],lotti[4]):
        b = tecnico_cpu(root,proc,l,"esplicita")
        esigi("memory_layout" in b and (b["labels"][:,1:]!=-100).any(),"campione")
    print("campione, provenienza e guardie conformi",flush=True)
    rows = D.materializza(root,out)
    esigi(P.sha256_file(out/"Esplicita/selezione.jsonl")==SHA_E,"Mac-Esplicita")
    manifest = {"compatta":ricetta.carica(RIF)["corpus"],
                "esplicita":dict(percorso="${OUTPUT_ROOT}/recupero-c3/"+out.name+"/Esplicita",
                                 manifest_sha256=P.sha256_file(out/"Esplicita/manifest.json"))}
    iniziali(out,manifest)
    scrivi(out/"esempi.jsonl",[dict(id=r["scena"],domanda=r["domanda"],vt=r["target"]["VT"],
          esplicita=E.estendi(G.da_specifica(g["specifica"]),r["target"]["VT"]))
          for g,j,b in list(L.B.calendario(leggi(root/"33486/geometrie.jsonl")[:4096]))[:12] for r in L.B.viste(g,j,b)
          if L.tipo(r) in ("figura","premesse")])
    P.write_new_json(out/"origine.json",dict(manifest=manifest,tecnici=impronte,
        conteggi=[len(rows),16384,49152],piano=D.PIANO,ordine=ORDINE))
    sorgenti(root)


def tecnico_cpu(root,proc,l,sup):
    examples = []
    for x in l["righe"]:
        raw = (root/"33489/png"/(x["sha256"]+".png")).read_bytes()
        esigi(dati.sha256_bytes(raw)==x["sha256"],"byte riserva")
        examples.append(dati.esempio(proc,raw,x["domanda"],x[sup],CONTRATTO))
    return T.collate(examples)


def inizializza_worker():
    global processori,contesto
    contesto = leggi_json(caricamento.snapshot_violetto()/"config.json")["max_position_embeddings"]
    processori = [caricamento.processore("siglip2",s) for s in (None,list(memoria.SITI))]


def misura(arg):
    j, rows, png = arg
    out = {}
    t = L.tipo(rows[0])
    def osserva(r,v,prefix,target,m):
        parti = r.get("parti",{}).get("VT",{"mm":r["target"]["VT"]})
        if v=="esplicita" and "D" in parti:
            d = parti["D"]
            a,b = d.split("Setting ")
            insert = r["target"][v].split("Expanded parabola: ")[1].split("Setting ")[0]
            parti = {**({"F":parti["F"]} if "F" in parti else {}),"D":a,
                     "E":"Expanded parabola: "+insert,"D2":"Setting "+b,"Q":parti["Q"]}
        seg,fus = U.segmenta(proc.tokenizer,parti,target)
        if "D2" in seg:
            seg["D"] = seg.get("D",0)+seg.pop("D2")
        n = prefix.count(U.processing.IMAGE_PAD_ID)
        esigi(n==(0 if mem else m["patch"]//4),"posizioni visive")
        m.update(tipo=t,visivi=n,segmenti=seg,fusioni=fus,sha_target=C.impronta(target),
                 sha_png=r["sha256"],griglia=[x//16 for x in reversed(r["dimensioni"])])
        if mem:
            plain = [dict(role="user",content=r["domanda"])]
            text = proc.tokenizer.apply_chat_template(plain,tokenize=False,add_generation_prompt=True)
            ref = proc.tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
            esigi(prefix==ref["input_ids"]+[151665,151666],"Violetto nativo")
            start = text.index(r["domanda"],text.index("<|im_start|>user"))
            first = next(i for i,(_,end) in enumerate(ref["offset_mapping"]) if end>start)
            esigi(first==m["confine_memoria"],"confine reale")
            m.update(prima_query=first,accessi=(m["lunghezza"]-first)*m["patch"]//4)
        else:
            m.update(accessi=0)

    diverse = t in ("premesse","figura")
    for mem,proc in enumerate(processori):
        misure = U.H.controlla_lotto(proc,rows,png,j,SUP if diverse else SUP[:1],osserva)
        if not diverse:
            misure += [dict(x,variante=SUP[1]) for x in misure]
        for sup in SUP:
            ms = [m for m in misure if m["variante"]==sup]
            esigi(len(ms)==8 and max(m["lunghezza"] for m in ms)<=contesto,"otto e contesto")
            out[mem,sup] = ms
    for i in range(8):
        for mem in (0,1):
            a,b = (out[mem,s][i] for s in SUP)
            esigi(a["sha_prefisso"]==b["sha_prefisso"],"prompt diverso")
        for sup in SUP:
            a,b = (out[m,sup][i] for m in (0,1))
            esigi(all(a[k]==b[k] for k in ("id","sha_png","sha_target","patch","griglia","segmenti","sha_patch")),"target")
    return out


def sintetizza(ms):
    w = ms[0]["larghezza"]
    patch = max(x["patch"] for x in ms)
    labels = sum(x["token"] for x in ms)
    seg = sum((Counter(x["segmenti"]) for x in ms),Counter())
    esigi(sum(seg.values())==labels and seg["EOS"]==8,"segmenti")
    return dict(passo=ms[0]["passo"],tipo=ms[0]["tipo"],larghezza=w,denominatore=labels,
                patch=patch,patch_totali=sum(x["patch"] for x in ms),posizioni=8*w,
                padding=sum(x["padding"] for x in ms),padding_patch=sum(x["padding_patch"] for x in ms),
                accessi=sum(x["accessi"] for x in ms),rettangolo=8*w*patch//4 if ms[0]["accessi"] else 0,
                segmenti=seg,quote={k:v/labels for k,v in seg.items()})


def profilo(lotti):
    stats = {}
    for tipo in ("figura","premesse","mm","lettura","estrazione","totale"):
        subset = [l for l in lotti if tipo in (l["tipo"],"totale")]
        data = {"n":len(subset)}
        for k in ("larghezza","patch","patch_totali","padding","padding_patch","accessi","rettangolo","denominatore"):
            vs = sorted(l[k] for l in subset)
            data[k] = dict(totale=sum(vs),p50=vs[math.ceil(.50*len(vs))-1],
                           p95=vs[math.ceil(.95*len(vs))-1],massimo=vs[-1],
                           indice=next(l["passo"] for l in subset if l[k]==vs[-1]))
        data["segmenti"] = sum((Counter(l["segmenti"]) for l in subset),Counter())
        data["peso_medio"] = {k:sum(l["quote"].get(k,0) for l in subset)/len(subset)
                              for k in data["segmenti"]}
        stats[tipo] = data
    return stats


def estremi(stats):
    candidati = defaultdict(list)
    for nome,tab in stats.items():
        for tipo,k in ([(t,"larghezza") for t in ("figura","premesse","mm")]+
                       [("totale",s) for s in ("patch","padding_patch","accessi","rettangolo")]):
            x = tab[tipo][k]
            if x["massimo"]:
                candidati[x["indice"]].append([nome,tipo,k])
    ordine = sorted(candidati,key=lambda j:(-len(candidati[j]),j))
    return dict(scelti=ordine[:12],esclusi=ordine[12:],motivi=candidati)


def verifica_cpu(root,out,prep):
    sorgenti(root)
    rows,_ = D.riferimenti(root)
    indice = {r["scena"]:r for r in rows}
    pn = piano.costruisci(rows,20261225,1,8)
    esigi(pn.identita()["sha256_piano_tsv"]==D.PIANO,"piano")
    P.write_new_json(out/"confine.json",L.confine(pn,indice,out))
    L.verifica_gruppi(pn,indice)
    for sup,folder in zip(SUP,(root/"33487/VT",prep/"Esplicita")):
        scenes,_ = F.scene_selezione(folder/"selezione.jsonl")
        for x,r in zip(scenes,rows,strict=True):
            esigi(x==dict(L.scena(r,"VT"),risposta=x["risposta"]),"ID")
            r["target"][sup] = x["risposta"]
    png = dati.carica_png(root/"33487/VT"/D.TAR,scenes)
    def blocchi():
        for j,ids in enumerate(pn.lotti):
            yield j,[indice[i] for i in ids],{i:png[i] for i in ids}
    inizializza_worker()
    for t in ("mm",*L.B.COMPITI):
        misura(next(x for x in blocchi() if L.tipo(x[1][0])==t))
    tempi = {}
    for via,sup,nome in celle():
        path = prep/(nome+".json")
        r,cfg,sha = T.carica_ricetta(path)
        a = time.monotonic()
        subprocess.run([sys.executable,"-B","scripts/pilota1_addestramento.py","ricetta",str(path),
                        "--verifica","--out",str(out/nome)],check=True)
        tempi[nome] = time.monotonic()-a
        rep = leggi_json(out/nome/f"verifica-{out.name}.json")
        esigi(rep["esito"]=="conforme" and not rep["cuda_inizializzata"] and rep["ricetta"]["sha256"]==sha
              and rep["codice"]["commit"]==P.code_identity()["commit"]
              and P.sha256_file(out/nome/"piano.tsv")==D.PIANO,"verifica comune")
        assenti()
    rif = leggi(root/"33488/lotti-65536-VT.jsonl")
    lotti = defaultdict(list)
    a = time.monotonic()
    with ProcessPoolExecutor(max_workers=8,mp_context=get_context("spawn"),initializer=inizializza_worker) as pool, \
         (out/"righe.jsonl").open("x") as f:
        for j,result in enumerate(pool.map(misura,blocchi(),chunksize=4)):
            for (mem,sup),ms in result.items():
                key = ("memoria" if mem else "prefisso")+"-"+sup
                f.write(json.dumps([key,ms])+"\n")
                lotto = sintetizza(ms)
                if sup=="compatta":
                    esigi(lotto["denominatore"]==rif[j]["denominatore"] and
                          (mem or lotto["larghezza"]==rif[j]["larghezza"]),"riferimento 33488")
                lotti[key].append(lotto)
            if j%1024==0:
                print("profilo",j,time.monotonic()-a,flush=True)
    stats = {}
    for via,sup,nome in celle():
        values = lotti[("memoria" if via=="memoria" else "prefisso")+"-"+sup]
        scrivi(out/(nome+".jsonl"),values)
        stats[nome] = profilo(values)
        esigi(len(values)==8192 and (sup!="compatta" or
              stats[nome]["totale"]["denominatore"]["totale"]==3288304),"label o piano")
    ext = estremi(stats)
    P.write_new_json(out/"profili.json",stats)
    P.write_new_json(out/"criteri.json",dict(tempi=tempi,estremi=ext,origine=leggi_json(prep/"origine.json"),
        iniziale=0,piano=20261225,sola_misura=ext["scelti"],ordine=ORDINE,
        bozze={n:P.file_entry(prep/(n+".json")) for _,_,n in celle()},
        # Soglie in unità di logit, fissate prima di aprire i gate.
        cache=dict(metrica="RMS su vocabolario, massimo sui prefissi appaiati",nativo=.125,extra=.0625,
                   motivo="BF16: 16 e 8 unità di arrotondamento a scala uno per 48 residui e riduzioni SDPA. "
                          "Controllo nativo sul medesimo prefisso, argmax e margine separati."),
        gqa="max assoluto vs KV espanse, FP32 1e-5 e BF16 0.03125 (quattro ULP a scala uno)",
        identita="esatta",clip=1.00001,passi=32,decode=2048))
    sorgenti(root)


def controlla_prep(prep):
    a = leggi_json(prep/"origine.json")
    for via,sup,nome in celle():
        r,cfg,_ = T.carica_ricetta(prep/(nome+".json"))
        expected = Path(os.environ["OUTPUT_ROOT"])/"iniziali"/("mv-ini-"+via+"-"+prep.name)
        esigi(ricetta.percorsi(r)["adapter_iniziale"]==expected,"cartella iniziale")
        ini = ricetta.carica(expected/"ricetta.json")["modello"]["adapter_iniziale"]
        esigi(r==bozza(via,"mv-"+nome,a["manifest"][sup],ini),"identità bozza")
        for f in leggi_json(prep/(via+"-iniziale.json"))["file"]:
            esigi(P.file_entry(Path(f["path"]))==f,"iniziale")
        T.verifica_inizializzazione(cfg,expected)
    assenti()


def controlla_job(root, job, op, sha):
    folder = root/job
    idx = leggi_json(folder/"indice.json")
    esigi(idx["job"]==job and idx["op"]==op and idx["sha"]==sha and idx["ok"],"predecessore")
    for name,file in idx["files"].items():
        esigi(P.file_entry(folder/name)==file,"prodotto "+name)
    return P.sha256_file(folder/"indice.json")


# Il tentativo 33553 si è arrestato al confronto cache, prima di ogni aggiornamento.
# Le sole due uscite utilizzabili sono fissate anche ai digest stampati nei log.
CPU_OK = {
    "33551":"f3d2f0b4d43f2da2045733c0e5d590e05c3a29d0f878dd38a3c8cd6bd4431541",
    "33552":"446dd3d64eec7c5e3e2db2960e15ae4c712e4fa9e5b6443a1272a920219294ca",
}
BASE_CPU = "58ecc81cffb6db887a4972db20571b82845e6054"
LEDGER_33553 = "60fcc7402b896f02f4d78689ac97854bfd59f1b64f3e96da771d0166d834e8ec"


CACHE_JOB = "33564"
CACHE_SHA = "149ef6c00c3803e59f48b9c960341cff34bc9cc2"
CACHE_IDX = "037bac3cdcf1f56885902f530db1cf759300166be9e8d9eff979167965686efa"
LEDGER_33564 = "60278ebaf1626370172f54a6abb2758788bcab7513d497477c1185a4ee45e1b2"


def controlla_append(ledger,sha,nuovi):
    righe = ledger.splitlines(keepends=True)
    esigi(len(righe)==1869+len(nuovi) and
          hashlib.sha256(b"".join(righe[:1869])).hexdigest()==LEDGER_33564,"ledger 33564")
    for i,job in enumerate(nuovi):
        op = "mv-"+VIE[i]
        prior = [*CPU_OK,CACHE_JOB,*nuovi[:i]]
        nota = " ".join(["recupero C3",sha,"scripts/memoria_cpu.py",op,
                         "/home/lebone/vision_limite/outputs/recupero-c3/"+job,*prior,"(uscita 0)"])
        esigi(righe[1869+i].decode().rstrip("\n").split("\t")[1:]==[job,op,"ok",nota],"append GPU")


def verifica_rientro(sha, ids, root, ripresa=False):
    attesi = [*CPU_OK,CACHE_JOB] if ripresa else list(CPU_OK)
    esigi(ids[:len(attesi)]==attesi and (ripresa or ids==attesi),"sorgenti CPU del riscontro")
    git = guardia.git
    esigi(git("rev-parse","HEAD").decode().strip()==sha and
          git("branch","--show-current").strip()==b"tesi/c3-essenziale","revisione")
    esigi(not git("ls-files","--others","--exclude-standard") and
          not git("diff","HEAD","--",".",":(exclude)runs/ledger.tsv"),"sorgenti")
    ledger = Path("runs/ledger.tsv").read_bytes()
    esigi(ledger.startswith(git("show","HEAD:runs/ledger.tsv")),"prefisso ledger")
    if ripresa:
        controlla_append(ledger,sha,ids[3:])
    else:
        esigi(hashlib.sha256(ledger).hexdigest()==LEDGER_33553,"ledger 33553")
    esigi(P.sha256_file(root/"33553/contatori.json")==
          "115a14603e637f203ec14ee312a759088b903adab00717dd63dbba24c5f792a2" and
          leggi_json(root/"33553/contatori.json")==dict(passi=0,decode_massimo=192,prefill=26)
          and P.sha256_file(root/"33553/modello.json")==
          "5e973461939413a314f52b8f26456a96a2b694f45251c85a12eb9102673b941a","tentativo 33553")


def main(op, out, ids):
    root = out.parent
    U.H.torch.manual_seed(0)
    steps = ["mv-pre","mv-cpu","mv-cache",*("mv-"+v for v in VIE)]
    diag = op=="mv-cache"
    ripresa = op in steps[3:]
    sha = os.environ["C3_SHA"]
    esigi(len(ids)==steps.index(op) and all(j.isdecimal() for j in ids),"dipendenze")
    esigi(out==Path("/home/lebone/vision_limite/outputs/recupero-c3")/os.environ["SLURM_JOB_ID"]
          and not out.exists() and os.environ["SEED"]=="20261225","destinazione")
    esigi(bool(os.environ.get("SLURM_JOB_GPUS"))==(op in steps[2:]),"risorse")
    if diag or ripresa:
        verifica_rientro(sha,ids,root,ripresa)
    else:
        guardia.verifica(sha,ids)
    out.mkdir()
    t = time.monotonic()
    print("torch",U.H.torch.__version__,"cuda",U.H.torch.version.cuda,flush=True)
    print(op,ids,sys.version,sys.executable,L.D.pilota.versioni_librerie(),flush=True)
    links = {}
    for j,key in zip(ids,steps):
        esigi(leggi_json(root/j/"indice.json")["precedenti"]==links,"catena")
        if (diag or ripresa) and j in CPU_OK:
            links[j] = controlla_job(root,j,key,BASE_CPU)
            esigi(links[j]==CPU_OK[j],"indice CPU")
        elif ripresa and j==CACHE_JOB:
            links[j] = controlla_job(root,j,key,CACHE_SHA)
            esigi(links[j]==CACHE_IDX,"indice riscontro")
        else:
            links[j] = controlla_job(root,j,key,sha)
    if op=="mv-pre":
        prepara(root,out)
        controlla_prep(out)
    else:
        pre = root/ids[0]
        controlla_prep(pre)
        if op=="mv-cpu":
            verifica_cpu(root,out,pre)
        elif diag:
            import memoria_cache
            memoria_cache.verifica(root,out,pre,root/ids[1])
        else:
            from memoria_gpu import calibra
            calibra(root,out,pre,root/ids[1],op[3:])
        controlla_prep(pre)
    if diag or ripresa:
        verifica_rientro(sha,ids,root,ripresa)
    else:
        guardia.verifica(sha,ids)
    assenti()
    files = {str(f.relative_to(out)):P.file_entry(f) for f in sorted(out.rglob("*")) if f.is_file()}
    P.write_new_json(out/"indice.json",dict(job=out.name,op=op,sha=sha,ok=True,precedenti=links,
                                            secondi=time.monotonic()-t,files=files))
    print("indice",out,P.sha256_file(out/"indice.json"),flush=True)


if __name__=="__main__":
    main(sys.argv[1],Path(sys.argv[2]),sys.argv[3:])
