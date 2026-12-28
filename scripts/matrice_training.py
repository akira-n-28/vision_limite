"""Fonti indipendenti e certificazione dei soli quattro run a prefisso, senza inferenza."""
from collections import Counter
from hashlib import sha256
from math import prod
from pathlib import Path

import torch
from safetensors.torch import load_file

from matrice_ricette import A, D, O, P, S, T, U, Z, esigi, leggi, leggi_json, ricetta

ROOT = Z.ROOT
BASE = "6090a1735319687e48ce98efe23ccf3c561aedb0"
INDICI = {"33634":"8a81b7636440fcfe753f4cfa4ebb29d562e4a17a2bbe06aa071426f8d2438497",
          "33635":"86e6da4c5a1ddf44973adbdda8892fb0876a8f99f9d23a847f2b19cd2369369c"}
CELLE = {
    "c3-compatta":"e62cae2ea907b0b57977db5a1cbcacef1375cb7fbee2b3bdc25423e3f23967e6",
    "diretto-esplicita":"696f847b2cecf89c7efe72c57b6cf2d28e99c0ca05cee3a134b1465d6111e8b7",
    "c3-esplicita":"d5f17ff32007068b25be1e1841d4be3ff73024a5c476abd0eb2f001f42784e06",
    "diretto-compatta":"b2234a7716cefc060f3d16ce8dc5173721f08f38d33f54842c7ec0aa53305d69",
}
CAMPI = ("config","ricetta","percorsi","piano","inizializzazione","dati_f1","pesi","pesi_ricetta",
         "destinazione","versioni","offline","coda_collator","microbatch","insiemi","png","dati",
         "diagnostica_tensori_ogni_passi")


def percorso(c):
    return Path("config/runs")/f"mv-{c}.json"


def run(c):
    return ROOT.parent/"runs"/("mv-"+c)


def autentica(root):
    """Sulle copie leggere cambia unicamente la radice locale di lettura."""
    links = {}
    richiesti = ["campione.jsonl", *(c+"/"+n for c in CELLE for n in ("piano.tsv","verifica-33635.json"))]
    for j, files in (("33634", ["equivalenza.json","lotti.jsonl"]), ("33635", richiesti)):
        ix = root/j/"indice.json"
        esigi(ix.resolve()==ix and P.sha256_file(ix)==INDICI[j], "indice "+j)
        x = leggi_json(ix)
        esigi(x["job"]==j and x["ok"] is True and x["sha"]==BASE and x["precedenti"]==links, "origine")
        for n in files:
            p = root/j/n
            esigi(p.resolve()==p and dict(P.file_entry(p),path=str(ROOT/j/n))==x["files"][n], n)
        links[j] = INDICI[j]
    return leggi_json(root/"33634/equivalenza.json"), leggi(root/"33634/lotti.jsonl")


def iniziale(inv):
    return T.impronta_sintetica({n:v["sha256"] for n,v in inv.items()})


def identita(c, path, caricata, eq, ref):
    r,cfg,h = caricata
    via,sup = c.split("-")
    cella = eq["celle"][c]
    inv = eq["gruppi"][via]
    paths = ricetta.percorsi(r,dict(OUTPUT_ROOT=str(ROOT.parent)))
    esigi(c in CELLE and path==percorso(c) and path.resolve()==Path.cwd()/path
          and h==CELLE[c]==cella["sha256"]==P.sha256_file(path) and T.carica_ricetta(path)==caricata
          and r["nome"]==run(c).name and paths["destinazione"]==run(c) and paths["insiemi"] is None
          and paths["corpus"]==ROOT/("33487/VT" if sup=="compatta" else "33551/Esplicita")
          and cfg==cella["config"]==ref["config"] and not cfg["valutazioni_intermedie"]
          and not cfg["valutazioni_finali"] and ref["ricetta"]["contenuto"]==r
          and ref["ricetta"]["sha256"]==h and ref["ricetta"]["file"]==str(path)
          and ref["percorsi"]=={k:str(v) if v else None for k,v in paths.items()}
          and ref["piano"]["sha256_piano_tsv"]==D.PIANO and ref["piano"]["passi"]==8192
          and ref["inizializzazione"]["impronta_tensori"]==iniziale(inv)
          and ref["inizializzazione"]["adapter_sha256"]==cfg["inizializzazione"]["adapter_sha256"]
          and ref["pesi"]==eq["r"+sup[0]]["ambiente"]["pesi"], "identità "+c)
    return inv


def verifica_cpu(c, d, job, sha, ref):
    v = leggi_json(d/c/f"verifica-{job}.json")
    esigi(v["job_id"]==job and v["codice"]["commit"]==sha and v["uscita"]==0 and v["esito"]=="conforme"
          and v["cuda_inizializzata"] is False and v["gpu"] is None
          and all(v[k]==ref[k] for k in (*CAMPI,"confronto_consumati"))
          and v["destinazione"]==dict(stato="nuova",cartella=str(run(c)))
          and v["confronto_consumati"]["coppie_uguali"] and v["confronto_consumati"]["rispettato"]
          and P.sha256_file(d/c/"piano.tsv")==D.PIANO, "verifica CPU "+c)
    return v


def memoria(eq):
    """Le impronte dei file delle basi e quelle dei tensori caricati sono distinte."""
    basi = None
    for c,(job,_,digest) in Z.CELLE.items():
        d = Z.destinazione(c)
        x = eq[c]
        ck = x["finali"]
        Z.verifica_file(c,ck)
        for n,f in x["registri"].items():
            esigi((d/n).resolve()==d/n and P.file_entry(d/n)==f, n)
        a = leggi_json(d/f"esito-{job}.json")["addestramento"]
        m = leggi_json(d/f"manifest-{job}.json")
        if basi is None:
            basi = {k:v["prima"] for k,v in a["impronta_congelati"].items()}
        ultimo = d/"checkpoint/ULTIMO"
        esigi(ultimo.resolve()==ultimo and ultimo.read_bytes()==b"passo-008192\n" and
              ck["job"]==m["job_id"]==job and ck["scala"]=="rms" and ck["ricetta"]==S.SHA[c]
              and ck["file"]["checkpoint/passo-008192/"+S.PESI_FILE]==digest
              and m["codice"]["commit"]==Z.REV and m["config"]["scala_lettori"]=="rms"
              and leggi_json(Path(ck["percorso"])/"vl_config.json")["scala_lettori"]=="rms"
              and all(m[k]==v for k,v in x["ambiente"].items())
              and a["impronta_congelati"]=={k:dict(prima=v,dopo=v) for k,v in basi.items()}, c)
    return basi


def gruppi(cfg, inv, dettagli, eff):
    """L'ordine dei master viene dal modello. NorMuon segue la lista della ricetta."""
    nomi = {n:v["gruppo"] for n,v in inv.items()}
    ordine = [t["tensore"] for t in dettagli]
    nm = cfg["ottimizzatore"]["normuon"]
    mu = nm["tensori"]
    norm = T.norm_adapter(ordine)
    esigi(len(ordine)==len(inv) and set(ordine)==inv.keys() and eff["una_volta"]
          and eff["per_ottimizzatore"]==Counter(nomi.values())
          and set(mu)=={n for n,g in nomi.items() if g=="normuon"} and len(mu)==len(set(mu))
          and nomi["vision_token_embeds"]=="adamw", "assegnazione")
    for t in dettagli:
        n = t["tensore"]
        g = nomi[n]
        h = t["iperparametri"]
        esigi(t["ottimizzatore"]==g and t["dtype"]==inv[n]["dtype"]=="torch.float32"
              and t["forma"]==inv[n]["forma"] and t["elementi"]==prod(t["forma"])
              and h["lr"]==S.lr(0)[g] and h["weight_decay"]==0
              and (all(h[k]==nm[k] for k in ("momentum","beta2","reduce","shape_lr_mult"))
                   if g=="normuon" else list(h["betas"])==cfg["betas"] and h["eps"]==cfg["eps"] and h["fused"]),
              "gruppo "+n)
    return [mu,[n for n in ordine if n not in mu+norm],norm]


def stato(st,k,ordine,cfg,inv):
    conteggi = Counter(v["gruppo"] for v in inv.values())
    U.stato_composto(st,k,ordine,cfg,conteggi)
    for campo in ("ottimizzatore","schedule"):
        esigi(st[campo]["composto"].keys()==conteggi.keys(),campo)
    for g,nomi in (("normuon",ordine[0]),("adamw",ordine[1]+ordine[2])):
        o = st["ottimizzatore"]["composto"][g]
        sch = st["schedule"]["composto"][g]
        picco = S.lr(410)[g]
        esigi(sch["base_lrs"]==[picco]*len(o["param_groups"]) and sch["_step_count"]==k+1 and
              all(p["initial_lr"]==picco for p in o["param_groups"]) and
              set(o["state"])==set(range(len(nomi))), "schedule o ordine "+g)
        for i,n in enumerate(nomi):
            forma = inv[n]["forma"]
            v = o["state"][i]
            forme = (dict(B=forma,nu=[max(forma)]) if g=="normuon" else dict(exp_avg=forma,exp_avg_sq=forma))
            esigi(v.keys()=={"step",*forme} and float(v["step"])==k and inv[n]["gruppo"]==g
                  and all(list(v[q].shape)==f and v[q].dtype==torch.float32 for q,f in forme.items()), n)


def controlla_passo(p,l,sup,nomi,j):
    esigi(p["passo"]==l["passo"]==j and p["tentativo"]==0 and p["esempi"]==len(l["ids"])==8
          and "microbatch" not in p and p["denominatore"]==p["token_con_label"]==l[sup[0]]
          and p["token_immagine"]==p["celle_valide"]==p["patch_valide"]//4 and p["accessi_query_cella"]==0
          and p["prodotti_proiettori"]=={"bf16":Counter(nomi.values())["normuon"]}
          and p["lr"]==l["lr"]["adamw"] and p["lr_tensori"]=={n:l["lr"][g] for n,g in nomi.items()}
          and p["loss"]>=0 and p["norma_gradiente"]>=0, f"registro {j}")
    for campo in T.CHIAVI_DIAGNOSTICA:
        v = p[campo]
        esigi(v is None if (j+1)%16 else isinstance(v,dict) and v.keys()==nomi.keys(),campo)


def registri(run,passi,lotti,sup,inv):
    nomi = {n:x["gruppo"] for n,x in inv.items()}
    tsv = (run/"consumati.tsv").read_bytes()
    esigi(len(passi)==len(lotti)==8192 and U.B.finiti(passi)
          and tsv==(run/"piano.tsv").read_bytes()==(Z.destinazione("r"+sup[0])/"consumati.tsv").read_bytes()
          and T.leggi_consumati(run/"consumati.tsv",65537)==[(x["passo"],i) for x in lotti for i in x["ids"]],
          "coppie o finitezza")
    for j,(p,l) in enumerate(zip(passi,lotti)):
        controlla_passo(p,l,sup,nomi,j)
    for k in (4096,8192):
        firma,*_,c,e = S.PREFIX[k]
        esigi(sha256(b"".join(tsv.splitlines(True)[:8*k+1])).hexdigest()==firma
              and sum(p["denominatore"] for p in passi[:k])==(c if sup=="compatta" else e), "confine")
    esigi(sum(p["token_immagine"] for p in passi)==17912505 and
          sum(p["token_totali"] for p in passi)==(31517672 if sup=="compatta" else 32335800),"posizioni")
    return U.statistiche(passi,lotti)


def manifest(c,m,ref,job,sha,eq):
    via = c.split("-")[0]
    mod = m["modello"]
    ref_mod = eq["rc"]["ambiente"]["modello"]
    campi = ("snapshot_encoder","violetto","ordine_patch","precisione","blocco_encoder","tf32_globale",
             "prodotti_proiettori")
    rami = mod.get("rami_ausiliari",[])
    strati = [f"{n}.fc{i}" for n in ["principale",*[str(r["blocco_vit"]) for r in rami]] for i in (1,2)]
    esigi(m["codice"]["commit"]==sha and m["job_id"]==m["esclusiva"]["job_id"]==job
          and m["esclusiva"]["ricetta_sha256"]==CELLE[c] and m["nodo"]=="lagrange0"
          and m["comando"]==["scripts/pilota1_addestramento.py","ricetta",str(percorso(c)),"--fino-al-passo","8192"]
          and m["gpu"]["nome"]=="NVIDIA H100 NVL" and m["gpu"]["uuid"]
          and all(m[k]==ref[k] for k in CAMPI) and not m["registrazione"]["preparazione_interrotta_rimossa"]
          and all(mod[k]==ref_mod[k] for k in campi) and "memoria" not in mod
          and mod["parametri_adapter"]==A.CONTEGGI[via][0]
          and m["precisione"]["addestramento"]==m["precisione"]["attesa"]==T.precisione_attesa(m["config"],strati)
          and [{k:r[k] for k in ("blocco_vit","inserimento")} for r in rami]==m["config"].get("rami_ausiliari",[])
          and (not rami or (mod["reiniezione"]=="rms" and mod["norma_rami"]=="post-shuffle")), "manifest "+c)


def checkpoint(d,k,ordine,cfg,inv,vl):
    run = d.parent.parent
    files = [d/"stato.pt",d/"vl_config.json",d/S.PESI_FILE,run/"config.json",run/"ricetta.json",run/"piano.tsv"]
    ident = d/"identita.json"
    esigi(d.name==f"passo-{k:06d}" and set(d.iterdir())=={ident,*files[:3]} and
          leggi_json(d/"vl_config.json")==vl,"checkpoint incompleto")
    hashes = {str(p.relative_to(run)):P.sha256_file(p) for p in files}
    esigi(leggi_json(ident)==dict(gruppi=ordine,file=hashes), "identità checkpoint "+str(k))
    st = torch.load(d/"stato.pt",map_location="cpu",weights_only=True,mmap=True)
    stato(st,k,ordine,cfg,inv)
    w = load_file(str(d/S.PESI_FILE))
    esigi(w.keys()==inv.keys() and U.B.finiti(w) and all(t.dtype==torch.float32 and
          list(t.shape)==inv[n]["forma"] for n,t in w.items()),"adapter")
    return dict(percorso=str(d),passo=k,identita=P.file_entry(ident),file=hashes,gruppi=ordine,
                lr_successivo={g:o["_last_lr"] for g,o in st["schedule"]["composto"].items()})


def produzione(c,job,sha,cpu,eq,lotti,basi):
    via,sup = c.split("-")
    d = run(c)
    O.struttura(d,U.EPOCA)
    nomi = {"ricetta.json","config.json","piano.tsv","piano.json","passi.jsonl","tentativi.jsonl",
            "consumati.tsv",f"manifest-{job}.json",f"esito-{job}.json"}
    esigi({p.name for p in d.iterdir()}=={*nomi,"checkpoint","predizioni"}, "inventario run")
    ref = verifica_cpu(c,cpu,cpu.name,sha,leggi_json(ROOT/"33635"/c/"verifica-33635.json"))
    r,cfg,h = T.carica_ricetta(percorso(c))
    inv = identita(c,percorso(c),(r,cfg,h),eq,ref)
    m = leggi_json(d/f"manifest-{job}.json")
    manifest(c,m,ref,job,sha,eq)
    esigi(leggi_json(d/"ricetta.json")==r and P.sha256_file(d/"ricetta.json")==h
          and leggi_json(d/"config.json")==cfg and P.sha256_file(d/"piano.tsv")==D.PIANO, "registrazione")
    e = leggi_json(d/f"esito-{job}.json")
    a = e["addestramento"]
    prima,fine = leggi(d/"tentativi.jsonl")
    esigi(e["job_id"]==job and e["ricetta"]==r["nome"] and e["destinazione"]==str(d)
          and e["esito"]=="conforme" and a["ok"] and not e.get("valutazioni")
          and prima["evento"]=="inizio" and fine["evento"]=="fine"
          and a["tentativo"]==prima["tentativo"]==fine["tentativo"]==a["passo_iniziale"]==prima["passo_iniziale"]==0
          and e["fino_al_passo"]==a["passi_totali"]==a["passo_finale"]==prima["passo_finale_previsto"]==fine["passo_finale"]==8192
          and a["allineamento"]==dict(mantenuti=0,scartati=0,passi_scartati=[])
          and a["registro_consumati"]==dict(tenute=0,scartate=0,troncata=False)
          and a["piano_registrato"] and a["piano"]==leggi_json(d/"piano.json")
          and a["impronta_congelati"]=={k:dict(prima=v,dopo=v) for k,v in basi.items()}
          and a["inizializzazione_verificata"] and a["impronta_addestrabili_iniziale"]==iniziale(inv)
          and all(prima[k]==a[k] for k in ("gruppi","gruppi_effettivi","impronta_addestrabili_iniziale"))
          and a["diagnostica_tensori"]==dict(ogni_passi=16,passi_misurati=512)
          and a["prodotti_proiettori"]["passi_sondati"]==8192, "esito "+c)
    U.consumi(a,8192)
    ordine = gruppi(cfg,inv,a["gruppi"],a["gruppi_effettivi"])
    tab = registri(d,leggi(d/"passi.jsonl"),lotti,sup,inv)
    ck = {}
    for k in U.EPOCA:
        info = checkpoint(d/f"checkpoint/passo-{k:06d}",k,ordine,cfg,inv,ref["inizializzazione"]["vl_config"])
        ck[str(k)] = dict(info,job=job,sha=sha,cella=c,ricetta=h)
    return dict(cella=c,via=via,supervisione=sup,job=job,sha=sha,ricetta=h,iniziale=ref["inizializzazione"],
                basi=basi,pesi=m["pesi"],gpu=m["gpu"],nodo=m["nodo"],checkpoint=ck,statistiche=tab,
                registri={n:P.file_entry(d/n) for n in sorted(nomi|{"checkpoint/ULTIMO"})})
