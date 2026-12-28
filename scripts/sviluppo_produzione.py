"""Certificazione in sola lettura dei run al confine tra training e valutazione."""
from collections import Counter
import os
from pathlib import Path
from statistics import mean

import torch
from safetensors.torch import load_file

import recupero_run as B
import sviluppo_prefisso as S
from sviluppo_prefisso import A, P, T, leggi, leggi_json, esigi
from sviluppo_piano import C, G, storico


TAPPE_COMPLETE = (*S.TAPPE,2048,3072,4096)
EPOCA = (*TAPPE_COMPLETE,5120,6144,7168,8192)
CONFINI = (0,1024,4096,8192)


def tratto(origine):
    inizio = max(map(int,origine["checkpoint"])) if origine else 0
    esigi(inizio in CONFINI[:-1],"origine già completa o non ammessa")
    tentativo = CONFINI.index(inizio)
    return inizio,CONFINI[tentativo+1],tentativo


def eredita(indice,origine,k):
    precedente = origine["checkpoint"][str(k)]
    indice[str(k)]["job"] = precedente["job"]
    esigi(indice[str(k)]==precedente,"checkpoint storico")


def consumi(a,ultimo):
    c = a["consumati"]
    completo = ultimo==CONFINI[-1]
    esigi(a["completo"] is completo and c["ok"] is True and c["errore_registro"] is None
          and c["uguali_al_piano" if completo else "uguali_ai_lotti"] is True,"chiusura registro")


def ripresa(run,inizio=1024):
    return dict(stato="ripresa",cartella=str(run),ultimo_checkpoint=f"passo-{inizio:06d}")


def basi(root):
    ref = storico(root,"33521")["modello_cpu"]
    return dict(language_model=ref["decoder"],vision=ref["vision"])


def verifica_passi(passi,lotti,nomi,c):
    esigi(len(passi)==len(lotti) in CONFINI[1:] and B.finiti(passi),"passi")
    for j,(p,l) in enumerate(zip(passi,lotti)):
        esigi(p["passo"]==j==l["passo"] and p["tentativo"]==sum(j>=k for k in CONFINI[1:-1]) and p["esempi"]==8 and
              "microbatch" not in p and p["denominatore"]==p["token_con_label"]==l[c[1]] and p["token_immagine"]==0 and
              p["accessi_query_cella"]>0 and p["prodotti_proiettori"]=={"bf16":18} and
              p["lr"]==l["lr"]["adamw"] and p["lr_tensori"]=={n:l["lr"][g] for n,g in nomi.items()},
              f"registro {j}")
        for campo in T.CHIAVI_DIAGNOSTICA:
            esigi(p[campo] is None if (j+1)%16 else p[campo].keys()==nomi.keys(),campo)
    return statistiche(passi,lotti)


def statistiche(passi,lotti):
    tab = []
    intervalli = ((0,256),(256,410),(410,512),(512,1024))
    if len(passi)>1024:
        limiti = [k for k in EPOCA if k<=len(passi)]
        intervalli = zip([0]+limiti,limiti)
    for lo,hi in intervalli:
        for tipo in ("totale","mm","figura","premesse","lettura","estrazione"):
            parte = [p for p in passi[lo:hi] if tipo in ("totale",lotti[p["passo"]]["tipo"])]
            label = sum(p["token_con_label"] for p in parte)
            nll = sum(p["token_con_label"]*p["loss"] for p in parte)
            norme = [p["norma_gradiente"] for p in parte]
            tab.append(dict(da=lo+1,a=hi,tipo=tipo,lotti=len(parte),label=label,nll=nll,ce=nll/label,
                norma_media=mean(norme),massimo=max(norme),clip=sum(n>1 for n in norme),
                fattore_medio=mean(min(1.,1/(n+1e-6)) for n in norme),
                secondi=sum(p["secondi"] for p in parte),memoria=max(p["memoria_picco_byte"] for p in parte)))
    return tab


def verifica_stato(st,k,gruppi,cfg):
    stato_composto(st,k,gruppi,cfg,{"normuon":18,"adamw":8})


def stato_composto(st,k,gruppi,cfg,conteggi):
    esigi(st["passo"]==k and B.finiti(st),"stato")
    for g,n in conteggi.items():
        opt = st["ottimizzatore"]["composto"][g]
        sch = st["schedule"]["composto"][g]
        gs = opt["param_groups"]
        esigi(len(opt["state"])==n and sch["last_epoch"]==k and
              all(int(v["step"])==k for v in opt["state"].values()) and
              [i for x in gs for i in x["params"]]==list(range(n)) and
              [len(x["params"]) for x in gs]==[len(t) for t in (gruppi[:1] if g=="normuon" else gruppi[1:])]
              and all(x["weight_decay"]==0 and x["lr"]==S.lr(k)[g] for x in gs) and
              sch["_last_lr"]==[S.lr(k)[g]]*len(gs),g)
        if g=="normuon":
            esigi(all(gs[0][q]==cfg["ottimizzatore"]["normuon"][q]
                      for q in ("momentum","beta2","reduce","shape_lr_mult")),g)
        else:
            esigi(all(list(x["betas"])==cfg["betas"] and x["eps"]==cfg["eps"] for x in gs),g)


def produzione(root,cpu,c,job,*,revisione=None,origine=None):
    rev = revisione or os.environ["C3_SHA"]
    inizio,ultimo,tentativo = tratto(origine)
    tappe = [k for k in EPOCA if k<=ultimo]
    r,cfg,sha = T.carica_ricetta(S.file_ricetta(c))
    run = root.parent/"runs"/S.nome(c)
    esigi(sha==S.SHA[c] and run.resolve()==run and leggi_json(run/"config.json")==cfg and
          leggi_json(run/"ricetta.json")==r and P.sha256_file(run/"piano.tsv")==S.D.PIANO,"run")
    man = leggi_json(run/f"manifest-{job}.json")
    ref = S.certificato(root/"33587" if origine else cpu,c)
    esigi(man["job_id"]==job and man["codice"]["commit"]==rev
          and all(man[k]==ref[k] for k in ("config","ricetta","percorsi","piano","inizializzazione","dati_f1","pesi"))
          and man["percorsi"]["destinazione"]==str(run) and man["modello"]["scala_lettori"]==
          {str(i):S.scala(c) for i in A.memoria.SITI},"manifest")
    e = leggi_json(run/f"esito-{job}.json")
    a = e["addestramento"]
    eventi = leggi(run/"tentativi.jsonl")
    esigi(len(eventi)==2*(tentativo+1),"tentativi")
    prima, fine = eventi[-2:]
    esigi(prima["tentativo"]==fine["tentativo"]==a["tentativo"]==tentativo
          and prima["evento"]=="inizio" and fine["evento"]=="fine" and prima["gruppi"]==a["gruppi"],"tentativo")
    if origine:
        file = run/f"checkpoint/passo-{inizio:06d}"/S.PESI_FILE
        esigi(man["destinazione"]==ripresa(run,inizio) and "inizializzazione_verificata" not in a
              and a["impronta_addestrabili_iniziale"]==prima["impronta_addestrabili_iniziale"]==
              T.impronta_file_adapter(file) and a["allineamento"]==dict(mantenuti=inizio,scartati=0,passi_scartati=[])
              and a["registro_consumati"]==dict(tenute=8*inizio,scartate=0,troncata=False)
              and prima["gruppi_effettivi"]==eventi[0]["gruppi_effettivi"],"ripresa")
    else:
        esigi(a["inizializzazione_verificata"],"iniziale")
    consumi(a,ultimo)
    frozen = basi(root)
    esigi(e["esito"]=="conforme" and a["ok"] and e["job_id"]==job and e["ricetta"]==r["nome"]
          and e["fino_al_passo"]==a["passo_finale"]==prima["passo_finale_previsto"]==fine["passo_finale"]==ultimo
          and a["passo_iniziale"]==prima["passo_iniziale"]==inizio and a["passi_totali"]==8192
          and a["piano_registrato"] and not e.get("valutazioni")
          and not cfg["valutazioni_finali"] and not cfg["valutazioni_intermedie"]
          and a["impronta_congelati"]=={k:dict(prima=v,dopo=v) for k,v in frozen.items()}
          and a["diagnostica_tensori"]==dict(ogni_passi=16,passi_misurati=(ultimo-inizio)//16),"esito")
    lotti = leggi(cpu/("esteso.jsonl" if origine else "prefisso.jsonl"))
    esigi(T.leggi_consumati(run/"consumati.tsv",(8*ultimo+1))==[(x["passo"],i) for x in lotti for i in x["ids"]]
          and P.sha256_file(run/"consumati.tsv")==S.PREFIX[ultimo][0], "consumati")
    nomi = {t["tensore"]:t["ottimizzatore"] for t in a["gruppi"]}
    nm = cfg["ottimizzatore"]["normuon"]["tensori"]
    norm = ["projector.norm.weight","projector.norm.bias"]
    gruppi = [nm, [n for n in nomi if n not in nm+norm], norm]
    esigi(Counter(nomi.values())=={"normuon":18,"adamw":8} and set(nm)=={n for n,v in nomi.items() if v=="normuon"}
          and a["gruppi_effettivi"]["una_volta"],"ottimizzatore")
    passi = leggi(run/"passi.jsonl")
    tab = verifica_passi(passi,lotti,nomi,c)
    ck = run/"checkpoint"
    dirs = [ck/f"passo-{k:06d}" for k in tappe]
    esigi(sorted(ck.glob("passo-*"))==dirs and T.ultimo_checkpoint(run)==dirs[-1],"ULTIMO")
    indice = {}
    base = load_file(str(S.ricetta.percorsi(r)["adapter_iniziale"]/S.PESI_FILE))
    for k,d in zip(tappe,dirs):
        vl = leggi_json(d/"vl_config.json")
        identity = leggi_json(d/"identita.json")
        files = [d/"stato.pt",d/"vl_config.json",d/S.PESI_FILE,run/"config.json",run/"ricetta.json",run/"piano.tsv"]
        esigi(d.resolve()==d and vl==dict(ref["inizializzazione"]["vl_config"],scala_lettori=S.scala(c))
              and identity==dict(scala_lettori=man["modello"]["scala_lettori"],gruppi=gruppi,
                file={str(p.relative_to(run)):P.sha256_file(p) for p in files}),"identità "+str(k))
        stato = torch.load(d/"stato.pt",weights_only=True,map_location="cpu",mmap=True)
        verifica_stato(stato,k,gruppi,cfg)
        w = load_file(str(d/S.PESI_FILE))
        esigi(w.keys()==nomi.keys()==base.keys() and B.finiti(w) and
              all(t.shape==base[n].shape and t.dtype==torch.float32 for n,t in w.items()),"adapter")
        indice[str(k)] = dict(percorso=str(d),passo=k,cella=c,job=job,scala=S.scala(c),ricetta=sha,
            identita=P.file_entry(d/"identita.json"),file=identity["file"],
            adapter=C.impronta({n:G.tensore(t) for n,t in w.items()}),
            gate={n:float(t) for n,t in w.items() if n.endswith(".alpha")})
        if k<=inizio:
            eredita(indice,origine,k)
    leggeri = {p.name:P.file_entry(p) for p in run.iterdir() if p.is_file()}
    return dict(cella=c,job=job,sha=rev,scala=S.scala(c),ricetta=sha,supervisione=S.fonte(c),
                basi=frozen,checkpoint=indice,registri=leggeri,statistiche=tab,
                lr={str(i+1):lotti[i]["lr"] for i in (0,409,410,1023,1024,2047,3071,4095,4096,5119,6143,7167,8191) if i<ultimo},durata=e["durata_s"])
