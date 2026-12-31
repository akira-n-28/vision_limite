"""Tre operazioni del launcher finale. Una sola porzione GPU con sei priorità interne."""
from collections import Counter, defaultdict
from itertools import groupby
import os
import shutil
import subprocess
import sys
import time

import batteria_registro as Z
import finale_origini as O
import finale_registro as R
import r1_piano as A
from r1_piano import ARCHIVIO as ROOT, CFG, CONFIG, I, P, esigi, impronta, leggi, leggi_json

TETTI = CFG["tetti"]
GIB = 1 << 30


def analoghi(riusi,raw):
    passi = defaultdict(list)
    for r in riusi:
        passi[r["dest"]+"/"+r["condizione"]].append(raw[r["fisica"]]["g"]["passi"])
    return {k:sum(v)/len(v) for k,v in passi.items()}


def stima(rows,visti,base,carichi,spesa,residuo,byte,liberi):
    """Nessun punteggio. Il residuo di job coincide con quello della porzione."""
    gruppi = defaultdict(Counter)
    for r,g in visti:
        z = gruppi[r["dest"]+"/"+r["condizione"]]
        z.update(n=1,token=g["passi"],limiti=int(not g["eos"]),secondi=g["tempo_s"])
    for r in rows:
        gruppi[r["dest"]+"/"+r["condizione"]]["residui"] += 1
    token = secondi = 0.
    for k,z in gruppi.items():
        dest,cond = k.split("/")
        via = dest.split("-")[0]
        if z["n"]:
            media = z["token"]/z["n"]
            t = z["secondi"]/z["n"]
            fonte = "osservato"
        else:
            fonte = via+"-R1/"+cond if cond not in A.VISTE else "scenario 512"
            media = base[fonte] if fonte in base else 512
            t = .036*media+.055
        token += media*z["residui"]
        secondi += t*z["residui"]
        gruppi[k] = dict(z,media=media,tempo_medio=t,fonte=fonte)
    aperture = len({(r["blocco"],r["dest"]) for r in rows})
    carico = max(85.,sum(carichi)/len(carichi)) if carichi else 85.
    accessori = aperture*(carico+10)+len(rows)*.1
    tempo = secondi+max(accessori,.15*secondi)
    # Riserva prudenziale su file, log, copie per il voto e temporanei.
    spazio = byte+2*GIB+sum(512*r["limite"] for r in rows)
    limite = max((r["limite"] for r in rows),default=0)
    compatibile = (tempo+300<=residuo and spesa["token"]+token+limite<=TETTI["token"]
                   and spesa["risposte"]+len(rows)<=TETTI["risposte"]
                   and spesa["imposti"]+aperture*8<=TETTI["imposti"]
                   and spazio<=TETTI["gib"]*GIB and spazio-byte<liberi)
    return dict(gruppi=dict(gruppi),n=len(rows),aperture=aperture,carico=carico,accessori=accessori,
                token=token,secondi=tempo,residuo=residuo,spesa=dict(spesa),byte=byte,liberi=liberi,
                spazio=spazio,riserva=300,compatibile=compatibile)


def origini(out):
    import replay_job
    import r1_stati as S
    replay_job.origini()
    ix = A.catena(ROOT,ROOT)
    src = A.sorgenti(O.B,O.D,O.INTER,ROOT,ROOT,ix)
    stati,cert = S.inventario(ROOT,ROOT,ROOT,ix)
    pol = leggi_json(ROOT/"33762/politica.json")
    esigi(pol==leggi_json(ROOT/"33753/politica.json") and
          impronta(pol)==ix["33918"]["stats"]["sviluppo"]["politica"],"politica di origine")
    procs = O.processori(out)
    misure = S.ingressi(src,procs,O.D)
    logiche,nuove,riusi = A.pianifica(src,stati,impronta(pol))
    esigi(impronta(logiche)==CFG["logiche"] and impronta(nuove)==CFG["ordine"],"piano diverso dal Mac")
    link,orig,raw,obs,carichi = A.storico(ROOT,ix,riusi,stati,impronta(pol),procs["c3"])
    for x in carichi.values():
        S.verifica_carico(x,x["cella"],stati,cert,impronta(pol))
    print("Origini, ingressi e rinvii",misure,len(link),flush=True)
    return src,ix,stati,cert,pol,procs,misure,logiche,nuove,link,orig,raw,obs


def copertura(logiche,records):
    counts = defaultdict(Counter)
    for r in logiche:
        z = counts[r["dest"]+"/"+r["condizione"]]
        z["usi"] += 1
        z["riusi" if r["storica"] else "nuove" if r["fisica"] in records else "mancanti"] += 1
    return dict(counts)


def cpu(out,ds,incidenti):
    import r1_esiti as V
    import r1_stati as S
    esigi(shutil.disk_usage(out).free>24*GIB,"spazio")
    src,ix,stati,cert,pol,procs,misure,logiche,nuove,link,orig,raw,obs = origini(out)
    firma = impronta(pol)
    for o in obs.values():
        o["indizi"] = V.indizi(o)
    I.scrivi(out/"letture-storiche.jsonl",[dict(fisica=h,**o) for h,o in obs.items()])
    stats = dict(ammesso=True,ingressi=misure,usi=len(logiche),riusi=len(link),nuove=len(nuove),
                 piano=impronta(logiche),ordine=impronta(nuove),rinvii=impronta(link),stati=impronta(stati))
    if not ds:
        for n,x in (("logiche",logiche),("ordine",nuove),("rinvii",link),("abbinamenti",src["coppie"])):
            I.scrivi(out/(n+".jsonl"),x)
        for n,x in (("stati",stati),("certificati",cert),("politica",pol),("pannelli",src["pan"])):
            Z.pubblica(out/(n+".json"),x)
        base = analoghi(orig,raw)
        Z.pubblica(out/"analoghi.json",base)
        p = stima(nuove,[],base,[],Counter(token=0,imposti=0,risposte=0),TETTI["gpu"],
                  spazio([out]),shutil.disk_usage(out).free)
        Z.pubblica(out/"preventivo.json",p)
        esigi(p["compatibile"],"preventivo iniziale")
        stats.update(token_previsti=p["token"],secondi_previsti=p["secondi"])
    else:
        amm,gpu = ds
        esigi(logiche==leggi(amm/"logiche.jsonl") and nuove==leggi(amm/"ordine.jsonl")
              and link==leggi(amm/"rinvii.jsonl") and cert==leggi_json(amm/"certificati.json")
              and stati==leggi_json(amm/"stati.json") and pol==leggi_json(amm/"politica.json"),
              "origini mutate")
        tab = {r["fisica"]:r for r in nuove}
        dirs = incidentati(incidenti)+[gpu]
        reg = R.Registro(gpu,dirs[:-1],CFG)
        records = reg.verifica(tab)
        chiusura = leggi_json(gpu/"chiusura.json")
        esigi(chiusura==leggi_json(gpu/"indice.json")["stats"] and chiusura["spesa"]==reg.spesa
              and chiusura["catena"]==reg.catena and not reg.aperti and
              [records[h] for h in list(tab)[:len(records)]]==leggi(gpu/"grezzi.jsonl")
              and chiusura["completo"]==(len(records)==len(tab)),"chiusura o consumo")
        ordine = nuove[:len(records)]
        for d in dirs:
            for f in d.glob("carico-*.json"):
                x = leggi_json(f)
                c = x["cella"]
                S.verifica_carico(x,c,stati,cert,firma)
                esigi(x["certificato"]==cert[c] and x["sha256"]==cert[c]["sha256"],"certificato di carico")
        for r in ordine:
            y = records[r["fisica"]]
            f = ROOT/y["job"]/f"carico-{r['blocco']}-{r['dest']}.json"
            esigi(f.is_file() and y["controllo"]["sonda"],"verbale o osservazione")
        nuove_obs = V.osserva(ordine,records,stati,firma,procs["c3"],out/"letture-nuove.jsonl")
    # Le letture sono chiuse prima dell'associazione ai riferimenti.
    refs,info = V.riferimenti(O.B,O.D,src)
    esiti = V.riscontro(ROOT,ix,src,orig,raw,obs,refs,info,stati,firma)
    if not ds:
        I.scrivi(out/"esiti-storici.jsonl",esiti)
    else:
        esigi(impronta(esiti)==impronta(leggi(amm/"esiti-storici.jsonl")),"voto storico")
        esiti += V.vota(ordine,records,nuove_obs,refs,info,stati,firma,src["coppie"])
        unita,contrasti = V.confronti(src["coppie"],esiti)
        I.scrivi(out/"esiti.jsonl",esiti)
        I.scrivi(out/"unita.jsonl",unita)
        Z.pubblica(out/"contrasti.json",contrasti)
        Z.pubblica(out/"copertura.json",copertura(logiche,records))
        stats.update(esiti=len(esiti),completo=chiusura["completo"],spesa=dict(reg.spesa),catena=reg.catena)
    return stats


def spazio(dirs):
    n = 0
    for d in dirs:
        for p in (d,ROOT/(".tmp-"+d.name)):
            if p.exists():
                n += O.M.CS.CT.dimensione(p,limite=21)
        for f in (ROOT.parent/"logs").glob("*-"+d.name+".*"):
            n += f.stat().st_size
    esigi(n<21*GIB,"prodotti, temporanei e log")
    return n


def incidentati(ids):
    return [ROOT/j for j in sorted(ids,key=int) if (ROOT/j/"risposte").exists()]


def produzione(out,amm,incidenti,fine,gpu):
    ordine = leggi(amm/"ordine.jsonl")
    esigi(impronta(ordine)==CFG["ordine"],"ordine")
    tab = {r["fisica"]:r for r in ordine}
    stati,cert,pol,base = [leggi_json(amm/(n+".json")) for n in ("stati","certificati","politica","analoghi")]
    dirs = incidentati(incidenti)
    (out/"risposte").mkdir()
    reg = R.Registro(out,dirs,CFG)
    records = reg.verifica(tab,recupero=bool(incidenti))
    esigi(gpu or (incidenti and len(records)==len(tab)),"solo verifica CPU")
    carichi = [leggi_json(p)["secondi"] for d in dirs for p in d.glob("carico-*.json")]
    arresto = None
    def confine(n):
        mancanti = ordine[len(records):]
        osservati = [(r,records[r["fisica"]]["g"]) for r in ordine[:len(records)]]
        args = (osservati,base,carichi,reg.spesa,fine-time.time(),
                spazio([amm,*[ROOT/j for j in incidenti],out]),shutil.disk_usage(out).free)
        totale = stima(mancanti,*args)
        porzione = stima([r for r in mancanti if r["blocco"]==n],*args)
        Z.pubblica(out/f"confine-{n}.json",dict(totale=totale,prossimo=porzione,catena=reg.catena,
                   risposte=len(records),aperte=list(reg.aperti),arresto=arresto))
        print("Confine",n,len(records),"residuo",totale["residuo"],"previsti",totale["secondi"],
              totale["token"],"compatibili blocco/totale",porzione["compatibile"],totale["compatibile"],flush=True)
        return porzione["compatibile"]
    for n,gruppo in groupby(ordine,key=lambda r:r["blocco"]):
        righe = [r for r in gruppo if r["fisica"] not in records]
        if not righe:
            continue
        if not confine(n):
            arresto = "blocco non compatibile "+str(n)
            break
        for c,gr in groupby(righe,key=lambda r:r["dest"]):
            if fine-time.time()<600:
                arresto = "margine di apertura"
                break
            f = out/f"gruppo-{n}-{c}.json"
            Z.pubblica(f,dict(cella=c,blocco=n,job=out.name,sha=os.environ["C3_SHA"],piano=P.sha256_file(CONFIG),
                             precedenti=[d.name for d in dirs],richieste=list(gr),catena=reg.catena,
                             stato=stati[c],certificato=cert[c],politica=pol,fine=fine))
            cmd = [sys.executable,"-u","-B","scripts/finale_job.py","gruppo",str(f)]
            print("Comando",cmd,flush=True)
            result = subprocess.run(cmd,env=dict(os.environ,FIN_GRUPPO=P.sha256_file(f)))
            esigi(result.returncode in (0,3),"processo "+c)
            carichi.append(leggi_json(out/f"carico-{n}-{c}.json")["secondi"])
            reg = R.Registro(out,dirs,CFG)
            if result.returncode==3:
                arresto = "margine di richiesta"
                break
        records = reg.verifica(tab)
        if arresto:
            break
        esigi(all(r["fisica"] in records for r in righe),"blocco incompleto")
    confine("fine")
    mancanti = ordine[len(records):]
    esigi(not reg.aperti and bool(arresto)==bool(mancanti),"stato della chiusura")
    I.scrivi(out/"grezzi.jsonl",[records[h] for h in list(tab)[:len(records)]])
    Z.pubblica(out/"mancanti.json",[dict(uso=r["uso"],fisica=r["fisica"]) for r in mancanti])
    stats = dict(ammesso=True,completo=not mancanti,mancanti=len(mancanti),arresto=arresto,spesa=dict(reg.spesa),
                 catena=reg.catena,aperte=len(reg.aperti),risposte=len(records),carichi=len(carichi))
    Z.pubblica(out/"chiusura.json",stats)
    return stats


def esegui(i,out,ds,incidenti,fine,gpu):
    esigi(ROOT==O.ROOT and (i==1 or not gpu),"operazione")
    if i==1:
        return produzione(out,ds[0],incidenti,fine,gpu)
    return cpu(out,ds,incidenti)
