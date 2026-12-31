"""Sei finali espliciti, nessuna ricerca dell'ultimo checkpoint."""
import finale_modelli as M
from finale_modelli import ST, S, F
from r1_piano import A, ARCHIVIO, CFG, L, P, esigi, file, impronta, leggi, leggi_json


def contratto(c,run,h,m):
    radice,nome,job = CFG["stati"][c]
    via,trattamento = c.split("-")
    esigi(run.name==nome and m["via"]==via and m["passo"]==2048 and m["fase"]=="R1"
          and h==dict(manifesto=P.sha256_file(ST.destinazione(run,2048)/"continuazione.json"),
                      byte=m["byte"],stato=m["sha256"]) and m["file"]==ST.metadati(run),
          "manifesto, stato o destinazione "+c)
    r = leggi_json(run/"ricetta.json")
    S.valida(r)
    a = m["extra"]["padre"]
    n,ric,adapter = S.ORIGINI[via]
    esigi(r["nome"]==nome and r["autorizzazione"]==radice and r["fase"]=="R1" and r["via"]==via
          and ("replay" in r)==(trattamento=="replay") and r["numerica"]==m["extra"]["numerica"]
          and (a["job"],a["run"],a["passo"],a["ricetta"],a["file"][F.ADAPTER])==
          (M.PRODUTTORI[via],n,8192,ric,adapter),"genitore o ricetta "+c)
    pesi,sonde = m["firma"]["pesi"],m["extra"]["imposti"]
    esigi(len(m["fissi"])==437 and all(pesi[k]==v for k,v in m["fissi"].items())
          and set(sonde)=={"bf16","fp32"},"fissi o sonde "+c)
    sig = M.decoder_firma(pesi,sonde["fp32"]["richieste"]["testo"])
    stato = dict(**sig,checkpoint=h["manifesto"],passo=2048,padre=adapter,prefisso=m["prefisso"])
    dest = ARCHIVIO.parent/radice/nome
    cert = dict(cella=c,run=str(dest),job=job,manifesto=h["manifesto"],sha256=h["stato"],
                ricetta=m["file"]["ricetta.json"],pesi=impronta(pesi),sonde=impronta(sonde),
                firma=impronta(m["firma"]),identita=impronta(stato))
    return stato,cert


def inventario(t,bat,rep,ix,radici=None):
    """Sul Mac verifica i manifesti certificati. In ammissione e chiusura include i byte di stato.pt."""
    live = radici is None
    storici = leggi_json(bat/"33762/stati.json")
    esigi(impronta(storici)==A.STORICO["stati"],"stati storici")
    mappa = leggi_json(file(ix,rep/"33923","caricamenti.json"))
    esigi(impronta(mappa)==ix["33923"]["stats"]["caricamenti"],"33923")
    file(ix,rep/"33918","viste.jsonl")
    pn = S.Piano(A.CFG["training"],1,8,1,tuple(tuple(r["id"] for r in g)
                                             for g in leggi(t/"33747/piano.jsonl")))
    cert = leggi_json(t/"33752/indice.json")["stats"]
    esigi(cert["ammesso"],"33752")
    stati,carichi,comuni = {},{},{}
    for c,(radice,nome,job) in CFG["stati"].items():
        via = c.split("-")[0]
        nuovo = c.endswith("-replay")
        run = (ARCHIVIO.parent/radice if live else radici[radice])/nome
        x = (ix[job] if nuovo else leggi_json(t/job/"indice.json"))["stats"]["R1"]
        for n in ("ricetta.json","config.json","consumati.tsv","passi.jsonl","piano.json","piano.tsv",
                  "checkpoint/passo-002048/continuazione.json"):
            ST.controlla(run/n)
            esigi(P.sha256_file(run/n)==x["file"][n],"file "+c+"/"+n)
        ck = ST.destinazione(run,2048)
        h = x["firme"]["2048"]
        m = ST.verifica(ck,h["manifesto"]) if live else leggi_json(ck/"continuazione.json")
        ST.verifica_prefisso(ck,m,pn,256)
        stato,y = contratto(c,run,h,m)
        a = m["extra"]["padre"]
        if live:
            esigi((ck/"stato.pt").stat().st_size==m["byte"] and str(run)==y["run"]
                  and a==M.CS.I.genitori()[via+"-esplicita"],"percorso o padre")
        if nuovo:
            esigi(mappa[via]==dict(percorso=str(ST.destinazione(ARCHIVIO.parent/radice/nome,2048)),
                    padre=a,prefisso=m["prefisso"],stati=x["firme"],
                    **{k:y[k] for k in ("job","manifesto","sha256","ricetta","pesi","sonde")}),
                  "mappa "+via)
        else:
            esigi(x["firme"]==cert["celle"][nome] and storici[c]==stato,"storico "+c)
        comuni[c] = (a,m["prefisso"],m["inventario"],m["fissi"],m["file"]["config.json"])
        stati[c],carichi[c] = stato,y
    esigi(all(comuni[v+"-R1"]==comuni[v+"-replay"] for v in A.VIE)
          and all(len({x[k] for x in stati.values()})==6 for k in ("decoder","checkpoint","inferenza"))
          and len({x["sha256"] for x in carichi.values()})==6,"identità distinte")
    return stati,carichi


def verifica_carico(info,c,stati,cert,pol):
    p = info["precisione"]
    via = c.split("-")[0]
    esigi(info["cella"]==c and info["stato"]==stati[c] and info["politica"]==pol
          and info["pesi"]==cert[c]["pesi"] and impronta(info["imposti"])==cert[c]["sonde"]
          and p["encoder_pesi"]==["torch.bfloat16"] and p["encoder_calcolo"]=="bf16"
          and p["adapter"]==["torch.float32"] and p["prodotti_proiettori"]=="fp32"
          and len(p["prodotti_strati"])==dict(c3=6,memoria=18,diretto=2)[via]
          and set(p["prodotti_strati"].values())=={"fp32"},"carico "+c)


def ingressi(src,procs,d):
    ctx = F.contesto()
    massimi = {}
    for via,proc in procs.items():
        massimo = 0
        for r in src["usi"]:
            _,sig = L.ingresso(proc,dict(r,dest=via+"-R1"),d,ctx)
            ST.confronto(sig,src["firme"][via,r["uso"]]["contratto"],via+"/"+r["uso"])
            massimo = max(massimo,sig["prompt"]["lunghezza"]+r["limite"])
        massimi[via] = massimo
    esigi(set(massimi)==set(A.VIE),"processor")
    return dict(conteggio=len(procs)*len(src["usi"]),contesto=ctx,massimi=massimi)
