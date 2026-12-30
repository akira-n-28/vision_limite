"""Adattamento v2 autorizzato per ID e lotto. Il record e le statistiche canonici restano puri."""
from collections import Counter
from hashlib import sha256

import calibrazione_ingresso as I
from calibrazione_ingresso import C,K,P,S,esigi,leggi
from replay_piano import CFG,impronta,caso


def collega(ric,dati,out):
    a = S.valida(ric)["replay"]
    p = out/"viste.jsonl"
    esigi(out.name==a["job"] and p.resolve()==p and p.stat().st_nlink==1 and
          P.sha256_file(p)==a["viste"]==CFG["firme"]["viste"],"manifesto di assegnazione")
    viste = leggi(p)
    esigi(len(viste)==len(dati["stats"])==16384 and dati["piano"].seme==CFG["training"],"copertura")
    for n,ids in enumerate(dati["piano"].lotti):
        g = viste[8*n:8*n+8]
        esigi(sum(x["condizione"]=="estranea" for x in g)==1 and
              dati["gruppi"][n]==a["micro"],"lotto o microcoppie")
        for j,(i,x) in enumerate(zip(ids,g,strict=True)):
            r = dati["record"][i]
            esigi((x["lotto"],x["pos"])==(n,j) and all(x[k]==r[k] for k in
                  ("id","origine","contenuto","compito","fonte")) and
                  (j>=6)==(r["fonte"]=="testo")==(r["png"] is None) and
                  x["vista"]==impronta([r["domanda"],r["compito"],x["png"]]),"identità "+i)
            if x["condizione"]=="estranea":
                esigi(j>=6 and x["png"] in dati["pngs"] and x["png"] not in [e["png"] for e in g[:6]]
                      and x["donatore"],"donatore "+i)
            else:
                esigi(x["png"]==r["png"] and x["donatore"] is None,"vista inattesa")
    dati["viste"] = {r["id"]:r for r in viste}


def residuo(proc,r,e):
    """In Memoria il primo token del testo utente apre la banca della singola riga."""
    ids = e.input_ids.tolist()
    q = r["domanda"]
    tok = proc.tokenizer
    chat = tok.apply_chat_template([dict(role="user",content=q)],tokenize=False,add_generation_prompt=True)
    ref = tok(chat,add_special_tokens=False,return_offsets_mapping=True)
    if e.patches:
        if proc.memory:
            start = chat.index(q,chat.index("<|im_start|>user"))
            pos = next(i for i,(_,end) in enumerate(ref["offset_mapping"]) if end>start)
            esigi(e.memory_start==pos,"visibilità della banca")
        else:
            j = ids.index(151652)
            t = len(e.patches[0])//4
            esigi(ids[j:j+t+2]==[151652]+[151655]*t+[151653],"blocco visivo")
            ids = ids[:j]+ids[j+t+2:]
    prompt = ref["input_ids"]+([151665,151666] if K.breve(r["compito"]) else [])
    target = e.labels[e.labels!=-100].tolist()
    esigi(chat.endswith("assistant\n") and ids==prompt+target and not set(ids)&K.VISIVI
          and target.count(151643)==1 and target[-1]==151643,"residuo, EOS o prefill")
    return ids


def adatta(proc,dati,n,puri):
    a = dati["ricetta"]["replay"]
    ids = dati["piano"].lotti[n]
    esigi("viste" in dati and dati["gruppi"][n]==a["micro"],"assegnazione assente")
    j, = [j for j,i in enumerate(ids) if dati["viste"][i]["condizione"]=="estranea"]
    i = ids[j]
    r,x = dati["record"][i],dati["viste"][i]
    esigi(j in (6,7) and (n,j,i)==(x["lotto"],x["pos"],x["id"]) and r["png"] is None and
          r["fonte"]=="testo" and not K.breve(r["compito"]) and x["donatore"] and
          x["vista"]==impronta([r["domanda"],r["compito"],x["png"]]),"vista non autorizzata")
    if a["dose"]==0:
        return puri
    raw = dati["pngs"][x["png"]]
    esigi(sha256(raw).hexdigest()==x["png"],"byte PNG donatore")
    im = K.dati.immagine(raw)
    # Descrittore effimero per il serializer v2, mai usato per piano, voto o contabilità.
    vista = dict(r,fonte="vista",png=x["png"])
    e,stat,target = K.verifica_v2(proc,vista,im)
    C.pixel(e,im)
    esigi(residuo(proc,r,e)==puri[j].input_ids.tolist() and
          e.labels[e.labels!=-100].tolist()==puri[j].labels[puri[j].labels!=-100].tolist() and
          impronta(target)==dati["stats"][i]["target"] and not stat["prefill"],"alterazione del testo")
    effettivi = puri.copy()
    effettivi[j] = e
    return effettivi


def firme(dati,n,es):
    ids = dati["piano"].lotti[n]
    dose = dati["ricetta"]["replay"]["dose"]
    return [impronta([i,dati["viste"][i]["png"] if dose else dati["record"][i]["png"],
                      e.input_ids.tolist(),e.labels.tolist(),e.memory_start,[list(g) for g in e.grids]])
            for i,e in zip(ids,es,strict=True)]


def verifica_via(proc,dati,ctx,out):
    """Tutto il piano a dose zero e con trattamento. Stesso ordine, target e pesi."""
    via = dati["ricetta"]["via"]
    esigi(dati["ricetta"]["replay"]["dose"]==1,"ricetta per l'ammissione")
    zero = dict(dati,ricetta=S.replay(via,dati["ricetta"]["vincoli"],out.name,0))
    tot = Counter()
    righe,lotti = [],[]
    for n,ids in enumerate(dati["piano"].lotti):
        if n%256==0:
            print("controllo CPU",via,n,flush=True)
        es = I.esempi(proc,zero,n,ids)
        vecchie = [dati["stats"][k] for k in ids]
        for i,e in zip(ids,es,strict=True):
            residuo(proc,dati["record"][i],e)
        gruppi = dati["gruppi"][n]
        micro = C.partizione(es,vecchie,2,True,canone=gruppi)
        esigi(micro==dati["micro"][n],"dose zero "+str(n))
        eff = adatta(proc,dati,n,es)
        firme0,firme1 = firme(zero,n,es),firme(dati,n,eff)
        diff = [j for j in range(8) if firme0[j]!=firme1[j]]
        esigi(len(diff)==1 and diff[0] in (6,7),"trattamento")
        rows = [dict(x,patch=sum(map(len,e.patches))) for x,e in zip(vecchie,eff,strict=True)]
        esigi(I.coppie(rows,micro,canonico=True)==gruppi,"ordine delle coppie")
        parti = C.partizione(eff,rows,2,True,canone=gruppi)
        for g,m,old in zip(gruppi,parti,micro,strict=True):
            esigi(all(m[k]==old[k] for k in ("ids","t","peso")) and
                  (diff[0] in g or old==m),"pesi o coppia non trattata")
            for j in g:
                i = ids[j]
                r = dati["record"][i]
                x,e,v = rows[j],eff[j],dati["viste"][i]
                esigi(len(e)<=ctx and x["utili"]==int((e.labels[1:]!=-100).sum()),"contesto o troncamento")
                pad = max(len(eff[k]) for k in g)-len(e)
                pp = max(rows[k]["patch"] for k in g)-x["patch"] if x["patch"] else 0
                t = r["fonte"]=="testo"
                tot.update(righe=1,testi=int(t),immagini=int(bool(e.patches)),token=x["utili"],
                           testuali=t*x["utili"],trattati=(j==diff[0])*x["utili"],patch=x["patch"],
                           base=vecchie[j]["patch"],padding=pad,padding_patch=pp,lun=len(e))
                righe.append(dict(id=i,lotto=n,pos=j,via=via,finestra=n//256,procedura=caso(r) if t else r["compito"],
                                  condizione=v["condizione"],png=v["png"],input=impronta(e.input_ids.tolist()),
                                  target=x["target"],utili=x["utili"],lunghezza=len(e),padding=pad,
                                  patch=x["patch"],padding_patch=pp,banca=e.memory_start))
        lotti.append(dict(lotto=n,zero=firme0,trattato=firme1,micro=parti))
    attesi = dict(righe=16384,testi=4096,immagini=14336,token=1721734,testuali=380262,trattati=190332,
                  patch=16079064,base=13385360)
    esigi(all(tot[k]==v for k,v in attesi.items()),"conteggi "+str(tot))
    C.scrivi(out/f"righe-{via}.jsonl",righe)
    C.scrivi(out/f"lotti-{via}.jsonl",lotti)
    return dict(tot,massimo=max(r["lunghezza"] for r in righe))


def carica_firme(prep):
    r = prep["ricetta"]
    a = r["replay"]
    cpu = I.O.ROOT/a["job"]
    f = cpu/("lotti-"+r["via"]+".jsonl")
    esigi(f.resolve()==f and P.file_entry(f)==I.leggi_json(cpu/"indice.json")["files"][f.name],"firme CPU")
    dati = leggi(f)
    esigi([x["lotto"] for x in dati]==list(range(2048)),"lotti CPU")
    prep["attesi"] = [x["trattato" if a["dose"] else "zero"] for x in dati]


def ricette(archivio,storico,job,via):
    """Catena 33752 → produttore → file realmente usati, anche da copie locali."""
    from limite_vl import ricetta,stato_tecnico as ST
    from replay_piano import PROD,STORICO
    j = PROD[via]
    fine = archivio/"33752/indice.json"
    indice = archivio/j/"indice.json"
    esigi(P.sha256_file(fine)==STORICO["origini"]["33752"] and
          P.sha256_file(indice)==I.leggi_json(fine)["precedenti"][j],"produttore "+via)
    ix = I.leggi_json(indice)
    nome = "scienza-"+via+"-R1"
    run = storico/nome
    a = ix["stats"]["R1"]
    esigi(ix["sha"]==STORICO["training"] and ix["job"]==j and ix["ok"] and
          a["firme"]==I.leggi_json(fine)["stats"]["celle"][nome],"catena R1")
    for k,h in a["file"].items():
        ST.controlla(run/k)
        esigi(P.sha256_file(run/k)==h,"registro R1 "+k)
    old = S.valida(I.leggi_json(run/"ricetta.json"))
    esigi(old==I.leggi_json(storico/(nome+".json")) and old["nome"]==nome,"ricetta storica")
    cfg = I.leggi_json(run/"config.json")
    out,diff = [],{}
    for dose in (0,1):
        r = S.valida(S.replay(via,old["vincoli"],job,dose))
        cambi = ricetta.differenze(r,old)
        esigi(cambi==["autorizzazione","destinazione","nome","replay","scopo"] and
              not ricetta.differenze(cfg,ricetta.config_trainer(r)),"campi non ammessi")
        diff[r["nome"]] = {k:[old.get(k),r[k]] for k in cambi}
        out.append(r)
    return out,diff
