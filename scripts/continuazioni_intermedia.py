"""Pannelli ciechi e voto separato per l'unica intermedia a 1024."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

import continuazioni_dati as B
from continuazioni_contratto import A,C,G,K,P,carica,esigi,leggi,leggi_json,scrivi,pixel
from limite_vl.generation import decode_until_eos

TESTI = ("sistema","quadratica","conteggio","urne")


def indicizza(rows,ids=None):
    idx = {r["id"]:r for r in rows}
    esigi(len(idx)==len(rows) and (ids is None or set(idx)==set(ids)), "ID mancanti o duplicati")
    return idx


def pannelli(b):
    esigi(P.sha256_file(b/"batteria.json")==A.SCI["batteria"],"batteria")
    coppie = leggi_json(b/"batteria.json")["diagnostica"]
    s = b/"sviluppo"
    vis = indicizza(leggi(s/"somma.jsonl"))
    figure = []
    for a,z in coppie:
        esigi(vis[a]["domanda"]==vis[z]["domanda"] and vis[a]["png"]!=vis[z]["png"],"coppia")
        figure.extend(dict(vis[i],condizione="somma",compito="algebra/figura") for i in (a,z))
    tutte = leggi(s/"testo.jsonl")+leggi(s/"supplemento.jsonl")
    indicizza(tutte)
    def ordine(r):
        return sha256(("360dec1|intermedia|"+r["id"]).encode()).hexdigest()
    testi = [dict(r,condizione="puro") for t in TESTI for r in
             sorted((r for r in tutte if r["compito"]=="testo/"+t),key=ordine)[:4]]
    esigi(len(coppie)==8 and len(figure)==len(testi)==16 and len(indicizza(figure+testi))==32 and
          all(set(r)=={"domanda","compito","id","png","condizione"} for r in figure+testi),"pannello")
    return coppie,figure+testi


def distrattori(vis,coppie,fam,vecchi):
    idx = indicizza(vis)
    f = {i:x["famiglia"] for x in fam for i in x["ids"]}
    usi = Counter()
    out = []
    for r in vecchi:
        i = r["id"]
        a = idx[i]
        q = a["senza_figura"]["somma"]
        esigi(q==r["domanda"] and q.splitlines(),"origine distrattore")
        def costo(v):
            return v["dimensioni"]!=a["dimensioni"],usi[v["id"]],A.seme3("donatore",i,v["id"])
        b = min((v for v in vis if f[i]!=f[v["id"]] and a["png"]!=v["png"] and
                 v["senza_figura"]["somma"].splitlines()[0]!=q.splitlines()[0]),key=costo)
        usi[b["id"]] += 1
        out.append(dict(id=i,domanda=q,png=b["png"],donatore=b["id"],storico=r["png"],
                        famiglia=f[i],altra=f[b["id"]],eccezione_dimensioni=a["dimensioni"]!=b["dimensioni"],
                        uso=usi[b["id"]]))
    indicizza(out,[i for g in coppie for i in g])
    return out


def richiesta(d,r,proc):
    im = carica(d,r)
    e = K.prompt_v2(proc,r["domanda"],r["compito"],im)
    pixel(e,im)
    esigi(not K.breve(r["compito"]) and (im is None)==(r["condizione"]=="puro") and
          (e.labels==-100).all(),"prefill o modalità")
    return e,dict(input=C.impronta(e.input_ids.tolist()),lunghezza=len(e),png=r["png"],
                  griglie=[list(x) for x in e.grids],banca=e.memory_start)


def congela(d,b,out,procs):
    coppie,rows = pannelli(b)
    ds = distrattori(leggi(d/"visibili.jsonl"),coppie,leggi(d/"famiglie.jsonl"),
                     leggi(b/"sviluppo/distrattore.jsonl"))
    scrivi(out/"distrattori.jsonl",ds)
    for r in rows:
        r["prompt"] = {via:richiesta(d,r,p)[1] for via,p in procs.items()}
        if not r["png"]:
            esigi(len({s["input"] for s in r["prompt"].values()})==1,"prompt puro")
    scrivi(out/"ingressi.jsonl",rows)
    P.write_new_json(out/"intermedia.json",dict(coppie=coppie,regole=A.SCI["intermedia"],
        parser=P.sha256_file(Path(__file__)),v2=P.sha256_file(Path(K.__file__)),massimo=3072,
        input=P.sha256_file(out/"ingressi.jsonl"),passo=1024,unita="entrambe le somme a EOS per voto"))
    # Si riscontra anche la separazione delle chiavi senza consegnarle al generatore.
    chiavi(d,b,rows)


def chiavi(d,b,rows):
    idx = indicizza(rows)
    ris = {}
    txt = leggi(b/"chiavi/testo.jsonl")+leggi(b/"chiavi/supplemento.jsonl")
    for i,r in indicizza(txt).items():
        if i in idx:
            esigi(all(r[k]==idx[i][k] for k in ("png","compito","domanda")) and idx[i]["condizione"]=="puro",
                  "chiave testuale")
            B.identita(r)
            ris["puro",i] = r
    spec = {h:(g["famiglia"],s) for g in leggi(d/"famiglie.jsonl")
            for h,s in zip(g["png"],g["specifiche"],strict=True)}
    for i,r in indicizza(leggi(b/"chiavi/algebra.jsonl")).items():
        if i not in idx:
            continue
        v = idx[i]
        fam,s = spec[v["png"]]
        ist = G.da_specifica(s)
        g = dict(specifiche=[s],famiglia=C.famiglia([ist]),png=[v["png"]])
        x = next(x for j in (0,1) for x in B.algebra(g,j,1)
                 if x["compito"]=="algebra/figura" and x["meta"]["op"]=="somma")
        esigi(v["condizione"]=="somma" and x["domanda"]==v["domanda"] and r["famiglia"]==fam and
              x["risposta"]==B.box(r["gold"]["somma"]) and G.premesse(ist)==r["fatti"],"chiave somma")
        ris["somma",i] = dict(x,id=i,famiglia=fam)
    esigi(set(ris)=={(r["condizione"],r["id"]) for r in rows},"copertura chiavi")
    return ris


def conclusione(s):
    """Grammatica finita. Nessun accesso al riferimento."""
    m = re.fullmatch(r"\s*(?:<think>((?:(?!</?think).)*)</think>\s*)?(.*)",s,re.S)
    esterno = m[2].strip()
    esigi(not re.search(r"<\s*/?\s*think|<\||�",esterno,re.I) and
          not re.search(r"<\s*/?\s*think",m[1] or "",re.I),"tag ambiguo o testo illeggibile")
    esigi(esterno.count("\\boxed")==1 and "\\fbox" not in esterno,"numero di conclusioni")
    prima,corpo = esterno.split("\\boxed")
    # Solo chiusura del delimitatore abbinato e punteggiatura dopo il risultato.
    prima = prima.rstrip()
    chiusura = ""
    for sx,dx in (("\\[","\\]"),("\\(","\\)"),("$$","$$"),("$","$")):
        if prima.endswith(sx):
            chiusura = dx
            prima = prima[:-len(sx)].rstrip()
            break
    num = r"[+-]?[0-9]{1,12}"
    q = re.fullmatch(r"\s*\{\s*("+num+r"(?:/[0-9]{1,12})?|[+-]?\\d?frac\{"+num+
                     r"\}\{[0-9]{1,12}\})\s*\}\s*"+re.escape(chiusura)+r"\s*[.!]?",corpo)
    esigi(q,"riquadro o coda non determinabile")
    esigi(not re.search(r"(?i)\b(?:answer|result|solution|sum|total|therefore|thus|hence|finally|conclude|equals)"
                        r"\b[^.!?\n]*\d|(?:^|[.!?\n])\s*[\$\\(\[]*[+-]?\d+\s*[\$\\)\]]*[.!?]?(?:\s|$)",
                        prima) and not re.search(r"(?:=|:)\s*[\$\\(\[]*[+-]?\d+[\$\\)\]]*\s*[.,]?\s*$",prima),
          "conclusione concorrente")
    esigi(not re.search(r"(?i)(?:\b(?:answer|solution|answering|result|final|conclusion|risultato|risposta|gives)\b"
                        r"|(?:^|\n)\s*\w\s*=)\s*(?:is|equals|=|:)?\s*[\\$\[(]*"
                        r"(?:[+-]?\d|[+-]?\\?d?frac\{)",prima),"altra risposta esterna")
    return K.razionale(q[1]),m[1]


def voto(tok,tokens,stop,r):
    s,eos,n = decode_until_eos(tok,tokens)
    esigi(len(tokens)==n+int(eos) and stop==("eos" if eos else "limite"),"arresto incoerente")
    v = K.voto_v2(tok,tokens,r)
    v.update(matematico=False,leggibile=False,valore=None,motivo=None)
    try:
        x,rag = conclusione(s)
        v.update(leggibile=True,valore=str(x),matematico=eos and x==K.razionale(r["risposta"][7:-1]))
        if rag:
            # La diagnostica interna non cambia nessuno dei due voti.
            linee = rag.strip().splitlines()
            rif = r["reasoning_content"].splitlines()
            if r["compito"]=="algebra/figura" and linee:
                try:
                    v["fatti"] = K.confronto_breve("algebra/estrazione",linee[0],rif[0])
                except (ValueError,ZeroDivisionError):
                    v["fatti"] = None
            if linee==rif:
                v["passaggi"] = "verificati"
            elif len(linee)==len(rif) and all(re.sub(r"[+-]?\d+","#",a)==re.sub(r"[+-]?\d+","#",b)
                                              for a,b in zip(linee,rif)):
                v["passaggi"] = "discordanti dal calcolo verificato"
    except (ValueError,ZeroDivisionError) as e:
        v["motivo"] = str(e)
    v["solo_formato"] = v["matematico"] and not v["corretto"]
    return v


PURO = "scienza-c3-R0"


def fisiche(rows,celle):
    indicizza(rows)
    esigi(set(celle)=={f"scienza-{v}-R{j}" for v in ("c3","diretto","memoria") for j in range(3)} and
          Counter(r["condizione"] for r in rows)=={"somma":16,"puro":16},"pannelli autorizzati")
    return {(nome,r["condizione"],r["id"]):r for nome in celle for r in rows
            if r["condizione"]=="somma" or not nome.endswith("R0") or nome==PURO}


def pannello(x):
    import continuazioni_scienza as CS
    root = CS.I.O.ROOT
    v = x["vincoli"]
    b = root/v["piano"]
    p = leggi_json(b/"intermedia.json")
    esigi(p==x["pannello"] and p["passo"]==1024 and p["massimo"]==3072 and
          P.sha256_file(b/"ingressi.jsonl")==p["input"] and p["parser"]==P.sha256_file(Path(__file__)) and
          p["v2"]==P.sha256_file(Path(K.__file__)),"protocollo congelato")
    return root/v["dati"],leggi(b/"ingressi.jsonl"),p["coppie"]


def singola(out,nome,d,richieste,x,verifica,spesa,politica):
    import torch
    import time
    import batteria_inferenza as F
    import continuazioni_scienza as CS
    import pilota1_addestramento as T
    t0 = time.monotonic()
    run = CS.ROOT/nome
    prep = T.prepara_ricetta(run/"ricetta.json")
    cfg = prep["cfg"]
    via = cfg["via"]
    esigi(prep["ricetta"]["vincoli"]==x["vincoli"] and prep["ricetta"]["nome"]==nome,"ricetta")
    device = torch.device("cuda:0")
    m,proc,_ = T.modello_reale(cfg,device,prep["percorsi"]["adapter_iniziale"])
    st = CS.ST.Stato(T,m,cfg,device)
    h = verifica["celle"][nome]["1024"]
    meta = st.carica(CS.ST.destinazione(run,1024),h["manifesto"],prep["piano"],storico=True)
    esigi(meta["sha256"]==h["stato"] and meta["passo"]==1024 and
          meta["extra"]["numerica"]==cfg["numerica"],"stato a 1024")
    es = CS.CT.coppia(prep,proc)
    imp = CS.D.rileggi(T,m,cfg,es,device,lambda tipo,n:spesa.prenota(tipo,n,cella=nome))
    CS.ST.confronto(meta["extra"]["imposti"],imp,"rilettura 1024")
    del st,prep,es
    m.eval()
    lm = m.language_model
    esigi(lm.head_precision_mode=="oracle_exact" and lm.config._attn_implementation=="sdpa" and
          next(lm.parameters()).dtype==torch.bfloat16 and lm.config.max_position_embeddings==F.contesto()
          and lm.generation_config.eos_token_id in (151643,[151643]) and
          lm.generation_config.num_beams in (None,1) and proc.memory==(via=="memoria"),"politica")
    politica_locale = dict(config=lm.config.to_json_string(),generazione=lm.generation_config.to_dict(),
                           testa=lm.head_precision_mode,attenzione=lm.config._attn_implementation,
                           batch=1,cache=True,greedy=True,limite=3072,template=proc.tokenizer.chat_template)
    if politica:
        CS.ST.confronto(politica,politica_locale,"politica comune")
    else:
        politica.update(politica_locale)
        P.write_new_json(out/"politica.json",politica)
    if nome.endswith("R0"):
        pesi = {k:v for k,v in meta["fissi"].items() if k.startswith("language_model.")}
        esigi(C.impronta(dict(pesi=pesi,logit=imp["fp32"]["richieste"]["testo"]))==verifica["puro"],
              "puro comune")
    P.write_new_json(out/(nome+".json"),dict(firma=h,imposti=imp,politica=C.impronta(politica),
                                              secondi_lettura=time.monotonic()-t0))
    obs = F.Osservatore()
    try:
        with T.prodotti_in_valutazione(m,cfg):
            for cond in ("somma","puro"):
                puro = cond=="puro"
                if puro:
                    m.remove_hooks()
                    esigi(not F.L.hook(lm),"hook nel puro")
                for i,r in enumerate(r for r in richieste if r["condizione"]==cond):
                    if spesa.totali["token"]+3072>CS.TETTI["token"]:
                        return False
                    e,firma = richiesta(d,r,proc)
                    esigi(firma==r["prompt"][via] and len(e)+3072<=lm.config.max_position_embeddings,"prompt")
                    b = F.I.left_pad([e])
                    spec = dict(modello="puro" if puro else via,compito="esatto" if puro else "integrata",
                                cella=via+"-"+cfg["fase"],png=r["png"],limite=3072)
                    F.I.coerente(spec,b)
                    identita = dict(cella=nome,passo=r["id"])
                    spesa.prenota("richieste",1,**identita)
                    y = F.genera(obs,lm if puro else m,proc,spec,b,F.impronte(b),not puro and i==0)
                    n = len(y["g"]["token_ids"])
                    CS.CT.appendi(out/"grezzi.jsonl",dict(cella=nome,id=r["id"],condizione=cond,checkpoint=h,
                                 prompt=firma,lotto=F.impronte(b),**y))
                    spesa.prenota("restituzione",n,effettivi=n,**identita)
                    print(nome,cond,i+1,n,spesa.totali,flush=True)
    finally:
        m.remove_hooks()
    return True


def genera(out,x,verifica):
    import gc
    import torch
    import continuazioni_scienza as CS
    import backward_lotto as L
    d,rows,_ = pannello(x)
    piano = fisiche(rows,verifica["celle"])
    spesa = CS.Spesa()
    esigi(len(piano)==256 and spesa.verifica()==verifica["spesa"] and not spesa.totali["richieste"],
          "budget iniziale")
    politica = {}
    with L.stretta():
        for nome in verifica["celle"]:
            richieste = [r for (c,_,_),r in piano.items() if c==nome]
            if not singola(out,nome,d,richieste,x,verifica,spesa,politica):
                break
            gc.collect()
            torch.cuda.empty_cache()
    g = leggi(out/"grezzi.jsonl")
    esigi([(r["cella"],r["condizione"],r["id"]) for r in g]==list(piano)[:len(g)] and
          len(g)==spesa.totali["richieste"] and not spesa.in_corso and
          sum(len(r["g"]["token_ids"]) for r in g)==spesa.totali["token"],"copertura")
    mancanti = list(piano)[len(g):]
    P.write_new_json(out/"mancanti.json",mancanti)
    return dict(spesa=spesa.verifica(),mancanti=len(mancanti),completa=not mancanti)


def bilancio(a,b):
    esigi(a.keys()==b.keys(),"unità diverse")
    return dict(prima=sum(a.values()),dopo=sum(b.values()),delta=sum(b.values())-sum(a.values()),
                guadagnati=[i for i in a if b[i] and not a[i]],persi=[i for i in a if a[i] and not b[i]],
                invariati=[i for i in a if a[i]==b[i]])


def confronti(esiti,coppie,rows):
    idx = {(e["cella"],e["id"]):e for e in esiti}
    figure = [i for pair in coppie for i in pair]
    esigi(len(idx)==len(esiti)==256 and len(figure)==len(set(figure))==16 and
          set(figure)=={r["id"] for r in rows if r["condizione"]=="somma"},"denominatori")
    result = []
    for via in ("c3","memoria","diretto"):
        for voto in ("corretto","matematico"):
            def visuale(f):
                return {idx[f,a]["famiglia"]:idx[f,a][voto] and idx[f,b][voto] for a,b in coppie}
            for j in (1,2):
                nome = f"scienza-{via}-R{j}"
                prima = nome[:-1]+str(j-1)
                a,b = visuale(prima),visuale(nome)
                esigi(len(a)==len(b)==8 and all(idx[n,i]["famiglia"]==idx[n,k]["famiglia"]
                      for n in (nome,prima) for i,k in coppie),"famiglie")
                result.append(dict(cella=nome,riferimento=prima,compito="somma",voto=voto,**bilancio(a,b)))
                for t in (*TESTI,"tutto"):
                    ids = [r["id"] for r in rows if r["condizione"]=="puro" and
                           (t=="tutto" or r["compito"]=="testo/"+t)]
                    esigi(len(ids)==(16 if t=="tutto" else 4),"testo")
                    a,b = [{i:idx[n,i][voto] for i in ids} for n in (PURO,nome)]
                    result.append(dict(cella=nome,riferimento=PURO,compito="testo/"+t,voto=voto,**bilancio(a,b)))
    return result


def punteggio(out,x,verifica,cartella):
    import batteria_inferenza as F
    import continuazioni_scienza as CS
    d,rows,coppie = pannello(x)
    ctx = fisiche(rows,verifica["celle"])
    keys = chiavi(d,d.parent/"33736",rows)
    g = leggi(cartella/"grezzi.jsonl")
    mancanti = leggi_json(cartella/"mancanti.json")
    esigi([list(k) for k in list(ctx)[len(g):]]==mancanti,"richieste mancanti")
    spesa = CS.Spesa().verifica()
    esigi(spesa==leggi_json(cartella/"indice.json")["stats"]["spesa"] and
          spesa["richieste"]==len(g) and spesa["token"]==sum(len(e["g"]["token_ids"]) for e in g),"spesa")
    proc = F.loader.processore("siglip2")
    esiti = []
    for e in g:
        n,c,i = e["cella"],e["condizione"],e["id"]
        r = ctx.pop((n,c,i))
        via = n.split("-")[1]
        esigi(e["prompt"]==r["prompt"][via] and e["checkpoint"]==verifica["celle"][n]["1024"] and
              e["controllo"]["finiti"] and e["controllo"]["passi"]==e["g"]["passi"],"provenienza")
        y = e["g"]
        F.valida(proc,y,3072,e["prompt"]["lunghezza"])
        ref = keys[c,i]
        esiti.append(dict(cella=n,id=i,condizione=c,compito=r["compito"],famiglia=ref.get("famiglia"),
                     gold=ref["risposta"],passi=y["passi"],secondi=y["tempo_s"],
                     **voto(proc.tokenizer,y["token_ids"],y["arresto"],ref)))
    esigi([list(k) for k in ctx]==mancanti,"copertura")
    scrivi(out/"esiti.jsonl",esiti)
    if not mancanti:
        scrivi(out/"confronti.jsonl",confronti(esiti,coppie,rows))
        scrivi(out/"rinvii.jsonl",[dict(id=r["id"],originale=PURO,celle=[n for n in verifica["celle"]
               if n.endswith("R0")],identita=verifica["puro"]) for r in rows if r["condizione"]=="puro"])
    return dict(completezza=not mancanti,spesa=spesa,mancanti=mancanti,risposte=len(esiti))
