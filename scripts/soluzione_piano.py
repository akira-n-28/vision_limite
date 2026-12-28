"""Sviluppo bloccato 8192. Ricostruibile anche dalle copie leggere sul Mac."""
from collections import Counter
from hashlib import sha256
from pathlib import Path

import continuazione_origini as O
import continuazione_job as CP
import prevenzione_finale as F
from sviluppo_job import ROOT, L, S, E, U, A, Z, P, destinazione, esigi, leggi_json
from sviluppo_piano import V, C, PR, PURO, leggi, mappa

BASE = "92407be0fcfc80c9d2500c6b632a73d0f286d261"
LEDGER = "ac9a1f14f9f4133e6f73ad6bb03d160c4d4c60f00e2fc9ffae514ed779719239"
REV = "267a7e2b57d728ebcb61aaa371566a2d74f3dce6"
FINE = "c291c735bed64263036324ceb080dbf2c36719ba40ec39549a6a8269288d296f"
ID = "1c5f5b0eb90eb27e48f2aeff386cbf1be30664e2660f5d7738d49f51b9af0937"
CELLE = {"rc": ("33620","33624","fd6961379a6f139bb4b08268145130a60a86b0d1a32a85ec286ae035c2076c68"),
         "re": ("33621","33625","01574a9e9acad31bc7633cdf20e5339dbd593124e2716bb4c165e22c3ca53525")}
SENT = ["0591448bfef6b98e713f0bea","20a7773a175983a5044ff243"]
REGOLE = dict(seme=20261225, bootstrap=10000, quantili="lineari", limite=3072, taglio=256, segmento=128,
              fisiche=[128,78,32], greedy=731136, imposte=256, sentinelle=SENT, template=F.TEMPLATE,
              decoder=F.DECODER, rami=["00","01","10","11"], primario="due corrette a EOS")
FIRMA = "bb4c0b18ea83bc01c7350abe69fc0c71f96187f556e107e32e50daeeb84eaf61"


def insieme(ids, n, sig):
    esigi(len(ids)==len(set(ids))==n and sha256("".join(i+"\n" for i in sorted(ids)).encode()).hexdigest()==sig,
          "insieme ID")


def checkpoint(c, x):
    j,_,digest = CELLE[c]
    ck = x["checkpoint"]["8192"]
    path = destinazione(c)/"checkpoint/passo-008192"
    esigi(x["sha"]==REV and x["basi"]["language_model"]==F.DECODER and x["job"]==ck["job"]==j
          and x["cella"]==ck["cella"]==c and x["ricetta"]==ck["ricetta"]==P.sha256_file(S.file_ricetta(c))==S.SHA[c]
          and ck["scala"]=="rms" and ck["passo"]==8192 and ck["percorso"]==str(path) and
          ck["file"]["checkpoint/passo-008192/"+S.PESI_FILE]==digest and len(ck["gate"])==4, "checkpoint "+c)
    return ck


def origini(mv, ledger):
    esigi(sha256(ledger).hexdigest()==LEDGER, "ledger 92407be")
    O.catena(mv,33618,CP.OPS,REV,L.FIRMA_8192,8192,FINE,ledger.splitlines()[-10:])
    d = mv/"33618"
    attese = leggi_json(d/"indice-valutazione.json")
    dis = leggi_json(d/"disegno.json")
    esigi(dis["firma"]==L.FIRMA_8192 and dis["indice"]==C.impronta(attese),"disegno")
    libere, pesi = {}, {}
    for c,(j,v,_) in CELLE.items():
        ck = pesi[c] = checkpoint(c,leggi_json(mv/j/"produzione.json"))
        esigi(ck==leggi_json(mv/v/"avvio-valutazione.json")["8192"] and
              ck["adapter"]==leggi_json(mv/v/"carico-8192.json")["adapter"],"valutatore")
        righe = leggi(mv/v/"libere.jsonl")
        E.copertura([r for r in attese if r["cella"]==c and r["modo"]=="greedy"],righe)
        libere[c] = {(r["id"],r["compito"]):r for r in righe if r["passo"]==8192}
    return pesi,libere


def storico(fin,sv):
    h = L.storico(fin,"33521","prefissi.json","attese.jsonl")
    d = fin/"33522"
    idx = L.storico(fin,"33522","avvio.json",*(str(f.relative_to(d)) for f in (d/"record").glob("*.json")))
    av = leggi_json(d/"avvio.json")
    cert = fin/"33523/indice.json"
    esigi(P.sha256_file(cert)=="976856676b7f228d9d23efd0fbb03cff0f3034501bde1cfbc27b5a3497b088a7","33523")
    z = leggi_json(cert)
    rr = F.archivio(d/"record",96)
    esigi(av["pre"]==z["pre"]=="33521" and z["generazione"]=="33522" and z["indice"]==L.INDICI["33522"]
          and z["fisiche"]==96 and z["digest"]==idx["digest"]==F.impronta(rr) and
          av["checkpoint"]==av["prima"]==F.PURO==h["pesi"]["rif"] and av["template"]==h["template"]==F.TEMPLATE,
          "rilettura puro")
    a = sv/"33588"
    esigi(P.sha256_file(a/"indice.json")=="fb770e883b364a98f43cd42de1802f14c461281c8d3da2aec883b4f278612550"
          and P.sha256_file(a/"libere.jsonl")==leggi_json(a/"indice.json")["files"]["libere.jsonl"]["sha256"],"33588")
    puro = {r["richiesta"]["id"]:r for r in rr if r["richiesta"]["pannello"]=="finale"}
    attese = mappa([r for r in leggi(fin/"33521/attese.jsonl") if r["pannello"]=="finale" and r["blocco"]=="rif"])
    esigi(len(puro)==64 and {i:r["richiesta"] for i,r in puro.items()}==attese,"fisiche")
    return puro,mappa(leggi(a/"libere.jsonl"))


def indipendente(i):
    # Espansione diretta, senza interpolazione né metodi di Istanza.
    (h,k),(u,v),(x,y),(z,w) = i.V,i.P,i.A,i.B
    a,m = V.Q(v-k,(u-h)**2),V.Q(w-y,z-x)
    c = w-m*z
    b,d = -2*a*h-m,a*h*h+k-c
    esigi(a and b*b>4*a*d,"dominio indipendente")
    return dict(curve=tuple(map(str,(a,h,k,m,c))),somma=str(-b/a),prodotto=str(d/a))


def secondo(g, domanda):
    E.arresto(g,128)
    if not g["eos"]:
        return None,None,"limite"
    try:
        testo,sol = V.ingresso(g["testo"],domanda)
    except (ValueError,ZeroDivisionError) as err:
        return None,None,str(err)
    esigi(sol==indipendente(V.estrai(g["testo"])),"valore implicato")
    return testo,sol,None


def visibile(r,x,idx):
    nome = "png/"+r["png"]+".png"
    j,n = x["inizio"],x["token_visivi"]
    w,h = r["dimensioni"]
    t = x["ids"]
    ids = t[:j-1]+t[j+n+1:]
    esigi(nome==x["immagine"] and x["sha256"]==idx["file"][nome] and x["dimensioni"]==[w,h] and
          n==w*h//1024 and t[j-1:j+n+1]==[PR.VISION_START_ID]+[PR.IMAGE_PAD_ID]*n+[PR.VISION_END_ID]
          and not set(ids)&{151652,151653,151655} and ids[-2:]==[151665,151666],"blocco C3")
    return dict(immagine=nome,sha256=x["sha256"],forma=[w,h],pixel=x["pixel"],prompt=ids)


def popolazione(pre,fin,mv):
    nomi = ["finale-"+t+".jsonl" for t in C.TIPI]
    idx = L.D.verifica(pre,33485,"finale.jsonl","chiavi/finale.jsonl",*nomi)
    d = pre/"33485"
    tab = [v for n in nomi for v in leggi(d/n)]
    vis,oro = zip(*V.pannello(tab))
    rows = mappa(leggi(d/"finale.jsonl"))
    keys = mappa(leggi(d/"chiavi/finale.jsonl"))
    esigi(mappa(vis)=={i:{k:v for k,v in x.items() if k not in ("bianco","irrilevante")} for i,x in rows.items()}
          and mappa(oro)==keys,"chiavi")
    ids = sorted(i for i,x in rows.items() if "integrata" in x["casi"])
    bianchi = sorted(i for i,x in rows.items() if "coerente" in x["casi"])
    insieme(ids,64,ID)
    insieme(bianchi,16,L.ID_TESTO)
    spec = {v["png"]:v["specifica"] for v in tab}
    pref = leggi_json(fin/"33521/prefissi.json")
    old = leggi_json(mv/"33618/ingressi.json")
    fam = [p for p in leggi_json(mv/"33618/famiglie.json") if set(p["ids"])&set(ids)]
    esigi(sorted(i for p in fam for i in p["ids"])==ids and
          Counter((p["tipo"],p["testo"]) for p in fam)=={(t,b):4 if b else 12 for t in C.TIPI for b in (True,False)}
          and [min(i for i in bianchi if keys[i]["tipo"]==t) for t in sorted(C.TIPI)]==SENT,"strati")
    lib,ref = {},{}
    for p in fam:
        a,b = p["ids"]
        punti = []
        for m,i in enumerate((a,b)):
            r,k = rows[i],keys[i]
            q = r["casi"]
            x = lib[i] = dict(visibile(r,pref[i]["integrata"],idx),domanda=q["integrata"])
            lettura = dict(visibile(r,pref[i]["estrazione"],idx),domanda=q["estrazione"])
            esigi(lettura==old[i]["estrazione"] and lettura["pixel"]==x["pixel"] and
                  q["estrazione"]==V.LETTURA and q["estratta"]["domanda"]==x["domanda"],"lettura")
            op = k["operazione"]
            g = V.G.da_specifica(spec[r["png"]])
            sol = indipendente(V.estrai(k["fatti"]))
            esigi(k["famiglia"]==p["famiglia"] and k["membro"]==m and p["testo"]==(i in bianchi) and
                  k["tipo"]==p["tipo"] and op==C.TIPI[p["tipo"]] and V.G.domanda(g,op)==x["domanda"]
                  and sol==V.risolvi(g) and k["gold"]==sol[op],"membro")
            punti.append({g.lettera(n):xy for n,xy in g.punti().items()})
            ref[i] = dict(k,specifica=spec[r["png"]])
        u,v = lib[a],lib[b]
        esigi(keys[a]["gold"]!=keys[b]["gold"] and all(u[n]!=v[n] for n in ("sha256","pixel","immagine"))
              and all(u[n]==v[n] for n in ("domanda","prompt","forma")) and punti[0].keys()==punti[1].keys()
              and [l for l in punti[0] if punti[0][l]!=punti[1][l]]==[p["lettera"]],"punto mobile")
    return ids, bianchi, fam, lib, ref, rows, pref, old


def piano(pre,fin,mv,sv,ledger):
    pesi,libere = origini(mv,ledger)
    L.storico(fin,"33521","prefissi.json")
    ids,sub,fam,lib,ref,rows,pref,old = popolazione(pre,fin,mv)
    logiche,soluzioni = [],{}
    for c in CELLE:
        for i in ids:
            r = libere[c][i,"estrazione"]
            x,k = lib[i],ref[i]
            esigi(r["limite"]==128 and r["prompt"]==old[i]["estrazione"]["prompt"] and
                  all(r[n]==x[n] for n in ("immagine","sha256","forma")) and
                  all(r[n]==k[n] for n in ("membro","famiglia")) and r["g"]["token_prompt"]==len(r["prompt"]),
                  "estrazione")
            testo,sol,errore = secondo(r["g"],x["domanda"])
            soluzioni[c+i] = sol
            logiche.append(dict(cella=c,id=i,integrata=i,sonda=i in sub,lettura=C.impronta(r),
                                png=rows[i]["png"],testo=testo,astensione=errore,
                                fisica=C.impronta([i,x["sha256"],testo,REGOLE]) if testo else None))
    # Solo ora è ammesso il confronto con le soluzioni pure storiche.
    puro,zero = storico(fin,sv)
    for i in ids:
        r = puro[i]
        a,y,g = r["richiesta"],r["ingresso"],r["g"]
        E.arresto(g,3072)
        esigi(r["job"]=="33522" and a["png"]==rows[i]["png"] and g["prompt_ids"]==y["ids"] and not g["prodotti"]
              and y==dict(pref[i][PURO],prompt=rows[i]["casi"][PURO],**F.TEMPLATE,modello=PURO,
                          decoder_sha=F.DECODER,limite=3072) and F.riuso(a,y,r),"puro")
        if i in sub:
            z = zero[i]
            esigi(z["prompt"]==y["ids"] and z["compito"]==PURO and z["g"]["token_ids"]==g["token_ids"],"33588")
            E.arresto(z["g"],3072)
    for r in logiche:
        r["candidato"] = r["testo"]==puro[r["id"]]["ingresso"]["prompt"]
    esigi([(r["cella"],r["id"],r["astensione"]) for r in logiche if not r["testo"]]==
          [("rc","1f40840b2013422803dce4c2","lettere ripetute")] and
          all(r["candidato"] for r in logiche if r["id"] in SENT),"astensione o sentinelle")
    nuovi = Counter(r["fisica"] for r in logiche if r["testo"] and not r["candidato"])
    esigi(len(nuovi)==19 and len({r["fisica"] for r in logiche if r["testo"]})==78 and
          {r["id"] for r in logiche if nuovi[r["fisica"]]>1}=={"388a5e6bc2f9ae2f41901143"},"deduplicazione")
    for c,atteso in zip(CELLE,[(56,59,29),(51,57,26)]):
        ok = {i for i in ids if (soluzioni[c+i] or {}).get(ref[i]["operazione"])==ref[i]["gold"]}
        conti = (sum(r["candidato"] for r in logiche if r["cella"]==c),len(ok),sum(set(p["ids"])<=ok for p in fam))
        esigi(conti==atteso,str(conti))
    firma = C.impronta([REGOLE,pesi,lib,logiche,ref,fam,soluzioni,ID,L.ID_TESTO,FINE,L.INDICI])
    return dict(firma=firma,pesi=pesi,libere=lib,indice=logiche,chiavi=ref,famiglie=fam,
                simbolico=soluzioni,regole=REGOLE),libere,puro

def verifica_file(c,ck,stato=False):
    """Sola lettura della destinazione fissata. Nessun puntatore di ripresa."""
    import torch

    d = Path(ck["percorso"])
    run = destinazione(c)
    ident = d/"identita.json"
    esigi(d==run/"checkpoint/passo-008192" and ident.resolve()==ident and P.file_entry(ident)==ck["identita"],
          "identità "+c)
    identita = leggi_json(ident)
    esigi(identita["file"]==ck["file"] and
          all((run/n).resolve()==run/n and P.sha256_file(run/n)==h for n,h in ck["file"].items()),"file "+c)
    if stato:
        r,cfg,digest = S.T.carica_ricetta(S.file_ricetta(c))
        rep = leggi_json(ROOT/"33618"/c/"verifica-33618.json")
        esigi(leggi_json(run/"config.json")==cfg and leggi_json(run/"ricetta.json")==r and digest==ck["ricetta"]
              and leggi_json(d/"vl_config.json")==dict(rep["inizializzazione"]["vl_config"],scala_lettori="rms")
              and identita["scala_lettori"]=={str(n):"rms" for n in A.memoria.SITI},"configurazione")
        U.verifica_stato(torch.load(d/"stato.pt",map_location="cpu",weights_only=True,mmap=True),
                         8192,identita["gruppi"],cfg)
        w = Z.load_file(str(d/S.PESI_FILE))
        esigi(len(w)==26 and U.B.finiti(w) and all(t.dtype==torch.float32 for t in w.values()) and
              C.impronta({n:L.G.tensore(t) for n,t in w.items()})==ck["adapter"] and
              {n:float(t) for n,t in w.items() if n.endswith(".alpha")}==ck["gate"],"adapter")
