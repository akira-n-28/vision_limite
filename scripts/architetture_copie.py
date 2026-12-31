"""Controlli del ciclo comune sulle sole copie, mai avviabili fuori dalla catena."""
from collections import Counter
from contextlib import contextmanager, nullcontext
import json
import os
import time

import torch

import architetture_job as J
import architetture_sonde as S
import calibrazione_trainer as C
from architetture_job import (A, B, COD, I, L, Pos, ST, T, P, esigi, leggi,
                              leggi_json, ricetta)
from limite_vl.master import taglia
from limite_vl.recupero_c3 import impronta


def casi():
    # Nome, variante, primo tratto, natura, aggiornamenti fisici.
    for v in A.VIE:
        f = "A" if v in A.PRECOCI else v[-1]
        yield v,v,f,"prefisso",dict(A=20,B=4,C=2)[f]
    yield "perturbazione","Mxyg","A","perturbazione",0
    for f in "BC":
        v = "Mxyg-"+f
        yield "senza-"+f,v,f,"senza",1
        yield "replica-"+f,v,f,"replica",1
        yield "ripresa-"+f,"M0",f,"ripresa",1
    yield "chiusa","M0","B","chiusa",1
    for v in COD["stress"]:
        for f in "ABC":
            yield "carico-"+v+"-"+f,v,f,"carico",2


def programma_ammesso():
    return list(casi())


def confronta_a1(rec,atteso):
    esclusi = {"ora","secondi","secondi_ottimizzatore","secondi_dati","memoria",
               "memoria_picco_byte","memoria_riservata_picco_byte","tempi"}
    def valori(x):
        return {k:v for k,v in x.items() if k not in esclusi}
    x = valori(json.loads(json.dumps(rec,allow_nan=False)))
    ST.confronto(valori(atteso),x,"A1 34007")
    esigi(x["loss"]==2.6280500888824463 and x["lotto"]==x["passo"]==0 and
          {n for n,g in x["gradienti"].items() if g}=={f"readers.{i}.alpha" for i in A.M.SITI} and
          set(x["aggiunte"])==B.aggiunte("Mxy") and
          all(r["passo"]==1 and r["gradiente"]==r["delta"]==0 for r in x["aggiunte"].values()),
          "apertura Mxy")
    return sorted(x)


def conto(out,**kw):
    p = out/"operazioni.jsonl"
    t = Counter()
    if p.exists():
        ST.controlla(p)
        for r in leggi(p):
            t.update(r["spesa"])
    if kw:
        esigi(all(type(n)==int and n>0 and t[k]+n<=COD["limiti"][k] for k,n in kw.items()),"tetto")
        t.update(kw)
        C.appendi(p,dict(caso=os.environ["AI_CASO"],spesa=kw,totale=t,ora=time.time()))
    return dict(t)


def piano(cfg,cartella,indici=None):
    base = "a" if cfg["tratto"]=="A" else "bc"
    via = "memoria" if cfg["via"]=="memoria" else "c3"
    catalogo = leggi_json(cartella/f"{base}-{via}.json")
    if indici is None:
        indici = range(16) if base=="a" else [0,1,256,257]
    dati = [dict(catalogo[str(i)],indice=i) for i in indici]
    pn = C.S.Piano(cfg["seme"],1,8,1,tuple(tuple(r["id"] for r in b["records"]) for b in dati))
    return pn,dati


def comuni(st,n,esclusi,torre):
    s = st.contenuto(n,comuni=torre)
    for k,g in s["gruppi"].items():
        g["nomi"] = [[i for i in ns if i not in esclusi] for ns in g["nomi"]]
        g["stati"] = {i:x for i,x in g["stati"].items() if i not in esclusi}
    s["master"] = {i:x for i,x in s["master"].items() if i not in esclusi}
    lavoro = {i:st.master.lavoro[i] for i in s["master"]}
    return impronta(ST.firma(dict(stato=s,lavoro=lavoro)))


def corrispondenza(rows):
    attese = []
    for g in I.MICRO:
        coppia = [tuple(rows[j]["griglie"][0]) for j in g if rows[j]["png"]]
        attese.extend(sorted(coppia,key=lambda s:s[0]*s[1]))
    esigi(len(attese)==7,"molteplicità")
    return attese


class Controllo(C.Controllo):
    def __init__(self,st,proc,pn,dati,files,device,inizio,fine,modo,run,out):
        self.stato,self.proc,self.pn,self.dati = st,proc,pn,dati
        self.files,self.device,self.start,self.end = files,device,inizio,fine
        self.modo,self.run,self.out = modo,run,out
        self.f,self.v = st.cfg["tratto"],st.cfg["variante"]
        self.gpu = torch.device(device).type=="cuda"
        self.sono_nuovi = B.aggiunte(self.v) if self.v=="Mxyg-"+self.f else set()
        self.disabilitati = self.sono_nuovi if modo=="senza" else set()
        self.raw,self.risultati,self.attivi = {},[],set()
        self.verificati = set()
        self.consistenza = self.v in ("M0","Mxyg-B","Mxyg-C") and modo!="carico" and self.f!="A"

    def prepara(self,step,nomi):
        b = self.dati[step]
        es,rr,micro = I.lotto(self.proc,b["records"],self.files,J.F.contesto() if self.gpu else 131072,
                              b["indice"],viste=b["viste"],atteso=b["atteso"])
        esigi(tuple(x["id"] for x in rr)==tuple(nomi) and [x["firma"] for x in rr]==b["firme"],"lettore")
        self.raw[step] = rr,micro
        return es

    def lotto(self,step,examples):
        micro = self.raw[step][1]
        prep = dict(gruppi={step:I.MICRO},indici={step:step},micro={step:micro})
        return C.dati_lotto(T,prep,step,examples,self.device)

    def salva_al(self,n):
        return self.modo=="prefisso" and f"{self.v}-{self.f}-{n}.riserva" in J.riserve()

    def inizio(self,step):
        self.passo = step+1
        self.ce,self.forme,self.tracce,self.variabili = [],[],{},{}
        self.orologi = L.verifica(self.stato,step)
        self.eventi,self.scarti,self.check = [],{},{}
        self.prova = self.consistenza and (step==self.start or self.v=="Mxyg-"+self.f)
        if self.gpu:
            conto(self.out,passi=1)
        C.appendi(self.run/"tentativi.jsonl",dict(passo=step,lotto=self.dati[step]["indice"]))

    def fase(self,nome):
        if self.gpu:
            torch.cuda.synchronize()
        self.eventi.append((nome,time.perf_counter()))

    @contextmanager
    def numerica(self):
        st = self.stato
        esigi(torch.are_deterministic_algorithms_enabled() and
              not torch.is_deterministic_algorithms_warn_only_enabled(),"determinismo")
        def osserva(layer,args,y):
            self.uscite.append(ST.firma(y.hidden_states))
        self.uscite = []
        hook = st.model.register_forward_hook(osserva) if self.prova else None
        try:
            with Pos.stretta(st.model,forme=self.forme,gia_stretta=True) if self.f=="C" and self.gpu else nullcontext():
                with S.lettori(st.model,self.tracce):
                    yield
            self.fase("fine")
        finally:
            if hook:
                hook.remove()

    def gradienti(self,step):
        st = self.stato
        zero = self.f=="A" and step==0 and st.cfg["via"]=="memoria"
        self.norme,self.prima = st.master.prima(st.gruppi,campiona=True,apertura=zero)
        if self.f=="C" and self.gpu:
            esigi(self.forme==corrispondenza(self.raw[step][0]),"griglie reali, ordine o molteplicità")
        if self.prova:
            grad = {n:p.grad for n,p in st.trainable}
            self.check.update(uscite=self.uscite,gradienti=impronta(ST.firma(grad)),
                comuni=impronta(ST.firma({n:x for n,x in grad.items() if n not in self.sono_nuovi})),
                senza_torre=impronta(ST.firma({n:x for n,x in grad.items() if st.gruppi[n]!="siglip2"})))
        self.attivi.update(n for n,v in self.norme.items() if v>0)
        for n in self.disabilitati:
            st.master.pesi[n].grad = None

    def taglia(self,step):
        st = self.stato
        attivi = [(n,p) for n,p in st.trainable if n not in self.disabilitati]
        norm,self.coefficiente = taglia(attivi,{n:st.gruppi[n] for n,p in attivi},st.cfg["numerica"]["soglie"])
        if self.sono_nuovi:
            self.scarti = dict(norma_nuovi=sum(self.norme[n]**2 for n in self.sono_nuovi)**.5,
                 norma_comuni=sum(x*x for n,x in self.norme.items() if n not in self.sono_nuovi
                                  and st.gruppi[n] in ("adamw","normuon"))**.5)
        return norm

    def prenota(self,step):
        self.fase("inizio_step")

    @contextmanager
    def aggiornamento(self):
        st = self.stato
        aggiunte = B.aggiunte(self.v)
        verifica = (self.modo in ("prefisso","diagnosi") and aggiunte and
                    (self.f=="A" or self.sono_nuovi and self.verificati!=aggiunte))
        mxy = self.v=="Mxy" and self.f=="A" and self.passo<=2
        traccia = None
        if verifica and mxy:
            traccia = self.out/f"polare-{self.passo}"
        elif verifica and self.sono_nuovi:
            traccia = self.out/f"polare-{self.v}-{self.passo}"
        guasto = self.out/f"scarto-{self.v}-{self.f}-{self.passo}"
        st.verifica_politica()
        backend = S.normuon.stato_bf16()
        try:
            with S.numeri(st,self.variabili,COD["riferimenti"],cartella=traccia,guasto=guasto) if verifica else nullcontext():
                yield
                self.fase("fine_step")
            if verifica:
                if self.gpu and mxy:
                    J.PE.verifica_mxy(J.ROOT,self.out,self.passo,traccia)
                for n,x in self.variabili.items():
                    if x["gradiente"]>0 and n not in self.verificati:
                        esigi(x["delta"]>0, "nessun incremento "+n)
                        self.verificati.add(n)
            self.fase("fine_verifica")
        finally:
            esigi(S.normuon.stato_bf16()==backend, "backend dopo NorMuon")
            st.verifica_politica()

    def registra(self,step,rec,cons,steps_log,salva):
        st = self.stato
        n = step+1
        rows,micro = self.raw.pop(step)
        ids = list(self.pn.lotti[step])
        esigi(sum(m["t"] for m in micro)==rec["token_con_label"] and len(self.ce)==len(micro),"token")
        ce = [torch.stack(lista).sum(0).tolist() for lista in self.ce]
        esigi(all(torch.isfinite(torch.tensor(a)).all() for a in ce),"CE per riga")
        var = st.master.variazioni(self.prima)
        esigi(all(torch.isfinite(torch.tensor(a)).all() for a in var.values()),"pesi")
        if self.f=="A" and step==0 and st.cfg["via"]=="memoria":
            esigi(all(r.alpha.item()!=0 for r in st.model.readers.values()) and
                  all(x[1]==0 for k,x in var.items() if not k.endswith(".alpha")),"apertura")
        secondi = Counter()
        for (fase,a),(_,b) in zip(self.eventi,self.eventi[1:]):
            secondi[fase] += b-a
        rec.update(ids=ids,lotto=self.dati[step]["indice"],trattato=[r["firma"] for r in rows],
            micro=micro,ce=ce,orologi=self.orologi,gradienti=self.norme,taglio=self.coefficiente,
            lettori=self.tracce,aggiunte=self.variabili,forme_cuda=self.forme,scarti=self.scarti,
            variazioni=var,memoria=S.D.memoria(),tempi=secondi,
            alpha={k:float(r.alpha.detach()) for k,r in st.model.readers.items()})
        for nome in self.variabili:
            lavoro = st.master.lavoro[nome]
            esigi(torch.equal(lavoro,st.master.pesi[nome].to(lavoro.dtype)), "ricopia "+nome)
        if self.gpu and self.modo=="prefisso" and self.v=="Mxy" and self.f=="A" and n==1:
            P.write_new_json(self.out/"A1.json",rec)
            campi = confronta_a1(rec,J.storico("a1"))
            prova = leggi_json(self.out/"polare-1/verifica.json")
            esigi(not prova["assenti"] and len(prova["siti"])==4 and all(
                t["associata"] and t["storico"] and t["misure"]["riesecuzione"] and
                t["misure"]["replica"] for t in prova["siti"]),"traccia A1")
            parita = dict(campi=campi,a1=COD["a1"],zero=COD["zero"])
            esigi(len(campi)==35 and parita==J.storico("campi"),"35 campi A1")
            P.write_new_json(self.out/"parita.json",parita)
        if self.prova:
            self.check.update(loss=rec["loss"],ce=ce,input=rec["trattato"],coeff=self.coefficiente,
                              pesi=comuni(st,n,set(),False))
            if self.modo=="senza":
                self.check["ereditati"] = comuni(st,n,self.sono_nuovi,False)
            if self.f=="C" and self.v=="M0":
                self.check["chiusa"] = comuni(st,n,set(),True)
            if self.gpu:
                self.check["sonda"] = sonda(st,self.proc,self.run,self.out)
            rec["confronto"] = self.check
        cons.writelines(f"{step}\t{i}\n" for i in ids)
        steps_log.write(json.dumps(rec,allow_nan=False)+"\n")
        for file in (cons,steps_log):
            file.flush()
            os.fsync(file.fileno())
        esigi((self.run/"consumati.tsv").read_text()==ST.prefisso(self.pn,st.cfg["fase"],n,2),"prefisso")
        if salva:
            t = time.perf_counter()
            file = self.run.parents[1]/f"{self.v}-{self.f}-{n}.riserva"
            esigi(file.stat().st_blocks*512>=J.riserve()[file.name],"blocchi")
            digest = st.salva(self.run,n,self.pn,dict(passi=P.sha256_file(self.run/"passi.jsonl")),riserva=file)
            C.appendi(self.out/"salvataggi.jsonl",dict(variante=self.v,tratto=self.f,passo=n,
                      digest=digest,secondi=time.perf_counter()-t))
        self.risultati.append(rec)
        print(self.run.name,n,rec["lotto"],rec["secondi"],rec["memoria"],flush=True)

def sonda(st,proc,run,out,*,zero=False,perturba=False):
    cartella = J.SELEZIONE
    righe = leggi_json(cartella/"a-c3.json")["0"]["records"][:2]
    files = {r["png"]:(cartella/r["png"]).read_bytes() for r in righe}
    def budget(**kw):
        conto(out,**kw)
    args = st.model,proc,righe,files,"cuda",budget
    torch.cuda.synchronize()
    start = time.perf_counter()
    risultato = S.perturba(*args) if perturba else S.sonde(*args,zero=zero)
    torch.cuda.synchronize()
    C.appendi(out/"sonde.jsonl",dict(caso=os.environ["AI_CASO"],tratto=st.cfg["tratto"],zero=zero,
              perturbazione=perturba,secondi=time.perf_counter()-start))
    return risultato


def controlla(st,n):
    sig = st.confine(n)
    return dict(pesi=impronta(sig["pesi"]),stato=impronta(sig["stato"]),alias=impronta(sig["alias"]))


def carica(cpu,root,out,v,f,n):
    t = time.perf_counter()
    r,c,_ = T.carica_ricetta(cpu/f"copia-{v}-{f}.json")
    run = ricetta.percorsi(r)["destinazione"]
    pn,_ = piano(c,J.SELEZIONE)
    d = ST.destinazione(run,n)
    ident, = [x for x in leggi(out/"salvataggi.jsonl") if (x["variante"],x["tratto"],x["passo"])==(v,f,n)]
    model,proc,_ = J.modello(c,"cuda")
    st = ST.Stato(T,model,c,"cuda")
    avvio = time.perf_counter()-t
    st.carica(d,ident["digest"],pn,storico=True,atteso=n)
    C.appendi(out/"riprese.jsonl",dict(**ident,rilettura=time.perf_counter()-t,apertura=avvio,
              pid=os.getpid(),caso=os.environ["AI_CASO"]))
    return st,proc,pn,ST.prefisso(pn,c["fase"],n,2)


def esegui(path,caricata,job):
    torch.use_deterministic_algorithms(True,warn_only=False)
    t0 = time.perf_counter()
    links,risorse,_ = J.guardia()
    esigi(len(links)==1 and job==os.environ["SLURM_JOB_ID"],"fase GPU")
    cpu = J.ROOT/next(iter(links))
    root,out = J.BASE/cpu.name,J.ROOT/job
    sel = J.SELEZIONE
    caso = os.environ["AI_CASO"]
    programma = programma_ammesso()
    completati = [x[0] for x in programma if (out/(x[0]+".json")).exists()]
    nome,v,f,modo,numero = programma[len(completati)]
    r,c,h = caricata
    esigi(leggi_json(out/"preventivo.json")["ok"] and P.sha256_file(out/"programma.json")==COD["programma"],
          "prove preventive")
    esigi(nome==caso and r["cpu"]==cpu.name and path==cpu/f"copia-{v}-{f}.json"
          and h==leggi_json(cpu/"indice.json")["files"][path.name]["sha256"]
          and J.J.J.prodotti(sel)==leggi_json(J.ORIGINE/"selezione.json")["files"],"caso non ammesso")
    marca = root/("avvio-"+nome)
    with marca.open("x") as stream:
        stream.write(str(os.getpid()))
    inizio = conto(out).get("passi",0)
    report = dict(caso=nome,modo=modo,variante=v,pid=os.getpid(),fasi={})
    if modo in ("replica","chiusa"):
        n = 2 if modo=="chiusa" else A.LIMITI[f]-1
        st,proc,pn,pref = carica(cpu,root,out,v,f,n)
    elif f!="A":
        g = r["genitore"]
        st,proc,pn,pref = carica(cpu,root,out,g["variante"],g["fase"],g["passo"])
    else:
        model,proc,_ = J.modello(c,"cuda")
        st = ST.Stato(T,model,c,"cuda")
        if modo in ("prefisso","perturbazione"):
            report["zero"] = sonda(st,proc,root/"copie"/r["nome"],out,zero=True,perturba=modo=="perturbazione")
            if modo=="perturbazione":
                P.write_new_json(out/(nome+".json"),report)
                return 0
            P.write_new_json(out/(nome+"-zero.json"),report["zero"])
            if v=="Mxy":
                ST.confronto(J.storico("zero"),report["zero"],"passo zero Mxy 34007")
            if v in ("Mxy","Mg","Mxyg"):
                ST.confronto(leggi_json(out/"M0.json")["zero"],report["zero"],"passo zero "+v)
    report["apertura"] = time.perf_counter()-t0
    stress = leggi_json(sel/"stress.json")
    for tratto in (list(A.FASI)[list(A.FASI).index(f):] if modo=="prefisso" else [f]):
        r,c,h = T.carica_ricetta(cpu/f"copia-{v}-{tratto}.json")
        esigi(c["dati"]==leggi_json(cpu/"indice.json")["stats"]["piano"],"piano CPU")
        t = time.perf_counter()
        if st.cfg!=c:
            st = B.passa(st,c,"cuda",pn,pref)
        via = "memoria" if r["via"]=="memoria" else "c3"
        idx = None
        if modo=="carico":
            idx = ([0,1] if tratto=="C" else [])+stress[via+tratto]
        pn,dati = piano(c,sel,idx)
        start = 2 if tratto=="C" or modo=="chiusa" else 0
        if modo=="replica":
            start = A.LIMITI[tratto]-1
        fine = A.LIMITI[tratto] if modo=="prefisso" else start+numero
        run = ricetta.percorsi(r)["destinazione"] if modo=="prefisso" else root/"copie"/nome
        esigi(run.parent==root/"copie" and not os.path.lexists(run),"destinazione isolata")
        files = {p.name:p.read_bytes() for p in sel.iterdir() if len(p.name)==64}
        info = report["fasi"][tratto] = dict(start=start,fine=fine,ricetta=h,indici=[b["indice"] for b in dati],
                      identita=pn.identita(),stato_iniziale=controlla(st,start))
        with ricetta.esclusiva(run,job):
            ricetta.registra_destinazione(run,r,c,pn)
            (run/"consumati.tsv").write_text(ST.prefisso(pn,c["fase"],start,2))
            ctl = Controllo(st,proc,pn,dati,files,"cuda",start,fine,modo,run,out)
            info["preparazione"] = time.perf_counter()-t
            T.addestra(st.model,proc,[dict(scena=i) for i in pn.flusso()],{},c,run,"cuda",piano=pn,tecnico=ctl)
            pref = (run/"consumati.tsv").read_text()
            info.update(fine_stato=controlla(st,fine),durata=time.perf_counter()-t,
                        prefisso=P.sha256_text(pref),passi=P.sha256_file(run/"passi.jsonl"))
            righe = ctl.risultati
            esigi(len(righe)==fine-start and pref==ST.prefisso(pn,c["fase"],fine,2),"cursore")
            if modo=="prefisso" and tratto=="A" and st.model.sites:
                richiesti = st.model.adapter_parameter_names()
                info["primo_gradiente"] = {k:next((x["passo"]+1 for x in righe if
                    x["gradienti"].get(k,0)>0),None) for k in sorted(richiesti)}
                esigi(richiesti<=ctl.attivi,"inattivi "+str(richiesti-ctl.attivi))
            if modo=="prefisso" and (tratto=="A" or ctl.sono_nuovi) and st.model.sites:
                esigi(ctl.verificati==B.aggiunte(v), "aggiunta senza verifica attiva")
                info["attivazione"] = {}
                for k in sorted(ctl.verificati):
                    prima = next(x for x in righe if x["aggiunte"].get(k,{}).get("gradiente",0)>0)
                    esigi(prima["variazioni"][k][3]>0, "nessuna variazione al cast "+k)
                    info["attivazione"][k] = dict(passo=prima["passo"]+1, locale=prima["aggiunte"][k]["passo"])
                for sito,t in st.model.readers.items():
                    valori = [a for x in righe for a in x["lettori"][sito]]
                    esigi(any(a["scrittura"]>0 for a in valori) and
                          (t.u is None or any(a["cast"]>0 for a in valori)) and
                          (t.w is None or any(a["scarto"]>0 for a in valori)), "lettore inattivo "+sito)
            confronti(root,modo,v,tratto,righe)
            P.write_new_json(out/(nome+"-"+tratto+"-passi.json"),righe)
            del ctl
    report["secondi"] = time.perf_counter()-t0
    esigi(conto(out)["passi"]-inizio==numero,"consuntivo singolo")
    P.write_new_json(out/(nome+".json"),report)
    return 0


def confronti(root,modo,v,f,righe):
    if f=="A" or modo=="carico":
        return
    def riferimento(var,i):
        return leggi(root/"copie"/f"copia-{var}-{f}"/"passi.jsonl")[i]["confronto"]
    if modo in ("ripresa","replica"):
        ref = riferimento(v,int(modo=="replica"))
        ST.confronto(ref,righe[0]["confronto"],"ripresa "+v+f)
    if modo=="chiusa" or v=="Mxyg-"+f and modo in ("prefisso","senza"):
        r = (leggi(root/"copie/copia-M0-C/passi.jsonl")[0]["confronto"] if modo=="chiusa"
             else riferimento("M0",0))
        x = righe[0]["confronto"]
        for k in ("input","uscite","ce","loss"):
            ST.confronto(r[k],x[k],k)
        if modo=="chiusa":
            ST.confronto(r["senza_torre"],x["gradienti"],"gradienti comuni torre")
            ST.confronto(r["chiusa"],x["pesi"],"aggiornamento comune torre")
        else:
            ST.confronto(r["gradienti"],x["comuni"],"gradienti comuni innesto")
            if modo=="senza":
                ST.confronto(r["pesi"],x["ereditati"],"aggiornamento senza aggiunte")
                ST.confronto(r["sonda"]["pertinente"]["cache"],x["sonda"]["pertinente"]["cache"],"logit comuni")
        if modo!="prefisso":
            for k,y in x["coeff"].items():
                ST.confronto(r["coeff"][k],y,"taglio "+k)
