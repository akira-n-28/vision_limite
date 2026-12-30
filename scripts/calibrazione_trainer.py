"""Controlli della fase tecnica, chiamati dal ciclo ordinario di addestra."""
from collections import Counter
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

import calibrazione_ingresso as I
import calibrazione_sonde as D
from calibrazione_ingresso import P, S, K, esigi, leggi_json, leggi
from limite_vl import caricamento, ricetta, stato_tecnico as ST, train_utils as U
from limite_vl import registri_tecnici as R

ROOT = I.O.ROOT.parent/S.NUOVA
LIMITI = dict(aggiornamenti=240, decode=1024, backward=48, interpolazione=384)
GIB = 1 << 30


def dimensione(root,limite=210):
    totale = 0
    for p in root.rglob("*"):
        esigi(p.resolve()==p and (p.is_dir() or p.stat().st_nlink==1), "alias "+str(p))
        totale += max(p.stat().st_size, p.stat().st_blocks*512)
    esigi(totale < limite*GIB, "spazio incrementale")
    return totale


def guardia(path, r, dest, job):
    if r.get("autorizzazione")==S.REPLAY:
        from replay_job import autorizza
        return autorizza(path,r,dest,job)
    if r.get("autorizzazione")==S.SCIENZA:
        from continuazioni_job import autorizza
        return autorizza(path,r,dest,job)
    from calibrazione_job import controlla_job
    esigi("vincoli" in r and S.valida(r)==r,"ricetta storica in sola lettura")
    controlla_job(r)
    esigi(job == os.environ["SLURM_JOB_ID"] and dest == dest.resolve() == ROOT/r["nome"] and
          path == path.resolve() == ROOT/(r["nome"]+".json"), "destinazione o job")
    ST.controlla(path)
    for f in (ricetta.file_esclusiva(dest), dest):
        esigi(not f.is_symlink(), "alias")
    dimensione(ROOT)


def appendi(path, row):
    with path.open("a") as out:
        out.write(json.dumps(row, allow_nan=False)+"\n")
        out.flush()
        os.fsync(out.fileno())


def prenota(tipo, n, **info):
    path = ROOT/"operazioni.jsonl"
    conto = Counter()
    if path.exists():
        ST.controlla(path)
        for x in leggi(path):
            conto[x["tipo"]] += x["n"]
    esigi(0 < n and conto[tipo]+n <= LIMITI[tipo], "limite "+tipo)
    appendi(path, dict(tipo=tipo, n=n, job=os.environ["SLURM_JOB_ID"], **info))


def dati_lotto(T, prep, step, es, device):
    gruppi = prep["gruppi"][step]
    attesi = prep["micro"][prep.get("indici",S.LOTTI)[step]]
    lotti, token = [], []
    for g, ref in zip(gruppi, attesi, strict=True):
        esempi = [es[i] for i in g]
        b = T.collate(esempi)
        K.controlla_lotto(b, esempi)
        esigi(any(e.patches and (e.labels[1:] != -100).any() for e in esempi), "coppia")
        lotti.append(D.tensori(b, device))
        token.append(U.token_supervisionati(lotti[-1]["labels"]))
        esigi(token[-1] == ref["t"] > 0, "denominatore")
    esigi(U.pesi_accumulo(token) == [m["peso"] for m in attesi], "peso")
    return gruppi, lotti, token


def coppia(prep, proc):
    # Le sonde storiche usano sempre la prima microcoppia alla dose zero.
    es = I.esempi(proc, prep, 0, prep["piano"].lotti[0], sonda=True)
    return [es[j] for j in prep["gruppi"][0][0]]


def controlla_registri(run, pn, fase, passo, bivio=4):
    f = run/"passi.jsonl"
    ST.controlla(f)
    r = leggi(f)
    esigi([x["passo"] for x in r] == list(range(bivio if fase=="R2" else 0, passo)) and
          all(x["ids"] == list(pn.lotti[x["passo"]]) for x in r), "passi")
    esigi((run/"consumati.tsv").read_text()==ST.prefisso(pn, fase, passo, bivio), "consumati")


class Discordanza(ValueError):
    """Solo differenze numeriche con le stesse condizioni di confronto."""


class ScartoGradienti(Discordanza):
    """Esito negativo esplicito, non autorizza ulteriori aggiornamenti."""


def parita(riferimento, prova, fase, via=None):
    # Una discordanza dei gradienti ferma la cella. Restano ammissibili
    # solo la diagnosi sul checkpoint e le altre prove indipendenti.
    if "tagli" in riferimento:
        esigi(riferimento.keys()==prova.keys(),"confronto incompleto")
        diff = [k for k in riferimento if riferimento[k]!=prova[k]]
        if diff:
            if diff[0]=="gradienti" and not any(k in diff for k in ("loss","micro","prima","ingressi","lr")):
                raise ScartoGradienti(diff)
            raise Discordanza(diff)
    elif fase=="R2" and via in S.BIVI:
        a,b = riferimento,prova
        esigi(a.keys()==b.keys(), "confronto incompleto")
        for nome in ("prima","ingressi","ids","lr"):
            ST.confronto(a[nome],b[nome],nome)
        for x,y in zip(a["micro"],b["micro"],strict=True):
            esigi(dict(x,loss=None)==dict(y,loss=None),"ordine o pesi")
        g,h = a["gradienti"],b["gradienti"]
        esigi(list(g)==list(h) and all(bool(g[k])==bool(h[k]) for k in g),"ordine o assenza gradienti")
        perdite = [k for k in ("loss","micro") if a[k]!=b[k]]
        if perdite:
            raise Discordanza(perdite)
        diff = [k for k in g if g[k]!=h[k]]
        if diff:
            raise ScartoGradienti(diff)
        campi = [k for k in ("norma","coefficiente","variazioni","dopo","inferenza") if a[k]!=b[k]]
        if campi:
            raise Discordanza(campi)
    elif fase == "R2" or via=="memoria":
        for nome in ("prima","ingressi","ids","loss","micro","lr"):
            ST.confronto(riferimento[nome], prova[nome], nome)
        a,b = riferimento["gradienti"], prova["gradienti"]
        esigi(list(a)==list(b), "ordine gradienti")
        diff = [n for n in a if a[n]!=b[n]]
        moduli = ("vision.",) if via!="memoria" else ("projector.","readers.")
        if via=="memoria" and fase!="R0":
            moduli += ("language_model.",)
        if via=="memoria" and fase=="R2":
            moduli += ("vision.",)
        if diff and all(n.startswith(moduli) and a[n] and b[n] for n in diff):
            raise ScartoGradienti(diff)
    ST.confronto(riferimento, prova, "passo successivo")


def verifica_arresto(run, pn, fase, via, passo, job):
    """Il solo codice di uscita non basta. Ripeti il confronto dai due prodotti."""
    f = run/"parita-negativa.json"
    ST.controlla(f)
    x = leggi_json(f)
    report = x["report"]
    rif = run/"riferimento.json"
    prova = run/("ripresa-"+report["tentativo"]+".json")
    ck, h = ST.ultimo(run)
    for path in (rif, prova, ck/"continuazione.json", run/"consumati.tsv", run/"tentativo.json"):
        ST.controlla(path)
    m = leggi_json(ck/"continuazione.json")
    a,b = leggi_json(rif),leggi_json(prova)
    controlla_registri(run,pn,fase,passo)
    esigi(x["esito"]=="discordanza" and x["passo"]==passo+1
          and report["job"]==job and report["inizio"]==passo and report["nome"]==run.name
          and leggi_json(run/"tentativo.json")["id"]==report["tentativo"]
          and ck==ST.destinazione(run,passo) and h==report["origine"]==P.sha256_file(ck/"continuazione.json")
          and m["prefisso"]==P.sha256_file(run/"consumati.tsv")
          and m["extra"]["passi"]==P.sha256_file(run/"passi.jsonl")
          and x["riferimento"]==P.sha256_file(rif) and report["ripresa"]==P.file_entry(prova)
          and x["prova"]==b and a["prima"]==m["firma"] and a["ids"]==list(pn.lotti[passo]),
          "origine o registri arresto")
    for d in (a,b):
        esigi(all(d.get(k) for k in ("prima","ingressi","gradienti","micro","lr","dopo","inferenza","variazioni"))
              and "coefficiente" in d and "norma" in d
              and set(d["gradienti"])==set(d["prima"]["stato"]["master"])
              and d["dopo"]["stato"]["passo"]==passo+1, "confronto incompleto")
        json.dumps(d,allow_nan=False)
    try:
        parita(a,b,fase,via)
    except Discordanza as err:
        esigi(x["causa"]==type(err).__name__ and err.args[0]==x["diversi"],"causa discordante")
        return
    raise ValueError("arresto senza divergenza")


class Controllo:
    def __init__(self, T, prep, stato, proc, device, start, limite, es, report):
        self.T, self.prep, self.stato, self.proc = T, prep, stato, proc
        self.device, self.start, self.es, self.report = device, start, es, report
        self.pn = prep["piano"]
        self.run = prep["percorsi"]["destinazione"]
        self.fase = stato.cfg["fase"]
        self.metà = stato.cfg["salvataggi"][0]
        self.verifica = False  # Anche la diagnosi senza step collaziona un lotto.
        self.replica = limite == self.metà and start < limite
        self.end = limite + int(self.replica)
        self.rif = self.run/"riferimento.json"
        self.gpu = torch.device(device).type=="cuda"
        self.confronto = self.versione2 = False

    def budget(self, tipo, n, **kw):
        if self.gpu:
            prenota(tipo, n, cella=self.run.name, **kw)

    def numerica(self):
        cfg = self.stato.cfg
        if "numerica" not in cfg:
            return nullcontext()
        import backward_lotto as L
        import r2_posizioni
        p = cfg["numerica"]
        esigi(os.getenv("CUBLAS_WORKSPACE_CONFIG")==p["CUBLAS_WORKSPACE_CONFIG"]
              and not torch.are_deterministic_algorithms_enabled()
              and not torch.is_deterministic_algorithms_warn_only_enabled(),"ambiente numerico")
        if p["modo"]=="stretta":
            return L.stretta()
        esigi(p["modo"]==S.MODO and cfg["fase"]=="R2" and self.start>=S.calendario(cfg)["bivio"],"politica tecnica")
        return r2_posizioni.stretta(self.stato.model,forme=self.forme if self.versione2 and self.gpu else None)

    def prepara(self, step, nomi):
        return I.esempi(self.proc, self.prep, step, nomi)

    def salva_al(self, passo):
        return passo in self.stato.cfg["salvataggi"]

    def inizio(self, step):
        self.ce,self.forme = [],[]
        self.versione2 = "soglie" in self.stato.cfg.get("numerica",{})
        self.confronto = self.versione2 and step==(S.calendario(self.stato.cfg)["bivio"] if self.fase=="R2" else 0)
        self.verifica = step == self.metà
        if self.verifica:
            self.prova = dict(prima=self.stato.confine(step))
            if not self.replica:
                ST.controlla(self.rif)
                ST.confronto(leggi_json(self.rif)["prima"], self.prova["prima"], "prima")
        if step == 12:
            D.memoria()
            self.finestra = time.perf_counter()
        if self.gpu:
            self.eventi = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            self.eventi[0].record()
        self.t0 = time.perf_counter()

    def lotto(self, step, examples):
        gruppi, b, t = dati_lotto(self.T, self.prep, step, examples, self.device)
        if self.confronto or (not self.versione2 and step==4 and self.fase=="R2"):
            self.report["quinto"] = dict(ingressi=ST.firma(b))
        if self.verifica:
            self.prova.update(ingressi=ST.firma(b))
        return gruppi, b, t

    def gradienti(self, step):
        self.norme, self.prima = self.stato.master.prima(self.stato.gruppi,campiona=getattr(self,'misura',True))
        if self.confronto or (not self.versione2 and step==4 and self.fase=="R2"):
            self.report["quinto"]["gradienti"] = ST.firma({n:p.grad for n,p in self.stato.trainable})
        if self.verifica:
            self.prova["gradienti"] = ST.firma({n:p.grad for n,p in self.stato.trainable})

    def per_riga(self,fn):
        from functools import partial
        esigi(fn is U.chunked_ce,"loss")
        self.ce.append([])
        return partial(fn,per_riga=self.ce[-1])

    def taglia(self,step):
        from limite_vl.master import taglia
        st = self.stato
        if self.gpu:
            torch.cuda.synchronize()
        t = time.perf_counter()
        norm,self.coefficiente = taglia(st.trainable,st.gruppi,st.cfg["numerica"]["soglie"])
        if self.gpu:
            torch.cuda.synchronize()
        self.costo_taglio = time.perf_counter()-t
        if self.confronto or self.verifica:
            x = ST.firma({n:p.grad for n,p in st.trainable})
            if self.confronto:
                self.report["quinto"]["tagli"] = x
            if self.verifica:
                self.prova["tagli"] = x
        return norm

    def prenota(self, step):
        self.budget("aggiornamenti", 1, passo=step+1, replica=self.replica and self.verifica)

    def inferenza(self):
        t = time.perf_counter()
        if "numerica" in self.stato.cfg:
            y = D.rileggi(self.T,self.stato.model,self.stato.cfg,self.es,self.device,self.budget)
        else:
            y = D.imposti(self.stato.model, self.es, self.device, self.budget)
        self.report.setdefault("secondi_inferenza", []).append(time.perf_counter()-t)
        return y

    def registra(self, step, rec, cons, steps_log, salva):
        st = self.stato
        ids = self.pn.lotti[step]
        scientifico = st.cfg.get("numerica",{}).get("scientifico",False)
        campiona = not scientifico or self.misura
        var = st.master.variazioni(self.prima) if campiona else {}
        gruppi = {}
        for k in st.nomi:
            nomi = sum(st.nomi[k], [])
            gruppi[k] = dict(lr=rec["lr_tensori"][nomi[0]], norma=sum(self.norme.get(n,0)**2 for n in nomi)**.5,
                             assenti=[n for n in nomi if n not in self.norme],
                             nulli=[n for n in nomi if self.norme.get(n)==0],
                             invisibili=[n for n in nomi if campiona and var[n][1] and not var[n][3]],
                             campione=sum(min(2048,st.inv[n]["elementi"]) for n in nomi),
                             persi=sum(var[n][4] for n in nomi) if campiona else None,
                             visibili=sum(var[n][5] for n in nomi) if campiona else None,
                             norme=[sum(var[n][i]**2 for n in nomi)**.5 for i in range(4)] if campiona else None)
        rec.update(ids=ids, tentativo=self.report.get("tentativo",rec["tentativo"]),
                   lotto=self.prep.get("indici",S.LOTTI)[step], gruppi=gruppi, variazioni=var, gradienti=self.norme,
                   coefficiente=self.coefficiente,tagliato=rec["norma_gradiente"]>1)
        if self.confronto or (not self.versione2 and step==4 and self.fase=="R2"):
            self.report["quinto"].update(dopo=st.confine(step+1),loss=rec["loss"],micro=rec["microbatch"],
                                          coefficiente=self.coefficiente,gruppi=gruppi)
        if self.versione2:
            if self.gpu and self.fase=="R2":
                attese = [tuple(g) for n in ids for g in self.prep["stats"][n]["griglie"]]
                esigi(Counter(self.forme)==Counter(attese),"forme CUDA attive")
                rec["forme_cuda"] = self.forme
            dettagli = []
            for part,loss in zip(rec["microbatch"],self.ce,strict=True):
                for i,x in zip(part["posizioni"],torch.stack(loss).sum(0).tolist(),strict=True):
                    r = self.prep["stats"][ids[i]]
                    dettagli.append(dict(id=ids[i],compito=r["compito"],token=r["utili"],somma_ce=x))
            esigi(abs(sum(x["somma_ce"] for x in dettagli)/rec["token_supervisionati"]-rec["loss"])
                  <= 1e-5*(1+abs(rec["loss"])),"loss per compito")
            rec.update(secondi_clipping=self.costo_taglio,compiti=dettagli,
                       tagliato=any(x["attivo"] for x in self.coefficiente.values()))
            if self.confronto:
                self.report["apertura_gruppi"] = self.report.pop("quinto")
            if self.verifica:
                self.prova["compiti"] = dettagli
        if self.gpu:
            self.eventi[1].record()
        rec["memoria"] = D.memoria()
        rec["parete"] = time.perf_counter()-self.t0
        if self.gpu:
            rec["ms_eventi"] = self.eventi[0].elapsed_time(self.eventi[1])
        if step+1 == S.calendario(st.cfg)["totale"] and hasattr(self,"finestra"):
            self.report["finestra"] = time.perf_counter()-self.finestra
        if self.verifica:
            self.prova.update(ids=list(ids), loss=rec["loss"], micro=rec["microbatch"], lr=rec["lr_tensori"],
                              norma=rec["norma_gradiente"], coefficiente=self.coefficiente,
                              variazioni=var, dopo=st.confine(step+1),
                              inferenza=self.inferenza())
            if self.replica:
                P.write_new_json(self.rif, self.prova)
                return True
            file = self.run/("ripresa-"+self.report.get("tentativo","fixture")+".json")
            P.write_new_json(file,self.prova)
            self.report["ripresa"] = P.file_entry(file)
            parita(leggi_json(self.rif), self.prova, self.fase, st.cfg["via"])
            self.report["parita_bit"] = step+1
            self.report["sha_riferimento"] = P.sha256_file(self.rif)
        if scientifico:
            self.riduci(step,rec)
        cons.writelines(f"{step}\t{n}\n" for n in ids)
        cons.flush()
        steps_log.write(json.dumps(rec, allow_nan=False)+"\n")
        steps_log.flush()
        print(self.run.name, step+1, rec["parete"], rec["norma_gradiente"], flush=True)
        if salva:
            os.fsync(cons.fileno())
            os.fsync(steps_log.fileno())
            imposti = self.inferenza()
            t = time.perf_counter()
            riserva = (self.run.parent if scientifico else ROOT)/f"{self.run.name}-{step+1}.riserva" if self.gpu else None
            h = st.salva(self.run, step+1, self.pn, dict(imposti=imposti, padre=self.prep["padre"],
                         numerica=st.cfg.get("numerica"),
                         passi=P.sha256_file(self.run/"passi.jsonl")), riserva)
            self.report.update(checkpoint=h, secondi_checkpoint=time.perf_counter()-t, picco_io=D.memoria())
            if scientifico:
                self.confine(step+1,h)
            elif self.gpu:
                self.report["disco"] = dimensione(ROOT)
        return True


def avvio(T, prep, device, limite, job, t0):
    cfg, pn, r = prep["cfg"], prep["piano"], prep["ricetta"]
    run = prep["percorsi"]["destinazione"]
    replay = r.get("autorizzazione")==S.REPLAY
    copia = replay and r["replay"]["dose"]==0
    scienza = replay or r.get("autorizzazione")==S.SCIENZA
    nome_cpu = f"tecnica-{r['via']}-{r['fase']}"
    if scienza:
        import continuazioni_scienza as CS
        prep["spesa"] = CS.Spesa(run.parent) if torch.device(device).type=="cuda" else None
        if replay:
            from replay_ingresso import carica_firme
            carica_firme(prep)
    nuova = prep["rapporto"]["destinazione"]["stato"] == "nuova"
    fase, via = cfg["fase"], cfg["via"]
    esigi(not os.path.lexists(run/"parita-negativa.json"),"cella già arrestata")
    last = ST.ultimo(run)
    iniziale = last is None
    if scienza:
        esigi(nuova or not iniziale,"interruzione priva di stato durevole")
    bivio = fase=="R2" and iniziale
    finale = cfg["salvataggi"][-1]
    limite = finale if limite is None else limite
    if replay:
        esigi(limite==(1 if copia else finale) and (nuova or (
              not copia and last and last[0]==ST.destinazione(run,finale))),"solo avvio o rilettura finale")
    else:
        esigi(limite in cfg["salvataggi"], "limite tecnico")
    random.seed(cfg["seme"])
    np.random.seed(cfg["seme"])
    if bivio:
        storico = cfg.get("numerica",{}).get("prefisso_storico")
        nuovo = "vincoli" in r
        esigi(S.valida(r)==r if nuovo else r==S.r2(via),"politica al bivio")
        base = run.parent if nuovo else run.parent.parent/S.radice_r1(via)
        ric_genitore = S.scientifica if scienza else S.candidato
        padre = base/(ric_genitore(via,"R1",r["vincoli"]) if nuovo else S.specifica(via,"R1"))["nome"]
        ric1 = S.valida(leggi_json(padre/"ricetta.json"))
        esigi(ric1["via"]==via and ric1["fase"]=="R1" and
              ("numerica" in ric1)==("numerica" in r and not storico),"ricetta del bivio")
        ricetta.stato_destinazione(padre, ric1, ricetta.config_trainer(ric1), pn)
        if nuovo:
            esigi(ric1==ric_genitore(via,"R1",r["vincoli"]),"origine omonima")
        elif torch.device(device).type=="cuda":
            from calibrazione_job import origine
            esigi(origine(via,"R1",4,pn)==(ST.destinazione(padre,4),r["bivio"]),"indice R1")
        last = ST.destinazione(padre,S.calendario(cfg)["bivio"]), r["bivio"]
        if nuovo:
            m = leggi_json(last[0]/"continuazione.json")
            righe = (padre/"passi.jsonl").read_bytes().splitlines(keepends=True)
            esigi(P.sha256_text(b"".join(righe[:m["passo"]]).decode())==m["extra"]["passi"],"registro R1")
            controlla_registri(padre,pn,"R1",finale)
    model, proc, info = T.modello_reale(cfg, device, prep["percorsi"]["adapter_iniziale"])
    model.train()
    model.vision.eval()
    es = coppia(prep, proc)
    report = dict(job=job, nome=r["nome"], modello=info, precisione=caricamento.precisione_effettiva(model),
                  gpu=caricamento.gpu(), apertura=time.time()-t0)
    def budget(tipo,n):
        if torch.device(device).type=="cuda":
            (prep["spesa"].prenota if scienza else prenota)(tipo,n,cella=run.name)
    try:
        if not last:
            model.set_trainable("f1")
            genitore = ST.firma(dict(T.tensori_di_stato(model)))
            if torch.device(device).type=="cuda":
                cpu = I.O.ROOT/"33655"
                init = leggi_json(cpu/(nome_cpu+"-inizio.json"))
                ST.confronto(init["pesi"], genitore, "CPU-GPU genitore")
            with CS.stretta() if scienza else nullcontext():
                y = (D.rileggi(T,model,cfg,es,device,budget) if "numerica" in cfg else
                     D.imposti(model, es, device, budget))
        t = time.perf_counter()
        st = ST.Stato(T, model, cfg, device)
        if scienza:
            prep["base"] = {n:p.clone() for n,p in st.master.campione().items()}
        report.update(secondi_gruppi=time.perf_counter()-t, gruppi=st.gruppi, ordine=st.nomi)
        if torch.device(device).type=="cuda":
            cpu = I.O.ROOT/"33655"
            init = leggi_json(cpu/(nome_cpu+"-inizio.json"))
            ST.confronto(init["gruppi"],st.nomi,"gruppi CPU-GPU")
            ST.confronto(init["inventario"],st.inv,"inventario CPU-GPU")
        if last:
            t = time.perf_counter()
            x = caricamento.carica_corrente(st, *last, pn, bivio=bivio,limite_ripresa=None if bivio else limite)
            start = x["passo"]
            report.update(origine=last[1], lettura_verifica=time.perf_counter()-t)
            ST.confronto(prep["padre"], x["extra"]["padre"], "genitore")
            y = x["extra"]["imposti"]
            if bivio:
                esigi(not st.opt.ottimizzatori["siglip2"].state,"momenti della torre al bivio")
                report["bivio"] = dict(firma=st.confine(start,True),momenti_torre=0)
            else:
                ST.confronto(cfg.get("numerica"),x["extra"].get("numerica"),"politica di ripresa")
        else:
            start = 0
            ST.confronto(genitore, st.confine(0)["pesi"], "pesi iniziali")
            esigi(all(not o.state for o in st.opt.ottimizzatori.values()), "stato iniziale")
        metà = cfg["salvataggi"][0]
        if scienza:
            esigi(start<=limite==(1 if copia else finale),"limite scientifico")
        else:
            esigi(start <= limite and (limite == start or limite == (metà if iniziale else finale)), "sequenza tecnica")
        ctrl = (CS.Scientifico if scienza else Controllo)(T, prep, st, proc, device, start, limite, es, report)
        report.update(inizio=start, limite=limite, precisioni={})
        with D.precisioni(model, report["precisioni"]):
            report["imposti"] = ctrl.inferenza()
        corrente = report["imposti"]
        if bivio and storico:
            corrente = corrente["bf16"]["richieste"]
        ST.confronto(y, corrente, "logit correnti")
        if nuova:
            esigi(not os.path.lexists(ricetta.cartella_registrazione(run)), "registrazione interrotta")
            if "numerica" not in cfg:
                report["modalita"] = D.contributi(T, st, es, device)
            ricetta.registra_destinazione(run, r, cfg, pn)
        origine = last[1] if last else r["modello"]["adapter_iniziale"]["sha256"]
        verifica = R.verifica(run,pn,fase,start,origine,None if iniziale else x,limite,S.calendario(cfg)["bivio"])
        if not scienza and not iniziale and start==metà and limite>start:
            ST.controlla(ctrl.rif)
            ST.confronto(leggi_json(ctrl.rif)["prima"],x["firma"],"riferimento prima del recupero")
        report["recupero"] = R.allinea(run,verifica)
        report.update(avvio=time.time()-t0, memoria_iniziale=D.memoria())
        negativo = run/"parita-negativa.json"
        if scienza and (fase=="R0" or replay and not copia) and not start:
            CS.ce(ctrl,0)
        if start != limite:
            esigi(not negativo.exists(), "cella già arrestata")
            report["tentativo"] = R.inizia(run,job,fase,start,origine,limite)
            try:
                T.addestra(model, proc, prep["scenes"], prep["pngs"], cfg, run, device, piano=pn, tecnico=ctrl)
            except Discordanza as exc:
                if start!=metà or ctrl.replica or not ctrl.verifica or "ripresa" not in report:
                    raise
                controlla_registri(run, pn, fase, start,S.calendario(cfg)["bivio"])
                esigi(ST.ultimo(run)==last and P.sha256_file(run/"passi.jsonl")==x["extra"]["passi"],
                      "registri oltre il checkpoint")
                P.write_new_json(negativo, dict(report=report, esito="discordanza", causa=type(exc).__name__, passo=start+1,
                                 diversi=exc.args[0], prova=ctrl.prova, riferimento=P.sha256_file(ctrl.rif)))
                verifica_arresto(run,pn,fase,via,start,job)
                print("PARITÀ NEGATIVA, arresto al passo", start, via, fase, exc.args[0][:3], flush=True)
                return 3
            controlla_registri(run, pn, fase, limite,S.calendario(cfg)["bivio"])
        report.update(secondi=time.time()-t0, memoria_finale=D.memoria())
        esito = run/f"esito-{job}-{start}-{limite}.json"
        if start != limite or not esito.exists():
            P.write_new_json(esito, report)
        return 0
    finally:
        model.remove_hooks()
        D.pulito(model)
        esigi(not model._hooks, "hook residui")
