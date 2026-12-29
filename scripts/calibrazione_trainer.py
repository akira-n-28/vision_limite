"""Controlli della fase tecnica, chiamati dal ciclo ordinario di addestra."""
from collections import Counter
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

ROOT = I.O.ROOT.parent/"tecnica-57d61b9"
LIMITI = dict(aggiornamenti=128, sonde=3, decode=512, backward=128)
LIMITI.update({p+"-"+n:24 for p in ("originale","stretta","math") for n in ("24","27","39")})
GIB = 1 << 30


def dimensione(root):
    totale = 0
    for p in root.rglob("*"):
        esigi(p.resolve()==p and (p.is_dir() or p.stat().st_nlink==1), "alias "+str(p))
        totale += max(p.stat().st_size, p.stat().st_blocks*512)
    esigi(totale < 140*GIB, "spazio incrementale")
    return totale


def guardia(path, r, dest, job):
    from calibrazione_job import controlla_job
    controlla_job(r["via"])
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
    esigi(conto[tipo]+n <= LIMITI[tipo], "limite "+tipo)
    appendi(path, dict(tipo=tipo, n=n, job=os.environ["SLURM_JOB_ID"], **info))


def dati_lotto(T, prep, step, es, device):
    gruppi = prep["gruppi"][step]
    attesi = prep["micro"][S.LOTTI[step]]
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
    es = I.esempi(proc, prep, 0, prep["piano"].lotti[0])
    return [es[j] for j in prep["gruppi"][0][0]]


def controlla_registri(run, pn, fase, passo):
    f = run/"passi.jsonl"
    ST.controlla(f)
    r = leggi(f)
    esigi([x["passo"] for x in r] == list(range(4 if fase=="R2" else 0, passo)) and
          all(x["ids"] == list(pn.lotti[x["passo"]]) for x in r), "passi")
    esigi((run/"consumati.tsv").read_text()==ST.prefisso(pn, fase, passo), "consumati")


class ScartoGradienti(ValueError):
    """Esito negativo esplicito, non autorizza ulteriori aggiornamenti."""


def parita(riferimento, prova, fase, via=None):
    # Una discordanza dei gradienti ferma la cella. Restano ammissibili
    # solo la diagnosi sul checkpoint e le altre prove indipendenti.
    if fase == "R2" or via=="memoria":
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

    def budget(self, tipo, n, **kw):
        if self.gpu:
            prenota(tipo, n, cella=self.run.name, **kw)

    def prepara(self, step, nomi):
        return I.esempi(self.proc, self.prep, step, nomi)

    def salva_al(self, passo):
        return passo in (self.metà, 24)

    def inizio(self, step):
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
        if self.verifica:
            self.prova.update(ingressi=ST.firma(b))
        return gruppi, b, t

    def gradienti(self, step):
        self.norme, self.prima = self.stato.master.prima(self.stato.gruppi)
        if self.verifica:
            self.prova["gradienti"] = ST.firma({n:p.grad for n,p in self.stato.trainable})

    def prenota(self, step):
        self.budget("aggiornamenti", 1, passo=step+1, replica=self.replica and self.verifica)

    def inferenza(self):
        t = time.perf_counter()
        y = D.imposti(self.stato.model, self.es, self.device, self.budget)
        self.report.setdefault("secondi_inferenza", []).append(time.perf_counter()-t)
        return y

    def registra(self, step, rec, cons, steps_log, salva):
        st = self.stato
        ids = self.pn.lotti[step]
        var = st.master.variazioni(self.prima)
        gruppi = {}
        for k in st.nomi:
            nomi = sum(st.nomi[k], [])
            gruppi[k] = dict(lr=rec["lr_tensori"][nomi[0]], norma=sum(self.norme.get(n,0)**2 for n in nomi)**.5,
                             assenti=[n for n in nomi if n not in self.norme],
                             nulli=[n for n in nomi if self.norme.get(n)==0],
                             invisibili=[n for n in nomi if var[n][1] and not var[n][3]],
                             campione=sum(min(2048,st.inv[n]["elementi"]) for n in nomi),
                             persi=sum(var[n][4] for n in nomi),
                             norme=[sum(var[n][i]**2 for n in nomi)**.5 for i in range(4)])
        rec.update(ids=ids, lotto=S.LOTTI[step], gruppi=gruppi, variazioni=var, gradienti=self.norme,
                   tagliato=rec["norma_gradiente"]>1)
        if self.gpu:
            self.eventi[1].record()
        rec["memoria"] = D.memoria()
        rec["parete"] = time.perf_counter()-self.t0
        if self.gpu:
            rec["ms_eventi"] = self.eventi[0].elapsed_time(self.eventi[1])
        if step == 23:
            self.report["finestra"] = time.perf_counter()-self.finestra
        if self.verifica:
            self.prova.update(ids=list(ids), loss=rec["loss"], micro=rec["microbatch"], lr=rec["lr_tensori"],
                              norma=rec["norma_gradiente"], variazioni=var, dopo=st.confine(step+1),
                              inferenza=self.inferenza())
            if self.replica:
                P.write_new_json(self.rif, self.prova)
                return True
            parita(leggi_json(self.rif), self.prova, self.fase, st.cfg["via"])
            self.report["parita_bit"] = step+1
            self.report["sha_riferimento"] = P.sha256_file(self.rif)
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
            riserva = ROOT/f"{self.run.name}-{step+1}.riserva" if self.gpu else None
            h = st.salva(self.run, step+1, self.pn, dict(imposti=imposti, padre=self.prep["padre"],
                         passi=P.sha256_file(self.run/"passi.jsonl")), riserva)
            self.report.update(checkpoint=h, secondi_checkpoint=time.perf_counter()-t, picco_io=D.memoria())
            if self.gpu:
                self.report["disco"] = dimensione(ROOT)
        return True


def avvio(T, prep, device, limite, job, t0):
    cfg, pn, r = prep["cfg"], prep["piano"], prep["ricetta"]
    run = prep["percorsi"]["destinazione"]
    nuova = prep["rapporto"]["destinazione"]["stato"] == "nuova"
    fase, via = cfg["fase"], cfg["via"]
    bivio = fase=="R2" and nuova
    limite = 24 if limite is None else limite
    esigi(limite in cfg["salvataggi"], "limite tecnico")
    random.seed(cfg["seme"])
    np.random.seed(cfg["seme"])
    if bivio:
        padre = run.parent/S.specifica(via,"R1")["nome"]
        ric1 = S.specifica(via,"R1")
        ricetta.stato_destinazione(padre, ric1, ricetta.config_trainer(ric1), pn)
        last = ST.destinazione(padre, 4), r["bivio"]
    elif nuova:
        last = None
    else:
        last = ST.ultimo(run)
        esigi(last is not None, "ripresa priva di checkpoint")
    model, proc, info = T.modello_reale(cfg, device, prep["percorsi"]["adapter_iniziale"])
    model.train()
    model.vision.eval()
    es = coppia(prep, proc)
    report = dict(job=job, nome=r["nome"], modello=info, precisione=caricamento.precisione_effettiva(model),
                  gpu=caricamento.gpu(), apertura=time.time()-t0)
    def budget(tipo,n):
        if torch.device(device).type=="cuda":
            prenota(tipo,n,cella=run.name)
    try:
        if not last:
            model.set_trainable("f1")
            genitore = ST.firma(dict(T.tensori_di_stato(model)))
            if torch.device(device).type=="cuda":
                cpu = I.O.ROOT/"33655"
                init = leggi_json(cpu/(r["nome"]+"-inizio.json"))
                ST.confronto(init["pesi"], genitore, "CPU-GPU genitore")
            y = D.imposti(model, es, device, budget)
        t = time.perf_counter()
        st = ST.Stato(T, model, cfg, device)
        report.update(secondi_gruppi=time.perf_counter()-t, gruppi=st.gruppi, ordine=st.nomi)
        if torch.device(device).type=="cuda":
            cpu = I.O.ROOT/"33655"
            init = leggi_json(cpu/(r["nome"]+"-inizio.json"))
            ST.confronto(init["gruppi"],st.nomi,"gruppi CPU-GPU")
            ST.confronto(init["inventario"],st.inv,"inventario CPU-GPU")
        if last:
            t = time.perf_counter()
            x = caricamento.carica_corrente(st, *last, pn, bivio=bivio)
            start = x["passo"]
            report.update(origine=last[1], lettura_verifica=time.perf_counter()-t)
            ST.confronto(prep["padre"], x["extra"]["padre"], "genitore")
            y = x["extra"]["imposti"]
            if not bivio:
                controlla_registri(run, pn, fase, start)
                esigi(P.sha256_file(run/"passi.jsonl") == x["extra"]["passi"], "registro passi")
        else:
            start = 0
            ST.confronto(genitore, st.confine(0)["pesi"], "pesi iniziali")
            esigi(all(not o.state for o in st.opt.ottimizzatori.values()), "stato iniziale")
        metà = cfg["salvataggi"][0]
        esigi(start <= limite and (limite == start or limite == (metà if nuova else 24)), "sequenza tecnica")
        ctrl = Controllo(T, prep, st, proc, device, start, limite, es, report)
        report.update(inizio=start, limite=limite, precisioni={})
        with D.precisioni(model, report["precisioni"]):
            report["imposti"] = ctrl.inferenza()
        ST.confronto(y, report["imposti"], "logit correnti")
        if nuova:
            esigi(not os.path.lexists(ricetta.cartella_registrazione(run)), "registrazione interrotta")
            report["modalita"] = D.contributi(T, st, es, device)
            ricetta.registra_destinazione(run, r, cfg, pn)
            (run/"consumati.tsv").write_text(ST.prefisso(pn, fase, start))
        report.update(avvio=time.time()-t0, memoria_iniziale=D.memoria())
        negativo = run/"parita-negativa.json"
        if start != limite:
            esigi(not negativo.exists(), "cella già arrestata")
            try:
                T.addestra(model, proc, prep["scenes"], prep["pngs"], cfg, run, device, piano=pn, tecnico=ctrl)
            except ScartoGradienti as exc:
                esigi(start==metà and not ctrl.replica, "discordanza fuori ripresa")
                controlla_registri(run, pn, fase, start)
                esigi(ST.ultimo(run)==last and P.sha256_file(run/"passi.jsonl")==x["extra"]["passi"],
                      "registri oltre il checkpoint")
                P.write_new_json(negativo, dict(report=report, esito="inconcludente", passo=start+1,
                                 diversi=exc.args[0], prova=ctrl.prova, riferimento=P.sha256_file(ctrl.rif)))
                print("PARITÀ INCONCLUDENTE, arresto al passo", start, via, fase, exc.args[0][:3], flush=True)
                return 3
            controlla_registri(run, pn, fase, limite)
        elif (start==24 or (start==metà and negativo.is_file())) and (
                torch.device(device).type=="cuda" and not (run/"sonde.jsonl").exists()):
            if start==metà:
                esempi = ctrl.prepara(start, pn.lotti[start])
                _, batches, token = ctrl.lotto(start, esempi)
                diagnosi = D.ripeti_backward(T,st,batches[0],token[0]/sum(token))
                P.write_new_json(run/"diagnosi.json", diagnosi)
                ST.confronto(x["firma"], st.confine(start), "dopo diagnosi")
            D.sonde(T, st, es, device, ctrl.budget, lambda row:appendi(run/"sonde.jsonl",row))
            ST.confronto(x["firma"], st.confine(start), "dopo sonde")
        report.update(secondi=time.time()-t0, memoria_finale=D.memoria())
        esito = run/f"esito-{job}-{start}-{limite}.json"
        if start != limite or not esito.exists():
            P.write_new_json(esito, report)
        return 0
    finally:
        model.remove_hooks()
        D.pulito(model)
        esigi(not model._hooks, "hook residui")
