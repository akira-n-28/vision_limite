"""Un solo scrittore per volta. Le prenotazioni sono a carico pieno fino a prova del consumo."""
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import time

import batteria_registro as Z
from finale_piano import esigi, impronta, leggi_json

CONFIG = Path("config/continuazioni_finale.json")
CFG = leggi_json(CONFIG)
TETTI = CFG["tetti"]


def risorse(allocazioni,tetti=TETTI):
    usati = Counter()
    for classe,limite,effettivo in allocazioni:
        esigi(classe in ("cpu","gpu") and limite>0 and
              (effettivo is None or 0<=effettivo<=limite),"allocazione")
        usati[classe] += limite if effettivo is None else effettivo
    esigi(all(n<=tetti[k] for k,n in usati.items()),"tetti Slurm")
    return dict(usati)


def capienza(d,fine,limite=0):
    if time.time()+300+limite*0.065 >= fine or shutil.disk_usage(d).free < (2<<30):
        raise TimeoutError("margine per la pubblicazione")


class Registro:
    def __init__(self,out,precedenti=(),cfg=CFG):
        self.out = out
        self.dirs = [*precedenti,out]
        self.spesa = Counter(token=0,imposti=0,risposte=0)
        self.tentativi = Counter()
        self.aperti = {}
        self.chiusi = {}
        self.eventi = []
        self.catena = cfg["base"]
        self.tetti = cfg["tetti"]
        esigi(len(set(self.dirs))==len(self.dirs),"job duplicato")
        for d in self.dirs:
            p = d/"spesa.jsonl"
            if p.exists():
                esigi(p.resolve()==p and p.stat().st_nlink==1,"alias spesa")
                with p.open() as f:
                    for line in f:
                        x = json.loads(line)
                        esigi(line.endswith("\n") and x["job"]==d.name and x["prima"]==self.catena,
                              "catena o scrittura interrotta")
                        self.applica(x)

    def applica(self,x):
        k,h,n = x["tipo"],x["fisica"],x["n"]
        esigi(type(n) is int and n>0 and x["job"].isdigit(),"consumo")
        if k=="imposti":
            esigi(n<=2,"massimo due imposti")
            self.spesa[k] += n
        elif k=="apri":
            esigi(h not in self.chiusi and self.tentativi[h]<2 and n in (64,128,3072)
                  and x["tentativo"]==self.tentativi[h]+1,"richiesta duplicata")
            if h in self.aperti:
                a = self.aperti[h]
                esigi(x["incidente"]==a["job"]!=x["job"] and x["identita"]==a["identita"] and a["n"]==n,
                      "recupero non autorizzato")
            self.tentativi[h] += 1
            self.aperti[h] = x
            self.spesa["token"] += n
        else:
            esigi(k=="salda" and h in self.aperti,"saldo senza prenotazione")
            a = self.aperti.pop(h)
            esigi(n<=a["n"] and x["tentativo"]==a["tentativo"] and x["produttore"]==a["job"],"saldo")
            self.spesa["token"] -= a["n"]-n
            self.spesa["risposte"] += 1
            self.chiusi[h] = x
        esigi(all(n<=self.tetti[k] for k,n in self.spesa.items()),"tetto cumulativo")
        self.catena = impronta(x)
        self.eventi.append(x)

    def scrivi(self,tipo,h,n,**kw):
        x = dict(tipo=tipo,fisica=h,n=n,job=self.out.name,tempo=time.time(),prima=self.catena,**kw)
        self.applica(x)
        p = self.out/"spesa.jsonl"
        with p.open("a") as f:
            f.write(json.dumps(x,allow_nan=False)+"\n")
            f.flush()
            os.fsync(f.fileno())
        Z.sincronizza(self.out)

    def imposti(self,cella,tipo,n):
        esigi(tipo=="decode","solo verifica")
        self.scrivi("imposti",None,n,cella=cella)

    def prenota(self,r,fine,incidente=None):
        h,n = r["fisica"],r["limite"]
        esigi(h not in self.chiusi and not any((d/"risposte"/(h+".json")).exists() for d in self.dirs),
              "output presente")
        esigi(not self.aperti or (set(self.aperti)=={h} and incidente),"prenotazione aperta")
        capienza(self.out,fine,n)
        if self.spesa["token"]+n>self.tetti["token"] or self.spesa["risposte"]>=self.tetti["risposte"]:
            raise TimeoutError("quota residua")
        self.scrivi("apri",h,n,tentativo=self.tentativi[h]+1,uso=r["uso"],identita=impronta(r),incidente=incidente)

    def pubblica(self,r,y):
        h = r["fisica"]
        a = self.aperti[h]
        esigi(a["job"]==self.out.name and a["identita"]==impronta(r),"tentativo")
        dati = dict(y,fisica=h,uso=r["uso"],identita=a["identita"],job=a["job"],tentativo=a["tentativo"])
        Z.registra(self.out/"risposte",h,dati)
        return dati

    def salda(self,dati):
        h = dati["fisica"]
        esigi(h in self.aperti,"saldo già chiuso")
        a = self.aperti[h]
        p = self.out.parent/dati["job"]/"risposte"/(h+".json")
        x = leggi_json(p)
        esigi(x["sha256"]==impronta(dati)==impronta(x["dati"]) and
              all(a[k]==dati[k] for k in ("job","identita","uso","tentativo")),"prova di consumo")
        self.scrivi("salda",h,len(dati["g"]["token_ids"]),produttore=dati["job"],
                    tentativo=dati["tentativo"],digest=x["sha256"])

    def verifica(self,piano,recupero=False):
        records = Z.rileggi([d/"risposte" for d in self.dirs],piano)
        for x in self.eventi:
            if x["tipo"]=="apri":
                h = x["fisica"]
                esigi(h in piano and x["identita"]==impronta(piano[h]) and x["uso"]==piano[h]["uso"]
                      and x["n"]==piano[h]["limite"],"prenotazione estranea")
        for h,x in records.items():
            esigi(x["identita"]==impronta(piano[h]) and x["uso"]==piano[h]["uso"],"richiesta alterata")
            if recupero and h in self.aperti:
                self.salda(x)
            esigi(h in self.chiusi and self.chiusi[h]["digest"]==impronta(x) and
                  self.chiusi[h]["n"]==len(x["g"]["token_ids"]),"risposta o saldo alterato")
        esigi(records.keys()==self.chiusi.keys() and len(records)==self.spesa["risposte"],"file mancante")
        esigi(list(self.chiusi)==list(piano)[:len(records)],"lacuna o duplicato")
        if self.aperti:
            esigi(recupero and list(self.aperti)==list(piano)[len(records):len(records)+1],"lavoro non chiuso")
        return records


def previsione(rows,osservati,carichi,spesa,secondi):
    """Solo lunghezze e tempi. La stima viene aggiornata prima del complemento."""
    durate,token,n,stop = Counter(),Counter(),Counter(),Counter()
    for r,g in osservati:
        k = r["condizione"]
        durate[k] += g["tempo_s"]
        token[k] += g["passi"]
        n[k] += 1
        stop[k] += int(not g["eos"])
    carico = sum(carichi)/len(carichi) if carichi else 75.
    secondi_carico = (carico+8)*len({(r["blocco"],r["dest"]) for r in rows})
    attesi = Counter(r["condizione"] for r in rows)
    lunghezza = {k:token[k]/n[k] if n[k] else CFG["previsione"][k] for k in attesi}
    tempi = {k:durate[k]/n[k] if n[k] else .0345*lunghezza[k]+.02 for k in attesi}
    nuovi = sum(lunghezza[k]*v for k,v in attesi.items())
    tempo = sum((tempi[k]+.09)*v for k,v in attesi.items())+secondi_carico
    return dict(rimangono=dict(attesi),tempi=tempi,lunghezza=lunghezza,secondi_carico=secondi_carico,
                token=nuovi,secondi=tempo,disponibili=secondi,spesa=dict(spesa),limiti=dict(stop),
                compatibile=tempo+300<=secondi and nuovi+spesa["token"]<=TETTI["token"]
                and len(rows)+spesa["risposte"]<=TETTI["risposte"])
