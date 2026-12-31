"""Checkpoint v1. Un solo master per nome, compresi i parametri già FP32."""
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from . import provenance as P, ricetta
from .calibrazione import calendario
from .master import Master, inventario
from .recupero_c3 import esigi


def firma(t):
    if torch.is_tensor(t):
        h = sha256(str((t.dtype, tuple(t.shape))).encode())
        for parte in t.detach().reshape(-1).split(1 << 23):
            h.update(parte.contiguous().cpu().view(torch.uint8).numpy())
        return h.hexdigest()
    if isinstance(t, dict):
        return {str(k):firma(v) for k,v in t.items()}
    if isinstance(t, (list, tuple)):
        return [firma(v) for v in t]
    return t


def rng():
    k, a, i, b, d = np.random.get_state()
    return dict(python=random.getstate(), numpy=(k, a.tolist(), i, b, d), cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [])


def ripristina(s):
    random.setstate(s["python"])
    np.random.set_state(tuple(s["numpy"]))
    torch.set_rng_state(s["cpu"])
    if s["cuda"]:
        torch.cuda.set_rng_state_all(s["cuda"])


def controlla(file):
    esigi(file.is_file() and file.resolve() == file.absolute() and file.stat().st_nlink == 1, str(file))


def metadati(run):
    return {f:P.sha256_file(run/f) for f in ("ricetta.json","config.json","piano.json","piano.tsv")}


def destinazione(run, passo):
    return run/"checkpoint"/f"passo-{passo:06d}"


def verifica(d, digest):
    f = d/"continuazione.json"
    controlla(f)
    esigi(P.sha256_file(f) == digest, "identità continuazione")
    x = json.loads(f.read_text())
    controlla(d/"stato.pt")
    esigi(x["versione"] == 1 and d == destinazione(d.parents[1], x["passo"]) and
          metadati(d.parents[1]) == x["file"] and P.sha256_file(d/"stato.pt") == x["sha256"],
          "checkpoint incompleto o modificato")
    return x


def ultimo(run):
    f = run/"checkpoint/ULTIMO"
    if not os.path.lexists(f):
        return None
    controlla(f)
    raw = f.read_bytes()
    nome, digest = raw.decode().split()
    esigi(Path(nome).name == nome and nome.startswith("passo-") and len(digest)==64
          and raw==(nome+" "+digest+"\n").encode(), "puntatore")
    return run/"checkpoint"/nome, digest


def prefisso(pn, fase, passo, bivio=4):
    primo = bivio if fase == "R2" else 0
    return "passo\tscena\n" + "".join(f"{i}\t{n}\n" for i,n in pn.coppie() if primo <= i < passo)


def confronto(a, b, via=""):
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        for k in a:
            confronto(a[k], b[k], via+"/"+str(k))
    elif a != b:
        raise ValueError(f"prima divergenza {via}: {str(a)[:160]} vs {str(b)[:160]}")


class Stato:
    def __init__(self, trainer, model, cfg, device):
        self.model, self.cfg, self.trainer = model, cfg, trainer
        model.train()
        model.vision.eval()
        model.set_trainable(cfg["fase"])
        self.inv = inventario(model, cfg["fase"])
        self.master = Master([(n,p) for n,p in model.named_parameters() if p.requires_grad])
        self.trainable = list(self.master.pesi.items())
        self.opt, self.sch, self.gruppi = trainer.costruisci_ottimizzatore(cfg, self.trainable, calendario(cfg)["totale"], device)
        self.opt.nomi_master = {id(p):n for n,p in self.trainable}
        self.fissi = firma(self.congelati())
        self.nomi = {k:[[self.opt.nomi_master[id(p)] for p in g["params"]] for g in o.param_groups]
                     for k,o in self.opt.ottimizzatori.items()}

    def congelati(self):
        return {n:p for n,p in self.trainer.tensori_di_stato(self.model) if n not in self.master.pesi}

    def verifica_politica(self):
        if "tratto" in self.cfg:
            from .architetture import politica
            o = self.opt.ottimizzatori["normuon"]
            esigi(o.politica == politica(self.cfg), "politica effettiva")
            o.verifica_politica(o.param_groups)

    def contenuto(self, passo, comuni=False):
        self.verifica_politica()
        parti = {}
        for k,o in self.opt.ottimizzatori.items():
            if comuni and k == "siglip2":
                continue
            s = self.sch.schedule[k]
            indice = passo - (calendario(self.cfg)["bivio"] if k == "siglip2" else 0)
            esigi(s.last_epoch == indice and s.get_last_lr() == [g["lr"] for g in o.param_groups]
                  and all(g["lr"] == g["initial_lr"]*f(indice) for g,f in zip(o.param_groups,s.lr_lambdas)),
                  "calendario "+k)
            gruppi = [{a:v for a,v in g.items() if a != "params"} for g in o.param_groups]
            nomi = self.nomi[k]
            parti[k] = dict(nomi=nomi, gruppi=gruppi, calendario=s.state_dict(),
                            stati={n:o.state.get(self.master.pesi[n], {}) for n in sum(nomi, [])})
        return dict(passo=passo, gruppi=parti, rng=rng(),
                    master={n:m.detach() for n,m in self.trainable if self.gruppi[n] in parti})

    def confine(self, passo, comuni=False):
        confronto(self.inv, inventario(self.model, self.cfg["fase"]), "alias")
        confronto(self.fissi, firma(self.congelati()), "fissi")
        self.trainer.gruppi_effettivi(self.opt, self.trainable, self.gruppi)
        for n,p in self.master.lavoro.items():
            m = self.master.pesi[n]
            if m is not p:
                esigi(torch.equal(p, m.to(p.dtype)), "cast "+n)
        stato = self.contenuto(passo, comuni)
        for nome, t in stato["master"].items():
            esigi(torch.isfinite(t).all(), "master "+nome)
        for k,g in stato["gruppi"].items():
            for n, s in g["stati"].items():
                if s:
                    esigi(0 < int(s["step"]) <= passo-(calendario(self.cfg)["bivio"] if k=="siglip2" else 0) and
                          all(torch.isfinite(t).all() for t in s.values() if torch.is_tensor(t)), "momenti "+n)
        return dict(pesi=firma(dict(self.trainer.tensori_di_stato(self.model))), stato=firma(stato),
                    alias={n:v["alias"] for n,v in self.inv.items()})

    def salva(self, run, passo, pn, extra, riserva=None):
        d = destinazione(run, passo)
        d.parent.mkdir(exist_ok=True)
        tmp = d.with_name("."+d.name+".tmp")
        esigi(not os.path.lexists(d) and not d.is_symlink() and tmp.resolve() == tmp, "destinazione checkpoint")
        tmp.mkdir()
        consumo = prefisso(pn, self.cfg["fase"], passo, calendario(self.cfg)["bivio"])
        esigi((run/"consumati.tsv").read_text() == consumo, "prefisso")
        sig = self.confine(passo)
        t = perf_counter()
        f = tmp/"stato.pt"
        if riserva is not None:
            controlla(riserva)
            os.rename(riserva, f)
        with f.open("r+b" if riserva is not None else "xb") as stream:
            torch.save(self.contenuto(passo), stream)
            stream.truncate()
            stream.flush()
            os.fsync(stream.fileno())
        scrittura = perf_counter()-t
        t = perf_counter()
        x = dict(versione=1, passo=passo, fase=self.cfg["fase"], via=self.cfg["via"], file=metadati(run),
                 prefisso=P.sha256_text(consumo), firma=sig, fissi=self.fissi, inventario=self.inv, extra=extra,
                 byte=f.stat().st_size, sha256=P.sha256_file(f), scrittura=scrittura)
        if "tratto" in self.cfg:
            x.update(variante=self.cfg["variante"],tratto=self.cfg["tratto"],cpu=self.cfg["cpu"])
        x["verifica_file"] = perf_counter()-t
        ident = tmp/"continuazione.json"
        ricetta._scrivi(ident, json.dumps(x, allow_nan=False)+"\n")
        digest = P.sha256_file(ident)
        ricetta._fsync_cartella(tmp)
        os.rename(tmp, d)
        ricetta._fsync_cartella(d.parent)
        ptr = d.parent/".ULTIMO.tmp"
        ricetta._scrivi(ptr, d.name+" "+digest+"\n")
        os.replace(ptr, d.parent/"ULTIMO")
        ricetta._fsync_cartella(d.parent)
        return digest

    @torch.no_grad()
    def importa(self, s, passo, bivio):
        gruppi = [k for k in self.nomi if not bivio or k != "siglip2"]
        nomi = [n for n in self.master.pesi if self.gruppi[n] in gruppi]
        esigi(s["passo"] == passo and list(s["master"]) == nomi and
              list(s["gruppi"]) == gruppi, "master o gruppi")
        # Verificare anche la direzione corrente -> salvato prima della prima copia.
        self.verifica_politica()
        for k,v in s["gruppi"].items():
            o = self.opt.ottimizzatori[k]
            esigi(v["nomi"] == self.nomi[k] and list(v["stati"]) == sum(self.nomi[k], []), "associazione "+k)
            for g, saved in zip(o.param_groups, v["gruppi"], strict=True):
                esigi(g.keys()-{"params"} == saved.keys() and
                      all(g[a] == val for a,val in saved.items() if a != "lr"), "politica "+k)
        for n,t in s["master"].items():
            m = self.master.pesi[n]
            esigi(t.dtype == m.dtype and t.shape == m.shape, "master "+n)
        for n,t in s["master"].items():
            self.master.pesi[n].copy_(t)
        for k,v in s["gruppi"].items():
            o = self.opt.ottimizzatori[k]
            for g, saved in zip(o.param_groups, v["gruppi"], strict=True):
                g["lr"] = saved["lr"]
            for n, st in v["stati"].items():
                m = self.master.pesi[n]
                if st:
                    o.state[m] = {a:(t.to(m.device, copy=True) if torch.is_tensor(t) else t) for a,t in st.items()}
            self.sch.schedule[k].load_state_dict(v["calendario"])
        self.master.ricopia()
        ripristina(s["rng"])

    def carica(self, d, digest, pn, bivio=False, *, limite_ripresa=None, storico=False, atteso=None):
        x = verifica(d, digest)
        passo = x["passo"]
        fase = self.cfg["fase"]
        if atteso is not None:
            esigi(passo==atteso,"confine diverso")
        if "tratto" in self.cfg or "tratto" in x:
            r = ricetta.valida_ricetta(json.loads((d.parents[1]/"ricetta.json").read_bytes()))
            esigi(not bivio and all(x.get(k)==self.cfg.get(k)==r.get(k) for k in ("tratto","variante","cpu"))
                  and ricetta.config_trainer(r)==self.cfg==json.loads((d.parents[1]/"config.json").read_bytes()),
                  "origine o variante della copia")
        esigi(x["via"] == self.cfg["via"] and (x["fase"] == fase if not bivio else
              fase == "R2" and x["fase"] == "R1" and passo == calendario(self.cfg)["bivio"]), "bivio o fase")
        fork = calendario(self.cfg)["bivio"]
        testo = prefisso(pn, x["fase"], passo, fork)
        if "soglie" in self.cfg.get("numerica",{}):
            cfg = json.loads((d.parents[1]/"config.json").read_bytes())
            esigi(pn.seme==cfg["seme"]==self.cfg["seme"] and calendario(cfg)==calendario(self.cfg)
                  and cfg.get("numerica",{}).get("soglie")==self.cfg["numerica"]["soglie"]
                  and passo<=calendario(cfg)["totale"],"seme, soglie o calendario")
        reg = d.parents[1]/"consumati.tsv"
        controlla(reg)
        if storico or (bivio and self.cfg.get("numerica",{}).get("scientifico")):
            esigi(not (storico and bivio) and limite_ripresa is None,"lettura immutabile")
            verifica_prefisso(d,x,pn,fork)
        elif limite_ripresa is not None:
            from . import registri_tecnici
            esigi(not bivio, "ripresa e bivio simultanei")
            registri_tecnici.verifica(reg.parent,pn,fase,passo,digest,x,limite_ripresa,fork)
        else:
            esigi(x["prefisso"] == P.sha256_text(testo) and
                  (reg.read_bytes().startswith(testo.encode()) if bivio else reg.read_bytes()==testo.encode()),
                  "prefisso o cursore")
        if not bivio:
            confronto(self.inv, x["inventario"], "inventario")
            confronto(self.fissi, x["fissi"], "fissi")
        s = torch.load(d/"stato.pt", weights_only=True, mmap=True, map_location="cpu")
        self.importa(s, passo, bivio)
        confronto(x["firma"], self.confine(passo, bivio), "ripristino")
        return x


def verifica_prefisso(d,x,pn,bivio):
    run = d.parents[1]
    fase,n = x["fase"],x["passo"]
    offset = bivio if fase=="R2" else 0
    testo = prefisso(pn,fase,n,bivio).encode()
    for f in ("passi.jsonl","consumati.tsv"):
        controlla(run/f)
    righe = (run/"passi.jsonl").read_bytes().splitlines(keepends=True)[:n-offset]
    esigi(len(righe)==n-offset and sha256(b"".join(righe)).hexdigest()==x["extra"]["passi"] and
          (run/"consumati.tsv").read_bytes().startswith(testo) and sha256(testo).hexdigest()==x["prefisso"]
          and all(json.loads(r)["ids"]==list(pn.lotti[i]) and json.loads(r)["passo"]==i
                  for i,r in enumerate(righe,offset)),"prefisso storico")
