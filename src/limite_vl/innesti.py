"""Transizioni delle copie. L'ordine originale sopravvive all'inserimento per nome."""
import random

import numpy as np
import torch

from . import architetture as A, memoria as M, stato_tecnico as ST
from .recupero_c3 import esigi


def semi(seme):
    random.seed(seme)
    np.random.seed(seme)
    torch.manual_seed(seme)


def aggiunte(v):
    xy,gate = M.VARIANTI.get(v,(False,False))
    return {f"readers.{i}.{n}" for i in M.SITI for n,ok in (("u.weight",xy),("w",gate)) if ok}


def innesta(m,cfg):
    v = cfg["variante"]
    nuovi = aggiunte(v)
    prima = ST.firma(m.adapter_state_dict())
    r = ST.firma(ST.rng())
    esigi(m.config.variante in (None,"M0") and not nuovi.intersection(prima)
          and cfg["via"]==A.via(v) and bool(m.sites)==(v in M.VARIANTI), "origine del lettore")
    m.config.variante = v
    if m.sites:
        xy, gate = M.opzioni(cfg)
        m.config.scala_lettori = "rms"
        m.config.coordinate_chiavi, m.config.gate_dinamico = xy, gate
        for reader in m.readers.values():
            reader.scala_lettori = "rms"
            reader.aggiungi(xy,gate)
    M.verifica_scala(m,cfg)
    M.verifica_scala(m,{k:x for k,x in vars(m.config).items() if x is not None})
    ST.confronto(r,ST.firma(ST.rng()),"RNG all'innesto")
    dopo = m.adapter_state_dict()
    esigi(set(dopo)==set(prima)|nuovi and all(dopo[n].dtype==torch.float32 and
          not torch.count_nonzero(dopo[n]) for n in nuovi),"chiavi nuove")
    ST.confronto(prima,ST.firma({n:p for n,p in dopo.items() if n not in nuovi}),"eredità")
    return nuovi


def estendi(st,s,nuovi):
    """C conserva persino i passi locali diversi dal cursore globale."""
    corrente = dict(s,master={},gruppi={})
    aperti = [n for n in st.master.pesi if st.gruppi[n]!="siglip2"]
    esigi([n for n in aperti if n not in nuovi]==list(s["master"]) and nuovi==set(aperti)-set(s["master"]),
          "ordine dei master al bivio")
    for n in aperti:
        corrente["master"][n] = st.master.pesi[n].detach() if n in nuovi else s["master"][n]
    for k,g in s["gruppi"].items():
        nomi = st.nomi[k]
        esigi([[n for n in ns if n not in nuovi] for ns in nomi]==g["nomi"] and
              list(g["stati"])==sum(g["nomi"],[]),"associazione momenti "+k)
        stati = {n:({} if n in nuovi else g["stati"][n]) for n in sum(nomi,[])}
        corrente["gruppi"][k] = dict(g,nomi=nomi,stati=stati)
    return corrente


def passa(st,cfg,device,pn,consumati):
    f = cfg["tratto"]
    v = cfg["variante"]
    g = A.genitore(v,f)
    padre = st.cfg
    esigi(A.politica(cfg) == A.politica(padre), "politica al bivio")
    limite = A.LIMITI[g["fase"]]
    esigi(padre["tratto"]==g["fase"] and padre["variante"]==g["variante"] and
          all(cfg[k]==padre[k] for k in ("via","cpu","dati")) and pn.seme==padre["seme"]
          and consumati==ST.prefisso(pn,padre["fase"],limite,2),"origine, piano o cursore")
    s = st.contenuto(limite)
    esigi(all(p.grad is None for p in st.master.pesi.values()),"gradienti pendenti")
    m = st.model
    ereditati = ST.firma(m.adapter_state_dict())
    nuovi = innesta(m,cfg) if v!=g["variante"] else set()
    M.verifica_scala(m,cfg)
    if f=="B":
        semi(cfg["seme"])
    altro = ST.Stato(st.trainer,m,cfg,device)
    if f=="C":
        esigi(padre["seme"]==cfg["seme"] and padre["numerica"]==cfg["numerica"],"orologi B/C")
        trasferito = estendi(altro,s,nuovi)
        atteso = ST.firma(trasferito)
        altro.importa(trasferito,limite,True)
        ST.confronto(atteso,ST.firma(altro.contenuto(limite,True)),"eredità di B")
    inizio = altro.contenuto(0 if f=="B" else limite)
    for k,g in inizio["gruppi"].items():
        for n,momenti in g["stati"].items():
            if f=="B" or k=="siglip2" or n in nuovi:
                esigi(not momenti,"momenti anticipati "+n)
            else:
                esigi(bool(momenti),"momenti mancanti "+n)
    ST.confronto(ereditati,ST.firma({n:p for n,p in m.adapter_state_dict().items() if n not in nuovi}),
                 "collegamenti al bivio")
    return altro
