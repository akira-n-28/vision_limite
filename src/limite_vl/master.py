"""Associazione per identità fra lo stato del forward e l'unico stato ottimizzato."""
from collections import defaultdict

import torch


def inventario(model, fase):
    model.check_tied()
    lm = model.language_model
    if lm.get_input_embeddings().weight is not lm.lm_head.weight:
        raise ValueError("testa separata")
    alias = defaultdict(list)
    for n, p in model.named_parameters(remove_duplicate=False):
        alias[id(p)].append(n)
    out = {}
    aperti = model.adapter_parameter_names().copy()
    if fase != "R0":
        aperti.update("language_model."+n for n, _ in lm.named_parameters())
    if fase == "R2":
        for n, _ in model.vision.named_parameters():
            if n.startswith(("embeddings.", "post_layernorm.")) or (
                    n.startswith("encoder.layers.") and int(n.split(".")[2]) <= 24):
                aperti.add("vision."+n)
    for n, p in model.named_parameters():
        categoria = ("gate" if "gate" in n or n.endswith(".alpha") else "tabella" if "embed" in n
                     else "norma" if "norm" in n else "matrice" if p.ndim == 2 else "altro")
        out[n] = dict(alias=alias[id(p)], forma=list(p.shape), elementi=p.numel(), dtype=str(p.dtype),
                      aperto=p.requires_grad, categoria=categoria)
    if {n for n, d in out.items() if d["aperto"]} != aperti:
        raise ValueError("inventario degli aperti")
    return out


class Master:
    def __init__(self, named):
        self.lavoro = dict(named)
        if len(self.lavoro) != len(named) or len({id(p) for _, p in named}) != len(named):
            raise ValueError("alias duplicato")
        self.pesi = {}
        for n, p in named:
            if not p.requires_grad or p.dtype not in (torch.float32, torch.bfloat16, torch.float16):
                raise ValueError(n)
            self.pesi[n] = p if p.dtype == torch.float32 else torch.nn.Parameter(p.detach().float())

    @torch.no_grad()
    def accumula(self):
        # Il singolo backward ha già arrotondato il gradiente. Solo la somma successiva è FP32.
        for n, p in self.lavoro.items():
            m = self.pesi[n]
            if p is not m and p.grad is not None:
                if m.grad is None:
                    m.grad = p.grad.float()
                else:
                    m.grad.add_(p.grad)
                p.grad = None

    @torch.no_grad()
    def ricopia(self):
        for n, p in self.lavoro.items():
            if p is not self.pesi[n]:
                p.copy_(self.pesi[n])

    def campione(self):
        # I primi 2048 punti a passo costante per tensore, anche su tabelle e norme.
        return {n:m.detach().reshape(-1)[::max(1, m.numel()//2048)][:2048] for n, m in self.pesi.items()}

    def prima(self, gruppi, *, campiona=True, apertura=False):
        presenti = {n:m.grad for n, m in self.pesi.items() if m.grad is not None}
        norme = torch.stack(torch._foreach_norm(list(presenti.values()))).tolist() if presenti else []
        norm = dict(zip(presenti, norme))
        if apertura:
            from math import isfinite
            from .memoria import SITI
            alpha = {f"readers.{i}.alpha" for i in SITI}
            if not (norm.keys()==gruppi.keys()==self.pesi.keys() and set(gruppi.values())=={"normuon","adamw"}
                    and alpha <= norm.keys() and all(gruppi[n]=="adamw" and self.pesi[n].item()==0 for n in alpha)
                    and all(isfinite(x) and (n in alpha or x==0 and not torch.count_nonzero(presenti[n]))
                            for n,x in norm.items())):
                raise ValueError("apertura non valida")
        for g in set(gruppi.values()):
            if apertura and g=="normuon":
                continue
            if not any(norm.get(n, 0) > 0 for n, k in gruppi.items() if k == g):
                raise ValueError("gradiente assente o nullo "+g)
        if "siglip2" in gruppi.values():
            for modulo in ("embeddings", "post_layernorm", *(f"encoder.layers.{i}" for i in range(25))):
                if not any(x > 0 and n.startswith("vision."+modulo+".") for n, x in norm.items()):
                    raise ValueError("gradiente torre "+modulo)
        return norm, {n:t.clone() for n, t in self.campione().items()} if campiona else {}

    def variazioni(self, prima):
        valori = []
        for n, a in self.campione().items():
            b = prima[n]
            cast = self.lavoro[n].dtype
            x, y = a.to(cast).float(), b.to(cast).float()
            valori.append(torch.stack([b.norm(), (a-b).norm(), y.norm(), (x-y).norm(),
                                       ((a != b) & (x == y)).sum().float(), (x != y).sum().float()]))
        return dict(zip(self.pesi, torch.stack(valori).tolist()))


def taglia(named,gruppi,soglie):
    """L2 su tutti i master di ciascun blocco, una volta per parametro."""
    blocchi = defaultdict(list)
    if len(named)!=len(gruppi) or {n for n,_ in named}!=set(gruppi) or len({id(p) for _,p in named})!=len(named):
        raise ValueError("copertura o alias")
    for n,p in named:
        if not p.requires_grad or p.dtype!=torch.float32:
            raise ValueError("master inattivo "+n)
        k = gruppi[n]
        blocchi["collegamenti" if k in ("adamw","normuon") else k].append(p)
    out,norme = {},[]
    for k,params in blocchi.items():
        soglia = soglie[k]
        if soglia<=0 or not any(p.grad is not None for p in params):
            raise ValueError("blocco inattivo "+k)
        norma = torch.nn.utils.clip_grad_norm_(params,soglia,error_if_nonfinite=True)
        c = float(torch.clamp(soglia/(norma+1e-6),max=1.))
        out[k] = dict(norma=float(norma),coefficiente=c,attivo=c<1.)
        norme.append(norma)
    return torch.stack(norme).norm(),out
