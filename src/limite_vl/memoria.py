"""Lettura esterna dopo il residuo del blocco. Nessuno stato tra richieste."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

SITI = (3,15,27,39)


_tecnici = ContextVar("lettori_rms", default=frozenset())


@contextmanager
def calibrazione(model, modo):
    """Override locale alle copie tecniche. Nessuno stato nel modello o nella ricetta."""
    if modo not in ("originale", "rms") or tuple(model.readers) != tuple(map(str, SITI)):
        raise ValueError("calibrazione Memoria")
    readers = frozenset(model.readers.values())
    if any(r.scala_lettori not in (None, modo) for r in readers):
        raise ValueError("override in conflitto con scala_lettori")
    token = _tecnici.set((_tecnici.get() - readers) | (readers if modo == "rms" else frozenset()))
    try:
        yield
    finally:
        _tecnici.reset(token)


def scala_rms(reader):
    return reader.scala == "rms"


def scala(cfg):
    """Assenza storica = originale. Un null esplicito non è un valore."""
    if "scala_lettori" not in cfg:
        return "originale"
    v = cfg["scala_lettori"]
    if not cfg.get("memoria") or type(v) is not str or v not in ("originale", "rms"):
        raise ValueError("scala_lettori incompatibile")
    return v


def verifica_scala(model, cfg):
    attesa = scala(cfg)
    if any(r.scala != attesa for r in model.readers.values()):
        raise ValueError("scala dei lettori diversa dalla configurazione")


def siti(value):
    if value is None:
        return ()
    if (type(value) is not list or any(type(i) is not int for i in value)
            or tuple(value)!=SITI):
        raise ValueError(f"siti Memoria: attesi {SITI}")
    return SITI


def rms(x):
    y = x.float()
    return y*torch.rsqrt(y.square().mean(-1,keepdim=True)+1e-6)


class Reader(nn.Module):
    def __init__(self, width, linear, heads=10, kv_heads=2, *, scala_lettori=None):
        super().__init__()
        if width%heads or heads%kv_heads:
            raise ValueError("dimensioni teste GQA")
        if scala_lettori is not None:
            scala(dict(memoria=True, scala_lettori=scala_lettori))
        self.scala_lettori = scala_lettori
        self.dim = width//heads
        self.q = linear(width,width,bias=False)
        self.k = linear(width,self.dim*kv_heads,bias=False)
        self.v = linear(width,self.dim*kv_heads,bias=False)
        self.o = linear(width,width,bias=False)
        self.alpha = nn.Parameter(torch.zeros((),dtype=torch.float32))

    @property
    def scala(self):
        return self.scala_lettori or ("rms" if self in _tecnici.get() else "originale")

    def heads(self, x, normalize=True):
        t = x.unflatten(-1,(-1,self.dim)).transpose(1,2)
        return (rms(t) if normalize else t).to(torch.bfloat16 if self.q.matmul=="bf16" else torch.float32)

    def project(self, z):
        x = rms(z)
        return self.heads(self.k(x)), self.heads(self.v(x),False)

    def forward(self, h, kv, mask):
        q = self.heads(self.q(rms(h)))
        k,v = kv
        # Anche con backend privi di supporto alle righe interamente escluse:
        # una cella fittizia per quelle sole query, annullata prima del residuo.
        valid = mask.any(-1,keepdim=True)
        allowed = mask | (~valid & (torch.arange(k.size(2),device=k.device)==0))
        y = F.scaled_dot_product_attention(q,k,v,attn_mask=allowed[:,None],dropout_p=0.,
                                           is_causal=False,enable_gqa=True)
        branch = self.o(y.transpose(1,2).flatten(2).float())
        residual = self.alpha.tanh() * branch.float()
        if scala_rms(self):
            # modeling importa memoria all'avvio.
            from .modeling import reinjection_sum
            return torch.where(valid, reinjection_sum(h, residual, "rms"), h)
        return torch.where(valid, (h.float() + residual).to(h.dtype), h)


@dataclass(frozen=True)
class Bank:
    owner: object
    kv: dict
    cells: torch.Tensor
    layout: torch.Tensor

    def visibility(self, ids, past):
        # Indici fisici prima di aggiornare la cache nativa, poi coordinate logiche.
        offset = 0 if past is None else past.get_seq_length()
        start,end,left = self.layout.unbind(1)
        pos = offset+torch.arange(ids.size(1),device=ids.device)-left[:,None]
        visible = (pos>=start[:,None]) & ((end<0)[:,None] | (pos<end[:,None]))
        return visible[:,:,None] & self.cells[:,None,:]


def bank(owner, features, lengths, layout, rows):
    counts = [n//4 for n in lengths]
    pieces = iter(features.split(counts))
    padded = [next(pieces) if start>=0 else features[:0] for start,_,_ in rows]
    z = nn.utils.rnn.pad_sequence(padded,batch_first=True)
    cells = torch.arange(z.size(1),device=z.device)<z.new_tensor([len(p) for p in padded])[:,None]
    return Bank(owner,{s:m.project(z) for s,m in owner.readers.items()},cells,layout)
