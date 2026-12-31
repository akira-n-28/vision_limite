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


VARIANTI = {"M0": (False, False), "Mxy": (True, False), "Mg": (False, True),
            "Mxyg": (True, True), "Mxyg-B": (True, True), "Mxyg-C": (True, True)}
OPZIONI = ("coordinate_chiavi", "gate_dinamico")


def opzioni(cfg):
    xy, gate = flags = tuple(cfg.get(k, False) for k in OPZIONI)
    if any(type(x) is not bool for x in flags):
        raise ValueError("opzioni dei lettori non booleane")
    v = cfg.get("variante")
    if any(flags) or v is not None and v not in ("C3", "Diretto"):
        if (not cfg.get("memoria") or cfg.get("scala_lettori") != "rms"
                or type(v) is not str or VARIANTI.get(v) != flags):
            raise ValueError("variante Memoria incompatibile")
    elif v is not None:
        rami = cfg.get("rami_ausiliari", cfg.get("vision_aux"))
        if cfg.get("memoria") or bool(rami) != (v == "C3"):
            raise ValueError("via incompatibile con la variante")
    return xy, gate


def verifica_scala(model, cfg):
    flags = opzioni(cfg)
    if (cfg.get("variante") != model.config.variante or
            any((r.u is not None, r.w is not None) != flags for r in model.readers.values())):
        raise ValueError("variante dei lettori diversa dalla configurazione")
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
    def __init__(self, width, linear, heads=10, kv_heads=2, *, scala_lettori=None, coordinate_chiavi=False, gate_dinamico=False):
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

        self.u = self.w = None
        self.aggiungi(coordinate_chiavi, gate_dinamico)

    def aggiungi(self, coordinate_chiavi, gate_dinamico):
        if self.u is not None or self.w is not None:
            raise ValueError("estensione duplicata")
        if (coordinate_chiavi or gate_dinamico) and self.scala_lettori != "rms":
            raise ValueError("estensioni solo con RMS")
        # Il costruttore su meta non estrae numeri casuali.
        if coordinate_chiavi:
            self.u = type(self.k)(10, self.k.out_features, bias=False, device="meta")
            self.u.weight = nn.Parameter(self.k.weight.new_zeros(self.k.out_features, 10))
            self.u.matmul = self.k.matmul
        if gate_dinamico:
            self.w = nn.Parameter(self.q.weight.new_zeros(self.q.in_features))

    @property
    def prodotti(self):
        return "qkvou" if self.u is not None else "qkvo"

    @property
    def scala(self):
        return self.scala_lettori or ("rms" if self in _tecnici.get() else "originale")

    def heads(self, x, normalize=True):
        t = x.unflatten(-1,(-1,self.dim)).transpose(1,2)
        return (rms(t) if normalize else t).to(torch.bfloat16 if self.q.matmul=="bf16" else torch.float32)

    def project(self, z, xy=None):
        x = rms(z)
        k = self.k(x)
        if self.u is not None:
            if xy is None or xy.shape != (*z.shape[:2], 10) or xy.dtype != torch.float32:
                raise ValueError("coordinate delle chiavi")
            k = k.float() + self.u(xy).float()
        return self.heads(k), self.heads(self.v(x),False)

    def gate(self, normalized):
        with torch.autocast(device_type=normalized.device.type, enabled=False):
            return 2 * torch.sigmoid(F.linear(normalized, self.w[None]))

    def forward(self, h, kv, mask):
        normalized = rms(h)
        q = self.heads(self.q(normalized))
        k,v = kv
        # Anche con backend privi di supporto alle righe interamente escluse:
        # una cella fittizia per quelle sole query, annullata prima del residuo.
        valid = mask.any(-1,keepdim=True)
        allowed = mask | (~valid & (torch.arange(k.size(2),device=k.device)==0))
        y = F.scaled_dot_product_attention(q,k,v,attn_mask=allowed[:,None],dropout_p=0.,
                                           is_causal=False,enable_gqa=True)
        branch = self.o(y.transpose(1,2).flatten(2).float())
        residual = self.alpha.tanh() * branch.float()
        if self.w is not None:
            residual = residual * self.gate(normalized)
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


def coordinate(h, w, device):
    def asse(n):
        u = 2 * (torch.arange(n, device=device, dtype=torch.float32) + .5) / n - 1
        a = torch.pi * u
        return torch.stack((u, a.sin(), a.cos(), (2*a).sin(), (2*a).cos()), -1)
    x, y = asse(w), asse(h)
    return torch.cat((x.expand(h, w, 5), y[:, None].expand(h, w, 5)), -1).flatten(0, 1)


def bank(owner, features, lengths, layout, rows, grids=None):
    counts = [n//4 for n in lengths]
    pieces = iter(features.split(counts))
    padded = [next(pieces) if start>=0 else features[:0] for start,_,_ in rows]
    z = nn.utils.rnn.pad_sequence(padded,batch_first=True)
    cells = torch.arange(z.size(1),device=z.device)<z.new_tensor([len(p) for p in padded])[:,None]
    # Le griglie sono già nell'ordine ripristinato da _encode_checked.
    args = ()
    if owner.config.coordinate_chiavi:
        if grids is None or [h*w for h,w in grids] != lengths:
            raise ValueError("griglie mancanti o diverse")
        coords = iter(coordinate(h//2, w//2, z.device) for h,w in grids)
        empty = z.new_empty((0,10), dtype=torch.float32)
        args = (nn.utils.rnn.pad_sequence([next(coords) if s>=0 else empty for s,_,_ in rows],
                                          batch_first=True),)
    return Bank(owner,{s:m.project(z,*args) for s,m in owner.readers.items()},cells,layout)
