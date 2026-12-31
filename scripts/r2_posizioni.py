"""Solo SigLIP2 tecnico con torre aperta. Il padding rimane nel grafo di Torch."""
from contextlib import contextmanager, nullcontext
import inspect
from functools import partial

import torch
from torch.nn import functional as F
from transformers.models.siglip2.modeling_siglip2 import Siglip2VisionEmbeddings

from backward_matematica import pesi
from limite_vl.provenance import sha256_text
from limite_vl.recupero_c3 import esigi

NATIVO = Siglip2VisionEmbeddings.resize_positional_embeddings
SORGENTE = "68f911bfd61655d9c59652efe73960376dd3ec2f78988c229b179e51d73b55d4"
TABELLA = "vision.embeddings.position_embedding.weight"


def nativa(x, forma):
    return F.interpolate(x, size=forma, mode="bilinear", align_corners=False, antialias=True)


def trasposta(g):
    # Coefficienti costanti, indipendenti dai dati. Nessuna attivazione lascia il device.
    with torch.autocast(g.device.type, enabled=False):
        precisione = torch.get_float32_matmul_precision()
        try:
            if precisione != "highest":
                torch.set_float32_matmul_precision("highest")
            esigi(not torch.backends.cuda.matmul.allow_tf32, "TF32")
            h, w = [pesi(16, n, "cpu").to(device=g.device, dtype=torch.float32) for n in g.shape[-2:]]
            t = h.T @ g.float()
            dx = t @ w
            esigi(t.dtype == dx.dtype == torch.float32, "prodotti FP32")
            return dx
        finally:
            if precisione != "highest":
                torch.set_float32_matmul_precision(precisione)


class Bilineare(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, forma, osserva):
        esigi(x.shape[-2:] == (16,16) and x.dtype in (torch.float32,torch.bfloat16), "tabella")
        ctx.dtype, ctx.osserva = x.dtype, osserva
        y = nativa(x, forma)
        if osserva is not None:
            osserva.update(x=x.detach(), y=y.detach())
        return y

    @staticmethod
    def backward(ctx, dy):
        fp32 = trasposta(dy)
        dx = fp32.to(ctx.dtype)
        if ctx.osserva is not None:
            ctx.osserva.update(dy=dy.detach(), fp32=fp32.detach(), dx=dx.detach())
        return dx, None, None


def ridimensiona(positional_embeddings, spatial_shapes, max_length, *, tracce=None, forme=None):
    tab = positional_embeddings
    c = tab.shape[-1]
    out = tab.new_empty((len(spatial_shapes), max_length, c))
    x = tab.permute(2,0,1).unsqueeze(0)
    if x.device.type == "cpu":
        x = x.float()
    for i, shape in enumerate(spatial_shapes):
        h,w = shape.tolist()
        esigi(h > 0 and w > 0 and h*w <= max_length, "dimensioni SigLIP2")
        evento = {} if tracce is not None else None
        y = Bilineare.apply(x,(h,w),evento)
        if forme is not None:
            esigi(y.is_cuda and y.grad_fn.name()=="BilineareBackward" and torch.are_deterministic_algorithms_enabled()
                  and not torch.is_deterministic_algorithms_warn_only_enabled(),"grafo CUDA")
            forme.append((h,w))
        if evento is not None:
            evento.update(nodo=y.grad_fn.name())
            tracce.append(evento)
        r = y.reshape(c,h*w).transpose(0,1).to(tab.dtype)
        out[i,:h*w] = r
        out[i,h*w:] = r[0]
    if tracce is not None:
        with torch.no_grad():
            atteso = NATIVO(tab, spatial_shapes, max_length)
            esigi(identici(atteso,out), "forward con padding")
    return out


def identici(x,y):
    return (x.shape == y.shape and x.dtype == y.dtype and
            torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8)))


@contextmanager
def stretta(model, tracce=None, forme=None, *, gia_stretta=False):
    from backward_lotto import stretta as determinismo
    mod = model.vision.embeddings
    nome = "resize_positional_embeddings"
    esigi(isinstance(mod,Siglip2VisionEmbeddings) and model.training and mod.position_embedding.weight.requires_grad
          and nome not in vars(mod) and getattr(mod,nome) is NATIVO, "istanza SigLIP2 aperta")
    if gia_stretta:
        esigi(torch.are_deterministic_algorithms_enabled() and
              not torch.is_deterministic_algorithms_warn_only_enabled(),"determinismo iniziale")
    with nullcontext() if gia_stretta else determinismo():
        setattr(mod,nome,partial(ridimensiona,tracce=tracce,forme=forme))
        try:
            yield
        finally:
            delattr(mod,nome)
            esigi(getattr(mod,nome) is NATIVO, "ripristino SigLIP2")


def sorgente():
    h = sha256_text(inspect.getsource(NATIVO))
    esigi(h==SORGENTE,"metodo Transformers inatteso")
    return h
