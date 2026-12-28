"""Politica candidata v1. Un turno, sistema originale, nessun prefill."""
import re

import numpy as np

from . import pilota1_dati as dati, processing as pr
from .recupero_c3 import esigi

STOP = "<|endoftext|>"
VISIVI = {pr.VISION_START_ID,pr.VISION_END_ID,pr.IMAGE_PAD_ID}


def messaggi(r):
    domanda,vis,rag = r["domanda"],r["risposta"],r["reasoning_content"]
    esigi(domanda and vis and not any(t in rag+vis for t in (*pr.THINK_TOKENS,STOP)),"tag nel record")
    esigi((r["fonte"]=="testo")==(r["png"] is None),"modalità")
    utente = (dict(role="user",content=domanda) if r["png"] is None else dati.messaggi(domanda)[0])
    risposta = (dict(role="assistant",content=vis,reasoning_content=rag) if rag else
                dict(role="assistant",content=pr.F1_PREFILL+vis))
    return [utente,risposta]


def prepara(proc,r,im=None,generazione=False):
    esigi((im is None)==(r["png"] is None),"immagine inattesa")
    msg = messaggi(r)
    return proc.encode(msg[:1] if generazione else msg, [] if im is None else [im],
                       max_patches=None if im is None else pr.exact_patches(im.height,im.width),
                       add_generation_prompt=generazione)


def separa(testo):
    esigi(testo.endswith(STOP) and all(testo.count(t)==1 for t in (*pr.THINK_TOKENS,STOP)),"chiusure")
    m = re.fullmatch(r"<think>(.*?)</think>(.+)",testo.removesuffix(STOP),re.S)
    esigi(m and "\\boxed" not in m[1],"struttura o conclusione interna")
    return m.groups()


def voto(testo,r):
    rag,vis = separa(testo)
    if r["reasoning_content"]:
        box = re.fullmatch(r"\\boxed\{(-?\d+(?:/[1-9]\d*)?)\}",vis)
        esigi(box and rag.strip(),"conclusione non univoca")
    else:
        esigi(not rag and "\\boxed" not in vis,"risposta breve")
    return dict(formato=True,visibile=vis,corretto=vis==r["risposta"])


def controlla(e,prompt,target,testo):
    esigi(target.count(pr.EOS_ID)==1 and target[-1]==pr.EOS_ID and
          e.input_ids.tolist()==prompt.input_ids.tolist()+target and
          (prompt.labels==pr.IGNORE).all() and e.labels.tolist()==[pr.IGNORE]*len(prompt)+target and
          len(prompt)>0 and np.count_nonzero(e.labels[1:]!=pr.IGNORE)==len(target),"prefisso, label, shift o EOS")
    esigi(e.memory_start==prompt.memory_start and e.grids==prompt.grids and
          len(e.patches)==int(not testo) and all(np.array_equal(a,b) for a,b in
          zip(e.patches,prompt.patches,strict=True)),"immagini")
    if testo:
        esigi(not e.grids and e.memory_start is None and not VISIVI.intersection(e.input_ids.tolist()),"testo puro")


def verifica(proc,r,im):
    e,p = prepara(proc,r,im),prepara(proc,r,im,True)
    msg = messaggi(r)
    res,n = proc.render(msg)
    rag,vis = r["reasoning_content"],r["risposta"]
    parti = ["<think>",rag,"</think>",vis]
    esigi(n==int(im is not None) and res[-1]["content"]=="".join(parti),"render")
    ids = [proc.tokenizer(x,add_special_tokens=False)["input_ids"] for x in parti]
    target = sum(ids,[])+[pr.EOS_ID]
    esigi(ids[0]==[151665] and ids[2]==[151666],"delimitatori")
    controlla(e,p,target,im is None)
    testo = proc.tokenizer.decode(target,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    esigi(testo=="".join(parti)+STOP and voto(testo,r)["corretto"],"decodifica")
    return e,dict(prompt=len(p),svolgimento=len(ids[1]),risposta=len(ids[3]),delimitatori=2,eos=1,
                  utili=len(target),lunghezza=len(e),patch=sum(map(len,e.patches)),
                  griglie=[list(x) for x in e.grids],banca=e.memory_start),target


def controlla_lotto(batch,examples):
    width = max(map(len,examples))
    pos = 0
    for j,e in enumerate(examples):
        pad = width-len(e)
        esigi(batch["input_ids"][j].tolist()==e.input_ids.tolist()+[pr.EOS_ID]*pad and
              batch["labels"][j].tolist()==e.labels.tolist()+[pr.IGNORE]*pad and
              batch["position_ids"][j].tolist()==list(range(width)),"riga o padding")
        if "memory_layout" in batch:
            atteso = [-1,0,0] if not e.patches else [e.memory_start,len(e),0]
            esigi(batch["memory_layout"][j].tolist()==atteso,"banca adiacente")
        else:
            esigi(e.memory_start is None,"banca mancante")
        for patch,grid in zip(e.patches,e.grids,strict=True):
            mask = batch["pixel_attention_mask"][pos]
            esigi(batch["spatial_shapes"][pos].tolist()==list(grid) and
                  mask.tolist()==[1]*len(patch)+[0]*(len(mask)-len(patch)) and
                  np.array_equal(batch["pixel_values"][pos,:len(patch)].numpy(),patch),"associazione pixel")
            pos += 1
    esigi(pos==len(batch.get("pixel_values",[])) and (pos or "memory_layout" not in batch),"immagini spurie")


def confronta(a,b):
    esigi([(r["id"],r["target"],r["utili"]) for r in a]==
          [(r["id"],r["target"],r["utili"]) for r in b],"ordine, target o denominatore")


def visione_utile(gruppi,righe):
    esigi(all(any(righe[j]["patch"] and righe[j]["utili"]>0 for j in g) for g in gruppi),"microbatch solo testo")
