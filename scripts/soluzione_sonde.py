"""Interventi H,L locali. I rami ricostruiscono la cache da zero."""
from contextlib import ExitStack
from collections import defaultdict
import os
import re
import time

import torch
from limite_vl import esplicita
import soluzione_libera as B
from soluzione_piano import V, C, PR, Z, P, esigi
from sviluppo_piano import G


RIGA = re.compile(r"[ \t]*([am])\s*=\s*(.+?),\s*so\s+([fg])\s*\(\s*x\s*\)\s*=\s*(\S.*)")


def taglio(ids,decode):
    """Primo delimitatore osservabile, senza leggere oltre l'ID corrente."""
    for j in range(1,min(256,len(ids))+1):
        s = decode(ids[:j])
        if "\n" not in s:
            continue
        righe = s.split("\n")
        viste = {}
        for n,r in enumerate(righe[:-1]):
            match = RIGA.fullmatch(r)
            if not match:
                continue
            k,_,f,_ = match.groups()
            if k in viste or f in viste.values() or len(re.findall(r"\b[fg]\s*\(x\)\s*=",r))!=1:
                return None,"ambiguo"
            viste[k] = f
            if len(viste)==2:
                if any(z.strip() for z in righe[n+1:]):
                    return None,"oltre"
                return j,"taglio"
    return None,"assente"


def riferimento(k):
    g = V.G.da_specifica(k["specifica"])
    op = k["operazione"]
    ris = C.risposte(g,op)
    C.verifica_risposte(g,op,ris)
    comp = ris["C"]
    est = esplicita.estendi(g,comp)
    esplicita.verifica(g,op,True,comp,est)
    return dict(rc=comp,re=est)


def segmenti(tok,k):
    ref = riferimento(k)
    pref = ref["rc"].split("Setting ")[0]
    out = {}
    for c,s in ref.items():
        end = s.index(", discriminant")
        start = s.index("Setting ")
        poly = s.index(" gives ")+7
        ids = tok.encode(s,add_special_tokens=False)
        decode = lambda x:tok.decode(x,skip_special_tokens=False)
        t,motivo = taglio(ids,decode)
        esigi(t and decode(ids[:t])==pref and decode(ids)==s,"prefisso riferimento "+motivo)
        # Intervalli di caratteri [inizio,fine), token interi. Per i coefficienti
        # si marcano i token che intersecano segno, cifre o barra della frazione.
        spans = [(poly+m.start(1),poly+m.end(1)) for m in re.finditer(r"\((-?[\d/]+)\)",s[poly:end])]
        esigi(len(spans)==3,"coefficienti")
        righe = []
        a = len(pref)
        for j in range(t,len(ids)):
            b = len(decode(ids[:j+1]))
            esigi(a<b<=end,"confine discriminante")
            zona = "inserto" if a<start else "prosa" if b<=poly else "polinomio"
            coeff = [n for n,(x,y) in zip("abd",spans) if x<b and y>a]
            righe.append(dict(pos=j+1,token=ids[j],testo=s[a:b],inizio=a,fine=b,zona=zona,coeff=coeff))
            a = b
            if a==end:
                break
        esigi(a==end and 0<len(righe)<=128,"segmento")
        out[c] = dict(t=t,prefisso=ids[:t],risposta=s,intervalli=righe)
    esigi(out["rc"]["prefisso"]==out["re"]["prefisso"] and
          [u["token"] for u in out["rc"]["intervalli"]]==
          [u["token"] for u in out["re"]["intervalli"] if u["zona"]!="inserto"],"riga comune")
    return out


def contrasti(y):
    a,b,c,d = [y[s] for s in ("00","01","10","11")]
    return dict(L1=d-c,L0=b-a,H0=c-a,interazione=(d-c)-(b-a))


def somme(lp,righe):
    esigi(len(lp)==len(righe)>0,"denominatore")
    v = defaultdict(list)
    for x,r in zip(lp,righe):
        v["tutto"].append(x)
        v[r["zona"]].append(x)
        if r["zona"] in ("prosa","polinomio"):
            v["comune"].append(x)
        if r["coeff"]:
            v["coefficienti"].append(x)
            v[r["coeff"][0]].append(x)
    return {n:dict(somma=sum(z),n=len(z),media=sum(z)/len(z)) for n,z in v.items()}


def firma_kv(cache):
    return C.impronta([[G.tensore(t) for t in (l.keys,l.values)] for l in cache.layers])


def residuo(pref,originale):
    esigi(0<len(pref)<=256 and originale[:len(pref)]==pref and PR.EOS_ID not in pref,"prefisso estraneo")
    return 3072-len(pref)


def verifica_traccia(traccia,n,t,ramo):
    esigi(len(traccia)>t and all(offset==(0 if j==0 else n+j-1) and
          bit==int(ramo[int(j>=t)]) for j,(offset,bit) in enumerate(traccia)),"scarto a t")


def ramo_cache(m,b,pref,target,ramo,*,controllo=False,autonomo=False,libero=False,tecnico=False):
    """j=0 è il prefill. j=t consuma l'ultimo ID del prefisso e predice target[0]."""
    t = len(pref)
    n = b["input_ids"].size(1)
    esigi(t>0 and target and m._bank is None and b["attention_mask"].all() and not m.training,"inizio")
    esigi(not libero or autonomo and ramo=="10" and not tecnico,"continuazione")
    vis = not (tecnico and ramo=="00")
    start = int(b["memory_layout"][0,0])
    cells = int(b["pixel_attention_mask"].sum())//4
    siti = list(m.readers)
    esigi(siti==["3","15","27","39"],"siti")
    trace,letture,logp,impronte,nuovi = [],[],[],[],[]
    bank = past = kv = first = None
    bit = j = 0

    def prima(reader,args):
        h,kv_site,mask = args
        esigi(reader is m.readers[siti[len(letture)]] and m._bank.owner is m and
              (bank is None or bank is m._bank) and kv_site is m._bank.kv[siti[len(letture)]] and
              mask.shape==(1,1 if j else n,cells) and
              (mask.all() if j else not mask[:,:start].any() and mask[:,start:].all()),"banco o visibilità")
        letture.append(reader)
        if not bit:
            return h,kv_site,torch.zeros_like(mask)

    def dopo(reader,args,out):
        esigi(torch.isfinite(out).all() and (bit or not args[2].any() and torch.equal(args[0],out)),"lettore spento")

    limite = 3072-t if libero else len(target)
    inizio = time.perf_counter()
    with ExitStack() as st:
        if not tecnico:
            for reader in m.readers.values():
                st.enter_context(reader.register_forward_pre_hook(prima))
                st.enter_context(reader.register_forward_hook(dopo))
        for j in range(t+limite):
            bit = int(ramo[0 if j<t else 1])
            letture.clear()
            if j==0:
                x = b if vis else {k:b[k] for k in ("input_ids","attention_mask")}
                offset = 0
            else:
                offset = int(past.get_seq_length())
                if j==t and controllo:
                    kv = firma_kv(past)
                token = pref[j-1] if j<=t else nuovi[-1] if libero else target[j-t-1]
                x = dict(input_ids=b["input_ids"].new_tensor([[token]]),past_key_values=past,
                         attention_mask=b["attention_mask"].new_ones(1,n+j))
            y = m(**x,use_cache=True)
            esigi((not j or past is y.past_key_values) and m._bank is None and
                  len(letture)==(0 if tecnico else 4),"cache o hook")
            past = y.past_key_values
            if vis:
                if not j:
                    bank = past._limite_bank
                esigi(past._limite_bank is bank and bank.owner is m,"proprietario")
            trace.append((offset,bit))
            z = m.logits(y.hidden_states[:,-1:])[0,0].float()
            esigi(torch.isfinite(z).all(),"logit")
            if controllo and j<=t:
                impronte.append(G.tensore(z))
            if autonomo and ramo in ("10","11") and j<t:
                esigi(int(z.argmax())==pref[j],"replay prefisso")
            if j<t:
                continue
            if j==t:
                first = z.detach().double().cpu()
                ttft = time.perf_counter()-inizio
                if autonomo and ramo=="11":
                    esigi(int(z.argmax())==target[0],"replay 11")
            if j-t<len(target):
                logp.append(float(z.double().log_softmax(-1)[target[j-t]]))
            if libero:
                nuovi.append(int(z.argmax()))
                if nuovi[-1]==PR.EOS_ID:
                    break
    verifica_traccia(trace,n,t,ramo)
    top = first.topk(2).values
    dist = first.softmax(-1)
    return dict(ramo=ramo,kv=kv,logit=C.impronta(impronte) if controllo else None,
                primo=G.tensore(first),argmax=int(first.argmax()),margine=float(top[0]-top[1]),
                p_eos=float(dist[PR.EOS_ID]),target=target,logp=logp,nuovi=nuovi,
                offset_bit=trace,siti=siti,inizio=start,celle=cells,prompt=n,t=t,
                secondi=time.perf_counter()-inizio,primo_s=ttft),dist


def quadrato(m,b,pref,target,auto,sentinella):
    risultati,probs,prove = {},{},{}
    prima = B.hook(m)
    for ramo in B.D.REGOLE["rami"]:
        x,probs[ramo] = ramo_cache(m,b,pref,target,ramo,controllo=sentinella,
                                   autonomo=auto,libero=auto and ramo=="10")
        risultati[ramo] = x
        if sentinella and ramo in ("00","11"):
            ref,_ = ramo_cache(m,b,pref,target,ramo,controllo=True,autonomo=auto,tecnico=True)
            esigi(all(x[n]==ref[n] for n in ("kv","logit","primo","logp","offset_bit")),"tecnico "+ramo)
            prove[ramo] = ref
        esigi(B.hook(m)==prima and m._bank is None,"isolamento")
    if sentinella:
        for h in "01":
            esigi(risultati[h+"0"]["kv"]==risultati[h+"1"]["kv"],"K/V fino a t-1")
    tv = {u+"-"+v:float((probs[u]-probs[v]).abs().sum()/2)
          for u,v in [("11","10"),("01","00"),("10","00"),("11","01")]}
    return dict(rami=risultati,tv=tv,tecnici=prove,prefisso=pref)


def sonde(out,proc,p,refs,integrate):
    tok = proc.tokenizer
    decode = lambda ids:tok.decode(ids,skip_special_tokens=False)
    with (out/"sonde.jsonl").open("x") as f,(out/"prenotazioni.jsonl").open("x") as pren:
        for c,ck in p["pesi"].items():
            with B.memoria(c,ck,out) as m:
                for i,ref in refs.items():
                    torch.cuda.reset_peak_memory_stats()
                    r = ref[c]
                    b = G.cuda(B.figura(proc,p["libere"][i]))
                    g = integrate[c][i]
                    ids = g["token_ids"]
                    sent = i in B.D.SENT
                    t,motivo = taglio(ids,decode)
                    budget = residuo(ids[:t],ids) if t else 0
                    Z.registra(pren,dict(cella=c,id=i,t=t,limite=budget,condizioni=8 if t else 4))
                    os.fsync(pren.fileno())
                    target = [a["token"] for a in r["intervalli"]]
                    fisso = quadrato(m,b,r["prefisso"],target,False,sent)
                    auto,politica = None,g
                    if t:
                        esigi(t<len(ids),"continuazione non osservabile")
                        auto = quadrato(m,b,ids[:t],[ids[t]],True,sent)
                        y = auto["rami"]["10"]
                        seq = ids[:t]+y["nuovi"]
                        testo,eos,n = G.generation.decode_until_eos(tok,seq)
                        politica = dict(token_ids=seq,eos=eos,arresto="eos" if eos else "limite",testo=testo,
                                        passi=len(seq),token_generati=n,tempo_s=y["secondi"],ttft_s=y["primo_s"])
                        B.decodifica(proc,politica,3072)
                    Z.registra(f,dict(cella=c,id=i,t=t,motivo=motivo,intervento=bool(t),politica=politica,
                                      riferimento=fisso,autonomo=auto,memoria=G.memoria()))
                    print(c,i,motivo,t,politica["passi"],flush=True)
            del m
