"""Contrasti VT e due soli backward a pesi fissi. Nessuna CLI."""
from contextlib import contextmanager, ExitStack, nullcontext
from dataclasses import replace
from itertools import combinations

import numpy as np
import torch

import diagnosi_memoria as D
from diagnosi_memoria import A, G, P, T, esigi, leggi_json
from memoria_gpu import confronto, dati, generation, tensore

TERNE = {640: {0:"fa48eed", 10:"477c84c", 14:"5b810e0"},
         608: {9:"bfb7d46", 11:"744449c", 13:"937ded4"}}
ESTREMI = {1067:(290, 1520, 1168, 660665, 881600), 6290:(286, 1520, 1218, 714705, 869440)}
CAMPI = ("larghezza", "patch", "denominatore", "accessi", "rettangolo")


def divergenza(a, b, n):
    t = next((i for i, (x, y) in enumerate(zip(a.input_ids, b.input_ids)) if x != y), None)
    esigi(t is not None and t > n and all(np.array_equal(x.labels[n:t+1], x.input_ids[n:t+1])
          for x in (a, b)), "divergenza o label")
    return t, [int(x.labels[t]) for x in (a, b)]


def tronca(x, t):
    esigi(0 < t < len(x) and x.memory_start < t and x.labels[t] == x.input_ids[t], "shift")
    return replace(x, input_ids=x.input_ids[:t].copy(), labels=np.full_like(x.labels[:t], -100))


def verifica_byte(raw, sha):
    esigi(dati.sha256_bytes(raw) == sha, "PNG estraneo")


def contrasti(root, proc, lotti):
    rows = [r for j in (0, 8) for r in lotti[j]["righe"]]
    esigi(len(rows) == 16 and all(lotti[j]["tipo"] == "figura" for j in (0, 8)), "VT")
    info, esempi, estesi = [], [], []
    for i, r in enumerate(rows):
        sha = r["sha256"]
        raw = (root/"33489/png"/(sha+".png")).read_bytes()
        verifica_byte(raw, sha)
        dim = list(dati.immagine(raw).size)
        p, a, b = [dati.esempio(proc, raw, r["domanda"], y, A.CONTRATTO)
                   for y in (None, r["compatta"], r["esplicita"])]
        esigi(r["compatta"].startswith("f is a") and all(np.array_equal(p.input_ids, x.input_ids[:len(p)])
              and p.memory_start == x.memory_start and np.all(x.labels[:len(p)] == -100)
              and x.labels[len(p)] == x.input_ids[len(p)] for x in (a, b)), "prefill")
        info.append(dict(i=i, id=r["scena"], sha256=sha, dim=dim, domanda=A.C.impronta(r["domanda"]),
                         griglia=list(p.grids[0]), patch=tensore(torch.as_tensor(p.patches[0])),
                         prompt=p.input_ids.tolist(), memoria=p.memory_start,
                         target=[A.C.impronta(r[s]) for s in A.SUP]))
        esempi.append(a)
        estesi.append(b)
    pairs = []
    for i, j in combinations(range(16), 2):
        a, b = info[i], info[j]
        if a["dim"] != b["dim"] or a["domanda"] != b["domanda"] or a["sha256"] == b["sha256"]:
            continue
        esigi(all(a[k] == b[k] for k in ("prompt", "memoria", "griglia")), "forma")
        n = len(a["prompt"])
        t, ab = divergenza(esempi[i], esempi[j], n)
        for k in (i, j):
            for field in ("input_ids", "labels"):
                esigi(np.array_equal(getattr(esempi[k], field)[:t+1], getattr(estesi[k], field)[:t+1]),
                      "Esplicita")
        x, y = [generation.left_pad([tronca(esempi[k], t)]) for k in (i, j)]
        esigi(all(torch.equal(x[k], y[k]) for k in x if k != "pixel_values") and
              x["pixel_attention_mask"].all() and x["input_ids"].size(1) == t, "prefisso o celle")
        tipo = "tipo" if rows[i]["compatta"].split()[3] != rows[j]["compatta"].split()[3] else "nome"
        pairs.append(dict(ij=[i,j], dim=a["dim"], tipo=tipo, n=n, t=t, q=t-1, ab=ab,
                          prefisso=x["input_ids"][0].tolist(), token=[proc.tokenizer.decode([v]) for v in ab],
                          testo=[proc.tokenizer.decode(esempi[k].input_ids[n:t+1].tolist()) for k in (i,j)]))
    attese = sorted(pair for g in TERNE.values() for pair in combinations(g, 2))
    esigi([tuple(r["ij"]) for r in pairs] == attese and sum(r["tipo"] == "tipo" for r in pairs) == 4
          and all(info[i]["dim"] == [608,h] and info[i]["sha256"].startswith(pref)
                  for h,g in TERNE.items() for i,pref in g.items()), "terne")
    return dict(righe=info, coppie=pairs), esempi


def stream(root, sup, m):
    esigi(sup in D.STREAM, "supervisione")
    path = root/"33567"/("tecnico-"+sup+".bin")
    esigi(path.stat().st_size == 246631707 and P.sha256_file(path) == D.STREAM[sup], "stato estraneo")
    record = next(x for x in A.leggi(path.with_name("passi-"+sup+".jsonl"))
                  if x["ramo"] == "rampa" and x["indice"] == 16)
    snap = torch.load(path, weights_only=True, map_location="cpu")
    esigi(set(snap) == {"adapter","opt","sched","cpu","gpu"}, "inventario stream")
    state = snap["adapter"]
    expected = m.adapter_state_dict()
    esigi(state.keys() == expected.keys() and all(v.device.type == "cpu" and v.dtype == torch.float32
          and v.shape == expected[k].shape and torch.isfinite(v).all() for k,v in state.items()), "adapter")
    alpha = {s:float(state[f"readers.{s}.alpha"]) for s in m.readers}
    esigi(alpha == {s:u["alpha"] for s,u in record["lettori"].items()}, "alpha al bivio")
    inv = {k:dict(forma=list(v.shape), tipo=str(v.dtype), sha=tensore(v)) for k,v in state.items()}
    return state, dict(file=P.file_entry(path), chiavi=sorted(snap), inventario=inv, alpha=alpha,
                       adapter=A.C.impronta({k:v["sha"] for k,v in inv.items()}))


@contextmanager
def apertura(m, value):
    before = G.impronta(m)
    original = [r.alpha.detach().clone() for r in m.readers.values()]
    try:
        if value is not None:
            for r in m.readers.values():
                r.alpha.fill_(value)
        yield G.impronta(m)
    finally:
        for r, v in zip(m.readers.values(), original):
            r.alpha.copy_(v)
        esigi(G.impronta(m) == before, "ripristino gate")


def metriche(x):
    v = x.float().flatten()
    sq = v.square()
    massimo, media, n, top = torch.stack([v.abs().max(), sq.mean(), v.count_nonzero(),
                                         sq.topk(min(5,len(v))).values.sum()]).tolist()
    esigi(np.isfinite(media), "attivazione non finita")
    return dict(n=len(v), diversi=int(n), rms=media**.5, max=massimo,
                quota5=top/(media*len(v)) if media else 0.)


@contextmanager
def osserva(m, record):
    def salva(site, r, args, out):
        h, (k,v), mask = args
        o = record.pop(site)
        raw = r.alpha.tanh()*o.float()
        scale = (h.detach().float().square().mean(-1, keepdim=True).sqrt()
                 if A.memoria.scala_rms(r) else torch.ones_like(raw[..., :1]))
        c = raw * scale
        s = h.float()+c
        esigi(mask[0,-1].all() and torch.equal(out, torch.where(mask.any(-1, keepdim=True),
                                                                s.to(h.dtype), h)), "somma lettore")
        record[site] = dict(H=h, K=k, V=v, O=o, r=raw, s=scale, correzione=c, somma=s, cast=out, mask=mask)
    with ExitStack() as stack:
        for site, r in m.readers.items():
            stack.enter_context(r.o.register_forward_hook(lambda mod,a,o,s=site:record.update({s:o})))
            stack.enter_context(r.register_forward_hook(lambda mod,a,o,s=site:salva(s,mod,a,o)))
        yield


def campi(row):
    valid = row["mask"].any(-1)
    values = {k:v for k,v in row.items() if k not in ("mask","K","V")}
    values["somma-H"] = row["somma"]-row["H"].float()
    values["cast-H"] = row["cast"].float()-row["H"].float()
    return dict(query={k:v[0,-1] for k,v in values.items()},
                valide={k:v[valid] for k,v in values.items()}, celle={k:row[k] for k in ("K","V")})


def sintesi(a, b=None):
    x = campi(a)
    if b is not None:
        esigi(torch.equal(a["mask"], b["mask"]), "visibilità")
        y = campi(b)
    return {g:{k:metriche(v if b is None else v.float()-y[g][k].float()) for k,v in fields.items()}
            for g,fields in x.items()}


def locale(m, site, a, b, registro):
    registro.prenota(lettori=2)
    with osserva(m, x := {}):
        y = m.readers[site](a["H"], (a["K"], a["V"]), a["mask"])
    esigi(torch.equal(y,a["cast"]) and torch.equal(x[site]["O"],a["O"]), "replica H fisso")
    with osserva(m, z := {}):
        m.readers[site](a["H"], (b["K"], b["V"]), a["mask"])
    return sintesi(x[site], z[site])


def contrasto(x, y, ab):
    v, w = [z.flatten()[ab].tolist() for z in (x,y)]
    argmax = [int(z.argmax()) for z in (x,y)]
    return dict(confronto(x,y), argmax_effettivi=argmax, diversi=int((x!=y).sum()), vocabolario=x.numel(),
                pertinenti=[v,w], delta=[v[0]-w[0], v[1]-w[1]],
                M=(v[0]-v[1])-(w[0]-w[1]))


def letture(m, a, b, registro, fisso):
    out = {}
    for site in m.readers:
        x, y = a[site], b[site]
        if site == "3":
            esigi(torch.equal(x["H"], y["H"]), "H diverso già al sito 3")
        row = dict(A=sintesi(x), B=sintesi(y), delta=sintesi(x,y))
        for lato in ("A","B"):
            for gruppo in ("query","valide"):
                campione = row[lato][gruppo]
                h = campione["H"]["rms"]
                campione["relativo"] = campione["correzione"]["rms"]/h if h else None
        if fisso:
            row["H_fisso"] = locale(m, site, x, y, registro)
        out[site] = row
    x, y = a["finale"], b["finale"]
    out["finale"] = {}
    for name, u, v in (("query",x[:,-1:],y[:,-1:]), ("valide",x[a["3"]["mask"].any(-1)],
                                                       y[b["3"]["mask"].any(-1)])):
        out["finale"][name] = dict(A=metriche(u), B=metriche(v), delta=metriche(u.float()-v.float()))
    return out


def serie(m, esempi, pairs, modo, registro, *, posizioni=("n","t"), traccia=True, locale_fisso=True):
    richieste = list(dict.fromkeys((i,r[p]) for r in pairs for p in posizioni for i in r["ij"]))

    def forward(key, replica=False, sonde=True):
        i, n = key
        batch = G.cuda(generation.left_pad([tronca(esempi[i],n)]))
        record = {}
        registro.prenota(pieni=1, repliche=int(replica))
        with osserva(m,record) if sonde else nullcontext():
            h = m(**batch, use_cache=False).hidden_states
        esigi(h.shape == (1,n,1280) and h.dtype == torch.bfloat16, "stato BF16")
        record["finale"] = h
        return m.logits(h[:,-1:]).float(), record

    results = {k:forward(k, sonde=traccia) for k in richieste}
    rep = {}
    if modo == "appresi":
        for key in reversed(richieste):
            y, b = forward(key, True, False)
            x, a = results[key]
            rep[key] = dict(confronto(x,y), stato=tensore(a["finale"]) == tensore(b["finale"]))
    rows = []
    for r in pairs:
        i,j = r["ij"]
        for p in posizioni:
            keys = [(k,r[p]) for k in (i,j)]
            (x,a),(y,b) = [results[k] for k in keys]
            row = dict(ij=[i,j], posizione=p, q=r[p]-1, **contrasto(x,y,r["ab"]))
            if rep:
                row["repliche"] = [rep[k] for k in keys]
            if p == "t" and traccia:
                row["letture"] = letture(m,a,b,registro,locale_fisso and modo == "appresi" and (i,j) == (0,10))
            if not row["massimo"] and not torch.equal(a["finale"][:,-1:],b["finale"][:,-1:]):
                lm = m.language_model
                u,v = [torch.nn.functional.linear(h["finale"][:,-1:],lm.lm_head.weight) for h in (a,b)]
                for raw, z in ((u,x),(v,y)):
                    esigi(torch.equal(lm.softcap_a*torch.sigmoid((raw.float()+lm.softcap_b)/lm.softcap_c),z),
                          "softcap")
                row["prima_softcap"] = confronto(u,v)
            rows.append(row)
    return rows


@torch.no_grad()
def misura(root, out, lotti, piano, registro):
    with D.iniziale(root, "memoria", "compatta") as (m,proc,cfg):
        storico = leggi_json(root/"33567/identita.json")
        examples, _ = G.prompt(root,proc,lotti)
        batches = [G.cuda(generation.left_pad([e])) for e in examples]
        for k,b in zip((0,10),batches):
            esigi(tensore(b["pixel_values"][0]) == piano["righe"][k]["patch"] and
                  b["input_ids"][0].tolist() == piano["righe"][k]["prompt"], "prompt 33567")
        m.eval()
        with T.prodotti_in_valutazione(m,cfg):
            for name,value in (("zero",0.),("cambio",.5)):
                with apertura(m,value) as sha:
                    registro.prenota(pieni=2)
                    z = confronto(*(G.logits(m,b) for b in batches))
                    P.write_new_json(out/("iniziale-"+name+".json"),dict(adapter=sha, confronto=z))
                    esigi(z == storico[name], "logit 33567")
    for sup in A.SUP:
        with D.iniziale(root,"memoria",sup) as (m,proc,cfg):
            p, esempi = contrasti(root,proc,lotti)
            esigi(p == piano, "preparazione")
            state, info = stream(root,sup,m)
            original = {k:v.cpu().clone() for k,v in m.adapter_state_dict().items()}
            try:
                m.load_adapter_state(state)
                esigi(G.impronta(m) == info["adapter"], "trasferimento")
                P.write_new_json(out/("stato-"+sup+".json"), info)
                m.eval()
                with T.prodotti_in_valutazione(m,cfg) as visti:
                    for modo,value in (("appresi",None), ("zero",0.), ("mezzo",.5)):
                        with apertura(m,value) as sha:
                            rows = serie(m,esempi,p["coppie"],modo,registro)
                        esigi(G.impronta(m) == info["adapter"], "adapter dopo intervento")
                        P.write_new_json(out/(sup+"-"+modo+".json"), dict(adapter=sha, righe=rows))
                        print(sup, modo, [r["rms"] for r in rows], flush=True)
                    esigi(set(visti) == {"fp32"}, "prodotti")
            finally:
                m.load_adapter_state(original)
    with torch.enable_grad(), D.iniziale(root,"memoria","compatta") as (m,proc,cfg):
        estremi(root, out, m, proc, registro)


def piano_estremi(root, indici):
    esigi(tuple(indici) == tuple(ESTREMI), "indici estranei")
    cpu = root/"33552"
    path = cpu/"memoria-compatta/piano.tsv"
    esigi(P.sha256_file(path) == A.D.PIANO, "piano")
    lines = path.read_text().splitlines()[1:]
    profilo = A.leggi(cpu/"memoria-compatta.jsonl")
    corpus = root/"33487/VT"
    scenes,_ = A.F.scene_selezione(corpus/"selezione.jsonl")
    piano = A.piano.costruisci(scenes,20261225,1,8)
    esigi(piano.identita()["sha256_piano_tsv"] == A.D.PIANO, "ricostruzione")
    byid = {r["scena"]:r for r in scenes}
    for j in indici:
        ids = list(piano.lotti[j])
        esigi(len(ids) == 8 and lines[8*j:8*j+8] == [f"{j}\t{i}" for i in ids], "ordine")
        info = profilo[j]
        esigi(info["passo"] == j and info["tipo"] == "premesse" and
              tuple(info[k] for k in CAMPI) == ESTREMI[j], "profilo")
    selezione = [byid[i] for j in indici for i in piano.lotti[j]]
    png = dati.carica_png(corpus/A.D.TAR, selezione)
    return [(j, [byid[i] for i in piano.lotti[j]], profilo[j]) for j in indici], png


def estremi(root, out, m, proc, registro):
    A.rifiuta(lambda:piano_estremi(root,(1067,6291)))
    jobs, png = piano_estremi(root,tuple(ESTREMI))
    params = G.parametri(m)
    m.train()
    m.vision.eval()
    before = G.impronta(m), G.congelate(m)
    for j, rows, info in jobs:
        m.zero_grad(set_to_none=True)
        esigi(all(p.grad is None for p in m.parameters()) and m.projector_matmul == "bf16"
              and all(r.alpha.item() == 0 for r in m.readers.values()), "inizializzazione")
        examples = [dati.esempio(proc,png[r["scena"]],r["domanda"],r["risposta"],A.CONTRATTO)
                    for r in rows]
        batch = T.collate(examples, coda=T.CODA_NUOVA)
        b,w = batch["input_ids"].shape
        patch = batch["pixel_values"].size(1)
        n = batch["pixel_attention_mask"].sum(1)
        start,end,left = batch["memory_layout"].unbind(1)
        labels = G.train_utils.token_supervisionati(batch["labels"])
        forma = (w, patch, labels, int(((end-start)*(n//4)).sum()), b*w*patch//4)
        esigi(b == 8 and forma == ESTREMI[j] and not left.any() and int(n.sum()) == info["patch_totali"]
              and b*w-int(end.sum()) == info["padding"], "misure reali")
        torch.cuda.reset_peak_memory_stats()
        x = G.cuda(batch)
        registro.prenota(lotto=j, pieni=1)
        t = G.ora()
        loss = G.backward(m,x)
        sec = G.ora()-t
        esigi(all(p.grad is not None and torch.isfinite(p.grad).all() for _,p in params), "gradienti")
        grad = {name:float(p.grad.abs().max()) for name,p in params}
        esigi(all(v == 0 for name,v in grad.items() if not name.endswith(".alpha")), "gradiente a gate zero")
        mem = G.memoria()
        m.zero_grad(set_to_none=True)
        del x
        esigi(before == (G.impronta(m),G.congelate(m)), "pesi dopo backward")
        res = dict(indice=j, id=[r["scena"] for r in rows], profilo=info, forma=dict(zip(CAMPI,forma)),
                   tensori={k:list(v.shape) for k,v in batch.items()}, loss=float(loss), secondi=sec,
                   gradienti_max=grad, gradienti_basi=False, pesi=before, **mem)
        P.write_new_json(out/f"estremo-{j}.json",res)
        print(j,forma,res["loss"],mem,flush=True)
