"""Sonde su logit effettivi e storie imposte. Nessuna modifica alla generazione."""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict

import torch

import diagnosi_piano as D
from diagnosi_piano import EOS, S, V, esigi, impronta, pilota, run
from limite_vl.generation import decode_until_eos, left_pad


def digest(x):
    return hashlib.sha256(x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def locale(model, batch, target):
    """Una sola posizione dopo la storia comune, con l'intero vocabolario della testa ordinaria."""
    h, proj = stati(model, estendi(batch, target["storia"]), True)
    z = proj(h[:, -1:])[0, 0].float()
    a, b = target["token"]
    giusto = target["token"][target["membro"]]
    d = decisione(z, giusto)
    return dict(logit=z[[a, b]].tolist(), margine=float(z[a]-z[b]), pari=bool(z[a] == z[b]),
                corretto=giusto, preferenza=d.pop("f"), vincitore=d, vocabolario=digest(z))


def lotto(proc, ingresso, device="cuda"):
    """Consuma solo i campi visibili, verificati sul prompt congelato prima di ogni caso."""
    i = dict(ingresso)
    p = i.pop("prompt")
    esigi(set(i) == {"id", "testo", "immagine", "limite", "condizione"}
          and impronta(i) == p["ingresso"], "ingresso libero")
    if i["condizione"] == V.T:
        ex = pilota.esempio_violetto(proc, i["testo"])
    else:
        file = (S.PAC / "sviluppo" / i["immagine"] if not i["id"].startswith("rc-")
                else S.PAC.parent / "33400/png" / (p["png"]+".png"))
        ex = pilota.esempio_c3(proc, run.verificati(file, p["png"]), i["testo"])
    batch = left_pad([ex])
    esigi(batch["input_ids"][0].tolist() == p["prompt_ids"] and batch["attention_mask"].all(), "prompt GPU")
    return {k: v.to(device) for k, v in batch.items()}


def estendi(batch, ids):
    x = batch["input_ids"]
    aggiunta = x.new_tensor([ids])
    return dict(batch, input_ids=torch.cat([x, aggiunta], 1),
                attention_mask=torch.cat([batch["attention_mask"], torch.ones_like(aggiunta)], 1))


def decisione(x, f=None, eos=EOS):
    esigi(x.ndim == 1 and torch.isfinite(x).all(), "logit non finiti")
    p = x.float().softmax(-1)
    def leggi(i):
        return dict(p=float(p[i]), rango=1+int((x > x[i]).sum()), pari=int((x == x[i]).sum())-1)
    a = int(x.argmax())
    v = x.topk(2).values
    info = dict(argmax=a, p=float(p[a]), pari=int((x == x[a]).sum())-1, distacco=float(v[0]-v[1]),
                eos=leggi(eos), stop=a == eos)
    if f is not None:
        info["f"] = dict(**leggi(f), margine=float(x[f] - v[int(a == f)]))
    return info


def confronto(x, y):
    """Stessa storia, esecuzioni diverse (cache o lunghezza). Conserva anche gli scambi al vertice."""
    esigi(x.shape == y.shape and torch.isfinite(x).all() and torch.isfinite(y).all(), "logit confronto")
    a, b = int(x.argmax()), int(y.argmax())
    return dict(massimo=float((x-y).abs().max()), medio=float((x-y).abs().mean()), argmax=[a, b],
                distacchi=[float(v[0]-v[1]) for v in (x.topk(2).values, y.topk(2).values)],
                vantaggi=[float(x[a]-x[b]), float(y[b]-y[a])])


def stati(model, batch, vis):
    if vis:
        return model(**batch, use_cache=False).hidden_states, model.logits
    out = model.model(**batch, use_cache=False, return_dict=True)
    return out.last_hidden_state, model._softcapped_logits


def allineati(hidden, n, ids, proietta, verifica=False, coppia=None):
    """hidden contiene prompt e target intero. Lo stato n-1+j predice ids[j]."""
    esigi(n >= 1 and hidden.shape[:2] == (1, n+len(ids)), "shift")
    y = torch.tensor(ids, device=hidden.device)
    out, scarti = [], []
    locale = None
    for start in range(0, len(ids), 32):
        stop = min(start+32, len(ids))
        x = proietta(hidden[:, n-1+start:n-1+stop])[0].float()
        t = y[start:stop]
        nll = -x.log_softmax(-1).gather(1, t[:, None]).flatten()
        out.extend(nll.tolist())
        if verifica:
            ce = torch.nn.functional.cross_entropy(x, t, reduction="none")
            torch.testing.assert_close(nll, ce)
            scarti.append(float((nll-ce).abs().max()))
        if coppia and coppia["allineata"] and start <= coppia["indice"] < stop:
            locale = x[coppia["indice"]-start].clone()
    esigi(len(out) == len(ids) and all(math.isfinite(a) and a >= 0 for a in out), "NLL")
    return out, locale, max(scarti, default=None)


def per_segmento(nll, segmenti):
    gruppi = defaultdict(list)
    for v, s in zip(nll, segmenti, strict=True):
        gruppi[s].append(v)
    gruppi["totale"] = nll
    return {k: dict(n=len(g), somma=math.fsum(g), media=math.fsum(g)/len(g)) for k, g in gruppi.items()}


def condizionata(model, batch, target, vis=True, verifica=False, coppia=None):
    ids = target["ids"]
    h, proj = stati(model, estendi(batch, ids), vis)
    nll, locale, scarto = allineati(h, batch["input_ids"].shape[1], ids, proj, verifica, coppia)
    info = dict(nll=nll, p_primo=math.exp(-nll[0]), segmenti=per_segmento(nll, target["segmenti"]),
                ce_scarto=scarto)
    if locale is not None:
        a, b = coppia["token"]
        info.update(logit=locale[[a, b]].tolist(), margine=float(locale[a]-locale[b]))
        if verifica:
            h, proj = stati(model, estendi(batch, ids[:coppia["indice"]]), vis)
            z = proj(h[:, -1:])[0, 0].float()
            info.update(troncato=confronto(locale, z), margine_troncato=float(z[a]-z[b]))
    return info


def riscontro(g, storico):
    tok = g["token_ids"]
    esigi(tok == storico["token_ids"][:len(tok)] and
          (not g["eos"] or tok == storico["token_ids"]), "greedy diverso dall'archivio")
    d = g["decisioni"][0]
    esigi(d["argmax"] == storico["argmax"] and d["eos"]["rango"] == storico["rango_eos"]
          and math.isclose(d["eos"]["p"], storico["p_eos"], rel_tol=1e-6), "prefill diverso")


def osserva(model, batch, tok, budget, passi, *, prefisso=(), f=None, verifica=False, controlla_cache=False):
    """Un'unica generate anche per i casi lunghi. Si osservano al più 'passi' decisioni."""
    prompt = estendi(batch, prefisso) if prefisso else batch
    lm = model.language_model
    sample = []
    def hook(mod, args, output):
        if len(sample) < passi:
            sample.append(output.logits[0, -1].detach().float().clone())
    def inizio(mod, args, kwargs):
        if controlla_cache and not sample:
            cache = kwargs.get("past_key_values")
            esigi(cache is None or int(cache.get_seq_length()) == 0, "cache non vuota")
            ids = kwargs.get("input_ids", args[0] if args else None)
            esigi(torch.equal(ids, batch["input_ids"]) and not prefisso, "prefill libero")
    with lm.register_forward_hook(hook), lm.register_forward_pre_hook(inizio, with_kwargs=True):
        g = pilota.genera(model, prompt, True, budget-len(prefisso), tok)
    ids = g["token_ids"]
    esigi(len(sample) == min(passi, len(ids)) and len(ids) == g["passi"] and ids
          and (g["eos"] or len(ids) == budget-len(prefisso)), "decisioni greedy")
    g["decisioni"] = [decisione(x, f if j == 0 else None) for j, x in enumerate(sample)]
    esigi([d["argmax"] for d in g["decisioni"]] == ids[:passi], "argmax decoder")
    g.update(prefisso=list(prefisso), ricostruita=decode_until_eos(tok, list(prefisso)+ids)[0])
    if not g["eos"] and budget == passi:
        g["arresto"] = "sonda"
    if verifica:
        h, proj = stati(model, estendi(prompt, ids[:passi]), True)
        x = proj(h[:, -len(sample)-1:-1])[0].float()
        g["cache"] = [confronto(a, b) for a, b in zip(sample, x, strict=True)]
    return g


def figure(model, proc, piano, ingressi, target, m):
    archivio = {p["id"]: p for p in D.predizioni(m) if p["condizione"] == "figura"}
    pref = piano["prefisso"]
    for j, r in enumerate(piano["figure"]):
        x = r["id"]
        batch = lotto(proc, ingressi[x, "figura"])
        verifica = j < 2 or j == 128
        train = r["split"] == "train"
        g = osserva(model, batch, proc.tokenizer, 512 if train else 5, 5, f=pref[0], verifica=verifica)
        if not train:
            riscontro(g, archivio[x])
            g["archivio"] = impronta(archivio[x])
        row = dict(id=x, modello=m, libera=g)
        if r["prefisso"]:
            h = osserva(model, batch, proc.tokenizer, 512, 5, prefisso=pref, verifica=j == 128)
            libera = g if train else archivio[x]
            if libera["token_ids"][:len(pref)] == pref:
                h["stessa_partenza"] = True
                h["suffisso_identico"] = libera["token_ids"][len(pref):] == h["token_ids"]
            row["imposta"] = h
        row["riferimento"] = condizionata(model, batch, target[x], verifica=verifica,
                                            coppia=piano["coppie"].get(r["famiglia"]))
        yield row
