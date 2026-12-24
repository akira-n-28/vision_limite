"""Diagnosi C3 a pesi fissi. Provenienza, campioni e piano congelato su CPU."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import recupero_sviluppo as S
from limite_vl import algebra_grafico as G, processing, recupero_c3 as C
from limite_vl.recupero_c3 import esigi, impronta
from recupero_sviluppo import D, E, P, R, V, cpu, pilota, run, tech

INFERENZE = dict(R="33415", B="33417", C="33418", Violetto="33419")
PANNELLI = "8e0e1b5ed258a12f231cfbe06b49addac6fbc2c8"
CELLE = [f"{i:03b}" for i in range(8)]  # principale, reiniezioni, delimitatori. 1 = attivo
EOS = processing.EOS_ID


def storico(job, nome):
    raw = run.archivio(job, nome)
    return S.jsonl(raw) if nome.endswith(".jsonl") else json.loads(raw)


def verifica_modelli(nomi=INFERENZE):
    ids = S.storico()["modelli"]
    esigi(run.riferimento() == ids["R"]["tensori"], "tensori R")
    for m, job in run.TRAINING.items():
        if m not in nomi:
            continue
        prova, _, _ = run.verifica_produzione(m, job, storica=True)
        ids[m] = dict(nome=m, percorso=prova["checkpoint"], precisioni=ids["R"]["precisioni"],
                      **{k: prova[k] for k in ("job", "ricetta", "adapter", "config", "vl_config", "tensori")})
    r = run.definitiva("C")[0]
    pesi = S.caricamento.pesi(r["modello"])
    S.ricetta.controlla_pesi(r, pesi)
    for m in nomi:
        job = INFERENZE[m]
        rep = storico(job, "inferenza.json")
        esigi(rep["job_id"] == job and rep["pre"] == "33404" and rep["modello"] == ids[m]
              and rep["codice"]["commit"] == run.STORICO and rep["pesi"] == pesi, "modello " + m)
    return {m: ids[m] for m in nomi}, pesi


def carica(m, piano, device="cuda"):
    atteso = piano["modelli"][m]
    if m == "Violetto":
        lm = S.caricamento.carica_violetto(device)
        esigi(str(S.caricamento.snapshot_violetto()) == atteso["snapshot"]
              and next(lm.parameters()).dtype == S.torch.bfloat16 and not lm.training, "T")
        return lm, pilota.processore_cpu()
    cfg = R.config_valutazione()[0] if m == "R" else run.definitiva(m)[1]
    model, proc, ident = tech.carica(m, Path(atteso["percorso"]), atteso["adapter"], cfg, device,
                                     job=run.TRAINING.get(m), storica=True)
    esigi(ident == atteso and not model.training, "tensori caricati " + m)
    return model, proc


def ruolo(i):
    return "parabola" if i.nome_parabola == "f" else "retta"


def campione(istanze):
    train = sorted((r for r in istanze if r["split"] == "train"), key=lambda r: r["famiglia"])
    scelti = [r for f in ("parabola", "retta")
              for r in [x for x in train if ruolo(G.da_specifica(x["specifica"])) == f][:4]]
    esigi(len(train) == 1024 and len({r["famiglia"] for r in scelti}) == 8, "geometrie train")
    return scelti


def esempi_train(idx, istanze):
    scelti = campione(istanze)
    coppie = list(cpu.W.selezioni(scelti))
    for m in "BC":
        record = S.jsonl(S.file_pac(idx, m + "/selezione.jsonl"))
        selezione = {r["scena"]: r for r in record}
        esigi(len(selezione) == len(record) == 2048 and all(
            selezione[s["scena"]] == dict(s, risposta=t[m]) for s, t in coppie), "selezione " + m)
        for f in ("manifest.json", "png/addestramento.tar"):
            nome = m + "/" + f
            esigi(P.sha256_file(S.PAC / nome) == idx["file"][nome], nome)
    raw = D.carica_png(S.PAC / "C/png/addestramento.tar", [s for s, _ in coppie])
    for (s, _), r in zip(coppie, [r for r in scelti for _ in G.ALGEBRICI], strict=True):
        op = s["compito"].split("/")[1]
        i = dict(id=s["scena"], condizione="figura", testo=s["domanda"], immagine=s["membro"], limite=512)
        k = dict(id=i["id"], condizione="figura", famiglia=r["famiglia"], membro=r["membro"], tipo=op,
                 gold=r["gold"][op], ingresso=impronta(i))
        esigi(D.sha256_bytes(raw[i["id"]]) == r["png"], "PNG train")
        yield i, k, raw[i["id"]]


def segmenta(tok, testo, pre, fine):
    """I token che attraversano un confine vanno a destra. LF fra premesse e calcolo a sinistra."""
    ids = tok(testo, add_special_tokens=False)["input_ids"]
    pezzi = [tok.decode([t], clean_up_tokenization_spaces=False) for t in ids]
    esigi("".join(pezzi) == testo and testo.startswith(pre + "\n") and testo.endswith(fine), "BPE")
    confini = [1, len(pre)+1, len(testo)-len(fine), len(testo)]
    nomi = ["primo", "premesse", "derivazione", "conclusione"]
    pos, segmenti, attraversamenti = 0, [], []
    for j, p in enumerate(pezzi):
        end = pos+len(p)
        segmenti.append(next(n for n, b in zip(nomi, confini) if end <= b))
        if any(pos < b < end for b in confini):
            attraversamenti.append([j, p])
        pos = end
    esigi(pezzi[0] == "f" and set(segmenti) == set(nomi), "segmenti")
    return dict(ids=ids+[EOS], segmenti=segmenti+["eos"], confini=confini,
                attraversamenti=attraversamenti, pezzi=pezzi)


def alternativa(a, b, tipo, ta, tb):
    C.verifica_coppia(a, b, tipo)
    punto = G.RUOLO_SPOSTATO[tipo]
    maschera = V.parziali(a, punto)
    esigi(maschera == V.parziali(b, punto), "altri fatti diversi")
    prima, dopo = maschera.split("?")
    j = next(j for j, (x, y) in enumerate(zip(ta["ids"], tb["ids"])) if x != y)
    pref = "".join(ta["pezzi"][:j])
    esigi(ta["ids"][:j] == tb["ids"][:j] and pref == "".join(tb["pezzi"][:j]), "prefisso comune")
    # Il segno meno può essere fuso con lo spazio. L'alternativa non negativa
    # ha uno spazio da solo, prima della cifra. Il confine comune è la virgola.
    segno = (pref+" " == prima and {ta["pezzi"][j], tb["pezzi"][j]} == {" ", " -"})
    for i, t in ((a, ta), (b, tb)):
        y = str(i.punti()[punto][1])
        esigi(prima + y + dopo == G.premesse(i), "ordinata")
        esigi(G.premesse(i).startswith(pref+t["pezzi"][j]), "token del dato")
        if segno:
            esigi((t["pezzi"][j] == " -") == y.startswith("-"), "segno")
        if (len(pref) >= len(prima)+len(y) or (not segno and len(pref+t["pezzi"][j]) <= len(prima))
                or t["segmenti"][j] != "premesse"):
            return dict(allineata=False, motivo="token fuori dall'ordinata")
    return dict(allineata=True, indice=j, token=[ta["ids"][j], tb["ids"][j]],
                punto=punto, prefisso=pref, ordinate=[i.punti()[punto][1] for i in (a, b)])


def ordine_nt(chiavi):
    tipi = {k["id"]: k["tipo"] for k in chiavi if k["condizione"] == V.NT}
    esigi(Counter(tipi.values()) == dict(somma=8, prodotto=8, sistema=8, frazione=8), "NT")
    lunghi = {min(i for i in tipi if tipi[i] == t) for t in set(tipi.values())}
    return [dict(id=i, tipo=tipi[i], lunga=i in lunghi, limite=3072 if i in lunghi else 8,
                 celle=CELLE[j % 8:]+CELLE[:j % 8]) for j, i in enumerate(sorted(tipi))]


def predizioni(m):
    return [r for r in storico(INFERENZE[m], "sviluppo.jsonl") if r["condizione"] in ("figura", V.NT, V.T)]


def verifica_archivio(rows, chiavi, prompts, modelli, tok):
    rep = storico("33420", "punteggio.json")
    esigi(rep["job_id"] == "33420" and rep["codice"]["commit"] == run.STORICO and
          all(rep["inferenze"][m] == j for m, j in INFERENZE.items()), "33420")
    voti = storico("33420", "per_id.jsonl")
    riferimenti = {}
    for m in INFERENZE:
        casi = [i for i in rows if (i["condizione"] == V.T) == (m == "Violetto")]
        preds = E.indice_esatto(predizioni(m), casi)
        esiti = E.indice_esatto([r for r in voti if r["modello"] == m and r["condizione"]
                                 in ("figura", V.NT, V.T)], casi)
        for i in casi:
            k = i["id"], i["condizione"]
            p, v = preds[k], esiti[k]
            s = E.valida_predizione(p, i, chiavi[k], modelli[m], prompts[k]["prompt_ids"], tok)
            esigi(v["sha_predizione"] == impronta(p) and all(v[a] == b for a, b in s.items())
                  and p["png"] == prompts[k]["png"] and p["domanda"] == i["testo"], "archivio")
            if m == "Violetto":
                ids = p["token_ids"][:16]
                esigi(len(ids) == 16 and EOS not in ids and ids[0] == 1654 and tok.decode(ids[:1]) == "We", "We")
                riferimenti[i["id"]] = dict(ids=ids, segmenti=["We"]+["2-16"]*15)
    return riferimenti


def piano_cpu(out):
    idx = run.indice()
    modelli, pesi = verifica_modelli()
    pre = storico("33404", "pannelli.json")
    esigi(pre["codice"]["commit"] == PANNELLI and pre["indice"] == cpu.INDICE and
          pre["istanze"] == idx["istanze"] == S.ISTANZE, "33404")
    ist = S.jsonl(run.verificati(Path(idx["origine"]) / "istanze.jsonl", S.ISTANZE))
    by_key = {(r["famiglia"], r["membro"]): r for r in ist}
    attesi, keys = map(list, zip(*V.pannelli(ist, False)))
    esigi(S.jsonl(S.file_pac(idx, "sviluppo/ingressi.jsonl")) == attesi and
          S.jsonl(S.file_pac(idx, "chiavi/sviluppo.jsonl")) == keys, "sviluppo")
    analisi = storico("33404", "analisi.json")
    esigi(E.piano_analisi(ist, keys) == analisi, "campione 33404")
    camp = {x for c in analisi["campione"] for x in c["ids"]}
    rows = [r for r in attesi if r["condizione"] in ("figura", V.NT, V.T)]
    chiavi = S.valida_chiavi(attesi, keys)
    png = {f: S.file_pac(idx, "sviluppo/"+f) for f in {r["immagine"] for r in rows if r["immagine"]}}
    for f, data in png.items():
        if f.startswith("bianco-"):
            esigi(D.immagine(data).getextrema() == ((255, 255),)*3, "bianco")
    proc = pilota.processore_cpu()
    tok = proc.tokenizer
    prompts = E.indice_esatto(S.programma(proc, rows, png), rows)
    prog = storico("33404", "programma.json")
    esigi(all(p in prog for p in prompts.values()), "prompt o PNG 33404")
    target = verifica_archivio(rows, chiavi, prompts, modelli, tok)
    figure = sorted((r for r in rows if r["condizione"] == "figura"),
                    key=lambda r: (chiavi[r["id"], "figura"]["famiglia"], chiavi[r["id"], "figura"]["membro"]))
    for i, k, data in esempi_train(idx, ist):
        png[i["immagine"]] = data
        chiavi[i["id"], "figura"] = k
        prompts[i["id"], "figura"] = S.programma(proc, [i], png)[0]
        figure.append(i)
    pref = proc._text_ids("f is a")
    esigi(tok.decode(pref) == "f is a", "prefisso")
    gruppi, coppie, oggetti = [], {}, {}
    for i in figure:
        x = i["id"]
        k = chiavi[x, "figura"]
        r = by_key[k["famiglia"], k["membro"]]
        a = oggetti[x] = G.da_specifica(r["specifica"])
        op = C.TIPI.get(k["tipo"], k["tipo"])
        testi = C.risposte(a, op)
        C.verifica_risposte(a, op, testi)
        t = target[x] = segmenta(tok, testi["C"], G.premesse(a), testi["A"])
        ex = D.esempio(proc, png[i["immagine"]], i["testo"], testi["C"], pilota.CONTRATTO)
        ref = prompts[x, "figura"]
        esigi(ref["png"] == r["png"] and i["testo"] == G.domanda(a, op) and t["ids"][:len(pref)] == pref
              and ex.input_ids.tolist() == ref["prompt_ids"] + t["ids"]
              and ex.labels[ex.labels != processing.IGNORE].tolist() == t["ids"], "target e prompt")
        gruppi.append(dict(id=x, split=r["split"], tipo=k["tipo"], operazione=op, ruolo=ruolo(a),
                           famiglia=k["famiglia"], membro=k["membro"], prefisso=x in camp or r["split"] == "train",
                           segmenti=Counter(t["segmenti"]), riferimento=impronta(t)))
    for f, g in sorted(analisi["strati"].items()):
        x, y = g["ids"]
        esigi(prompts[x, "figura"]["prompt_ids"] == prompts[y, "figura"]["prompt_ids"], "prompt coppia")
        coppie[f] = dict(**g, **alternativa(oggetti[x], oggetti[y], g["tipo"], target[x], target[y]))
    nt = ordine_nt(keys)
    esigi(len(coppie) == 64 and len(camp) == 16 and len(figure) == 144 and len(target) == 176
          and sum(r["prefisso"] for r in gruppi) == 32 and len(prompts) == 208, "copertura")
    ingressi = figure + [r for r in rows if r["condizione"] != "figura"]
    dati = {"ingressi": [dict(r, prompt=prompts[r["id"], r["condizione"]]) for r in ingressi],
            "chiavi": [chiavi[r["id"], r["condizione"]] for r in ingressi], "target": target}
    for nome, obj in dati.items():
        P.write_new_json(out / (nome+".json"), obj)
    return dict(modelli=modelli, pesi=pesi, figure=gruppi, coppie=coppie, nt=nt, prefisso=pref,
                blocchi=["figure-R", "figure-B", "figure-C", "nt-R", "nt-C"], testo="nt-R",
                limiti=dict(figura=512, decisioni=5, nt=8, lunga=3072, storia_T=16),
                bit=["principale", "reiniezioni", "delimitatori"], indice=cpu.INDICE, istanze=S.ISTANZE,
                origine=cpu.leggi(R.ROOT / "config/diagnosi_c3.json"), pannelli=PANNELLI, produzione=run.STORICO,
                file={k: P.sha256_file(out / (k+".json")) for k in dati})
