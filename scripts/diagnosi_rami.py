"""Confronto 8→0 e 16→1. Piano CPU indipendente dalle misure e riusi verificati."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import diagnosi_piano as D
from diagnosi_piano import E, G, P, R, S, V, cpu, esigi, impronta, run

# Delimitatori sempre appresi. I bit storici restano principale, rami insieme, delimitatori.
COMPLETO, P8, P16, SOLO, RAMI, NULLO = (
    "completo", "principale+8", "principale+16", "solo-principale", "solo-rami", "senza-segnale")
CELLE = {COMPLETO: "111", SOLO: "101", RAMI: "011", NULLO: "001"}
ASSETTI = [COMPLETO, P8, P16, SOLO, RAMI, NULLO]
NT_JOB = dict(R="33462", C="33463")
NOMI = ("R", "C", "Violetto")
GRAFICI = ("figura", "ordinata")
ORIGINI = dict(r="8f8a87e220a56d3df901f38f9d8db6e9e585bb92", istanze="c894d4e44e6f9d2a2f1d02a89a0a73d8f28394bd",
               pacchetti="368f9cd720f0fcb554707f951d8d886459b28e5f", pannelli=D.PANNELLI,
               c=run.STORICO, inferenze=run.STORICO, registro_pilota="2aa8f7671d98b9025cb8a2de439517c173d73543",
               piano_figure="31d400c7d3b589fcb9a1d5a0bd27b6ab66fe5034", nt_segni="e419e046c087fca763f12a462ac843bb120839b6",
               registro_diagnosi="599b8dd05ddce1ab5a677cc1dbc19169501f0588")
CONTRASTI = {**{c+" vs completo": [c, COMPLETO] for c in ASSETTI[1:]},
             "8 con 16": [COMPLETO, P16], "8 senza 16": [P8, SOLO],
             "16 con 8": [COMPLETO, P8], "16 senza 8": [P16, SOLO],
             "interazione": [COMPLETO, P8, P16, SOLO]}


def diagnosi():
    fonte = cpu.leggi(R.ROOT / "config/diagnosi_rami.json")
    file = fonte["file"]
    dati = {}
    for k, sha in file.items():
        raw = run.verificati(run.OUT / k, sha)
        dati[k] = S.jsonl(raw) if k.endswith(".jsonl") else json.loads(raw)
    piano = dati["33455/diagnosi-piano.json"]
    verifica = dati["33465/diagnosi-verifica.json"]
    digest = file["33455/diagnosi-piano.json"]
    esigi(piano["job_id"] == "33455" and piano["codice"]["commit"] == ORIGINI["piano_figure"]
          and verifica["job_id"] == "33465" and verifica["codice"]["commit"] == ORIGINI["nt_segni"]
          and verifica["piano"] == digest and verifica["recupero"]["job"] == "33464", "diagnosi storica")
    for nome in ("coppie", "punteggi"):
        esigi(verifica["file"][nome] == file[f"33465/{nome}.jsonl"], nome)
    for job in (*NT_JOB.values(), "33464"):
        rep = dati[job+"/diagnosi-gpu.json"]
        esigi(rep["job_id"] == job and rep["codice"]["commit"] == ORIGINI["nt_segni"]
              and rep["piano"] == digest and rep["pre"] == "33455", job)
        if job == "33464":
            esigi(rep["selezione"] == file[job+"/segni.json"] and rep["misure"] == file[job+"/margini.jsonl"],
                  "supplemento")
        else:
            esigi(rep["misure"] == file[job+"/misure.jsonl"] and verifica["blocchi"][rep["blocco"]] == job, job)
    return fonte, dati


def verifica_membro(u, v, png, i, tipo, punto, gold):
    esigi(u["prompt"]["png"] == v["prompt"]["png"] == png
          and u["testo"] == G.domanda(i, D.C.TIPI[tipo])
          and v["testo"] == f"What is the y-coordinate of point {i.lettera(punto)}?"
          and gold == str(i.punti()[punto][1]), "abbinamento membro")


def abbina(analisi, istanze, keys, ingressi, dati):
    """I due ID cambiano con la domanda. Ricostruisce punto, gold e prefisso prima di usare i margini."""
    fig = {(r["famiglia"], r["membro"]): r for r in istanze if r["split"] == "fig"}
    target = dati["33455/target.json"]
    segni = dati["33464/segni.json"]
    supplemento = {(r["modello"], r["id"]): r for r in dati["33464/margini.jsonl"]}
    storici = {(r["modello"], r["famiglia"]): r for r in dati["33465/coppie.jsonl"]}
    idx = {(k["famiglia"], k["membro"], k["condizione"]): k for k in keys if k["condizione"] in GRAFICI}
    coppie, locali = [], {}
    for f, g in sorted(analisi["strati"].items()):
        a, b = [G.da_specifica(fig[f, j]["specifica"]) for j in (0, 1)]
        x, y = g["ids"]
        info = D.alternativa(a, b, g["tipo"], target[x], target[y])
        esigi(info["allineata"], "allineamento")
        tipo = "segno" if set(info["token"]) == {220, 481} else "cifra"
        esigi((tipo == "segno") == (f in segni), "classe")
        if f in segni:
            esigi(segni[f] == dict(info, ids=g["ids"], tipo=g["tipo"]), "segno")
        for m in "RC":
            s = storici[m, f]
            esigi(all(s[k] == v for k, v in {**info, **g}.items()), "allineamento 33465")
            if f in segni:
                esigi(s["recupero"] == "33464" and
                      [supplemento[m, i]["margine"] for i in (x, y)] == s["margini"], "margini 33464")
        ids = {}
        for q in GRAFICI:
            u, v = [idx[f, j, q] for j in (0, 1)]
            ids[q] = [u["id"], v["id"]]
            p, r = [ingressi[i, q] for i in ids[q]]
            esigi(p["testo"] == r["testo"] and p["prompt"]["prompt_ids"] == r["prompt"]["prompt_ids"]
                  and u["gold"] != v["gold"], "domanda o gold della coppia")
        esigi(ids["figura"] == [x, y] and not set(ids["ordinata"]) & {x, y}, "ID figura")
        for j, i in enumerate((a, b)):
            u, v = [ingressi[ids[q][j], q] for q in GRAFICI]
            verifica_membro(u, v, fig[f, j]["png"], i, g["tipo"], info["punto"], idx[f, j, "ordinata"]["gold"])
            locali[ids["figura"][j]] = dict(storia=target[x]["ids"][:info["indice"]], token=info["token"],
                                             membro=j, classe=tipo, intero={m: storici[m, f]["margini"][j] for m in "RC"})
        coppie.append(dict(famiglia=f, tipo=g["tipo"], **ids))
    esigi(len(idx) == 256 and len(locali) == 128 and len(segni) == 21 and
          Counter(r["tipo"] for r in coppie) == dict(apertura=32, pendenza=32), "famiglie")
    return coppie, locali


def chiave(r):
    return tuple(r[k] for k in ("modello", "assetto", "compito", "id"))


def ordine(j, m, varianti):
    # Ogni coppia di unità consecutive inverte l'ordine. Due rotazioni complete ogni 2n unità.
    k = (j//2) % len(varianti)
    giro = varianti[k:]+varianti[:k]
    if (j % 2 == 1) != (m == "R"):
        giro.reverse()
    return giro+[c for c in ASSETTI if c not in giro]


def elenco(coppie, nt):
    """Rotazione delle cinque varianti, alternanza esatta 8/16 anche nei quattro NT già osservati."""
    out, blocchi = [], ["collaudo"]
    def aggiungi(q, x, origine=None):
        out.append(dict(modello=m, assetto=c, compito=q, id=x, blocco=None if origine else blocco, origine=origine))

    for m in "CR":
        for nome, gruppi, n in (("grafici", coppie, 16), ("nt", nt, 8)):
            for j, gruppo in enumerate(gruppi):
                blocco = f"{nome}-{m}-{j//n}"
                if j % n == 0:
                    blocchi.append(blocco)
                if nome == "grafici":
                    for c in ordine(j, m, ASSETTI[1:]):
                        for q in GRAFICI:
                            for x in gruppo[q]:
                                aggiungi(q, x, D.INFERENZE[m] if c == COMPLETO else None)
                    for c in ordine(j, m, ASSETTI):
                        for x in gruppo["figura"]:
                            aggiungi("locale", x)
                else:
                    x = gruppo["id"]
                    for c in ordine(j, m, ASSETTI[1:3] if gruppo["lunga"] else ASSETTI[1:]):
                        origine = NT_JOB[m] if gruppo["lunga"] and c in CELLE else None
                        aggiungi(V.NT, x, D.INFERENZE[m] if c == COMPLETO else origine)
                    for c in ordine(j, m, ASSETTI[1:3]):
                        aggiungi("nll", x, NT_JOB[m] if c in CELLE else None)
    esigi(len(set(map(chiave, out))) == len(out), "chiave ripetuta")
    for q, total, riuso in (("figura", 1536, 256), ("ordinata", 1536, 256), (V.NT, 384, 88),
                            ("locale", 1536, 0), ("nll", 384, 256)):
        rows = [r for r in out if r["compito"] == q]
        esigi(len(rows) == total and sum(bool(r["origine"]) for r in rows) == riuso, q)
    return blocchi, out


def copertura(attesi, righe):
    esigi([{k: r[k] for k in attesi[0]} for r in righe] == attesi, "copertura o ordine")


def pilota(rows, keys, ingressi, modelli, tok):
    rep = D.storico("33420", "punteggio.json")
    voti = D.storico("33420", "per_id.jsonl")
    esigi(rep["job_id"] == "33420" and rep["codice"]["commit"] == run.STORICO, "33420")
    archivio, nt = {}, {}
    for m in NOMI:
        job = D.INFERENZE[m]
        info = D.storico(job, "inferenza.json")
        esigi(rep["inferenze"][m] == job and info["file"]["sviluppo"] ==
              cpu.leggi(R.ROOT/"config/diagnosi_c3.json")["file"][job+"/sviluppo.jsonl"], "inferenza")
        casi = [i for i in rows if (i["condizione"] == V.T) == (m == "Violetto")]
        def seleziona(rs):
            return E.indice_esatto([r for r in rs if r["condizione"] in (*GRAFICI, V.NT, V.T)], casi)
        pred = seleziona(D.storico(job, "sviluppo.jsonl"))
        esiti = seleziona(r for r in voti if r["modello"] == m)
        for k, p in pred.items():
            i = dict(ingressi[k])
            prompt = i.pop("prompt")
            voto = E.valida_predizione(p, i, keys[k], modelli[m], prompt["prompt_ids"], tok)
            esigi(esiti[k]["sha_predizione"] == impronta(p) and all(esiti[k][a] == b for a, b in voto.items())
                  and p["png"] == prompt["png"] and p["domanda"] == i["testo"] and p["limite"] == i["limite"]
                  and p["passi"] == len(p["token_ids"]), "predizione storica")
            archivio[m, k[0], k[1]] = p
            if m == "Violetto":
                ids = p["token_ids"][:16]
                esigi(voto["ok"] and len(ids) == 16 and D.EOS not in ids and ids[0] == 1654, "T")
                nt[k[0]] = dict(ids=ids, segmenti=["We"]+["2-16"]*15)
    return archivio, nt


def sonde(nt, dati, ingressi, keys, archivio, target, tok):
    from diagnosi_c3 import verifica_generazione
    import diagnosi_avvio as A
    voti = {(r["modello"], r["id"], r["cella"]): r for r in dati["33465/punteggi.jsonl"] if "cella" in r}
    out = {}
    for m, job in NT_JOB.items():
        righe = [r for r in dati[job+"/misure.jsonl"] if r["modello"] == m and r["cella"] in CELLE.values()]
        for r in righe:
            x, c = r["id"], r["cella"]
            lunga = nt[x]["lunga"]
            ref, g = r["riferimento"], r["libera"]
            verifica_generazione(g, tok, 8 if c == "111" else nt[x]["limite"], 8, [])
            esigi(g["token_prompt"] == len(ingressi[x, V.NT]["prompt"]["prompt_ids"])
                  and len(ref["nll"]) == 16 and ref["segmenti"] == A.per_segmento(ref["nll"], target[x]["segmenti"])
                  and run.finiti(r), "sonda NT")
            if c == "111":
                A.riscontro(g, archivio[m, x, V.NT])
                esigi(g["eos"] and g["archivio"] == impronta(archivio[m, x, V.NT]), "111")
            elif lunga:
                esigi(g["arresto"] != "sonda" and E.giudica(keys[x, V.NT], g["testo"], not g["eos"])["punteggio"]
                      == voti[m, x, c]["libera"], "voto NT")
            else:
                esigi(g["arresto"] == "sonda" and g["passi"] == 8, "primi otto")
            out[m, x, c] = r
    esigi(len(out) == 256, "NT storici")
    return out


def prepara():
    fonte, dati = diagnosi()
    storico = dati["33455/diagnosi-piano.json"]
    modelli, pesi = D.verifica_modelli(NOMI)
    esigi(modelli == {m: storico["modelli"][m] for m in NOMI} and pesi == storico["pesi"], "identità 33455")
    idx = run.indice()
    ist = S.jsonl(run.verificati(Path(idx["origine"]) / "istanze.jsonl", S.ISTANZE))
    inputs, keys = map(list, zip(*V.pannelli(ist, False)))
    esigi(S.jsonl(S.file_pac(idx, "sviluppo/ingressi.jsonl")) == inputs and
          S.jsonl(S.file_pac(idx, "chiavi/sviluppo.jsonl")) == keys, "33401")
    pre = D.storico("33404", "pannelli.json")
    analisi = D.storico("33404", "analisi.json")
    esigi(pre["codice"]["commit"] == D.PANNELLI and pre["indice"] == cpu.INDICE and
          pre["istanze"] == idx["istanze"] == S.ISTANZE and E.piano_analisi(ist, keys) == analisi, "33404")
    rows = [i for i in inputs if i["condizione"] in (*GRAFICI, V.T, V.NT)]
    chiavi = S.valida_chiavi(inputs, keys)
    png = {f: S.file_pac(idx, "sviluppo/"+f) for f in {i["immagine"] for i in rows if i["immagine"]}}
    for f, raw in png.items():
        if f.startswith("bianco-"):
            esigi(D.D.immagine(raw).getextrema() == ((255, 255),)*3, "bianco")
    proc = D.pilota.processore_cpu()
    prompts = S.programma(proc, rows, png)
    prog = D.storico("33404", "programma.json")
    esigi(all(p in prog for p in prompts), "prompt 33404")
    ingressi = [dict(i, prompt=p) for i, p in zip(rows, prompts, strict=True)]
    by_id = E.indice_esatto(ingressi, rows)
    esigi(all(i in dati["33455/ingressi.json"] for i in ingressi if i["condizione"] != "ordinata"), "33455")
    coppie, locali = abbina(analisi, ist, keys, by_id, dati)
    nt = D.ordine_nt(keys)
    esigi(nt == storico["nt"], "selezione NT")
    archivio, target = pilota(rows, chiavi, by_id, modelli, proc.tokenizer)
    esigi(all(t == dati["33455/target.json"][x] for x, t in target.items()), "storia T")
    vecchie = sonde({r["id"]: r for r in nt}, dati, by_id, chiavi, archivio, target, proc.tokenizer)
    pannello = [dict(id=r["id"], tipo=r["tipo"], lunga=r["lunga"]) for r in nt]
    blocchi, attesi = elenco(coppie, pannello)
    orig = cpu.leggi(R.ROOT / "config/diagnosi_c3.json")
    orig["file"] = {k: v for k, v in orig["file"].items() if k[:5] not in ("33411", "33417")}
    piano = dict(modelli=modelli, pesi=pesi, coppie=coppie, nt=pannello, celle=CELLE,
                 blocchi=blocchi, limiti={q: V.LIMITI[q] for q in (*GRAFICI, V.T, V.NT)},
                 contrasti=CONTRASTI, campione=analisi["campione"], collaudo=dict(
                     grafici=[coppie[0][q][0] for q in GRAFICI], nt=[r["id"] for r in nt if not r["lunga"]][:2]),
                 origini=ORIGINI, pilota=orig, diagnosi=fonte, indice=cpu.INDICE, istanze=S.ISTANZE)
    file = dict(ingressi=ingressi, chiavi=[chiavi[i["id"], i["condizione"]] for i in rows],
                target=dict(locale=locali, nll=target), attesi=attesi)
    return piano, file, archivio, vecchie


def piano_cpu(out):
    piano, dati, _, _ = prepara()
    for k, v in dati.items():
        P.write_new_json(out / (k+".json"), v)
    return dict(piano, file={k: P.sha256_file(out / (k+".json")) for k in dati})


def leggi_piano(pre, sha, *, finale=False):
    import hashlib
    base = run.OUT / pre
    raw = (base / "rami-piano.json").read_bytes()
    piano = json.loads(raw)
    esigi(piano["job_id"] == pre and piano["codice"]["commit"] == sha and piano["origini"] == ORIGINI,
          "identità piano rami")
    nomi = ["ingressi", "attesi", "target"] + (["chiavi"] if finale else [])
    dati = {k: json.loads(run.verificati(base / (k+".json"), piano["file"][k])) for k in nomi}
    esigi(elenco(piano["coppie"], piano["nt"]) == (piano["blocchi"], dati["attesi"]), "piano rami")
    return piano, hashlib.sha256(raw).hexdigest(), dati


def ingresso(r):
    _, _, q, x = chiave(r)
    return x, {"locale": "figura", "nll": V.NT}.get(q, q)


def impronte(model, atteso):
    adapter = D.tech.impronta_adapter(model)
    esigi(adapter == atteso["tensori"], "tensori adapter")
    congelati = {k: cpu.trainer.impronta_sintetica(cpu.trainer.impronta(getattr(model, k)))
                 for k in ("vision", "language_model")}
    return dict(adapter=adapter, **congelati)


def collaudo(model, proc, piano, ingressi, m):
    import torch
    import diagnosi_avvio as A
    import diagnosi_nt as N
    scelte = piano["collaudo"]
    pred = {(i["id"], i["condizione"]): i for i in D.storico(D.INFERENZE[m], "sviluppo.jsonl")}
    job = NT_JOB[m]
    path = job+"/misure.jsonl"
    raw = run.verificati(run.OUT / path, piano["diagnosi"]["file"][path])
    nt = {(r["id"], r["cella"]): r["libera"] for r in S.jsonl(raw) if r["modello"] == m}
    prove = []
    casi = list(zip(scelte["grafici"], GRAFICI, strict=True)) + [(x, V.NT) for x in scelte["nt"]]
    for k in casi:
        x, q = k
        batch = A.lotto(proc, ingressi[k])
        ref = N.prefill(model, batch)
        libero = A.osserva(model, batch, proc.tokenizer, V.LIMITI[q], 8, controlla_cache=True)
        A.riscontro(libero, pred[k])
        esigi(libero["token_ids"] == pred[k]["token_ids"] and libero["eos"], "ordinario")
        confronti = {}
        for c in ASSETTI:
            with N.intervento(model, c):
                z = N.prefill(model, batch)
            if c == COMPLETO:
                esigi(torch.equal(ref, z), "completo vs ordinario")
            if c == COMPLETO or (q == V.NT and c in CELLE):
                with N.intervento(model, c):
                    g = A.osserva(model, batch, proc.tokenizer, 8, 8, controlla_cache=True)
                storico = nt[x, CELLE[c]] if q == V.NT else libero
                esigi(g["token_ids"] == storico["token_ids"] and g["decisioni"] == storico["decisioni"],
                      "parità "+x+" "+c)
                confronti[c] = g["token_ids"]
            esigi(torch.equal(ref, N.prefill(model, batch)), "ripristino dopo "+c)
        prove.append(dict(id=x, compito=q, modello=m, archivio=impronta(pred[k]), token=confronti,
                          ordinario=A.digest(ref), ripristini=len(ASSETTI)))
    return prove


def misura_singola(model, batch, tok, c, compito, limite, target):
    import diagnosi_avvio as A
    import diagnosi_nt as N
    with N.intervento(model, c) as audit:
        if compito == "locale":
            valore = A.locale(model, batch, target)
        elif compito == "nll":
            valore = A.condizionata(model, batch, target, verifica=True)
        else:
            esigi(target is None and compito in (*GRAFICI, V.NT), "libera")
            valore = A.osserva(model, batch, tok, limite, 8, controlla_cache=True)
        if c == NULLO:
            audit["maschera"] = A.digest(batch["attention_mask"])
    return dict(valore=valore, audit=audit, griglia=batch["spatial_shapes"].tolist())


def negativo(a, b):
    esigi(a["griglia"] == b["griglia"] and a["audit"] == b["audit"] and a["assetto"] == b["assetto"] == NULLO
          and a["compito"] == b["compito"] and a["modello"] == b["modello"], "ingressi 001")
    u, v = a["valore"], b["valore"]
    if a["compito"] == "locale":
        esigi(all(u[k] == v[k] for k in ("vocabolario", "logit", "margine", "vincitore")), "logit 001")
    else:
        esigi(u["token_ids"] == v["token_ids"], "greedy 001")


def misure(model, proc, piano, ingressi, target, attesi):
    import diagnosi_avvio as A
    precedente = None
    for r in attesi:
        m, c, q, x = chiave(r)
        i = ingressi[ingresso(r)]
        batch = A.lotto(proc, i)
        t = target[q][x] if q in target else None
        row = dict(r, prompt=impronta(i["prompt"]), png=i["prompt"]["png"], limite=i["limite"],
                   riferimento=impronta(t) if t else None, modello_sha=impronta(piano["modelli"][m]),
                   **misura_singola(model, batch, proc.tokenizer, c, q, i["limite"], t))
        if c == NULLO and q in (*GRAFICI, "locale"):
            if precedente is None:
                precedente = row
            else:
                negativo(precedente, row)
                precedente = None
        yield row
    esigi(precedente is None, "controllo 001 incompleto")
