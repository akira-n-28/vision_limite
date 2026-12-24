"""Verifica CPU della diagnosi dei rami e contrasti entro famiglia o problema."""
from __future__ import annotations

import math
import re
from collections import Counter
from statistics import mean

import diagnosi_avvio as A
import diagnosi_rami as B
from diagnosi_piano import E, P, S, V, cpu, esigi, impronta, pilota, processing, run


def verifica_collaudo(prove, piano, archivio, vecchie):
    scelte = piano["collaudo"]
    casi = list(zip(scelte["grafici"], B.GRAFICI, strict=True)) + [(x, V.NT) for x in scelte["nt"]]
    for r, (m, x, q) in zip(prove, [(m, x, q) for m in "CR" for x, q in casi], strict=True):
        p = archivio[m, x, q]
        replay = {B.COMPLETO: p["token_ids"]}
        if q == V.NT:
            replay = {c: vecchie[m, x, cella]["libera"]["token_ids"] for c, cella in B.CELLE.items()}
        esigi((r["modello"], r["id"], r["compito"]) == (m, x, q) and r["archivio"] == impronta(p)
              and r["ripristini"] == 6 and r["token"] == replay and len(r["ordinario"]) == 64, "collaudo")


def verifica_audit(r, i):
    c = r["assetto"]
    a = r["audit"]
    attesi = {B.COMPLETO: (1, 1, 1), B.P8: (1, 1, 0), B.P16: (1, 0, 1),
              B.SOLO: (1, 0, 0), B.RAMI: (0, 1, 1), B.NULLO: (0, 0, 0)}
    esigi((a["principale"], a["ramo8"], a["ramo16"]) == attesi[c]
          and a["delimitatori"] and a["rms0"] and a["rms1"], "rami")
    n = i["prompt"]["prompt_ids"].count(processing.IMAGE_PAD_ID)
    esigi(len(r["griglia"]) == 1 and processing.image_tokens(r["griglia"][0]) == n
          and n == a["patch"] == a["value_zero"] > 0, "griglia")
    if c == B.NULLO:
        esigi(all(len(a[k]) == 64 for k in ("embedding", "ids", "maschera")), "audit 001")


def controlla(r, piano, ingressi, target, vecchie, tok):
    from diagnosi_c3 import verifica_generazione
    m, c, q, x = B.chiave(r)
    i = ingressi[B.ingresso(r)]
    t = target[q][x] if q in target else None
    v = r["valore"]
    esigi(run.finiti(r) and r["secondi"] >= 0 and r["picco"] > 0 and r["prompt"] == impronta(i["prompt"])
          and r["png"] == i["prompt"]["png"] and r["limite"] == i["limite"]
          and r["modello_sha"] == impronta(piano["modelli"][m])
          and r["riferimento"] == (impronta(t) if t else None), "origine misura")
    verifica_audit(r, i)
    if q == "locale":
        a, b = v["logit"]
        s, d = v["preferenza"], v["vincitore"]
        esigi(v["corretto"] == t["token"][t["membro"]] and v["pari"] == (a == b)
              and math.isclose(v["margine"], a-b, rel_tol=1e-6, abs_tol=1e-7)
              and len(v["vocabolario"]) == 64 and 0 <= s["p"] <= d["p"] <= 1
              and s["rango"] >= 1 and s["pari"] >= 0 and (s["rango"] == 1 or d["argmax"] != v["corretto"])
              and (s["rango"] > 1 or s["pari"] > 0 or d["argmax"] == v["corretto"]), "preferenza locale")
    elif q == "nll":
        esigi(len(v["nll"]) == 16 and min(v["nll"]) >= 0 and v["ce_scarto"] <= 1e-5
              and v["segmenti"] == A.per_segmento(v["nll"], t["segmenti"])
              and v["p_primo"] == math.exp(-v["nll"][0]), "NLL")
    else:
        verifica_generazione(v, tok, i["limite"], 8, [])
        esigi(v["passi"] == len(v["token_ids"]) and len(v["decisioni"]) == min(v["passi"], 8)
              and v["token_prompt"] == len(i["prompt"]["prompt_ids"]), "token o budget")
        if q == V.NT and c in B.CELLE:
            precedente = vecchie[m, x, B.CELLE[c]]
            h = precedente["libera"]
            esigi(h["arresto"] == "sonda" and h["token_ids"] == v["token_ids"][:8]
                  and precedente["griglia"] == r["griglia"], "otto token NT")


def riepilogo(k, g):
    esigi(g["arresto"] == ("eos" if g["eos"] else "limite") and
          (g["eos"] or g["token_generati"] == V.LIMITI[k["condizione"]]), "risposta incompleta")
    voto = E.giudica(k, g["testo"], not g["eos"])
    # Indicatore di revisione. Il voto rimane esattamente quello del correttore.
    estratta = voto["punteggio"]["estratta"] or ""
    if voto["punteggio"]["valore"] is None:
        forma = "non interpretabile"
    elif E.correttore.ha_boxed(g["testo"]):
        forma = "incorniciata"
    elif "=" in estratta or re.search(r"\bis\b", estratta):
        forma = "da esaminare"
    else:
        forma = "numero"
    return dict(voto, forma=forma, token=g["token_generati"], eos=g["eos"], tempo_s=g["tempo_s"],
                sequenza=impronta(g["token_ids"]), breve=g["eos"] and g["token_generati"] <= 4,
                we=g["token_ids"][0] == 1654)


def unisci(dati, nuove, archivio, vecchie):
    chiavi = E.indice_esatto(dati["chiavi"], dati["ingressi"])
    t = [riepilogo(k, archivio["Violetto", x, q]) for (x, q), k in chiavi.items() if q == V.T]
    esigi(len(t) == sum(r["ok"] for r in t) == 32, "T")
    esiti = {}
    for r in dati["attesi"]:
        k = B.chiave(r)
        m, c, q, x = k
        if not r["origine"]:
            misura = nuove[k]
            v, job = misura["valore"], misura["job"]
        else:
            job = r["origine"]
            if job == B.D.INFERENZE[m]:
                v = archivio[m, x, q]
            else:
                esigi(job == B.NT_JOB[m], "job di riuso")
                v = vecchie[m, x, B.CELLE[c]]["riferimento" if q == "nll" else "libera"]
        if q == "locale":
            ref = dati["target"][q][x]
            confronto = ref["intero"][m] if c == B.COMPLETO else None
            info = dict(v, classe=ref["classe"], intero=confronto, membro=ref["membro"],
                        scarto=v["margine"]-confronto if confronto is not None else None,
                        globale=v["corretto"] == v["vincitore"]["argmax"])
        elif q == "nll":
            info = dict(media=v["segmenti"]["totale"]["media"], p_we=v["p_primo"])
        else:
            info = riepilogo(chiavi[x, q], v)
        esiti[k] = dict(r, job=job, fonte=impronta(v), **info)
    B.copertura(dati["attesi"], list(esiti.values()))
    return t, esiti


def incroci(piano, t, esiti, nuove):
    coppie, problemi = [], []
    lunghi = {r["id"] for r in piano["nt"] if r["lunga"]}
    for m in "CR":
        for c in B.ASSETTI:
            casi = [r for (mod, assetto, q, _), r in esiti.items() if (mod, assetto) == (m, c)
                    and q in (*B.GRAFICI, V.NT)]
            indice = {(r["famiglia"], r["condizione"]): r for r in E.famiglie(casi)}
            esigi(len(indice) == 128, "coppie")
            for f in piano["coppie"]:
                pair = {}
                for q in B.GRAFICI:
                    row = indice[f["famiglia"], q]
                    esigi(row["ids"] == f[q] and row["tipo"] == f["tipo"], "ID appaiati")
                    pair[q] = row["entrambe"]
                    pair["cambio_"+q] = row["cambiata"]
                    pair["ok_"+q] = [esiti[m, c, q, x]["ok"] for x in f[q]]
                a, b = [esiti[m, c, "locale", x] for x in f["figura"]]
                if c == B.NULLO:
                    for q in (*B.GRAFICI, "locale"):
                        ids = f["figura"] if q == "locale" else f[q]
                        B.negativo(*(nuove[m, c, q, x] for x in ids))
                    esigi(not any(pair[q] for q in B.GRAFICI), "coppia 001 corretta")
                u, v = a["margine"], b["margine"]
                coppie.append(dict(modello=m, assetto=c, famiglia=f["famiglia"], tipo=f["tipo"], **pair,
                                   classe=a["classe"], margini=[u, v], variazione=v-u, locale=u > 0 > v,
                                   pari=u == 0 or v == 0, globale=a["globale"] and b["globale"]))
            for r in E.conservati(t, casi):
                x = r["id"]
                g = esiti[m, c, V.NT, x]
                problemi.append(dict(r, modello=m, assetto=c, osservato=x in lunghi, breve=g["breve"], we=g["we"],
                                     nll=esiti[m, c, "nll", x]["media"]))
    esigi(len(problemi) == 384 and len(coppie) == 768, "unità")
    return coppie, problemi


def appaiati(valori, nomi):
    colonne = [valori[c] for c in nomi]
    ids = colonne[0].keys()
    esigi(ids and all(d.keys() == ids for d in colonne) and len(nomi) in (2, 4), "contrasto incompleto")
    segni = (1, -1) if len(nomi) == 2 else (1, -1, -1, 1)
    delta = {x: sum(s*d[x] for s, d in zip(segni, colonne)) for x in ids}
    return dict(n=len(delta), differenze=delta, punti=100*mean(delta.values()),
                guadagni=sum(v > 0 for v in delta.values()) if len(nomi) == 2 else None,
                perdite=sum(v < 0 for v in delta.values()) if len(nomi) == 2 else None)


def tabelle(coppie, problemi, esiti):
    tavole, confronti = [], []
    for m in "CR":
        valori = {}
        for c in B.ASSETTI:
            nt = [r for r in problemi if (r["modello"], r["assetto"]) == (m, c)]
            fam = [r for r in coppie if (r["modello"], r["assetto"]) == (m, c)]
            for metrica in ("successo_NT", *B.GRAFICI, "locale", "globale"):
                v = ({r["id"]: r[metrica] for r in nt} if metrica == "successo_NT"
                     else {r["famiglia"]: r[metrica] for r in fam})
                esigi(len(v) == (32 if metrica == "successo_NT" else 64), "denominatore")
                valori.setdefault(metrica, {})[c] = v
            if c == B.COMPLETO:
                esigi([sum(valori[k][c].values()) for k in ("successo_NT", "ordinata", "figura")]
                      == [1, 14 if m == "R" else 16, 0], "riscontro completo")
            for q in (V.NT, *B.GRAFICI):
                rows = [r for (mod, assetto, compito, x), r in esiti.items() if (mod, assetto, compito) == (m, c, q)]
                for tipo in ["tutti"]+sorted({r["tipo"] for r in rows}):
                    def filtra(rs):
                        return [r for r in rs if tipo == "tutti" or r["tipo"] == tipo]
                    g = filtra(rows)
                    tab = dict(modello=m, assetto=c, compito=q, tipo=tipo, n=len(g), corretti=sum(r["ok"] for r in g),
                               senza_valore=sum(r["punteggio"]["valore"] is None for r in g),
                               troncati=sum(r["limite"] for r in g),
                               forme_corrette=Counter(r["forma"] for r in g if r["ok"]),
                               diverse=sum(r["sequenza"] != esiti[m, B.COMPLETO, q, r["id"]]["sequenza"] for r in g))
                    if q == V.NT:
                        sub = filtra(nt)
                        tab.update(conservati=E.quota_conservati(sub), brevi=sum(r["breve"] for r in sub),
                                   we=sum(r["we"] for r in sub), nll=mean(r["nll"] for r in sub),
                                   osservati=E.quota_conservati([r for r in sub if r["osservato"]]),
                                   altri=E.quota_conservati([r for r in sub if not r["osservato"]]))
                    else:
                        sub = filtra(fam)
                        tab.update(coppie=sum(r[q] for r in sub), famiglie=len(sub),
                                   cambi=sum(r["cambio_"+q] is True for r in sub),
                                   non_confrontabili=sum(r["cambio_"+q] is None for r in sub))
                    tavole.append(tab)
        for k, dati in valori.items():
            for nome, nomi in B.CONTRASTI.items():
                confronti.append(dict(modello=m, metrica=k, contrasto=nome, **appaiati(dati, nomi)))
    return tavole, confronti


def valida(out, sha, pre, *jobs):
    piano, digest, dati = B.leggi_piano(pre, sha, finale=True)
    atteso, ricostruiti, archivio, vecchie = B.prepara()
    esigi(all(piano[k] == v for k, v in atteso.items()) and dati == ricostruiti, "piano e materiali originali")
    esigi(len(set(jobs)) == len(jobs) == len(piano["blocchi"]), "job")
    ingressi = E.indice_esatto(dati["ingressi"], dati["chiavi"])
    tok = pilota.processore_cpu().tokenizer
    nuove, impronte, griglie = {}, {}, {}
    for blocco, job in zip(piano["blocchi"], jobs, strict=True):
        base = run.OUT / job
        rep = cpu.leggi(base / "rami-gpu.json")
        esigi(rep["job_id"] == job and rep["pre"] == pre and rep["blocco"] == blocco
              and rep["piano"] == digest and rep["codice"]["commit"] == sha, "provenienza "+job)
        if blocco == "collaudo":
            verifica_collaudo(rep["collaudo"], piano, archivio, vecchie)
            impronte = rep["impronte"]
            esigi(all(impronte[m]["adapter"] == piano["modelli"][m]["tensori"] for m in "RC"), "adapter")
            continue
        righe = S.jsonl(run.verificati(base / "misure.jsonl", rep["misure"]))
        esigi(rep["righe"] == len(righe), "righe")
        B.copertura([r for r in dati["attesi"] if r["blocco"] == blocco], righe)
        for r in righe:
            m = r["modello"]
            esigi(rep["impronte"] == {m: impronte[m]} and griglie.setdefault(r["png"], r["griglia"]) == r["griglia"],
                  "tensori o griglia diversi")
            controlla(r, piano, ingressi, dati["target"], vecchie, tok)
            nuove[B.chiave(r)] = dict(r, job=job)
    esigi(len(nuove) == 4520, "misure nuove")
    t, esiti = unisci(dati, nuove, archivio, vecchie)
    coppie, problemi = incroci(piano, t, esiti, nuove)
    tavole, confronti = tabelle(coppie, problemi, esiti)
    files = {}
    for nome, righe in dict(t=t, esiti=list(esiti.values()), coppie=coppie, problemi=problemi,
                            tabelle=tavole, contrasti=confronti).items():
        f = out / (nome+".jsonl")
        cpu.W.scrivi(f, righe)
        files[nome] = P.sha256_file(f)
    return dict(pre=pre, piano=digest, blocchi=dict(zip(piano["blocchi"], jobs)), file=files, impronte=impronte,
                nuove=Counter(k[2] for k in nuove), totali=Counter(k[2] for k in esiti), testo=len(t))
