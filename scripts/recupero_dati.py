"""Solo CPU. Generatore a memoria limitata, prima prova di resa poi quote complete."""
from __future__ import annotations

import io
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import algebra_grafico as pilota
from limite_vl import algebra_grafico as G, f1_dati, provenance as P, recupero_c3 as C

ROOT = pilota.ROOT
STORICO = {"istanze.jsonl": "7be011bcd2c14f17300d37be8a64f63d99f839e7ee26be5b82f96af6c3203c65",
           "prova/istanze.jsonl": "1f5e6343c0b9a3eb156f3b58557b9ffd99310535422e337a487fd27397c65f1e"}
RIF = ROOT / "config/runs/c3-mm1-riferimento-32194.json"
LIMITE = 2_000_000  # per flusso


def esclusioni():
    rif = json.loads(RIF.read_text())
    for path, digest in [(pilota.SELEZIONE_C3, rif["corpus"]["manifest_sha256"]),
                         (pilota.COPPIE_PILOTA, rif["valutazione"]["insiemi"]["manifest_sha256"])]:
        base = (ROOT / path).parent
        f1_dati.verifica_file_insiemi(base, [Path(path).name], f1_dati.leggi_manifest(base, digest))
    idx = pilota.indici(SimpleNamespace(corpus=pilota.CORPUS_V4, insiemi=pilota.COPPIE_PILOTA,
                                        selezione=pilota.SELEZIONE_C3))
    C.esigi(len(idx["escluse"]) == 11693 and len(idx["viste_c3"]) == 4371, "copertura storica")
    used = {"g/" + d for d in idx["escluse"]}
    used.update("png/" + r["sha256"] for r in pilota.leggi_jsonl(ROOT / pilota.SELEZIONE_C3))
    for nome, sha in STORICO.items():
        path = ROOT / pilota.PACCHETTO / nome
        C.esigi(P.sha256_file(path) == sha, nome)
        for r in pilota.leggi_jsonl(path):
            used.update(C.indici(G.da_specifica(r["specifica"])))
            used.add("png/" + r["sha256_png"])
    return used, idx


def disegna(i):
    import numpy as np
    try:
        im, layout = G.rendi(i)
    except ValueError as exc:
        return "resa: " + str(exc), None
    errori, _ = pilota.verifica_figura(i, np.asarray(im), layout)
    if errori:
        return errori[0], None
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "", buf.getvalue()


def prova(arg):
    """Nessuna cache delle figure scartate. Prima variante ammissibile in ordine di distanza."""
    i, tipo = arg
    why, png = disegna(i)
    scarti = Counter()
    if why:
        return why, [], scarti
    if tipo not in C.TIPI:
        return "", [(i, png)], scarti
    for y in G.nuovi_valori(i, tipo):
        v = G.controfattuale(i, tipo, y)
        errori = G.problemi_matematici(v) if v.a else ["parabola degenere"]
        if errori:
            scarti[errori[0]] += 1
            continue
        C.verifica_coppia(i, v, tipo)
        why, altro = disegna(v)
        if not why:
            return "", [(i, png), (v, altro)], scarti
        scarti[why] += 1
    return "nessuna variante ammessa", [], scarti


def candidati(split, tipo, lato, storico, seme=C.SEME, limite=LIMITE, coda=None):
    scarti = Counter()
    for n in range(limite):
        chiave = f"recupero/{seme}/{split}/{tipo}/{n}"
        i = G.campiona(chiave, True if tipo == "pendenza" else None)
        if i is None:
            scarti["estrazione"] += 1
        elif min(i.stile["width"], i.stile["height"]) < lato:
            scarti["lotto lungo: lato"] += 1
        elif err := G.problemi_matematici(i):
            scarti[err[0]] += 1
        elif tipo == "apertura" and i.k == i.c:
            scarti["prodotto indipendente"] += 1
        elif C.indici(i) & storico:
            scarti["storico"] += 1
        else:
            yield n+1, chiave, i, scarti
            scarti = Counter()
    if coda is not None:
        coda.update(scarti)


def prova_cronometrata(arg):
    t = time.process_time()
    risultato = prova(arg)
    return risultato, time.process_time()-t


def genera(out, pool, quota, storico, usati, idx, parziale=False, *, seme=C.SEME, limite=LIMITE, massimo=False):
    split, tipo, obiettivo, lato = quota
    coda = Counter()
    flusso = candidati(split, tipo, lato, storico, seme, limite, coda)
    scarti, varianti, righe = Counter(), Counter(), []
    start = time.monotonic()
    cpu = 0.
    n = presi = 0
    while presi < obiettivo:
        blocco = list(islice(flusso, min(64, max(8, (obiettivo-presi)*4))))
        if not blocco:
            scarti.update(coda)
            n = limite
            break
        args = [(i, tipo) for _, _, i, _ in blocco]
        if massimo:
            risultati, costi = zip(*pool.map(prova_cronometrata, args))
            cpu += sum(costi)
        else:
            risultati = pool.map(prova, args)
        for (n, key, _, saltati), (why, gruppo, rifiuti) in zip(blocco, risultati):
            scarti.update(saltati)
            varianti.update(rifiuti)
            if why:
                scarti[why] += 1
                continue
            fam = C.famiglia([i for i, _ in gruppo])
            rows = []
            for j, (i, png) in enumerate(gruppo):
                sha = pilota.sha_byte(png)
                if (C.indici(i) | {"png/" + sha}) & usati:
                    scarti["collisione base" if j == 0 else "collisione variante"] += 1
                    break
                rows.append(dict(split=split, tipo=tipo, indice=presi, chiave=key, famiglia=fam, membro=j,
                                 png=sha, geometria=G.digest_geometria(i), problema=G.digest_problema(i),
                                 specifica=G.specifica(i), finestra=G.finestra(i),
                                 gold={op: G.gold(i, op) for op in G.ALGEBRICI},
                                 esposizione=pilota.esposizione_istanza(i, idx)))
            else:
                C.verifica_famiglia(rows, usati)
                for r, (_, data) in zip(rows, gruppo):
                    pilota.scrivi_byte(out / "png" / (r["png"] + ".png"), data)
                righe.extend(rows)
                presi += 1
                if presi % 64 == 0:
                    print(split, tipo, presi, n, flush=True)
                if presi == obiettivo:
                    break
    stat = dict(split=split, tipo=tipo, tentativi=n, ammesse=presi, scarti=scarti, scarti_varianti=varianti,
                secondi=round(time.monotonic()-start, 2))
    print(split, tipo, presi, "/", n, stat["secondi"], flush=True)
    if massimo:
        stat["cpu_prove_incluse_speculative"] = cpu
    if not parziale:
        pilota.scrivi_jsonl(out / f"{split}-{tipo}.jsonl", righe)
        P.write_new_json(out / f"{split}-{tipo}.json", stat)
    C.esigi((massimo or presi == obiettivo) and n == presi + sum(scarti.values()), f"quota {quota} incompleta")
    return righe, stat


def main(out):
    pilota.nel_job("recupero-dati")
    out.mkdir(parents=True)
    (out / "png").mkdir()
    storico, idx = esclusioni()
    usati = storico.copy()
    protocollo = dict(seme=C.SEME, quote=C.QUOTE, storico=STORICO, indici=idx["info"],
                      esclusioni=C.impronta(sorted(storico)), versioni=pilota.versioni_librerie(),
                      codice=P.code_identity(), job=os.environ["SLURM_JOB_ID"])
    P.write_new_json(out / "protocollo.json", protocollo)
    print(json.dumps(protocollo))
    righe, stats = [], []
    with ProcessPoolExecutor(max_workers=int(os.environ["SLURM_CPUS_PER_TASK"])) as pool:
        # Il prefisso di otto geometrie è parte del campione, non viene rigenerato.
        for quota in C.QUOTE:
            rows, info = genera(out, pool, quota, storico, usati, idx)
            righe.extend(rows)
            stats.append(info)
            if len(righe) == 8:
                P.write_new_json(out / "resa.json", stats)
                print("Resa iniziale", sum(s["tentativi"] for s in stats), "tentativi per 8 geometrie")
    pilota.scrivi_jsonl(out / "istanze.jsonl", righe)
    P.write_new_json(out / "esito.json", dict(istanze=P.sha256_file(out / "istanze.jsonl"),
                                              conteggi=Counter(r["split"] for r in righe), flussi=stats))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
