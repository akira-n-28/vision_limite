"""Lettura selettiva e verifica del piano tecnico, anche dalle copie leggere sul Mac."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import batteria_origini as O
import continuazioni_contratto as C
from continuazioni_contratto import esigi, leggi_json, leggi, P, K
from limite_vl import calibrazione as S, ricetta, caricamento


def file(f, ref):
    esigi(f.resolve() == f and f.is_file() and f.stat().st_nlink == 1 and
          dict(P.file_entry(f), path=str(O.ROOT/f.parent.name/f.name)) == ref, str(f))


def genitori(root=O.ROOT):
    ix = root/"33643/indice.json"
    esigi(ix.resolve() == ix and P.sha256_file(ix) == O.INDICI["33643"], "indice 33643")
    file(ix.with_name("matrice.json"), leggi_json(ix)["files"]["matrice.json"])
    slots = O.associa(root, esplicita=True)
    for via, (nome, ric, adapter) in S.ORIGINI.items():
        x = slots[via+"-esplicita"]
        esigi(x["run"] == nome and x["ricetta"] == ric and x["file"][O.ADAPTER] == adapter, via)
    return slots


def integrita():
    slots = genitori()
    return dict(genitori=O.archivio(slots, solo_finale=True), snapshot=O.snapshot(slots))


def verifica_famiglie(rows):
    fam = defaultdict(dict)
    for r in rows:
        esigi((r["fonte"] == "testo") == (r["png"] is None), "modalità")
        if r["fonte"] == "testo":
            esigi(r["compito"] in ("testo/sistema", "testo/quadratica"), "testo riservato")
        if r["fonte"] == "algebra":
            g = fam[r["famiglia"]]
            esigi(r["compito"] not in g, "duplicato")
            g[r["compito"]] = r["meta"]["op"]
    for g in fam.values():
        esigi(len(g) == 4 and {g["algebra/figura"], g["algebra/premesse"]} == {"somma", "prodotto"}
              and g["algebra/lettura"] is g["algebra/estrazione"] is None, "complementarità")
    return len(fam)


def coppie(rows, micro, *, canonico=False):
    if canonico:
        esigi([r["fonte"]=="testo" for r in rows]==[False]*6+[True]*2 and
              all(r["patch"] for r in rows[:6]) and sum(bool(r["patch"]) for r in rows[6:])<=1,"ruoli")
        vis,txt = range(6),[6,7]
    else:
        vis = [i for i, r in enumerate(rows) if r["patch"]]
        txt = [i for i, r in enumerate(rows) if not r["patch"]]
    esigi(len(vis) == 6 and len(txt) == 2 and sum(r["fonte"] == "algebra" for r in rows) == 4, "mix")
    a, b, *altri = vis
    gruppi = [[a, txt[0]], [b, txt[1]], altri[:2], altri[2:]]
    K.visione_utile(gruppi, rows)
    for g, m in zip(gruppi, micro, strict=True):
        esigi([rows[i]["id"] for i in g] == m["ids"] and sum(rows[i]["utili"] for i in g) == m["t"] > 0,
              "coppia o t")
    return gruppi


def selezione(via, root=O.ROOT):
    collegamenti = {}
    prodotti = (("candidato.jsonl",), ("per-id.jsonl", "lotti.jsonl", "contratto.json"), ("controlli.json",))
    indici = {}
    for (job, h), nomi in zip(S.INDICI.items(), prodotti, strict=True):
        d = root/job
        f = d/"indice.json"
        esigi(f.resolve() == f and P.sha256_file(f) == h, "indice "+job)
        x = indici[job] = leggi_json(f)
        esigi(x["ok"] is True and x["job"] == job and x["precedenti"] == collegamenti, "indici")
        collegamenti[job] = h
        for nome in nomi:
            file(d/nome, x["files"][nome])
    a, b = root/"33652", root/"33653"
    rows = leggi(a/"candidato.jsonl")
    esigi(leggi_json(root/"33654/controlli.json") == indici["33654"]["stats"] == indici["33652"]["stats"]
          and verifica_famiglie(rows) == 168 and len({r["id"] for r in rows}) == len(rows) == 1696, "candidato")
    lotti, resto = C.piano(rows)
    esigi(len(resto) == 352 and len(lotti) == 168, "fuori lotto")
    pn = S.piano(lotti)
    per_id, parti = defaultdict(list), {}
    for r in leggi(b/"per-id.jsonl"):
        if r["lotto"] in S.LOTTI:
            per_id[r["via"], r["lotto"]].append(r)
    for r in leggi(b/"lotti.jsonl"):
        if r["comune"] is True and r["capacita"] == 2 and r["via"] == via:
            parti[r["lotto"]] = r["micro"]
    stats, scene, gruppi = {}, [], []
    for j, ids in zip(S.LOTTI, pn.lotti, strict=True):
        g = per_id[via, j]
        esigi(tuple(r["id"] for r in g) == ids, "ordine logico")
        for v in S.ORIGINI:
            K.confronta(g, per_id[v, j])
        gruppi.append(coppie(g, parti[j]))
        for r, s in zip(lotti[j], g, strict=True):
            esigi(all(r[k] == s[k] for k in ("id", "famiglia", "png", "fonte", "compito")), "metadati")
            stats[r["id"]] = s
            scene.append(dict(r, scena=r["id"]))
    token = Counter()
    for r in stats.values():
        token[r["fonte"] if r["fonte"] in ("algebra", "testo") else "altro"] += r["utili"]
    png = {r["png"] for r in scene if r["png"]}
    esigi(len(stats) == 192 and len({r["famiglia"] for r in scene}) == 180 and len(png) == 136 and
          token == dict(algebra=17104, altro=317, testo=2603) and
          [m["t"] for m in parti[0]] == [57, 55, 418, 306], "conteggi")
    for h in png:
        esigi(indici["33652"]["files"]["png/"+h+".png"]["sha256"] == h, "png")
    return dict(piano=pn, scenes=scene, stats=stats, gruppi=gruppi, micro=parti, token=dict(token))


def esempi(proc, dati, passo, nomi, *, sonda=False):
    esigi(tuple(nomi) == dati["piano"].lotti[passo], "ordine prefetch")
    es, rows = [], []
    for n in nomi:
        r = dati["record"][n]
        im = None if r["png"] is None else K.dati.immagine(dati["pngs"][r["png"]])
        e, stat, target = (K.verifica_v2 if dati.get("versione")==2 else K.verifica)(proc, r, im)
        C.pixel(e, im)
        row = dati["stats"][n]
        esigi(n == r["id"] == row["id"] and C.C.impronta(e.input_ids.tolist()) == row["input"] and
              C.C.impronta(target) == row["target"] and all(row[k] == v for k, v in stat.items()), "ingresso "+n)
        es.append(e)
        rows.append(row)
    replay = "replay" in dati.get("ricetta",{})
    esigi(coppie(rows, dati["micro"][dati.get("indici",S.LOTTI)[passo]],canonico=replay)
          == dati["gruppi"][passo], "partizione")
    if replay and not sonda:
        import replay_ingresso
        es = replay_ingresso.adatta(proc,dati,passo,es)
    return es


def prepara(ric, cfg, paths):
    via = ric["via"]
    padre = genitori()[via+"-esplicita"]
    ck = paths["adapter_iniziale"]
    dest = paths["destinazione"]
    base = "tecnica-57d61b9" if "numerica" in ric else "tecnica-9e18747"
    if ric.get("numerica",{}).get("modo")==S.MODO:
        base = S.RADICE
    v = ric.get("vincoli")
    if v:
        scientifico = ric.get("autorizzazione") in (S.SCIENZA,S.REPLAY)
        base = ric["autorizzazione"] if scientifico else S.NUOVA
        for j,h in v["indici"].items():
            esigi(P.sha256_file(O.ROOT/j/"indice.json")==h,"indice CPU")
    esigi(ck == ck.resolve() == Path(padre["percorso"]) and paths["corpus"] == O.ROOT/(v["dati"] if v else "33652")
          and dest == dest.resolve() == O.ROOT.parent/base/ric["nome"], "radici")
    file_adapter = ck/"vl_adapter.safetensors"
    esigi(file_adapter.resolve() == file_adapter and P.sha256_file(file_adapter) == padre["file"][O.ADAPTER],
          "adapter")
    if v:
        dati = leggi_v2(via,paths["corpus"],O.ROOT/v["piano"],scientifico=scientifico)
        x = leggi_json(O.ROOT/v["piano"]/"selezione.json")
        esigi(x["piano"]==v["flusso"] and dati["indici"]==v["lotti"] and
              all(v[k]==x[k] for k in ("contratto","selezione")),"vincoli")
        contratto = leggi_json(O.ROOT/v["piano"]/"contratto.json")
    else:
        dati = selezione(via)
        contratto = leggi_json(O.ROOT/"33653/contratto.json")
    for n, h in contratto["sorgenti"].items():
        esigi(P.sha256_file(Path("src/limite_vl")/n) == h, "contratto "+n)
    for n, h in contratto["file"].items():
        esigi(P.sha256_file(caricamento.snapshot_violetto()/n) == h, "snapshot "+n)
    # Il lettore v2 ha già verificato i byte e il percorso di ogni PNG.
    pngs = dati["pngs"] if v and scientifico else {}
    for h in {r["png"] for r in dati["scenes"] if r["png"]} - pngs.keys():
        f = paths["corpus"]/"png"/(h+".png")
        esigi(f.resolve() == f and sha256(raw := f.read_bytes()).hexdigest() == h, "PNG "+h)
        pngs[h] = raw
    if ric.get("autorizzazione")==S.REPLAY:
        import replay_ingresso
        replay_ingresso.collega(ric,dati,O.ROOT/ric["replay"]["job"])
    stato = ricetta.stato_destinazione(dest, ric, cfg, dati["piano"])
    return dict(dati, ricetta=ric, cfg=cfg, percorsi=paths, pngs=pngs, padre=padre,
                record={r["id"]:r for r in dati["scenes"]}, rapporto=dict(destinazione=stato))


def leggi_v2(via,d,b,*,completo=False,scientifico=False):
    x = leggi_json(b/"selezione.json")
    esigi(x["piano"]==P.sha256_file(b/"piano.jsonl") and x["contratto"]==P.sha256_file(b/"contratto.json")
          and (x.get("scientifico") is True and x["lotti"]==list(range(2048)) if scientifico
               else x["lotti"]==C.scegli(x["schede"])),"piano, contratto o selezione")
    lotti = leggi(b/"piano.jsonl")
    if scientifico:
        C.verifica_scienza(lotti,leggi(b.parent/"33736/piano.jsonl"))
    else:
        C.verifica_piano(lotti)
    esigi(len(lotti)==x["totale"] and C.C.impronta([lotti[j] for j in x["lotti"]])==x["selezione"],"selezione")
    indici = list(range(len(lotti))) if completo else x["lotti"]
    insieme = set(indici)
    per = defaultdict(list)
    for r in leggi(b/"per-id.jsonl"):
        if r["lotto"] in insieme:
            per[r["via"],r["lotto"]].append(r)
    micro = {r["lotto"]:r["micro"] for r in leggi(b/"lotti.jsonl") if r["via"]==via}
    stats,scene,gruppi,pngs = {},[],[],{}
    for j in indici:
        g = per[via,j]
        for v in S.ORIGINI:
            K.confronta(g,per[v,j])
        gruppi.append(coppie(g,micro[j],canonico=scientifico))
        for r,s in zip(lotti[j],g,strict=True):
            esigi(all(r[k]==s[k] for k in ("id","famiglia","compito","png","passaggio","contenuto")),"record")
            stats[r["id"]] = s
            scene.append(dict(r,scena=r["id"]))
            h = r["png"]
            if h and h not in pngs:
                f = d/"png"/(h+".png")
                esigi(f.resolve()==f and sha256(raw:=f.read_bytes()).hexdigest()==h,"PNG")
                pngs[h] = raw
    esigi(len(stats)==len(scene)==8*len(indici),"ID")
    pn = S.Piano((C.A.SCI if scientifico else C.A.V2)["seme"],1,8,1,tuple(tuple(r["id"] for r in lotti[j]) for j in indici))
    return dict(piano=pn,scenes=scene,stats=stats,gruppi=gruppi,micro=micro,indici=indici,
                versione=2,pngs=pngs,record={r["id"]:r for r in scene})
