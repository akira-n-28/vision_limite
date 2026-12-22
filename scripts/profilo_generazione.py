"""Confronto naturale a batch uno. Raccolta dei token e giudizi fuori dalle finestre."""
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

import f1_architetture_latenza as lat
import pilota1_addestramento as T
from limite_vl import f1_valutazione as V, generation, riferimento_c3, valutazione_run
from limite_vl.processing import EOS_ID


def controlla(righe, attese):
    if len(righe) != len(attese):
        raise ValueError("numero di predizioni diverso")
    for r, a in zip(righe, attese):
        if r != a:
            raise ValueError(f"predizione discordante per {a['id']}")


def cattura(model, proc, rows, images, cfg, device):
    """Osserva la lista già trasferita a host e ritrova ogni risultato dopo il riordino."""
    original = generation.generate_all
    batch = generation.generate_batch
    decode = generation.decode_until_eos
    generate = model.generate
    raw, ordine, tempi = [], [], []
    sync = torch.cuda.synchronize if torch.device(device).type == "cuda" else lambda: None

    def misura(*args, **kw):
        sync()
        t = perf_counter()
        out = generate(*args, **kw)
        sync()
        tempi.append(dict(generate_s=perf_counter()-t, fine=perf_counter()))
        return out

    def leggi(tok, row):
        tempi[-1]["ritorno_s"] = perf_counter()-tempi[-1].pop("fine")
        raw.append(row)
        return decode(tok, row)

    def osserva(m, tok, examples, *args, **kw):
        pos = {id(e): i for i, e in enumerate(examples)}

        def singolo(m, tok, es, *a, **k):
            e, = es
            ordine.append(pos[id(e)])
            return batch(m, tok, es, *a, **k)

        with patch.object(generation, "generate_batch", singolo):
            return original(m, tok, examples, *args, **kw)

    with patch.object(generation, "generate_all", osserva), patch.object(model, "generate", misura), \
            patch.object(generation, "decode_until_eos", leggi):
        preds, _ = T.predici_misurato(model, proc, rows, images, cfg, device)
    if sorted(ordine) != list(range(len(rows))) or len(preds) != len(rows):
        raise ValueError("ordine di generazione incompleto")
    for i, tokens in zip(ordine, raw, strict=True):
        p = preds[i]
        if (p["id"] != rows[i]["id"] or len(tokens) != p["token_generati"] + int(p["eos"])
                or not tokens or (tokens[-1] == EOS_ID) != p["eos"]
                or len(tokens) > cfg["max_nuovi_token"] or (not p["eos"] and len(tokens) != cfg["max_nuovi_token"])):
            raise ValueError(f"terminazione {p['id']}")
        p.update(grezzi=tokens, troncata=not p["eos"])
    return preds, ordine, tempi


def giudizi(chiavi, predizioni):
    """Correttori per ID. Nessuna stima completa su un sottoinsieme."""
    esiti = {}
    for nome, preds in predizioni.items():
        testi = {r["id"]: r["testo"] for r in preds}
        key = [k for k in chiavi[nome] if k["id"] in testi]
        if len(key) != len(preds) or {k["id"] for k in key} != set(testi):
            raise ValueError(f"ID non univoci o mancanti in {nome}")
        if nome in T.f1_dati.PACCHETTI_MM:
            V.mm_punteggio.verifica_chiave(key)
        scambiate = {}
        if nome == "pilota-sviluppo":
            altre, check = V.scambiate_da_coppie(key, preds)
            if not check["completa"]:
                raise ValueError("coppie pilota incomplete")
            scambiate = {r["id"]: r["testo"] for r in altre}
        for k in key:
            rid = k["id"]
            testo = testi[rid]
            extra = {}
            if nome == "pilota-sviluppo":
                r = V.pc.valuta(k["compito"], testo, k["risposta"])
                extra["scambiata"] = V.pc.valuta(k["compito"], scambiate[rid], k["risposta"])["esito"]
            elif nome in T.f1_dati.PACCHETTI_MM:
                r = V.mm_punteggio.giudica(k, testo)
            elif nome == "elenco-sviluppo":
                r = V.elenco.valuta(testo, k["risposta"])
                extra["insieme_esatto"] = r["insieme_esatto"]
            else:
                r = V.f1_correttore.valuta(k["compito"], testo, k["risposta"], k.get("opzioni"))
            esiti[f"{nome}/{rid}"] = dict(esito=r["esito"], **extra)
    return esiti


def ingressi(protocollo):
    ric = protocollo["ricette"][0]
    paths = T.ricette.percorsi(ric)
    manifest = {n: T.f1_dati.leggi_manifest(paths[n], sha) for n, sha in (
        ("corpus", ric["corpus"]["manifest_sha256"]), ("insiemi", ric["valutazione"]["insiemi"]["manifest_sha256"]))}
    xs, ident = lat.ingressi_campione(T.ROOT / lat.CAMPIONE, paths["corpus"])
    if ([x["chiave"] for x in xs] != protocollo["inferenza"]["id"] or
            any(v["manifest_sha256"] != manifest["corpus"][1] for v in ident["pacchetti"].values())):
        raise ValueError("campione diverso")
    righe = [dict(id=x["chiave"], immagine=x["chiave"], domanda=x["domanda"]) for x in xs]
    lotti = {"32127": (righe, {x["chiave"]: x["png"] for x in xs})}
    info = {"32127": ident}
    sel = protocollo["naturale"]
    if list(sel["sviluppo"]) != ric["valutazione"]["intermedie"]:
        raise ValueError("pacchetti diversi dalla valutazione")
    for nome, ids in sel["sviluppo"].items():
        rows, images, info[nome] = T.pacchetto_valutazione(nome, paths["corpus"], paths["insiemi"], manifest)
        for tag, scelti in [(nome, ids), ("extra/"+nome, sel["complementi"].get(nome, []))]:
            if scelti:
                want = set(scelti)
                sub = [r for r in rows if r["id"] in want]
                if len(sub) != len(scelti) or {r["id"] for r in sub} != want:
                    raise ValueError(tag)
                lotti[tag] = sub, {r["immagine"]: images[r["immagine"]] for r in sub}
    fonti = {n: {"_manifest": m} for n, m in manifest.items()}
    keys, stato = valutazione_run.chiavi_verificate(sel["sviluppo"], *(Path(str(paths[k])+"-chiave")
                                                     for k in ("corpus", "insiemi")), fonti)
    if not all(v["ok"] for v in stato.values()):
        raise ValueError("chiavi di sviluppo non verificate")
    return lotti, info, keys


def naturale(protocollo):
    sync = torch.cuda.synchronize
    sync()
    t = perf_counter()
    c3 = riferimento_c3.carica("cuda")
    model, proc, ck = (c3.pop(k) for k in ("modello", "processore", "cartella"))
    cfg = c3["cfg"]
    if cfg["generazione_batch"] != 1 or cfg["max_nuovi_token"] != 32:
        raise ValueError("protocollo di generazione")
    sync()
    c3["caricamento_s"] = perf_counter()-t
    t = perf_counter()
    lotti, info, keys = ingressi(protocollo)
    lettura = perf_counter()-t
    righe, images = lotti["32127"]
    primi = []
    for r in [righe[0]]*4 + righe[1:]:
        sync()
        t = perf_counter()
        p, _ = T.predici_misurato(model, proc, [r], images, dict(cfg, max_nuovi_token=1), "cuda")
        sync()
        primi.append(dict(id=r["id"], s=perf_counter()-t, testo=p[0]["testo"], eos=p[0]["eos"]))
    dati, per_pacchetto = {}, defaultdict(list)
    for nome, (rows, imgs) in lotti.items():
        preds, ordine, tempi = cattura(model, proc, rows, imgs, cfg, "cuda")
        dati[nome] = dict(predizioni=preds, ordine=ordine, diagnostica=tempi)
        for p in preds:
            pac, rid = p["id"].split("/") if nome == "32127" else (nome.removeprefix("extra/"), p["id"])
            per_pacchetto[pac].append(dict(p, id=rid))
    for nome, (rows, imgs) in lotti.items():
        if nome.startswith("extra/"):
            continue
        sync()
        t = perf_counter()
        preds, misure = T.predici_misurato(model, proc, rows, imgs, cfg, "cuda")
        sync()
        dati[nome].update(s=perf_counter()-t, misure=misure)
        controlla(preds, [{k: p[k] for k in ("id", "testo", "token_generati", "eos")}
                          for p in dati[nome]["predizioni"]])
    if riferimento_c3.controlla_checkpoint(ck) != c3["checkpoint"]:
        raise ValueError("checkpoint modificato")
    return dict(c3=c3, ingressi=info, lettura_s=lettura, primo=primi, lotti=dati,
                giudizi=giudizi(keys, per_pacchetto), checkpoint_invariato=True)
