#!/usr/bin/env python3
"""Misure offline su ricette tecniche e campione registrato. Il file di protocollo
fissa ricette, ID in ordine, esposizioni brevi, warmup e due possibili limiti.
La verifica prepara i piani interi su CPU. La prova breve confronta il trainer
ordinario con quello osservato, prima di scegliere il prefisso per la misura.
I risultati di ciascuna fase sono nuovi e vincolati a SHA e protocollo.
"""
import argparse
import gc
import hashlib
import json
import os
import resource
import statistics as stat
import sys
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pilota1_addestramento as T
import f1_architetture_latenza as lat
from limite_vl import caricamento, f1_selezione, generation, piano, provenance, riferimento_c3, train_utils
from profilo_fasi import Profilo


def esigi(ok, motivo):
    if not ok:
        raise ValueError(motivo)


def scrivi(path, dati):
    provenance.write_new_json(path, dati)
    print(path, flush=True)


def impronte(tensori):
    return {k: [str(x.dtype), list(x.shape), hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()]
            for k, x in tensori.items()}


def sorgenti():
    from limite_vl import limite_code

    limite_code.verify()
    files = {"profilazione": provenance.file_entry(Path(__file__).resolve())}
    for nome, mod in list(sys.modules.items()):
        if nome.split(".")[0] in {"limite_vl", "pilota1_addestramento", "profilo_fasi", "profilo_generazione",
                                 "f1_architetture_latenza"}:
            path = Path(mod.__file__).resolve()
            esigi(path.is_relative_to(ROOT), f"modulo esterno: {path}")
            files[nome] = provenance.file_entry(path)
        elif nome.startswith("limite_modeling."):
            path = Path(mod.__file__).resolve()
            esigi(path == (limite_code.VENDOR_DIR / path.name).resolve()
                  and provenance.sha256_file(path) == limite_code.PINNED_SHA256[path.name], str(path))
            files[nome] = provenance.file_entry(path)
    return files


def seleziona(prep, processore, ids):
    """Forme e denominatori veri sulla CPU, fuori dal percorso cronometrato."""
    cfg = prep["cfg"]
    n = cfg["esempi_per_passo"]
    esigi(len(ids) % n == 0 and prep["piano"].flusso()[:len(ids)] == ids, "prefisso del piano diverso")
    scene = {x["scena"]: x for x in prep["scene"]}
    micro = T.esempi_per_microbatch(cfg)
    lotti = []
    for nomi in prep["piano"].lotti[:len(ids)//n]:
        ex = [T.dati.esempio(processore, prep["png"][k], scene[k]["domanda"], scene[k]["risposta"],
                             cfg["contratto"]) for k in nomi]
        lunghezze = [len(e) for e in ex]
        parti = train_utils.dividi_microbatch(lunghezze, micro) if micro else [list(range(n))]
        lotto = []
        for pos in parti:
            batch = T.collate([ex[i] for i in pos], T.coda_del_collator(cfg))
            pixels = batch["pixel_values"]
            lotto.append(dict(tensori=impronte(batch), posizioni=pos, lunghezze=[lunghezze[i] for i in pos],
                              patch=batch["pixel_attention_mask"].sum(1).tolist(),
                              allocate=pixels.shape[0]*pixels.shape[1], byte=sum(x.nbytes for x in batch.values()),
                              posizioni_totali=batch["input_ids"].numel(),
                              target=train_utils.token_supervisionati(batch["labels"])))
        pesi = train_utils.pesi_accumulo([b["target"] for b in lotto])
        for b, w in zip(lotto, pesi):
            b["peso"] = w
        lotti.append(lotto)
    return lotti


def verifica(cfg, out):
    ids = cfg["id"]
    esigi(len(ids) == max(cfg["limiti"]) and len(set(ids)) == len(ids), "selezione incompleta o duplicata")
    esigi(0 < cfg["warmup"] < cfg["breve"] < min(cfg["limiti"]), "finestre incompatibili")
    piani = {}
    for ric in cfg["ricette"]:
        T.ricette.valida_ricetta(ric)
        tag = ric["nome"]
        n = ric["piano"]["esempi_per_passo"]
        esigi(n > 0 and all(type(k) is int and k % n == 0 for k in [cfg["warmup"], cfg["breve"], *cfg["limiti"]])
              and cfg["breve"] >= 4*n, "esposizioni non divisibili o troppo poche")
        path = out / f"verifica-{n}.json"
        scrivi(path, ric)
        prep = T.prepara_ricetta(path)
        rep = prep["rapporto"]
        esigi(rep["destinazione"]["stato"] == "nuova" and tag.startswith("profilo-"), tag)
        esigi(rep["piano"]["sha256_flusso"] == cfg["sha256_flusso"] and len(ids) < rep["piano"]["esposizioni"],
              "piano errato o prefisso non tecnico")
        lotti = seleziona(prep, caricamento.processore(prep["cfg"]["encoder"],prep["cfg"].get("memoria")), ids)
        piani[tag] = dict(rapporto=rep, lotti=lotti)
        del prep
    esigi(piani and len(piani) == len(cfg["ricette"]) and not torch.cuda.is_initialized(), "verifica CPU")
    return piani


def confronto(a, b):
    """Nessuna tolleranza implicita. Confronta consumi, registri numerici e tutti i pesi aggiornati."""
    from safetensors.torch import load_file

    esigi((a / "consumati.tsv").read_bytes() == (b / "consumati.tsv").read_bytes(), "consumi diversi")
    x, y = (T.dati.leggi_jsonl(p / "passi.jsonl") for p in (a, b))
    esigi(len(x) == len(y) > 0, "passi diversi")
    delta = {k: max(abs(r[k]-s[k]) for r, s in zip(x, y)) for k in ("loss", "norma_gradiente")}
    ignora = {"ora", "secondi", "secondi_dati", "secondi_ottimizzatore", "memoria_picco_byte",
              "memoria_riservata_picco_byte"}
    for r, s in zip(x, y):
        esigi(all(r.get(k) == s.get(k) for k in (r.keys() | s.keys()) - ignora), f"passo discordante {r['passo']}")
    wa, wb = (load_file(str(T.ultimo_checkpoint(p) / "vl_adapter.safetensors")) for p in (a, b))
    esigi(wa.keys() == wb.keys() and wa, "adapter diversi o vuoti")
    delta["adapter"] = max((wa[k]-wb[k]).abs().max().item() for k in wa)
    print("scarti massimi", delta)
    esigi(not any(delta.values()), f"discordanza {delta}")
    return delta


def controlla_passi(dest, ids, lotti, profilo):
    righe = T.dati.leggi_jsonl(dest / "passi.jsonl")
    esigi([k for _, k in piano.leggi_tsv(dest / "consumati.tsv")] == ids and len(righe) == len(lotti),
          "ordine o numero esposizioni")
    for step, (r, lotto) in enumerate(zip(righe, lotti)):
        esigi(r["token_con_label"] == sum(b["target"] for b in lotto), "label al primo token inattesa")
        esigi(r["token_totali"] == sum(b["posizioni_totali"] for b in lotto), "token processati")
        esigi(4*r["token_immagine"] == sum(sum(b["patch"]) for b in lotto), "patch e token")
        if "microbatch" in r:
            esigi([(b["posizioni"], b["token_supervisionati"], b["peso"]) for b in r["microbatch"]] ==
                  [(b["posizioni"], b["target"], b["peso"]) for b in lotto], "microbatch o pesi")
        if profilo:
            gruppi = profilo.passi[step]["encoder"]
            esigi(sum(g[0] for g in gruppi) == sum(len(b["patch"]) for b in lotto), "gruppi encoder")
    return righe


def prova(ric, modo, cfg, out, job, esposizioni, piano_cpu):
    nome = f"{ric['nome']}-{job}-{modo}"
    tecnica = dict(ric, nome=nome, destinazione="${OUTPUT_ROOT}/runs/"+nome)
    path = out / f"{nome}.json"
    scrivi(path, tecnica)
    dest = T.ricette.percorsi(tecnica)["destinazione"]
    provenance.refuse_existing(dest, T.ricette.cartella_registrazione(dest))
    n = tecnica["piano"]["esempi_per_passo"]
    limite = esposizioni // n
    esigi(ric["nome"].startswith("profilo-") and piano_cpu["rapporto"]["ricetta"]["contenuto"] == ric and 0 < limite <= len(piano_cpu["lotti"])
          and limite*n == esposizioni, "ricetta o limite non verificati")
    gc.collect()
    torch.cuda.empty_cache()  # tra modelli indipendenti, prima dei timer
    torch.cuda.synchronize()
    start = perf_counter()
    print(f"{nome} --fino-al-passo {limite}", flush=True)
    dettaglio = modo == "dettaglio"
    traccia = 1 if modo.startswith("breve-") else (limite-1 if dettaglio else None)
    confini = (cfg["warmup"]//n, limite)
    with (nullcontext() if modo == "spento" else
          Profilo("cuda", dettaglio, traccia, confini)) as obs:
        code = T.esegui_ricetta(path, job, fino_al_passo=limite, profilo=obs)
        torch.cuda.synchronize()
        durata = perf_counter()-start
        esigi(code == 0, f"{nome}: uscita {code}")
        risultati = obs.risultati() if obs else {}
    righe = controlla_passi(dest, cfg["id"][:esposizioni], piano_cpu["lotti"][:limite], obs)
    from safetensors.torch import load_file

    adapter = impronte(load_file(str(T.ultimo_checkpoint(dest) / "vl_adapter.safetensors")))
    scrivi(out / f"misure-{nome}.json", dict(destinazione=str(dest), durata_s=durata, righe=righe, adapter=adapter,
                                           rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, **risultati))
    return dest, righe


def pilota(cfg, out, job, piani):
    confronti, cv = {}, {}
    for ric in cfg["ricette"]:
        tag = ric["nome"]
        a, righe = prova(ric, "spento", cfg, out, job, cfg["breve"], piani[tag])
        b, _ = prova(ric, "dettaglio", cfg, out, job, cfg["breve"], piani[tag])
        confronti[tag] = confronto(a, b)
        tempi = [x["secondi"] for x in righe[1:]]
        cv[tag] = stat.stdev(tempi) / stat.mean(tempi)
    esposizioni = max(cfg["limiti"]) if max(cv.values()) > cfg["soglia_cv"] else min(cfg["limiti"])
    return dict(confronti=confronti, cv=cv, esposizioni=esposizioni)


def picchi():
    return dict(allocati=torch.cuda.max_memory_allocated(), riservati=torch.cuda.max_memory_reserved())


def controprova(model, proc, x, contratto, device, nuovi):
    """Stessi token grezzi, inclusi EOS, e stesso primo token del prefill greedy."""
    from limite_vl.processing import EOS_ID

    def genera():
        ex = T.dati.esempio(proc, x["png"], x["domanda"], None, contratto)
        batch = {k: v.to(device, non_blocking=True) for k, v in generation.left_pad([ex]).items()}
        ids = batch.pop("input_ids")
        out = model.generate(ids, **batch, max_new_tokens=nuovi, use_cache=True, do_sample=False, pad_token_id=EOS_ID)
        return out[0, ids.shape[1]:].tolist()

    a = genera()
    with Profilo(device, True) as obs:
        obs.inizio(0, model, proc)
        b = genera()
        obs.fine()
        fasi = obs.risultati()
    check = lat.controllo_generate(model, proc, x, contratto, device)
    esigi(a and a == b and a[0] == check["misurato"] == check["generate"], f"greedy {x['chiave']}: {a} / {b}")
    return dict(id=x["chiave"], spento=a, acceso=b, verifica=check, **fasi)


def stress_visivo(model, proc, xs, contratto, device):
    """Solo il percorso visivo. Immagini del campione, soglia e griglie invariate."""
    esempi = [T.dati.esempio(proc, x["png"], x["domanda"], None, contratto) for x in xs]
    batch = generation.left_pad(esempi)
    pixel, mask, shapes = (batch[k].to(device) for k in ("pixel_values", "pixel_attention_mask", "spatial_shapes"))
    with torch.no_grad(), Profilo(device, True) as obs:
        for i in range(4):
            obs.inizio(i, model, proc)
            lat.tempo_encoder(model, dict(pixel_values=pixel, pixel_attention_mask=mask, spatial_shapes=shapes),
                              obs.sincronizza)
            obs.fine()
        return dict(id=[x["chiave"] for x in xs], valide=int(mask.sum()), allocate=pixel.shape[0]*pixel.shape[1],
                    **obs.risultati())


def inferenza(cfg, out):
    device = "cuda"
    sync = torch.cuda.synchronize
    sync()
    t = perf_counter()
    c3 = riferimento_c3.carica(device)
    model, proc = c3.pop("modello"), c3.pop("processore")
    ck = c3.pop("cartella")
    sync()
    c3["caricamento_s"] = perf_counter()-t
    t = perf_counter()
    xs, ident = lat.ingressi_campione(ROOT / lat.CAMPIONE, T.ricette.percorsi(cfg["ricette"][0])["corpus"])
    lettura = perf_counter()-t
    esigi([x["chiave"] for x in xs] == cfg["inferenza"]["id"] and len(xs) == 40 and
          all(v["manifest_sha256"] == cfg["ricette"][0]["corpus"]["manifest_sha256"]
              for v in ident["pacchetti"].values()), "ingressi diversi")
    contratto, nuovi = c3["cfg"]["contratto"], c3["cfg"]["max_nuovi_token"]
    esigi(c3["cfg"]["generazione_batch"] == 1 and nuovi > 1, "protocollo di generazione")
    warm = [lat.misura_una(model, proc, xs[0], contratto, device, sync) for _ in range(4)]
    check = [controprova(model, proc, x, contratto, device, nuovi) for x in xs[:2]]
    cv = stat.stdev(x["ttft_s"] for x in warm[1:]) / stat.mean(x["ttft_s"] for x in warm[1:])
    giri = cfg["inferenza"]["giri"][int(cv > cfg["soglia_cv"])]
    scrivi(out / "inizio.json", dict(**c3, ingressi=ident, lettura_s=lettura, freddo_e_warmup=warm,
                                     controllo=check, cv=cv, giri=giri))
    controlli = {}
    for x in xs:
        c = lat.controllo_generate(model, proc, x, contratto, device)
        esigi(c["uguale"], f"generate {x['chiave']}: {c}")
        controlli[x["chiave"]] = c
    righe, fissi, naturali = [], [], []
    for giro in range(giri):
        for x in xs:
            for rip in range(cfg["inferenza"]["ripetizioni"]):
                torch.cuda.reset_peak_memory_stats()
                m = lat.misura_una(model, proc, x, contratto, device, sync)
                esigi(m["token"] == controlli[x["chiave"]]["generate"], f"primo token {x['chiave']}")
                righe.append(dict(variante="C3", giro=giro, ripetizione=rip, id=x["chiave"], **m, **picchi()))
    sintesi = f1_selezione.riassumi_latenza(righe, {x["chiave"]: x["famiglia"] for x in xs},
                                           ("preparazione_s", "prefill_s", "ttft_s"))
    scrivi(out / "primo.json", dict(righe=righe, controlli=controlli, sintesi=sintesi))
    for giro in range(cfg["inferenza"]["giri_fissi"]):
        for x in xs:
            ex = T.dati.esempio(proc, x["png"], x["domanda"], None, contratto)
            batch = {k: v.to(device) for k, v in generation.left_pad([ex]).items()}
            torch.cuda.reset_peak_memory_stats()
            t1 = lat.tempo_generate(model, batch, 1, sync)
            tn = lat.tempo_generate(model, batch, nuovi, sync)
            fissi.append(dict(id=x["chiave"], giro=giro, t1_s=t1, tn_s=tn, tpot_s=(tn-t1)/(nuovi-1), **picchi()))
            del batch
    scrivi(out / "fissi.json", fissi)
    for x in xs:  # uno per chiamata, così generate_all non riordina il campione
        sync()
        torch.cuda.reset_peak_memory_stats()
        t = perf_counter()
        ex = T.dati.esempio(proc, x["png"], x["domanda"], None, contratto)
        res, = generation.generate_batch(model, proc.tokenizer, [ex], nuovi, device=device)
        sync()
        naturali.append(dict(id=x["chiave"], s=perf_counter()-t, eos=res["eos"], token=res["new_tokens"],
                             **picchi()))
    scrivi(out / "naturali.json", naturali)
    stress = stress_visivo(model, proc, [xs[i] for i in cfg["inferenza"]["stress"]], contratto, device)
    scrivi(out / "stress.json", stress)
    esigi(riferimento_c3.controlla_checkpoint(ck) == c3["checkpoint"], "checkpoint cambiato")
    return dict(ingressi=len(xs), giri=giri, checkpoint_invariato=True, gruppi_stress=len(stress["passi"][0]["encoder"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fase", choices=["verifica", "pilota", "misura", "inferenza",
                                         "naturale", "breve", "regime"])
    parser.add_argument("protocollo", type=Path)
    parser.add_argument("--verifica", type=int)
    parser.add_argument("--pilota", type=int)
    parser.add_argument("--replica", type=int, choices=[0, 1])
    parser.add_argument("--breve", type=int)
    args = parser.parse_args()
    job = os.environ["SLURM_JOB_ID"]
    base = Path(os.environ["OUTPUT_ROOT"]) / "profili"
    out = base / job
    revisione = os.environ["REVISIONE"]
    if args.replica is not None:
        out = out / revisione / str(args.replica)
    out.mkdir(parents=True)
    raw = args.protocollo.read_bytes()
    cfg = json.loads(raw)
    sha = hashlib.sha256(raw).hexdigest()
    info = T.identita(None, None, con_gpu=args.fase != "verifica")
    info.update(fase=args.fase, protocollo_sha256=sha)
    info.update(radice=str(ROOT), eseguibile=sys.executable)
    scrivi(out / "identita.json", info)
    esigi(info["codice"]["commit"] == os.environ["REVISIONE"], "revisione inattesa")
    esigi(sha == os.environ["PROTOCOLLO_SHA256"], "protocollo diverso da quello sottomesso")

    def precedente(fase, numero):
        cartella = base / str(numero)
        if fase == "breve":
            cartella = cartella / revisione / "0"
        dati = json.loads((cartella / "esito.json").read_bytes())
        esigi(str(dati["job_id"]) == str(numero), f"job inatteso per {fase}")
        esigi(dati["fase"] == fase and dati["codice"]["commit"] == info["codice"]["commit"]
              and dati["protocollo_sha256"] == sha and dati["esito"] == "conforme", f"prerequisito {fase}")
        return dati["risultato"]

    if args.fase == "verifica":
        res = verifica(cfg, out)
    else:
        esigi(torch.cuda.device_count() == 1, "attesa una GPU")
        piani = precedente("verifica", args.verifica)
        if args.fase == "naturale":
            from profilo_generazione import naturale

            res = naturale(cfg)
        elif args.fase in ("breve", "regime"):
            esigi(args.replica is not None, "replica mancante")
            if args.fase == "regime":
                breve = precedente("breve", args.breve)
                esigi(set(breve) == set(piani), "prova breve incompleta")
            n = cfg["breve"] if args.fase == "breve" else max(cfg["limiti"])
            esigi(n <= 896, "limite tecnico")
            res = {}
            for ric in cfg["ricette"]:
                modo = f"{args.fase}-{revisione[:8]}-{args.replica}"
                dest, righe = prova(ric, modo, cfg, out, job, n, piani[ric["nome"]])
                res[ric["nome"]] = dict(destinazione=str(dest), passi=len(righe), esposizioni=n)
        elif args.fase == "inferenza":
            res = inferenza(cfg, out)
        elif args.fase == "pilota":
            res = pilota(cfg, out, job, piani)
        else:
            decisione = precedente("pilota", args.pilota)
            n = decisione["esposizioni"]
            esigi(n in cfg["limiti"], "limite esterno al protocollo")
            res = {}
            for ric in cfg["ricette"]:
                dest, righe = prova(ric, "regime", cfg, out, job, n, piani[ric["nome"]])
                res[ric["nome"]] = dict(destinazione=str(dest), passi=len(righe), esposizioni=n)
    scrivi(out / "sorgenti.json", sorgenti())
    scrivi(out / "esito.json", dict(**info, esito="conforme", risultato=res))


if __name__ == "__main__":
    main()
