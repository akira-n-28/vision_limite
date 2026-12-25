"""Solo calibrazione disgiunta. Nessun aggiornamento del modello, nessun checkpoint."""
from __future__ import annotations

import gc
import hashlib
import math
import sys
import time
from collections import Counter
from pathlib import Path

import torch

import recupero_verifica as cpu
from limite_vl import (caricamento, processing, provenance as P, recupero_pannelli as V,
                       recupero_valutazione as E, ricetta, riferimento_c3 as R, train_utils)
from limite_vl.recupero_c3 import VARIANTI, esigi, impronta

trainer = cpu.trainer
pilota = cpu.W.D.pilota
TECNICO = cpu.PAC / "tecnico"


def impronta_adapter(model):
    return trainer.impronta_sintetica({k: hashlib.sha256(v.detach().cpu().contiguous().reshape(-1).view(
        torch.uint8).numpy().tobytes()).hexdigest() for k, v in model.adapter_state_dict().items()})


def carica(nome, ck, sha, cfg, device, *, job=None, storica=False):
    """Stesso percorso per checkpoint identificati. Per R sono obbligatori i controlli storici."""
    file = ck / "vl_adapter.safetensors"
    digest = P.sha256_file(file)
    esigi(sha == digest, "digest dichiarato")
    if nome == "R":
        esigi(ck == R.ROOT / R.CHECKPOINT and cfg == R.config_valutazione()[0], "riferimento")
        ref = R.carica(device)
        model, proc, info = ref["modello"], ref["processore"], ref["info"]
    else:
        if nome == "I":
            esigi(ck == cpu.I and cfg == R.config_valutazione()[0], "iniziale")
        else:
            from recupero_run import verifica_produzione
            esigi(nome in VARIANTI and job and job.isdecimal(), "job di produzione")
            prova, _, _ = verifica_produzione(nome, job, storica=storica)
            esigi(str(ck) == prova["checkpoint"] and digest == prova["adapter"]
                  and R.sha256_config(cfg) == prova["config"], "identità alla produzione")
        model, proc, info = caricamento.costruisci(cfg, device, adapter=ck)
        model.eval()
    prec = caricamento.precisione_effettiva(model)
    esigi(all(R.controlli_precisione(model, info, prec).values()), "precisioni")
    ident = E.identita(nome, cfg, sha, digest, trainer.impronta_file_adapter(file), impronta_adapter(model), cpu.SHA_I)
    if nome in VARIANTI:
        esigi(ident["tensori"] == prova["tensori"] and P.sha256_file(ck/"vl_config.json") == prova["vl_config"],
              "tensori o configurazione alla produzione")
        ident.update(job=job, ricetta=prova["ricetta"])
    return model, proc, dict(**ident, percorso=str(ck), precisioni=prec, vl_config=P.sha256_file(ck/"vl_config.json"))


def programma(ingressi):
    testo = [r for r in ingressi if r["condizione"] == V.T]
    nt = [r for r in ingressi if r["condizione"] == V.NT]
    figure = [r for r in ingressi if r["condizione"] not in (V.T, V.NT)]
    esigi((len(testo), len(nt), len(figure)) == (8, 8, 14), "casi tecnici")
    esigi({r["id"]: r["testo"] for r in testo} == {r["id"]: r["testo"] for r in nt}, "T/NT")
    return {"Violetto": testo, "I": nt + testo[:2], "R": nt + figure + testo[:2]}


def predici(model, lm, proc, ident, r, device, sorgente=TECNICO):
    """Il forward hook osserva i logit del prefill. Non altera scores o criteri di stop."""
    visuale = r["condizione"] != V.T
    if isinstance(sorgente, Path):
        batch_model, batch, vis = pilota.lotto_modello(
            {"c3": model, "processor": proc, "violetto": lm}, sorgente, r, device)
    else:
        # Sviluppo: i byte già verificati includono i membri del TAR mm-1.
        from limite_vl.generation import left_pad
        vis = visuale
        batch_model = model if vis else lm
        ex = pilota.esempio_c3(proc, sorgente[r["immagine"]], r["testo"]) if vis else pilota.esempio_violetto(
            proc, r["testo"])
        batch = {k: t.to(device) for k, t in left_pad([ex]).items()}
    esigi(vis == visuale, "condizione")
    first = []

    def osserva(mod, args, output):
        if not first:
            logits = getattr(output, "logits", None)
            if logits is not None:
                first.append(logits[0, -1].detach().float().clone())

    hook = lm.register_forward_hook(osserva)
    torch.cuda.reset_peak_memory_stats()
    try:
        g = pilota.genera(batch_model, batch, vis, r["limite"], proc.tokenizer)
    finally:
        hook.remove()
    eos = processing.EOS_ID
    info = {}
    if first:
        x = first[0]
        esigi(torch.isfinite(x).all().item(), "logit")
        info = dict(p_eos=float(x.softmax(-1)[eos]), rango_eos=1+int((x > x[eos]).sum()),
                    argmax=int(x.argmax()), primo=g["token_ids"][0])
    return dict(**g, **info, id=r["id"], condizione=r["condizione"], modello=ident,
                ingresso=impronta(r), prompt_ids=batch["input_ids"][0].tolist(),
                picco_byte=torch.cuda.max_memory_allocated(), solo_decoder=not vis)


def inferenza(out, device, pesi):
    ingressi = cpu.W.leggi(TECNICO / "ingressi.jsonl")
    piano = programma(ingressi)
    P.write_new_json(out / "programma.json", {m: [(r["id"], r["condizione"], r["limite"]) for r in rows]
                                             for m, rows in piano.items()})
    cfg = R.config_valutazione()[0]
    violetto = caricamento.carica_violetto(device)
    esigi(next(violetto.parameters()).dtype == torch.bfloat16, "Violetto")
    proc = pilota.processore_cpu()
    identita, predizioni = {}, {}
    for nome, rows in piano.items():
        if nome == "Violetto":
            ident = dict(nome=nome, pesi=pesi["violetto"], snapshot=str(caricamento.snapshot_violetto()))
            lm, model = violetto, None
        else:
            ck, sha = (cpu.I, cpu.SHA_I) if nome == "I" else (R.ROOT / R.CHECKPOINT, R.ADAPTER_SHA256)
            model, proc, ident = carica(nome, ck, sha, cfg, device)
            esigi(pilota.decoder_uguale(model, violetto).get("uguali"), "decoder")
            lm = model.language_model
        identita[nome] = ident
        preds = []
        for r in rows:
            if model is not None and r["condizione"] == V.T and model._hooks:
                # Questi due casi sono sempre gli ultimi. Nessun adapter attivo sul decoder.
                model.remove_hooks()
            p = predici(model, lm, proc, ident, r, device)
            print(nome, p["id"], p["condizione"], p["token_generati"], p["arresto"], p["tempo_s"])
            preds.append(p)
        path = out / f"predizioni-{nome}.jsonl"
        cpu.W.scrivi(path, preds)
        predizioni[nome] = P.sha256_file(path)
        del model, lm
        gc.collect()
        torch.cuda.empty_cache()
    P.write_new_json(out / "modelli.json", dict(modelli=identita, predizioni=predizioni))
    # Solo ora si aprono le chiavi tecniche, separate dagli ingressi.
    keys = {(r["id"], r["condizione"]): r for r in cpu.W.leggi(cpu.PAC / "chiavi/tecnico.jsonl")}
    scores, sintesi = {}, {}
    for nome, rows in piano.items():
        path = out / f"predizioni-{nome}.jsonl"
        esigi(predizioni[nome] == P.sha256_file(path), "predizioni")
        scores[nome] = []
        for p, r in zip(cpu.W.leggi(path), rows, strict=True):
            ex = (pilota.esempio_violetto(proc, r["testo"]) if r["condizione"] == V.T else
                  pilota.esempio_c3(proc, (TECNICO / r["immagine"]).read_bytes(), r["testo"]))
            k = keys[r["id"], r["condizione"]]
            s = E.valida_predizione(p, r, k, identita[nome], ex.input_ids.tolist(), proc.tokenizer)
            scores[nome].append(dict(**s, sha_predizione=impronta(p)))
        sintesi[nome] = dict(famiglie=E.famiglie(scores[nome]))
        if nome != "Violetto":
            sintesi[nome]["T_NT"] = E.conservati(scores["Violetto"], scores[nome])
    P.write_new_json(out / "punteggi.json", dict(per_id=scores, confronti=sintesi))


def stima_copie(cfg, params, *, orizzonte=256):
    copie = []
    for nome, p in params:
        q = torch.nn.Parameter(p.detach().clone())
        q.grad = p.grad.detach().clone()
        esigi(q.data_ptr() != p.data_ptr() and q.grad.data_ptr() != p.grad.data_ptr(), "alias")
        copie.append((nome, q))
    ptr = [q.data_ptr() for _,p in copie for q in (p,p.grad)]
    esigi(len(set(ptr)) == len(ptr) and
          not set(ptr).intersection(q.data_ptr() for _,p in params for q in (p,p.grad)), "alias fra tensori")
    opt, _, groups = trainer.costruisci_ottimizzatore(cfg, copie, orizzonte, copie[0][1].device)
    cpu.gruppi(opt, copie, groups)
    esigi(all(not o.state for o in opt.ottimizzatori.values()), "stati non freschi")
    lrs = trainer.lr_per_tensore(opt, copie)
    opt.step()  # una trasformazione, solo su copie scollegate che vengono poi scartate
    righe = []
    for (nome, q), (_, p) in zip(copie, params, strict=True):
        w = float(p.detach().norm())
        delta = float((q.detach()-p.detach()).norm())
        picco = cfg["lr"] if groups[nome] == "adamw" else cfg["ottimizzatore"]["normuon"]["lr"]
        esigi(math.isfinite(delta) and math.isclose(lrs[nome], picco/max(1,cfg["warmup_passi"])), "variazione o LR")
        righe.append(dict(nome=nome, gruppo=groups[nome], lr=lrs[nome], picco=picco,
                          norma=w, delta=delta, rapporto=delta/w if w else None))
    return righe


def misura(cfg, model, proc, params, batch, v, device):
    torch.manual_seed(cfg["seme"])
    model.zero_grad(set_to_none=True)
    esempi = [cpu.D.esempio(proc, (TECNICO / (r["sha256"]+".png")).read_bytes(), r["domanda"],
                            r["target"][v], cfg["contratto"]) for r in batch]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    lotto = {k: t.to(device) for k, t in trainer.collate(esempi, cfg["coda"]).items()}
    denominatore = train_utils.token_supervisionati(lotto["labels"])
    esigi(denominatore > 0 and all(p.grad is None for _, p in params), "residui")
    maschere = Counter()

    def osserva(mod, args, kwargs):
        # LimiteAttention riceve la maschera come quinto argomento posizionale.
        mask = kwargs.get("attention_mask", args[4] if len(args) > 4 else "assente")
        stato = str(tuple(mask.shape)) if torch.is_tensor(mask) else str(mask)
        maschere[("globale/" if mod.is_global else "locale/") + stato] += 1

    hooks = [m.register_forward_pre_hook(osserva, with_kwargs=True)
             for n, m in model.language_model.named_modules() if n.endswith(".self_attn")]
    try:
        with trainer.sonda_prodotti(model) as prodotti:
            loss = model(**lotto, loss_fn=train_utils.chunked_ce).loss
        esigi(torch.isfinite(loss).item() and set(prodotti) == {"bf16"}, "loss o precisione")
        loss.backward()
        torch.cuda.synchronize()
    finally:
        for h in hooks:
            h.remove()
    dt = time.perf_counter()-t0
    pre = {n: float(p.grad.norm()) for n, p in params}
    norm = float(torch.nn.utils.clip_grad_norm_([p for _, p in params], cfg["grad_clip"], error_if_nonfinite=True))
    post = {n: float(p.grad.norm()) for n, p in params}
    dopo = math.sqrt(sum(x*x for x in post.values()))
    esigi(math.isfinite(norm) and dopo <= 1.00001 and all(p.grad is None for p in model.parameters()
                                                          if not p.requires_grad), "gradienti")
    picco = torch.cuda.max_memory_allocated()
    t = time.perf_counter()
    update = stima_copie(cfg, params)
    torch.cuda.synchronize()
    return dict(variante=v, ids=[r["scena"] for r in batch], denominatore=denominatore, loss=float(loss.detach()),
                lunghezze=[len(e) for e in esempi], oltre_1024=any(len(e)>1024 for e in esempi),
                prodotti=prodotti, maschere=maschere, grad_pre=pre, grad_post=post, norma=norm, dopo=dopo,
                picco_byte=picco, secondi=dt, stime=update, secondi_copie=time.perf_counter()-t,
                picco_con_copie_byte=torch.cuda.max_memory_allocated(), riservata_byte=torch.cuda.max_memory_reserved())


def gradienti(out, device):
    cfg = trainer.carica_ricetta(cpu.ricette()[0])[1]
    model, proc, info = trainer.modello_reale(cfg, device, adapter=R.ROOT / R.CHECKPOINT)
    prima = impronta_adapter(model)
    esigi(prima == trainer.impronta_file_adapter(R.ROOT / R.CHECKPOINT / "vl_adapter.safetensors"), "pesi R")
    model.set_trainable("f1")
    model.train()
    model.vision.eval()
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    esigi({n for n, _ in params} == model.adapter_parameter_names() and len(params) == 19, "congelamento")
    prec = caricamento.precisione_effettiva(model)
    esigi(prec["adapter"] == ["torch.float32"] and prec["encoder_pesi"] == ["torch.bfloat16"]
          and info["precisione"]["decoder"] == "torch.bfloat16", "precisioni")
    rows = cpu.W.leggi(TECNICO / "lotti.jsonl")
    esigi(len(rows) == 16 and all(r["scena"].startswith("cal-") for r in rows), "lotto tecnico")
    tentativi = []
    for n in (8, 4, 2, 1):
        try:
            for j in (0, 8):
                for v in VARIANTI:
                    misura_v = misura(cfg, model, proc, params, rows[j:j+n], v, device)
                    model.zero_grad(set_to_none=True)
                    esigi(impronta_adapter(model) == prima, "modello modificato")
                    tentativi.append(dict(**misura_v, lotto=j//8, batch=n))
                    print(v, j, n, misura_v["norma"], misura_v["picco_byte"])
        except torch.cuda.OutOfMemoryError:
            tentativi.append(dict(oom=True, batch=n, lotto=j//8, variante=v))
        else:
            P.write_new_json(out / "gradienti.json", dict(impronta_R=prima, precisioni=prec, tentativi=tentativi,
                                                          batch_comune=n, passi_ipotetici=2048//n))
            return
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
    raise MemoryError("nessun batch comune")


def main(out, prerequisito):
    pilota.nel_job("tecnico")
    esigi(torch.cuda.device_count() == 1 and "H100" in torch.cuda.get_device_name(), "serve una H100")
    prima = cpu.integrita(solo_tecnica=True)
    rep = cpu.leggi(prerequisito / "cpu.json")
    esigi(rep["indice"] == cpu.INDICE and rep["codice"]["commit"] == P.code_identity()["commit"], "verifica CPU")
    out.mkdir(parents=True)
    r = ricetta.carica(cpu.ricette()[0])
    pesi = caricamento.pesi(r["modello"])
    ricetta.controlla_pesi(r, pesi)
    inferenza(out, "cuda", r["modello"]["pesi_sha256"])
    gc.collect()
    torch.cuda.empty_cache()
    gradienti(out, "cuda")
    esigi(prima == cpu.integrita(solo_tecnica=True) and pesi == caricamento.pesi(r["modello"]), "sorgenti alterate")
    P.write_new_json(out / "gpu.json", dict(**prima, pesi=pesi, ambiente=trainer.identita(None, None),
                                            prerequisito=str(prerequisito), integrita=True))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
