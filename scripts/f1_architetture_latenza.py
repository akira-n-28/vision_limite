#!/usr/bin/env python3
"""Latenza fino al primo token delle sei architetture F1 (docs/SCHEDA_PILOTA_1.md §22), col metodo registrato in
limite_vl.f1_selezione.LATENZA prima dei sei run. Solo in un job GPU; il launcher ritirato si legge alla revisione
3a7b6b1: `git show 3a7b6b1:slurm/f1_architetture_latenza.sbatch`.

Uso:
  python scripts/f1_architetture_latenza.py --checkpoint A=DIR ... F=DIR --campione FILE --dati data/f1/mm-1 --out DIR
  [--prova]  (1 riscaldamento, 1 giro, 2 ripetizioni; formato f1-architetture-latenza/prova, non accettato dal punteggio)

- **Modelli:** i sei checkpoint dati (per la scelta: passo-003605 di ogni run), ciascuno con la config registrata della
  sua variante (f1_selezione.CONFIG, sha256 controllato), caricati insieme nello stesso job e sulla stessa GPU.
- **Ingressi:** i 40 esempi del campione registrato (config/diagnosi/f1-architetture-2-rami-campione.json, sha256
  controllato), coi PNG e le domande dei pacchetti di data/f1/mm-1 (file verificati sul manifest dei dati, sha256 dei
  PNG uguali al campione). Nessuna chiave: le domande sono negli ingressi.
- **Misura** (batch 1, nessun padding), per ingresso:
    t0 → processore (decodifica del PNG, patch alla risoluzione nativa, token del prompt col prefill del contratto),
    copia sulla GPU, sincronizzazione → t1 → forward con la cache (encoder fino al blocco principale, proiettori, rami,
    decoder) e logit dell'ultima posizione, sincronizzazione → t2 → argmax e .item() → t3.
    prefill = t2 − t1; TTFT = t3 − t0; preparazione = t1 − t0.
- **Ordine:** riscaldamento (3 misure per ingresso e variante, scartate), poi 5 giri; nel giro k le varianti nell'ordine
  A-F ruotato di k posizioni, dentro la variante gli ingressi nell'ordine del campione, 5 ripetizioni di fila.
- **Controlli:** primo token misurato uguale a quello di generate() con un token nuovo su ogni ingresso (un disaccordo è
  ammesso solo come quasi-pareggio bf16: distanza fra i primi due logit ≤ QUASI_PAREGGIO, riportato); parametri visivi
  attivi contati sui moduli di SigLIP2 eseguiti in un forward (hook: embedding, blocchi 0..principale, post_layernorm,
  testa) più tutti quelli dell'adapter; blocchi eseguiti uguali a 0..principale; checkpoint coi rami e la modalità della
  variante.
-> OUT/latenza.json (formato f1-architetture-latenza/1, sintesi per variante e famiglia) e OUT/misure.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from limite_vl import f1_dati, provenance  # noqa: E402
from limite_vl import f1_selezione as S  # noqa: E402

FORMATO = "f1-architetture-latenza/1"
FORMATO_PROVA = "f1-architetture-latenza/prova"  # prova breve dello script (1 giro): il punteggio non la accetta
PROVA = {"riscaldamento": 1, "giri": 1, "ripetizioni": 2}
CAMPIONE_SHA256 = "fede23cf0e41e74ba51b81bbba3fc5b2f87efc77f4f83ab30e88fd1c511256bc"
QUASI_PAREGGIO = 0.125  # distanza fra i primi due logit sotto cui un disaccordo bf16 col generate() è un quasi-pareggio


def ordine_giro(k: int, varianti=S.VARIANTI) -> list[str]:
    """Varianti del giro k: A-F ruotato di k posizioni."""
    k %= len(varianti)
    return list(varianti[k:]) + list(varianti[:k])


def famiglia_ingresso(e: dict) -> str:
    """Famiglia dell'ingresso per la sintesi: geometria, grafici, formule, pagine, plotqa, unimer."""
    s = e["strato"].split("/")[0]
    return {"plotqa": "plotqa", "unimer": "unimer"}.get(s, s)


def ingressi_campione(campione_path: Path, dati: Path) -> tuple[list[dict], dict]:
    from limite_vl import pilota1_dati as D

    campione = json.loads(campione_path.read_text(encoding="utf-8"))
    out, ident = [], {}
    for p in sorted({e["pacchetto"] for e in campione["elenco"]}):
        if "riservato" in p or p not in f1_dati.PACCHETTI_F1:
            raise ValueError(f"pacchetto {p!r}")
        ingressi, tar = f1_dati.file_pacchetto(p)
        ident[p] = f1_dati.verifica_file(dati, (ingressi, tar))
        rows = {r["id"]: r for r in D.ingressi_valutazione(dati / ingressi)}
        sel = [e for e in campione["elenco"] if e["pacchetto"] == p]
        imgs = D.immagini_tar(dati / tar, {rows[e["id"]]["immagine"] for e in sel})
        for e in sel:
            data = imgs[rows[e["id"]]["immagine"]]
            if D.sha256_bytes(data) != e["sha256"]:
                raise ValueError(f"{p}/{e['id']}: PNG diverso dal campione")
            out.append({"chiave": f"{p}/{e['id']}", "pacchetto": p, "id": e["id"], "strato": e["strato"],
                        "famiglia": famiglia_ingresso(e), "griglia": e.get("griglia"), "png": data,
                        "domanda": rows[e["id"]]["domanda"]})
    pos = {(e["pacchetto"], e["id"]): i for i, e in enumerate(campione["elenco"])}
    out.sort(key=lambda x: pos[(x["pacchetto"], x["id"])])
    return out, {"file": str(campione_path), "sha256": provenance.sha256_file(campione_path), "esempi": len(out),
                 "job": campione.get("job_id"), "pacchetti": ident}


def parametri_visivi_attivi(model, batch: dict, blocco: int) -> dict:
    """Moduli di SigLIP2 eseguiti in un forward (hook) e parametri: quelli dei moduli eseguiti più l'adapter."""
    import torch

    v = model.vision
    moduli = {"embeddings": v.embeddings, "post_layernorm": getattr(v, "post_layernorm", None),
              "head": getattr(v, "head", None)}
    moduli.update({f"layer.{i}": m for i, m in enumerate(v.encoder.layers)})
    eseguiti: set[str] = set()
    hooks = [m.register_forward_hook(lambda mod, inp, out, n=n: eseguiti.add(n)) for n, m in moduli.items() if m is not None]
    try:
        with torch.no_grad():
            model(**batch, use_cache=True)
    finally:
        for h in hooks:
            h.remove()
    enc = sum(p.numel() for n in eseguiti for p in moduli[n].parameters())
    ada = sum(t.numel() for t in model.adapter_state_dict().values())
    blocchi = sorted(int(n.split(".")[1]) for n in eseguiti if n.startswith("layer."))
    return {"moduli_eseguiti": sorted(eseguiti, key=lambda n: (n.startswith("layer."), int(n.split(".")[1]) if "." in n else 0, n)),
            "blocchi_eseguiti": blocchi, "blocchi_attesi": list(range(blocco + 1)),
            "testa_eseguita": "head" in eseguiti, "encoder": enc, "adapter": ada, "totale": enc + ada}


def misura_una(model, processor, x: dict, contratto: str, device, sync) -> dict:
    import torch

    from limite_vl import pilota1_dati as D
    from limite_vl.generation import left_pad

    sync()
    t0 = time.perf_counter()
    ex = D.esempio(processor, x["png"], x["domanda"], None, contratto)
    batch = {k: t.to(device) for k, t in left_pad([ex]).items()}
    sync()
    t1 = time.perf_counter()
    with torch.no_grad():
        o = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                  pixel_values=batch.get("pixel_values"), pixel_attention_mask=batch.get("pixel_attention_mask"),
                  spatial_shapes=batch.get("spatial_shapes"), use_cache=True)
        lg = model.logits(o.hidden_states[:, -1:])
    sync()
    t2 = time.perf_counter()
    tok = int(lg[0, -1].argmax().item())
    t3 = time.perf_counter()
    return {"token": tok, "preparazione_s": t1 - t0, "prefill_s": t2 - t1, "ttft_s": t3 - t0,
            "lunghezza": int(batch["input_ids"].shape[1])}


def controllo_generate(model, processor, x: dict, contratto: str, device) -> dict:
    import torch

    from limite_vl import pilota1_dati as D
    from limite_vl.generation import left_pad
    from limite_vl.processing import EOS_ID

    batch = {k: t.to(device) for k, t in left_pad([D.esempio(processor, x["png"], x["domanda"], None, contratto)]).items()}
    with torch.no_grad():
        o = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                  pixel_values=batch.get("pixel_values"), pixel_attention_mask=batch.get("pixel_attention_mask"),
                  spatial_shapes=batch.get("spatial_shapes"), use_cache=True)
        lg = model.logits(o.hidden_states[:, -1:])[0, -1].float()
        top = torch.topk(lg, 2)
        gen = model.generate(batch["input_ids"], attention_mask=batch["attention_mask"],
                             pixel_values=batch.get("pixel_values"), pixel_attention_mask=batch.get("pixel_attention_mask"),
                             spatial_shapes=batch.get("spatial_shapes"), max_new_tokens=1, do_sample=False, use_cache=True,
                             pad_token_id=EOS_ID)
    g = int(gen[0, batch["input_ids"].shape[1]])
    m = int(top.indices[0])
    return {"misurato": m, "generate": g, "uguale": m == g, "distanza_primi_due": float(top.values[0] - top.values[1])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", action="append", required=True, help="X=cartella del checkpoint, per ogni variante")
    ap.add_argument("--campione", type=Path, required=True)
    ap.add_argument("--dati", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prova", action="store_true", help=f"prova breve dello script {PROVA}, formato {FORMATO_PROVA}")
    args = ap.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("f1_architetture_latenza.py va eseguito in un job SLURM")
    import torch

    import pilota1_addestramento as trainer
    from limite_vl.modeling import ADAPTER_WEIGHTS
    from limite_vl import pilota1_dati as D
    from limite_vl.generation import left_pad

    if not torch.cuda.is_available():
        sys.exit("serve una GPU")
    t_start = time.time()
    device = torch.device("cuda")
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    ck = dict(x.split("=", 1) for x in args.checkpoint)
    if sorted(ck) != sorted(S.VARIANTI):
        sys.exit(f"checkpoint per {sorted(ck)}, attesi {list(S.VARIANTI)}")
    L = {**S.LATENZA, **(PROVA if args.prova else {})}
    res: dict = {"formato": FORMATO_PROVA if args.prova else FORMATO, "job_id": os.environ.get("SLURM_JOB_ID"), "nodo": platform.node(),
                 "codice": provenance.code_identity(ROOT), "gpu": trainer.gpu(), "metodo": L,
                 "versioni": {"torch": torch.__version__, "cuda": torch.version.cuda},
                 "tf32": {"matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32}}
    controlli: dict[str, bool] = {}
    ingressi, info_ing = ingressi_campione(args.campione, args.dati)
    res["ingressi"] = {**info_ing, "elenco": [{k: x[k] for k in ("chiave", "strato", "famiglia", "griglia")} for x in ingressi]}
    controlli["campione_registrato_40_ingressi"] = info_ing["sha256"] == CAMPIONE_SHA256 and len(ingressi) == 40

    def sync():
        torch.cuda.synchronize(device)

    modelli, contratti = {}, set()
    res["varianti"] = {}
    for v in S.VARIANTI:
        cfg_file = ROOT / S.CONFIG[v]
        cfg = trainer.carica_config(cfg_file)
        d = Path(ck[v])
        model, processor, info = trainer.modello_reale(cfg, device, adapter=d)
        model.eval()
        modelli[v] = (model, processor)
        contratti.add(cfg["contratto"])
        x0 = ingressi[0]
        batch0 = {k: t.to(device) for k, t in left_pad([D.esempio(processor, x0["png"], x0["domanda"], None,
                                                                    cfg["contratto"])]).items()}
        par = parametri_visivi_attivi(model, batch0, S.ARCHITETTURA[v][0])
        vl = json.loads((d / "vl_config.json").read_text(encoding="utf-8"))
        rami = tuple((int(r["blocco_vit"]), r["inserimento"]) for r in (vl.get("vision_aux") or []))
        res["varianti"][v] = {"checkpoint": str(d), "adapter_sha256": provenance.sha256_file(d / ADAPTER_WEIGHTS),
                              "config": str(cfg_file), "config_sha256": provenance.sha256_file(cfg_file),
                              "parametri_visivi_attivi": par["totale"], "parametri": par,
                              "parametri_totali_modello": sum(p.numel() for p in model.parameters()),
                              "info_modello": info}
        controlli[f"{v}_config_registrata"] = res["varianti"][v]["config_sha256"] == S.CONFIG_SHA256[v]
        controlli[f"{v}_checkpoint_della_variante"] = (vl.get("vision_feature_block") == S.ARCHITETTURA[v][0]
                                                       and rami == tuple(S.ARCHITETTURA[v][1])
                                                       and vl.get("aux_reinjection", "diretta") == S.ARCHITETTURA[v][2])
        controlli[f"{v}_blocchi_eseguiti_0_principale_senza_testa"] = (par["blocchi_eseguiti"] == par["blocchi_attesi"]
                                                                       and not par["testa_eseguita"])
        print(f"{v}: caricato {d}, parametri visivi attivi {par['totale']:,}", flush=True)
    if len(contratti) != 1:
        raise ValueError(f"contratti diversi: {contratti}")
    contratto = contratti.pop()
    res["memoria_dopo_il_caricamento_byte"] = torch.cuda.memory_allocated(device)

    # controllo del primo token col generate()
    gen = {}
    for v, (model, processor) in modelli.items():
        gen[v] = [{"chiave": x["chiave"], **controllo_generate(model, processor, x, contratto, device)} for x in ingressi]
    res["primo_token"] = {v: {"uguali": sum(g["uguale"] for g in rs), "ingressi": len(rs),
                              "disaccordi": [g for g in rs if not g["uguale"]]} for v, rs in gen.items()}
    controlli["primo_token_uguale_a_generate_salvo_quasi_pareggi"] = all(
        g["uguale"] or g["distanza_primi_due"] <= QUASI_PAREGGIO for rs in gen.values() for g in rs)
    tok_gen = {(v, g["chiave"]): g["generate"] for v, rs in gen.items() for g in rs}

    # riscaldamento
    torch.cuda.reset_peak_memory_stats(device)
    for v in S.VARIANTI:
        model, processor = modelli[v]
        for x in ingressi:
            for _ in range(L["riscaldamento"]):
                misura_una(model, processor, x, contratto, device, sync)
    # giri
    righe, token_diversi = [], 0
    with open(args.out / "misure.jsonl", "x", encoding="utf-8") as fh:
        for g in range(L["giri"]):
            for v in ordine_giro(g):
                model, processor = modelli[v]
                for x in ingressi:
                    for r in range(L["ripetizioni"]):
                        m = misura_una(model, processor, x, contratto, device, sync)
                        token_diversi += m["token"] != tok_gen[(v, x["chiave"])]
                        row = {"variante": v, "giro": g, "id": x["chiave"], "famiglia": x["famiglia"], "ripetizione": r,
                               **m}
                        righe.append(row)
                        fh.write(json.dumps(row) + "\n")
            print(f"giro {g + 1}/{L['giri']} concluso", flush=True)
    res["memoria_picco_misure_byte"] = torch.cuda.max_memory_allocated(device)
    res["token_misurati_diversi_da_generate"] = token_diversi
    fam = {x["chiave"]: x["famiglia"] for x in ingressi}
    res["sintesi"] = S.riassumi_latenza(righe, fam)
    for v in S.VARIANTI:
        prep = [r["preparazione_s"] for r in righe if r["variante"] == v]
        res["sintesi"][v]["preparazione_mediana_s"] = sorted(prep)[len(prep) // 2]
    controlli["misure_complete"] = len(righe) == len(S.VARIANTI) * L["giri"] * len(ingressi) * L["ripetizioni"]
    res["controlli"] = controlli
    res["esito"] = "conforme" if all(controlli.values()) else "non conforme"
    res["durata_s"] = round(time.time() - t_start, 1)
    provenance.write_new_json(args.out / "latenza.json", res)
    for k, ok in controlli.items():
        print(("ok   " if ok else "FAIL ") + k, flush=True)
    for v in S.VARIANTI:
        s = res["sintesi"][v]
        print(f"{v}: TTFT {s['ttft_s']['mediana'] * 1000:.2f} ms (ampiezza {s['ttft_s']['ampiezza'] * 1000:.2f}), prefill "
              f"{s['prefill_s']['mediana'] * 1000:.2f} ms, parametri visivi attivi {res['varianti'][v]['parametri_visivi_attivi']:,}",
              flush=True)
    print(f"ESITO: {res['esito']} -> {args.out / 'latenza.json'}", flush=True)
    return 0 if res["esito"] == "conforme" else 1


if __name__ == "__main__":
    sys.exit(main())
