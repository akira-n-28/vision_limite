"""Misure di latenza riutilizzabili per confrontare le architetture sul campione registrato (scheda del pilota, §§22.5,
23.8 e 25.1), senza riga di comando:
- ingressi_campione: i 40 ingressi del campione registrato (CAMPIONE, sha256 CAMPIONE_SHA256), con manifest dei
  pacchetti e PNG verificati;
- misura_una: TTFT e prefill col metodo del 32223; controllo_generate: primo token misurato contro generate();
- tempo_generate: generate() con un numero fisso di token nuovi; il tempo per token successivo (TPOT) è
  (tempo con n token − tempo con 1) / (n − 1);
- feature_proiettori e tempi_proiettori: soli proiettori sulle feature di un forward reale; tempo_encoder: encoder e
  proiettori (encode_visual);
- parametri_visivi_attivi: moduli di SigLIP2 eseguiti e parametri attivi.
Le ripetizioni si aggregano per giro con limite_vl.f1_selezione.riassumi_latenza (anche per misure diverse da TTFT e
prefill). Le CLI storiche di latenza si leggono alla revisione b1f80aa; il confronto PF32/PBF16 che usava queste misure
(sottocomandi memoria e latenza di scripts/f1_efficienza.py, job 32244) alla revisione 876af14.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

CAMPIONE = "config/diagnosi/f1-architetture-2-rami-campione.json"  # 40 ingressi del job 32127
CAMPIONE_SHA256 = "fede23cf0e41e74ba51b81bbba3fc5b2f87efc77f4f83ab30e88fd1c511256bc"


def ingressi_campione(campione_path: Path, dati: Path) -> tuple[list[dict], dict]:
    """Ingressi del campione registrato nell'ordine del file, con PNG e domanda dai pacchetti di dati; un file diverso
    da CAMPIONE_SHA256 è rifiutato prima di leggere i dati."""
    from limite_vl import f1_dati
    from limite_vl import pilota1_dati as D

    raw = campione_path.read_bytes()
    sha = D.sha256_bytes(raw)
    if sha != CAMPIONE_SHA256:
        raise ValueError(f"{campione_path}: sha256 {sha}, atteso il campione registrato {CAMPIONE_SHA256}")
    campione = json.loads(raw.decode("utf-8"))
    out, ident = [], {}
    pacchetti = sorted({e["pacchetto"] for e in campione["elenco"]})
    for p in pacchetti:
        if "riservato" in p or p not in f1_dati.PACCHETTI_F1:
            raise ValueError(f"pacchetto {p!r}")
    manifest = f1_dati.leggi_manifest(dati)
    for p in pacchetti:
        ingressi, tar = f1_dati.file_pacchetto(p)
        letti = {}
        ident[p] = f1_dati.verifica_file(dati, (ingressi, tar), manifest, letti)
        rows = {r["id"]: r for r in D.ingressi_valutazione(dati / ingressi, letti[ingressi])}
        sel = [e for e in campione["elenco"] if e["pacchetto"] == p]
        imgs = D.immagini_tar(dati / tar, {rows[e["id"]]["immagine"] for e in sel}, letti[tar])
        for e in sel:
            data = imgs[rows[e["id"]]["immagine"]]
            if D.sha256_bytes(data) != e["sha256"]:
                raise ValueError(f"{p}/{e['id']}: PNG diverso dal campione")
            out.append({"chiave": f"{p}/{e['id']}", "pacchetto": p, "id": e["id"], "strato": e["strato"],
                        "famiglia": e["strato"].split("/")[0], "griglia": e.get("griglia"), "png": data,
                        "domanda": rows[e["id"]]["domanda"]})
    pos = {(e["pacchetto"], e["id"]): i for i, e in enumerate(campione["elenco"])}
    out.sort(key=lambda x: pos[(x["pacchetto"], x["id"])])
    return out, {"file": str(campione_path), "sha256": sha, "esempi": len(out), "job": campione.get("job_id"),
                 "pacchetti": ident}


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
    """Preparazione e copia tra t0 e t1, prefill tra t1 e t2, argmax e .item() tra t2 e t3.
    La TTFT va da t0 a t3. La diagnostica dei logit e dei pareggi segue t3."""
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
    v = lg[0, -1].float()
    top = torch.topk(v, 2)
    massimo = float(top.values[0])
    pari = torch.nonzero(v == massimo).flatten().tolist()
    # con logit bf16 uguali (pareggio esatto) topk può elencare per primo un altro dei massimi: il secondo candidato è
    # il migliore diverso dal token cronometrato
    altri = v.clone()
    altri[tok] = float("-inf")
    secondo = int(altri.argmax())
    return {"token": tok, "preparazione_s": t1 - t0, "prefill_s": t2 - t1, "ttft_s": t3 - t0,
            "lunghezza": int(batch["input_ids"].shape[1]), "secondo": secondo,
            "distanza_primi_due": float(top.values[0] - top.values[1]),
            "argmax_fra_i_massimi": float(v[tok]) == massimo, "token_ai_pari_merito": pari[:8],
            "pareggio_esatto": len(pari) > 1}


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
    m = int(lg.argmax())
    return {"misurato": m, "generate": g, "uguale": m == g, "distanza_primi_due": float(top.values[0] - top.values[1])}


def tempo_generate(model, batch: dict, nuovi: int, sync) -> float:
    """Secondi di generate() greedy con esattamente `nuovi` token nuovi (EOS soppresso), fra due sincronizzazioni."""
    import torch

    from limite_vl.processing import EOS_ID

    sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        model.generate(batch["input_ids"], attention_mask=batch["attention_mask"], pixel_values=batch.get("pixel_values"),
                       pixel_attention_mask=batch.get("pixel_attention_mask"), spatial_shapes=batch.get("spatial_shapes"),
                       max_new_tokens=nuovi, min_new_tokens=nuovi, do_sample=False, use_cache=True,
                       pad_token_id=EOS_ID, eos_token_id=EOS_ID)
    sync()
    return time.perf_counter() - t0


def feature_proiettori(model, batch: dict) -> dict:
    """Ingressi (feature float32 e griglie) dei proiettori catturati da un forward reale con la cache, senza gradiente."""
    import torch

    preso = {}
    hooks = [p.register_forward_pre_hook(lambda m, a, k=k: preso.__setitem__(k, (a[0].detach().clone(), a[1].detach().clone())))
             for k, p in model.projector_modules().items()]
    try:
        with torch.no_grad():
            model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                  pixel_values=batch.get("pixel_values"), pixel_attention_mask=batch.get("pixel_attention_mask"),
                  spatial_shapes=batch.get("spatial_shapes"), use_cache=True)
    finally:
        for h in hooks:
            h.remove()
    return preso


def tempi_proiettori(model, ingresso: dict, riscaldamento: int, iterazioni: int) -> list[float]:
    """Un passaggio = principale + rami (come in _encode_groups); eventi CUDA per iterazione, millisecondi."""
    import torch

    mods = model.projector_modules()

    def passaggio():
        for k, p in mods.items():
            p(*ingresso[k])

    with torch.no_grad():
        for _ in range(riscaldamento):
            passaggio()
        torch.cuda.synchronize()
        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iterazioni)]
        for a, b in ev:
            a.record()
            passaggio()
            b.record()
        torch.cuda.synchronize()
    return [a.elapsed_time(b) for a, b in ev]


def tempo_encoder(model, batch: dict, sync) -> float:
    """Secondi di encode_visual (encoder e proiettori) fra due sincronizzazioni, senza gradiente."""
    import torch

    sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        model.encode_visual(batch["pixel_values"], batch["pixel_attention_mask"], batch["spatial_shapes"])
    sync()
    return time.perf_counter() - t0
