#!/usr/bin/env python3
"""Coda di padding del collator su H100 (docs/SCHEDA_PILOTA_1.md §27). Code, precisioni, misure e letture sono registrati
in limite_vl.f1_coda (M) prima del job; si riusano gli strumenti del §26 (scripts/f1_precisione_mista.py) e del trainer
reale. Lo stato del passo 3.500 resta in sola lettura; ogni sottocomando scrive in una cartella nuova.

Sottocomandi (launcher slurm/f1_coda_*.sbatch):
- verifica (CPU, porta del collaudo): config, stato del passo 3.500, verifica 32263 registrata, minibatch 3.500-3.507
  ricostruiti come nel trainer e uguali a consumati.tsv, passi.jsonl e verifica 32263, righe entro la finestra, regola
  delle code contro il PackedCollator corrente, letture su scenari noti; scrive lotti.json.
- collaudo (GPU, un'unica allocazione): esame di maschere e kernel, confronto numerico fra le code per precisione,
  controllo a parità di kernel, tempi; letture registrate e TABELLA.md.
- diagnosi (GPU, §27.2): strade cuDNN STORICA e NUOVA contro il riferimento con l'attenzione del decoder in float32
  (kernel MATH), per precisione e minibatch; kernel efficient come contesto; lettura registrata e TABELLA.md.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import f1_efficienza as FES  # noqa: E402
import f1_encoder_bf16 as EB  # noqa: E402
import f1_precisione_mista as PM  # noqa: E402
from limite_vl import f1_coda as M  # noqa: E402
from limite_vl import provenance  # noqa: E402

FORMATO = {k: f"{M.SERIE}-{k}/1" for k in ("verifica", "lotti", "collaudo", "diagnosi")}
FILE_STATO = PM.FILE_STATO
DISPOSITIVO = "cuda"  # "cpu" solo nel collaudo finto dei test (tests/test_f1_coda.py)
PARZIALE: dict = {}  # risultati e controlli del collaudo in corso, scritti da main se un'eccezione lo interrompe
PATTERN_ATTENZIONE = ("scaled_dot_product", "flash_attention", "efficient_attention", "cudnn_attention")


def nel_job(nome: str) -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit(f"f1_coda.py {nome} va eseguito in un job SLURM")


def esito(c: dict) -> str:
    return "conforme" if c and all(c.values()) else "non conforme"


# ---------------------------------------------------------------- regola delle code e scenari (CPU)

def scenari_regola() -> dict:
    """posizioni_riga contro il PackedCollator corrente (la coda NUOVA) e contro i valori attesi della STORICA, su righe
    con un esempio (con e senza coda) e con due esempi impacchettati."""
    import numpy as np

    from limite_vl.collator import PackedCollator
    from limite_vl.processing import Example

    def ex(n):
        return Example(input_ids=np.arange(1, n + 1, dtype=np.int32), labels=np.full(n, -100, dtype=np.int32))

    casi = {"un_esempio_con_coda": ([[3], [5], [1]], 5), "senza_coda": ([[4], [4]], 4),
            "impacchettati": ([[2, 3], [4]], 8)}
    out = {}
    for nome, (righe, L) in casi.items():
        pos = PackedCollator(L)([[ex(n) for n in r] for r in righe])["position_ids"].tolist()
        out[nome] = {"collator": pos, "regola_nuova": [M.posizioni_riga(r, L, M.NUOVA) for r in righe],
                     "regola_storica": [M.posizioni_riga(r, L, M.STORICA) for r in righe]}
        out[nome]["ok"] = out[nome]["collator"] == out[nome]["regola_nuova"]
    out["un_esempio_con_coda"]["ok"] &= out["un_esempio_con_coda"]["regola_storica"] == [
        [0, 1, 2, 0, 1], [0, 1, 2, 3, 4], [0, 0, 1, 2, 3]]
    out["senza_coda"]["ok"] &= out["senza_coda"]["regola_storica"] == out["senza_coda"]["regola_nuova"]
    # riga 0: due esempi impacchettati, coda da 0 in entrambe le regole; riga 1: un esempio con la coda
    out["impacchettati"]["ok"] &= (out["impacchettati"]["regola_nuova"] == [[0, 1, 0, 1, 2, 0, 1, 2], [0, 1, 2, 3, 4, 5, 6, 7]]
                                   and out["impacchettati"]["regola_storica"] == [[0, 1, 0, 1, 2, 0, 1, 2],
                                                                                  [0, 1, 2, 3, 0, 1, 2, 3]])
    return out


def scenari_letture() -> dict:
    t = lambda a, va, b, vb: {M.STORICA: {"mediana_s": a, "ampiezza_s": va}, M.NUOVA: {"mediana_s": b, "ampiezza_s": vb}}  # noqa: E731
    mem = {M.STORICA: 40 * M.GIB, M.NUOVA: 39 * M.GIB}
    casi = {"guadagno_distinguibile": (M.lettura_tempi(t(0.36, 0.01, 0.33, 0.01), mem)["distinguibile"], True),
            "guadagno_nel_rumore": (M.lettura_tempi(t(0.36, 0.02, 0.35, 0.01), mem)["distinguibile"], False)}
    v = lambda s, n: {M.STORICA: s, M.NUOVA: n}  # noqa: E731
    eq = M.lettura_loss({"RIF": {3500: v([2.0, 2.0], [2.0005, 2.0])}, "MISTA": {3500: v([1.0, 1.0], [1.0, 1.0])}})
    casi["loss_entro_tolleranza"] = (eq["equivalente"], True)
    neq = M.lettura_loss({"RIF": {3500: v([2.0, 2.0], [2.01, 2.01])}, "MISTA": {3500: v([1.0, 1.0], [1.0, 1.0])}})
    casi["loss_oltre_tolleranza"] = (neq["equivalente"], False)
    casi["maschere_storica_con_coda"] = (M.maschere_attese([10, 7], M.STORICA), True)
    casi["maschere_storica_senza_coda"] = (M.maschere_attese([7, 7], M.STORICA), False)
    casi["maschere_nuova"] = (M.maschere_attese([10, 7], M.NUOVA), False)
    try:
        M.maschere_attese([M.FINESTRA + 1, 7], M.NUOVA)
        oltre = False
    except ValueError:
        oltre = True
    casi["nuova_oltre_la_finestra_rifiutata"] = (oltre, True)
    d = lambda ls, ln, gs, gn: {"loss": v(ls, ln), "gradienti": v(gs, gn)}  # noqa: E731
    vicina_n = {p: {3500: d(0.02, 0.01, 0.10, 0.05), 3501: d(0.03, 0.01, 0.08, 0.04)} for p in M.PRECISIONI}
    vicina_s = {p: {3500: d(0.01, 0.02, 0.05, 0.10), 3501: d(0.01, 0.03, 0.04, 0.08)} for p in M.PRECISIONI}
    misto = {p: {3500: d(0.02, 0.01, 0.05, 0.10), 3501: d(0.03, 0.01, 0.04, 0.08)} for p in M.PRECISIONI}
    discordi = {M.RIF: vicina_n[M.RIF], M.MISTA: vicina_s[M.MISTA]}
    casi["diagnosi_nuova_piu_vicina"] = (M.lettura_diagnosi(vicina_n)["verdetto"], M.NUOVA)
    casi["diagnosi_storica_piu_vicina"] = (M.lettura_diagnosi(vicina_s)["verdetto"], M.STORICA)
    casi["diagnosi_loss_e_gradienti_discordi"] = (M.lettura_diagnosi(misto)["verdetto"], "nessuna")
    casi["diagnosi_precisioni_discordi"] = (M.lettura_diagnosi(discordi)["verdetto"], "nessuna")
    casi["diagnosi_conteggio_dei_minibatch"] = (
        M.lettura_diagnosi(vicina_n)["per_precisione"][M.RIF]["minibatch_con_la_nuova_piu_vicina"],
        {"loss": 2, "gradienti": 2})
    casi["distanza_loss_mediana_relativa_al_riferimento"] = (M.distanza_loss([1.01, 1.03], [1.0, 1.0]), 0.02 / 1.0)
    casi["proposta_storica"] = (M.proposta_diagnosi(M.STORICA, True, True).startswith("coda STORICA"), True)
    casi["proposta_nuova"] = (M.proposta_diagnosi(M.NUOVA, True, True).startswith("coda NUOVA"), True)
    casi["proposta_nessuna"] = (M.proposta_diagnosi("nessuna", True, True).startswith("coda NUOVA"), True)
    casi["proposta_riferimento_incoerente"] = (M.proposta_diagnosi(M.NUOVA, False, True).startswith("diagnosi non"), True)
    casi["proposta_non_finiti"] = (M.proposta_diagnosi(M.NUOVA, True, False).startswith("diagnosi non"), True)
    return {k: {"scelta": s, "attesa": a, "ok": (abs(s - a) < 1e-12 if isinstance(a, float) else s == a)}
            for k, (s, a) in casi.items()}


def cmd_verifica(args) -> int:
    nel_job("verifica")
    t0 = time.time()
    c: dict[str, bool] = {}
    res: dict = {"formato": FORMATO["verifica"], "job_id": os.environ.get("SLURM_JOB_ID"), "nodo": platform.node(),
                 "codice": provenance.code_identity(ROOT), "criterio": M.CRITERIO}
    base, info = EB.config_base()
    res["config"] = info
    c["config_di_C3_registrata"] = info["sha256"] == M.CONFIG_SHA256 and base["vision_precision"] == "fp32"
    ck = args.checkpoint
    vl = json.loads((ck / "vl_config.json").read_text(encoding="utf-8"))
    res["stato"] = {"cartella": str(ck), "sha256": {f: provenance.sha256_file(ck / f) for f in FILE_STATO},
                    "architettura": EB.architettura_vl(vl)}
    c["stato_del_passo_3500_registrato"] = (ck.as_posix().endswith(M.CHECKPOINT_STATO)
                                            and res["stato"]["sha256"] == M.STATO_SHA256
                                            and EB.architettura_vl(vl) == M.ARCHITETTURA)
    v63 = args.verifica_32263
    res["verifica_32263"] = {"cartella": str(v63), "sha256": {f: provenance.sha256_file(v63 / f)
                                                              for f in M.VERIFICA_32263_SHA256}}
    j63 = json.loads((v63 / "verifica.json").read_text(encoding="utf-8"))
    g63 = json.loads((v63 / "gruppi.json").read_text(encoding="utf-8"))
    c["verifica_32263_registrata_e_conforme"] = (res["verifica_32263"]["sha256"] == M.VERIFICA_32263_SHA256
                                                 and j63.get("esito") == "conforme"
                                                 and j63["stato"]["sha256"] == M.STATO_SHA256)
    res["run"] = {f: provenance.sha256_file(args.run / f) for f in ("passi.jsonl", "consumati.tsv")}
    c["passi_e_consumati_del_run_registrati"] = (res["run"]["passi.jsonl"] == M.PASSI_RUN_SHA256
                                                 and res["run"]["consumati.tsv"] == M.CONSUMATI_RUN_SHA256)
    passi = list(M.PASSI)
    mb = PM.minibatch_run(args.dati, args.run, base, passi)
    c["minibatch_uguali_a_consumati_e_passi"] = mb["ok"]
    c["minibatch_uguali_alla_verifica_32263"] = all(mb["lotti"][s] == g63["lotti"][str(s)] for s in passi)
    lung = {s: int(mb["passi"][s]["token_totali"]) // M.ESEMPI for s in passi}
    res["lunghezza_riempita_run"] = lung
    c["righe_entro_la_finestra"] = max(lung.values()) <= M.FINESTRA
    res["scenari_regola"] = scenari_regola()
    c["regola_nuova_uguale_al_collator_corrente"] = all(x["ok"] for x in res["scenari_regola"].values())
    res["scenari_letture"] = scenari_letture()
    c["letture_su_scenari_noti"] = all(x["ok"] for x in res["scenari_letture"].values())
    res["passi_registrati"] = {s: {k: mb["passi"][s][k] for k in ("loss", "norma_gradiente", "secondi",
                                                                  "token_con_label", "token_totali", "token_immagine")
                                   if k in mb["passi"][s]} for s in passi}
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    fl = args.out / "lotti.json"
    provenance.write_new_json(fl, {"formato": FORMATO["lotti"], "lotti": {str(s): mb["lotti"][s] for s in passi}})
    res["lotti"] = {"file": str(fl), "sha256": provenance.sha256_file(fl)}
    c["solo_addestramento_riservato_chiuso"] = True
    res["controlli"] = c
    res["esito"] = esito(c)
    res["durata_s"] = round(time.time() - t0, 1)
    provenance.write_new_json(args.out / "verifica.json", res)
    return EB.stampa_esito(c, res["esito"], args.out / "verifica.json")


# ---------------------------------------------------------------- strumenti del collaudo

def con_coda(batch: dict, lunghezze: list[int], coda: str) -> dict:
    """Lotto con le position_ids della coda indicata (un esempio per riga); gli altri tensori sono gli stessi oggetti."""
    import torch

    L = int(batch["input_ids"].shape[1])
    pos = torch.tensor([M.posizioni_riga([n], L, coda) for n in lunghezze], dtype=batch["position_ids"].dtype,
                       device=batch["position_ids"].device)
    return {**batch, "position_ids": pos}


def crea_registro(torch, decoder):
    """Registro dell'attenzione: le chiamate di torch.nn.functional.scaled_dot_product_attention durante il forward del
    decoder (maschera, is_causal, forme) e gli operatori aten dei kernel di attenzione per fase (forward del decoder,
    forward fuori dal decoder, backward). Il backward si segna con reg.fase = "backward"."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class Registro(TorchDispatchMode):
        def __init__(self, operatori: bool):
            super().__init__()
            self.operatori_attivi = operatori
            self.nel_decoder = False
            self.fase = "forward"
            self.chiamate: list[dict] = []
            self.operatori: dict[str, int] = {}
            self._orig = None
            self._hooks = []

        def _sdpa(self, *a, **kw):
            if self.nel_decoder:
                mask = kw.get("attn_mask", a[3] if len(a) > 3 else None)
                causal = kw.get("is_causal", a[5] if len(a) > 5 else False)
                q = a[0] if a else kw["query"]
                k = a[1] if len(a) > 1 else kw["key"]
                self.chiamate.append({
                    "maschera": None if mask is None else {"forma": list(mask.shape), "dtype": str(mask.dtype),
                                                           "byte": mask.numel() * mask.element_size(),
                                                           "ptr": int(mask.data_ptr())},
                    "is_causal": bool(causal), "q": list(q.shape), "k": list(k.shape), "dtype": str(q.dtype),
                    "gqa": bool(kw.get("enable_gqa", False))})
            return self._orig(*a, **kw)

        def __enter__(self):
            self._orig = torch.nn.functional.scaled_dot_product_attention
            torch.nn.functional.scaled_dot_product_attention = self._sdpa
            self._hooks = [decoder.register_forward_pre_hook(lambda m, a: setattr(self, "nel_decoder", True)),
                           decoder.register_forward_hook(lambda m, a, o: setattr(self, "nel_decoder", False))]
            if self.operatori_attivi:
                return super().__enter__()
            return self

        def __exit__(self, *exc):
            torch.nn.functional.scaled_dot_product_attention = self._orig
            for h in self._hooks:
                h.remove()
            self.nel_decoder = False
            if self.operatori_attivi:
                return super().__exit__(*exc)
            return False

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            nome = func.overloadpacket.__name__
            if any(p in nome for p in PATTERN_ATTENZIONE):
                regione = ("backward" if self.fase == "backward"
                           else "forward_decoder" if self.nel_decoder else "forward_fuori_dal_decoder")
                k = f"{regione}|{nome}"
                self.operatori[k] = self.operatori.get(k, 0) + 1
            return out

    return Registro


def crea_attenzione_f32(torch, decoder):
    """Riferimento della diagnosi (§27.2, M.RIFERIMENTO): dentro il forward del decoder ogni chiamata di
    scaled_dot_product_attention riceve q, k e v in float32 e gira col kernel MATH; l'uscita torna nel dtype di q.
    use_gqa_in_sdpa → True solo nel decoder: transformers non ripete K e V e la GQA si fa dentro il kernel, in float32,
    in entrambe le code. Fuori dal decoder (encoder) nulla cambia. Si entra dentro un eventuale Registro."""
    import transformers.integrations.sdpa_attention as TS
    from torch.nn.attention import SDPBackend, sdpa_kernel

    class AttenzioneF32:
        def __init__(self):
            self.nel_decoder = False
            self.chiamate: list[dict] = []
            self._orig = self._orig_gqa = None
            self._hooks = []

        def _sdpa(self, q, k, v, *a, **kw):
            if not self.nel_decoder:
                return self._orig(q, k, v, *a, **kw)
            self.chiamate.append({"dtype_ingresso": str(q.dtype), "teste_q_k": (q.shape[1], k.shape[1]),
                                  "enable_gqa": bool(kw.get("enable_gqa", False)),
                                  "tf32": bool(torch.backends.cuda.matmul.allow_tf32)})
            with sdpa_kernel([SDPBackend.MATH]):
                out = self._orig(q.float(), k.float(), v.float(), *a, **kw)
            return out.to(q.dtype)

        def _gqa(self, attention_mask, key):
            return True if self.nel_decoder else self._orig_gqa(attention_mask, key)

        def __enter__(self):
            self._orig = torch.nn.functional.scaled_dot_product_attention
            self._orig_gqa = TS.use_gqa_in_sdpa
            torch.nn.functional.scaled_dot_product_attention = self._sdpa
            TS.use_gqa_in_sdpa = self._gqa
            self._hooks = [decoder.register_forward_pre_hook(lambda m, a: setattr(self, "nel_decoder", True)),
                           decoder.register_forward_hook(lambda m, a, o: setattr(self, "nel_decoder", False))]
            return self

        def __exit__(self, *exc):
            torch.nn.functional.scaled_dot_product_attention = self._orig
            TS.use_gqa_in_sdpa = self._orig_gqa
            for h in self._hooks:
                h.remove()
            self.nel_decoder = False
            return False

    return AttenzioneF32


def riassunto_f32(chiamate: list[dict]) -> dict:
    return {"chiamate": len(chiamate), "dtype_ingresso": sorted({x["dtype_ingresso"] for x in chiamate}),
            "teste_q_k": sorted({tuple(x["teste_q_k"]) for x in chiamate}),
            "enable_gqa": sum(x["enable_gqa"] for x in chiamate), "tf32": sum(x["tf32"] for x in chiamate)}


def riassunto_chiamate(chiamate: list[dict]) -> dict:
    """Chiamate del decoder in un forward: quante, quante con maschera, maschere distinte e loro byte, is_causal."""
    con = [x for x in chiamate if x["maschera"] is not None]
    distinte = {x["maschera"]["ptr"]: x["maschera"] for x in con}
    return {"chiamate": len(chiamate), "con_maschera": len(con),
            "is_causal": sum(x["is_causal"] for x in chiamate),
            "maschere_distinte": len(distinte), "byte_maschere": sum(m["byte"] for m in distinte.values()),
            "forme_maschere": sorted({tuple(m["forma"]) for m in distinte.values()}),
            "dtype_maschere": sorted({m["dtype"] for m in distinte.values()}),
            "dtype_q": sorted({x["dtype"] for x in chiamate}),
            "enable_gqa": sum(x["gqa"] for x in chiamate),
            "teste_q_k": sorted({(x["q"][1], x["k"][1]) for x in chiamate})}


def tabella(res: dict) -> str:
    righe = ["# Coda del collator su H100: STORICA contro NUOVA (C3, passo 3.500, minibatch 3.500-3.507)", "",
             "| Precisione | STORICA ms/passo | NUOVA ms/passo | Guadagno ms | % | Variabilità ms | Distinguibile | "
             "Picco GiB S → N |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for p in M.PRECISIONI:
        t, lt, mem = res["tempi"][p], res["lettura_tempi"][p], res["memoria"][p]
        righe.append(f"| {p} | {1000 * t[M.STORICA]['mediana_s']:.1f} | {1000 * t[M.NUOVA]['mediana_s']:.1f} | "
                     f"{1000 * lt['guadagno_s']:+.1f} | {lt['guadagno_percentuale']:+.2f} | "
                     f"{1000 * lt['soglia_variabilita_s']:.1f} | {lt['distinguibile']} | "
                     f"{mem[M.STORICA] / M.GIB:.3f} → {mem[M.NUOVA] / M.GIB:.3f} |")
    righe += ["", "| Precisione | Coda | Maschere nel decoder (passo 3.500) | enable_gqa, teste q/k | "
                  "Operatori di attenzione |", "| --- | --- | --- | --- | --- |"]
    for p in M.PRECISIONI:
        for cd in M.CODE:
            e = res["esami"][p][cd]
            ops = "; ".join(f"{k} ×{v}" for k, v in e["operatori"].items() if not k.startswith("forward_fuori"))
            righe.append(f"| {p} | {cd} | {e['sdpa']['con_maschera']}/{e['sdpa']['chiamate']} con maschera, "
                         f"{e['sdpa']['maschere_distinte']} distinte | {e['sdpa']['enable_gqa']}, "
                         f"{e['sdpa']['teste_q_k']} | {ops} |")
    righe += ["", "| Controllo (MISTA) | Eseguito | Loss fra code (max relativa) | Gradienti dei proiettori fra code |",
              "| --- | --- | --- | --- |"]
    for nome_c, x in res.get("controlli_gqa", {}).items():
        if x.get("eseguito"):
            righe.append(f"| {nome_c} | sì | {x['lettura_loss']['massima_differenza_relativa']:.2e} | "
                         f"{x['gradienti_proiettori_fra_mediana_max']:.2e} |")
        else:
            righe.append(f"| {nome_c} | no: {x.get('errore', '')[:80]} | | |")
    ll = res["lettura_loss"]
    righe += ["", f"Loss fra code: massima differenza relativa {ll['massima_differenza_relativa']:.2e} "
                  f"(tolleranza {ll['tolleranza']:.0e}), equivalente: {ll['equivalente']}.", "",
              f"Proposta per la lettura registrata: {res['proposta']}."]
    return "\n".join(righe) + "\n"


# ---------------------------------------------------------------- preparazione comune (GPU)

def prepara(args, cmd: str, criterio: dict):  # noqa: C901 (un'unica allocazione)
    """Preparazione comune a collaudo e diagnosi: controlli d'ingresso, modello reale con lo stato del passo 3.500,
    ottimizzatori e schedule, torri dell'encoder, lotti delle due code e funzioni del passo. Restituisce un
    SimpleNamespace, oppure il codice d'uscita se un controllo d'ingresso fallisce (JSON già scritto)."""
    from types import SimpleNamespace

    import torch

    import pilota1_addestramento as trainer
    from limite_vl import modeling
    from limite_vl import pilota1_dati as D
    from limite_vl import train_utils

    nel_job(cmd)
    if DISPOSITIVO == "cuda" and not torch.cuda.is_available():
        sys.exit("serve una GPU")
    t0 = time.time()
    device = torch.device(DISPOSITIVO)
    cu = PM.Dispositivo(device)
    provenance.refuse_existing(args.out)
    args.out.mkdir(parents=True)
    nome_json = f"{cmd}.json"
    res: dict = {"formato": FORMATO[cmd], "job_id": os.environ.get("SLURM_JOB_ID"), "criterio": criterio}
    FES.identita(res)
    res["memoria_totale_gpu"] = cu.totale()
    c: dict[str, bool] = {}
    PARZIALE.update(res=res, controlli=c, out=args.out, t0=t0, nome=nome_json)

    def scrivi_e_esci() -> int:
        res["controlli"], res["esito"], res["durata_s"] = c, esito(c), round(time.time() - t0, 1)
        provenance.write_new_json(args.out / nome_json, res)
        return EB.stampa_esito(c, res["esito"], args.out / nome_json)

    ver = json.loads((args.verifica / "verifica.json").read_text(encoding="utf-8"))
    lj = json.loads((args.verifica / "lotti.json").read_text(encoding="utf-8"))
    c["verifica_conforme"] = (ver.get("esito") == "conforme"
                              and provenance.sha256_file(args.verifica / "lotti.json") == ver["lotti"]["sha256"])
    base, info = EB.config_base()
    c["config_di_C3_registrata"] = info["sha256"] == M.CONFIG_SHA256 and base["vision_precision"] == "fp32"
    ck = args.checkpoint
    sha = {f: provenance.sha256_file(ck / f) for f in FILE_STATO}
    res["stato"] = {"cartella": str(ck), "sha256": sha}
    c["stato_del_passo_3500_registrato"] = sha == M.STATO_SHA256 == ver["stato"]["sha256"]
    passi = list(M.PASSI)
    mb = PM.minibatch_run(args.dati, args.run, base, passi)
    c["minibatch_uguali_alla_verifica"] = mb["ok"] and all(mb["lotti"][s] == lj["lotti"][str(s)] for s in passi)
    if not all(c.values()):
        return scrivi_e_esci()
    by_name = {s["scena"]: s for s in mb["scene"]}
    servono = [by_name[n] for s in passi for n in mb["lotti"][s]]
    pngs = D.carica_png(args.dati / "png/addestramento.tar", servono)
    model, processor, minfo = trainer.modello_reale(base, device, adapter=ck)
    res["modello"] = minfo
    res["attenzione_decoder"] = model.language_model.config._attn_implementation
    c["decoder_con_sdpa_come_nei_run"] = res["attenzione_decoder"] == "sdpa"
    n_layer = int(model.language_model.config.num_hidden_layers)
    model.set_trainable("f1")
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    nomi = [n for n, _ in trainable]
    params = [p for _, p in trainable]
    c["addestrabili_come_il_trainer"] = set(nomi) == model.adapter_parameter_names()
    opt, sched, _ = trainer.costruisci_ottimizzatore(base, trainable, M.PASSI_TOTALI_RUN, device)
    stato = torch.load(ck / "stato.pt", map_location=device, weights_only=True)
    opt.load_state_dict(stato["ottimizzatore"])
    sched.load_state_dict(stato["schedule"])
    c["stato_al_passo_3500"] = int(stato["passo"]) == M.PASSO_STATO
    del stato
    model.train()
    model.vision.eval()
    torri = {M.RIF: model.vision,
             M.MISTA: modeling.load_vision_tower(minfo["snapshot_encoder"], torch.bfloat16).to(device)}
    for t in torri.values():
        t.requires_grad_(False)
        t.eval()
    theta0 = [p.detach().clone() for p in params]
    opt0 = copy.deepcopy(opt.state_dict())
    sched0 = copy.deepcopy(sched.state_dict())
    lr0 = trainer.lr_per_tensore(opt, trainable)
    decoder = model.language_model.model
    Registro = crea_registro(torch, decoder)

    def ripristina() -> None:
        with torch.no_grad():
            for p, t in zip(params, theta0):
                p.copy_(t)
        opt.load_state_dict(copy.deepcopy(opt0))
        sched.load_state_dict(copy.deepcopy(sched0))
        opt.zero_grad(set_to_none=True)

    def usa(prec: str) -> None:
        if model.vision is not torri[prec]:
            model.vision = torri[prec]
        model.config.vision_precision = M.VISION_PRECISION[prec]
        model.set_projector_matmul(M.PRODOTTI_PROIETTORI[prec])

    def passo(b: dict, reg=None, cattura: bool = False):
        """Passo completo del trainer: zero_grad, forward, chunked_ce, backward, clip, ottimizzatori e schedule."""
        opt.zero_grad(set_to_none=True)
        torch.manual_seed(M.SEME_PASSO)
        if reg is not None:
            reg.fase = "forward"
        out = model(**{k: v for k, v in b.items() if k != "labels"})
        loss = train_utils.chunked_ce(model.language_model, out.hidden_states, b["labels"])
        if reg is not None:
            reg.fase = "backward"
        loss.backward()
        g = [p.grad.detach().clone() for p in params] if cattura else None
        norma = torch.nn.utils.clip_grad_norm_(params, base["grad_clip"])
        opt.step()
        sched.step()
        return float(loss.detach()), float(norma), g

    def ripetizione(b: dict, reg=None) -> dict:
        loss, norma, g = passo(b, reg, cattura=True)
        delta = [(p.detach() - t) for p, t in zip(params, theta0)]
        return {"loss": loss, "norma": norma, "g": g, "delta": delta,
                "finiti": math.isfinite(loss) and bool(all(bool(torch.isfinite(x).all()) for x in g))}

    # ---- lotti: NUOVA dalla collate del trainer, STORICA con le sole posizioni della coda cambiate
    esempi = {s: [D.esempio(processor, pngs[n], by_name[n]["domanda"], by_name[n]["risposta"], base["contratto"])
                  for n in mb["lotti"][s]] for s in passi}
    lotti, lung = {}, {}
    ok_pos = ok_reali = True
    for s in passi:
        b = {k: v.to(device) for k, v in trainer.collate(esempi[s]).items() if torch.is_tensor(v)}
        lung[s] = [len(e) for e in esempi[s]]
        lotti[s] = {cd: con_coda(b, lung[s], cd) for cd in M.CODE}
        ok_pos = ok_pos and torch.equal(b["position_ids"], lotti[s][M.NUOVA]["position_ids"])
        ps, pn = lotti[s][M.STORICA]["position_ids"], lotti[s][M.NUOVA]["position_ids"]
        ok_reali = ok_reali and all(torch.equal(ps[r, :n], pn[r, :n]) for r, n in enumerate(lung[s]))
        ok_reali = ok_reali and all(lotti[s][M.STORICA][k] is lotti[s][M.NUOVA][k] for k in b if k != "position_ids")
    res["lotti"] = {s: {"token_totali": int(lotti[s][M.NUOVA]["input_ids"].numel()),
                        "token_con_label": int((lotti[s][M.NUOVA]["labels"] != -100).sum()),
                        "token_immagine": int((lotti[s][M.NUOVA]["input_ids"] == modeling.IMAGE_PAD_ID).sum()),
                        "lunghezze": lung[s], "righe_con_coda": sum(n < max(lung[s]) for n in lung[s]),
                        "token_di_coda": sum(max(lung[s]) - n for n in lung[s]),
                        "maschere_attese": {cd: M.maschere_attese(lung[s], cd) for cd in M.CODE}} for s in passi}
    c["lotti_uguali_al_run"] = all(res["lotti"][s][k] == mb["passi"][s][k] for s in passi
                                   for k in ("token_totali", "token_con_label", "token_immagine"))
    c["coda_nuova_uguale_alla_collate_del_trainer"] = ok_pos
    c["code_diverse_solo_nelle_posizioni_della_coda"] = ok_reali
    if not all(c.values()):
        return scrivi_e_esci()
    return SimpleNamespace(
        torch=torch, trainer=trainer, res=res, c=c, cu=cu, passi=passi, mb=mb, model=model, n_layer=n_layer,
        trainable=trainable, nomi=nomi, opt=opt, lr0=lr0, decoder=decoder, Registro=Registro, lotti=lotti,
        ripristina=ripristina, usa=usa, passo=passo, ripetizione=ripetizione, scrivi_e_esci=scrivi_e_esci)


def riproduzione_run(x, numeri_rif: dict, nome_storica: str) -> dict:
    """Loss e norma del passo 3.500 in RIF con la coda STORICA (prima ripetizione) contro passi.jsonl del run."""
    rec = x.mb["passi"][M.PASSO_RIPRODUZIONE]
    l0 = numeri_rif["loss"][nome_storica][0]
    n0 = numeri_rif["norma_prima_del_clip"][nome_storica][0]
    return {"loss_run": rec["loss"], "norma_run": rec["norma_gradiente"], "loss": l0, "norma": n0,
            "loss_relativa": abs(l0 - rec["loss"]) / abs(rec["loss"]),
            "norma_relativa": abs(n0 - rec["norma_gradiente"]) / abs(rec["norma_gradiente"])}


# ---------------------------------------------------------------- collaudo (GPU)

def cmd_collaudo(args) -> int:  # noqa: C901 (un'unica allocazione, tutte le misure in ordine)
    x = prepara(args, "collaudo", M.CRITERIO)
    if isinstance(x, int):
        return x
    torch, trainer, res, c, cu, passi, mb = x.torch, x.trainer, x.res, x.c, x.cu, x.passi, x.mb
    n_layer, trainable, nomi, opt, lr0 = x.n_layer, x.trainable, x.nomi, x.opt, x.lr0
    Registro, lotti, ripristina, usa, passo, ripetizione = (x.Registro, x.lotti, x.ripristina, x.usa, x.passo,
                                                            x.ripetizione)
    scrivi_e_esci = x.scrivi_e_esci

    # ======================================================== 1. esame di maschere e kernel (passo 3.500)
    esami: dict = {}
    for prec in M.PRECISIONI:
        usa(prec)
        esami[prec] = {}
        for cd in M.CODE:
            ripristina()
            with Registro(operatori=True) as reg:
                loss, norma, _ = passo(lotti[M.PASSO_ESAME][cd], reg)
            esami[prec][cd] = {"sdpa": riassunto_chiamate(reg.chiamate), "operatori": dict(sorted(reg.operatori.items())),
                               "loss": loss, "norma": norma}
            print(f"esame {prec} {cd}: {esami[prec][cd]['sdpa']['con_maschera']}/{esami[prec][cd]['sdpa']['chiamate']} "
                  f"chiamate con maschera; operatori {esami[prec][cd]['operatori']}", flush=True)
    res["esami"] = esami
    attese_esame = res["lotti"][M.PASSO_ESAME]["maschere_attese"]
    c["esame_chiamate_del_decoder_una_per_layer"] = all(
        esami[p][cd]["sdpa"]["chiamate"] == n_layer for p in M.PRECISIONI for cd in M.CODE)
    c["esame_maschere_come_attese"] = all(
        (esami[p][cd]["sdpa"]["con_maschera"] == n_layer) == attese_esame[cd]
        and (esami[p][cd]["sdpa"]["con_maschera"] in (0, n_layer)) for p in M.PRECISIONI for cd in M.CODE)
    c["esame_nuova_causale_implicita"] = all(esami[p][M.NUOVA]["sdpa"]["is_causal"] == n_layer for p in M.PRECISIONI)

    # ======================================================== 2. confronto numerico fra le code
    numeri: dict = {p: {} for p in M.PRECISIONI}
    maschere: dict = {p: {} for p in M.PRECISIONI}
    finiti = True
    for prec in M.PRECISIONI:
        usa(prec)
        for s in passi:
            rip = {cd: [] for cd in M.CODE}
            for r_i in range(M.RIPETIZIONI):
                for cd in FES.ruota(M.CODE, r_i):
                    ripristina()
                    if r_i == 0:
                        with Registro(operatori=False) as reg:
                            rip[cd].append(ripetizione(lotti[s][cd], reg))
                        maschere[prec][s] = maschere[prec].get(s, {}) | {cd: riassunto_chiamate(reg.chiamate)}
                    else:
                        rip[cd].append(ripetizione(lotti[s][cd]))
            finiti = finiti and all(x["finiti"] for v in rip.values() for x in v)
            numeri[prec][s] = PM.confronto_rip(rip, M.CODE, nomi)
            numeri[prec][s]["finiti"] = {cd: [x["finiti"] for x in rip[cd]] for cd in M.CODE}
            del rip
            cu.svuota()
            q = numeri[prec][s]
            agg = q["aggiornamento"]["proiettori"]
            print(f"{prec} passo {s}: loss STORICA {q['loss'][M.STORICA][0]:.6f} NUOVA {q['loss'][M.NUOVA][0]:.6f}; "
                  f"aggiornamento dei proiettori fra code {agg['fra_mediana']:.4f} (rumore "
                  f"{max(agg['entro_STORICA_max'], agg['entro_NUOVA_max']):.4f})", flush=True)
    usa(M.RIF)
    ripristina()
    c["lr_invariati_dopo_il_ripristino"] = trainer.lr_per_tensore(opt, trainable) == lr0
    res["numeri"] = {p: {str(s): v for s, v in d.items()} for p, d in numeri.items()}
    res["maschere"] = {p: {str(s): v for s, v in d.items()} for p, d in maschere.items()}
    c["maschere_come_attese_in_ogni_minibatch"] = all(
        (maschere[p][s][cd]["con_maschera"] == n_layer) == res["lotti"][s]["maschere_attese"][cd]
        and maschere[p][s][cd]["con_maschera"] in (0, n_layer) and maschere[p][s][cd]["chiamate"] == n_layer
        for p in M.PRECISIONI for s in passi for cd in M.CODE)
    c["loss_e_gradienti_finiti"] = finiti
    rec = mb["passi"][M.PASSO_RIPRODUZIONE]
    rip_run = {}
    for cd in M.CODE:
        l0 = numeri[M.RIF][M.PASSO_RIPRODUZIONE]["loss"][cd][0]
        n0 = numeri[M.RIF][M.PASSO_RIPRODUZIONE]["norma_prima_del_clip"][cd][0]
        rip_run[cd] = {"loss": l0, "norma": n0, "loss_relativa": abs(l0 - rec["loss"]) / abs(rec["loss"]),
                       "norma_relativa": abs(n0 - rec["norma_gradiente"]) / abs(rec["norma_gradiente"])}
    res["riproduzione_passo_3500"] = {"loss_run": rec["loss"], "norma_run": rec["norma_gradiente"], **rip_run}
    c["riproduzione_del_passo_3500_con_la_coda_storica"] = (
        rip_run[M.STORICA]["loss_relativa"] <= M.TOLLERANZE["riproduzione_loss_relativa"]
        and rip_run[M.STORICA]["norma_relativa"] <= M.TOLLERANZE["riproduzione_norma_gradiente_relativa"])
    res["lettura_loss"] = M.lettura_loss({p: {s: numeri[p][s]["loss"] for s in passi} for p in M.PRECISIONI})
    sintesi = {}
    for p in M.PRECISIONI:
        sintesi[p] = {}
        for g in ("principale", "8", "16", "delimitatori", "proiettori"):
            for dest in ("gradienti", "aggiornamento"):
                xs = [numeri[p][s][dest][g] for s in passi if g in numeri[p][s][dest]]
                if xs:
                    sintesi[p][f"{dest}_{g}"] = {
                        "fra_mediana_max": max(x["fra_mediana"] for x in xs),
                        "rumore_max": max(max(x["entro_STORICA_max"], x["entro_NUOVA_max"]) for x in xs),
                        "rapporto_fra_entro_max": max((x["rapporto_fra_entro"] for x in xs
                                                       if x["rapporto_fra_entro"] is not None), default=None)}
    res["sintesi_numeri"] = sintesi

    # ======================================================== 3. controlli con la stessa GQA (MISTA)
    import contextlib

    import transformers.integrations.sdpa_attention as TS
    from torch.nn.attention import SDPBackend, sdpa_kernel

    usa(M.MISTA)
    controlli: dict = {}
    for nome_c, backend_nome in M.CONTROLLI.items():
        controllo: dict = {"backend": backend_nome or "default", "gqa": "repeat_kv in entrambe le code"}
        orig_gqa = TS.use_gqa_in_sdpa
        TS.use_gqa_in_sdpa = lambda *a, **k: False  # come transformers con una maschera: K e V ripetuti
        try:
            backend = getattr(SDPBackend, backend_nome) if backend_nome else None
            perdite, chiamate = {}, {}
            for s in passi:
                rip = {cd: [] for cd in M.CODE}
                for r_i in range(M.RIPETIZIONI_CONTROLLO):
                    for cd in FES.ruota(M.CODE, r_i):
                        ripristina()
                        with (sdpa_kernel([backend]) if backend is not None else contextlib.nullcontext()):
                            if s == M.PASSO_ESAME and r_i == 0:
                                with Registro(operatori=True) as reg:
                                    rip[cd].append(ripetizione(lotti[s][cd], reg))
                                chiamate[cd] = {"sdpa": riassunto_chiamate(reg.chiamate),
                                                "operatori": dict(sorted(reg.operatori.items()))}
                            else:
                                rip[cd].append(ripetizione(lotti[s][cd]))
                perdite[s] = PM.confronto_rip(rip, M.CODE, nomi)
                del rip
                cu.svuota()
            controllo["eseguito"] = True
            controllo["esame_passo_3500"] = chiamate
            controllo["gqa_uguale_nelle_due_code"] = all(chiamate[cd]["sdpa"]["enable_gqa"] == 0 for cd in M.CODE)
            controllo["numeri"] = {str(s): v for s, v in perdite.items()}
            controllo["lettura_loss"] = M.lettura_loss({M.MISTA: {s: perdite[s]["loss"] for s in passi}})
            controllo["gradienti_proiettori_fra_mediana_max"] = max(
                perdite[s]["gradienti"]["proiettori"]["fra_mediana"] for s in passi)
            controllo["aggiornamento_proiettori_fra_mediana_max"] = max(
                perdite[s]["aggiornamento"]["proiettori"]["fra_mediana"] for s in passi)
            print(f"controllo {nome_c}: loss fra code {controllo['lettura_loss']['massima_differenza_relativa']:.2e}, "
                  f"gradienti dei proiettori {controllo['gradienti_proiettori_fra_mediana_max']:.2e}", flush=True)
        except (RuntimeError, AttributeError) as e:  # backend non disponibile: si registra e il collaudo continua
            controllo.update(eseguito=False, errore=f"{type(e).__name__}: {e}"[:2000])
            print(f"controllo {nome_c} non eseguibile: {controllo['errore'][:300]}", flush=True)
            cu.svuota()
        finally:
            TS.use_gqa_in_sdpa = orig_gqa
        ripristina()
        controlli[nome_c] = controllo
    res["controlli_gqa"] = controlli

    # ======================================================== 4. tempi di passi completi
    tempi, memoria, righe = {}, {}, []
    with open(args.out / "passi-tempi.jsonl", "x", encoding="utf-8") as fh:
        for prec in M.PRECISIONI:
            usa(prec)
            for cd in M.CODE:
                for s in passi[: M.TEMPI["riscaldamento"]]:
                    ripristina()
                    passo(lotti[s][cd])
            cu.sync()
            for g in range(M.TEMPI["giri"]):
                for i, s in enumerate(passi):
                    for cd in FES.ruota(M.CODE, g + i):
                        ripristina()
                        cu.sync()
                        cu.reset()
                        ta = time.perf_counter()
                        passo(lotti[s][cd])
                        cu.sync()
                        tb = time.perf_counter()
                        row = {"precisione": prec, "giro": g, "passo": s, "coda": cd, "secondi": tb - ta,
                               "picco_allocata": cu.picco(), "picco_riservata": cu.picco_riservata()}
                        righe.append(row)
                        fh.write(json.dumps(row) + "\n")
                print(f"tempi {prec}: giro {g + 1}/{M.TEMPI['giri']} concluso", flush=True)
            tempi[prec], memoria[prec] = {}, {}
            for cd in M.CODE:
                rs = [r for r in righe if r["precisione"] == prec and r["coda"] == cd]
                per_giro = [statistics.fmean(r["secondi"] for r in rs if r["giro"] == g) for g in range(M.TEMPI["giri"])]
                tempi[prec][cd] = {"per_giro_s": per_giro, "mediana_s": statistics.median(per_giro),
                                   "ampiezza_s": max(per_giro) - min(per_giro),
                                   "per_passo_mediana_s": {s: statistics.median(r["secondi"] for r in rs
                                                                                if r["passo"] == s) for s in passi}}
                memoria[prec][cd] = max(r["picco_allocata"] for r in rs)
    ripristina()
    res["tempi"], res["memoria"] = tempi, memoria
    c["tempi_completi"] = len(righe) == len(M.PRECISIONI) * M.TEMPI["giri"] * len(passi) * len(M.CODE)
    res["lettura_tempi"] = {p: M.lettura_tempi(tempi[p], memoria[p]) for p in M.PRECISIONI}
    for p in M.PRECISIONI:
        lt = res["lettura_tempi"][p]
        print(f"tempi {p}: STORICA {1000 * tempi[p][M.STORICA]['mediana_s']:.1f} ms, NUOVA "
              f"{1000 * tempi[p][M.NUOVA]['mediana_s']:.1f} ms per passo ({lt['guadagno_percentuale']:+.2f}%, "
              f"distinguibile {lt['distinguibile']})", flush=True)
    res["proposta"] = M.proposta(res["lettura_loss"]["equivalente"], finiti)
    (args.out / "TABELLA.md").write_text(tabella(res), encoding="utf-8")
    return scrivi_e_esci()


# ---------------------------------------------------------------- diagnosi (GPU, §27.2)

KERNEL_FUSI = ("flash", "efficient", "cudnn")


def tabella_diagnosi(res: dict) -> str:
    righe = ["# Diagnosi della coda: strade cuDNN contro l'attenzione del decoder in float32 (C3, passo 3.500)", "",
             "| Precisione | Loss STORICA | Loss NUOVA | Gradienti STORICA | Gradienti NUOVA | NUOVA più vicina (loss, "
             "gradienti) | Verdetto |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for p in M.PRECISIONI:
        x = res["lettura"]["per_precisione"][p]
        md, n = x["mediane"], x["minibatch_con_la_nuova_piu_vicina"]
        righe.append(f"| {p} | {md['loss'][M.STORICA]:.2e} | {md['loss'][M.NUOVA]:.2e} | "
                     f"{md['gradienti'][M.STORICA]:.2e} | {md['gradienti'][M.NUOVA]:.2e} | "
                     f"{n['loss']}/{x['minibatch']}, {n['gradienti']}/{x['minibatch']} | {x['verdetto']} |")
    n_mb = res["lettura"]["per_precisione"][M.PRECISIONI[0]]["minibatch"]
    righe += ["", f"Mediane sui {n_mb} minibatch delle distanze dal riferimento float32 della stessa coda (loss "
                  "relativa; gradienti dei proiettori, norma relativa).", ""]
    s = res["sintesi"]
    righe += [f"- Riferimento fra le code: differenza relativa massima della loss {s['riferimento_fra_le_code_max']:.2e} "
              f"(tolleranza {M.TOLLERANZA_RIFERIMENTO:.0e}); gradienti {s['riferimento_gradienti_fra_le_code_max']:.2e}.",
              f"- Rumore dei gradienti fra ripetizioni: massimo {s['rumore_gradienti_max']:.2e}.",
              f"- Loss uguali al collaudo 32325: {s['uguali_al_32325']['uguali']}/{s['uguali_al_32325']['totale']}."]
    e = res["contesto_eff"]
    if e.get("eseguito"):
        righe.append(f"- Kernel efficient (coda STORICA) contro il riferimento, mediane: loss "
                     + ", ".join(f"{p} {e['mediane'][p]['loss']:.2e}" for p in M.PRECISIONI) + "; gradienti "
                     + ", ".join(f"{p} {e['mediane'][p]['gradienti']:.2e}" for p in M.PRECISIONI) + ".")
    else:
        righe.append(f"- Kernel efficient non eseguito: {e.get('errore', '')[:120]}")
    righe += ["", f"Verdetto: {res['lettura']['verdetto']}. Proposta per la lettura registrata: {res['proposta']}."]
    return "\n".join(righe) + "\n"


def cmd_diagnosi(args) -> int:  # noqa: C901 (un'unica allocazione, tutte le misure in ordine)
    import contextlib

    x = prepara(args, "diagnosi", M.CRITERIO_DIAGNOSI)
    if isinstance(x, int):
        return x
    torch, res, c, passi = x.torch, x.res, x.c, x.passi
    from torch.nn.attention import SDPBackend, sdpa_kernel

    coll_json = args.collaudo / "collaudo.json"
    c["collaudo_32325_registrato"] = provenance.sha256_file(coll_json) == M.COLLAUDO_SHA256
    if not c["collaudo_32325_registrato"]:
        return x.scrivi_e_esci()
    coll = json.loads(coll_json.read_text(encoding="utf-8"))
    AttenzioneF32 = crea_attenzione_f32(torch, x.decoder)

    def contesto(attenzione: str):
        if attenzione == M.F32:
            return AttenzioneF32()
        if attenzione == M.DEFAULT:
            return contextlib.nullcontext()
        return sdpa_kernel([getattr(SDPBackend, attenzione)])

    strade = tuple(M.STRADE)
    nome_e, coda_e, kern_e = M.STRADA_EFF
    esami: dict = {p: {} for p in M.PRECISIONI}
    numeri: dict = {p: {} for p in M.PRECISIONI}
    distanze: dict = {p: {} for p in M.PRECISIONI}
    eff: dict = {"eseguito": True, "distanze": {p: {} for p in M.PRECISIONI}}
    finiti = True
    uguali = totale = 0
    for prec in M.PRECISIONI:
        x.usa(prec)
        for s in passi:
            rip: dict = {k: [] for k in strade}
            for r_i in range(M.RIPETIZIONI_DIAGNOSI):
                for nome in FES.ruota(strade, r_i):
                    coda, att = M.STRADE[nome]
                    x.ripristina()
                    esame = s == M.PASSO_ESAME and r_i == 0
                    with (x.Registro(operatori=True) if esame else contextlib.nullcontext()) as reg:
                        with contesto(att) as f32:
                            rip[nome].append(x.ripetizione(x.lotti[s][coda], reg))
                    if esame:
                        esami[prec][nome] = {"sdpa": riassunto_chiamate(reg.chiamate),
                                             "operatori": dict(sorted(reg.operatori.items())),
                                             "f32": riassunto_f32(f32.chiamate) if att == M.F32 else None}
            finiti = finiti and all(r["finiti"] for v in rip.values() for r in v)
            verso = {cd: PM.confronto_rip(rip, (M.RIFERIMENTO_DI[cd], cd), x.nomi) for cd in M.CODE}
            numeri[prec][s] = {
                "verso_il_riferimento": verso,
                "riferimento_fra_le_code": PM.confronto_rip(rip, ("STORICA_F32", "NUOVA_F32"), x.nomi),
                "fra_le_code": PM.confronto_rip(rip, ("STORICA", "NUOVA"), x.nomi),
                "finiti": {k: [r["finiti"] for r in v] for k, v in rip.items()}}
            distanze[prec][s] = {
                "loss": {cd: M.distanza_loss([r["loss"] for r in rip[cd]],
                                             [r["loss"] for r in rip[M.RIFERIMENTO_DI[cd]]]) for cd in M.CODE},
                "gradienti": {cd: verso[cd]["gradienti"][M.GRUPPO_GRADIENTI]["fra_mediana"] for cd in M.CODE}}
            for cd in M.CODE:
                totale += 1
                uguali += rip[cd][0]["loss"] == coll["numeri"][prec][str(s)]["loss"][cd][0]
            if eff["eseguito"]:
                rip[nome_e] = []
                try:
                    for _ in range(M.RIPETIZIONI_EFF):
                        x.ripristina()
                        with contesto(kern_e):
                            rip[nome_e].append(x.ripetizione(x.lotti[s][coda_e]))
                    q = PM.confronto_rip(rip, ("STORICA_F32", nome_e), x.nomi)
                    numeri[prec][s]["contesto_eff"] = q
                    eff["distanze"][prec][s] = {
                        "loss": M.distanza_loss([r["loss"] for r in rip[nome_e]], [r["loss"] for r in rip["STORICA_F32"]]),
                        "gradienti": q["gradienti"][M.GRUPPO_GRADIENTI]["fra_mediana"]}
                except (RuntimeError, AttributeError) as e:  # backend non disponibile: si registra e si continua
                    eff.update(eseguito=False, errore=f"{type(e).__name__}: {e}"[:2000])
                    print(f"kernel efficient non eseguibile: {eff['errore'][:300]}", flush=True)
            del rip
            x.cu.svuota()
            d = distanze[prec][s]
            print(f"{prec} passo {s}: distanza dal riferimento, loss STORICA {d['loss'][M.STORICA]:.2e} NUOVA "
                  f"{d['loss'][M.NUOVA]:.2e}; gradienti STORICA {d['gradienti'][M.STORICA]:.2e} NUOVA "
                  f"{d['gradienti'][M.NUOVA]:.2e}", flush=True)
    x.usa(M.RIF)
    x.ripristina()
    c["lr_invariati_dopo_il_ripristino"] = x.trainer.lr_per_tensore(x.opt, x.trainable) == x.lr0
    res["esami"] = esami
    res["numeri"] = {p: {str(s): v for s, v in d.items()} for p, d in numeri.items()}
    res["distanze"] = {p: {str(s): v for s, v in d.items()} for p, d in distanze.items()}

    # ---- controlli tecnici
    n = x.n_layer
    dec = lambda ops: {k: v for k, v in ops.items() if not k.startswith("forward_fuori")}  # noqa: E731
    fuori = lambda ops: {k: v for k, v in ops.items() if k.startswith("forward_fuori")}  # noqa: E731
    c["esame_kernel_del_decoder_come_nel_collaudo"] = all(
        dec(esami[p][cd]["operatori"]) == dec(coll["esami"][p][cd]["operatori"]) for p in M.PRECISIONI for cd in M.CODE)
    c["esame_maschere_come_nel_collaudo"] = all(
        esami[p][M.STORICA]["sdpa"]["con_maschera"] == n and esami[p][M.NUOVA]["sdpa"]["con_maschera"] == 0
        and esami[p][M.NUOVA]["sdpa"]["is_causal"] == n for p in M.PRECISIONI)
    c["esame_riferimento_in_float32_col_kernel_math"] = all(
        esami[p][k]["f32"]["chiamate"] == n and esami[p][k]["f32"]["tf32"] == 0
        and esami[p][k]["sdpa"]["chiamate"] == n and esami[p][k]["sdpa"]["dtype_q"] == ["torch.float32"]
        and esami[p][k]["sdpa"]["enable_gqa"] == n
        and all(q_ > k_ for q_, k_ in esami[p][k]["sdpa"]["teste_q_k"])
        and not any(f in op for op in dec(esami[p][k]["operatori"]) for f in KERNEL_FUSI)
        for p in M.PRECISIONI for k in M.RIFERIMENTO_DI.values())
    c["esame_encoder_invariato_nel_riferimento"] = all(
        fuori(esami[p][k]["operatori"]) == fuori(esami[p][M.STORICA]["operatori"])
        for p in M.PRECISIONI for k in M.RIFERIMENTO_DI.values())
    rif_fra = [M.distanza_loss(numeri[p][s]["riferimento_fra_le_code"]["loss"]["NUOVA_F32"],
                               numeri[p][s]["riferimento_fra_le_code"]["loss"]["STORICA_F32"])
               for p in M.PRECISIONI for s in passi]
    c["riferimento_coerente_fra_le_code"] = max(rif_fra) <= M.TOLLERANZA_RIFERIMENTO
    c["loss_e_gradienti_finiti"] = finiti
    res["riproduzione_passo_3500"] = riproduzione_run(x, numeri[M.RIF][M.PASSO_RIPRODUZIONE]["fra_le_code"], M.STORICA)
    c["riproduzione_del_passo_3500_con_la_coda_storica"] = (
        res["riproduzione_passo_3500"]["loss_relativa"] <= M.TOLLERANZE["riproduzione_loss_relativa"]
        and res["riproduzione_passo_3500"]["norma_relativa"] <= M.TOLLERANZE["riproduzione_norma_gradiente_relativa"])

    # ---- lettura registrata e descrittivi
    g = M.GRUPPO_GRADIENTI
    res["sintesi"] = {
        "riferimento_fra_le_code_max": max(rif_fra),
        "riferimento_gradienti_fra_le_code_max": max(numeri[p][s]["riferimento_fra_le_code"]["gradienti"][g]
                                                     ["fra_mediana"] for p in M.PRECISIONI for s in passi),
        "rumore_gradienti_max": max(max(v[k_] for k_ in v if k_.startswith("entro_"))
                                    for p in M.PRECISIONI for s in passi
                                    for v in (numeri[p][s]["verso_il_riferimento"][cd]["gradienti"][g]
                                              for cd in M.CODE)),
        "fra_le_code_loss": {p: [M.distanza_loss(numeri[p][s]["fra_le_code"]["loss"][M.NUOVA],
                                                 numeri[p][s]["fra_le_code"]["loss"][M.STORICA]) for s in passi]
                             for p in M.PRECISIONI},
        "uguali_al_32325": {"uguali": int(uguali), "totale": totale}}
    if eff["eseguito"]:
        eff["mediane"] = {p: {m: M.mediana([v[m] for v in eff["distanze"][p].values()]) for m in ("loss", "gradienti")}
                          for p in M.PRECISIONI}
    eff["distanze"] = {p: {str(s): v for s, v in d.items()} for p, d in eff["distanze"].items()}
    res["contesto_eff"] = eff
    res["lettura"] = M.lettura_diagnosi(distanze)
    res["proposta"] = M.proposta_diagnosi(res["lettura"]["verdetto"], c["riferimento_coerente_fra_le_code"], finiti)
    for p in M.PRECISIONI:
        lp = res["lettura"]["per_precisione"][p]
        print(f"lettura {p}: mediane loss {lp['mediane']['loss']}, gradienti {lp['mediane']['gradienti']}; "
              f"verdetto {lp['verdetto']}", flush=True)
    print(f"verdetto: {res['lettura']['verdetto']}; proposta: {res['proposta']}", flush=True)
    (args.out / "TABELLA.md").write_text(tabella_diagnosi(res), encoding="utf-8")
    return x.scrivi_e_esci()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verifica")
    v.add_argument("--checkpoint", type=Path, required=True)
    v.add_argument("--verifica-32263", type=Path, required=True)
    v.add_argument("--dati", type=Path, required=True)
    v.add_argument("--run", type=Path, required=True)
    v.add_argument("--out", type=Path, required=True)
    k = sub.add_parser("collaudo")
    k.add_argument("--verifica", type=Path, required=True)
    k.add_argument("--checkpoint", type=Path, required=True)
    k.add_argument("--dati", type=Path, required=True)
    k.add_argument("--run", type=Path, required=True)
    k.add_argument("--out", type=Path, required=True)
    d = sub.add_parser("diagnosi")
    d.add_argument("--verifica", type=Path, required=True)
    d.add_argument("--checkpoint", type=Path, required=True)
    d.add_argument("--dati", type=Path, required=True)
    d.add_argument("--run", type=Path, required=True)
    d.add_argument("--collaudo", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "verifica":
        return cmd_verifica(args)
    try:
        return cmd_collaudo(args) if args.cmd == "collaudo" else cmd_diagnosi(args)
    except BaseException as e:  # risultati parziali per la diagnosi, poi l'eccezione originale
        if PARZIALE.get("out") is not None and not (PARZIALE["out"] / PARZIALE["nome"]).exists():
            res = PARZIALE["res"]
            res.update(controlli=PARZIALE["controlli"], esito="non conforme", interrotto=f"{type(e).__name__}: {e}"[:2000],
                       durata_s=round(time.time() - PARZIALE["t0"], 1))
            provenance.write_new_json(PARZIALE["out"] / PARZIALE["nome"], res)
        raise


if __name__ == "__main__":
    sys.exit(main())
