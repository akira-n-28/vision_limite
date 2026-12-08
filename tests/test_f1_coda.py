#!/usr/bin/env python3
"""Test della coda di padding su H100 (docs/SCHEDA_PILOTA_1.md §27): protocollo registrato (limite_vl.f1_coda), regola
delle code contro il PackedCollator corrente, letture su scenari noti, registro dell'attenzione su un C3 piccolo (maschere
dense con la coda STORICA, causale implicita con la NUOVA, stessa loss), riferimento float32 della diagnosi (§27.2) e
collaudo e diagnosi finti (cmd_collaudo e cmd_diagnosi per intero su CPU).

Importa torch e transformers: in un job CPU o sul portatile."""
from __future__ import annotations

import contextlib
import copy
import json
import os
import random
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import f1_coda as FC  # noqa: E402
import f1_precisione_mista as PM  # noqa: E402
import pilota1_addestramento as trainer  # noqa: E402
import test_f1_architetture as TA  # noqa: E402
import test_f1_precisione_mista as TPM  # noqa: E402
from limite_vl import f1_coda as M  # noqa: E402
from limite_vl import f1_precisione_mista as PMX  # noqa: E402
from limite_vl import modeling, provenance, train_utils  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402
from limite_vl.collator import PackedCollator  # noqa: E402
from limite_vl.processing import Example  # noqa: E402

FAILS: list[str] = []


def check(name: str, ok: bool, detail=None) -> None:
    print(("ok   " if ok else "FAIL ") + name + ("" if ok or detail is None else f": {detail}"))
    if not ok:
        FAILS.append(name)


def raises(fn, exc) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def test_protocollo():
    check("protocollo: stato, config e minibatch del §26", M.STATO_SHA256 == PMX.STATO_SHA256
          and M.CONFIG_SHA256 == PMX.CONFIG_SHA256 and M.PASSI == tuple(range(3500, 3508)) and M.ESEMPI == 16)
    check("protocollo: code e precisioni", M.CODE == ("STORICA", "NUOVA") and M.PRECISIONI == ("RIF", "MISTA"))
    check("protocollo: CRITERIO serializzabile", isinstance(json.loads(json.dumps(M.CRITERIO)), dict))
    check("protocollo: tolleranza della loss fra code uguale a quella della riproduzione del run",
          M.TOLLERANZE["loss_fra_code_relativa"] == M.TOLLERANZE["riproduzione_loss_relativa"] == 1e-3)
    check("posizioni_riga: coda sconosciuta rifiutata", raises(lambda: M.posizioni_riga([3], 5, "ALTRA"), ValueError))
    check("posizioni_riga: riga troppo corta rifiutata", raises(lambda: M.posizioni_riga([6], 5, M.NUOVA), ValueError))
    check("posizioni_riga: esempio vuoto rifiutato", raises(lambda: M.posizioni_riga([0], 5, M.NUOVA), ValueError))


def ex(n: int) -> Example:
    return Example(input_ids=np.arange(1, n + 1, dtype=np.int32), labels=np.full(n, -100, dtype=np.int32))


def test_regola():
    sc = FC.scenari_regola()
    check("regola: scenari contro il PackedCollator corrente", all(v["ok"] for v in sc.values()),
          {k: v for k, v in sc.items() if not v["ok"]})
    rng = random.Random(0)
    ok_n = ok_s = ok_p = True
    for _ in range(200):
        lung = [rng.randint(1, 40) for _ in range(rng.randint(1, 6))]
        L = max(lung) + rng.randint(0, 5)
        pos = PackedCollator(L)([[ex(n)] for n in lung])["position_ids"].numpy()
        ok_n &= all(pos[r].tolist() == M.posizioni_riga([n], L, M.NUOVA) for r, n in enumerate(lung))
        ok_s &= all(M.posizioni_riga([n], L, M.STORICA) == list(range(n)) + list(range(L - n)) for n in lung)
        a, b = rng.randint(1, 10), rng.randint(1, 10)
        Lp = a + b + rng.randint(0, 5)
        pp = PackedCollator(Lp)([[ex(a), ex(b)]])["position_ids"][0].tolist()
        ok_p &= pp == M.posizioni_riga([a, b], Lp, M.NUOVA) == M.posizioni_riga([a, b], Lp, M.STORICA)
    check("regola: NUOVA uguale al collator su 200 lotti casuali", ok_n)
    check("regola: STORICA = coda da 0 (collator fino al 0512c18)", ok_s)
    check("regola: due esempi impacchettati, stessa coda da 0 nelle due regole e nel collator", ok_p)


def test_letture():
    sc = FC.scenari_letture()
    check("letture: scenari noti", all(v["ok"] for v in sc.values()), {k: v for k, v in sc.items() if not v["ok"]})
    p = M.proposta(True, True)
    check("proposta: NUOVA solo con loss equivalente e gradienti finiti",
          p.startswith("coda NUOVA") and M.proposta(False, True).startswith("coda STORICA")
          and M.proposta(True, False).startswith("coda STORICA"))


def test_registro_c3_piccolo():
    """Maschere e kernel col registro del collaudo su un C3 piccolo (48 layer, sdpa) e un lotto con righe diverse."""
    proc, esempi = TPM.esempi_finti(n=4)
    m = TPM.c3_piccolo()
    m.set_trainable("f1")
    m.train()
    m.vision.eval()
    b = {k: v for k, v in trainer.collate(esempi).items() if torch.is_tensor(v)}
    lung = [len(e) for e in esempi]
    check("C3 piccolo: righe di lunghezza diversa (coda presente)", len(set(lung)) > 1, lung)
    Reg = FC.crea_registro(torch, m.language_model.model)
    n_layer = m.language_model.config.num_hidden_layers
    out, perdite, grad = {}, {}, {}
    for cd in M.CODE:
        bb = FC.con_coda(b, lung, cd)
        m.zero_grad(set_to_none=True)
        with Reg(operatori=True) as reg:
            torch.manual_seed(0)
            reg.fase = "forward"
            o = m(**{k: v for k, v in bb.items() if k != "labels"})
            loss = train_utils.chunked_ce(m.language_model, o.hidden_states, bb["labels"])
            reg.fase = "backward"
            loss.backward()
        out[cd] = (FC.riassunto_chiamate(reg.chiamate), dict(reg.operatori))
        perdite[cd] = float(loss.detach())
        grad[cd] = torch.cat([p.grad.detach().double().flatten() for p in m.parameters() if p.grad is not None])
    rs, rn = out[M.STORICA][0], out[M.NUOVA][0]
    check("registro: una chiamata del decoder per layer in entrambe le code",
          rs["chiamate"] == rn["chiamate"] == n_layer, (rs["chiamate"], rn["chiamate"], n_layer))
    check("registro: STORICA con due maschere dense passate a tutti i layer",
          rs["con_maschera"] == n_layer and rs["maschere_distinte"] == 2 and rs["is_causal"] == 0, rs)
    check("registro: NUOVA senza maschere, causale implicita in tutti i layer",
          rn["con_maschera"] == 0 and rn["is_causal"] == n_layer and rn["byte_maschere"] == 0, rn)
    ops_s, ops_n = out[M.STORICA][1], out[M.NUOVA][1]
    check("registro: operatori di attenzione nel forward del decoder e nel backward, in entrambe le code",
          all(any(k.startswith(r) for k in o) for o in (ops_s, ops_n) for r in ("forward_decoder|", "backward|")),
          (ops_s, ops_n))
    rel = abs(perdite[M.STORICA] - perdite[M.NUOVA]) / abs(perdite[M.STORICA])
    gr = float((grad[M.STORICA] - grad[M.NUOVA]).norm() / grad[M.STORICA].norm())
    print(f"     C3 piccolo su CPU: loss STORICA {perdite[M.STORICA]:.6f} NUOVA {perdite[M.NUOVA]:.6f} "
          f"(relativa {rel:.2e}), gradienti {gr:.2e}; operatori STORICA {ops_s}, NUOVA {ops_n}")
    check("registro: stessa loss entro la tolleranza registrata", rel <= M.TOLLERANZE["loss_fra_code_relativa"], rel)
    check("registro: STORICA con K e V ripetuti (enable_gqa falso), NUOVA con la GQA nativa",
          rs["enable_gqa"] == 0 and rs["teste_q_k"] == [(2, 2)] and rn["enable_gqa"] == n_layer
          and rn["teste_q_k"] == [(2, 1)], (rs["teste_q_k"], rn["teste_q_k"]))
    gr_gqa = gradienti_stessa_gqa(m, b, lung)
    print(f"     gradienti fra code: {gr:.2e} di default, {gr_gqa:.2e} con la stessa gestione della GQA")
    check("registro: con la stessa gestione della GQA (repeat_kv in entrambe) gradienti identici fra le code",
          gr_gqa == 0.0, gr_gqa)
    check("registro: dopo l'uscita sdpa ripristinata e nessun hook rimasto",
          torch.nn.functional.scaled_dot_product_attention is torch.nn.functional.__dict__["scaled_dot_product_attention"]
          and not m.language_model.model._forward_pre_hooks and not m.language_model.model._forward_hooks)


def gradienti_stessa_gqa(m, b, lung) -> float:
    """Differenza relativa dei gradienti fra le code con use_gqa_in_sdpa → False in entrambe (K e V ripetuti)."""
    import transformers.integrations.sdpa_attention as TS

    orig = TS.use_gqa_in_sdpa
    TS.use_gqa_in_sdpa = lambda *a, **k: False
    try:
        g = {}
        for cd in M.CODE:
            bb = FC.con_coda(b, lung, cd)
            m.zero_grad(set_to_none=True)
            torch.manual_seed(0)
            o = m(**{k: v for k, v in bb.items() if k != "labels"})
            train_utils.chunked_ce(m.language_model, o.hidden_states, bb["labels"]).backward()
            g[cd] = torch.cat([p.grad.detach().double().flatten() for p in m.parameters() if p.grad is not None])
    finally:
        TS.use_gqa_in_sdpa = orig
    return float((g[M.STORICA] - g[M.NUOVA]).norm() / g[M.STORICA].norm())


def test_riferimento_f32_c3_piccolo():
    """Riferimento della diagnosi: attenzione del decoder in float32 col kernel MATH e GQA nel kernel, encoder invariato."""
    import transformers.integrations.sdpa_attention as TS

    proc, esempi = TPM.esempi_finti(n=4)
    m = TPM.c3_piccolo()
    m.set_trainable("f1")
    m.train()
    m.vision.eval()
    b = {k: v for k, v in trainer.collate(esempi).items() if torch.is_tensor(v)}
    lung = [len(e) for e in esempi]
    dec = m.language_model.model
    Reg, F32 = FC.crea_registro(torch, dec), FC.crea_attenzione_f32(torch, dec)
    n_layer = m.language_model.config.num_hidden_layers
    gqa_orig = TS.use_gqa_in_sdpa
    perdite, grad, reg_, f32_ = {}, {}, {}, {}
    for cd in M.CODE:
        for att in ("default", "f32"):
            bb = FC.con_coda(b, lung, cd)
            m.zero_grad(set_to_none=True)
            with Reg(operatori=True) as reg:
                with (F32() if att == "f32" else contextlib.nullcontext()) as f32:
                    torch.manual_seed(0)
                    reg.fase = "forward"
                    o = m(**{k: v for k, v in bb.items() if k != "labels"})
                    loss = train_utils.chunked_ce(m.language_model, o.hidden_states, bb["labels"])
                    reg.fase = "backward"
                    loss.backward()
            perdite[cd, att] = float(loss.detach())
            grad[cd, att] = torch.cat([p.grad.detach().double().flatten() for p in m.parameters() if p.grad is not None])
            reg_[cd, att] = (FC.riassunto_chiamate(reg.chiamate), dict(reg.operatori))
            if att == "f32":
                f32_[cd] = FC.riassunto_f32(f32.chiamate)
    rel = lambda a, b: float((a - b).norm() / b.norm())  # noqa: E731
    d_loss = abs(perdite["STORICA", "f32"] - perdite["NUOVA", "f32"]) / abs(perdite["NUOVA", "f32"])
    d_grad = rel(grad["STORICA", "f32"], grad["NUOVA", "f32"])
    print(f"     riferimento f32 sul C3 piccolo: loss {perdite['STORICA', 'f32']:.6f} contro {perdite['STORICA', 'default']:.6f}"
          f" di default; fra le code loss {d_loss:.2e}, gradienti {d_grad:.2e}; distanza dei gradienti dal riferimento"
          f" STORICA {rel(grad['STORICA', 'default'], grad['STORICA', 'f32']):.2e}, NUOVA "
          f"{rel(grad['NUOVA', 'default'], grad['NUOVA', 'f32']):.2e}")
    check("riferimento f32: stessa loss nelle due code entro la tolleranza registrata",
          d_loss <= M.TOLLERANZA_RIFERIMENTO, d_loss)
    check("riferimento f32: stessi gradienti nelle due code (CPU)", d_grad <= 1e-6, d_grad)
    check("riferimento f32: diverso dalla strada di default (il riferimento è attivo)",
          perdite["STORICA", "f32"] != perdite["STORICA", "default"])
    ok_f32 = all(f32_[cd]["chiamate"] == n_layer and f32_[cd]["dtype_ingresso"] == ["torch.bfloat16"]
                 and f32_[cd]["tf32"] == 0 and reg_[cd, "f32"][0]["dtype_q"] == ["torch.float32"]
                 and reg_[cd, "f32"][0]["enable_gqa"] == n_layer and reg_[cd, "f32"][0]["teste_q_k"] == [(2, 1)]
                 for cd in M.CODE)
    check("riferimento f32: 48 chiamate in float32 con la GQA nel kernel in entrambe le code", ok_f32,
          {cd: (f32_[cd], reg_[cd, "f32"][0]) for cd in M.CODE})
    dec_ops = lambda ops: [k for k in ops if not k.startswith("forward_fuori")]  # noqa: E731
    check("riferimento f32: nessun kernel fuso nel forward del decoder né nel backward",
          not any(f in k for cd in M.CODE for k in dec_ops(reg_[cd, "f32"][1]) for f in FC.KERNEL_FUSI),
          {cd: reg_[cd, "f32"][1] for cd in M.CODE})
    fuori = lambda ops: {k: v for k, v in ops.items() if k.startswith("forward_fuori")}  # noqa: E731
    check("riferimento f32: operatori dell'encoder invariati",
          all(fuori(reg_[cd, "f32"][1]) == fuori(reg_["STORICA", "default"][1]) for cd in M.CODE))
    check("riferimento f32: dopo l'uscita sdpa e use_gqa_in_sdpa ripristinate, nessun hook",
          torch.nn.functional.scaled_dot_product_attention is torch.nn.functional.__dict__["scaled_dot_product_attention"]
          and TS.use_gqa_in_sdpa is gqa_orig and not dec._forward_pre_hooks and not dec._forward_hooks)


# ---------------------------------------------------------------- collaudo e diagnosi finti (per intero su CPU)

CONTROLLI_SOLO_GPU = {"riproduzione_del_passo_3500_con_la_coda_storica":
                      "loss e norma del run 32194 non si riproducono col modello piccolo"}


def test_collaudo_finto(tmp: Path):
    import f1_encoder_bf16 as EB
    from limite_vl.processing import IGNORE, IMAGE_PAD_ID

    sub = TPM.Sostituzioni()
    try:
        sub(M, "PASSI", (3500, 3501))
        sub(M, "RIPETIZIONI", 2)
        sub(M, "RIPETIZIONI_CONTROLLO", 1)
        sub(M, "RIPETIZIONI_DIAGNOSI", 2)
        sub(M, "RIPETIZIONI_EFF", 1)
        sub(M, "TEMPI", {**M.TEMPI, "riscaldamento": 1, "giri": 2})
        sub(FC, "DISPOSITIVO", "cpu")
        lotto, _, _ = TA.lotto_diagnostico()  # prima di sostituire dati.esempio
        sub(os, "environ", {**os.environ, "SLURM_JOB_ID": "finto"})
        base, _ = EB.config_base()
        proc = TA.ProcessoreFinto()
        passi = list(M.PASSI)
        nomi, esempi = {}, {}
        for s in passi:
            nomi[s] = [f"p{s}-{j}" for j in range(16)]
            for j, n in enumerate(nomi[s]):
                esempi[n] = TPM.esempio_finto(proc, j + s, False)
        righe = {}
        for s in passi:
            b = trainer.collate([esempi[n] for n in nomi[s]])
            righe[s] = {"passo": s, "esempi": 16, "token_totali": int(b["input_ids"].numel()),
                        "token_con_label": int((b["labels"] != IGNORE).sum()),
                        "token_immagine": int((b["input_ids"] == IMAGE_PAD_ID).sum()), "loss": 1.0,
                        "norma_gradiente": 1.0}
        scene = [{"scena": n, "domanda": "q", "risposta": "r"} for s in passi for n in nomi[s]]
        sub(PM, "minibatch_run", lambda dati_dir, run, cfg, ps: {
            "scene": scene, "lotti": {s: nomi[s] for s in ps}, "passi": {s: righe[s] for s in ps},
            "righe_passi": list(righe.values()), "ok": True})
        sub(dati, "carica_png", lambda tar, servono: {x["scena"]: x["scena"] for x in servono})
        sub(dati, "esempio", lambda processor, data, domanda, risposta, contratto: esempi[data])
        m = TPM.c3_piccolo()
        m.set_trainable("f1")
        trainable = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
        opt, sched, _ = trainer.costruisci_ottimizzatore(base, trainable, M.PASSI_TOTALI_RUN, torch.device("cpu"))
        torch.manual_seed(0)
        out = m(**{k: v for k, v in lotto.items() if k != "labels"})
        train_utils.chunked_ce(m.language_model, out.hidden_states, lotto["labels"]).backward()
        opt.step()
        sched.step()
        ck = tmp / "ck"
        ck.mkdir()
        torch.save({"ottimizzatore": opt.state_dict(), "schedule": sched.state_dict(), "passo": 3500}, ck / "stato.pt")
        (ck / "vl_adapter.safetensors").write_bytes(b"adapter finto")
        (ck / "vl_config.json").write_text("{}")
        sub(M, "STATO_SHA256", {f: provenance.sha256_file(ck / f) for f in FC.FILE_STATO})
        m.zero_grad(set_to_none=True)
        stato_m = copy.deepcopy(m.state_dict())

        def modello_reale(cfg, device, adapter=None, controlla_blocco=True):
            mm = TPM.c3_piccolo()
            mm.load_state_dict(stato_m)
            torre_bf16.fp32 = mm.vision
            return mm, proc, {"snapshot_encoder": "finto"}

        def torre_bf16(path, dtype):
            return copy.deepcopy(torre_bf16.fp32).to(dtype).eval()

        sub(trainer, "modello_reale", modello_reale)
        sub(modeling, "load_vision_tower", torre_bf16)
        verifica = tmp / "verifica"
        verifica.mkdir()
        provenance.write_new_json(verifica / "lotti.json", {"lotti": {str(s): nomi[s] for s in passi}})
        provenance.write_new_json(verifica / "verifica.json", {
            "esito": "conforme", "stato": {"sha256": M.STATO_SHA256},
            "lotti": {"sha256": provenance.sha256_file(verifica / "lotti.json")}})
        args = Namespace(verifica=verifica, checkpoint=ck, dati=tmp / "dati", run=tmp / "run", out=tmp / "collaudo")
        with open(tmp / "collaudo-finto.log", "w", encoding="utf-8") as fh, contextlib.redirect_stdout(fh):
            code = FC.cmd_collaudo(args)
        sub(M, "COLLAUDO_SHA256", provenance.sha256_file(tmp / "collaudo" / "collaudo.json"))
        args_d = Namespace(verifica=verifica, checkpoint=ck, dati=tmp / "dati", run=tmp / "run",
                           collaudo=tmp / "collaudo", out=tmp / "diagnosi")
        with open(tmp / "diagnosi-finta.log", "w", encoding="utf-8") as fh, contextlib.redirect_stdout(fh):
            code_d = FC.cmd_diagnosi(args_d)
    finally:
        sub.ripristina()
    res = json.loads((tmp / "collaudo" / "collaudo.json").read_text())
    falliti = sorted(k for k, v in res["controlli"].items() if not v)
    check("collaudo finto: arriva in fondo, fallisce solo la riproduzione del run", code == 1
          and set(falliti) == set(CONTROLLI_SOLO_GPU), falliti)
    check("collaudo finto: uscite scritte", all((tmp / "collaudo" / f).exists()
                                                for f in ("collaudo.json", "passi-tempi.jsonl", "TABELLA.md")))
    e = res["esami"]
    check("collaudo finto: esame, STORICA con maschera e NUOVA senza, in entrambe le precisioni",
          all(e[p]["STORICA"]["sdpa"]["con_maschera"] == 48 and e[p]["NUOVA"]["sdpa"]["con_maschera"] == 0
              for p in M.PRECISIONI), {p: {cd: e[p][cd]["sdpa"] for cd in M.CODE} for p in M.PRECISIONI})
    check("collaudo finto: maschere attese in ogni minibatch", res["controlli"]["maschere_come_attese_in_ogni_minibatch"])
    ll = res["lettura_loss"]
    check("collaudo finto: loss equivalente fra le code", ll["equivalente"], ll)
    cg = res["controlli_gqa"]
    sg = cg["stessa_gqa"]
    check("collaudo finto: controllo con la stessa GQA eseguito, GQA uguale, loss e gradienti uguali fra le code",
          sg["eseguito"] and sg["gqa_uguale_nelle_due_code"] and sg["lettura_loss"]["massima_differenza_relativa"] == 0
          and sg["gradienti_proiettori_fra_mediana_max"] == 0, {k: sg.get(k) for k in (
              "eseguito", "gqa_uguale_nelle_due_code", "gradienti_proiettori_fra_mediana_max", "errore")})
    ck_ = cg["stessa_gqa_stesso_kernel"]
    check("collaudo finto: controllo col kernel imposto registrato (su CPU il backend imposto non esiste)",
          ck_["eseguito"] is False and "RuntimeError" in ck_.get("errore", ""), ck_)
    check("collaudo finto: righe dei tempi complete", len((tmp / "collaudo" / "passi-tempi.jsonl").read_text()
                                                          .splitlines()) == 2 * 2 * 2 * 2)
    check("collaudo finto: proposta scritta", res["proposta"].startswith("coda NUOVA"), res["proposta"])
    check("collaudo finto: riproduzione registrata per le due code",
          set(res["riproduzione_passo_3500"]) >= {"loss_run", "STORICA", "NUOVA"})

    rd = json.loads((tmp / "diagnosi" / "diagnosi.json").read_text())
    falliti_d = sorted(k for k, v in rd["controlli"].items() if not v)
    check("diagnosi finta: arriva in fondo, fallisce solo la riproduzione del run", code_d == 1
          and set(falliti_d) == set(CONTROLLI_SOLO_GPU), falliti_d)
    check("diagnosi finta: controlli tecnici attesi presenti", {
        "collaudo_32325_registrato", "esame_kernel_del_decoder_come_nel_collaudo", "esame_maschere_come_nel_collaudo",
        "esame_riferimento_in_float32_col_kernel_math", "esame_encoder_invariato_nel_riferimento",
        "riferimento_coerente_fra_le_code", "loss_e_gradienti_finiti", "lr_invariati_dopo_il_ripristino"}
        <= set(rd["controlli"]), sorted(rd["controlli"]))
    check("diagnosi finta: uscite scritte", all((tmp / "diagnosi" / f).exists() for f in ("diagnosi.json", "TABELLA.md")))
    check("diagnosi finta: distanze per precisione, minibatch, loss e gradienti", all(
        set(rd["distanze"][p][str(s)][m]) == set(M.CODE) for p in M.PRECISIONI for s in passi
        for m in ("loss", "gradienti")))
    check("diagnosi finta: loss di default uguali a quelle del collaudo",
          rd["sintesi"]["uguali_al_32325"]["uguali"] == rd["sintesi"]["uguali_al_32325"]["totale"] == 8,
          rd["sintesi"]["uguali_al_32325"])
    check("diagnosi finta: kernel efficient registrato come non eseguibile su CPU",
          rd["contesto_eff"]["eseguito"] is False and "RuntimeError" in rd["contesto_eff"].get("errore", ""),
          rd["contesto_eff"])
    check("diagnosi finta: verdetto e proposta scritti", rd["lettura"]["verdetto"] in (M.STORICA, M.NUOVA, "nessuna")
          and rd["proposta"].startswith("coda "), (rd["lettura"]["verdetto"], rd["proposta"]))


def main() -> int:
    test_protocollo()
    test_regola()
    test_letture()
    test_registro_c3_piccolo()
    test_riferimento_f32_c3_piccolo()
    if os.environ.get("LIMITE_SALTA_COLLAUDI_SIMULATI") == "1":
        print("collaudo finto saltato (LIMITE_SALTA_COLLAUDI_SIMULATI=1)")
    else:
        with tempfile.TemporaryDirectory() as t:
            test_collaudo_finto(Path(t))
    print("falliti:", FAILS or "nessuno")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
