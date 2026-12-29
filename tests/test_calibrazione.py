"""Controprove della fase tecnica, senza asset del cluster."""
import json
from pathlib import Path
import tempfile
import unittest

import pilota1_addestramento as T
import calibrazione_ingresso as I
from limite_vl import calibrazione as S, ricetta


class Ingresso(unittest.TestCase):
    def test_politica_tecnica_vincolata(self):
        self.assertRaises(ValueError,S.tecnica,"diretto","R0","stretta")
        self.assertRaises(ValueError,S.tecnica,"memoria","R2","stretta","a"*64)
        for via in S.ORIGINI:
            r = S.tecnica(via,"R2","math","f"*64)
            self.assertEqual(ricetta.config_trainer(r)["numerica"],r["numerica"])
            for v in (None,dict(r["numerica"],warn_only=True),dict(r["numerica"],dal=4),
                      dict(r["numerica"],CUBLAS_WORKSPACE_CONFIG=":4096:8")):
                self.assertRaises(ValueError,S.valida,dict(r,numerica=v))
            self.assertRaises(ValueError,S.valida,dict(r,destinazione=S.specifica(via,"R2","f"*64)["destinazione"]))

    def test_origine_e_regime(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/"r.json"
            for via in S.ORIGINI:
                for regime in ("R0", "R1", "R2"):
                    r = S.specifica(via, regime, "a"*64 if regime == "R2" else None)
                    f.write_text(json.dumps(r))
                    _, cfg, _ = T.carica_ricetta(f)
                    self.assertEqual(cfg["fase"], regime)
                    self.assertEqual(T.esempi_per_microbatch(cfg), 2)
                    self.assertEqual(T.diagnostica_tensori(cfg), 0)
                    self.assertEqual(cfg["ottimizzatore"]["normuon"]["lr"], .0006)
            for campo, valore in (("fase", "R0"), ("via", "c3"), ("destinazione", "${OUTPUT_ROOT}/runs/x"),
                                  ("bivio", None), ("modello", S.specifica("diretto", "R0")["modello"])):
                with self.assertRaises(ValueError):
                    ricetta.valida_ricetta(dict(r, **{campo:valore}))
            r["corpus"]["indici"]["33653"] = "b"*64
            self.assertRaises(ValueError, ricetta.valida_ricetta, r)
            self.assertNotIn("fase", T.carica_ricetta(Path("config/runs/mv-c3-esplicita.json"))[1])

    def test_ordine_e_modalita(self):
        g = [dict(id=i, patch=int(i<6), utili=1, fonte="algebra" if i<4 else "altro") for i in range(8)]
        m = [dict(ids=p, t=2) for p in ([0,6], [1,7], [2,3], [4,5])]
        self.assertEqual(I.coppie(g, m), [x["ids"] for x in m])
        for bad in (g[::-1], [dict(g[0], id=8), *g[1:]], [dict(g[0], utili=0), *g[1:]]):
            self.assertRaises(ValueError, I.coppie, bad, m)
        for png, task in (("x", "sistema"), (None, "conteggio")):
            self.assertRaises(ValueError, I.verifica_famiglie, [dict(png=png, fonte="testo", compito="testo/"+task)])

import numpy as np
import torch

import fixture_vl as F
from limite_vl.master import Master, inventario
from limite_vl.processing import Example
from limite_vl.train_utils import chunked_ce, token_supervisionati


def piccoli():
    return [F.esempio(32, 32, i, [11], [10]*i) for i in (1, 2, 5)] + [
        Example(np.array([1, 2, 3, 4], np.int32), np.array([-100, 2, 3, 4], np.int32))]


def batch(es):
    return {k:v for k, v in T.collate(es).items() if torch.is_tensor(v)}


class Numeri(unittest.TestCase):
    def test_residuo_e_alias(self):
        p = torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16))
        self.assertRaises(ValueError, Master, [("embed", p), ("head", p)])
        a = Master([("x", p)])
        for i in range(3):
            p.grad = torch.ones_like(p)
            a.accumula()
            self.assertIsNone(p.grad)
            m = a.pesi["x"]
            with torch.no_grad():
                m.add_(m.grad/512)
            m.grad = None
            a.ricopia()
            if i == 0:
                self.assertEqual(p.item(), 1)
                b = Master([("x", p)])
                self.assertNotEqual(b.pesi["x"].item(), m.item())
                b.pesi["x"].data.copy_(m)
                a = b
        self.assertEqual(p.item(), 1+1/128)
        self.assertEqual(torch.tensor(1+2/512).bfloat16().item(), 1)

    def test_lotto_e_torre(self):
        model = F.modello(perturba=True)
        self.addCleanup(model.remove_hooks)
        model.train()
        model.vision.eval()
        model.set_trainable("R2")
        inv = inventario(model, "R2")
        self.assertEqual(len(inv["language_model.model.embed_tokens.weight"]["alias"]), 2)
        a = Master([(n, p) for n, p in model.named_parameters() if p.requires_grad])
        cfg = ricetta.config_trainer(S.specifica("c3", "R2", "1"*64))
        opt, sch, groups = T.costruisci_ottimizzatore(cfg, list(a.pesi.items()), 24, "cpu")
        es = piccoli()
        tutti = batch(es)
        den = token_supervisionati(tutti["labels"])
        y = tutti.pop("labels")[:, 1:]
        h = model(**tutti).hidden_states[:, :-1]
        loss = torch.nn.functional.cross_entropy(model.logits(h).float().flatten(0, 1),
                                                 y.flatten(), reduction="sum")/den
        loss.backward()
        attesi = {n:p.grad.clone() for n, p in a.pesi.items() if p.grad is not None}
        opt.zero_grad(set_to_none=True)
        parziali = []
        for g in (es[:2], es[2:]):
            b = batch(g)
            t = token_supervisionati(b["labels"])
            l = T.forward_backward(model, b, chunked_ce, None, {}, "prova", t/den)
            a.accumula()
            parziali.append((l, t))
        tol = dict(atol=2e-5, rtol=2e-4)
        torch.testing.assert_close(sum(l*t/den for l,t in parziali), loss, **tol)
        self.assertFalse(torch.isclose(sum(l/2 for l,t in parziali), loss, **tol))
        for n, grad in attesi.items():
            torch.testing.assert_close(a.pesi[n].grad, grad, **tol)
        print("FP32 t, T, parametri, tolleranze", [t for _,t in parziali], den, len(attesi), tol)
        norme, prima = a.prima(groups)
        for k in (8, 16):
            self.assertGreater(norme[f"aux_projectors.{k}.fc1.weight"], 0)
        torch.nn.utils.clip_grad_norm_(list(a.pesi.values()), 1, error_if_nonfinite=True)
        opt.step()
        sch.step()
        a.ricopia()
        var = a.variazioni(prima)
        for k in set(groups.values()):
            self.assertTrue(any(var[n][3] > 0 for n, g in groups.items() if g == k))
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            self.assertFalse(model(**batch(es)).loss.requires_grad)
        self.assertRaises(ValueError, a.prima, groups)
        for fase in ("R0", "R1"):
            model.set_trainable(fase)
            inventario(model, fase)
            solo = model(**batch(es[-1:])).loss
            if fase == "R0":
                if solo.requires_grad:
                    solo.backward()
                self.assertTrue(all(p.grad is None or not p.grad.count_nonzero() for p in model.parameters()))
                model.zero_grad(set_to_none=True)
            else:
                solo.backward()
                self.assertGreater(model.language_model.lm_head.weight.grad.norm().item(), 0)
                self.assertTrue(all(p.grad is None or not p.grad.count_nonzero() for n,p in model.named_parameters()
                                    if n in model.adapter_parameter_names()))
        model.zero_grad(set_to_none=True)
        model.set_trainable("f1")

from limite_vl import stato_tecnico as ST, caricamento


class Ripresa(unittest.TestCase):
    def test_bivio_master_gruppi_calendario_prefisso_e_interruzione(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            r = S.specifica("c3", "R1")
            cfg = ricetta.config_trainer(r)
            run = root/r["nome"]
            pn = S.Piano(S.SEME, 1, 8, 1, tuple((str(i),) for i in range(24)))
            ricetta.registra_destinazione(run, r, cfg, pn)
            m = F.modello(perturba=True)
            self.addCleanup(m.remove_hooks)
            # Stato reale misto sulla fixture, con una sola matrice BF16.
            p = m.language_model.lm_head.weight
            originale = p.data
            self.addCleanup(setattr, p, "data", originale)
            p.data = originale.bfloat16()
            st = ST.Stato(T, m, cfg, "cpu")
            for _ in range(4):
                for _, t in st.trainable:
                    t.grad = torch.ones_like(t)
                st.opt.step()
                st.sch.step()
                st.opt.zero_grad(set_to_none=True)
                st.master.ricopia()
            reg = run/"consumati.tsv"
            reg.write_text(ST.prefisso(pn, "R1", 4))
            h = st.salva(run, 4, pn, {})
            ck, sha = ST.ultimo(run)
            self.assertEqual(h, sha)
            self.assertRaises(ValueError, m.load_adapter, str(ck))
            (ck.parent/".passo-000024.tmp").mkdir()
            self.assertEqual(ST.ultimo(run), (ck, sha))
            copy = ST.Stato(T, m, cfg, "cpu")
            caricamento.carica_corrente(copy, ck, h, pn)
            saved = torch.load(ck/"stato.pt", weights_only=True, mmap=True)
            for causa in ("master", "nomi", "schedule"):
                s = torch.load(ck/"stato.pt", weights_only=True, mmap=True)
                if causa == "master":
                    s["master"].popitem()
                if causa == "nomi":
                    s["gruppi"]["normuon"]["nomi"][0].reverse()
                if causa == "schedule":
                    s["gruppi"]["adamw"]["calendario"]["last_epoch"] += 1
                with self.assertRaises(ValueError):
                    z = ST.Stato(T, m, cfg, "cpu")
                    z.importa(s, 4, False)
                    z.confine(4)
                del z, s
            reg.write_text("x")
            self.assertRaises(ValueError, copy.carica, ck, h, pn)
            reg.write_text(ST.prefisso(pn, "R1", 24))
            cfg2 = ricetta.config_trainer(S.specifica("c3", "R2", h))
            fork = ST.Stato(T, m, cfg2, "cpu")
            self.assertRaises(ValueError, fork.carica, ck, "0"*64, pn, True)
            fork.carica(ck, h, pn, True)
            self.assertEqual(fork.sch.schedule["siglip2"].get_last_lr(), [5e-7])
            self.assertEqual(fork.sch.schedule["violetto"].get_last_lr(), [1e-5])
            self.assertTrue(torch.equal(fork.master.pesi["language_model.model.embed_tokens.weight"],
                                        saved["master"]["language_model.model.embed_tokens.weight"]))
            (ck/"stato.pt").rename(ck/"parziale")
            self.assertRaises(ValueError, ST.verifica, ck, h)
            m.set_trainable("f1")

import calibrazione_trainer as CT
from unittest.mock import patch


class Ciclo(unittest.TestCase):
    def test_due_precisioni_e_errore_in_fp32(self):
        m = F.variante("A", lm=F.decoder_nuovo(), vision=F.siglip_piccolo().bfloat16(),
                       vision_feature_block=24, vision_precision="bf16", projector_input_norm="layernorm-affine")
        self.addCleanup(m.remove_hooks)
        m.set_projector_matmul("bf16")
        m.train()
        m.vision.eval()
        cfg = ricetta.config_trainer(S.specifica("diretto", "R2","a"*64))
        args = T,m,cfg,piccoli()[::3],"cpu"
        def errore(*a):
            if m.projector_matmul=="fp32":
                raise RuntimeError("interruzione imposti")
        prima = CT.D.rileggi(*args,lambda *a:None)
        self.assertRaisesRegex(RuntimeError, "interruzione imposti", CT.D.rileggi, *args, errore)
        self.assertEqual(prima, CT.D.rileggi(*args,lambda *a:None))
        self.assertTrue(m.training and not m.vision.training and m.projector_matmul=="bf16")

    def test_replica_e_vera_ripresa(self):
        def modello():
            m = F.variante("A", lm=F.decoder_nuovo(), vision=F.siglip_piccolo().bfloat16(),
                           vision_feature_block=24, vision_aux=F.C3_AUX, vision_precision="bf16",
                           projector_input_norm="layernorm-affine", aux_norm_order="post-shuffle",
                           aux_reinjection="rms")
            m.set_projector_matmul("bf16")
            self.addCleanup(m.remove_hooks)
            return m
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            r = S.specifica("c3", "R1")
            cfg = ricetta.config_trainer(r)
            cfg["salvataggi"] = [1,24]
            run = root/r["nome"]
            es = piccoli()[::3]
            pn = S.Piano(S.SEME, 1, 8, 1, (("a","b"),("c","d")))
            ricetta.registra_destinazione(run,r,cfg,pn)
            (run/"consumati.tsv").write_text(ST.prefisso(pn,"R1",0))
            data = dict(piano=pn, percorsi=dict(destinazione=run), padre={}, gruppi=[[[0,1]]]*2,
                        micro={i:[dict(t=5,peso=1.)] for i in range(2)})
            for i in (0,1):
                m = modello()
                st = ST.Stato(T, m, cfg, "cpu")
                if i:
                    ck = st.carica(*ST.ultimo(run), pn)
                    ST.confronto(ck["extra"]["imposti"], CT.D.imposti(m,es,"cpu",lambda *a:None))
                c = CT.Controllo(T, data, st, None, "cpu", i, 1 if not i else 24, es, {})
                c.end = 2
                with patch.object(I, "esempi", return_value=es):
                    T.addestra(m,None,[dict(scena=n) for n in pn.flusso()],{},cfg,run,"cpu",piano=pn,tecnico=c)
                CT.controlla_registri(run,pn,"R1",i+1)
                if i:
                    self.assertEqual(c.report["parita_bit"],2)
            for n in (1026,2050):
                e = CT.D.lunga(es,n)
                self.assertEqual(token_supervisionati(T.collate(e)["labels"]),2*(n-1))


class Incidente(unittest.TestCase):
    def test_isola_solo_il_gradiente_torre(self):
        y = dict(prima={"rng":1}, ingressi={}, ids=[], loss=2., micro=[], lr={},
                 gradienti={"vision.a":"a", "projector.x":"x"}, norma=3.)
        z = dict(y,gradienti={"vision.a":"b", "projector.x":"x"})
        CT.parita(y,y,"R2")
        self.assertRaises(CT.ScartoGradienti,CT.parita,y,z,"R2")
        for a,b,fase in [(y,z,"R1"),(y,dict(z,prima={}),"R2"),(y,dict(z,loss=3.),"R2"),
                         (y,dict(z,gradienti={"vision.a":"b","projector.x":"y"}),"R2")]:
            with self.assertRaises(ValueError) as err:
                CT.parita(a,b,fase)
            self.assertNotIsInstance(err.exception,CT.ScartoGradienti)

    def test_doppio_backward_senza_step(self):
        m = F.variante("A", lm=F.decoder_nuovo(), vision=F.siglip_piccolo().bfloat16(),
                       vision_feature_block=24, vision_precision="bf16", projector_input_norm="layernorm-affine")
        self.addCleanup(m.remove_hooks)
        m.set_projector_matmul("bf16")
        st = ST.Stato(T, m, ricetta.config_trainer(S.specifica("diretto","R2","1"*64)), "cpu")
        prima = ST.firma(dict(T.tensori_di_stato(m)))
        rng = ST.firma(ST.rng())
        es = piccoli()[::3]
        data = dict(piano=None, percorsi=dict(destinazione=Path("fixture")),
                    gruppi={8:[[0,1]]}, micro={S.LOTTI[8]:[dict(t=5,peso=1.)]})
        ctrl = CT.Controllo(T, data, st, None, "cpu", 8, 8, es, {})
        _, batches, token = ctrl.lotto(8, es)
        self.assertFalse(ctrl.verifica)
        self.assertFalse(ctrl.replica)
        diag = CT.D.ripeti_backward(T, st, batches[0], token[0]/sum(token))
        self.assertEqual(diag["diversi"],[])
        self.assertEqual(prima, ST.firma(dict(T.tensori_di_stato(m))))
        self.assertEqual(rng, ST.firma(ST.rng()))
        self.assertTrue(all(p.grad is None for p in m.parameters()))

    def test_scarto_memoria(self):
        y = dict(prima={"rng":1}, ingressi={}, ids=[], loss=2., micro=[], lr={},
                 gradienti={"projector.norm.weight":"a"}, norma=3.)
        z = dict(y,gradienti={"projector.norm.weight":"b"})
        for fase in ("R0","R1","R2"):
            self.assertRaises(CT.ScartoGradienti,CT.parita,y,z,fase,"memoria")
            with self.assertRaises(ValueError) as err:
                CT.parita(y,dict(z,loss=3.),fase,"memoria")
            self.assertNotIsInstance(err.exception,CT.ScartoGradienti)

    def test_diagnosi_memoria(self):
        from dataclasses import replace
        for fase in ("R0","R1","R2"):
            m = F.variante("A", lm=F.decoder_nuovo(), vision=F.siglip_piccolo().bfloat16(),
                           vision_feature_block=24, vision_precision="bf16", projector_input_norm="layernorm-affine",
                           vision_token_rows=False, memoria=[3,15,27,39], scala_lettori="rms")
            self.addCleanup(m.remove_hooks)
            m.set_projector_matmul("bf16")
            r=S.specifica("memoria",fase,"1"*64 if fase=="R2" else None)
            st=ST.Stato(T,m,ricetta.config_trainer(r),"cpu")
            es=piccoli()[::3]
            es[0]=replace(es[0],input_ids=es[1].input_ids.copy(),labels=es[1].labels.copy(),memory_start=0)
            diag=CT.D.ripeti_backward(T,st,batch(es),.5)
            self.assertEqual(diag["diversi"],[])
            self.assertIn("projector.norm.weight",diag["delta"])
            self.assertIn("lettore-39",diag["delta"])
            self.assertTrue(all(p.grad is None for p in m.parameters()))
