from contextlib import ExitStack
from io import StringIO
import random
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch

from test_memoria import esempio
from test_rms_sonde import copia
import rms_rampa as R
from rms_rampa import A, G, T, Registro


class Rampa(unittest.TestCase):
    def test_contatori(self):
        for sup,scale in R.SCALE.items():
            reg = Registro(StringIO(),sup)
            for mode in scale:
                with self.assertRaises(ValueError):
                    reg.greedy(0)
                for k in range(1,417):
                    reg.passo(mode,k)
                with self.assertRaises(ValueError):
                    reg.passo(mode,417)
                for j in range(24):
                    reg.greedy(j)
                with self.assertRaises(ValueError):
                    reg.greedy(24)
            self.assertEqual((reg.update,reg.richieste,reg.totali()["prenotati"]),(832,48,768))
            with self.assertRaises(ValueError):
                reg.passo(mode,1)
        with self.assertRaises(ValueError):
            Registro(StringIO()).passo("rms",1)

    def test_due_passi_e_ripristino(self):
        m,cfg = copia()
        self.addCleanup(m.remove_hooks)
        params = G.parametri(m)
        es = [esempio(6,i,64) for i in range(8)]
        for e in es:
            e.labels[-1] = 15
        b = T.collate(es)
        schedule = T.lr_lambda(cfg,8192)
        self.assertEqual([schedule(i-1) for i in (1,409,410,411)],[1/410,409/410,1,1])
        self.assertGreater(schedule(411),schedule(415))
        lm = m.language_model
        with ExitStack() as st:
            real = T.costruisci_ottimizzatore
            for obj,name,fn in [(G,"ora",time.monotonic),(G,"memoria",lambda:{}),
                (torch.cuda,"reset_peak_memory_stats",lambda:None),(torch.cuda,"get_rng_state",torch.get_rng_state),
                (torch.cuda,"set_rng_state",torch.set_rng_state),
                (lm,"_softcapped_logits",lambda x:x.float()@lm.get_input_embeddings().weight[:64].float().T),
                (T,"costruisci_ottimizzatore",lambda c,p,t,d:real(c,p,t,"cpu"))]:
                st.enter_context(patch.object(obj,name,fn))
            ott = R.gruppi(m,cfg,params)
            opt,sched = ott[:2]
            snap = G.stato(m,opt,sched)
            stable = R.moduli(m)
            for sup in R.SCALE:
                mode = R.SCALE[sup][0]
                reg = Registro(StringIO(),sup)
                with A.memoria.calibrazione(m,mode):
                    for k in (1,2):
                        v = R.passo(m,cfg,params,ott,reg,mode,k,b)
                        self.assertEqual(v["lr"]["normuon"],.006*schedule(k-1))
                        self.assertTrue(v["finiti"])
                        with self.assertRaisesRegex(RuntimeError,"guasto"),R.valutazione(m,cfg):
                            random.random()
                            np.random.rand()
                            torch.rand(3)
                            raise RuntimeError("guasto")
                        self.assertEqual(R.moduli(m),stable)
                        with R.valutazione(m,cfg):
                            m(**{k:v for k,v in b.items() if k!="labels"})
                G.ripristina(m,opt,sched,snap)
                self.assertEqual(G.digest(G.stato(m,opt,sched)),G.digest(snap))
