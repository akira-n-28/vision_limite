"""Fixture sintetiche. Nessuno stream reale sul Mac."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import diagnosi_memoria as D
import segnale_memoria as S
from test_memoria import memoria, esempio


class Diagnosi(unittest.TestCase):
    def test_shift_bpe_e_rifiuto_label(self):
        a,b = esempio(),esempio(seed=79)
        for x in (a,b):
            x.labels[5:] = x.input_ids[5:]
        b.labels[7] = b.input_ids[7] = 90
        t, ab = S.divergenza(a,b,5)
        self.assertEqual((t,ab),(7,[17,90]))
        for x in (a,b):
            z = S.tronca(x,t)
            self.assertEqual(z.input_ids.tolist(),list(range(10,17)))
            self.assertTrue(np.all(z.labels == -100))
            self.assertEqual(S.generation.left_pad([z])["memory_layout"].tolist(),[[3,-1,0]])
        b.labels[t] = -100
        with self.assertRaisesRegex(ValueError,"label"):
            S.divergenza(a,b,5)
        with self.assertRaisesRegex(ValueError,"shift"):
            S.tronca(b,t)

    def test_segno_scambio_e_nullo(self):
        a,b = torch.tensor([5.,3.,1.]),torch.tensor([5.,1.,2.])
        for x,y,m in ((a,b,3.),(b,a,-3.),(a,a,0.)):
            c = S.contrasto(x,y,[1,2])
            self.assertEqual(c["M"],m)
            self.assertFalse(c["divergenza"])
            self.assertEqual(c["rms"] == 0,m == 0)

    @torch.no_grad()
    def test_sonde_trasparenti_gate_errore_H_fisso(self):
        m = memoria()
        self.addCleanup(m.remove_hooks)
        before = D.G.impronta(m)
        with tempfile.TemporaryDirectory() as d:
            registro = D.Registro(Path(d))
            with self.assertRaisesRegex(RuntimeError,"interruzione"), S.apertura(m,.5):
                data = []
                for item in (esempio(),esempio(seed=101)):
                    batch = S.generation.left_pad([item])
                    rec = {}
                    with S.osserva(m,rec):
                        rec["finale"] = m(**batch).hidden_states
                    self.assertTrue(torch.equal(rec["finale"],m(**batch).hidden_states))
                    data.append(rec)
                out = S.letture(m,*data,registro,True)
                self.assertEqual(out["3"]["delta"]["query"]["H"]["diversi"],0)
                self.assertGreater(out["3"]["H_fisso"]["query"]["cast"]["diversi"],0)
                self.assertEqual(registro.n["lettori_locali"],8)
                logits = [m.logits(x["finale"][:,-1:]) for x in data]
                ab = (logits[0]-logits[1]).flatten()
                labels = [int(ab.argmax()),int(ab.argmin())]
                val = S.contrasto(*logits,labels)["M"]
                self.assertGreater(val,0)
                self.assertEqual(S.contrasto(*logits[::-1],labels)["M"],-val)
                raise RuntimeError("interruzione")
            self.assertEqual(D.G.impronta(m),before)
            self.assertTrue(torch.equal(*(m(**S.generation.left_pad([item])).hidden_states
                                          for item in (esempio(),esempio(seed=101)))))

    def test_rifiuta_estranei_prima_del_forward_e_del_lotto(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"33567").mkdir()
            (root/"33567/tecnico-compatta.bin").write_bytes(b"estraneo")
            with self.assertRaisesRegex(ValueError,"stato estraneo"):
                S.stream(root,"compatta",None)
            with self.assertRaisesRegex(ValueError,"PNG"):
                S.verifica_byte(b"sbagliato","a"*64)
            with self.assertRaisesRegex(ValueError,"indici"):
                S.piano_estremi(root,(1067,6291))
            reg = D.Registro(root)
            reg.prenota(lotto=1067)
            for i in (1067,1):
                with self.assertRaisesRegex(ValueError,"lotto"):
                    reg.prenota(lotto=i)
            for _ in range(32):
                reg.prenota(decode=16)
            for i in (16,1):
                with self.assertRaisesRegex(ValueError,"decode"):
                    reg.prenota(decode=i)
