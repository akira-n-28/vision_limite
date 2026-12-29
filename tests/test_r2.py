import unittest
from types import SimpleNamespace
import torch

import r2_numeri as N
import r2_posizioni as R
import backward_lotto as L
import fixture_vl as F


class Derivata(unittest.TestCase):
    def test_padding_condiviso_e_ripristino(self):
        print("Transformers resize",R.sorgente())
        v = F.siglip_piccolo()
        mod = v.embeddings
        model = SimpleNamespace(vision=v,training=True)
        a = mod.position_embedding.weight.reshape(16,16,-1)
        forme = torch.tensor([[6,10],[10,18]])
        g = torch.zeros(2,180,32)
        g[0,60:] = 1
        g[1] = -.125
        y = R.NATIVO(a,forme,180)
        atteso, = torch.autograd.grad(y,a,g)
        self.assertAlmostEqual(float(atteso.sum()),(120-180/8)*32,places=2)
        with self.assertRaisesRegex(RuntimeError,"interruzione"), R.stretta(model,[]):
            z = mod.resize_positional_embeddings(a,forme,max_length=180)
            self.assertTrue(R.identici(y,z))
            dx, = torch.autograd.grad(z,a,g)
            torch.testing.assert_close(dx,atteso,atol=2e-5,rtol=2e-5)
            raise RuntimeError("interruzione")
        self.assertFalse(torch.are_deterministic_algorithms_enabled())
        self.assertIs(mod.resize_positional_embeddings,R.NATIVO)
        self.assertNotIn("resize_positional_embeddings",vars(mod))

    def test_oracolo_e_controprove(self):
        with L.stretta():
            for forma in ((6,10),(6,16),(10,18),(32,34),(40,40)):
                x,g = N.ingressi(forma,"cpu",32)
                print(forma,N.verifica(x,g,lambda *a:None)["errori"])
        j,j0 = N.matrici(forma)
        grad = R.trasposta(g)
        self.assertRaisesRegex(ValueError,"margine",N.misura,g,grad.mT,grad.mT,j,j0)
        j0[0,0] += 1e-4
        self.assertRaisesRegex(ValueError,"bordi",N.misura,g,grad,grad,j,j0)
