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


class Integrazione(unittest.TestCase):
    def test_politica_e_prefisso(self):
        from limite_vl import calibrazione as S, ricetta
        for via,h in S.BIVI.items():
            r = S.r2(via)
            cfg = ricetta.config_trainer(r)
            self.assertEqual(cfg["numerica"]["prefisso"]["manifesto"],h)
            self.assertEqual(cfg["numerica"]["prefisso_storico"],via!="memoria")
            for k,v in (("dal",4),("modo","math"),("warn_only",True),("radice","tecnica-57d61b9")):
                self.assertRaises(ValueError,S.valida,dict(r,numerica=dict(r["numerica"],**{k:v})))
        r = S.r2("memoria")
        self.assertRaises(ValueError,S.valida,dict(r,bivio="934663460700df87c9e1a29e1241195e013aa471ac43e4d403a1af4733231496"))
        prefisso = dict(r["numerica"]["prefisso"],radice="tecnica-9e18747")
        self.assertRaises(ValueError,S.valida,dict(r,numerica=dict(r["numerica"],prefisso=prefisso)))

    def test_lotto_r2_stretto(self):
        import test_calibrazione as C
        m = F.variante("A",lm=F.decoder_nuovo(),vision=F.siglip_piccolo().bfloat16(),
                       vision_feature_block=24,vision_precision="bf16",projector_input_norm="layernorm-affine")
        self.addCleanup(m.remove_hooks)
        m.set_projector_matmul("bf16")
        cfg = C.ricetta.config_trainer(C.S.r2("diretto"))
        st = C.ST.Stato(C.T,m,cfg,"cpu")
        ctrl = C.CT.Controllo(C.T,dict(piano=None,percorsi=dict(destinazione=C.Path("fixture")),
                                   gruppi={4:[[0,1]]},micro={4:[dict(t=5,peso=1.)]}),
                              st,None,"cpu",4,8,[],{})
        _,batches,_ = ctrl.lotto(4,C.piccoli()[::3])
        with ctrl.numerica():
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            L.passo(C.T,st,batches[0],1.,[],True)
        ctrl.gradienti(4)
        self.assertIn(R.TABELLA,ctrl.report["quinto"]["gradienti"])
        self.assertTrue(st.master.pesi[R.TABELLA].grad.count_nonzero())
        self.assertFalse(torch.are_deterministic_algorithms_enabled())
        self.assertIs(m.vision.embeddings.resize_positional_embeddings,R.NATIVO)


class Decisione(unittest.TestCase):
    def test_senza_prove_nessun_permesso(self):
        import calibrazione_job as J
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            out = Path(d).resolve()
            J.P.write_new_json(out/"decisione.json",dict(permessi={"c3-R2":True}))
            self.assertRaises(ValueError,J.decisione,out,"test")
            J.P.write_new_json(out/"comune.json",dict(sorgente="alterato",prove=[]))
            self.assertRaises(ValueError,J.decisione,out,"test")

    def test_rifiuta_lotto_incompleto(self):
        import calibrazione_job as J
        ref = dict(prima={},ingressi={},lr={},ids=[],micro=[],gradienti={})
        x = dict(ref,dopo={},t=[362,63,20,410],passo=8,prove=[])
        self.assertRaises(ValueError,J.ammetti,x,ref,True)
