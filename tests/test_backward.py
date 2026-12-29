import unittest
import torch
import backward_sdpa as B


class Riferimento(unittest.TestCase):
    def test_gqa_maschera_e_controprova(self):
        torch.manual_seed(9)
        q,k,v,g = [torch.randn(2,l,h,4,dtype=torch.double) for l,h in [(6,3),(2,5),(2,5),(6,3)]]
        mask = torch.tensor([[[[1,0,1,1,0],[1,0,0,0,0],[0,1,0,1,0]]]],dtype=torch.bool).expand(2,-1,-1,-1)
        vis = torch.tensor([[True,False,True]]*2)
        g[:,:,1] = 0
        x = dict(q=q,k=k,v=v,mask=mask,vis=vis,dy=g,scala=.3,scale=.3,gqa=True,dropout=0.,causale=False)
        ref = B.esplicito(x)
        (r,),op = B.replica(x,profilo=True)
        for n in B.USCITE:
            torch.testing.assert_close(r[n],ref[n],atol=2e-15,rtol=1e-13)
        x.update(nodo=op["nodo"],y=r["y"])
        base = B.isolata(x,ref)
        self.assertFalse(B.variabile(base))
        ok = base["prove"]
        self.assertTrue(all(B.criterio(ok,ok).values()))
        male = B.esplicito(dict(x,mask=torch.ones_like(mask)))
        self.assertGreater((male["dk"]-ref["dk"]).norm(),.1)
        self.assertRaises(ValueError,B.misura,x,male,ref)
        err = B.misura(x,dict(r,dv=r["dv"]/3),ref)
        self.assertFalse(B.criterio(ok,[err]*3)["dv"])
        self.assertEqual(B.intervallo(torch.tensor([-1.,1.]),torch.bfloat16),2**.5/128)

    def test_confine_siglip_reale(self):
        import test_calibrazione as C
        F = C.F
        m = F.variante("A", lm=F.decoder_nuovo(), vision=F.siglip_piccolo().bfloat16(),
                       vision_feature_block=24, vision_precision="bf16", projector_input_norm="layernorm-affine")
        self.addCleanup(m.remove_hooks)
        m.set_projector_matmul("bf16")
        m.train()
        m.vision.eval()
        m.set_trainable("R2")
        a = {}
        with B.osserva(m,a):
            C.T.forward_backward(m,C.batch(C.piccoli()[::3]),C.chunked_ce,"bf16",{},"fixture",.3)
        x = a["24"]
        self.assertTrue(B.confronto(x,x)["fissi"])
        self.assertTrue(B.isolata(x,B.esplicito(x))["stesso_kernel"])

    def test_accumulo_e_ripristino(self):
        import test_calibrazione as C
        import backward_lotto as L
        F = C.F
        m = F.variante("A", lm=F.decoder_nuovo(), vision=F.siglip_piccolo().bfloat16(),
                       vision_feature_block=24, vision_precision="bf16", projector_input_norm="layernorm-affine")
        self.addCleanup(m.remove_hooks)
        m.set_projector_matmul("bf16")
        cfg = C.ricetta.config_trainer(C.S.specifica("diretto","R2","a"*64))
        st = C.ST.Stato(C.T,m,cfg,"cpu")
        prima = C.ST.firma(dict(C.T.tensori_di_stato(m)))
        args = C.T,st,[C.batch(C.piccoli()[::3])]*2,[.3,.7],lambda *a:None
        prova = L.lotto(*args,False,[])
        self.assertTrue(prova["uguali"])
        righe,_ = L.coppie(*args)
        self.assertEqual(prova["prove"][0]["gradienti"],righe["somma"])
        self.assertEqual(prima,C.ST.firma(dict(C.T.tensori_di_stato(m))))
        with self.assertRaises(RuntimeError),L.stretta():
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            raise RuntimeError()
        self.assertFalse(torch.are_deterministic_algorithms_enabled())
