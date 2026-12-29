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

class Matematica(unittest.TestCase):
    def test_solo_modulo_selezionato_ripristino_e_errore(self):
        import backward_matematica as M
        class Att(torch.nn.Module):
            def forward(self,x):
                self.flag = M.backend()
                return torch.nn.functional.scaled_dot_product_attention(x,x,x)
        x = torch.randn(2,2,7,8,requires_grad=True)
        a,b = Att(),Att()
        prima = M.backend()
        obs = {}
        with M.circoscritta({"a":a},osservati=obs):
            y = a(x)
            b(x)
            self.assertEqual(M.backend(),prima)
            y.sum().backward()
        self.assertEqual(prima,b.flag)
        self.assertEqual([k for k,v in a.flag.items() if v],["math"])
        self.assertEqual(list(obs),["a"])
        with self.assertRaises((RuntimeError,IndexError)),M.circoscritta({"a":a}):
            a(torch.ones(()))
        self.assertEqual(prima,M.backend())
        self.assertFalse(a._forward_hooks or a._forward_pre_hooks)

    def test_interpolazione_antialias_e_gradiente(self):
        import backward_matematica as M
        for forma in ((5,8),(2,3)):
            eventi = []
            x = torch.randn(1,8,4,4,dtype=torch.double,requires_grad=True)
            with M.interpolazione(eventi):
                y = torch.nn.functional.interpolate(x,size=forma,mode="bilinear",align_corners=False,antialias=True)
                dy = torch.randn_like(y)
                y.backward(dy)
            r = M.isola_interpolazione(eventi[0])
            self.assertLess(r["uscita_fp64"]["massimo"],1e-13)
            self.assertLess(r["gradiente_fp64"][0]["massimo"],1e-13)
            self.assertEqual(len(set(r["repliche"])),1)
            self.assertGreater((M.bilineare(x,dy)[1]-x.grad*2).norm(),.1)

    def test_torre_senza_decoder(self):
        import test_calibrazione as C
        import backward_matematica as M
        F = C.F
        m = F.variante("A", lm=F.decoder_nuovo(), vision=F.siglip_piccolo().bfloat16(),
                       vision_feature_block=24, vision_precision="bf16", projector_input_norm="layernorm-affine")
        self.addCleanup(m.remove_hooks)
        m.set_projector_matmul("bf16")
        cfg = C.ricetta.config_trainer(C.S.specifica("diretto","R2","a"*64))
        st = C.ST.Stato(C.T,m,cfg,"cpu")
        prima = M.backend()
        prova = M.esamina(C.T,st,[C.batch(C.piccoli()[::3])]*4,[.25]*4,lambda *a:None,[],lambda *a:None,None)
        self.assertTrue(prova["ok"])
        self.assertEqual(len(prova["siti"]),25)
        self.assertEqual(prima,M.backend())


class Decisione(unittest.TestCase):
    def test_nessun_permesso_r2_se_scarto_e_rifiuto_prova_incompleta(self):
        import calibrazione_job as J
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d,patch.object(J,"verifica_stretta"):
            out = Path(d)
            self.assertRaises(ValueError,J.decisione,out,"test")
            for n in ("diretto-R2","memoria-R0"):
                J.P.write_new_json(out/(n+"-math.json"),dict(ok=False))
            self.assertEqual(list(J.decisione(out,"test")["permessi"]),["memoria-R0","memoria-R1"])
            J.P.write_new_json(out/"c3-R2-math.json",dict(ok=True))
            self.assertRaises(FileNotFoundError,J.decisione,out,"test")
