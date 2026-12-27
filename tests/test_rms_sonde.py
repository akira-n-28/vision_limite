"""Forme ridotte con vero decoder e torre della fixture."""
from unittest.mock import patch
from types import SimpleNamespace
import unittest

import torch

import fixture_vl as f
from test_memoria import esempio
import rms_sonde as Q
from rms_sonde import A, G, S, T, EOS_ID


def copia():
    m = f.variante("A",lm=f.decoder_nuovo(),vision=f.siglip_piccolo().bfloat16(),vision_precision="bf16",
                   vision_token_rows=False,memoria=list(A.memoria.SITI),projector_input_norm="layernorm-affine")
    m.train()
    m.vision.eval()
    m.set_projector_matmul("bf16")
    G.parametri(m)
    r = A.bozza("memoria","fixture",f.riferimento()["corpus"],f.riferimento()["modello"]["adapter_iniziale"])
    return m, T.valida_config(A.ricetta.config_trainer(r))


class Sonde(unittest.TestCase):
    def test_polarita_e_shift(self):
        x,y = torch.tensor([4.,1.,0.]), torch.tensor([1.,3.,0.])
        for a,b,v in ((x,y,5.),(y,x,-5.),(x,x,0.)):
            r = Q.orienta(S.contrasto(a,b,[0,1]),[0,1])
            self.assertEqual((r["M"],r["doppia"],r["argmax_doppio"]),(v,v>0,v>0))
        ids = [1,2,3]
        h = torch.eye(4)[[0,1,2,3,0]][None]*40
        self.assertEqual(Q.Z.allineati(h,2,ids,lambda v:v)[0],[0.]*3)
        self.assertTrue(all(v>30 for v in Q.Z.allineati(h.roll(1,1),2,ids,lambda v:v)[0]))
        with self.assertRaises(ValueError):
            Q.Z.allineati(h,1,ids,lambda v:v)

    @torch.no_grad()
    def test_banco_ordinate_greedy(self):
        m,cfg = copia()
        self.addCleanup(m.remove_hooks)
        reg = SimpleNamespace(prenota=lambda **kw:None,greedy=lambda k:None,eseguiti=0)
        a,b = [G.generation.left_pad([esempio(8,i)]) for i in (0,1)]
        plan = dict(testo=[dict(id="x",famiglia="f",ids=[14]*16+[EOS_ID])])
        y = dict(ij=[0,1],n=8,q=7,t=8,target=[[20,21,EOS_ID],[22,EOS_ID]],ab=[20,22],
                 lettera="M",segno=True)
        cache = {}
        m.eval()
        with patch.object(G,"cuda",lambda b:b), T.prodotti_in_valutazione(m,cfg), A.memoria.calibrazione(m,"rms"):
            Q.interferenza(m,plan,[a],0,reg,cache)
            with S.apertura(m,-.25):
                Q.interferenza(m,plan,[a],416,reg,cache)
                self.assertEqual(Q.numeri(m,y,[a,b],reg)["interi"]["A"]["valori"][0]["lunghezza"],3)
                with self.assertRaises(ValueError):
                    Q.numeri(m,dict(y,q=8),[a,b],reg)
                with patch.object(torch.cuda,"synchronize",lambda:None):
                    a["input_ids"][0,-2:] = torch.tensor([151665,151666])
                    g = Q.greedy(m,SimpleNamespace(tokenizer=f.FakeTokenizer()),a,reg,0)
                    self.assertEqual(g["passi"],reg.eseguiti)
        self.assertTrue(all(r.alpha.item()==0 for r in m.readers.values()))
