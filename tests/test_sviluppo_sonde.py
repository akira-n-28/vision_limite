import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import fixture_vl as f
import sviluppo_esiti as E
import sviluppo_sonde as Z
from test_rms_sonde import copia, esempio

EOS = E.PR.EOS_ID


def esempio_g(s,eos=True):
    return dict(testo=s,passi=2,eos=eos,arresto="eos" if eos else "limite",
                token_ids=[12,EOS if eos else 14],token_generati=2-int(eos))


class Esiti(unittest.TestCase):
    def test_polarita_lunghezze_segno_eos(self):
        for v,segno in (([[[1,2,1],[7,2]],[[5,2,1],[1,1]]],1),
                        ([[[5,2,1],[1,1]],[[1,2,1],[7,2]]],-1)):
            r = E.contrasto(v,[[12,21,EOS],[21,EOS]])
            self.assertEqual(r["medio"],5.5*segno)
            self.assertEqual(r["eos"]["medio"],.5*segno)
            self.assertEqual(r["doppia"],segno==1)
        self.assertEqual(E.scarto([1,2],[0,2])["avvio"],.5)
        for eos in (True,False):
            E.arresto(esempio_g("1",eos),2)
        with self.assertRaises(ValueError):
            E.arresto(esempio_g("1",False),3)

    def test_scorer(self):
        a,b = [dict(operazione="somma",ordinata=x) for x in ("-3","3")]
        def pair(x,y):
            return E.coppia({},"ordinata",[E.correggi(esempio_g(s),u,"ordinata",v)
                                          for s,u,v in ((x,a,b),(y,b,a))],None)
        self.assertTrue(pair("−3","3")["entrambe"])
        self.assertTrue(pair("3","-3")["invertita"])
        self.assertTrue(pair("2","2")["invariata"])
        self.assertFalse(pair("?","3")["leggibili"])
        self.assertFalse(E.correggi(esempio_g("3",False),b,"ordinata",a)["successo"])
        s = "f is a parabola with vertex P(3, 3) that also passes through W(1, -5). g is a line through "
        a["fatti"] = s+"A(0, 6) and U(2, 0)."
        for x,ok in (("U(2, 0) and A(0, 6).",True),("A(0, 6)",False)):
            self.assertEqual(E.correggi(esempio_g(s+x),a,"estrazione",b)["successo"],ok)

    def test_mancanze(self):
        r = dict(id="x",cella="rc",passo=512,compito="ordinata",modo="greedy")
        y = dict(**r,richiesta=r)
        for err in ([],[y,y],[dict(y,cella="oc")],[dict(y,richiesta=dict(r,id="y"))]):
            with self.assertRaises(ValueError):
                E.copertura([r],err)

    @torch.no_grad()
    def test_regimi(self):
        m,cfg = copia()
        self.addCleanup(m.remove_hooks)
        m.eval()
        b = Z.G.generation.left_pad([esempio(8)])
        b["input_ids"][0,-2:] = torch.tensor([151665,151666])
        ids = [12,EOS]
        with patch.object(Z.G,"cuda",lambda b:b), Z.S.T.prodotti_in_valutazione(m,cfg), \
                patch.object(torch.cuda,"synchronize",lambda:None), tempfile.TemporaryDirectory() as d:
            ref = Z.pieno(m.language_model,b,ids,False,True)
            self.assertEqual(Z.pieno(m,b,ids,True,True),ref)
            with Z.R.S.apertura(m,.2):
                self.assertNotEqual(Z.pieno(m,b,ids,True,True),ref)
            r = dict(id="x",cella="rc",passo=512,compito="ordinata",modo="greedy",
                     prompt=b["input_ids"][0].tolist(),limite=4)
            reg = Z.Registro(Path(d),[r],"rc")
            try:
                Z.libera(m,SimpleNamespace(tokenizer=f.FakeTokenizer()),b,r,reg)
                with self.assertRaises(ValueError):
                    reg.prenota(r)
            finally:
                reg.f.close()
                reg.lib.close()

    def test_scambiato(self):
        from sviluppo_piano import verifica_lotto
        a,b = [dict(operazione="somma",gold=v) for v in ("2","3")]
        for s,fonte in (("2","testo"),("3","grafico"),("4","altro"),("?","illeggibile")):
            v = E.correggi(esempio_g(s),a,"scambiato",b)
            self.assertEqual(v["fonte"],fonte)
            self.assertNotIn("successo",v)
        self.assertEqual(E.correggi(esempio_g("2",False),a,"scambiato",b)["fonte"],"limite")
        x = dict(pixel_values=torch.ones(2),spatial_shapes=torch.tensor([1,2]),pixel_attention_mask=torch.ones(2),
                 attention_mask=torch.ones(3),memory_layout=torch.tensor([2,-1,0]),input_ids=torch.tensor([2,3,4]))
        y = dict(x,pixel_values=torch.zeros(2),input_ids=torch.tensor([1]))
        z = dict(x,pixel_values=y["pixel_values"])
        verifica_lotto(z,x,y)
        for k in z:
            with self.assertRaises(ValueError):
                verifica_lotto(dict(z,**{k:z[k]+1}),x,y)
