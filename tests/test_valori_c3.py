"""Fixture ridotte. Le sole esecuzioni complete sono quelle di inferenza nei job."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import valori_c3 as C
from valori_c3 import N, V


class Hook(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import fixture_vl as F
        cls.lm = F.decoder_nuovo()
        cls.m = F.variante("C",lm=F.decoder_nuovo(),aux_reinjection="rms").eval()
        cls.b = N.A.left_pad([N.A.pilota.esempio_c3(F.FakeProcessor("rows"),F.png(64,64,2),"Test?")])

    @torch.no_grad()
    def test_puro_ripristino_eccezione(self):
        def hooks():
            return [tuple(x._forward_hooks) for x in self.m.modules()]
        prima = hooks()
        p = C.parita(self.m,self.lm,self.b)
        self.assertEqual(p["logit_token"],p["logit_puro"])
        self.assertEqual(p["audit"]["sostituzioni"],4)
        self.assertEqual(hooks(),prima)
        self.assertEqual(self.m.config.image_value_embeds,"zero")

    @torch.no_grad()
    def test_posizione_valore_decode(self):
        ve = self.m.language_model.model.value_embeds
        ids = self.b["input_ids"]
        native = ve.forward(ids)
        pad = ids == N.PAD
        err = native.clone()
        err[pad] = 3
        for x in (err, native.roll(1,1), ve(ids)):
            with self.assertRaisesRegex(ValueError,"valori effettivi"):
                N.verifica_valori(ve,ids,x,"token")
        ref = N.prefill(self.m,self.b)
        for pol in ("zero","token"):
            with N.intervento(self.m,"111",iniziale=True,valori_patch=pol) as a:
                self.assertTrue(torch.equal(ref,N.prefill(self.m,self.b)) if pol=="zero"
                                else torch.isfinite(N.prefill(self.m,self.b)).all())
                self.assertEqual(a["politica"],pol)
                self.assertFalse(ve(ids[pad].view(1,-1)).count_nonzero())

    @torch.no_grad()
    def test_libera_cache(self):
        import fixture_vl as F
        # La fixture usa proiettori FP32 su CPU. Solo le statistiche CUDA sono sostituite.
        with patch.object(torch.cuda,"synchronize"),patch.object(torch.cuda,"reset_peak_memory_stats"), \
                patch.object(torch.cuda,"max_memory_allocated",return_value=1), \
                patch.object(torch.cuda,"max_memory_reserved",return_value=2):
            for pol in ("zero","token"):
                a = dict(blocco="I",assetto="000",politica=pol,limite=2)
                r = C.libera(self.m,F.FakeProcessor("rows"),self.b,a)
                self.assertEqual(r["g"]["prompt_ids"],self.b["input_ids"][0].tolist())
                self.assertEqual(r["audit"]["politica"],pol)
            a = dict(blocco="T",assetto="completo",politica="zero",limite=2)
            r = C.libera(self.m,F.FakeProcessor("rows"),self.b,a)
            self.assertEqual(r["audit"]["sostituzioni"],0)
            with self.assertRaisesRegex(ValueError,"B ordinario"):
                C.libera(self.m,None,self.b,dict(a,politica="token"))


class Piano(unittest.TestCase):
    def test_politica_nella_chiave(self):
        a = dict(ingresso="x",limite=3072,assetto="000",politica="zero")
        self.assertNotEqual(V.identita(a,{}),V.identita(dict(a,politica="token"),{}))

    def test_rifiuta_prefisso_contaminato(self):
        b = dict(input_ids=torch.tensor([[3,4]]), attention_mask=torch.tensor([[1,1]]))
        with self.assertRaisesRegex(ValueError,"contaminato"):
            C.M.limite_libero(b,torch.tensor([[3,4,5]]),None)

    def test_membro_e_png(self):
        vis = {f"{t}-{j:02}":dict(png=["a","b"], dimensioni=[544,544]) for t in V.S.INDICI for j in V.S.INDICI[t]}
        rows = [dict(a,ordine=j,riuso=None) for j,a in enumerate(V.S.matrice(vis))]
        self.assertEqual(len(V.seleziona(rows,vis)),72)
        for err in (dict(membro="B"),dict(immagine="png/b.png"),dict(compito="lettura")):
            copia = rows.copy()
            copia[4420] = dict(rows[4420],**err)
            with self.assertRaisesRegex(ValueError,"membro|ordine|PNG"):
                V.seleziona(copia,vis)
