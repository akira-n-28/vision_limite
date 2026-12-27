"""Controprova indipendente del confronto cache, con il decoder ridotto."""
from pathlib import Path
import tempfile
import unittest

import torch

import fixture_vl as f
import memoria_cache as K


class Riscontro(unittest.TestCase):
    @torch.no_grad()
    def test_scambio_nativo_e_contatori(self):
        m = f.modello()
        self.addCleanup(m.remove_hooks)
        lm = f.violetto_piccolo(fp32_train=True)
        b = K.generation.left_pad([f.esempio(64,96,7,[22],[])])
        features = m.encode_images(b["pixel_values"],b["pixel_attention_mask"],b["spatial_shapes"])
        with tempfile.TemporaryDirectory() as d:
            cont = K.G.Contatori(Path(d))
            params = b,30,[777,2,3],cont
            prior = lm.model(input_ids=b["input_ids"],use_cache=False).last_hidden_state
            with K.ingresso_nativo(lm,features,m.vision_token_embeds):
                r = K.traccia(lm,*params)
            s = K.traccia(m.language_model,*params,m)
            self.assertTrue(K.identici(r,s))
            self.assertEqual((cont.decode,cont.prefill,cont.passi),(32,4,0))
            with K.ingresso_nativo(lm,-features,m.vision_token_embeds):
                self.assertFalse(K.identici(s,K.traccia(lm,*params)))
            with self.assertRaises(ValueError), K.ingresso_nativo(lm,features[:-1],m.vision_token_embeds):
                K.traccia(lm,*params)
            self.assertTrue(torch.equal(prior,lm.model(input_ids=b["input_ids"],use_cache=False).last_hidden_state))

    def test_criteri_separati(self):
        tol = {"nativo":.125,"extra":.0625}
        native = [{"confronto":{"rms":.05}}]
        z = {"testo":128,"totale":520,"confronto":{"rms":.3},"iniziale":"a"}
        match = {128:{"totale":520,"passi":[z["confronto"]],"prefill":{"sha":["x","a"]}}}
        with self.assertRaisesRegex(ValueError,"cache candidato"):
            K.G.valuta_cache(tol,native,[z],None)
        state = K.G.valuta_cache(tol,native,[z],match)
        self.assertFalse(state["criterio_originario"])
        self.assertEqual(state["esito"],"inconcludente")
        with self.assertRaisesRegex(ValueError,"appaiato"):
            K.G.valuta_cache(tol,native,[dict(z,iniziale="b")],match)
        with self.assertRaisesRegex(ValueError,"appaiato"):
            K.G.valuta_cache(tol,native,[dict(z,confronto={"rms":.01})],match)
        z["confronto"]["rms"] = .113
        with self.assertRaisesRegex(ValueError,"cache candidato"):
            K.G.valuta_cache(tol,native,[z],match)
        z["confronto"]["rms"] = .11
        self.assertEqual(K.G.valuta_cache(tol,native,[z],None)["esito"],"conforme")
        with self.assertRaisesRegex(ValueError,"testuale"):
            K.G.valuta_cache(tol,[{"confronto":{"rms":.13}}],[z],match)

    def test_sintetico_senza_update(self):
        b = K.G.forma_sintetica()
        self.assertEqual(b["pixel_values"].shape,(8,1600,768))
        self.assertTrue(b["pixel_attention_mask"].all())
        self.assertEqual(K.G.train_utils.token_supervisionati(b["labels"]),1600)
        self.assertEqual(b["memory_layout"].tolist(),[[3,290,0]]*8)
        self.assertEqual(b["input_ids"].shape,(8,290))

    def test_origine_e_prefisso(self):
        with self.assertRaisesRegex(ValueError,"sorgenti CPU"):
            K.A.verifica_rientro("x",["33551","33553"],None)
        ids = torch.tensor([[42,5]])
        with self.assertRaisesRegex(ValueError,"prefisso"):
            K.completa(ids,1,[3])
        a,b = K.completa(ids,9,[1,2,3])
        self.assertEqual(a.tolist(),[[42,5,1,2,3,1,2,3,1]])
        self.assertEqual(b.shape,(1,16))
        self.assertEqual(b[0,0],2)
