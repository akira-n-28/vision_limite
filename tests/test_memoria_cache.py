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

    def test_chiave_piu_vecchia_e_confine(self):
        from sonda_cache import chiavi
        for q,a in ((1023,0),(1024,0),(1025,1),(1405,381)):
            mask = torch.arange(q+4).ge(a) & torch.arange(q+4).le(q)
            self.assertEqual(chiavi(q,False,0,len(mask),mask,False,"cpu"),(a,q))
            self.assertEqual(chiavi(q,False,a,q-a+1,None,False,"cpu"),(a,q))
            self.assertEqual(chiavi(q,True,0,q+1,None,False,"cpu"),(0,q))
            mask[a] = False
            with self.assertRaisesRegex(ValueError,"chiavi"):
                chiavi(q,False,0,len(mask),mask,False,"cpu")
            with self.assertRaisesRegex(ValueError,"chiavi"):
                chiavi(q,False,a+1,q-a,None,False,"cpu")

    @torch.no_grad()
    def test_tre_percorsi_cache_e_causalita(self):
        from diagnosi_memoria import Registro
        lm = f.violetto_piccolo(fp32_train=True)
        b = dict(input_ids=torch.tensor([[77,88,99]]))
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            ref = K.traccia(lm,b,1024,[777],K.G.Contatori(out))
            reg = Registro(out)
            res = K.percorsi(lm,b,1024,[777],(0,1,2,16),reg,ref)
            self.assertEqual(reg.n["decode"],16)
            self.assertEqual(res["causalita"]["alternativa"]["massimo"],0)
            self.assertEqual(res["punti"][0]["PC"]["massimo"],0)
            self.assertEqual(res["punti"][-1]["PL"]["massimo"],0)
            steps = [x["posizioni"][0]["locale"] for x in res["indici"] if x["via"] == "C"]
            self.assertEqual([x["valide"] for x in steps[:3]],[[0,1023],[0,1024],[1,1025]])
            self.assertEqual([x["buffer"] for x in steps[:3]],[1024]*3)
            self.assertEqual(steps[2]["offerte"],1025)
            self.assertEqual(steps[2]["assoluta"],1026)
            self.assertFalse(steps[2]["mask"])
            K.P.write_new_json(out/"prova.json",res)
            with self.assertRaisesRegex(ValueError,"prefisso/coda"):
                K.percorsi(lm,b,1024,[778],(0,16),reg,ref)

    @torch.no_grad()
    def test_sonde_anche_su_bf16_eval_e_interfacce(self):
        from diagnosi_memoria import Registro
        from test_memoria import memoria, esempio
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            for via in ("nativo","memoria","c3"):
                m = None
                if via == "nativo":
                    lm = f.violetto_piccolo()
                    b = dict(input_ids=torch.tensor([[77,88,99]]))
                else:
                    m = memoria() if via == "memoria" else f.modello()
                    for r in m.readers.values():
                        r.alpha.fill_(.5)
                    lm = m.language_model
                    item = esempio() if via == "memoria" else f.esempio(64,96,7,[22],[])
                    b = f.left_pad([item])
                try:
                    args = lm,b,32,[777]
                    ref = K.traccia(*args,K.G.Contatori(out),m)
                    res = K.percorsi(*args,(0,1,2,16),Registro(out),ref,m)
                    self.assertEqual(res["LC"],[ref["prefill"],*ref["passi"]])
                finally:
                    if m is not None:
                        m.remove_hooks()

    @torch.no_grad()
    def test_coordinate_banca_mista_e_decode_imposto(self):
        from dataclasses import replace
        from contextlib import ExitStack
        from test_memoria import variante, esempio
        m = variante("Mxyg")
        self.addCleanup(m.remove_hooks)
        for reader in m.readers.values():
            reader.alpha.fill_(.3)
            reader.u.weight.normal_(std=.2)
            reader.w.normal_(std=.1)
        a = esempio()
        b = replace(esempio(11), patches=f.esempio(96,64,7,[77],[1]).patches,
                    grids=f.esempio(96,64,7,[77],[1]).grids)
        c = esempio(10,8,64)
        d = f.processing.Example(c.input_ids,c.labels)
        x = f.left_pad([a,b,c,d])
        y = m(**x).hidden_states
        sub = m(**f.left_pad([esempio(seed=9),b,c,d])).hidden_states
        self.assertTrue(torch.equal(y[1:],sub[1:]) and torch.equal(y[0,:5],sub[0,:5]))
        self.assertFalse(torch.equal(y[0,5:],sub[0,5:]))
        rev = m(**f.left_pad([d,c,b,a])).hidden_states
        torch.testing.assert_close(y,rev.flip(0),atol=1e-5,rtol=1e-5)
        calls = []
        with ExitStack() as st:
            for r in m.readers.values():
                st.enter_context(r.u.register_forward_hook(lambda p,a,y:calls.append(a[0])))
            past = m(**x,use_cache=True).past_key_values
            bank = past._limite_bank
            self.assertEqual(bank.cells.sum(1).tolist(),[6,6,4,0])
            self.assertFalse(torch.equal(calls[0][0],calls[0][1]))
            self.assertFalse(calls[0][2,4:].any() or calls[0][3].any())
            token = torch.tensor([[44],[45],[46],[47]])
            mask = torch.cat((x["attention_mask"],torch.ones_like(token)),1)
            step = m(input_ids=token,attention_mask=mask,past_key_values=past,use_cache=True)
            self.assertIs(bank,step.past_key_values._limite_bank)
            self.assertEqual(len(calls),4)
        full = m(**dict(x,attention_mask=mask,input_ids=torch.cat([x["input_ids"],token],1)))
        torch.testing.assert_close(m.logits(step.hidden_states),m.logits(full.hidden_states[:,-1:]),
                                   atol=1e-4,rtol=0)
