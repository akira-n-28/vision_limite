"""Percorso comune su miniature CPU, senza usare gli snapshot o i run."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import torch

import fixture_vl as f
import test_matrice_valutazione as F
import batteria_origini as O
import batteria_inferenza as B
from batteria_inferenza import I


class Inferenza(unittest.TestCase):
    def test_scambio(self):
        raw,*args = F.dati()
        rows = list(I.richieste(*args))
        a,b = [r for r in rows if r["compito"]=="ordinata" and r["modello"]=="c3" and r["id"]=="x"]
        self.assertEqual(I.contratto(a),I.contratto(b))
        c = a["cella"]
        a["checkpoint"] = c+"/passo-008192"
        slot = dict(slot=a["checkpoint"],job=O.ORDINE[c],via="c3",supervisione="compatta")
        O.controlla_slot(c,slot,a)
        with self.assertRaises(ValueError):
            O.controlla_slot(c,dict(slot,job=O.ORDINE[b["cella"]]),a)
        for alterate in (rows[:-1],rows+[rows[0]]):
            with self.assertRaises(ValueError):
                I.copertura(rows,alterate)
        proc = F.proc(False)
        lotto,d = I.prepara(proc,a,raw,[96,64],10000)
        dig = B.impronte(lotto)
        lotto["input_ids"][0,0] += 1
        with self.assertRaisesRegex(ValueError,"lotto CPU"):
            B.genera(None,None,proc,a,lotto,dig,False)

    def test_cache(self):
        B.vuota(None)
        B.vuota(SimpleNamespace(get_seq_length=lambda:0))
        for n,b in [(1,None),(0,object())]:
            with self.assertRaisesRegex(ValueError,"cache non vuota"):
                B.vuota(SimpleNamespace(get_seq_length=lambda:n,_limite_bank=b))

    def test_quattro_vie(self):
        raw,*args = F.dati()
        rows = list(I.richieste(*args))
        # Due soli passi tecnici per miniatura. I limiti reali passano dal confine inoltra.
        comune = I.pilota.genera
        for via,t,k in (("c3","ordinata",64),("diretto","estrazione",128),
                        ("memoria","integrata",3072),("puro","esatto",3072)):
            with self.subTest(via=via):
                r = next(r for r in rows if (r["modello"],r["compito"]) == (via,t))
                p = F.proc(via=="memoria")
                p.tokenizer.decode = lambda ids,**kw: str(ids)
                opts = {} if via=="c3" else dict(vision_aux=[],aux_reinjection="diretta")
                if via=="memoria":
                    opts.update(memoria=[3,15,27,39],scala_lettori="rms",vision_token_rows=False)
                if via=="puro":
                    m = f.violetto_piccolo()
                else:
                    m = f.modello(**opts).eval()
                    m.language_model.to(torch.bfloat16)
                def breve(model,batch,vis,limite,tok):
                    self.assertEqual((vis,limite),(via!="puro",k))
                    return comune(model,batch,vis,2,tok)
                try:
                    b,d = I.prepara(p,r,None if via=="puro" else raw,[96,64],10000)
                    with patch.object(I.pilota,"genera",breve), patch.object(torch.cuda,"synchronize"):
                        obs = B.Osservatore()
                        for sonda in (True,False):
                            g,z = obs.chiamata(m,p,r,b,sonda)
                            self.assertEqual(z["argmax"],g["token_ids"][0])
                            self.assertEqual(z["lunghezza"],0)
                            self.assertEqual(z["passi"],2)
                finally:
                    if via!="puro":
                        m.remove_hooks()
                        m.language_model.float().train()
