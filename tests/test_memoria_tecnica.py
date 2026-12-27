"""Contatori, guardie e biforcazione su fixture Mac. Nessuna risorsa Slurm."""
from contextlib import ExitStack
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import torch

import fixture_vl as f
import memoria_cpu as A
import memoria_gpu as G
from test_memoria import esempio


class Tecnica(unittest.TestCase):
    def test_verifica_estremi_soglie(self):
        def lotti(t):
            return [dict(tipo=t,passo=j,larghezza=j+1,patch=8,patch_totali=12,padding=2,
                         padding_patch=1,accessi=j*2,rettangolo=j*4,denominatore=5,
                         segmenti={"Q":5},quote={"Q":1.}) for j in range(3)]
        tab = A.profilo(sum([lotti(t) for t in set(A.CICLO)],[]))
        self.assertEqual(A.estremi({"memoria":tab})["scelti"],[2,0])
        with tempfile.TemporaryDirectory() as d:
            c = G.Contatori(Path(d))
            with self.assertRaises(ValueError):
                c.prenota(decode=33)
            with self.assertRaises(ValueError):
                c.prenota(passi=65)
        with self.assertRaises(ValueError):
            A.autorizza({"scena":"train"},0,["tecnica"])
        with self.assertRaises(ValueError):
            A.autorizza({},-1,[])

    def test_bivio_su_fixture(self):
        r = A.bozza("memoria","fixture",f.riferimento()["corpus"],f.riferimento()["modello"]["adapter_iniziale"])
        cfg = A.T.valida_config(A.ricetta.config_trainer(r))
        lm = f.decoder_nuovo()
        m = f.variante("A",lm=lm,vision=f.siglip_piccolo().bfloat16(),vision_precision="bf16",
                       vision_token_rows=False,memoria=list(A.memoria.SITI),projector_input_norm="layernorm-affine")
        self.addCleanup(m.remove_hooks)
        m.train()
        m.vision.eval()
        m.set_projector_matmul("bf16")
        G.parametri(m)
        es = [esempio(6,i,64) for i in range(8)]
        for e in es:
            e.labels[-1] = 15
        b = A.T.collate(es)
        lotti = [dict(tipo=t,serie=j) for j in range(3) for t in A.CICLO]
        with tempfile.TemporaryDirectory() as d, ExitStack() as st:
            # La sola testa usa le prime 64 righe per tenere piccola la CE.
            st.enter_context(patch.object(lm,"_softcapped_logits",
                lambda x: x.float()@lm.get_input_embeddings().weight[:64].float().T))
            for obj,name,fn in [(G,"ora",time.monotonic),(G,"memoria",lambda:{}),(G,"cuda",lambda b:b),
                                (A,"tecnico_cpu",lambda *a:b),(torch.cuda,"reset_peak_memory_stats",lambda:None),
                                (torch.cuda,"get_rng_state",torch.get_rng_state),
                                (torch.cuda,"set_rng_state",torch.set_rng_state)]:
                st.enter_context(patch.object(obj,name,fn))
            real = A.T.costruisci_ottimizzatore
            st.enter_context(patch.object(A.T,"costruisci_ottimizzatore",lambda c,p,t,d:real(c,p,t,"cpu")))
            cont = G.Contatori(Path(d))
            G.copia(None,Path(d),m,None,cfg,"fixture",lotti,list(map(A.C.impronta,lotti)),cont,es[:2])
            self.assertEqual(cont.passi,32)
            x = A.leggi(Path(d)/"passi-fixture.jsonl")
            self.assertEqual(len(x),34)
            self.assertEqual([s["lotto"] for s in x[16:25]],[s["lotto"] for s in x[25:]])
            self.assertEqual(x[0]["lr"]["normuon"],.006/410)
            self.assertTrue(all(s["lr"]["adamw"]==.0005 for s in x[25:33]))
            print(A.leggi_json(Path(d)/"esito-fixture.json")["apertura"])
