"""Prove ridotte senza installazione CUDA né accesso agli artefatti."""
import unittest
from unittest.mock import patch

import torch

import normuon_confronto as C


class Confronto(unittest.TestCase):
    def test_flag_ripristina_anche_split_k_su_eccezione(self):
        originale = C.stato()
        try:
            for stato in ((True,True), (False,False), (False,True)):
                C.MAT.allow_bf16_reduced_precision_reduction = stato
                with self.assertRaisesRegex(RuntimeError, "sonda"):
                    with C.riduzioni():
                        self.assertEqual(C.stato(), (False, stato[1]))
                        raise RuntimeError("sonda")
                self.assertEqual(C.stato(), stato)
        finally:
            C.MAT.allow_bf16_reduced_precision_reduction = originale

    def test_rami_e_rifiuto_quadrato_corrotto(self):
        for i, shape in enumerate(((256,10), (32,64), (32,32))):
            x = C.fixture(shape, i, "cpu")
            with patch.object(C.M, "polar_express", C.esplicito):
                self.assertTrue(C.generale(x,"quadrato")["ok"])
                def falsifica(a):
                    y = C.quadrato(a)
                    y[0,0] *= 2
                    return y
                falso = C.N.confronto_per_operazione(C.M,x,quadrato=falsifica)
                self.assertFalse(falso["ok"])
                self.assertFalse(falso["esiti"]["A @ A"])

    def test_gradiente_nullo_assente_quasi_nullo(self):
        self.assertEqual(C.contatori("cpu"), [2,1])

    def test_pesi_e_differenze_appaiate(self):
        x = [{k: [float(i+j) for j in range(24)] for i,k in enumerate(C.MODI)}]*6
        s = C.aggrega(x, {v:[1]*6 for v in C.COD["passi_pesi"]})
        self.assertAlmostEqual(s["totali_s"]["quadrato-riduzioni"]["mediana"], 6*65.28)
        self.assertEqual(s["vie_ms"]["C3"]["riduzioni-storico"]["positivi"],24)

    def test_politica_nello_step_replica_ripristino_e_stato(self):
        originale = C.stato()
        try:
            C.MAT.allow_bf16_reduced_precision_reduction = (True,True)
            for politica in (None, C.M.RIDUZIONI_FP32):
                p = torch.ones(256,10)
                p.grad = C.fixture(p.shape, 0, "cpu")
                opt = C.M.NorMuon([p], politica=politica)
                with C.N.Cattura(C.M).attiva() as cap:
                    opt.step()
                c, = cap.chiamate
                self.assertEqual(c["backend_bf16"],(politica is None,True))
                self.assertEqual(C.stato(),(True,True))
                with C.N.replica(c):
                    self.assertEqual(C.stato(),c["backend_bf16"])
                    self.assertTrue(c["U"].equal(C.M.polar_express(c["G_tilde"])))
                self.assertEqual(C.stato(),(True,True))
                sd = opt.state_dict()
                g, = sd["param_groups"]
                self.assertEqual("polar_express" in g,politica is not None)
                opt.load_state_dict(sd)
                for valore in ("alterata", None if politica else C.M.RIDUZIONI_FP32):
                    g = dict(sd["param_groups"][0])
                    if valore is None:
                        del g["polar_express"]
                    else:
                        g["polar_express"] = valore
                    self.assertRaises(ValueError,opt.load_state_dict,dict(sd,param_groups=[g]))
                with patch.object(C.M,"polar_express",side_effect=ArithmeticError):
                    self.assertRaises(ArithmeticError,opt.step)
                self.assertEqual(C.stato(),(True,True))
        finally:
            C.MAT.allow_bf16_reduced_precision_reduction = originale
