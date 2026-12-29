import unittest

import continuazioni_dati as B
import continuazioni_profondi as P


class Profondi(unittest.TestCase):
    def test_intermedio_alterato_a_conclusione_invariata(self):
        r = B.esempio_fixture("statistica","trasferimento")
        P.verifica(r)
        with self.assertRaises(ValueError):
            P.verifica(dict(r,reasoning_content=r["reasoning_content"].replace("296","295")))

    def test_sistema_indeterminato_due_medie_ignote(self):
        r = B.esempio_fixture("statistica","iniziale")
        with self.assertRaises(ValueError):
            P.verifica(dict(r,domanda=r["domanda"].replace("Green averages 40","Green averages an unknown amount")))

    def test_intersezione_impossibile(self):
        r = B.esempio_fixture("cammini","incomparabili")
        P.verifica(r)
        with self.assertRaises(ValueError):
            P.verifica(dict(r,reasoning_content=r["reasoning_content"].replace("overlap is 0","overlap is 1")))

    def test_bordi_ordine_rotazione_scambio_assi_escluso(self):
        self.assertEqual(P.dp(0,8),1)
        self.assertEqual(P.dp(3,0,[(1,0)]),0)
        self.assertEqual(P.dp(5,6,[(1,1),(1,4)]),462-252-75+30)
        for p in [(0,0),(6,8)]:
            self.assertEqual(P.dp(6,8,[p]),0)
        used = set()
        B.fixture_scienza(used)
        h = P.impronta(["cammini",P.canonica(8,6,(5,3),(4,4))])
        with self.assertRaises(ValueError):
            B.A.registra(used,{"testo/"+h})

    def test_normalizzazione_equipes(self):
        r = B.esempio_fixture("statistica","iniziale")
        def permuta(s):
            return s.replace("Green","Z").replace("Red","Green").replace("Z","Red")
        self.assertEqual(P.verifica(r),P.verifica(dict(r,domanda=permuta(r["domanda"]),
                                                      reasoning_content=permuta(r["reasoning_content"]))))
