import unittest

import pilota1_addestramento as T
from limite_vl import architetture as A, ricetta


class Specifiche(unittest.TestCase):
    def test_tratti_origini_piani_e_rifiuti(self):
        tot = 0
        for r in A.prospetti():
            A.valida(r)
            self.assertRaises(ValueError,ricetta.valida_ricetta,r)
            m = r["modello"]
            ricetta.controlla_memoria(m)
            self.assertEqual(T.matrici_adapter(m["rami_ausiliari"],m.get("memoria",()),
                             m.get("coordinate_chiavi")),r["addestramento"]["ottimizzatore"]["normuon"]["tensori"])
            i,j = r["intervallo"]
            tot += j-i+1
            g = r["genitore"]
            for change in (dict(genitore=dict(g,passo=2048)),dict(attivo=True),dict(via="x"),
                           dict(piano=dict(r["piano"],seme=0))):
                self.assertRaises(ValueError,A.valida,dict(r,**change))
        self.assertEqual(tot,65280)
        for v,f in (("Mxyg-B","A"),("Mxyg-C","B"),("Mxyg-C","A")):
            self.assertRaises(ValueError,A.specifica,v,f)
        self.assertEqual(A.genitore("Mxyg-B","C")["variante"],"Mxyg-B")
        for f in "BC":
            self.assertEqual(A.genitore("Mxyg-"+f,f)["variante"],"M0")
