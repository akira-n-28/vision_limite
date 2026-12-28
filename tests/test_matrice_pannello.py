from dataclasses import replace
from fractions import Fraction as Q
import unittest

import matrice_pannello as M

FREQ = {"apertura":set(M.G.APERTURE),"pendenza":set(M.G.PENDENZE)}


class Pannello(unittest.TestCase):
    def test_pendenza(self):
        a = M.G.Istanza((-3,-3),(1,1),(0,6),(4,-6))
        b = replace(a,B=(4,-5))
        t = "pendenza"
        M.coppia(a,b,t,FREQ,M.SENSIBILE[t])
        self.assertEqual(M.gold(a),dict(somma="-18",prodotto="-27"))
        self.assertEqual(M.gold(b),dict(somma="-17",prodotto="-27"))
        for altro,regola in [(replace(b,A=(0,5)),M.SENSIBILE[t]),(b,M.SENSIBILE["apertura"])]:
            with self.assertRaises(ValueError):
                M.coppia(a,altro,t,FREQ,regola)

    def test_apertura(self):
        a = M.G.Istanza((1,-3),(-2,6),(-2,-5),(1,1))
        b = replace(a,P=(-2,3))
        M.coppia(a,b,"apertura",FREQ,M.SENSIBILE["apertura"])
        self.assertEqual(M.gold(a),dict(somma="4",prodotto="-1"))
        self.assertEqual(M.gold(b),dict(somma="5",prodotto="-2"))
        self.assertEqual(b.a,Q(6,9))
        with self.assertRaises(ValueError):
            M.coppia(a,b,"apertura",dict(FREQ,apertura=FREQ["apertura"]|{Q(2,3)}),M.SENSIBILE["apertura"])

    def test_ordine(self):
        for t in M.TIPI:
            for n in (4,16,32):
                self.assertEqual(sum(M.posizione(t,j,"sviluppo") for j in range(n)),n//2)
