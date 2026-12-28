from dataclasses import replace
from fractions import Fraction as Q
import unittest

import continuazioni_grafici as A

F = dict(apertura=set(A.G.APERTURE),pendenza=set(A.G.PENDENZE))


class Grafici(unittest.TestCase):
    def test_storico_e_seme(self):
        i = A.G.campiona("matrice/20261228/tecnica/pendenza/1704",True)
        self.assertEqual(A.G.digest_geometria(i),"23abfc0fe895b634be7655aa0bb83931782ab7b2453e6bcf725db2aae7e6851a")
        arg = ("pendenza",0,200,F,set())
        r,_ = A.ricerca(arg)
        self.assertTrue(r)
        self.assertEqual(A.ordine(r,"pendenza"),A.ordine(A.ricerca(arg)[0],"pendenza"))
        self.assertEqual(A.ordine(r,"pendenza"),A.ordine(reversed(r),"pendenza"))
        for k,y,a,b in r:
            A.coppia(a,b,"pendenza",F,[A.M.gold(a),A.M.gold(b)])

    def test_parentela_derivato_gold(self):
        a,b,c,d = A.fixture()
        with self.assertRaisesRegex(ValueError,"parentela"):
            A.registra(A.indici(a,"a"),A.indici(replace(b,stile={"font":14}),"b"))
        with self.assertRaisesRegex(ValueError,"derivato"):
            A.controlla_split("train","sviluppo")
        with self.assertRaisesRegex(ValueError,"gold"):
            A.coppia(a,b,"apertura",F,[A.M.gold(a)]*2)
        with self.assertRaisesRegex(ValueError,"fatti"):
            A.coppia(c,replace(d,A=(0,-6)),"pendenza",F,[])

    def test_modulo_opposto(self):
        a,b,*_ = A.fixture()
        s = {Q(2,3):11,Q(3,4):13}
        p = A.assegna("apertura",s)
        self.assertEqual(p,A.assegna("apertura",dict(reversed(list(s.items())))))
        self.assertEqual(set(x["parte"] for x in p.values()),set(A.PARTI))
        p["2/3"]["parte"]="fuori"
        for i in (b,replace(b,V=(1,3),P=(-2,-3))):
            with self.assertRaisesRegex(ValueError,"modulo"):
                A.train_ok(i,F,{"apertura":p})
