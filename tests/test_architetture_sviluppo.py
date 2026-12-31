import unittest

import architetture_sviluppo as S


class Pannelli(unittest.TestCase):
    def test_solo_valori_letti_errore_astensione_e_compensazione(self):
        buono = ("<think>Calcolo.</think>\n\\boxed{-120}",True)
        sbagliato = (buono[0].replace("-120","120"),True)
        for a,b,esatto,sim,comp in (("100","220",True,-120,False),("220","100",False,120,False),
                                     ("1O0","220",False,None,False),("101","221",False,-120,True)):
            self.assertEqual(S.valuta(a,b,"-",[100,220],buono,sbagliato),dict(
                lettura=esatto,simbolico=sim,compensazione=comp,integrata=True,premesse=False))
        self.assertIsNone(S.voto_lungo(buono[0],"-120",False))
        self.assertIsNone(S.voto_lungo(buono[0]+" fine","-120",True))
        self.assertIsNone(S.voto_lungo("","-120",True))
        self.assertTrue(S.voto_breve("100","100",True))
        self.assertFalse(S.voto_breve("right","left",True))
        self.assertIsNone(S.voto_breve("right","left",False))
        self.assertIsNone(S.voto_breve("xxx","left",True))
        self.assertEqual(S.simbolico("100","220","+"),320)

    def test_abbinamenti_ciechi(self):
        tab = [dict(pos=i%16,permutata=i//16,famiglia=i) for i in range(32)]
        righe = [dict(procedura=("conteggio","urne")[j%2],id=str(j)) for j in range(16)]
        a,b = S.scegli(righe,tab)
        self.assertEqual((a,b),S.scegli(righe[::-1],tab[::-1]))
        self.assertEqual(S.Counter((x["procedura"],x["famiglia"]//16) for x in a),
                         {(t,j):4 for t in ("conteggio","urne") for j in (0,1)})
        self.assertEqual(S.Counter((x["op"],x["famiglia"]//16) for x in b),
                         {(t,j):4 for t in "+-" for j in (0,1)})
        self.assertRaises(ValueError,S.scegli,righe,tab[:-1])
        self.assertRaises(ValueError,S.separa,[[dict(png="H")]], [dict(png="H",compito="t")],{})
