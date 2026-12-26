from fractions import Fraction as Q
import unittest

from limite_vl import derivazioni_c3 as L


class Derivazioni(unittest.TestCase):
    def setUp(self):
        k = dict(tipo="apertura",operazione="prodotto",valori=dict(lettura=["1","5"],algebra=["12","14"]))
        fatti = ("f is a parabola with vertex A(4, -3) that also passes through R(6, {}). "
                 "g is a line through K(-6, -5) and N(-3, -2).")
        self.t,self.f = [L.soluzione(fatti.format(y),k,m) for y,m in zip([1,5],"AB")]
        self.esempio = ("a = (1 - (-3))/(6 - (4))^2 = 2, so f(x) = (2)(x - (4))^2 + (-3).\n"
                        "m = (-2 - (-5))/(-3 - (-6)) = 1, c = -5 - (1)(-6) = 1, so g(x) = (1)x + (1).\n"
                        "Setting f(x) = g(x) gives (2)x^2 + (-17)x + (28) = 0, discriminant 65 > 0.\n"
                        "By Vieta, product = (28)/(2) = \\boxed{14}")

    def item(self,testo,eos=True):
        return L.deriva(dict(testo=testo,eos=eos,passi=100),self.t,self.f,"apertura")

    def test_cambio_e_termine_comune(self):
        r = self.item(self.esempio)
        self.assertEqual(list(r["stadi"].values()),["testo","figura","figura","entrambe"]+["figura"]*4)
        self.assertFalse(r["coerenza"]["a_calcolato"])
        self.assertTrue(r["coerenza"]["a_propagato"])
        self.assertTrue(r["coerenza"]["finale_da_polinomio"])

    def test_proporzionale_errore_propagato(self):
        r = self.item(self.esempio.replace("(2)x^2 + (-17)x + (28)","(-4)x^2 + (34)x + (-56)"))
        self.assertTrue(r["coerenza"]["polinomio_da_funzioni"])
        self.assertEqual(r["stadi"]["polinomio"],"figura")
        err = self.esempio.replace("= 2, so f(x) = (2)","= 3, so f(x) = (3)").replace(
            "(2)x^2 + (-17)x + (28)","(3)x^2 + (-25)x + (44)").replace("(28)/(2)","(44)/(3)").replace("14","44/3")
        r = self.item(err)
        self.assertEqual(r["stadi"]["coefficiente"],"nessuna")
        self.assertTrue(r["coerenza"]["polinomio_da_funzioni"] and r["coerenza"]["viete_da_polinomio"])

    def test_costante_senza_effetto_somma(self):
        co = L.coerenza(tuple(map(Q,(1,2,7))),dict(f=(Q(1),Q(3),Q(4)),g=(0,1,1)),"somma",Q(-2),Q(-2))
        self.assertFalse(co["costante"])
        self.assertTrue(co["lineare"] and co["finale_da_polinomio"])

    def test_ambiguo_troncato(self):
        r = self.item(self.esempio+"\na = (5 - (-3))/(6 - (4))^2 = 2")
        self.assertEqual(r["stadi"]["coefficiente"],"illeggibile")
        r = self.item("a = (1 - (-3))/(",False)
        self.assertEqual(r["stadi"]["dato"],"testo")
        self.assertEqual(r["stadi"]["polinomio"],"assente")
        self.assertFalse(r["eos"])

    def test_divergenza_e_troncamento(self):
        self.assertIsNone(L.divergenza([1,2],[1,2]))
        self.assertEqual(L.divergenza([1,2],[1,3]),[2,2,3])
        g = dict(testo=r"\boxed{3}",token_ids=[5]*10,token_generati=10,eos=False,passi=10)
        z = L.esito(g,dict(operazione="somma",valori=dict(algebra=["3","4"])),"A")
        self.assertTrue(z["corretto"] and not z["con_eos"])
        self.assertEqual(z["ripetizioni"],2)
        self.assertEqual(z["frazione"],2/3)
