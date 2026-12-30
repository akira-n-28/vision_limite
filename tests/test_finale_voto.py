import unittest

import finale_voto as F
from test_continuazioni_contratto import Tok


class Voto(unittest.TestCase):
    def voto(self, t, eos=True, gold="1/2"):
        ids = list(map(ord,t))+[151643]*eos
        g = dict(testo=t,token_ids=ids,eos=eos,arresto="eos" if eos else "limite",
                 token_generati=len(t),passi=len(ids))
        o = F.osserva(Tok(),g,"Find x.",len(ids))
        v = F.valuta(Tok(),g,o,dict(compito="testo/sistema",risposta=F.I.B.box(gold),
                                     reasoning_content="x = 1/2.",domanda="Find x."))
        return o,v

    def test_tag_frazioni_segni_stop(self):
        for t in (r"\boxed{1/2}",r"<think>\boxed{3}</think>\[\boxed{\dfrac{ 2 }{4}}.\]",
                  r"Therefore, from 3 to 7, the answer is \(\boxed{-1/-2}\).",
                  r"The smaller root is 3. The answer is 2/4. \boxed{1/2}"):
            o,v = self.voto(t)
            self.assertTrue(v["univoco"], t)
            self.assertEqual(self.voto(t,gold="7")[0],o)
            _,lim = self.voto(t,False)
            self.assertTrue(lim["visibile_limite"] and not lim["esterno"])
        for t in (r"<think>\boxed{1/2}</think>",r"\boxed{1/2}\boxed{1/2}",r"</think>\boxed{1/2}",
                  r"\boxed{\frac{1}{2}",r"\boxed{1/0}",r"\boxed{1/2+0}",r"\boxed{1234567890123}",
                  r"<think><think></think>\boxed{1/2}",r"\boxed{1/2}\boxed"):
            self.assertIsNone(self.voto(t)[0]["riquadro"],t)
        self.assertEqual(self.voto(r"\boxed{-\frac{3}{6}}")[0]["riquadro"],"-1/2")

    def test_rettifica_e_indeterminato(self):
        for t in (r"\boxed{1/2}. Actually, the answer is 3.",r"The result is 4. \boxed{1/2}"):
            o,v = self.voto(t)
            self.assertEqual(o["conclusione"],"conflitto")
            self.assertTrue(v["esterno"] and not v["univoco"])
        self.assertEqual(self.voto(r"\boxed{1/2} or 3")[0]["conclusione"],"indeterminata")
        self.assertEqual(self.voto(r"Probability 3/7 on the first draw. \boxed{1/2}")[0]["conclusione"],"unica")

    def test_arresto_incompleto(self):
        for ids in ([1],[1,151643,2],[],[151643,151643]):
            with self.assertRaises(ValueError):
                F.osserva(Tok(),dict(token_ids=ids,testo=chr(1),eos=True,passi=len(ids),
                                     token_generati=1,arresto="eos"),"?",5)

    def test_scala_negativa_prodotto_costante_e_viete(self):
        fatti = ("f is a parabola with vertex K(3, 1) that also passes through R(5, 5). "
                 "g is a line through Q(-2, -4) and T(0, 4).")
        inv = fatti.replace("Q(-2, -4) and T(0, 4)","T(0, 4) and Q(-2, -4)")
        self.assertTrue(all(F.campi(F.fatti(fatti),F.fatti(inv)).values()))
        t = "-2x^2 + 20x - 12 = 0, discriminant 304 > 0.\nBy Vieta, product = (-12)/(-2)"
        v = F.grafico(t,fatti,"prodotto","6")
        for k in ("polinomio","discriminante","viete_prodotto","conclusione"):
            self.assertEqual(v["stadi"][k],"esatto")
        t = "x^2 - 10x + 5 = 0, discriminant 80 > 0.\nsum = -(-10)/(1)"
        v = F.grafico(t,fatti,"somma","10")
        self.assertEqual(v["stadi"]["polinomio"],"errato")
        self.assertEqual(v["coerenza"]["discriminante"],"esatto")
        self.assertEqual(v["stadi"]["viete_somma"],"esatto")
        self.assertEqual(v["stadi"]["implica_prodotto"],"errato")
        v = F.grafico(t.split(",")[0]+"\nsum = 10",fatti,"somma","10")
        self.assertEqual(v["stadi"]["viete_somma"],"esatto")
        self.assertEqual(v["stadi"]["discriminante"],"assente")

    def test_fattorizzazione(self):
        v = F.quadratica("12 + 18 = 30, 12 * 18 = 216. Thus (x - 12)(x - 18) = 0.",
                         "Find the larger real root of x^2 - 42x + 216 = 0.","18")
        self.assertEqual(v["stadi"]["somma_radici"],"errato")
        self.assertEqual(v["stadi"]["prodotto_radici"],"esatto")
        self.assertEqual(v["stadi"]["radice"],"errato")
        self.assertEqual(v["coerenza"]["radice"],"esatto")
