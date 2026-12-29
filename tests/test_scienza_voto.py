import unittest

import continuazioni_intermedia as V
from test_continuazioni_contratto import Tok


class Voto(unittest.TestCase):
    def valuta(self,s,eos=True):
        return V.voto(Tok(),list(map(ord,s))+[151643]*eos,"eos" if eos else "limite",
                      dict(compito="testo/sistema",reasoning_content="2x = 1.",risposta=r"\boxed{1/2}"))

    def test_interno_forma_e_conflitti(self):
        for s in [r"By substitution we obtain \(\boxed{\frac{2}{4}}\).",
                  r"<think>\boxed{8}</think>Hence the answer is \[\boxed{2/4}\]",
                  r"Thus $\boxed{\dfrac{1}{2}}$"]:
            x = self.valuta(s)
            self.assertTrue(x["solo_formato"])
            self.assertFalse(self.valuta(s,False)["matematico"])
        for s in [r"<think>\boxed{1/2}</think>",r"\boxed{1/2}\boxed{1/2}",
                  r"\boxed{1/2} or 4",r"Final answer = $\frac{3}{2}$. \boxed{1/2}",r"Answer: 2. Thus \boxed{1/2}",r"</think>\boxed{1/2}",
                  r"<think><think></think>\boxed{1/2}",r"\boxed{\frac{3}{0}}",r"\boxed{1/2 + 0}"]:
            self.assertFalse(self.valuta(s)["matematico"],s)
        x = self.valuta("<think>\n2x = 3.\n</think>\n\n"+r"\boxed{1/2}")
        self.assertTrue(x["forma"] and x["corretto"] and x["matematico"] and not x["stretto"])
        self.assertIn("discordanti",x["passaggi"])

    def test_id_ordine_donatori(self):
        vis = [dict(id=str(j),png=str(j),senza_figura=dict(somma=f"{j}\n?"),dimensioni=[32,32]) for j in range(4)]
        fam = [dict(famiglia="a",ids=["0","1"]),dict(famiglia="b",ids=["2","3"])]
        old = [dict(id=str(i),domanda=str(i)+"\n?",png="1") for i in range(2)]
        a = V.distrattori(vis,[["0","1"]],fam,old)
        self.assertEqual(a,V.distrattori(vis[::-1],[["1","0"]],fam[::-1],old))
        self.assertEqual({r["donatore"] for r in a},{"2","3"})
        self.assertRaises(ValueError,V.indicizza,old+old)
        self.assertRaises(ValueError,V.indicizza,old,["0","1","2"])
