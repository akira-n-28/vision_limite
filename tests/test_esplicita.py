import unittest

from limite_vl import esplicita as E


class Inserto(unittest.TestCase):
    def coppia(self,i,op):
        f = E.G.premesse(i)+"\n"
        vt = E.C.risposte(i,op)["C"]
        old = [dict(scena=str(j),sha256="PNG",domanda=pre+E.G.domanda(i,op),risposta=t)
               for j,(pre,t) in enumerate([("",vt),(f,vt.removeprefix(f))])]
        new = [dict(r,risposta=E.estendi(i,r["risposta"])) for r in old]
        return old,new

    def test_interi_frazioni_negative_zeri_ruoli(self):
        for i in [E.G.Istanza((4,-3),(6,1),(-6,-5),(-3,-2)),
                  E.G.Istanza((0,3),(2,1),(0,0),(2,-1),nome_parabola="g")]:
            for op in E.G.ALGEBRICI:
                s = E.verifica_coppia(i,op,*self.coppia(i,op),"PNG")
                print(op,i.nome_parabola,s)
                if i.h:
                    self.assertEqual(s,"Expanded parabola: x^2 + (-8)x + (13).\n"
                                     "Subtracting the line: x^2 + ((-8)-(1))x + ((13)-(1)).\n")

    def test_rifiuta_segno_vista_operazione_id_png_e_operandi_compensati(self):
        i = E.G.Istanza((4,-3),(6,1),(-6,-5),(-3,-2))
        old,new = self.coppia(i,"somma")
        for cambio in ({"sha256":"altro"},{"scena":"1"},old[0],self.coppia(i,"prodotto")[1][0],
                       *[dict(risposta=new[0]["risposta"].replace("((-8)-(1))",val))
                         for val in ("((8)-(1))","((-7)-(2))")]):
            with self.assertRaises(ValueError):
                E.verifica_coppia(i,"somma",old,[dict(new[0],**cambio),new[1]],"PNG")
