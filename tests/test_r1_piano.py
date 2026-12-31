import unittest

import r1_esiti as V
import r1_piano as A
from r1_piano import impronta
from test_continuazioni_contratto import Tok


class Piano(unittest.TestCase):
    def test_strati_primo_in_ordine(self):
        rows = [dict(procedura=p,strato=s,id=p+s+j) for p in "fedcba" for s in "dcba" for j in "10"]
        ids = A.primo(rows)
        self.assertEqual(ids[:4],["aa1","ab1","ba1","bc1"])
        self.assertEqual(A.Counter(i[1] for i in ids),dict.fromkeys("abcd",3))
        with self.assertRaises(ValueError):
            A.primo(rows[:-1])

    def test_membri_invertiti(self):
        rows = [dict(procedura=p,strato=s,id=p+s+j,membri=[p+s+j+"a",p+s+j+"b"])
                for p in "fedcba" for s in "dcba" for j in "10"]
        pan = dict(T16=[],F64=[r["membri"][:] for r in rows],P16=[])
        rows[0]["membri"].reverse()
        with self.assertRaisesRegex(ValueError,"ordine"):
            A.priorita(rows,pan,[],{},{})

    def test_rinvia_solo_identita_completa(self):
        x = dict(uso="c3-R1/somma/a",dest="c3-R1",condizione="somma",png="a",limite=3072,
                 contratto={"input":"b"},fisica="h",blocco=1)
        r = dict(x,blocco=0,firma="z")
        y = dict(fisica="h",identita=impronta(x),stato="uno",job="33763",tentativo=1,politica="p",
                 g=dict(token_ids=[151643]))
        saldo = dict(fisica="h",digest=impronta(y),n=1,produttore="33763",tentativo=1)
        carico = dict(stato="uno",politica="p",cella="c3-R1")
        A.collega(r,x,y,saldo,carico)
        for k,v in dict(dest="c3-replay",limite=128,png="b",contratto={},uso="altro").items():
            with self.assertRaises(ValueError):
                A.collega(dict(r,**{k:v}),x,y,saldo,carico)
        for err in (dict(x,blocco=0),{k:v for k,v in x.items() if k!="png"}):
            with self.assertRaises(ValueError):
                A.collega(r,err,y,saldo,carico)
        with self.assertRaises(ValueError):
            A.collega(r,x,y,saldo,dict(carico,stato="due"))
        with self.assertRaises(ValueError):
            A.collega(r,x,y,dict(saldo,n=2),carico)

    def test_riquadro_solo_suffisso_e_al_limite(self):
        for testo,eos,atteso in [(r"<think><think>a</think>\boxed{3}",True,"3"),
                                 (r"<think>\boxed{3}</think>",True,None),(r"\boxed{3}",False,None)]:
            ids = list(map(ord,testo))+[151643]*eos
            g = dict(testo=testo,token_ids=ids,passi=len(ids),eos=eos,arresto="eos" if eos else "limite",
                     token_generati=len(testo))
            o = V.V.osserva(Tok(),g,"Find x.",len(ids))
            self.assertEqual(V.indizi(o)["suffisso"],atteso)
            for gold in ("3","4"):
                ref = dict(compito="testo/sistema",domanda="Find x.",risposta=A.L.B.box(gold),reasoning_content="")
                self.assertFalse(V.V.valuta(Tok(),g,o,ref)["esterno"])

    def test_equazione_negativa_e_somma_formale(self):
        fatti = ("f is a parabola with vertex K(3, 1) that also passes through R(5, 5). "
                 "g is a line through Q(-2, -4) and T(0, 4).")
        for c,dom in [(26,"negativo"),(25,"nullo"),(6,"positivo")]:
            z = V.V.grafico(f"x^2 - 10x + {c} = 0\nsum = 10",fatti,"somma","10")
            a = V.equazione(z,"somma")
            self.assertEqual((a["dominio"],a["delta_scritto"],a["implica"]),(dom,"assente","esatto"))

    def test_transizioni_e_congiunto(self):
        def e(n):
            return dict(esterno=n==2,corretto=n==2,eos=True,riquadro=str(n))
        a,b = e(2),e(3)
        self.assertEqual(V.indicatori(a,b,b,a,a,a)["classe"],"uguali errate")
        self.assertEqual(V.indicatori(a,a,b,a,a,a)["grafici"],1)
        x = V.indicatori(a,a,a,b,a,b)
        self.assertEqual((x["G"],x["S"],x["congiunto"],x["effetto_B"]),(1,0,0,-1))
        self.assertIsNone(V.indicatori(a,None,b,b,a,a)["G"])
        self.assertEqual([V.passaggio(*p) for p in [(1,0),(0,1)]],["persi","guadagnati"])
        self.assertEqual(V.differenza([1,1],[0,1]),-50)
        self.assertEqual(V.differenza([0,1],[1,1]),50)
