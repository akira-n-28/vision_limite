import unittest

import continuazioni_dati as B
from continuazioni_dati import A, G, C


class DatiV2(unittest.TestCase):
    def test_scale_inversioni_e_singoli(self):
        for i in A.fixture():
            for t in A.TIPI:
                m = A.misure(i,t)
                self.assertEqual(A.scala(m),A.scala(dict(m,dx=-m["dx"],dy=-m["dy"],grezzo=-m["grezzo"])))
        alloc = {"apertura":{"1/3":{"parte":"train"}},"pendenza":{"3/4":{"parte":"train"}}}
        for t in A.V2["train"]:
            args = (t,0,200,alloc,{u:set() for u in A.TIPI})
            rows = A.singoli(args)
            self.assertTrue(rows)
            self.assertEqual(rows,A.singoli(args))
            for _,_,i,_ in rows:
                A.M.gold(i)
                A.train_ok(i,dict(zip(A.TIPI,(G.APERTURE,G.PENDENZE))),alloc)

    def test_equivalenza_testo_e_rifiuto_conteggi(self):
        for t in ["urne","scorte","resto","sistema","quadratica"]:
            q,rag,x = B.problema(t,B.synth.rng_for("fixture"))
            r = B.record(None,"testo","testo/"+t,q,B.box(x),derivazione=rag)
            B.identita(r)
            for cambio in (dict(risposta=""),dict(reasoning_content=rag[:-1]),dict(png="x")):
                with self.assertRaises(ValueError):
                    B.identita(dict(r,**cambio))
        with self.assertRaises(ValueError):
            B.problema("conteggio",None)
