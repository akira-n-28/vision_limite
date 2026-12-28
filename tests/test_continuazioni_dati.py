from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import continuazioni_dati as B


class Dati(unittest.TestCase):
    def test_passaggi_e_fatti(self):
        for j,i in enumerate(B.A.fixture()):
            s = B.G.specifica(i)
            s["stile"].update(width=576,height=576)
            rows = list(B.algebra(dict(specifiche=[s],famiglia=B.C.famiglia([i]),png=["a"]),j))
            for r in rows:
                B.verifica_algebra(r,i,"a")
            r = rows[2]
            for prima,dopo in (("gcd = ","gcd = 2"),("dx = ","dx = -"),("Expanded","Contracted"),
                               (" is a line"," is not a line"),("a = (","a = (0")):
                rotto = r["reasoning_content"].replace(prima,dopo,1)
                with self.assertRaises(ValueError):
                    B.verifica_algebra(dict(r,reasoning_content=rotto),i,"a")
            with self.assertRaises(ValueError):
                B.verifica_algebra(r,i,"b")

    def test_testo(self):
        used = set()
        for tipo in ("sistema","quadratica","conteggio"):
            q,rag,x = B.testo(tipo,B.synth.rng_for("fixture"))
            r = B.record("x","testo","testo/"+tipo,q,B.box(x),derivazione=rag)
            h = B.verifica_testo(r)
            with self.assertRaises(ValueError):
                B.verifica_testo(dict(r,domanda=q[4:]))
            B.A.registra(used,{"testo/"+h})
            with self.assertRaises(ValueError):
                B.A.registra(used,{"testo/"+B.verifica_testo(r)})

    def test_coppie(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(B.CFG,seme=992,visivi=dict(formule=4,tabella=1,spazio=1)):
            out = Path(d)
            (out/"png").mkdir()
            rows = list(B.visivi(out,set(),set()))
            self.assertEqual(len(rows),12)
            for r in rows:
                v = r["meta"]["spec"]
                self.assertEqual(B.resa(r["fonte"],v),(out/"png"/(r["png"]+".png")).read_bytes())
            with self.assertRaises(ValueError):
                B.resa("tabella",dict(rows[8]["meta"]["spec"],domanda="Read row A."))
