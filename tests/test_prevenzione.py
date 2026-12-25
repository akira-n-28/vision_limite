"""Collaudi senza pesi e senza pannelli scientifici."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src")]
import prevenzione_riserve as R
from limite_vl import prevenzione as A, algebra_grafico as G, recupero_pannelli as V


class Fatti(unittest.TestCase):
    def setUp(self):
        self.i = G.Istanza((1,-4), (4,5), (0,-1), (2,3))
        self.f = G.premesse(self.i)

    def test_scambi(self):
        r, s = self.f.split(". ")
        t = s.replace("A(0, -1) and B(2, 3)", "B(2, 3) and A(0, -1)")+" "+r+"."
        self.assertEqual(A.ingresso(t, "q"), A.ingresso(self.f, "q"))
        self.assertTrue(A.valuta(t, "somma", self.f)["fedele"])
        t = t.replace("B(", "Z(")
        self.assertFalse(A.valuta(t, "somma", self.f)["fedele"])
        self.assertTrue(A.valuta(t, "somma", self.f)["equivalente"])

    def test_indipendenza(self):
        t = self.f.replace("B(2, 3)", "B(2, 1)")
        x = A.ingresso(t, "q")[1]["somma"]
        self.assertEqual(x, "3")
        v = A.valuta(t, "somma", self.f, x)
        self.assertTrue(v["coerente"])
        self.assertFalse(v["solver"] or v["simbolico"])
        self.assertTrue(A.valuta(t, "prodotto", self.f)["simbolico"])
        par = V.parziali(self.i, "retta_2")
        self.assertEqual(A.integra(par, "1", "q"), A.ingresso(t, "q"))
        self.assertIn("1/2", A.integra(par, "1/2", "q")[0])
        with self.assertRaises(ValueError):
            A.integra(par, "1. Answer 3", "q")

    def test_rifiuti(self):
        for t in (self.f.split(". ")[1], self.f+" x=2", self.f.replace("B(2", "B(0"),
                  self.f.replace("P(4", "P(1"), self.f.replace("4, 5", "4, -4"),
                  self.f.replace("-1", "-100").replace("2, 3", "2, -100")):
            self.assertTrue(A.valuta(t, "somma", self.f)["astensione"], t)
        self.assertIsNone(A.valuta(self.f.replace("2, 3", "2, 99"), "somma", self.f)["astensione"])

    def test_procedure(self):
        self.assertEqual(len({q for j in range(8) for _, q, _ in A.procedure(j)}), 32)
        self.assertEqual(R.configurazione()["passi"][-1], 8192)

    def test_pannello(self):
        b = G.controfattuale(self.i, "pendenza", 1)
        from dataclasses import replace
        from random import Random
        st = G.stile(Random(42))
        rows = [dict(specifica=G.specifica(replace(i, stile=st)), membro=k, png=str(k), indice=0,
                     famiglia="a", tipo="pendenza", gold=dict(somma=G.gold(i,"somma")))
                for k, i in enumerate((self.i,b))]
        p, q = A.pannello(rows)
        self.assertEqual(p[0]["casi"]["parziale"], q[0]["casi"]["parziale"])
        self.assertNotEqual(p[0]["casi"]["bianco"], q[0]["casi"]["bianco"])
        self.assertEqual(p[0]["casi"]["estrazione"], q[0]["casi"]["estrazione"])


class Fattori(unittest.TestCase):
    def test_otto(self):
        import prevenzione_dati as d
        from random import Random
        i = G.Istanza((1,-4), (4,5), (0,-1), (2,3), stile=G.stile(Random(42)))
        r = dict(geometria="g",png="sha",famiglia="f",split="test",problema="p",specifica=G.specifica(i))
        for j in range(24):
            rows = list(d.viste(r,j,j%2))
            d.verifica_viste(rows)
        rows[7]["meta"]["operazione"] = rows[3]["meta"]["operazione"]
        with self.assertRaisesRegex(ValueError,"operazione"):
            d.verifica_viste(rows)
        rows[7]["meta"]["operazione"] = rows[6]["meta"]["operazione"]
        rows[4]["meta"]["ruolo"] = rows[0]["meta"]["ruolo"]
        with self.assertRaisesRegex(ValueError,"punto ripetuto"):
            d.verifica_viste(rows)

    def test_componenti(self):
        import prevenzione_dati as d
        rr = [dict(scena=str(j),sha256=h,coppia=c,famiglia="formule") for j,(h,c) in
              enumerate([("a","c"),("b","c"),("b",None),("d",None),("e",None),("f",None)])]
        self.assertEqual(sorted(map(len,d.componenti(rr))), [1,1,1,3])
        sel = list(d.annidate(rr,dict(formule=3),2))
        self.assertIn({s["scena"] for s in sel[:3]},[set("012"),set("345")])


class Piano(unittest.TestCase):
    def test_confine(self):
        import tempfile
        import prevenzione_piano as l
        from prevenzione_cpu import H
        from dataclasses import replace
        rows = [dict(scena=str(j),passaggio=1+j//64,sha256=str(j%8),
                     origine="mm-1" if j%64<32 else l.F.PREVENZIONE,
                     compito=l.F.COMPITI_PREVENZIONE[(j//8)%4]) for j in range(128)]
        pn = l.piano.costruisci(rows,42,1,8)
        i = {r["scena"]:r for r in rows}
        with tempfile.TemporaryDirectory() as t:
            res = l.confine(pn,i,Path(t))
            self.assertEqual(res["registri"][9]["tenute"],72)
            for v in A.VARIANTI:
                ric = l.bozza(v,Path(t),"0"*64,8192)
                cfg = H.trainer.valida_config(l.ricetta.config_trainer(ric))
                self.assertEqual(cfg["inizializzazione"]["adapter_sha256"],H.SHA_I)
                self.assertEqual(cfg["warmup_passi"],410)
        self.assertEqual(pn,l.piano.costruisci(rows[::-1],42,1,8))
        with self.assertRaisesRegex(ValueError,"epoca"):
            l.piano.costruisci(rows,42,2,8)
        misti = [list(b) for b in pn.lotti]
        j = next(j for j in range(1,8) if l.tipo(i[misti[j][0]])!=l.tipo(i[misti[0][0]]))
        misti[j][0],misti[0][0] = misti[0][0],misti[j][0]
        with self.assertRaisesRegex(ValueError,"misto"):
            l.verifica_gruppi(replace(pn,lotti=misti),i)
        storico = [dict(scena=r["scena"]) for r in rows]
        self.assertEqual(l.piano.costruisci(storico,42,2,8).flusso(),l.dati.ordine(storico,42,2))


if __name__ == "__main__":
    unittest.main()
