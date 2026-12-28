import os
import unittest
from pathlib import Path
from unittest.mock import patch

import soluzione_piano as D


def generata(testo):
    return dict(testo=testo,token_ids=[5,151643],passi=2,eos=True,arresto="eos",token_generati=1)


class Piano(unittest.TestCase):
    def test_astensione(self):
        s = "f is a parabola with vertex A(0, 0) that also passes through B(1, 1). g is a line through C(0, 1) and D(1, 1)."
        for t,m in [(s.replace("B(","A("),"lettere ripetute"),(s.replace(", 1) and D(1, 1)",", -1) and D(1, -1)"),"dominio")]:
            self.assertEqual(D.secondo(generata(t),"q"),(None,None,m))
        self.assertEqual(D.secondo(generata(s),"q")[1]["prodotto"],"-1")

    def test_duplicati_omissioni(self):
        for ids in [[],["a","a"]]:
            with self.assertRaises(ValueError):
                D.insieme(ids,2,D.ID)

    @unittest.skipUnless(os.getenv("SOLUZIONE_MAC"),"copie leggere")
    def test_originali(self):
        dirs = [next(Path("../rapporti").glob("*/"+j)).resolve().parent for j in ("33485","33521","33618","33588")]
        ledger = b"".join(Path("runs/ledger.tsv").read_bytes().splitlines(keepends=True)[:1912])
        p,lib,old = D.piano(*dirs,ledger)
        self.assertEqual(p["firma"],D.FIRMA)
        print("Piano",p["firma"],len(p["indice"]),"catene",len(p["famiglie"]),"coppie")
        with patch.object(D.P,"sha256_file",return_value="falso"),self.assertRaises(ValueError):
            D.origini(dirs[2],ledger)
        with self.assertRaises(ValueError):
            D.checkpoint("rc",D.leggi_json(dirs[2]/"33621/produzione.json"))
        i = D.SENT[0]
        r = lib["rc"][i,"estrazione"]
        for change in (dict(sha256=lib["rc"][D.SENT[1],"estrazione"]["sha256"]),dict(prompt=r["prompt"][:-1]),
                       dict(membro=1-r["membro"])):
            with self.assertRaises(ValueError):
                D.E.copertura([r["richiesta"]],[dict(r,**change)])
        x = old[i]
        a = dict(x["richiesta"],condizione="estratta")
        self.assertIsNone(D.F.riuso(a,dict(x["ingresso"],prompt="diverso"),x))
        with self.assertRaises(ValueError):
            D.F.riuso(a,x["ingresso"],dict(x,riuso=True))
        before = D.C.impronta([p["libere"],p["indice"]])
        p["chiavi"][i]["gold"] = "alterato"
        p["simbolico"]["rc"+i]["somma"] = "alterata"
        self.assertEqual(before,D.C.impronta([p["libere"],p["indice"]]))


class Libere(unittest.TestCase):
    def test_troncata(self):
        import soluzione_libera as B
        g = generata(r"\boxed{1}")
        k = dict(operazione="somma",gold="1")
        self.assertTrue(B.voto(g,k)["successo"])
        g.update(token_ids=[5]*3072,passi=3072,token_generati=3072,eos=False,arresto="limite")
        v = B.voto(g,k)
        self.assertTrue(v["corretto_al_limite"])
        self.assertFalse(v["successo"] or B.voto(None,k)["successo"])

    def test_budget(self):
        import soluzione_libera as B
        d = {j:dict(id=D.SENT[j] if j<2 else str(j),storico=j<59) for j in range(78)}
        for completo,n in ((True,78),(False,21)):
            ordine = B.programma(d,completo)
            self.assertEqual(ordine[:2],[0,1])
            self.assertEqual(len(set(ordine)),n)
