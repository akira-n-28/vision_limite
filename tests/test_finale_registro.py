from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest

import finale_esiti as E
import finale_registro as R
import finale_piano as L
from test_soluzione import generata


class Registro(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dirs = [Path(tmp.name).resolve()/str(i) for i in range(1,4)]
        for d in self.dirs:
            (d/"risposte").mkdir(parents=True)
        self.r = dict(fisica="abc",uso="richiesta",limite=128)
        self.piano = {"abc":self.r}
        self.fine = time.time()+900

    def registro(self,i=0):
        return R.Registro(self.dirs[i],self.dirs[:i])

    def test_interruzione_prima_lavoro_perso_e_un_solo_recupero(self):
        a = self.registro()
        a.imposti("c3-P","decode",2)
        a.prenota(self.r,self.fine)
        b = self.registro(1)
        self.assertEqual(b.verifica(self.piano,True),{})
        self.assertEqual(b.spesa["token"],128)
        with self.assertRaises(ValueError):
            b.prenota(self.r,self.fine)
        b.prenota(self.r,self.fine,"1")
        with self.assertRaises(ValueError):
            self.registro(2).prenota(self.r,self.fine,"2")
        y = b.pubblica(self.r,dict(g=generata("x")))
        b.salda(y)
        c = self.registro(2)
        self.assertEqual(c.verifica(self.piano),{"abc":y})
        self.assertEqual(c.spesa,dict(token=130,imposti=2,risposte=1))

    def test_interruzione_dopo_pubblicazione_riscontro_digest_e_saldo(self):
        a = self.registro()
        a.prenota(self.r,self.fine)
        y = a.pubblica(self.r,dict(g=generata("x")))
        b = self.registro(1)
        with self.assertRaises(ValueError):
            b.prenota(self.r,self.fine,"1")
        self.assertEqual(b.verifica(self.piano,True),{"abc":y})
        self.assertEqual(self.registro(2).spesa,dict(token=2,imposti=0,risposte=1))
        self.assertEqual(b.verifica(self.piano,True),{"abc":y})
        with self.assertRaises(ValueError):
            b.salda(y)
        f = self.dirs[0]/"risposte/abc.json"
        f.write_text(f.read_text().replace('"x"','"y"'))
        with self.assertRaises(ValueError):
            b.verifica(self.piano,True)

    def test_spesa_massima_e_margine(self):
        self.assertEqual(R.risorse([("cpu",600,None),("gpu",30,10)]),{"cpu":600,"gpu":10})
        with self.assertRaises(ValueError):
            R.risorse([("gpu",93600,None),("gpu",60,1)])
        with self.assertRaises(TimeoutError):
            self.registro().prenota(self.r,time.time()+300)
        with self.assertRaises(ValueError):
            self.registro().imposti("c3-R0","decode",3)
        a = self.registro()
        a.spesa["token"] = R.TETTI["token"]-127
        with self.assertRaises(TimeoutError):
            a.prenota(self.r,self.fine)

    def test_segno_appaiamento_costante_e_astensione(self):
        prima = {"a":True,"b":False,"c":False}
        dopo = {"a":False,"b":True,"c":True}
        x = E.bilancio(dopo,prima)
        self.assertEqual(x["guadagnate"],["b","c"])
        self.assertEqual(x["perse"],["a"])
        self.assertAlmostEqual(x["delta"],100/3)
        a = dict(id="1",famiglia="f",gold="2",eos=True,riquadro="0",esterno=False)
        b = dict(a,id="2",gold="1")
        self.assertEqual(E.coppia(a,b,"esterno"),E.coppia(b,a,"esterno"))
        self.assertEqual(E.coppia(a,b,"esterno")["andamento"],"costante")
        self.assertFalse(E.coppia(a,b,"esterno")["corretta"])
        r = dict(id="a",condizione="corrente",dest=L.ORIG,fisica=None,uso="x",origine="c3-P",
                 compito="algebra/premesse",astensione="limite",domanda=None,da="h")
        refs = {("punti","a"):dict(famiglia="f",risposta="2")}
        letta = dict(fisica="h",domanda=None,astensione="limite",implicata=None)
        v, = E.ricostruisci([r],{},{},refs,{("c3-P","a"):letta},{},None)
        self.assertTrue(v["astensione"] and not any(v[k] for k in E.VOTI))

    def test_bootstrap_per_famiglia(self):
        info = {i:dict(tipo=i//32,parte=(i//16)%2) for i in range(64)}
        valori = {c:{i:(i%4==0 and c=="c3-R1") for i in info} for c in L.CELLE}
        z = E.confronti(valori,info)
        self.assertEqual(z[0]["delta"],25.)
        self.assertAlmostEqual(z[3]["delta"],25/3)
        self.assertEqual(z[4]["delta"],25.)
        self.assertTrue(z[1]["degenere"])
        self.assertEqual(z,E.confronti(valori,info))
