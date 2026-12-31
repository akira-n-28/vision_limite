from collections import Counter
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import finale_job as J
import r1_job as F
from r1_job import R,CFG,TETTI,GIB,impronta
from test_soluzione import generata


class Batteria(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dirs = [Path(tmp.name).resolve()/str(i) for i in range(1,4)]
        for d in self.dirs:
            (d/"risposte").mkdir(parents=True)
        self.rows = [dict(uso=f"{c}/neutra/i",dest=c,limite=3072,fisica=h,blocco=i,condizione="neutra")
                     for i,(h,c) in enumerate(zip("ab",("c3-R1","c3-replay")))]
        self.tab = {r["fisica"]:r for r in self.rows}
        self.fine = time.time()+900

    def reg(self,i):
        return R.Registro(self.dirs[i],self.dirs[:i],CFG)

    def test_interruzione_e_saldo_dopo_pubblicazione(self):
        a,b = self.rows
        r = self.reg(0)
        self.assertEqual(r.catena,CFG["base"])
        r.prenota(a,self.fine)
        r = self.reg(1)
        self.assertEqual(r.verifica(self.tab,True),{})
        with self.assertRaises(ValueError):
            r.prenota(a,self.fine)
        r.prenota(a,self.fine,"1")
        with self.assertRaises(ValueError):
            self.reg(2).prenota(a,self.fine,"2")
        y = r.pubblica(a,dict(g=generata("x")))
        r = self.reg(2)
        self.assertEqual(r.verifica(self.tab,True),{"a":y})
        self.assertEqual(r.spesa["token"],3074)
        with self.assertRaises(ValueError):
            r.salda(y)
        r.prenota(b,self.fine)
        z = r.pubblica(b,dict(g=generata("")))
        r.salda(z)
        self.assertEqual(self.reg(2).verifica(self.tab),{"a":y,"b":z})
        with self.assertRaises(ValueError):
            self.reg(2).verifica(dict(self.tab,a=dict(a,blocco=1)))
        p = self.dirs[2]/"risposte/b.json"
        modificato = json.loads(p.read_bytes())
        modificato["dati"]["job"] = "2"
        p.write_text(json.dumps(modificato))
        with self.assertRaises(ValueError):
            self.reg(2).verifica(self.tab)

    def test_lacuna_e_tetti(self):
        a,b = self.rows
        r = self.reg(0)
        r.prenota(b,self.fine)
        r.salda(r.pubblica(b,dict(g=generata("x"))))
        with self.assertRaisesRegex(ValueError,"lacuna"):
            r.verifica(self.tab)
        for k in ("risposte","token"):
            r = self.reg(0)
            r.spesa[k] = TETTI[k]
            with self.assertRaises(TimeoutError):
                r.prenota(a,self.fine)
        r = self.reg(0)
        r.spesa["imposti"] = 512
        with self.assertRaises(ValueError):
            r.imposti("c3-R1","decode",1)
        with self.assertRaises(TimeoutError):
            self.reg(0).prenota(a,time.time()+310)
        self.assertEqual(J.durata_slurm("1-00:00:00"),86400)
        self.assertEqual(J.durata_slurm("01:15:00"),4500)
        for k in ("cpu","gpu"):
            self.assertEqual(R.risorse([(k,TETTI[k],None)],TETTI)[k],TETTI[k])
            with self.assertRaises(ValueError):
                R.risorse([(k,TETTI[k],1),(k,TETTI[k],None)],TETTI)

    def test_stime_separate_e_priorita(self):
        def stima(rows,sec=1500,quota=0):
            return F.stima(rows,[(self.rows[0],dict(passi=1,tempo_s=.1,eos=True))],
                           {},[],Counter(token=quota),sec,123,30*GIB)
        x = stima(self.rows)
        self.assertEqual(x["token"],513)
        self.assertTrue(x["compatibile"])
        self.assertTrue(stima(self.rows[:1],440)["compatibile"])
        self.assertFalse(stima(self.rows,440)["compatibile"])
        self.assertFalse(stima(self.rows,quota=1999000)["compatibile"])

    def test_passaggio_fra_blocchi_senza_modello(self):
        from types import SimpleNamespace
        root = self.dirs[0].parent
        amm,out = root/"11",root/"12"
        amm.mkdir()
        out.mkdir()
        F.I.scrivi(amm/"ordine.jsonl",self.rows)
        for n in ("stati","politica","certificati","analoghi"):
            F.Z.pubblica(amm/(n+".json"),{c:{} for c in ("c3-R1","c3-replay")})
        def processo(cmd,env):
            x = json.loads(Path(cmd[-1]).read_bytes())
            reg = R.Registro(out,cfg=CFG)
            self.assertEqual(x["catena"],reg.catena)
            for r in x["richieste"]:
                reg.prenota(r,self.fine)
                g = dict(generata("x"),tempo_s=.01)
                reg.salda(reg.pubblica(r,dict(g=g)))
            F.Z.pubblica(out/f"carico-{x['blocco']}-{x['cella']}.json",dict(secondi=1))
            return SimpleNamespace(returncode=0)
        with patch.object(F,"ROOT",root),patch.dict(CFG,ordine=impronta(self.rows)), \
                patch.dict(F.os.environ,C3_SHA="fixture"),patch.object(F.subprocess,"run",processo):
            stats = F.produzione(out,amm,[],self.fine,True)
        self.assertEqual(stats["risposte"],2)
        self.assertEqual(stats["carichi"],2)
        self.assertTrue(stats["completo"])
        self.assertEqual(F.leggi_json(out/"confine-1.json")["risposte"],1)
