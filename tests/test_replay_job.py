from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import replay_job as R
from test_replay_ingresso import contratto


class Regia(unittest.TestCase):
    def test_solo_predecessori_completi_e_destinazione_nuova(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            cpu = root/"40000"
            parita = root/"40001"
            cpu.mkdir()
            parita.mkdir()
            r = R.S.replay("c3",contratto(),cpu.name,1)
            path = root/(r["nome"]+".json")
            dest = root/r["nome"]
            for f in (path,cpu/path.name):
                R.P.write_new_json(f,r)
            with patch.object(R,"ROOT",root),patch.object(R,"ARCHIVIO",root),patch.dict(
                    R.ENV,SLURM_JOB_ID="40002"),patch.object(R.J,"guardia") as g:
                g.return_value = ({"40000":"x"},None)
                self.assertRaises(ValueError,R.autorizza,path,r,dest,"40002")
                g.return_value = ({"40000":"x","40001":"y"},None)
                f = parita/"indice.json"
                f.write_text('{"stats":{"confronti":{"c3":{}}}}')
                self.assertRaises(ValueError,R.autorizza,path,r,dest,"40002")
                f.write_text('{"stats":{"confronti":{"c3":{},"memoria":{},"diretto":{}}}}')
                R.autorizza(path,r,dest,"40002")
                self.assertRaises(ValueError,R.autorizza,path,r,root/"scienza-c3-R1","40002")
                dest.mkdir()
                self.assertRaises(ValueError,R.autorizza,path,r,dest,"40002")

    def test_separazione_dei_conti(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()/R.S.REPLAY
            root.mkdir()
            with patch.object(R,"ROOT",root),patch.dict(R.ENV,SLURM_JOB_ID="40001"):
                spesa = R.CS.Spesa(root)
                for n,v in enumerate(R.VIE):
                    nome = "parita-"+v+"-R1"
                    for _ in range(8):
                        spesa.prenota("decode",2,cella=nome)
                    spesa.prenota("aggiornamenti",1,cella=nome,tentativo="primo",passo=1,replica=False)
                    self.assertEqual(R.conto(n+1,0)["utili"],0)
                self.assertRaises(ValueError,R.conto,3,1)
                self.assertRaises(ValueError,spesa.prenota,"ce",32,cella=nome,passo=0)
                self.assertRaises(ValueError,spesa.prenota,"decode",3,cella=nome)

    def test_tetti(self):
        t = R.CFG["minuti"]
        self.assertEqual([t[0]+t[-1],t[1],sum(t[2:-1])],[150,30,210])
        self.assertEqual(R.CFG["tetti"]["libere"],0)
        self.assertEqual(len(R.CFG["operazioni"]),6)
