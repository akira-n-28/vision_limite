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


class Sonda(unittest.TestCase):
    def test_confini(self):
        import soluzione_sonde as Q
        a = ["fatti anche errati\n","a = x, so g(x) = ?"," .\n","m = z, so f(x) = !"," .\n"]
        for futuro in [[],["altro"],["\n"]]:
            self.assertEqual(Q.taglio(a+futuro,"".join),(5,"taglio"))
        for seq in [a[:-1],a[:-1]+[".\nSetting"],["x"]*256+a,a[:3]+a]:
            self.assertIsNone(Q.taglio(seq,"".join)[0])
        self.assertEqual(Q.residuo([3,5],[3,5,6]),3070)
        with self.assertRaises(ValueError):
            Q.residuo([3,4],[3,5,6])
        with self.assertRaises(ValueError):
            Q.verifica_traccia([(0,1),(4,0),(5,0)],4,2,"10")

    def test_segni(self):
        import soluzione_sonde as Q
        self.assertEqual(Q.contrasti(dict(zip(["00","01","10","11"],[-5,-4,-7,-3]))),
                         dict(L1=4,L0=1,H0=-2,interazione=3))
        v = Q.somme([-1,-3],[dict(zona="polinomio",coeff=["b"]),dict(zona="prosa",coeff=[])])
        self.assertEqual(v["tutto"],dict(n=2,somma=-4,media=-2))
        self.assertEqual(v["b"]["n"],1)

    def test_fixture(self):
        import test_memoria as T
        import soluzione_sonde as Q
        import torch
        m = T.memoria("rms")
        self.addCleanup(m.remove_hooks)
        with torch.no_grad():
            for r in m.readers.values():
                r.alpha.fill_(.5)
            b = T.left_pad([T.esempio()])
            hook = Q.B.hook(m)
            z = Q.quadrato(m,b,[77,78],[79,80],False,True)
            self.assertTrue(all(v>0 for v in z["tv"].values()))
            self.assertEqual(z["rami"]["10"]["offset_bit"],[(0,1),(9,1),(10,0),(11,0)])
            with self.assertRaises(ValueError):
                Q.ramo_cache(m,b,[1,2],[3],"11",autonomo=True)
            self.assertIsNone(m._bank)
            self.assertEqual(hook,Q.B.hook(m))
            x,_ = Q.ramo_cache(m,b,[77,78],[79,80],"10")
            self.assertEqual(x["logp"],z["rami"]["10"]["logp"])


class Ingresso(unittest.TestCase):
    def test_parser(self):
        import subprocess
        import soluzione_job as R
        src = Path("slurm/recupero_c3.sbatch").read_text()
        body = 'set -eu\nOUTPUT_ROOT=demo\n'+src[src.index("op=$1"):src.index("export OMP_NUM_THREADS")]
        body += 'echo "$modo $CONFIG_PATH $SEED ${args[0]}"'
        for n,op in enumerate(R.OPS):
            sha = "2"*40
            ids = list(map(str,range(1,n+1)))
            env = dict(SLURM_JOB_NAME=op,C3_SHA=sha,SLURM_JOB_ID="10")
            def cli(*args):
                return subprocess.run(["bash","-c",body,"test",op,*args],text=True,env=env,capture_output=True)
            result = cli(sha,*ids)
            self.assertEqual(result.returncode,0,result.stderr)
            modo = "cpu" if n in (0,5) else "gpu"
            self.assertEqual(result.stdout.strip(),modo+" scripts/soluzione_piano.py 20261225 scripts/soluzione_job.py")
            self.assertNotEqual(cli(sha[:7],*ids).returncode,0)
            self.assertNotEqual(cli(sha,*ids,"7").returncode,0)

    def test_avvio(self):
        import tempfile
        import soluzione_job as R
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            d = root/"123"
            env = dict(SLURM_JOB_ID="123",SLURM_JOB_NAME=R.OPS[0],C3_SHA="f"*40,
                       SEED="20261225",CONFIG_PATH="scripts/soluzione_piano.py",SOL_FIRMA=D.FIRMA,
                       OUTPUT_ROOT=str(root.parent),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
            with patch.dict(os.environ,env,clear=True),patch.object(R.J,"ROOT",root):
                for ids in (["111"],[],["123"]):
                    with self.assertRaises((ValueError,RuntimeError)):
                        R.main(R.OPS[0],d,ids)
                    self.assertFalse(d.exists())
                d.mkdir()
                with self.assertRaises(FileExistsError):
                    R.main(R.OPS[0],d,[])
                with self.assertRaises(ValueError):
                    R.inventario(d,0)
                self.assertFalse(list(d.iterdir()))
