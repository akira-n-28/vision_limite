from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import torch

import sviluppo_job as J
from sviluppo_job import S, U
from test_rms_sonde import copia


class Vincoli(unittest.TestCase):
    def test_confini(self):
        with tempfile.TemporaryDirectory() as d, patch.object(J,"ROOT",Path(d).resolve()/"recupero-c3"):
            for c in S.CELLE:
                f = S.file_ricetta(c)
                arg = S.T.carica_ricetta(f)
                sha = "3"*40
                J.argomenti(c,f,1024,arg,sha)
                other = "oe" if c=="oc" else "oc"
                for path,lim,raw,rev in ((f,None,arg,sha),(f,1025,arg,sha),(f,1024,arg,"a"),
                    (S.file_ricetta(other),1024,arg,sha),(f,1024,(*arg[:2],"0"*64),sha),
                    (f,1024,(dict(arg[0],destinazione="${OUTPUT_ROOT}/runs/x"),*arg[1:]),sha)):
                    with self.assertRaises(ValueError):
                        J.argomenti(c,path,lim,raw,rev)
                J.destinazione(c).mkdir(parents=True)
                with self.assertRaisesRegex(ValueError,"ripresa"):
                    J.argomenti(c,f,1024,arg,sha)

    def test_launcher(self):
        # I due parser reali isolati dalle operazioni del cluster.
        src = Path("slurm/train.sbatch").read_text().split("source /home/lebone/")[0]
        body = Path("slurm/recupero_c3.sbatch").read_text()
        non_train = 'set -eu\nOUTPUT_ROOT=demo\n'+body[body.index("op=$1"):body.index("export SEED=")]
        for i,op in enumerate(J.OPS):
            sha = "a"*40
            ids = [str(40+j) for j in range(i)]
            env = dict(C3_SHA=sha,SLURM_JOB_NAME=op,SLURM_JOB_ID="70",SV_PRIOR=":".join(ids))
            def run(shell,*args):
                return subprocess.run(["bash","-c",shell,"fixture",*args],env=env,capture_output=True).returncode
            if op in J.TRAIN:
                f = str(S.file_ricetta(op[-2:]))
                self.assertEqual(run(src,f,"--fino-al-passo","1024"),2)  # mandato esaurito
                for x in ([],["1024"],["--fino-al-passo","01024"],["--fino-al-passo","8192"]):
                    self.assertNotEqual(run(src,f,*x),0)
                self.assertNotEqual(run(src,"altra.json","--fino-al-passo","1024"),0)
            else:
                self.assertEqual(run(non_train,op,sha,*ids),0)
                self.assertNotEqual(run(non_train,op,sha,*ids,"42"),0)
                self.assertNotEqual(run(non_train,op,sha[:7],*ids),0)

    def test_stato_e_ordine(self):
        m,cfg = copia()
        self.addCleanup(m.remove_hooks)
        params = J.Z.G.parametri(m)
        opt,sched,nomi = S.T.costruisci_ottimizzatore(cfg,params,8192,"cpu")
        for _,p in params:
            p.grad = torch.ones_like(p)
        opt.step()
        sched.step()
        norm = ["projector.norm.weight","projector.norm.bias"]
        mu = cfg["ottimizzatore"]["normuon"]["tensori"]
        gs = [mu,[n for n in nomi if n not in norm+mu],norm]
        st = dict(passo=1,ottimizzatore=opt.state_dict(),schedule=sched.state_dict())
        self.assertEqual(S.T.identita_checkpoint(Path("."),Path("."),m,opt)["gruppi"],gs)
        U.verifica_stato(st,1,gs,cfg)
        st["ottimizzatore"]["composto"]["normuon"]["param_groups"][0]["params"].reverse()
        with self.assertRaises(ValueError):
            U.verifica_stato(st,1,gs,cfg)

    def test_uscita_bloccante(self):
        with tempfile.TemporaryDirectory() as d:
            base = 'set -eu\nsource slurm/sviluppo.sh\nledger_note() { echo "$1"; }\ntrap sviluppo_esito EXIT\n'
            for indice,code,want in ((False,0,1),(True,0,0),(True,9,9)):
                if indice:
                    (Path(d)/"indice.json").write_text("{}")
                cmd = 'sha256sum() { shasum -a 256 "$@"; }\n'+base+f'exit {code}'
                r = subprocess.run(["bash","-c",cmd],env=dict(out=d,sha="a"*40,PATH="/usr/bin:/bin"),
                                   capture_output=True,text=True)
                self.assertEqual((r.returncode,r.stdout.strip()),(want,"failed" if want else "ok"),r.stderr)
