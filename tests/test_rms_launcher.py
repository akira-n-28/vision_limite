from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import rms_memoria as M


class Launcher(unittest.TestCase):
    @patch.object(M,"ROOT",Path.cwd())
    def test_confini(self):
        # Esegue il vero case in isolamento, senza prologo, ledger o Slurm.
        src = Path("slurm/recupero_c3.sbatch").read_text()
        shell = 'set -eu\nOUTPUT_ROOT=demo\n' + src[src.index("op=$1"):src.index("export SEED=")]
        shell += 'echo "$modo ${args[*]}"'
        for i,op in enumerate(M.OPERAZIONI):
            ids = [str(40+j) for j in range(i)]
            sha = "a"*40
            env = dict(C3_SHA=sha,SLURM_JOB_NAME=op,SLURM_JOB_ID="50",SEED="20261225",
                       HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",SLURM_JOB_GPUS="0" if i else "")
            path = M.ROOT/"50"
            self.assertEqual(M.argomenti(op,path,ids,env),sha)
            for args,e in [(ids+["1"],env),(ids,dict(env,SEED="1")),(ids,dict(env,C3_SHA="x")),
                           (ids,dict(env,SLURM_JOB_NAME="mv-ingressi"))]:
                with self.assertRaises(ValueError):
                    M.argomenti(op,path,args,e)
            def run(name,rev,*args):
                return subprocess.run(["/bin/bash","-c",shell,"fixture",name,rev,*args],env=env,
                                      capture_output=True,text=True)
            out = run(op,sha,*ids)
            self.assertEqual(out.returncode,0,out.stderr)
            self.assertEqual(out.stdout.strip().split(),["gpu" if i else "cpu","scripts/rms_memoria.py",
                                                         op,"demo/recupero-c3/50",*ids])
            for args in [(op,sha,*ids,"1"),(op,sha[:7],*ids),(op+"-alt",sha,*ids),(op,sha,"../42")]:
                self.assertNotEqual(run(*args).returncode,0)
