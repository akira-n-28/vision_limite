import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import fixture_vl as F
import matrice_catena as C
from matrice_catena import A, M, T


class Catena(unittest.TestCase):
    def test_lotto_e_maschere(self):
        names = [str(i) for i in range(8)]
        png = {n:n.encode() for n in names}
        examples = [F.esempio(64,64+32*(j%2),j,[1],[2,3]) for j in range(8)]
        b = T.collate(examples)
        righe = []
        for n,e in zip(names,examples):
            p = len(e.patches[0])
            ids = e.input_ids.tolist()
            righe.append(dict(id=n,passo=0,prefisso=len(e)-3,lunghezza=len(e),patch=p,token=3,
                sha_png=hashlib.sha256(png[n]).hexdigest(),sha_patch=hashlib.sha256(e.patches[0]).hexdigest(),
                griglia=list(e.grids[0]),sha_target=A.C.impronta(ids[-3:]),sha_prefisso=A.C.impronta(ids[:-3]),
                visivi=p//4,padding=b["input_ids"].size(1)-len(e),larghezza=b["input_ids"].size(1),
                padding_patch=b["pixel_values"].size(1)-p))
        C.campione(0,names,examples,b,righe,png)
        for k in ("input_ids","pixel_values","spatial_shapes","pixel_attention_mask","labels","position_ids"):
            altered = b[k].clone()
            altered[0,0] += 1
            with self.subTest(k=k), self.assertRaises(ValueError):
                C.campione(0,names,examples,dict(b,**{k:altered}),righe,png)

    def test_parser(self):
        gpu = Path("slurm/train.sbatch").read_text().split("source /home/lebone/")[0]
        src = Path("slurm/recupero_c3.sbatch").read_text()
        cpu = "set -eu\nOUTPUT_ROOT=demo\n"+src[src.index("op=$1"):src.index("export SEED=")]
        for i,op in enumerate(C.OPS):
            sha = "a"*40
            ids = list(map(str,range(40,40+i)))
            env = dict(C3_SHA=sha,SLURM_JOB_NAME=op,SLURM_JOB_ID="70",SV_PRIOR=":".join(ids))
            def code(shell,*a):
                return subprocess.run(["bash","-c",shell,"test",*a],env=env,capture_output=True).returncode
            if op in C.TRAIN:
                path = str(M.percorso(C.TRAIN[op]))
                self.assertEqual(code(gpu,path,"--fino-al-passo","8192"),0)
                for args in ([path],[path,"--fino-al-passo","8192","--continua"],
                             [path,"--fino-al-passo","4096"],["altra.json","--fino-al-passo","8192"]):
                    self.assertNotEqual(code(gpu,*args),0)
                env["SV_PRIOR"] += ":48"
                self.assertNotEqual(code(gpu,path,"--fino-al-passo","8192"),0)
            else:
                self.assertEqual(code(cpu,op,sha,*ids),0)
                self.assertNotEqual(code(cpu,op,sha,*ids,"50"),0)

    def test_destinazione_pendente(self):
        with tempfile.TemporaryDirectory() as d,patch.object(M,"ROOT",Path(d).resolve()/"recupero-c3"):
            C.destinazioni([],"a"*40)
            p = M.run("memoria-esplicita")
            p.parent.mkdir()
            p.symlink_to("assente")
            with self.assertRaises(ValueError):
                C.destinazioni([],"a"*40)

    def test_richiesta_e_predecessore(self):
        c = C.TRAIN["mv-mt-cc"]
        path = M.percorso(c)
        with tempfile.TemporaryDirectory() as d,patch.object(M,"ROOT",Path(d).resolve()/"recupero-c3"), \
                patch.dict(os.environ,SLURM_JOB_ID="2",CONFIG_PATH=str(path),SLURM_JOB_NAME="mv-mt-cc",SV_PRIOR="1"):
            dest = M.run(c)
            raw = T.carica_ricetta(path)
            C.richiesta("mv-mt-cc",path,8192,raw,"2",dest,"cuda:0",["1"])
            for k,ids in ((4096,["1"]),(8192,["1","3"])):
                with self.assertRaises(ValueError):
                    C.richiesta("mv-mt-cc",path,k,raw,"2",dest,"cuda:0",ids)
            # Una base pulita senza il job richiesto, indipendente dal checkout di chi esegue il test.
            sha = "a"*40
            base = Path("runs/ledger.tsv").read_bytes()
            with patch.object(C,"checkout"), patch.object(A.guardia,"git",side_effect=[
                    sha.encode(),b"tesi/c3-essenziale",b"",b"",base]), self.assertRaisesRegex(ValueError,"predecessori"):
                C.legami(sha,["1"])
            self.assertFalse(dest.exists())

    def test_certificazione_fallita(self):
        with tempfile.TemporaryDirectory() as d:
            shell = ('set -eu\nsource slurm/sviluppo.sh\nledger_note() { echo "$1"; }\n'
                     'trap sviluppo_esito EXIT\nexit ')
            for code in ("0","1"):
                r = subprocess.run(["bash","-c",shell+code],text=True,capture_output=True,
                                   env=dict(out=d,sha="a"*40,SLURM_JOB_NAME="mv-mt-cc"))
                self.assertEqual((r.returncode,r.stdout.strip()),(1,"failed"))
