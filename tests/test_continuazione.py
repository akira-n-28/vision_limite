from hashlib import sha256
from pathlib import Path
import tempfile
import unittest

import continuazione_origini as O
from continuazione_origini import S, J


class Origini(unittest.TestCase):
    def test_confini(self):
        path = S.file_ricetta("oc")
        arg = S.T.carica_ricetta(path)
        dest = J.destinazione("oc")
        sha = "1"*40
        O.argomenti("oc",path,8192,arg,sha,dest)
        for k in (None,1024,4096,8191,8193,8192.0):
            with self.assertRaises(ValueError):
                O.argomenti("oc",path,k,arg,sha,dest)
        for f,d,s in ((path,dest,O.STORICO),(path,dest,"a"),(S.file_ricetta("oe"),dest,sha),
                      (path,J.destinazione("oe"),sha)):
            with self.assertRaises(ValueError):
                O.argomenti("oc",f,8192,arg,s,d)

    def test_assenza_coda_e_prefisso(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            run = root/"run"
            with self.assertRaises(ValueError):
                O.struttura(run,S.TAPPE)
            ck = run/"checkpoint"
            ck.mkdir(parents=True)
            (run/"predizioni").mkdir()
            for k in S.TAPPE:
                p = ck/f"passo-{k:06d}"
                p.mkdir()
                for n in ("identita.json","vl_config.json",S.PESI_FILE,"stato.pt"):
                    (p/n).touch()
            for n in ("passo-004096","passo-000512"):
                (ck/"ULTIMO").write_text(n+"\n")
                with self.assertRaises(ValueError):
                    O.struttura(run,S.TAPPE)
            (ck/"ULTIMO").write_text("passo-001024\n")
            O.struttura(run,S.TAPPE)
            (ck/"passo-002048").mkdir()
            with self.assertRaises(ValueError):
                O.struttura(run,S.TAPPE)
            copia = root/"prima"
            (copia/"checkpoint").mkdir(parents=True)
            (copia/"checkpoint/ULTIMO").write_bytes((ck/"ULTIMO").read_bytes())
            (copia/"passi.jsonl").write_bytes(b"abc")
            p = run/"passi.jsonl"
            x = dict(checkpoint={"1024":{}},registri={"passi.jsonl":{"sha256":sha256(b"abc").hexdigest()}})
            for b in (b"abb",b"abcd"):
                p.write_bytes(b)
                with self.assertRaises(ValueError):
                    O.prefissi(run,copia,x)
                self.assertEqual(p.read_bytes(),b)
            p.write_bytes(b"abc")
            O.prefissi(run,copia,x)
            x["registri"]["passi.jsonl"]["sha256"] = "0"*64
            with self.assertRaises(ValueError):
                O.prefissi(run,copia,x)


class Misure(unittest.TestCase):
    def test_grafico_e_testo(self):
        from sviluppo_piano import confronto, PURO
        s = "f is a parabola with vertex P(3, 3) that also passes through W(1, -5). g is a line through A(0, 6) and U(2, 0)."
        k = dict(fatti=s,operazione="somma",gold="15/2")
        a = dict(domanda=s+"\n?",prompt=[1])
        g = dict(a,immagine="a",sha256="a",forma=[1],pixel="a")
        b = dict(g,immagine="b",sha256="b",pixel="b")
        x = {PURO:a,"bianco":b,"coerente":g,"estrazione":g}
        confronto(x,k)
        for err in (dict(g,domanda="?"),dict(g,prompt=[2]),dict(g,immagine="altra"),dict(g,pixel="altro")):
            with self.assertRaises(ValueError):
                confronto(dict(x,coerente=err),k)

    def test_vertice_non_basta(self):
        from sviluppo_esiti import ruoli
        s = "f is a parabola with vertex P(3, 3) that also passes through W(1, -5). g is a line through A(0, 6) and U(2, 0)."
        r = ruoli(s.replace("-5","-4").replace("A(0, 6) and U(2, 0)","U(2, 0) and A(0, 6)"),dict(fatti=s))
        self.assertTrue(all(r[n]["con_lettera"] for n in ("vertice","retta_1","retta_2")))
        self.assertFalse(r["parabola"]["coordinate"])


class Ingresso(unittest.TestCase):
    def test_cli(self):
        import subprocess
        import os
        import sys
        f = str(S.file_ricetta("oc"))
        env = dict(os.environ,SLURM_JOB_ID="123",SLURM_JOB_NAME="mv-cp-t-oc",C3_SHA="f"*40,SV_PRIOR="122")
        src = Path("slurm/train.sbatch").read_text().split("source /home/lebone/")[0]
        def shell(*args):
            return subprocess.run(["bash","-ec",src,"fixture",*args],env=env,capture_output=True).returncode
        opt = ["--fino-al-passo","8192","--continua"]
        self.assertEqual(shell(f,*opt),0)
        self.assertEqual(shell(str(S.file_ricetta("oe")),*opt),2)
        for args in (["--continua"],["--fino-al-passo","4096","--continua"],["--fino-al-passo","4096","--continua-4096"],opt[:-1]):
            self.assertEqual(shell(f,*args),2)
            if args[-1]=="--continua":
                cmd = [sys.executable,"-B","scripts/pilota1_addestramento.py","ricetta",f,*args]
                r = subprocess.run(cmd,env=env,capture_output=True,text=True)
                self.assertIn("continuazione non canonica",r.stderr)

    def test_blocco_sotto_lock(self):
        from unittest.mock import patch
        import continuazione_job as K
        import torch
        with tempfile.TemporaryDirectory() as d,patch.object(J,"ROOT",Path(d).resolve()/"outputs/recupero-c3"):
            env = dict(OUTPUT_ROOT=str(J.ROOT.parent))
            dest = J.destinazione("oc")
            dest.mkdir(parents=True)
            reg = dest/"tentativi.jsonl"
            reg.write_bytes(b"originale")
            with patch.dict("os.environ",SLURM_JOB_ID="23",SLURM_JOB_NAME="mv-cp-t-oc",
                            C3_SHA="a"*40,SV_PRIOR="22"),patch.object(K,"verifica",side_effect=ValueError("prova CPU")):
                with self.assertRaisesRegex(ValueError,"prova CPU"):
                    S.T.esegui_ricetta(S.file_ricetta("oc"),"23",env=env,device=torch.device("cpu"),
                                      fino_al_passo=8192,continua=True)
            self.assertEqual(list(dest.iterdir()),[reg])
            self.assertEqual(reg.read_bytes(),b"originale")

    def test_certificato_unico(self):
        from unittest.mock import patch
        from contextlib import ExitStack
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as st:
            root = Path(tmp).resolve()
            cpu = root/"123"
            cpu.mkdir()
            run = root/"run"
            (run/"checkpoint").mkdir(parents=True)
            (run/"checkpoint/ULTIMO").write_bytes(b"passo-004096\n")
            x = dict(registri={},checkpoint={"4096":dict(adapter="fixture")})
            for mod,n,v in ((S,"confronta_prefisso",None),(S.D,"verifica",None),(S,"autentica",None),
                            (S,"prefisso",([],set())),(J,"destinazione",run),(O,"argomenti",None),
                            (O,"origine",x),(O,"prefissi",None),(O,"permesso",dict(tentativo=2)),
                            (O.subprocess,"run",None)):
                st.enter_context(patch.object(mod,n,return_value=v))
            check = st.enter_context(patch.object(O,"attestazione"))
            O.certifica(root,cpu,"a"*40)
            self.assertEqual(check.call_count,4)
            for c in S.CELLE:
                p = cpu/c/"permesso.json"
                self.assertEqual(S.leggi_json(p),dict(tentativo=2))
                with self.assertRaises(FileExistsError):
                    S.P.write_new_json(p,{})
