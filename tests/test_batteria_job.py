"""Registro su disco e catena ridotta senza Slurm."""
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

import batteria_job as J
from batteria_job import Z, R, B, I
from test_matrice_valutazione import proc, dati
from test_soluzione import generata


class Catena(unittest.TestCase):
    def test_invio(self):
        src = Path("slurm/batteria.sbatch").read_text().split("source /home/lebone/")[0]
        self.assertLessEqual(sum(J.TEMPI[1:3]),72000)
        self.assertLessEqual(J.TEMPI[0]+J.TEMPI[3],3600)
        for i,op in enumerate(J.OPS):
            sha = "a"*40
            ids = list(map(str,range(40,40+i)))
            env = dict(C3_SHA=sha,SLURM_JOB_NAME=op,SLURM_JOB_ID="70",BAT_PRIOR=":".join(ids),
                       BAT_CERTIFICA="0",BAT_INCIDENTI="")
            def code(*args):
                return subprocess.run(["bash","-c",src,"fixture",*args],env=env,capture_output=True).returncode
            self.assertEqual(code(op,sha,*ids),0)
            for args in ([op,sha,*ids,"50"],[op,sha[:7],*ids],["estraneo",sha,*ids]):
                self.assertNotEqual(code(*args),0)
            env["SLURM_RESTART_COUNT"]="1"
            self.assertNotEqual(code(op,sha,*ids),0)

    def test_prefisso(self):
        base = Path("runs/ledger.tsv").read_bytes()
        sha = "a"*40
        with tempfile.TemporaryDirectory() as tmp, patch.object(J.C,"checkout"):
            root = Path(tmp).resolve()
            d = root/"123"
            d.mkdir()
            Z.pubblica(d/"dati.json",{})
            ix = dict(job="123",op=J.OPS[0],ok=True,sha=sha,precedenti={},piano=J.FIRMA,files=J.J.prodotti(d))
            Z.pubblica(d/"indice.json",ix)
            h = J.P.sha256_file(d/"indice.json")
            nota = f"sviluppo {J.TERMINE} {sha} indice {h} (uscita 0)"
            (root/"runs").mkdir()
            ledger = root/"runs/ledger.tsv"
            def prova(ids,commit=sha):
                with patch.object(J.C.A.guardia,"git",side_effect=[
                        sha.encode(),b"tesi/c3-essenziale",b"",b"",base,base]):
                    return J.legami(commit,ids)
            from contextlib import chdir
            with chdir(root),patch.object(J.J,"ROOT",root):
                ledger.write_bytes(base+f"oggi\t123\t{J.OPS[0]}\tok\t{nota}\n".encode())
                self.assertEqual(prova(["123"]),{"123":h})
                for ids,commit in [(["124"],sha),(["123"],"b"*40),([],sha)]:
                    with self.assertRaises(ValueError):
                        prova(ids,commit)
                (d/"dati.json").write_text("1")
                with self.assertRaisesRegex(ValueError,"prodotti"):
                    prova(["123"])
                ledger.write_bytes(b"X"+base[1:])
                with self.assertRaisesRegex(ValueError,"prefisso"):
                    prova([])

    def test_parziali(self):
        with tempfile.TemporaryDirectory() as tmp:
            d,e = [Path(tmp).resolve()/j/"risposte" for j in ("17","18")]
            for p in (d,e):
                p.mkdir(parents=True)
            piano = dict(a=1,b=2)
            def controlla(h,r,x):
                self.assertEqual(r["v"],x)
            Z.prenota(d.parent,"a",time.time()+500)
            Z.registra(d,"a",dict(fisica="a",job="17",v=1))
            Z.prenota(d.parent,"b",time.time()+500)
            (d/"b.json.part").write_text('{"dati":')
            self.assertEqual(Z.mancanti(piano,[d],controlla),["b"])
            with self.assertRaises(TimeoutError):
                Z.prenota(e.parent,"b",time.time()+200)
            Z.registra(e,"b",dict(fisica="b",job="18",v=2))
            self.assertEqual(Z.mancanti(piano,[d,e],controlla),[])
            with self.assertRaisesRegex(ValueError,"duplicata"):
                Z.registra(d,"a",dict(fisica="a",job="17",v=9))
            Z.registra(e,"a",dict(fisica="a",job="18",v=9))
            with self.assertRaisesRegex(ValueError,"duplicata"):
                Z.rileggi([d,e],piano)
            p = d/"a.json"
            p.write_text(p.read_text().replace('"v": 1','"v": 9'))
            with self.assertRaisesRegex(ValueError,"corrotta"):
                Z.rileggi([d],piano)

    def test_fisica(self):
        p = proc(False)
        p.tokenizer.decode = lambda ids,**kw:"4"
        r = next(r for r in I.richieste(*dati()[1:]) if r["compito"]=="esatto")
        b,d = I.prepara(p,r,None,None,10000)
        k = I.contratto(r)
        piano,link = R.testuali([r],[],{k:d},{k:B.impronte(b)},"generatore")
        h = next(iter(piano))
        n = len(d["ids"])
        g = dict(generata("4"),token_prompt=n,ttft_s=1,tempo_s=2)
        z = dict(via="puro",passi=2,lunghezza=0,argmax=5,finiti=True,prefill=n,sonda=True)
        rec = dict(fisica=h,job="42",ingresso=piano[h][2],g=g,controllo=z,allocati=1,riservati=2)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp).resolve()/"42/risposte"
            dest.mkdir(parents=True)
            Z.registra(dest,h,rec)
            records = Z.rileggi([dest],piano)
            v = R.riconcilia(piano,link,records,p)
            self.assertTrue(J.E.E.voto(v[I.identita(r)]["g"],"somma","4")["successo"])
            records[h]["ingresso"]["generatore"] = "altro"
            with self.assertRaisesRegex(ValueError,"generatore"):
                R.riconcilia(piano,link,records,p)
