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
        O.argomenti("oc",path,4096,arg,sha,dest)
        for k in (None,1024,4095,4097,8192,4096.0):
            with self.assertRaises(ValueError):
                O.argomenti("oc",path,k,arg,sha,dest)
        for f,d,s in ((path,dest,O.STORICO),(path,dest,"a"),(S.file_ricetta("oe"),dest,sha),
                      (path,J.destinazione("oe"),sha)):
            with self.assertRaises(ValueError):
                O.argomenti("oc",f,4096,arg,s,d)

    def test_assenza_coda_e_prefisso(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            run = root/"run"
            with self.assertRaises(ValueError):
                O.struttura(run,S.TAPPE)
            ck = run/"checkpoint"
            ck.mkdir(parents=True)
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
            x = dict(registri={"passi.jsonl":{"sha256":sha256(b"abc").hexdigest()}})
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
