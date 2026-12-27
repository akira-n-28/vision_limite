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
