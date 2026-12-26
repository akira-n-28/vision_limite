"""Solo fixture in memoria, nessun addestramento o modello modificato."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import sensibilita_piano as D
from sensibilita_piano import S


class Cifre:
    def __call__(self, x, **kw):
        return dict(input_ids=list(map(ord,x)))

    def decode(self, ids, **kw):
        return "".join(map(chr,ids))


def esempio(testo):
    return dict(ids=list(map(ord,testo)), testo=testo, maschera=1, posizioni=1, tensori={})


class Piano(unittest.TestCase):
    def test_prefisso_negativo_con_cifra(self):
        xx = list(map(esempio, ["x=-2?", "x=-4?"]))
        s = S.contrasto(Cifre(), xx, "algebra", ["-12","-14"])
        self.assertEqual((s["cifre"], s["prefisso"], s["posizione"]), (1, r"\boxed{-1", 3))
        self.assertEqual(s["token"], [50,52])
        t = S.contrasto(Cifre(), xx, "lettura", ["-2","-4"])
        self.assertEqual(t["prefisso"], "-")
        self.assertFalse(S.contrasto(Cifre(), [xx[0],esempio("x=-42?")], "lettura", ["-2","-4"])["allineata"])

    def test_copertura(self):
        vis = {f"{t}-{j:02}":dict(png=["a","b"], dimensioni=[544,544]) for t in S.INDICI for j in S.INDICI[t]}
        rows = S.matrice(vis)
        for err in (rows[1:], rows[1:]+[rows[-1]], [dict(rows[0], limite=3072)]+rows[1:]):
            with self.assertRaisesRegex(ValueError, "copertura"):
                S.copertura(err)

    def test_rinvio(self):
        r = dict(blocco="I", assetto="completo", nome="pendenza-13", membro="A", compito="algebra",
                 contesto="512", limite=8, ingresso="x", immagine="x", ordine=3, riuso=None)
        x = dict(ids=[1], png="a", tensori="x")
        args = [r,x,dict(pesi="I"),dict(eos=9),dict(storia=[])]
        r.update(identita=S.identita(*args))
        a = dict(r, contesto="nativo")
        self.assertEqual(S.rinvio(a,r),3)
        for j,k,v in [(0,"limite",9),(0,"assetto","001"),(1,"png","b"),(1,"tensori","y"),
                      (2,"pesi","V"),(3,"eos",10),(4,"storia",[4])]:
            dati = args.copy()
            dati[j] = dict(dati[j], **{k:v})
            with self.assertRaisesRegex(ValueError, "riuso"):
                S.rinvio(dict(a,identita=S.identita(*dati)), r)
