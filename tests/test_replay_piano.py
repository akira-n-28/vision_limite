from collections import Counter
import unittest

import replay_piano as A


class TestAssegnazione(unittest.TestCase):
    def blocco(self):
        testi = []
        for nome,n in sorted(A.CFG["quote"].items()):
            t,_,c = nome.partition("/")
            testi.extend([dict(compito="testo/"+t,meta=dict(analisi=dict(caso=c))) for _ in range(n)])
        return [[None]*6+[dict(testi[(i+j)%64],id=str(2*i+j)) for j in (0,1)] for i in range(64)]

    def test_scelta_riproducibile_e_cieca(self):
        b = self.blocco()
        pos = A.posizioni(b)
        self.assertEqual(Counter(pos),{6:32,7:32})
        self.assertEqual(Counter(A.caso(g[j]) for g,j in zip(b,pos)),A.CFG["quote"])
        for g in b:
            for r in g[6:]:
                r.update(risposta="?",reasoning_content="?")
        self.assertEqual(pos,A.posizioni(b))

    def test_rifiuta_bilancio_impossibile(self):
        b = self.blocco()
        b[0][6] = b[-1][6]
        with self.assertRaisesRegex(ValueError,"strati"):
            A.posizioni(b)

    def test_donatori_solo_train_scambio_senza_duplicati(self):
        ids = sorted(map(str,range(1024)),key=lambda x:A.ordine("donatori/0",x))
        geo = [dict(famiglia=i,png=[i]) for i in ids]
        lotti = [[dict(fonte="algebra",famiglia=i,png=i)] for i in ids]*2
        d,s = A.donatori(lotti,geo)
        self.assertTrue(s)
        self.assertTrue(all(f!=b[0]["famiglia"] for (f,h),b in zip(d,lotti)))
        self.assertEqual(Counter(d),Counter({(i,i):2 for i in ids}))
        self.assertEqual(A.donatori(lotti,geo[::-1]),(d,s))
        geo[0]["png"] = ["fuori"]
        with self.assertRaisesRegex(ValueError,"train"):
            A.donatori(lotti,geo)

    def test_ruoli(self):
        b = [dict(id=str(n),fonte="testo",compito="testo/sistema",png="vietato") for n in range(16384)]
        with self.assertRaisesRegex(ValueError,"ruoli"):
            A.assegna([b[i:i+8] for i in range(0,len(b),8)],[])
