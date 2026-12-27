"""Contratto della riserva su fixture, senza fonti del cluster."""
from copy import deepcopy
import unittest

import rms_piano as R
from test_memoria import esempio


def fixture():
    out = []
    for c in range(2):
        for j,t in enumerate(R.A.CICLO):
            s = (c+(j//2 if t=="mm" else 0))%2
            def row(i):
                k = str(i) if t!="mm" else f"mm{i}"
                return dict(scena=t+k,sha256=k,famiglia=k,domanda="sum of" if i%2==0 else "product of")
            out.append(dict(tipo=t,serie=s,righe=[row(s*8+i) for i in range(8)]))
    return out


class Piano(unittest.TestCase):
    def test_ordine_rifiuti(self):
        old = fixture()
        batches = R.programma(old)
        order = list(map(R.firma,batches))
        self.assertEqual(len(set(order)),22)
        for k,b in enumerate(batches,1):
            R.autorizza(order,k,b)
            c,j = divmod(k-1,8)
            self.assertEqual(b["tipo"],R.A.CICLO[j])
            if j%2:
                self.assertEqual(b["righe"],old[((c+j//2)%2)*8+1]["righe"])
            else:
                ids = [2,1,4,3,6,5,8,7,12,15]
                del ids[(c%5)*2:(c%5)*2+2]
                self.assertEqual([int(x["sha256"]) for x in b["righe"]],ids)
        bad = deepcopy(batches[4])
        bad["righe"][0] = old[4]["righe"][0]
        for k,b in [(1,{}),(5,bad),(1,batches[1]),(417,batches[0]),(0,batches[-1])]:
            with self.assertRaises(ValueError):
                R.autorizza(order,k,b)
        old[2]["righe"][2]["famiglia"] = "0"
        with self.assertRaises(ValueError):
            R.programma(old)

    def test_lotto_label_pixel(self):
        lot = R.programma(fixture())[0]
        ids = [r["scena"] for r in lot["righe"]]
        ex = {("compatta",x):esempio(8,i) for i,x in enumerate(ids)}
        for e in ex.values():
            e.labels[-1] = 9
        key = R.firma(lot)
        expected = R.misura_batch(R.T.collate(list(ex.values())))
        plan = dict(ordine=[key],righe={r["scena"]:dict(sha=r["sha256"]) for r in lot["righe"]},
                    lotti={key:dict(ids=ids,tipo="figura",compatta=expected)})
        def read():
            return R.consuma(plan,ex,"compatta","rms",1,lot)[1]
        self.assertEqual(read()["n"],8)
        e.labels[-1] = 10
        with self.assertRaises(ValueError):
            read()
        e.labels[-1] = 9
        e.patches[0][0,0] ^= 1
        with self.assertRaises(ValueError):
            read()
