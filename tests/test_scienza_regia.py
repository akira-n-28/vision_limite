from collections import Counter
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import continuazioni_intermedia as E
from continuazioni_regia import CS, J, S, H, preventivo, riserve
from test_scienza_trainer import vincoli


class Regia(unittest.TestCase):
    def test_catena_limiti_e_riserve(self):
        self.assertEqual(len(J.CATENA),9)
        self.assertEqual(sum(J.MINUTI),202+360+180)
        self.assertEqual(sum(J.MINUTI[i] for i in (3,4,5)),360)
        self.assertTrue(all(x.index("R1")<x.index("R2") for x in J.ORDINE.values()))
        self.assertEqual([x.index("R0") for x in J.ORDINE.values()],[0,1,2])
        self.assertLess(max(preventivo([dict(token=860)]*2048)["secondi"].values()),7200)
        self.assertGreater(min(preventivo([dict(token=2000)]*2048)["secondi"].values()),7200)
        v = vincoli()
        stime = {}
        runs = set()
        for via in J.ORDINE:
            for j,f in enumerate(H.REGIMI):
                stime[f"tecnica-{via}-{f}-24.riserva"] = j+1
                r = S.scientifica(via,f,v,"1"*64 if f=="R2" else None)
                self.assertEqual(S.valida(r),r)
                with tempfile.TemporaryDirectory() as d:
                    fpath = Path(d)/"ricetta.json"
                    CS.P.write_new_json(fpath,r)
                    self.assertEqual(H.T.carica_ricetta(fpath)[0],r)

                self.assertEqual(H.T.ricette.config_trainer(r)["seme"],2026122903)
                for n in r["addestramento"]["salvataggi"]:
                    runs.add(r["nome"]+f"-{n}.riserva")
        fisiche = riserve(stime)
        self.assertEqual(set(fisiche),runs)
        self.assertEqual(Counter(fisiche.values()),{1:6,2:9,3:6})

    def test_prenotazione_incompleta_limiti_e_duplicati(self):
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,SLURM_JOB_ID="33800"):
            root = Path(d).resolve()
            spesa = CS.Spesa(root)
            spesa.prenota("aggiornamenti",1,cella="a",passo=1)
            spesa.prenota("richieste",1,cella="a",passo="x")
            altra = CS.Spesa(root)
            self.assertEqual(altra.verifica()["token"],3072)
            altra.prenota("restituzione",120,cella="a",passo="x",effettivi=120)
            self.assertEqual(altra.verifica()["token"],120)
            for op,n,k in [("aggiornamenti",1,1),("decode",3,2),("richieste",1,"x"),("ce",33,0)]:
                self.assertRaises(ValueError,altra.prenota,op,n,cella="a",passo=k)
            for k in range(85):
                altra.prenota("richieste",1,cella="b",passo=k)
            self.assertRaises(ValueError,altra.prenota,"richieste",1,cella="b",passo=85)
            self.assertEqual(CS.Spesa(root).verifica()["token"],120+85*3072)

    def test_fisiche_unita_e_coppie(self):
        rows = [dict(id=str(j),condizione="somma") for j in range(16)]
        rows += [dict(id=str(16+j),condizione="puro",compito="testo/"+E.TESTI[j//4]) for j in range(16)]
        coppie = [[str(i),str(i+1)] for i in range(0,16,2)]
        cells = [f"scienza-{v}-{f}" for v in J.ORDINE for f in H.REGIMI]
        self.assertRaises(ValueError,E.fisiche,rows[:-1],cells)
        ctx = E.fisiche(rows,cells)
        self.assertEqual(Counter(c for _,c,_ in ctx),{"somma":144,"puro":112})
        esiti = [dict(cella=n,id=i,famiglia=str(int(i)//2),corretto=True,matematico=True)
                 for n,c,i in ctx]
        esiti[0]["corretto"] = False
        a = E.confronti(esiti,coppie,rows)
        self.assertEqual(a,E.confronti(esiti[::-1],[g[::-1] for g in coppie],rows))
        self.assertEqual(a[0]["guadagnati"],["0"])
        self.assertRaises(ValueError,E.confronti,esiti[:-1],coppie,rows)
        self.assertRaises(ValueError,E.confronti,esiti[:-1]+esiti[:1],coppie,rows)
        self.assertRaises(ValueError,E.bilancio,{"i":True},{"j":False})
