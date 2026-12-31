from collections import Counter
import unittest

import architetture_dati as D
import architetture_ingresso as I
from test_continuazioni_contratto import Tok,proc


class Dati(unittest.TestCase):
    def test_tabella_duplicati_pixel_e_chiavi(self):
        for j in (0,16,32,160,288):
            s,r,_,raw = D.tabella("train",j,"prova"+str(j))
            self.assertEqual(len(set(x["id"] for x in r)),4)
            self.assertEqual([x["png"] for x in r],sum(([h]*2 for h in s["png"]),[]))
            self.assertEqual(r[0]["domanda"],r[2]["domanda"])
            self.assertNotEqual(r[0]["risposta"],r[2]["risposta"])
            self.assertEqual(r[1]["risposta"]==r[3]["risposta"],j<32)
            if j<32:
                continue
            for mem in (False,True):
                p=proc(mem)
                p.tokenizer=Tok()
                x=dict(r[1],tipo="tabella")
                self.assertTrue(I.K.breve(x["compito"]))
                e,a=I.serializza(p,x,raw[0],2048)
                self.assertEqual((a["prefill"],int(e.labels[a["prompt"]])),(0,151665))
                self.assertRaises(ValueError,I.serializza,p,x,raw[1],2048)
                self.assertRaises(ValueError,I.serializza,p,dict(x,reasoning_content=""),raw[0],2048)
                self.assertRaises(ValueError,I.serializza,p,dict(x,domanda="Wrong"),raw[0],2048)
                self.assertRaises(ValueError,I.serializza,p,x,raw[0],10)

    def test_spazio_e_verso_ricalcolato(self):
        used,stat=set(),{}
        fam=list(D.visivi("sviluppo","spazio",8,used,stat))
        self.assertEqual(Counter(x["iniziale"] for x,_ in fam),dict(left=2,right=2,above=2,below=2))
        for x,r in fam:
            self.assertNotEqual(r[0]["risposta"],r[1]["risposta"])
            self.assertEqual(r[0]["domanda"],r[1]["domanda"])
            spec=x["spec"][0]
            _,layout=D.synth.render(spec,layout=True)
            next(a for a in layout["items"] if a["kind"]=="text")["text"]="?"
            self.assertRaises(ValueError,D.verso,spec,layout,x["etichette"],x["asse"])

    def test_replay_intero_micro_e_donatori(self):
        records=[]
        pngs={}
        for i in range(8):
            spec,_,_,raw=D.tabella("train",i,str(i))
            h=spec["png"][0]
            pngs[h]=raw[0]
            r=D.B.record(str(i),"testo","testo/sistema","Find x.",D.B.box(3),derivazione="x + 1 = 4.")
            records.append(dict(r,donatore=h,tipo="replay"))
        for mem in (False,True):
            p=proc(mem)
            p.tokenizer=Tok()
            es,rows,m=I.lotto(p,records,pngs,2048,0)
            self.assertEqual(sum(bool(e.patches) for e in es),8)
            self.assertEqual(len(m),1)
            self.assertEqual(m[0]["peso"],1.)
            self.assertEqual(I.contabilita(rows)["totale"]["quota_token"],1.)
            self.assertRaises(ValueError,I.lotto,p,records,dict(pngs,**{h:next(iter(pngs.values()))}),2048,0)
        v=[dict(pos=j,id=x["id"],png=x["donatore"] if j!=7 else None,donatore=j==6)
           for j,x in enumerate(records)]
        grids={h:[22,32] for h in pngs}
        self.assertEqual(len(I.griglie(v,grids)),7)
        v[6]["png"]=None
        self.assertRaises(ValueError,I.griglie,v,grids)
