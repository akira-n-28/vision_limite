"""Dipendenze e ricostruzione ridotta con risposte note."""
import unittest
from copy import deepcopy

import test_matrice_valutazione as F
import batteria_rinvii as R
import batteria_esiti as V
from batteria_inferenza import I, valida, impronte
from test_soluzione import generata


class Esiti(unittest.TestCase):
    def setUp(self):
        _,self.fam,self.vis,self.fatti,ck = F.dati()
        self.rows = list(I.richieste(self.fam,self.vis,self.fatti,ck))
        self.p = F.proc(False)
        self.p.tokenizer.decode = lambda ids,**kw:"4" if ids==[5] else "altro"
        self.prime = {}
        self.d,self.w = {},{}
        for r in self.rows:
            k = I.identita(r)
            if r["compito"]=="estrazione":
                z = dict(chiave=list(k))
                self.prime[k] = dict(ingresso=z,fisica=R.firma(z),g=generata(self.fatti["x"]))
            if r["compito"]=="esatto":
                b,d = I.prepara(self.p,r,None,None,10000)
                self.d[I.contratto(r)],self.w[I.contratto(r)] = d,impronte(b)

    def materiali(self):
        return list(R.materializza(self.rows,self.vis,self.prime,self.p,10000))

    def test_false_e_troncate(self):
        k,l = list(self.prime)[:2]
        self.prime[k]["g"] = generata(self.fatti["x"].replace("(-2, 6)","(-2, 3)"))
        self.prime[l]["g"].update(eos=False,token_ids=[5]*128,passi=128,arresto="limite",token_generati=128)
        m = self.materiali()
        self.assertIn("(-2, 3)",m[0]["testo"])
        self.assertEqual([x["motivo"] for x in m if tuple(x["prima"])==l],["limite","limite"])
        self.prime[k] = self.prime[l]
        with self.assertRaisesRegex(ValueError,"altra cella"):
            self.materiali()

    def test_riuso_e_corruzioni(self):
        m = self.materiali()
        def puro(a):
            return R.testuali(self.rows,a,self.d,self.w,"decoder")
        piano,link = puro(m)
        self.assertEqual(len(piano),2)
        self.assertEqual(sum(r["riuso"] for r in link),len(link)-2)
        self.assertEqual(link[0]["fisica"],link[len(link)//2]["fisica"])
        for a in (m[:-1],m+m[:1],m[1:]+m[1:2]):
            with self.assertRaises(ValueError):
                puro(a)
        for k,bad in (("limite",64),("ids",[3])):
            a = deepcopy(m)
            a[0]["contratto"][k] = bad
            with self.assertRaises(ValueError):
                puro(a)
        with self.assertRaisesRegex(ValueError,"copertura fisica"):
            R.riconcilia(piano,link,{},self.p)
        g = dict(generata("4"),token_prompt=2,ttft_s=1,tempo_s=2)
        valida(self.p,g,3072,2)
        for change in (dict(testo="5"),dict(eos=False),dict(token_ids=[6,151643])):
            with self.assertRaises(ValueError):
                valida(self.p,dict(g,**change),3072,2)

    def test_da_richiesta_a_coppie(self):
        m = self.materiali()
        _,link = R.testuali(self.rows,m,self.d,self.w,"decoder")
        log = {tuple(x["chiave"]):dict(g=generata("4")) for x in link}
        for r in self.rows:
            log.setdefault(I.identita(r),dict(g=generata("4")))
        log.update(self.prime)
        for r in log.values():
            r["g"].update(ttft_s=1,tempo_s=2)
        ist = {i:I.V.estrai(t) for i,t in self.fatti.items()}
        keys = {i:dict(gold={o:I.G.gold(x,o) for o in I.G.ALGEBRICI},ordinata="1",fatti=self.fatti[i])
                for i,x in ist.items()}
        meta = {i:dict(presente=i=="x") for i in ist}
        fam = [dict(self.fam[0],tipo="pendenza")]
        ris,lett,diag,voti = V.correggi(fam,self.vis,meta,keys,ist,log)
        R.firma([ris,lett,diag])
        self.assertEqual((len(ris),len(lett),len(diag)),(24,12,24))
        self.assertEqual(ris[0]["costi"]["separata_autonoma"],dict(passi=4,tempo_s=4))
        prod = list(V.coppie(fam,meta,voti["integrata"]))[1]
        self.assertTrue(prod["stabile"] and prod["uguali_errate"])
        self.assertFalse(prod["entrambi"])
        faux = [dict(fam[0],tipo=t,famiglia=t) for t in ("apertura","pendenza")]
        ordre,idx = V.E.indici(faux)
        a,b,c = V.confronti("comune",faux,["integrata","simbolica"],ordre,idx,meta,voti)
        self.assertEqual(sum(x["primario"] for x in b),12)
        self.assertTrue(a and c)
        with self.assertRaisesRegex(ValueError,"popolazione"):
            list(V.E.confronta_vie({"integrata":{}},ordre,idx))
