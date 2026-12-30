from types import SimpleNamespace
import unittest

import finale_piano as L
import finale_modelli as M
from test_matrice_valutazione import proc
from test_soluzione import generata


class Piano(unittest.TestCase):
    def test_ingressi_bianco_rettangolare_puro_prefill(self):
        for mem,via in [(True,"memoria"),(False,"c3"),(False,"diretto")]:
            p = proc(mem)
            r = dict(dest=via+"-R1",domanda="Find x.",compito="testo/sistema",condizione="neutra",
                     limite=3072,png=dict(bianco=[96,64]))
            b,s = L.ingresso(p,r,None,4096)
            self.assertEqual(s["prompt"]["griglie"],[[4,6]])
            self.assertTrue((b["pixel_values"]==255).all())
            self.assertNotEqual(b["input_ids"][0,-2:].tolist(),[151665,151666])
            b,v = L.ingresso(p,dict(r,png=None,condizione="puro"),None,4096)
            self.assertEqual(set(b),{"input_ids","attention_mask"})
            self.assertEqual(v["prompt"]["input"],s["residuo"])
            with self.assertRaises(ValueError):
                L.ingresso(p,dict(r,compito="algebra/lettura"),None,4096)
            with self.assertRaises(ValueError):
                L.ingresso(p,r,None,3072)
            for k,lim in L.BREVI.items():
                b,_ = L.ingresso(p,dict(r,condizione=k,limite=lim,compito="algebra/estrazione"),None,4096)
                self.assertEqual(b["input_ids"][0,-2:].tolist(),[151665,151666])

    def test_id_png_e_ordine(self):
        xs = [L.G.Istanza((1,-3),(-2,y),(-2,-5),(1,1),stile={"width":96,"height":64}) for y in (6,7)]
        g = dict(ids=["B","A"],png=["h","j"],specifiche=[L.G.specifica(x) for x in xs])
        vis = {}
        for i,h,x in zip("AB","hj",xs):
            q = L.G.domanda(x,"somma")
            vis[i] = dict(png=h,dimensioni=[96,64],somma=q,prodotto=L.G.domanda(x,"prodotto"),
                          senza_figura=dict(somma=L.G.premesse(x)+"\n"+q))
        self.assertEqual(L.associa([g],vis)["A"][1],xs[0])
        vis["A"]["png"],vis["B"]["png"] = "j","h"
        with self.assertRaises(ValueError):
            L.associa([g],vis)

    def test_decoder_duplicato_rinvio_e_cache(self):
        a,b = "c3-R0","c3-R1"
        stati = {a:{"decoder":"uno"},b:{"decoder":"due"}}
        r = dict(dest=a,png=None,uso="x",limite=3072,condizione="puro",inizio=True,contratto={"ids":[1]})
        h = L.fisica(r,r["contratto"],stati,"p")
        self.assertNotEqual(h,L.fisica(dict(r,dest=b),r["contratto"],stati,"p"))
        x = dict(r,fisica=h)
        self.assertEqual(len(L.ordina([x,dict(x,uso="y")],True)),1)
        for y in (dict(x,dest=b),dict(x,png="img"),dict(x,contratto={"ids":[2]})):
            with self.assertRaises(ValueError):
                L.ordina([x,y],True)
        with self.assertRaises(ValueError):
            M.F.vuota(SimpleNamespace(get_seq_length=lambda:1))
        with self.assertRaises(ValueError):
            M.F.vuota(SimpleNamespace(get_seq_length=lambda:0,_limite_bank=object()))

    def test_premesse_errate_degeneri_e_assenze(self):
        s = ("f is a parabola with vertex A(0, 0) that also passes through B(1, 1). "
             "g is a line through D(1, 2) and C(0, 1).")
        q = "Sum?"
        o = L.secondo(generata(s),q)
        self.assertEqual(o["implicata"]["somma"],"1")
        self.assertEqual(o["domanda"],L.normalizza(s+"\n"+q,q))
        self.assertNotIn("boxed",o["domanda"])
        self.assertTrue(L.secondo(generata(s.replace("B(1","B(0")),q)["astensione"])
        with self.assertRaises(ValueError):
            L.materializza([], {})
        with self.assertRaises(ValueError):
            L.normalizza(s+"\npendenza: dx = -1, dy = -1\n"+q,q)
