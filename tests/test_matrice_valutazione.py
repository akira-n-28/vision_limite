from hashlib import sha256
import io
import re
import unittest
from unittest.mock import patch

from PIL import Image
from limite_vl import processing as PR
import matrice_esiti as E
import matrice_ingressi as I
from test_soluzione import generata


class Tokenizer:
    def apply_chat_template(self,history,**kw):
        return "<|im_start|>user\n"+history[0]["content"]+"\nassistant\n"

    def __call__(self,s,**kw):
        m = {PR.VISION_START:151652,PR.VISION_END:151653,PR.IMAGE_PAD:151655,
             "<think>":151665,"</think>":151666}
        tok = list(re.finditer("|".join(map(re.escape,m))+r"|.",s,re.S))
        return dict(input_ids=[m.get(k.group(),ord(k.group()[0])) for k in tok],
                    offset_mapping=[k.span() for k in tok])


def proc(mem):
    p = object.__new__(PR.LimiteVLProcessor)
    p.memory,p.special_tokens,p.tokenizer,p.patch_order,p.max_patches = mem,[],Tokenizer(),"rows",4096
    return p


def dati():
    b = io.BytesIO()
    Image.new("RGB",(96,64),"black").save(b,format="PNG")
    raw = b.getvalue()
    f = [dict(famiglia="f",ids=["x","y"],testo=True)]
    v = {i:dict(id=i,png=sha256(raw).hexdigest(),ordinata="Y?",estrazione="D?",somma="S?",prodotto="P?")
         for i in ("x","y")}
    a = I.G.Istanza((1,-3),(-2,6),(-2,-5),(1,1))
    fatti = dict.fromkeys(v,I.G.premesse(a))
    return raw,f,v,fatti,dict.fromkeys(I.CELLE,"8192")


class Contratti(unittest.TestCase):
    def test_interfacce(self):
        raw,*args = dati()
        rows = list(I.richieste(*args))
        for v in (*I.VIE,"puro"):
            r = next(r for r in rows if r["modello"]==v and r["testo"])
            p = proc(v=="memoria")
            b,d = I.prepara(p,r,raw if v!="puro" else None,[96,64],10000)
            with patch.object(I.pilota,"genera") as spy:
                m = type("M",(),dict(_bank=None,readers=range(4)))()
                I.inoltra(m,p,r,b)
                spy.assert_called_once_with(m,b,v!="puro",r["limite"],p.tokenizer)
            if v!="puro":
                with self.assertRaises(ValueError):
                    I.inoltra(m,p,dict(r,modello="puro"),b)
                with self.assertRaises(ValueError):
                    I.prepara(p,dict(r,png="altro"),raw,[96,64],10000)

    def test_autonomia(self):
        _,f,v,fatti,ck = dati()
        rows = list(I.richieste(f,v,fatti,ck))
        for alterate in (rows[:-1],rows+[rows[0]],rows[:-1]+[rows[0]]):
            with self.assertRaises(ValueError):
                I.copertura(rows,alterate)
        r = next(r for r in rows if r["compito"]=="separata")
        errata = fatti["x"].replace("(-2, 6)","(-2, 3)")
        t,sol,err = I.dinamica(r,v,generata(errata))
        self.assertIn("(-2, 3)",t["testo"])
        self.assertEqual(sol["somma"],"5")
        with patch.object(I.V,"risolvi",return_value=dict(sol,somma="999")), \
             patch.object(I.L.D,"indipendente",return_value=dict(sol,somma="999")):
            self.assertEqual(t,I.dinamica(r,v,generata(errata))[0])
        with self.assertRaises(ValueError):
            I.prepara(proc(False),t,None,None,3072)
        self.assertIsNone(I.dinamica(r,v,generata("niente"))[0])
        def autonomi(facts):
            return [x for x in I.richieste(f,v,facts,ck) if x["compito"] in ("estrazione","ordinata","integrata","separata")]
        self.assertEqual(autonomi(fatti),autonomi(dict.fromkeys(v,errata)))

    def test_voti(self):
        g = generata(r"Alternative derivation. \boxed{4}")
        self.assertTrue(E.voto(g,"somma","4")["successo"])
        self.assertFalse(E.voto(generata(r"\boxed{5} then \boxed{4}"),"somma","4")["successo"])
        with self.assertRaises(ValueError):
            E.voto(None,"somma","4")
        tr = dict(g,eos=False,token_ids=[5]*3072,passi=3072,token_generati=3072,arresto="limite")
        self.assertFalse(E.voto(tr,"somma","4")["successo"])
        self.assertFalse(E.separata(generata("??"),None,"Q","somma","4")["successo"])
        v = E.voto(g,"prodotto","1")
        s = E.famiglia("pendenza",[dict(prodotto=v,somma=v)]*2)
        self.assertTrue(s["stabile"])
        self.assertFalse(s["prodotto"] or s["congiunto"])

    def test_diagnosi(self):
        a = I.G.Istanza((1,-3),(-2,6),(-2,-5),(1,1))
        s = I.C.risposte(a,"somma")["C"]+"\n</think>\na = 2\na = 3"
        z = E.diagnostica(s,a,"somma")
        for nome in ("a","m","f","g","polinomio_grafico","polinomio_proprio","delta","viete"):
            self.assertEqual(z["prima"][nome],"esatto",nome)
        self.assertEqual(z["riscrittura"]["a"],"contraddittorio")

    def test_appaiati(self):
        fam = [dict(tipo=t,famiglia=t+str(j)) for t in ("pendenza","apertura") for j in range(2)]
        ordine,idx = E.indici(fam)
        self.assertEqual(idx.shape,(10000,4))
        self.assertTrue((idx[:,:2]<2).all() and (idx[:,2:]>=2).all())
        tab = {f:dict.fromkeys(I.CELLE,0) for _,f in ordine}
        for j in range(3):
            tab[ordine[j][1]]["memoria-esplicita"]=1
        tab[ordine[2][1]]["diretto-compatta"]=1
        v = {x["contrasto"]:x for x in E.analisi(tab,ordine,idx)}
        self.assertEqual(v["memoria/E-C"]["stima"],.75)
        self.assertEqual(v["memoria-diretto/compatta"]["stima"],-.25)
        self.assertEqual(v["interazione/memoria-diretto"]["stima"],1)
        self.assertEqual(v["memoria/E-C"]["n"],4)
