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
    f = [dict(famiglia="f",ids=["x","y"],testo=True,ridotto=True)]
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

    def test_finale(self):
        for s in (r"\boxed{5} then \boxed{4}",r"\boxed{\frac{5}{2}} \boxed{\frac{8}{2}}"):
            g = generata(s)
            self.assertTrue(I.L.voto(g,dict(operazione="somma",gold="4"))["successo"])
            for gold in ("4","5"):
                v = E.voto(g,"somma",gold)
                campi = "esito motivo valore leggibile corretto successo corretto_al_limite".split()
                self.assertEqual([v[k] for k in campi],
                                 ["non interpretabile","conclusioni discordi",None,False,False,False,False])
                self.assertEqual(v["testo"],s)
        for s in (r"\boxed{\frac{8}{2}} \boxed{4}",r"<think>\boxed{5}</think>\boxed{4}",
                  r"\boxed{x=5} then \boxed{4}","4"):
            self.assertTrue(E.voto(generata(s),"somma","4")["successo"])
        for s in (r"\boxed{4} \boxed{",r"<think>\boxed{4}"):
            self.assertFalse(E.voto(generata(s),"somma","4")["leggibile"])

    def test_arresti(self):
        _,f,vis,fatti,ck = dati()
        r = next(x for x in I.richieste(f,vis,fatti,ck) if x["compito"]=="separata")
        a,b = generata(fatti["x"]),generata("4")
        def tronca(g,n):
            return dict(g,token_ids=[5]*n,eos=False,arresto="limite",passi=n,token_generati=n)
        def valuta(x,y):
            return E.separata(x,y,"Q","somma","4")
        for x in (None,dict(a,errore=True),{},dict(a,testo=None),dict(a,passi=1)):
            with self.assertRaises(ValueError):
                I.dinamica(r,vis,x)
            with self.assertRaises(ValueError):
                valuta(x,b)
        for x,y in [(a,None),(a,{}),(a,dict(b,errore=True)),(tronca(a,128),b),(generata("?"),b)]:
            with self.assertRaises(ValueError):
                valuta(x,y)
        v = valuta(tronca(a,128),None)
        self.assertEqual((v["prima"]["arresto"],v["passi_autonomi"],v["seconda"]),("limite",128,False))
        v = valuta(a,tronca(b,3072))
        self.assertTrue(v["corretto_al_limite"] and v["corretto"] and v["leggibile"])
        self.assertEqual((v["valore"],v["successo"],v["passi_autonomi"]),("4",False,3074))
        self.assertTrue(valuta(a,b)["successo"])

    def test_catena(self):
        catena(self,generata("??"),"due frasi")


def catena(test,astenuta,motivo):
    """Fixture di aggregazione. Il prodotto con lettura RC è solo una controprova."""
    _,fs,vis,fatti,ck = dati()
    richieste = [r for r in I.richieste(fs,vis,fatti,ck) if r["compito"]=="separata"]
    fam = [dict(fs[0],tipo=t,famiglia=t) for t in ("apertura","pendenza")]
    ordine,idx = E.indici(fam)
    for presente in (True,False):
        meta = dict(x=dict(presente=presente),y=dict(presente=not presente))
        voti = {}
        for r in richieste:
            c,i,o = r["cella"],r["id"],r["operazione"]
            g = astenuta if i=="x" else generata(fatti[i])
            t,sol,err = I.dinamica(r,vis,g)
            test.assertEqual(err,motivo if i=="x" else None)
            v = E.separata(g,generata("4") if t else None,vis[i][o],o,"4")
            test.assertEqual(v["passi_autonomi"],g["passi"]+(2 if t else 0))
            test.assertEqual((v["astensione"],v["valore"],v["eos"]),(err,"4" if t else None,bool(t)))
            voti.setdefault((c,i),{})[o] = v
        rows = list(E.appaiati(fam,meta,voti))
        test.assertEqual(len(rows),24)
        for o in I.G.ALGEBRICI:
            tab = {f:{} for _,f in ordine}
            for z in rows:
                if z["operazione"]==o:
                    test.assertEqual(z["differenza"],1 if presente else -1)
                    test.assertFalse(z["entrambi"])
                    if o=="prodotto" and z["tipo"]=="pendenza":
                        test.assertEqual((z["stabile"],z["congiunto"]),(False,False))
                    tab[z["famiglia"]][z["cella"]] = z["entrambi"]
            for x in E.analisi(tab,ordine,idx):
                test.assertEqual((x["n"],x["stima"],x["distribuzione"]),(2,0,{0:2}))


def pannello(n):
    _,_,vis,fatti,ck = dati()
    fam,nuove,premesse = [],{},{}
    for t in ("apertura","pendenza"):
        for j in range(n):
            nome = t+str(j)
            ids = [nome+s for s in vis]
            fam.append(dict(famiglia=nome,tipo=t,ids=ids,ridotto=j<16,testo=j<4))
            for i,s in zip(ids,vis):
                nuove[i] = dict(vis[s],id=i)
                premesse[i] = fatti[s]
    return fam,nuove,premesse,ck


class Annidata(unittest.TestCase):
    def test_confini(self):
        for n in (4,10,16,18,30,32):
            f,v,p,ck = pannello(n)
            rows = list(I.richieste(f,v,p,ck))
            a = I.conteggi(f,rows)
            self.assertEqual(len(rows),96*n+96*min(n,16)+384)
            self.assertEqual(a["logiche"],len(rows))
            self.assertEqual(len(list(I.dipendenze(f,rows))),48*n)
            self.assertEqual(a["distinte"],len({I.contratto(r) for r in rows if r["testo"]}))
            if n==32:
                self.assertEqual([a[k] for k in ("logiche","statiche","dinamiche","distinte","fisiche_puro_comune")],
                                 [4992,4224,768,1856,4352])
            if n==16:
                self.assertEqual(a["logiche"],3456)

    def test_piano(self):
        f,v,p,ck = pannello(18)
        rows = list(I.richieste(f,v,p,ck))
        for sub in ([x for x in rows if x["cella"]!=I.CELLE[0]],
                    [x for x in rows if x["id"]!=f[0]["ids"][0]]):
            with self.assertRaises(ValueError):
                I.copertura(rows,sub)
        for x in f:
            x.update(presente=False,gold="999",simbolico="999")
        I.copertura(rows,list(I.richieste(f,v,p,ck)))
        r = next(r for r in rows if r["compito"]=="separata")
        with self.assertRaises(ValueError):
            list(I.dipendenze(f,rows+[dict(r,id=f[-1]["ids"][0],famiglia=f[-1]["famiglia"])]))
        with self.assertRaises(ValueError):
            list(I.dipendenze(f,[x for x in rows if x!=r]))
        link = [dict(chiave=I.identita(x),contratto=I.contratto(x)) for x in rows if x["testo"]]
        contratti = {x["contratto"] for x in link}
        I.rinvii(rows,link,contratti)
        link[0]["contratto"]=link[1]["contratto"]
        with self.assertRaises(ValueError):
            I.rinvii(rows,link,contratti)

    def test_simbolica(self):
        f,v,p,ck = pannello(18)
        g = generata(next(iter(p.values())).replace("(-2, 6)","(-2, 3)"))
        for op,gold in (("somma","5"),("prodotto","-2")):
            x = E.da_descrizione(f[-1],g,None,"Q",op,gold)
            self.assertTrue(x["simbolica"])
            self.assertEqual(x["separata"],"fuori piano")
            with self.assertRaises(ValueError):
                E.da_descrizione(f[-1],g,generata("4"),"Q",op,gold)
            with self.assertRaises(ValueError):
                E.da_descrizione(f[0],g,None,"Q",op,gold)
            self.assertFalse(E.da_descrizione(f[-1],generata("?"),None,"Q",op,gold)["simbolica"])

    def test_estrazioni(self):
        from pathlib import Path
        import tempfile
        for n in (16,32):
            f,_,_,_ = pannello(n)
            with tempfile.TemporaryDirectory() as d:
                out = Path(d)
                p = E.ricampionamenti(f,out)["popolazioni"]
                self.assertEqual(p["ridotta"]["indici"],"comune" if n==16 else "ridotta")
                for nome,sub,vie in E.popolazioni(f):
                    ordine,idx = E.indici(sub)
                    self.assertTrue(E.np.array_equal(idx,E.np.load(out/(p[nome]["indici"]+"-bootstrap.npy"))))
                    self.assertEqual("separata" in vie,len(sub)<=32)
        tab = {k:dict.fromkeys(I.CELLE,0) for _,k in ordine}
        for c in ("compatta","esplicita"):
            tab[ordine[0][1]]["c3-"+c]=1
            for j in (1,2):
                tab[ordine[j][1]]["diretto-"+c]=1
        z = {r["contrasto"]:r for r in E.analisi(tab,ordine,idx)}
        for c in ("compatta","esplicita"):
            r = z["c3-diretto/"+c]
            self.assertEqual([r[k] for k in ("positivi","negativi","stima")],[1,2,-1/8])
        self.assertEqual(z["interazione/c3-diretto"]["stima"],0)
        altro = {k:dict.fromkeys(I.CELLE,0) for _,k in ordine}
        for j in (1,2):
            altro[ordine[j][1]]["c3-compatta"]=1
        coppie = list(E.confronta_vie(dict(integrata=tab,separata=altro),ordine,idx))
        self.assertEqual([coppie[0][k] for k in ("solo_prima","solo_seconda","stima")],[1,2,-1/8])
        altro.pop(ordine[0][1])
        with self.assertRaises(ValueError):
            list(E.confronta_vie(dict(integrata=tab,separata=altro),ordine,idx))
        tab[ordine[0][1]].pop(I.CELLE[0])
        with self.assertRaises(ValueError):
            list(E.analisi(tab,ordine,idx))
