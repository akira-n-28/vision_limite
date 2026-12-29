import unittest

import continuazioni_dati as B
from continuazioni_dati import A, G, C


class DatiV2(unittest.TestCase):
    def test_scale_inversioni_e_singoli(self):
        for i in A.fixture():
            for t in A.TIPI:
                m = A.misure(i,t)
                self.assertEqual(A.scala(m),A.scala(dict(m,dx=-m["dx"],dy=-m["dy"],grezzo=-m["grezzo"])))
        alloc = {"apertura":{"1/3":{"parte":"train"}},"pendenza":{"3/4":{"parte":"train"}}}
        for t in A.V2["train"]:
            args = (t,0,200,alloc,{u:set() for u in A.TIPI})
            rows = A.singoli(args)
            self.assertTrue(rows)
            self.assertEqual(rows,A.singoli(args))
            for _,_,i,_ in rows:
                A.M.gold(i)
                A.train_ok(i,dict(zip(A.TIPI,(G.APERTURE,G.PENDENZE))),alloc)

    def test_equivalenza_testo_e_rifiuto_conteggi(self):
        for t in ["urne","scorte","resto","sistema","quadratica"]:
            q,rag,x = B.problema(t,B.synth.rng_for("fixture"))
            r = B.record(None,"testo","testo/"+t,q,B.box(x),derivazione=rag)
            B.identita(r)
            for cambio in (dict(risposta=""),dict(reasoning_content=rag[:-1]),dict(png="x")):
                with self.assertRaises(ValueError):
                    B.identita(dict(r,**cambio))
        with self.assertRaises(ValueError):
            B.problema("conteggio",None)


class ContrattoV2(unittest.TestCase):
    def test_voto_token_eos_conflitti_sostituzione(self):
        from test_continuazioni_contratto import Tok
        from limite_vl import continuazioni as K
        tok = Tok()
        r = B.record("x","testo","testo/sistema","Find x.",B.box(5),derivazione="x + 1 = 6.")
        def voto(s,eos=True):
            return K.voto_v2(tok,tok(s)["input_ids"]+[151643]*eos,r)
        a = "<think>\nx + 1 = 6.\n</think>\n\n"
        self.assertTrue(voto(a+B.box(5))["stretto"])
        self.assertTrue(voto(a+B.box(r"\frac{10}{2}"))["corretto"])
        self.assertFalse(voto(a+B.box(5),False)["corretto"])
        for s in (B.box("1/0"),a+B.box(3)+B.box(5),"<think>"+B.box(5)+"</think>","",a+"5 or 6"):
            self.assertFalse(voto(s)["corretto"])
        err = voto(a.replace("6","8")+B.box(5))
        self.assertTrue(err["corretto"])
        self.assertIn("discordanti",err["passaggi"])
        self.assertEqual(voto("<think>other</think>"+B.box(5))["passaggi"],"non verificabili")

    def test_prefill_e_due_passaggi(self):
        from test_continuazioni_contratto import Tok,proc,Image
        from limite_vl import continuazioni as K
        for mem in (True,False):
            p = proc(mem)
            p.tokenizer = Tok()
            i = next(A.fixture())
            s = G.specifica(i)
            s["stile"].update(width=576,height=576)
            g = dict(specifiche=[s],famiglia=C.famiglia([i]),png=["a"])
            im = Image.new("RGB",(96,64),"black")
            for j in (1,2):
                for r in B.algebra(g,0,j):
                    e,stat,target = K.verifica_v2(p,r,im)
                    if stat["prefill"]:
                        prompt = K.prompt_v2(p,r["domanda"],r["compito"],im)
                        e.labels[len(prompt)-1] = 151666
                        with self.assertRaises(ValueError):
                            K.controlla(e,prompt,target,False)
                    else:
                        self.assertNotIn(", so "+i.nome_parabola+"(x)",r["reasoning_content"])

    def test_senza_chiave_e_cache(self):
        from limite_vl import continuazioni as K, prevenzione as V
        a,b,*_ = A.fixture()
        x = K.trasferisci(G.premesse(b),G.domanda(a,"somma"))
        u,v = x["richieste"]
        self.assertEqual(u["messaggi"],v["messaggi"])
        self.assertIsNot(u["messaggi"],v["messaggi"])
        self.assertIsNone(u["cache"])
        r = V.valuta(G.premesse(b),"somma",G.premesse(a),x["simbolico"]["somma"])
        self.assertTrue(r["coerente"] and not r["solver"])
        for err in ("?",G.premesse(a).split(". ")[0]):
            self.assertFalse(K.trasferisci(err,"?")["richieste"])


class PianoV2(unittest.TestCase):
    def test_omissione_inversione_coppia_ordine_hash_modalita(self):
        from copy import deepcopy
        import continuazioni_contratto as T
        geo,vis,txt = [],[],[]
        for j,i in enumerate(A.fixture()):
            s = G.specifica(i)
            s["stile"].update(width=576,height=576)
            geo.append(dict(specifiche=[s],famiglia=C.famiglia([i]),png=[str(j)]))
        for j in range(16):
            vis.append(B.record("v"+str(j//2),"spazio","spazio/lato","?",str(j%2),"v"+str(j)))
            txt.append(B.record("t"+str(j),"testo","testo/resto",str(j),B.box(j),derivazione="..."))
        p = T.piano_v2(geo,vis,txt)
        self.assertEqual(p,T.piano_v2(geo[::-1],vis,txt[::-1]))
        for k in range(8):
            q = deepcopy(p)
            a = q[0]
            if k==0:
                a.pop()
            elif k==1:
                a[1] = a[0]
            elif k==2:
                q[4][3]["meta"]["op"] = a[3]["meta"]["op"]
            elif k==3:
                a[4]["famiglia"] = "errata"
            elif k==4:
                a[0],a[1] = a[1],a[0]
            elif k==5:
                a[5]["contenuto"] = ""
            elif k==6:
                a[6]["png"] = "x"
            else:
                a[2]["domanda"] = a[3]["domanda"]
            with self.assertRaises(ValueError):
                T.verifica_piano(q)
        with self.assertRaises(ValueError):
            T.piano_v2(geo,vis[:-1],txt)

    def test_estremi_dopo_bivio(self):
        import continuazioni_contratto as T
        rows = [dict.fromkeys(("token","patch","padding","lunghezza","area","testo"),i) for i in range(1024)]
        x = T.scegli(rows)
        self.assertEqual(x[:6],[511,1023,510,1022,509,1021])
        self.assertEqual(len(set(x)),24)
        self.assertEqual(x[12:],list(range(256,268)))
