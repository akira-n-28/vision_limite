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


def vincoli():
    return dict(dati="33701",piano="33702",indici={"33701":"a"*64,"33702":"b"*64},
                flusso="c"*64,contratto="d"*64,selezione="e"*64,lotti=list(range(24)))


class NumericaV2(unittest.TestCase):
    def test_soglie_alias_e_perturbazione(self):
        import torch
        from limite_vl.master import taglia
        from limite_vl.calibrazione import SOGLIE
        def prova(z,globale):
            p = [torch.nn.Parameter(torch.ones(1)) for _ in range(4)]
            for a,x in zip(p,[3.,4.,.25,z]):
                a.grad = torch.tensor([x])
            opt = torch.optim.SGD(p,lr=.05,momentum=.9)
            if globale:
                torch.nn.utils.clip_grad_norm_(p,1.)
            else:
                args = list(zip("abcd",p)),dict(zip("abcd",["normuon","adamw","violetto","siglip2"])),SOGLIE
                with self.assertRaises(ValueError):
                    taglia(args[0]+args[0][:1],*args[1:])
                _,g = taglia(*args)
                self.assertAlmostEqual(g["collegamenti"]["coefficiente"],1/(5+1e-6))
                self.assertFalse(g["violetto"]["attivo"])
                for a,x in zip(p,[3/(5+1e-6),4/(5+1e-6),.25]):
                    self.assertAlmostEqual(a.grad.item(),x)
            opt.step()
            return [(a.item(),a.grad.item()) for a in p[:3]]
        self.assertEqual(prova(.1,False),prova(100.,False))
        self.assertNotEqual(prova(.1,True),prova(100.,True))

    def test_ricetta_chiusa_e_calendario_lungo(self):
        import math
        from copy import deepcopy
        from limite_vl import calibrazione as S,ricetta
        import pilota1_addestramento as T
        r = S.candidato("c3","R2",vincoli(),"1"*64)
        cfg = ricetta.config_trainer(r)
        self.assertEqual(cfg["contratto"],"continuazioni-v2")
        for k,v in [("soglie",{}),("calendario",S.SCENARIO),("warn_only",True)]:
            x = deepcopy(r)
            x["numerica"][k] = v
            self.assertRaises(ValueError,S.valida,x)
        self.assertRaises(ValueError,S.valida,dict(r,destinazione="/runs/scienza"))
        self.assertRaises(ValueError,S.valida,dict(r,via="diretto"))
        for n,w in [(1024,51),(896,45)]:
            f = T.lr_lambda(dict(cfg,warmup_passi=w),n)
            for i in range(n+1):
                self.assertAlmostEqual(f(i),(i+1)/w if i<w else math.cos(math.pi*(i-w)/(2*(n-w)))**2)
            self.assertEqual(f(n),0)

    def test_bivio_al_due_con_ultimo_avanzato(self):
        import tempfile
        from pathlib import Path
        import torch
        from test_calibrazione import F,S,ST,T,ricetta
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            r = S.candidato("c3","R1",vincoli())
            cfg = ricetta.config_trainer(r)
            cfg["numerica"]["calendario"] = dict(totale=7,bivio=2,comuni=2,torre=3)
            cfg["warmup_passi"] = 2
            pn = S.Piano(cfg["seme"],1,8,1,tuple((str(i),) for i in range(7)))
            run = root/r["nome"]
            ricetta.registra_destinazione(run,r,cfg,pn)
            m = F.modello(perturba=True)
            self.addCleanup(m.remove_hooks)
            st = ST.Stato(T,m,cfg,"cpu")
            for j in range(3):
                for _,p in st.trainable:
                    p.grad = torch.ones_like(p)
                st.opt.step()
                st.sch.step()
                st.opt.zero_grad(set_to_none=True)
                st.master.ricopia()
                if j>=1:
                    (run/"consumati.tsv").write_text(ST.prefisso(pn,"R1",j+1))
                    h = st.salva(run,j+1,pn,{})
                    if j==1:
                        digest = h
            self.assertNotEqual(digest,ST.ultimo(run)[1])
            cfg2 = dict(cfg,fase="R2")
            st2 = ST.Stato(T,m,cfg2,"cpu")
            st2.carica(ST.destinazione(run,2),digest,pn,True)
            self.assertEqual(st2.sch.schedule["siglip2"].get_last_lr(),[2e-6/3])
            self.assertEqual(st2.sch.schedule["violetto"].last_epoch,2)
            self.assertFalse(st2.opt.ottimizzatori["siglip2"].state)
            st2.cfg = dict(cfg2,seme=3)
            self.assertRaises(ValueError,st2.carica,ST.destinazione(run,2),digest,pn,True)

    def test_ciclo_clipping_e_ripresa(self):
        import tempfile
        import time
        from pathlib import Path
        from unittest.mock import patch
        from test_calibrazione import F,S,ST,T,I,CT,ricetta,piccoli
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            r = S.candidato("diretto","R1",vincoli())
            cfg = ricetta.config_trainer(r)
            cfg["salvataggi"] = [1,3]
            run = root/r["nome"]
            es = piccoli()[::3]
            pn = S.Piano(cfg["seme"],1,8,1,(("a","b"),("c","d"),("e","f")))
            for j in (1,3,3):
                m = F.variante("A",lm=F.decoder_nuovo(),vision=F.siglip_piccolo().bfloat16(),
                    vision_feature_block=24,vision_precision="bf16",projector_input_norm="layernorm-affine")
                m.set_projector_matmul("bf16")
                data = dict(piano=pn,ricetta=r,cfg=cfg,percorsi=dict(destinazione=run,adapter_iniziale=None),
                    padre={},gruppi=[[[0,1]]]*3,micro={i:[dict(t=5,peso=1.)] for i in range(3)},
                    scenes=[dict(scena=n) for n in pn.flusso()],pngs={},
                    stats={n:dict(compito="test",utili=2 if n in "ace" else 3) for n in pn.flusso()},
                    rapporto=dict(destinazione=ricetta.stato_destinazione(run,r,cfg,pn)))
                with patch.object(T,"modello_reale",return_value=(m,None,{})),patch.object(I,"esempi",return_value=es):
                    self.assertEqual(CT.avvio(T,data,"cpu",j,str(j),time.time()),0)
            CT.controlla_registri(run,pn,"R1",3)


class IntegrazioneV2(unittest.TestCase):
    def test_comuni_e_discordanze(self):
        import calibrazione_job as J
        def crea(g):
            return dict(ingressi={},loss=1,micro=[],gradienti=g,tagli=g,
                    dopo=dict(pesi=g,stato=dict(master=g,gruppi=g)),gruppi={k:dict(norma=1) for k in g})
        a,b = crea(dict(x=1)),crea(dict(x=1,y=2))
        self.assertFalse(J.comune(a,b,True)["tagli"])
        for k in ("gradienti","tagli"):
            with self.assertRaises(ValueError):
                J.comune(a,dict(b,**{k:dict(x=2,y=2)}),True)
        self.assertEqual(J.comune(a,crea(dict(x=2,y=2)),False)["gradienti"],["x"])

    def test_limiti(self):
        import calibrazione_job as J
        self.assertLessEqual(sum(J.DURATE[:3])+J.DURATE[-1],180)
        self.assertLessEqual(sum(J.DURATE[3:6]),180)
        self.assertEqual(J.C.LIMITI["aggiornamenti"],240)
        self.assertEqual(J.C.LIMITI["decode"],1024)
