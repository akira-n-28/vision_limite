import json
from pathlib import Path
import tempfile
import unittest

import torch

import architetture_orologi as L
import fixture_vl as F
import pilota1_addestramento as T
from limite_vl import (architetture as A, innesti as I, memoria as M, ricetta as R,
                       stato_tecnico as ST, calibrazione as C)


def ric(v,f):
    return A.tecnica(v,f,"35100","a"*64)


def cfg(v,f):
    return R.config_trainer(ric(v,f))


def piano(f):
    return C.Piano(A.SEME_A if f=="A" else A.SEME_BC,1,8,1,
                   tuple(tuple(str(8*j+i) for i in range(8)) for j in range(16 if f=="A" else 4)))


def avanza(st,i):
    L.verifica(st,i)
    for n,p in st.trainable:
        p.grad = torch.ones_like(p)*.01
    st.opt.step()
    st.master.ricopia()
    st.sch.step()
    st.opt.zero_grad()


class Prove(unittest.TestCase):
    def nuova(self,v):
        m = F.variante("A",lm=F.decoder_nuovo(),vision=F.siglip_piccolo().bfloat16(),
                       vision_feature_block=24,vision_precision="bf16",vision_token_rows=False,
                       memoria=list(M.SITI),projector_input_norm="layernorm-affine")
        self.addCleanup(m.remove_hooks)
        m.set_projector_matmul("bf16")
        c = cfg(v,"A")
        I.innesta(m,c)
        return ST.Stato(T,m,c,"cpu")

    def test_ricette_e_tutti_i_tassi(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d)/"ricetta.json"
            for p in A.prospetti():
                r = ric(p["variante"],p["tratto"])
                file.write_text(json.dumps(r))
                _,c,_ = T.carica_ricetta(file)
                self.assertEqual(T.esempi_per_microbatch(c), None if r["tratto"]=="A" else 2)
                R.percorsi(r,dict(OUTPUT_ROOT="/tmp"))
                for k,v in (("variante","invalida"),("genitore",{}),("destinazione","/runs"),
                            ("fase","A"),("piano",p["piano"])):
                    self.assertRaises(ValueError,R.valida_ricetta,dict(r,**{k:v}))
        self.assertEqual(len(list(L.intero(T))),8193+257+1793)
        for a,b in zip(L.tassi("C",256).values(),[5.907762258796675e-4,4.923135215663896e-5,
                            9.846270431327793e-6,2.222222222222222e-8],strict=True):
            self.assertAlmostEqual(a,b,18)

    def test_zero_riservato_ad_alpha(self):
        s = self.nuova("Mxyg")
        for n,p in s.trainable:
            p.grad = torch.ones_like(p) if n.endswith(".alpha") else torch.zeros_like(p)
        self.assertRaises(ValueError,s.master.prima,s.gruppi)
        s.master.prima(s.gruppi,apertura=True)
        p = s.master.pesi["readers.3.w"]
        for g in (None,torch.ones_like(p),torch.full_like(p,torch.nan)):
            p.grad = g
            self.assertRaises(ValueError,s.master.prima,s.gruppi,apertura=True)

    def test_donatore_sulla_seconda_riga_e_torre(self):
        from dataclasses import replace
        from test_replay_ingresso import K,batch,np
        s = self.nuova("Mxyg")
        m = s.model
        m.set_trainable("R2")
        for r in m.readers.values():
            r.alpha.data.fill_(.35)

        def es(i):
            x = F.esempio(64,64,i,[77,78],[11,12])
            ok = ~np.isin(x.input_ids,list(K.VISIVI))
            return replace(x,input_ids=x.input_ids[ok],labels=x.labels[ok],memory_start=3)
        a,b,c = map(es,(3,5,7))
        x = batch([a,b])
        x["labels"][0].fill_(-100)
        y = m(**x,use_cache=False)
        with torch.no_grad():
            z = m(**batch([a,c]),use_cache=False)
            self.assertTrue(torch.equal(y.hidden_states[0],z.hidden_states[0]))
            self.assertFalse(torch.equal(y.hidden_states[1],z.hidden_states[1]))
        y.loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.norm()>0 for p in m.vision.parameters()))
        m.vision.requires_grad_(False)
        self.assertRaises(ValueError,ST.inventario,m,"R2")

    def rinnova(self,s,v,f,i,pn):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d).resolve()/"run"
            R.registra_destinazione(run,ric(v,f),s.cfg,pn)
            (run/"consumati.tsv").write_text(ST.prefisso(pn,s.cfg["fase"],i,2))
            h = s.salva(run,i,pn,{})
            t = ST.Stato(T,s.model,s.cfg,"cpu")
            self.assertRaises(ValueError,t.carica,*ST.ultimo(run),pn,atteso=i-1)
            t.carica(ST.destinazione(run,i),h,pn,atteso=i)
            ST.confronto(s.confine(i),t.confine(i))
            dato = t.contenuto(i)
            prima = ST.firma(dato)
            dato["gruppi"]["normuon"]["stati"]["projector.fc1.weight"] = {}
            self.assertRaises(ValueError,ST.confronto,prima,ST.firma(dato))
            return t

    def test_bivi_prefisso_ripresa_e_rifiuti(self):
        for v in ("Mxyg-C","Mxyg-B","Mxyg"):
            b = "M0" if v.endswith("C") else v
            a = "Mxyg" if v==b=="Mxyg" else "M0"
            s = self.nuova(a)
            for i in range(16):
                avanza(s,i)
            s = self.rinnova(s,a,"A",16,piano("A"))
            pref = ST.prefisso(piano("A"),"R0",16)
            self.assertRaises(ValueError,I.passa,s,cfg(b,"B"),"cpu",piano("A"),pref+"x")
            self.assertRaises(ValueError,I.passa,s,cfg("Mg","B"),"cpu",piano("A"),pref)
            s = I.passa(s,cfg(b,"B"),"cpu",piano("A"),pref)
            for i in range(2):
                avanza(s,i)
            pn = piano("B")
            s = self.rinnova(s,b,"B",2,pn)
            alpha = s.master.pesi["readers.3.alpha"].item()
            s = I.passa(s,cfg(v,"C"),"cpu",pn,ST.prefisso(pn,"R1",2))
            self.assertEqual(alpha,s.master.pesi["readers.3.alpha"].item())
            self.assertNotEqual(alpha,0.)
            for n in I.aggiunte(v):
                k = s.gruppi[n]
                self.assertEqual(k,"adamw" if n.endswith(".w") else "normuon")
                self.assertEqual(bool(s.contenuto(2)["gruppi"][k]["stati"][n]),v!="Mxyg-C")
            avanza(s,2)
            with tempfile.TemporaryDirectory() as d:
                run = Path(d).resolve()/"run"
                R.registra_destinazione(run,ric(v,"C"),s.cfg,pn)
                (run/"consumati.tsv").write_text(ST.prefisso(pn,"R2",3,2))
                h = s.salva(run,3,pn,{})
                path = ST.destinazione(run,3)
                for n in ("readers.3.u.weight","readers.15.w"):
                    z = s.contenuto(3)
                    del z["master"][n]
                    self.assertRaises(ValueError,s.importa,z,3,False)
                avanza(s,3)
                target = s.confine(4)
                t = ST.Stato(T,s.model,s.cfg,"cpu")
                self.assertRaises(ValueError,t.carica,path,"b"*64,pn)
                t.cfg = cfg("M0","C")
                self.assertRaises(ValueError,t.carica,path,h,pn)
                t.cfg = s.cfg
                t.carica(path,h,pn)
                avanza(t,3)
                ST.confronto(target,t.confine(4))
                self.assertRaises(ValueError,A.confine_futuro,A.specifica(v,"C"),path,h)

    def test_politica_prima_di_pesi_e_momenti(self):
        import copy
        s = self.nuova("Mxyg")
        avanza(s,0)
        sig = s.confine(1)
        for valore in ("non-ammessa",None):
            def muta(x):
                if valore is None:
                    del x["polar_express"]
                else:
                    x["polar_express"] = valore
            r = ric("Mxyg","A")
            muta(r["numerica"])
            self.assertRaises(ValueError,R.config_trainer,r)
            c = cfg("Mxyg","A")
            muta(c["numerica"])
            self.assertRaises(ValueError,T.costruisci_ottimizzatore,c,s.trainable,8192,"cpu")
            x = copy.deepcopy(s.contenuto(1))
            next(iter(x["master"].values())).fill_(99)
            muta(x["gruppi"]["normuon"]["gruppi"][0])
            self.assertRaisesRegex(ValueError,"politica",s.importa,x,1,False)
            ST.confronto(sig,s.confine(1))
            c = cfg("Mxyg","B")
            muta(c["numerica"])
            self.assertRaisesRegex(ValueError,"politica",I.passa,s,c,"cpu",piano("A"),"")
        for job in ("34003","34006"):
            r = A.tecnica("Mxyg","A",job,"a"*64)
            self.assertIsNone(A.politica(R.config_trainer(r)))
            r["numerica"]["polar_express"] = A.RIDUZIONI_FP32
            self.assertRaises(ValueError,R.valida_ricetta,r)

    def test_puntatore_avanzato_e_prefisso_storico(self):
        pn = piano("A")
        with tempfile.TemporaryDirectory() as d:
            s = self.nuova("Mxyg")
            run = Path(d).resolve()/"copia"
            R.registra_destinazione(run,ric("Mxyg","A"),s.cfg,pn)
            digests = []
            for i in range(2):
                avanza(s,i)
                (run/"consumati.tsv").write_text(ST.prefisso(pn,"R0",i+1,2))
                with (run/"passi.jsonl").open("a") as f:
                    print(json.dumps(dict(passo=i,ids=pn.lotti[i])),file=f)
                digests.append(s.salva(run,i+1,pn,dict(passi=ST.P.sha256_file(run/"passi.jsonl"))))
            target = s.confine(2)
            a,b = (ST.destinazione(run,i) for i in (1,2))
            self.assertEqual(ST.ultimo(run),(b,digests[1]))
            import architetture_job as J
            for path,h in zip((a,b),digests,strict=True):
                J.rileggi(path,h,pn)
            t = ST.Stato(T,s.model,s.cfg,"cpu")
            self.assertRaises(ValueError,t.carica,b,digests[1],pn,storico=True,atteso=1)
            t.carica(a,digests[0],pn,storico=True,atteso=1)
            avanza(t,1)
            ST.confronto(target,t.confine(2))
            for nome in ("passi.jsonl","consumati.tsv"):
                p = run/nome
                raw = p.read_bytes()
                p.write_bytes(b"x"+raw[1:])
                with self.assertRaisesRegex(ValueError,"prefisso"):
                    t.carica(a,digests[0],pn,storico=True,atteso=1)
                p.write_bytes(raw)
