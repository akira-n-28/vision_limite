from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import architetture_copie as X
from architetture_copie import I, J, S, ST, A, T
from test_architetture_stato import Prove as _Prove, cfg, piano
from test_architetture_dati import Tok,proc
from test_memoria import esempio


class Copie(unittest.TestCase):
    nuova = _Prove.nuova

    def test_origini_senza_lettori(self):
        import fixture_vl as F
        for v in ("C3","Diretto"):
            m = F.variante("A",lm=F.decoder_nuovo(),vision=F.siglip_piccolo().bfloat16(),
                           vision_aux=F.C3_AUX if v=="C3" else None,vision_feature_block=24,
                           vision_precision="bf16",projector_input_norm="layernorm-affine",
                           aux_norm_order="post-shuffle")
            self.addCleanup(m.remove_hooks)
            c = cfg(v,"A")
            self.assertEqual(J.B.innesta(m,c),set())
            self.assertEqual(m.config.variante,v)
            self.assertRaises(ValueError,J.B.innesta,m,c)

    def test_budget_e_soglie(self):
        lista = list(X.casi())
        self.assertEqual(len(lista),len({x[0] for x in lista}))
        self.assertEqual(sum(r[-1] for r in lista),151)
        self.assertEqual(sum(r[-1] for r in lista[:8]),126)
        self.assertLess(sum(J.riserve().values()),100*J.GIB)
        with tempfile.TemporaryDirectory() as d,patch.dict(X.os.environ,AI_CASO="fixture"):
            out = Path(d).resolve()
            lim = J.COD["limiti"]
            X.conto(out,passi=lim["passi"]-1)
            X.conto(out,esempi=lim["esempi"],decode=lim["decode"])
            self.assertRaises(ValueError,X.conto,out,passi=2)
            self.assertRaises(ValueError,X.conto,out,decode=1)
            self.assertEqual(X.conto(out)["passi"],lim["passi"]-1)
        g = [dict(griglie=[[4,12]] if i!=7 else [],png=i!=7) for i in range(8)]
        g[6]["griglie"] = [[12,4]]
        self.assertEqual(X.corrispondenza(g),[(4,12),(12,4)]+[(4,12)]*5)
        g[6]["png"] = False
        self.assertRaises(ValueError,X.corrispondenza,g)

    def test_origine_mutata_predecessore_incompleto_destinazione_occupata(self):
        self.assertEqual(sum(r[-1] for r in X.programma_ammesso()),J.COD["limiti"]["passi"])
        for r in A.prospetti():
            args = r["variante"],r["tratto"]
            vecchia = A.tecnica(*args,"34003",J.COD["piano"])
            nuova = A.tecnica(*args,"35100",J.COD["piano"])
            J.confronta_ricetta(nuova,vecchia)
            vecchia["genitore"]["passo"] += 1
            self.assertRaises(ValueError,J.confronta_ricetta,nuova,vecchia)
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d).resolve()/"copia"
            J.destinazione(dest)
            dest.mkdir()
            self.assertRaises(ValueError,J.destinazione,dest)
            indice = dict(ok=True,origine=J.COD["origine"],job="35100",radice=str(J.BASE/"35100"),
                          stats=dict(ammesso=True,formato=A.TECNICA,piano=J.COD["piano"],ricette=21))
            J.predecessore(indice)
            indice["stats"]["ricette"] -= 1
            self.assertRaises(ValueError,J.predecessore,indice)
            f = dest/"primo.json"
            J.P.write_new_json(f,dict(x=1))
            J.P.write_new_json(dest/"indice.json",dict(ok=True,job=dest.name,files={f.name:J.P.file_entry(f)}))
            h = J.P.sha256_file(dest/"indice.json")
            I.autentica(dest,h,[f.name])
            f.write_text("{}")
            self.assertRaises(ValueError,I.autentica,dest,h,[f.name])

    def test_ottimizzatori_reali_su_aggiunte(self):
        c = cfg("Mxyg","A")
        ts = [(n,torch.nn.Parameter(torch.zeros((256,10) if n.endswith("weight") else (1280,))))
              for n in sorted(J.B.aggiunte("Mxyg"))]
        c["ottimizzatore"]["normuon"]["tensori"] = [n for n,p in ts if p.ndim==2]
        o,sch,g = T.costruisci_ottimizzatore(c,ts,8192,"cpu")
        st = SimpleNamespace(opt=o,master=SimpleNamespace(pesi=dict(ts)),gruppi=g,cfg=c,
                             nomi=dict(normuon=[c["ottimizzatore"]["normuon"]["tensori"]]))
        torch.manual_seed(20261231)
        for i in range(3):
            info = {}
            for n,p in ts:
                p.grad = None if not i and ".3." in n else torch.zeros_like(p) if not i else torch.randn_like(p)*.0001
            with tempfile.TemporaryDirectory() as d:
                cartella = Path(d)/"polare"
                with S.numeri(st,info,J.COD["riferimenti"],cartella=cartella):
                    o.step()
                registro = json.loads((cartella/"verifica.json").read_bytes())
                self.assertEqual(len(registro["assenti"]),0 if i else 2)
                self.assertEqual(len(registro["siti"]),4 if i else 3)
                for sito in registro["siti"]:
                    self.assertTrue(sito["associata"] and sito["storico"])
                    self.assertTrue(all(sito["misure"][k] for k in ("riesecuzione","iterata","replica")))
                    self.assertEqual(sito["forma"],[256,10])
                    self.assertEqual(len(sito["operazioni"]),43)
                    self.assertEqual(sito["misure"]["segno"], True if i else None)
            sch.step()
            for n,p in ts:
                if n in info:
                    self.assertEqual(info[n]["passo"],i+int(".3." not in n))

    def test_sonde_isolate(self):
        st = self.nuova("Mxyg")
        p = proc(True)
        p.tokenizer = Tok()
        from io import BytesIO
        from PIL import Image
        f = BytesIO()
        Image.new("RGB",(96,64),"red").save(f,format="PNG")
        rr = [dict(png="H",domanda="Where?",compito="algebra/figura")]*2
        args = st.model,p,rr,{"H":f.getvalue()},"cpu",lambda **kw:None
        prima = st.confine(0)
        x = S.sonde(*args,zero=True)
        self.assertEqual(len(x),4)
        self.assertEqual(prima,st.confine(0))
        def conta():
            return [(t.training,len(t._forward_hooks)) for t in st.model.modules()]
        modi = conta()
        with patch.object(st.model,"forward",side_effect=RuntimeError("iniettato")):
            self.assertRaisesRegex(RuntimeError,"iniettato",S.sonde,*args,zero=True)
        self.assertEqual(conta(),modi)
        self.assertEqual(prima,st.confine(0))
        S.perturba(*args)

    def test_ripristina_coefficienti_e_distanza_zero(self):
        m = S.normuon
        coeff = m.POLAR_EXPRESS_COEFFS
        with patch.object(m,"polar_express",side_effect=RuntimeError("iniettato")):
            self.assertRaises(RuntimeError,S.N.iterate_del_modulo,m,torch.ones(256,10))
        self.assertIs(m.POLAR_EXPRESS_COEFFS,coeff)
        x = torch.tensor([2.**-133,-2.**-133,1.,-0.],dtype=torch.bfloat16)
        y = torch.tensor([0.,2.**-133,1.+2.**-7,0.],dtype=torch.bfloat16)
        self.assertEqual(S.PE.distanza(x,y).tolist(),[1,2,1,0])
        self.assertEqual(S.N._ulp_max(x[:1],y[:1]),0.)

    def test_ciclo_intero_e_micro(self):
        class Fixture(X.Controllo):
            def prepara(self,i,nomi):
                rows,batch = [],[]
                for j,n in enumerate(nomi):
                    e = esempio(9,8*i+j,64)
                    e.labels[-2:] = [11,12]
                    if self.f!="A" and j==7:
                        e = replace(e,patches=[],grids=[],memory_start=None)
                    rows.append(dict(id=n,fonte="testo" if j>=6 else "altro",patch=sum(map(len,e.patches)),
                                     utili=2,firma="x"))
                    batch.append(e)
                micro = ([dict(t=I.C.collate(batch))] if self.f=="A" else
                         I.C.partizione(batch,rows,2,True,canone=I.MICRO))
                self.raw[i] = rows,micro
                return batch

        from backward_lotto import stretta
        with tempfile.TemporaryDirectory() as d,stretta():
            st = self.nuova("Mxy")
            run = Path(d)/"diagnosi"
            run.mkdir()
            pn = piano("A")
            (run/"consumati.tsv").write_text(ST.prefisso(pn,"R0",0))
            ctl = Fixture(st,None,pn,[dict(indice=i) for i in range(3)],{},"cpu",0,3,"diagnosi",run,run)
            mm = S.N._mm
            def errore(a,b):
                e = mm(a,b)
                if e.count_nonzero():
                    e[0,0] += 1
                return e
            funzioni = S.normuon.polar_express,S.normuon.normuon_direction,S.normuon.POLAR_EXPRESS_COEFFS
            def osservatori():
                return [(t.training,len(t._forward_hooks)) for t in st.model.modules()]
            prima = osservatori()
            rng = ST.firma(ST.rng())
            with patch.object(S.N,"_mm",errore),self.assertRaisesRegex(ValueError,"oracolo NorMuon"):
                T.addestra(st.model,None,[dict(scena=i) for i in pn.flusso()],{},st.cfg,run,"cpu",
                           piano=pn,tecnico=ctl)
            self.assertEqual(prima,osservatori())
            ST.confronto(rng,ST.firma(ST.rng()))
            self.assertEqual(funzioni,(S.normuon.polar_express,S.normuon.normuon_direction,S.normuon.POLAR_EXPRESS_COEFFS))
            self.assertEqual(len(X.leggi(run/"tentativi.jsonl")),2)
            self.assertEqual(len(X.leggi(run/"passi.jsonl")),1)
            self.assertEqual((run/"consumati.tsv").read_text(),ST.prefisso(pn,"R0",1))
            prova = json.loads((run/"polare-2/verifica.json").read_bytes())
            self.assertIn("oracolo NorMuon",prova["primo_errore"])
            self.assertEqual(len(prova["siti"]),4)
            for sito in prova["siti"]:
                self.assertFalse(sito["storico"])
                self.assertFalse(sito["operazioni"][3]["storico"])
                self.assertEqual(sito["file"]["sha256"],J.P.sha256_file(sito["file"]["path"]))
                self.assertTrue(sito["misure"]["riesecuzione"])
            for f in "ABC":
                s = self.nuova("M0")
                if f!="A":
                    for r in s.model.readers.values():
                        r.alpha.data.fill_(.25)
                    s = ST.Stato(T,s.model,cfg("M0","B"),"cpu")
                    if f=="C":
                        from test_architetture_stato import avanza
                        for i in range(2):
                            avanza(s,i)
                        s = J.B.passa(s,cfg("Mxyg-C","C"),"cpu",piano("B"),ST.prefisso(piano("B"),"R1",2))
                run = Path(d)/f
                run.mkdir()
                pn = piano(f)
                start = 2 if f=="C" else 0
                (run/"consumati.tsv").write_text(ST.prefisso(pn,s.cfg["fase"],start,2))
                ctl = Fixture(s,None,pn,[dict(indice=i) for i in range(4)],{},"cpu",start,start+2,"test",run,run)
                T.addestra(s.model,None,[dict(scena=i) for i in pn.flusso()],{},s.cfg,run,"cpu",piano=pn,tecnico=ctl)
                self.assertEqual(len(ctl.risultati),2)
                self.assertTrue(all(x["token_con_label"]==16 for x in ctl.risultati))
                s.confine(start+2)


del _Prove
