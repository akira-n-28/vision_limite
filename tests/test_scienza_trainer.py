from copy import deepcopy
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import torch

from test_calibrazione import CT,F,I,S,ST,T,piccoli,ricetta
import continuazioni_scienza as CS


def vincoli():
    return dict(dati="33801",piano="33802",indici={"33801":"a"*64,"33802":"b"*64},
                flusso="c"*64,contratto="d"*64,selezione="e"*64,lotti=list(range(2048)))


def modello():
    m = F.variante("A",lm=F.decoder_nuovo(),vision=F.siglip_piccolo().bfloat16(),
                   vision_feature_block=24,vision_precision="bf16",projector_input_norm="layernorm-affine")
    m.set_projector_matmul("bf16")
    return m


class Calendario(unittest.TestCase):
    def test_ricette_e_rifiuti(self):
        r = S.scientifica("c3","R2",vincoli(),"1"*64)
        self.assertRaises(ValueError,S.candidato,"c3","R2",vincoli(),"1"*64)
        for k,v in [("piano",{}),("via","diretto"),("bivio","z"*64),("autorizzazione","no")]:
            self.assertRaises(ValueError,S.valida,dict(r,**{k:v}))
        for path in [("piano","seme"),("numerica","soglie"),("numerica","calendario"),
                     ("modello","adapter_iniziale"),("addestramento","warmup_passi")]:
            x = deepcopy(r)
            x[path[0]][path[1]] = 0
            self.assertRaises(ValueError,S.valida,x)
        self.assertEqual(S.valida(S.specifica("diretto","R1"))["piano"]["seme"],S.SEME)

    def test_lr_prima_di_ogni_step_importazione_ripresa(self):
        from types import SimpleNamespace
        def crea(via,fase):
            r = S.scientifica(via,fase,vincoli(),"1"*64 if fase=="R2" else None)
            cfg = ricetta.config_trainer(r)
            nomi = cfg["ottimizzatore"]["normuon"]["tensori"]+["projector.fc1.bias"]
            if fase!="R0":
                nomi.append("language_model.x")
            if fase=="R2":
                nomi.append("vision.x")
            named = [(k,torch.nn.Parameter(torch.ones(2,2))) for k in nomi]
            o,s,_ = T.costruisci_ottimizzatore(cfg,named,2048,"cpu")
            return SimpleNamespace(opt=o,sch=s,cfg=cfg,named=named)
        def trasferisci(st,precedente):
            for k,v in precedente.opt.ottimizzatori.items():
                st.opt.ottimizzatori[k].load_state_dict(deepcopy(v.state_dict()))
                st.sch.schedule[k].load_state_dict(precedente.sch.schedule[k].state_dict())
        for via in S.ORIGINI:
            for fase in ("R0","R1","R2"):
                st = crea(via,fase)
                if fase=="R2":
                    trasferisci(st,bivio)
                somma = {}
                picchi = {}
                for i in range(256 if fase=="R2" else 0,2048):
                    if i==1024:
                        z = crea(via,fase)
                        trasferisci(z,st)
                        st = z
                    CS.verifica_lr(st,i)
                    for k,o in st.opt.ottimizzatori.items():
                        g = o.param_groups[0]
                        somma[k] = somma.get(k,0)+g["lr"]/g["initial_lr"]
                        if g["lr"]==g["initial_lr"]:
                            picchi.setdefault(k,[]).append(i+1)
                    # Un vero update al primo passo e su entrambi i lati di ciascun confine.
                    if i in (0,101,102,255,256,345,346,1023,1024,2047):
                        for _,p in st.named:
                            p.grad = torch.ones_like(p)
                    st.opt.step()
                    st.sch.step()
                    st.opt.zero_grad(set_to_none=True)
                    if i==255 and fase=="R1":
                        bivio = crea(via,fase)
                        trasferisci(bivio,st)
                        parziale = somma.copy()
                CS.verifica_lr(st,2048)
                for k,v in somma.items():
                    torre = k=="siglip2"
                    self.assertAlmostEqual(v+(parziale[k] if fase=="R2" and not torre else 0),897 if torre else 1025)
                    self.assertEqual(picchi.get(k,[]),[346,347] if torre else [] if fase=="R2" else [102,103])
                print(via,fase,somma,picchi)


class Transizione(unittest.TestCase):
    def test_ce_pura_immutata(self):
        m = modello()
        self.addCleanup(m.remove_hooks)
        m.train()
        m.vision.eval()
        p = next(m.parameters())
        p.grad = torch.ones_like(p)
        prima = ST.firma([ST.rng(),p.grad])
        for _ in range(2):
            x, = CS.misura_ce(T,m,[(piccoli()[-1],dict(svolgimento=1,conclusione=1,eos=1))],"cpu")
            self.assertAlmostEqual(sum(r["nll"] for r in x["parti"].values()),x["nll"])
            self.assertEqual(prima,ST.firma([ST.rng(),p.grad]))
            self.assertTrue(m.training and not m.vision.training)

    def test_bivio_anticipato_storico_e_interruzione(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            def crea(fase,nomedest):
                r = S.scientifica("diretto",fase,vincoli(),"a"*64 if fase=="R2" else None)
                cfg = ricetta.config_trainer(r)
                cfg["numerica"]["calendario"] = dict(totale=6,bivio=2,comuni=2,torre=2)
                cfg.update(warmup_passi=2,salvataggi=[2,4,6] if fase=="R1" else [4,6])
                m = modello()
                self.addCleanup(m.remove_hooks)
                st = ST.Stato(T,m,cfg,"cpu")
                run = root/nomedest
                if not run.exists():
                    ricetta.registra_destinazione(run,r,cfg,pn)
                return st,run
            pn = S.Piano(2026122903,1,8,1,tuple(tuple(f"{i}-{j}" for j in range(4)) for i in range(6)))
            es = piccoli()
            utili = [int((e.labels[1:]!=-100).sum()) for e in es]
            gs = [[0,3],[1,2]]
            ts = [sum(utili[j] for j in g) for g in gs]
            self.assertNotEqual(*ts)
            def cycle(st,run,first,last,diag=False,interrompi=False):
                cfg = st.cfg
                ids = pn.flusso()
                prep = dict(piano=pn,cfg=cfg,percorsi=dict(destinazione=run),padre={},gruppi=[gs]*6,
                            micro={i:[dict(t=t,peso=t/sum(ts)) for t in ts] for i in range(6)},indici=list(range(6)),
                            base={n:p.clone() for n,p in st.master.campione().items()},
                            stats={n:dict(compito="test",utili=utili[i%4]) for i,n in enumerate(ids)})
                if not (run/"consumati.tsv").exists():
                    (run/"consumati.tsv").write_text(ST.prefisso(pn,cfg["fase"],first,2))
                ctrl = CS.Scientifico(T,prep,st,None,"cpu",first,last,es[::3],dict(job="1",tentativo="inizio"))
                if interrompi:
                    inizio = ctrl.inizio
                    def interruzione(i):
                        if i==5:
                            raise InterruptedError
                        inizio(i)
                    ctrl.inizio = interruzione
                if diag:
                    ctrl.misura = True
                    ctrl.salva_al = lambda n: False
                with patch.object(I,"esempi",return_value=es):
                    T.addestra(st.model,None,[dict(scena=n) for n in ids],{},dict(cfg,diagnostica_tensori_ogni_passi=int(diag)),
                               run,"cpu",piano=pn,tecnico=ctrl)
                return st.confine(last)
            a,run = crea("R1","r1")
            cycle(a,run,0,6)
            self.assertEqual(ST.ultimo(run)[0],ST.destinazione(run,6))
            def ck(d,n):
                c = ST.destinazione(d,n)
                return c,CS.P.sha256_file(c/"continuazione.json")
            fork = ck(run,2)
            b,r2 = crea("R2","r2")
            x = b.carica(*fork,pn,bivio=True)
            self.assertFalse(b.opt.ottimizzatori["siglip2"].state)
            self.assertEqual(x["firma"],b.confine(2,True))
            continuous = cycle(b,r2,2,6)
            c,back = crea("R2","back")
            c.carica(*fork,pn,bivio=True)
            with self.assertRaises(InterruptedError):
                cycle(c,back,2,6,interrompi=True)
            path,h = ck(back,4)
            x = ST.verifica(path,h)
            orphan = path.parent/".passo-000006.tmp"
            orphan.mkdir()
            (orphan/"stato.pt").write_bytes(b"partial")
            z,_ = crea("R2","back")
            z.carica(path,h,pn,limite_ripresa=6)
            ctrl = CS.R.verifica(back,pn,"R2",4,h,x,6,2)
            self.assertTrue(CS.R.allinea(back,ctrl))
            self.assertEqual(cycle(z,back,4,6),continuous)
            for k in ("consumati.tsv",):
                self.assertEqual((r2/k).read_bytes(),(back/k).read_bytes())
            def log(p):
                return [[r[k] for k in ("passo","ids","loss","compiti","microbatch","coefficiente")]
                        for r in CS.leggi(p/"passi.jsonl")]
            self.assertEqual(log(r2),log(back))
            read,_ = crea("R2","back")
            avant = ST.firma(dict(T.tensori_di_stato(read.model)))
            res = read.carica(*ck(back,4),pn,storico=True)
            for base in ["vision.","language_model."]:
                self.assertTrue(any(avant[n]!=v for n,v in res["firma"]["pesi"].items() if n.startswith(base)))
            with CS.stretta():
                self.assertEqual(CS.D.rileggi(T,read.model,read.cfg,es[::3],"cpu",lambda *a:None),res["extra"]["imposti"])
            self.assertRaises(ValueError,read.carica,*ck(back,4),pn)
            (back/"consumati.tsv").write_bytes(b"passo\tscena\n")
            self.assertRaises(ValueError,read.carica,*ck(back,4),pn,storico=True)
            # Stesso lotto, microbatch con denominatori diversi e diagnostica completa o ridotta.
            u,ra = crea("R1","completa")
            uf = cycle(u,ra,0,1,True)
            v,rb = crea("R1","ridotta")
            self.assertEqual(uf,cycle(v,rb,0,1))
