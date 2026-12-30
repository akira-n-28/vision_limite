from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import replay_ingresso as A
import continuazioni_scienza as CS
from test_calibrazione import CT,F,I,S,ST,T,batch,ricetta
from test_continuazioni_contratto import Tok,proc,B,K
from test_matrice_valutazione import dati
from test_scienza_trainer import modello
from limite_vl import memoria as M
from replay_piano import CFG,STORICO,impronta


def contratto():
    return dict(dati="33746",piano="33747",indici={k:STORICO["origini"][k] for k in ("33746","33747")},
                flusso=CFG["piano"],lotti=list(range(2048)),
                contratto="85b379a36fde9d39204eb9e3e29937331e989274b62916d09927449c138d8ce9",
                selezione="e009629c688547ca0236487b18970112bd00534384b4becff231f2117d68727c")


class Replay(unittest.TestCase):
    def test_origine_e_dose(self):
        for v in S.ORIGINI:
            old = S.scientifica(v,"R1",contratto())
            for dose in (0,1):
                r = S.replay(v,contratto(),"40000",dose)
                self.assertEqual(ricetta.config_trainer(S.valida(r)),ricetta.config_trainer(old))
                self.assertEqual(ricetta.differenze(r,old),["autorizzazione","destinazione","nome","replay","scopo"])
                for campo,val in (("viste","f"*64),("micro",CFG["micro"][::-1]),("dose",1-dose)):
                    self.assertRaises(ValueError,S.valida,dict(r,replay=dict(r["replay"],**{campo:val})))
                self.assertRaises(ValueError,S.valida,dict(r,destinazione=old["destinazione"]))
                self.assertRaises(ValueError,S.valida,dict(r,vincoli=dict(contratto(),piano="33748")))
        with tempfile.TemporaryDirectory() as d:
            out = Path(d).resolve()/"40000"
            out.mkdir()
            self.assertRaises(FileNotFoundError,A.collega,r,{},out)
            (out/"viste.jsonl").write_text("[]\n")
            self.assertRaisesRegex(ValueError,"manifesto",A.collega,r,{},out)

    def test_v2_rifiuta_donatore_target_e_gruppi_alterati(self):
        raw = dati()[0]
        png = sha256(raw).hexdigest()
        r = B.record("x","testo","testo/sistema","Find x.",B.box(5),derivazione="x + 1 = 6.")
        ids = tuple(map(str,range(8)))
        for memoria in (True,False):
            p = proc(memoria)
            p.tokenizer = Tok()
            e,_,target = K.verifica_v2(p,r,None)
            x = dict(id="6",lotto=0,pos=6,png=png,donatore="train",condizione="estranea",
                     vista=impronta([r["domanda"],r["compito"],png]))
            v = {i:dict(condizione="ordinaria") for i in ids}
            v["6"] = x
            plan = dict(piano=S.Piano(1,1,8,1,(ids,)),pngs={png:raw},viste=v,gruppi=[CFG["micro"]],
                        record={"6":r},stats={"6":dict(target=impronta(target))},
                        ricetta=dict(replay=dict(dose=1,micro=CFG["micro"])))
            puri = [e]*8
            g = A.adatta(p,plan,0,puri)
            self.assertTrue(g[6].patches and not e.patches and r["png"] is None and r["fonte"]=="testo")
            self.assertEqual(A.residuo(p,r,g[6]),e.input_ids.tolist())
            for modifica in (dict(pngs={png:raw+b"!"}),dict(stats={"6":dict(target="?")}),
                             dict(gruppi=[CFG["micro"][::-1]]),dict(record={"6":dict(r,fonte="algebra")}),
                             dict(viste={**v,"6":dict(x,pos=7)})):
                self.assertRaises(ValueError,A.adatta,p,dict(plan,**modifica),0,puri)
            rows = [dict(id=i,fonte="algebra" if i<4 else "altro" if i<6 else "testo",
                         patch=int(i<7),utili=1) for i in range(8)]
            m = [dict(ids=g,t=2) for g in CFG["micro"]]
            self.assertEqual(I.coppie(rows,m,canonico=True),CFG["micro"])
            self.assertRaises(ValueError,I.coppie,rows,m[::-1],canonico=True)

    def test_isolamento_e_gradiente_solo_seconda_riga(self):
        for mem in (False,True):
            kw = dict(vision_aux=[],aux_reinjection="diretta",vision_token_rows=False,
                      scala_lettori="rms",memoria=list(M.SITI)) if mem else {}
            with F.adapter_attivo(F.modello(**kw)) as m:
                m.train()
                m.vision.eval()
                m.set_trainable("R1")
                for reader in m.readers.values():
                    reader.alpha.data.fill_(.35)
                def esempio(seed):
                    a = F.esempio(64,64,seed,[77,78],[11,12])
                    mask = ~np.isin(a.input_ids,list(K.VISIVI))
                    puro = K.pr.Example(a.input_ids[mask],a.labels[mask])
                    if mem:
                        a = replace(puro,patches=a.patches,grids=a.grids,memory_start=3)
                    return a,puro
                a,_ = esempio(7)
                b,puro = esempio(11)
                c,_ = esempio(29)
                with torch.no_grad():
                    def forward(y,z):
                        return m(**batch([y,z]),use_cache=False).hidden_states
                    h = forward(a,b)
                    for i,h2 in enumerate([forward(c,b),forward(a,c)]):
                        self.assertTrue(torch.equal(h[1-i],h2[1-i]))
                        self.assertFalse(torch.equal(h[i,-3:],h2[i,-3:]))
                def grad(z):
                    m.zero_grad(set_to_none=True)
                    x = batch([a,z])
                    x["labels"][0].fill_(-100)
                    y = m(**x,use_cache=False)
                    y.loss.backward()
                    return sum(p.grad.float().norm().item() for p in m.projector.parameters() if p.grad is not None)
                self.assertEqual(grad(puro),0.)
                self.assertGreater(grad(b),0.)
                m.zero_grad(set_to_none=True)

    def test_ripresa_durevole_r1_e_rifiuto_manifesto(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            r = S.replay("diretto",contratto(),"40000",1)
            cfg = ricetta.config_trainer(r)
            cfg["numerica"]["calendario"] = dict(totale=3,bivio=1,comuni=1,torre=1)
            cfg.update(warmup_passi=1,salvataggi=[1,3])
            pn = S.Piano(2026122903,1,8,1,tuple(tuple(f"{n}-{i}" for i in range(8)) for n in range(3)))
            es = [F.esempio(32,32,i,[11],[10]*(i+1)) for i in range(7)]
            es.append(K.pr.Example(es[-1].input_ids[-12:],es[-1].labels[-12:]))
            gs = CFG["micro"]
            tokens = [int((e.labels[1:]!=-100).sum()) for e in es]
            ts = [sum(tokens[j] for j in g) for g in gs]
            def ciclo(nome,start,end):
                run = root/nome
                m = modello()
                self.addCleanup(m.remove_hooks)
                st = ST.Stato(T,m,cfg,"cpu")
                base = {n:p.clone() for n,p in st.master.campione().items()}
                if start:
                    st.carica(*ST.ultimo(run),pn,limite_ripresa=3)
                else:
                    ricetta.registra_destinazione(run,r,cfg,pn)
                    (run/"consumati.tsv").write_text(ST.prefisso(pn,"R1",0))
                ids = pn.flusso()
                prep = dict(piano=pn,cfg=cfg,ricetta=r,percorsi=dict(destinazione=run),padre={},gruppi=[gs]*3,
                            micro={i:[dict(t=t,peso=t/sum(ts)) for t in ts] for i in range(3)},indici=list(range(3)),
                            base=base,viste={n:dict(png=str(i%8) if i%8<7 else None) for i,n in enumerate(ids)},
                            stats={n:dict(compito="test",utili=tokens[i%8]) for i,n in enumerate(ids)})
                prep["attesi"] = [A.firme(prep,n,es) for n in range(3)]
                ctrl = CS.Scientifico(T,prep,st,None,"cpu",start,end,[es[0],es[7]],dict(job="1",tentativo="prova"))
                with patch.object(I,"esempi",return_value=es):
                    T.addestra(m,None,[dict(scena=n) for n in ids],{},cfg,run,"cpu",piano=pn,tecnico=ctrl)
                return st.confine(end)
            continuo = ciclo("continuo",0,3)
            ciclo("ripresa",0,1)
            self.assertEqual(ciclo("ripresa",1,3),continuo)
            for nome in ("ripresa","continuo"):
                CT.controlla_registri(root/nome,pn,"R1",3,1)
            ck,h = ST.ultimo(root/"ripresa")
            from replay_verifica import pesi
            pesi(ck,ST.verifica(ck,h))
            (root/"ripresa/ricetta.json").write_text("{}")
            self.assertRaises(ValueError,ST.verifica,ck,h)

    def test_prenotazione_fisica_non_riaddebitabile(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()/S.REPLAY
            root.mkdir()
            kw = dict(cella="replay-c3-R1",passo=1,replica=False,tentativo="primo")
            with patch.dict("os.environ",SLURM_JOB_ID="40001"):
                CS.Spesa(root).prenota("aggiornamenti",1,**kw)
                kw["tentativo"] = "altro"
                self.assertRaises(ValueError,CS.Spesa(root).prenota,"aggiornamenti",1,**kw)
                self.assertEqual(CS.Spesa(root).verifica(),dict(aggiornamenti=1))
                self.assertRaises(ValueError,CS.Spesa(root).prenota,"richieste",1,**kw)
