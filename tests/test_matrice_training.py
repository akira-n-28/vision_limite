from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

import matrice_training as M


class Certificazione(unittest.TestCase):
    def test_denominatori_compensati_e_lr(self):
        nomi = {"w":"normuon","b":"adamw"}
        lotti = [dict(passo=j,c=33+j,ids=list(range(8)),lr=M.S.lr(j)) for j in range(2)]
        passi = [dict(passo=j,tentativo=0,esempi=8,denominatore=l["c"],token_con_label=l["c"],
                      token_immagine=2,celle_valide=2,patch_valide=8,accessi_query_cella=0,
                      prodotti_proiettori={"bf16":1},lr=l["lr"]["adamw"],loss=1.,norma_gradiente=1.5,
                      lr_tensori={n:l["lr"][g] for n,g in nomi.items()},**dict.fromkeys(M.T.CHIAVI_DIAGNOSTICA))
                 for j,l in enumerate(lotti)]
        for j,(p,l) in enumerate(zip(passi,lotti)):
            M.controlla_passo(p,l,"compatta",nomi,j)
            alterato = dict(p,denominatore=34-j,token_con_label=34-j)
            with self.assertRaises(ValueError):
                M.controlla_passo(alterato,l,"compatta",nomi,j)
            with self.assertRaises(ValueError):
                M.controlla_passo(dict(p,lr_tensori=dict(p["lr_tensori"],w=0)),l,"compatta",nomi,j)

    def test_stato_e_ordine(self):
        cfg = M.T.carica_ricetta(M.percorso("diretto-compatta"))[1]
        mu = cfg["ottimizzatore"]["normuon"]["tensori"]
        nomi = ["vision_token_embeds","projector.norm.weight","projector.norm.bias",*mu,"projector.fc1.bias"]
        params = [(n,torch.nn.Parameter(torch.ones((4,3) if n in mu else (2,)))) for n in nomi]
        opt,sch,g = M.T.costruisci_ottimizzatore(cfg,params,8192,"cpu")
        inv = {n:dict(forma=list(t.shape),dtype=str(t.dtype),gruppo=g[n]) for n,t in params}
        eff = M.T.gruppi_effettivi(opt,params,g)
        det = M.T.descrivi_gruppi(opt,params,g)
        for t in det:
            if t["ottimizzatore"]=="adamw":
                t["iperparametri"]["fused"] = True  # metadati della GPU simulati sul Mac
        ordine = M.gruppi(cfg, inv, det, eff)
        self.assertEqual(ordine,[mu,[nomi[0],nomi[-1]],nomi[1:3]])
        for _,p in params:
            p.grad = torch.ones_like(p)
        opt.step()
        sch.step()
        st = dict(passo=1,ottimizzatore=opt.state_dict(),schedule=sch.state_dict())
        M.stato(st,1,ordine,cfg,inv)
        for motivo in ("lr","ordine","forma","contatore","nan"):
            x = deepcopy(st)
            o = x["ottimizzatore"]["composto"]["normuon"]
            if motivo=="lr":
                o["param_groups"][0]["lr"] = 0
            elif motivo=="ordine":
                o["param_groups"][0]["params"].reverse()
            elif motivo=="forma":
                o["state"][0]["nu"] = torch.ones(3)
            elif motivo=="contatore":
                o["state"][0]["step"] = 2
            else:
                o["state"][0]["B"][0,0] = float("nan")
            with self.subTest(motivo=motivo), self.assertRaises(ValueError):
                M.stato(x,1,ordine,cfg,inv)
        det[0]["ottimizzatore"] = "normuon"
        with self.assertRaises(ValueError):
            M.gruppi(cfg,inv,det,eff)

    def test_incompleto(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)/"checkpoint/passo-000064"
            d.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError,"incompleto"):
                M.checkpoint(d,64,[],{},{},{})
