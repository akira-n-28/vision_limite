import unittest

import torch

import sviluppo_prefisso as S
from test_memoria import esempio


class Prefisso(unittest.TestCase):
    def test_scala_e_orizzonte(self):
        for c in S.CELLE:
            r,cfg,sha = S.T.carica_ricetta(S.file_ricetta(c))
            self.assertEqual((S.SHA[c],S.scala(c)),(sha,cfg["scala_lettori"]))
            f = S.T.lr_lambda(cfg,8192)
            for i in range(8193):
                self.assertEqual(S.lr(i),dict(normuon=.006*f(i),adamw=.0005*f(i)))
            for x in (False,0,{},None,"diretta"):
                with self.assertRaises(ValueError):
                    S.T.valida_config(dict(cfg,scala_lettori=x))

    def test_shift_e_collazione(self):
        es = [esempio(5+i) for i in range(8)]
        for e in es:
            e.labels[-2:] = [18,151643]
        labels = S.T.collate(es)["labels"]
        S.controlla_label(es,labels,16)
        for i in (0,1,-1):
            bad = labels.clone()
            bad[0,i] = 77
            with self.assertRaises(ValueError):
                S.controlla_label(es,bad,16)
        with self.assertRaises(ValueError):
            S.controlla_label(es,labels,8)

    def test_lr_separato_dalla_firma_ma_esatto_nel_job(self):
        from unittest.mock import patch
        import math
        import sviluppo_piano as L
        cpu = [dict(passo=781,lr=S.lr(781),c=12)]
        def firma():
            with patch.object(L,"prefisso",return_value=(cpu,set())), \
                    patch.object(L,"popolazione",return_value=([],{}, {},{})), \
                    patch.object(L,"programma",return_value=[]):
                return L.disegno(None,None,None)[-1]
        f = firma()
        cpu[0]["lr"]["adamw"] = math.nextafter(cpu[0]["lr"]["adamw"],1.)
        self.assertEqual(firma(),f)
        from pathlib import Path
        with patch.object(S.P,"sha256_file",return_value=S.PROFILO),patch.object(S,"leggi",return_value=cpu), \
                patch.object(S,"prefisso",return_value=([dict(passo=781,lr=S.lr(781),c=12)],set())):
            with self.assertRaisesRegex(ValueError,"LR nativi"):
                S.confronta_prefisso(Path("."),Path("."))
        cpu[0]["c"] += 1
        self.assertNotEqual(firma(),f)

    def test_chiusura_e_produttori(self):
        import sviluppo_produzione as U
        for k,ultimo in ((1024,False),(4096,False),(8192,True)):
            c = dict(ok=True,errore_registro=None,uguali_al_piano=True,uguali_ai_lotti=True)
            U.consumi(dict(completo=ultimo,consumati=c),k)
            for a in (dict(completo=not ultimo,consumati=c),
                      dict(completo=ultimo,consumati=dict(c,errore_registro="coda"))):
                with self.assertRaises(ValueError):
                    U.consumi(a,k)
        origine = dict(job="b",checkpoint={"1024":dict(job="a"),"4096":dict(job="b")})
        self.assertEqual(U.tratto(origine),(4096,8192,2))
        ix = {k:dict(job="c") for k in ("1024","4096","8192")}
        for k in (1024,4096):
            U.eredita(ix,origine,k)
        self.assertEqual([x["job"] for x in ix.values()],list("abc"))
        with self.assertRaises(ValueError):
            U.tratto(dict(checkpoint=ix))
        ix["1024"]["adapter"] = "alterato"
        with self.assertRaises(ValueError):
            U.eredita(ix,origine,1024)
