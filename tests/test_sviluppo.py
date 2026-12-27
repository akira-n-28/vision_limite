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
            for i in range(1024):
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
