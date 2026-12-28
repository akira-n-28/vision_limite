from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import matrice_ricette as M


class Ricette(unittest.TestCase):
    def test_scambi(self):
        for nome, campo in [("mv-c3-compatta","storico"),("mv-sviluppo-1024-rc","scala"),
                            ("mv-diretto-compatta","colonna")]:
            x = M.ricetta.carica(Path("config/runs")/(nome+".json"))
            y = deepcopy(x)
            if campo == "storico":
                y["modello"]["adapter_iniziale"] = M.ricetta.carica(M.A.RIF)["modello"]["adapter_iniziale"]
            elif campo == "scala":
                y["modello"]["scala_lettori"] = "originale"
            else:
                y["corpus"] = M.ricetta.carica(M.S.file_ricetta("re"))["corpus"]
            with self.subTest(campo=campo), self.assertRaises(ValueError):
                M.confronta(x,y)

    def test_confini(self):
        pn = M.A.piano.Piano(1,1,2,1,(("a","b"),("c","d")))
        with TemporaryDirectory() as d:
            f = Path(d)/"consumati.tsv"
            f.write_text(pn.tsv().replace("0\tb","1\tb"))
            for k in ("sequenza","coppie"):
                self.assertEqual(M.A.piano.confronta_consumati(pn,f,k)["rispettato"], k=="sequenza")
