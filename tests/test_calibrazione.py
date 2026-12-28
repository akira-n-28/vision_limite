"""Controprove della fase tecnica, senza asset del cluster."""
import json
from pathlib import Path
import tempfile
import unittest

import pilota1_addestramento as T
import calibrazione_ingresso as I
from limite_vl import calibrazione as S, ricetta


class Ingresso(unittest.TestCase):
    def test_origine_e_regime(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/"r.json"
            for via in S.ORIGINI:
                for regime in ("R0", "R1", "R2"):
                    r = S.specifica(via, regime, "a"*64 if regime == "R2" else None)
                    f.write_text(json.dumps(r))
                    _, cfg, _ = T.carica_ricetta(f)
                    self.assertEqual(cfg["fase"], regime)
                    self.assertEqual(T.esempi_per_microbatch(cfg), 2)
                    self.assertEqual(T.diagnostica_tensori(cfg), 0)
                    self.assertEqual(cfg["ottimizzatore"]["normuon"]["lr"], .0006)
            for campo, valore in (("fase", "R0"), ("via", "c3"), ("destinazione", "${OUTPUT_ROOT}/runs/x"),
                                  ("bivio", None), ("modello", S.specifica("diretto", "R0")["modello"])):
                with self.assertRaises(ValueError):
                    ricetta.valida_ricetta(dict(r, **{campo:valore}))
            r["corpus"]["indici"]["33653"] = "b"*64
            self.assertRaises(ValueError, ricetta.valida_ricetta, r)
            self.assertNotIn("fase", T.carica_ricetta(Path("config/runs/mv-c3-esplicita.json"))[1])

    def test_ordine_e_modalita(self):
        g = [dict(id=i, patch=int(i<6), utili=1, fonte="algebra" if i<4 else "altro") for i in range(8)]
        m = [dict(ids=p, t=2) for p in ([0,6], [1,7], [2,3], [4,5])]
        self.assertEqual(I.coppie(g, m), [x["ids"] for x in m])
        for bad in (g[::-1], [dict(g[0], id=8), *g[1:]], [dict(g[0], utili=0), *g[1:]]):
            self.assertRaises(ValueError, I.coppie, bad, m)
        for png, task in (("x", "sistema"), (None, "conteggio")):
            self.assertRaises(ValueError, I.verifica_famiglie, [dict(png=png, fonte="testo", compito="testo/"+task)])
