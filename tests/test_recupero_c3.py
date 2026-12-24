"""Fixture esatte, resa reale ridotta e rifiuti intenzionali."""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import recupero_dati as D
import recupero_pacchetti as W
from limite_vl import algebra_grafico as G, recupero_c3 as C


class Seriale:
    map = staticmethod(map)


class Dati(unittest.TestCase):
    def test_pannelli(self):
        i = G.Istanza((1, -4), (4, 5), (0, -1), (2, 3))
        v = G.controfattuale(i, "pendenza", 1)
        a, b = W.V.coppia(i, v, "pendenza", 0)
        self.assertEqual(a["invarianza"], b["invarianza"])
        self.assertEqual(a["parziale"][0], b["parziale"][0])
        self.assertIn("B(2, ?)", a["parziale"][0])
        self.assertEqual(a["ordinata"][1], "3")
        self.assertEqual(len(list(W.V.procedure())), 16)
        with self.assertRaisesRegex(ValueError, "fatti"):
            list(W.V.coppia(i, v, "apertura", 0))

    def test_contratto(self):
        import pilota1_addestramento as a
        for var in C.VARIANTI:
            r = W.bozza(var, "${DATA_ROOT}/recupero-c3/prova/"+var, "1"*64)
            cfg = a.valida_config(W.ricetta.config_trainer(r))
            self.assertEqual(cfg["inizializzazione"]["adapter_sha256"], W.R.ADAPTER_SHA256)
            self.assertEqual(cfg["valutazioni_finali"], [])
            self.assertEqual(cfg["ottimizzatore"]["normuon"]["lr"], .0012)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"s.jsonl"
            r = dict(specifica=G.specifica(G.Istanza((1,-4), (4,5), (0,-1), (2,3),
                                                    stile={"width":512, "height":512})),
                     png="0"*64, membro=0, famiglia="x")
            scene = [dict(i, risposta=t["A"]) for i,t in W.selezioni([r])]
            W.scrivi(path, scene)
            self.assertEqual(W.F.scene_selezione(path)[1]["immagini_distinte"], 1)
            for k, errato in [("scena", scene[1]["scena"]), ("origine", "mm-1"), ("compito", "function/exists")]:
                alt = Path(tmp)/k
                W.scrivi(alt, [{**scene[0], k: errato},scene[1]])
                with self.assertRaises(ValueError):
                    W.F.scene_selezione(alt)

    def test_derivazione(self):
        i = G.Istanza((1, -4), (4, 5), (0, -1), (2, 3))
        for op, gold in zip(G.ALGEBRICI, ("4", "-2")):
            t = C.risposte(i, op)
            self.assertEqual(t["A"], "\\boxed{" + gold + "}")
            C.verifica_risposte(i, op, t)
            for nome in C.VARIANTI:
                with self.assertRaisesRegex(ValueError, "passaggi"):
                    C.verifica_risposte(i, op, {**t, nome: t[nome].replace(gold, "99")})
            with self.assertRaisesRegex(ValueError, "passaggi"):
                C.verifica_risposte(i, op, {**t, "C": t["C"].replace("24 >", "23 >")})

    def test_campione(self):
        with tempfile.TemporaryDirectory() as tmp:
            usati = set()
            for q in C.QUOTE[:3]:
                righe, stat = D.genera(Path(tmp), Seriale, q, set(), usati, None, True)
                print(stat)
                for r in righe:
                    i = G.da_specifica(r["specifica"])
                    for op in G.ALGEBRICI:
                        C.verifica_risposte(i, op, C.risposte(i, op))
                if q[1] in C.TIPI:
                    with self.assertRaisesRegex(ValueError, "collisione"):
                        C.verifica_famiglia([dict(r, split="train") for r in righe], usati)
                    for k in ("gold", "geometria", "famiglia"):
                        with self.assertRaises(ValueError):
                            C.verifica_famiglia([righe[0], {**righe[1], k: "errato"}], set())
                    with self.assertRaisesRegex(ValueError, "collisione"):
                        C.verifica_famiglia(righe, {"png/" + righe[1]["png"]})


if __name__ == "__main__":
    unittest.main(verbosity=2)
