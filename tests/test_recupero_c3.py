"""Fixture esatte, resa reale ridotta e rifiuti intenzionali."""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import recupero_dati as D
from limite_vl import algebra_grafico as G, recupero_c3 as C


class Seriale:
    map = staticmethod(map)


class Dati(unittest.TestCase):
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
