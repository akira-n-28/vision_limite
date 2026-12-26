"""Casi noti senza checkpoint o chiavi scientifiche."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import prevenzione_ingressi as I
from prevenzione_ingressi import F
from test_prevenzione_traiettoria import coppia, record
import fixture_vl as fixture


class Finale(unittest.TestCase):
    def test_invarianza(self):
        pair = coppia()
        self.assertEqual(len({k["gold"] for _, k in pair}), 2)
        self.assertEqual(len({k["prodotto"] for _, k in pair}), 1)
        for valore, esito in [(pair[0][1]["prodotto"], True), ("45", False)]:
            voti = []
            for r, k in pair:
                x = record(r, "integrata", "\\boxed{"+valore+"}")
                x["richiesta"].update(pannello="finale", condizione="invarianza")
                voti.append(F.correggi_singola(x, k)["corretto"])
                with self.assertRaises(ValueError):
                    F.correggi_singola(x, pair[1-k["membro"]][1])
            print("Somme", [k["gold"] for _, k in pair], "prodotto", k["prodotto"], "risposta", valore, voti)
            self.assertEqual(voti, [esito, esito])

    def test_trasferimento(self):
        r, _ = coppia()[0]
        x = record(r, "bianco", r"\boxed{\frac{12}{7}}")
        x["richiesta"].update(pannello="trasferimento")
        k = dict(id=r["id"], tipo="sistema", gold="12/7", trattenuto=False)
        self.assertTrue(F.correggi_singola(x, k)["corretto"])
        self.assertFalse(F.correggi_singola(x, dict(k, gold="12/5"))["corretto"])

    def test_scambio_png_stessi_token(self):
        proc = fixture.ProcessoreFinto()
        png = {str(j): fixture.png(64, 96, j) for j in (1, 2)}
        info = {n: I.immagine(n, raw) for n, raw in png.items()}
        a = dict(immagine="1")
        def codifica(source):
            return I.codifica(proc, a, "same", source, info)[1]
        uno = codifica(png)
        a["immagine"] = "2"
        due = codifica(png)
        self.assertEqual(uno["ids"], due["ids"])
        self.assertNotEqual(uno["pixel"], due["pixel"])
        with self.assertRaisesRegex(ValueError, "byte PNG"):
            codifica({"2": png["1"]})


if __name__ == "__main__":
    unittest.main()
