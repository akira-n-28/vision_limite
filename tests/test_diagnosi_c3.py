"""Verifiche ridotte senza necessità degli snapshot."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import diagnosi_piano as D
from recupero_sviluppo import P, R, run, tech


class Provenienza(unittest.TestCase):
    def test_origine(self):
        with patch.object(P, "code_identity", return_value={"commit": "nuovo"}):
            self.assertEqual(run.revisione("B", "33411", False), "nuovo")
            self.assertEqual(run.revisione("C", "33413", True), run.STORICO)
            for m, j in [("B", "33413"), ("C", "33414"), ("A", "33409")]:
                with self.assertRaisesRegex(ValueError, "origine"):
                    run.verifica_produzione(m, j, storica=True)

    def test_storica(self):
        with tempfile.TemporaryDirectory() as d, patch.object(run, "OUT", Path(d)), patch.object(R, "ROOT", Path(d)):
            root = Path(d) / "33411"
            ck = root / "checkpoint" / run.PASSO
            ck.mkdir(parents=True)
            file = ck / "vl_adapter.safetensors"
            save_file({"peso": torch.ones(3)}, str(file))
            (ck / "vl_config.json").write_text("{}")
            torch.save({"passo": 256}, ck / "stato.pt")
            for f in ("piano.tsv", "consumati.tsv"):
                (root / f).write_bytes(b"fixture")
            prova = root / "produzione.json"
            conf = Path(d) / "config/diagnosi_c3.json"
            conf.parent.mkdir()
            def misura(v, job, *, storica):
                return dict(job=job, variante=v, commit=run.revisione(v, job, storica), **run.impronte(ck)), {}, []
            def deposita(commit):
                prova.write_text(json.dumps(dict(misura("B", "33411", storica=True)[0], commit=commit)))
                conf.write_text(json.dumps({"file": {"33411/produzione.json": P.sha256_file(prova)}}))
            with (patch.object(run, "definitiva", return_value=(None, None, None, root)),
                  patch.object(run, "PIANO", P.sha256_file(root / "piano.tsv")), patch.object(run, "produzione", misura)):
                deposita("errato")
                with self.assertRaisesRegex(ValueError, "origine depositata"):
                    run.verifica_produzione("B", "33411", storica=True)
                deposita(run.STORICO)
                self.assertEqual(run.verifica_produzione("B", "33411", storica=True)[0]["commit"], run.STORICO)
                save_file({"peso": torch.zeros(3)}, str(file))
                with self.assertRaisesRegex(ValueError, "diversi dalla produzione"):
                    tech.carica("B", ck, P.sha256_file(file), {}, "cpu", job="33411", storica=True)
                prova.write_text(prova.read_text()+" ")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    run.verifica_produzione("B", "33411", storica=True)

    def test_ordine(self):
        keys = [dict(id=t+str(j), tipo=t, condizione=D.V.NT)
                for t in ("somma", "prodotto", "frazione", "sistema") for j in reversed(range(8))]
        piano = D.ordine_nt(keys)
        self.assertEqual([x["id"] for x in piano if x["lunga"]], sorted(k["id"] for k in keys if k["id"][-1]=="0"))
        for j in range(8):
            self.assertEqual(sorted(r["celle"][j] for r in piano), sorted(D.CELLE*4))
        with self.assertRaises(ValueError):
            D.ordine_nt(keys[:-1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
