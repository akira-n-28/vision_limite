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
import diagnosi_avvio as A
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


class Avvio(unittest.TestCase):
    def test_decisioni(self):
        x = A.decisione(torch.tensor([2., 2., 1.]), f=1, eos=2)
        self.assertEqual((x["argmax"], x["pari"], x["f"]["margine"], x["eos"]["rango"]), (0, 1, 0, 3))
        self.assertFalse(x["stop"])
        y = A.decisione(torch.tensor([1., 3., 5.]), f=1, eos=2)
        self.assertEqual(y["f"]["margine"], -2)
        self.assertTrue(y["stop"])
        self.assertEqual(A.decisione(torch.tensor([0., 4., 1.]), 1, 2)["f"]["margine"], 3)

    def test_shift_e_ce(self):
        h = torch.tensor([[[20., -20.], [0., 0.], [0., 1.], [2., 0.], [-20., 20.]]])
        c = dict(indice=1, allineata=True)
        nll, local, err = A.allineati(h, 2, [0, 1, 1], lambda v: v, True, c)
        torch.testing.assert_close(torch.tensor(nll), torch.tensor([0.693147, 0.313262, 2.126928]))
        self.assertEqual(local.tolist(), [0., 1.])
        self.assertEqual(err, 0)
        self.assertEqual(A.per_segmento(nll, ["primo", "calcolo", "calcolo"])["calcolo"]["n"], 2)
        with self.assertRaisesRegex(ValueError, "shift"):
            A.allineati(h, 1, [0, 1, 1], lambda v: v)

    def test_confini(self):
        class Tok:
            p = ["f", " is", " a", ".\n", "a", " =", " \\", "boxed", "{1}"]
            def __call__(self, s, **kw):
                return {"input_ids": list(range(len(self.p)))}
            def decode(self, ids, **kw):
                return self.p[ids[0]]
        t = D.segmenta(Tok(), "".join(Tok.p), "f is a.", r"\boxed{1}")
        self.assertEqual(t["segmenti"], ["primo"]+["premesse"]*3+["derivazione"]*2+["conclusione"]*3+["eos"])
        self.assertEqual(t["attraversamenti"], [[6, Tok.p[6]]])
        self.assertEqual(t["ids"][-1], D.EOS)

    def test_arresto(self):
        d = dict(argmax=1, eos=dict(rango=3, p=0.1))
        p = dict(token_ids=[1, 2, 3, 4, 5, D.EOS], argmax=1, rango_eos=3, p_eos=0.1)
        A.riscontro(dict(token_ids=p["token_ids"][:5], eos=False, decisioni=[d]), p)
        with self.assertRaisesRegex(ValueError, "greedy"):
            A.riscontro(dict(token_ids=[1, D.EOS], eos=True, decisioni=[d]), p)


class Inferenza(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import fixture_vl as F
        cls.model = F.variante("C", lm=F.decoder_nuovo(), aux_reinjection="rms").eval()
        cls.tok = F.FakeTokenizer()
        cls.batch = A.left_pad([A.pilota.esempio_c3(F.FakeProcessor("rows"), F.png(64, 64, 2), "Test?")])

    @torch.no_grad()
    def test_sonda(self):
        with patch.object(torch.cuda, "synchronize"):
            g = A.osserva(self.model, self.batch, self.tok, 5, 5, f=69, verifica=True)
            h = A.osserva(self.model, self.batch, self.tok, 8, 3, prefisso=[69, 2, 3])
        self.assertIn(g["arresto"], ("sonda", "eos"))
        self.assertEqual(len(g["cache"]), len(g["decisioni"]))
        self.assertEqual(h["token_prompt"], g["token_prompt"]+3)
        self.assertLessEqual(len(h["token_ids"]), 5)
        t = dict(ids=[69, 2, 3, D.EOS], segmenti=["primo", "premesse", "premesse", "eos"])
        y = A.condizionata(self.model, self.batch, t, verifica=True,
                           coppia=dict(indice=2, allineata=True, token=[3, 10]))
        self.assertLess(y["ce_scarto"], 1e-5)
        self.assertEqual(y["segmenti"]["totale"]["n"], 4)
        print("Fixture C3, scarti cache e prefisso", g["cache"], y["troncato"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
