"""Prove mirate, senza alcun passo sui parametri del modello."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "scripts"), str(Path(__file__).resolve().parent)]
import recupero_tecnico as tech
import fixture_vl as f
from limite_vl import recupero_valutazione as E
from limite_vl.processing import EOS_ID
from limite_vl.recupero_c3 import impronta

cpu = tech.cpu


class Verifica(unittest.TestCase):
    def test_sola_verifica(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(cpu.os.environ, {
                "OUTPUT_ROOT": tmp, "DATA_ROOT": tmp, "SLURM_JOB_ID": "fixture"}), \
                patch.object(tech.trainer, "verifica_ricetta", return_value=0) as check, \
                patch.object(tech.trainer, "esegui_ricetta", side_effect=AssertionError), \
                patch.object(tech.trainer, "addestra", side_effect=AssertionError):
            out = Path(tmp) / "verifiche"
            cpu.verifica_bozze(out)
            self.assertEqual([x.args for x in check.call_args_list],
                             [(p, "fixture", out/v) for p, v in zip(cpu.ricette(), "ABC")])
            self.assertFalse((Path(tmp) / "runs").exists())

    def test_collazione(self):
        proc = f.FakeProcessor("rows")
        proc.tokenizer = lambda t, **kw: {"input_ids": proc.text_ids(t)}
        righe = [dict(scena=str(i), domanda="Question?", dimensioni=[64, 64+i*32],
                      target=dict(A="1", B="premises 1", C="explanation 1")) for i in range(2)]
        pngs = {str(i): f.png(64+i*32, 64, i) for i in range(2)}
        dati = cpu.controlla_lotto(proc, righe, pngs, 0)
        self.assertEqual(len(dati), 6)
        self.assertEqual(len({r["sha_prefisso"] for r in dati}), 2)
        self.assertGreater(sum(r["padding"] for r in dati), 0)

    def test_copie(self):
        model = f.modello()
        try:
            model.set_trainable("f1")
            params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
            for _, p in params:
                p.grad = torch.randn_like(p)
            torch.nn.utils.clip_grad_norm_([p for _, p in params], 1)
            prima = tech.impronta_adapter(model)
            cfg = tech.trainer.carica_ricetta(cpu.ricette()[0])[1]
            stime = tech.stima_copie(cfg, params)
            self.assertEqual(tech.impronta_adapter(model), prima)
            self.assertEqual(len(stime), 19)
            self.assertEqual(sum(r["gruppo"] == "normuon" for r in stime), 6)
            self.assertTrue(all(r["lr"] < r["picco"] and r["delta"] > 0 for r in stime))
            print("Fixture C3, 6 + 13, modello invariato", prima)
        finally:
            model.remove_hooks()

    def test_identita(self):
        cfg = tech.R.config_valutazione()[0]
        sha = tech.R.ADAPTER_SHA256
        E.identita("R", cfg, sha, sha, "x", "x", cpu.SHA_I)
        for nome, a, b, t in [("I", cpu.SHA_I, sha, "x"), ("R", sha, cpu.SHA_I, "x"),
                              ("B", sha, sha, "x"), ("C", "f"*64, "f"*64, "y")]:
            with self.assertRaises(ValueError):
                E.identita(nome, cfg, a, b, "x", t, cpu.SHA_I)

    def test_famiglie(self):
        def caso(cond, membro, testo, gold):
            key = dict(condizione=cond, id=str(membro), famiglia="x", tipo="pendenza", membro=membro, gold=gold)
            return E.giudica(key, testo, False)
        base = [caso("figura", 0, "4", "4"), caso("figura", 1, "7", "3")]
        self.assertTrue(E.famiglie(base)[0]["cambiata"])
        self.assertFalse(E.famiglie(base)[0]["entrambe"])
        for testo, ok in [("2", False), ("-2", True)]:
            pair = [caso("invarianza", i, testo, "-2") for i in (0, 1)]
            self.assertEqual(E.famiglie(pair)[0]["entrambe"], ok)
        modelli = dict.fromkeys("ABR", E.famiglie(base))
        modelli["C"] = E.famiglie([base[0], caso("figura", 1, "3", "3")])
        self.assertEqual(E.confronti(modelli)[0]["differenze"]["C-A"], 1)
        self.assertTrue(caso("figura", 0, r"\boxed{\frac{3}{2}}", "3/2")["ok"])
        self.assertFalse(caso("figura", 0, "From the vertex\nThe slope is 2.", "2")["ok"])
        self.assertFalse(caso("ordinata", 0, "(2, 3)", "3")["ok"])

    def test_predizioni(self):
        prompt = [12, 151665, 151666]
        i = dict(id="L", condizione="ordinata", testo="y?", limite=64, immagine="X.png")
        k = dict(id="L", condizione="ordinata", gold="3", ingresso=impronta(i))
        m = {"nome": "R", "sha": "x"}
        p = dict(id="L", condizione="ordinata", modello=m, ingresso=k["ingresso"], token_prompt=3,
                 prompt_ids=prompt, token_ids=[3, EOS_ID], testo="3", eos=True, token_generati=1, arresto="eos")
        def valuta(x, tok=f.FakeTokenizer()):
            return E.valida_predizione(x, i, k, m, prompt, tok)
        self.assertTrue(valuta(p)["ok"])
        for field in ("id", "condizione", "ingresso", "modello", "testo", "arresto", "prompt_ids", "token_generati"):
            with self.assertRaises(ValueError):
                valuta({**p, field: "alterato"})
        with self.assertRaises(ValueError):
            valuta(dict(p, token_ids=[3, EOS_ID, 4]))
        class Fine:
            def decode(self, ids, **kw):
                return "3"
        tronca = valuta(dict(p, token_ids=[3]*64, eos=False, token_generati=64, arresto="limite"), Fine())
        self.assertTrue(tronca["ok"] and tronca["limite"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
