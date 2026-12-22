"""Confronti appaiati col trainer e il decoder piccoli della suite delle ricette."""
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("scripts", "src", "tests")]
import fixture_vl as F
import profilazione as P


class Profili(unittest.TestCase):
    def test_naturale(self):
        import io
        from PIL import Image
        from profilo_generazione import cattura, controlla
        from limite_vl.processing import EOS_ID

        class Modello:
            def eval(self):
                pass

            def generate(self, ids, **kwargs):
                extra = [EOS_ID] if ids.size(1) < 12 else [42, 43]
                return torch.cat([ids, torch.tensor([extra])], dim=1)

        buf = io.BytesIO()
        Image.new("RGB", (32, 32)).save(buf, "PNG")
        righe = [dict(id=str(i), domanda=q, immagine="png") for i, q in enumerate(["più lungo", "a"])]
        cfg = dict(contratto=F.CONTRATTO, generazione_batch=1, max_nuovi_token=2)
        m = Modello()
        proc = F.ProcessoreFinto()
        immagini = {"png": buf.getvalue()}
        preds, ordine, tempi = cattura(m, proc, righe, immagini, cfg, "cpu")
        self.assertEqual(ordine, [1, 0])
        self.assertEqual([p["grezzi"] for p in preds], [[42, 43], [EOS_ID]])
        self.assertEqual([p["troncata"] for p in preds], [True, False])
        self.assertEqual(len(tempi), 2)
        ripetute, _, _ = cattura(m, proc, righe, immagini, cfg, "cpu")
        controlla(ripetute, preds)
        with self.assertRaisesRegex(ValueError, "discordante"):
            controlla([dict(preds[0], grezzi=[42, 44]), preds[1]], preds)
        with self.assertRaisesRegex(ValueError, "discordante"):
            controlla(list(reversed(preds)), preds)

    def test_prefissi(self):
        with tempfile.TemporaryDirectory() as d:
            base = F.ambiente(Path(d))
            for micro in (None, 4):
                with self.subTest(micro=micro), F.finti():
                    ric = F.con(base["ric"], modello__vision_precision="bf16", modello__prodotti_proiettori="bf16",
                                piano__esempi_per_passo=8, addestramento__coda="nuova",
                                addestramento__diagnostica_tensori_ogni_passi=2)
                    if micro:
                        ric["addestramento"]["esempi_per_microbatch"] = micro
                    self.appaiati(base, ric)

    def appaiati(self, base, ric):
        runs, rng = [], []
        for i in range(3):
            nome = f"profilo-{len(F.CHIAMATE)}-{i}"
            r = dict(ric, nome=nome, destinazione="${OUTPUT_ROOT}/runs/"+nome)
            path = F.scrivi(base["tmp"] / f"{nome}.json", r)
            dest = base["out_root"] / "runs" / nome
            runs.append(dest)
            prep = P.T.prepara_ricetta(path, env=base["env"], log=F.SILENZIO)
            ids = prep["piano"].flusso()[:16]
            proc = F.ProcessoreFinto()
            lotti = P.seleziona(prep, proc, ids)
            self.assertEqual(lotti, P.seleziona(prep, proc, ids))
            with self.assertRaises(ValueError):
                P.seleziona(prep, proc, ids[::-1])
            with (P.Profilo("cpu", i == 2, 0 if i == 2 else None) if i else nullcontext()) as obs:
                code = P.T.esegui_ricetta(path, "7", env=base["env"], device="cpu", log=F.SILENZIO,
                                          fino_al_passo=2, profilo=obs)
                self.assertEqual(code, 0)
                rng.append(torch.random.get_rng_state())
                P.controlla_passi(dest, ids, lotti, obs)
                if obs:
                    rep = obs.risultati()
                    self.assertEqual(len(rep["passi"]), 2)
                    self.assertEqual(bool(rep["operazioni"]), i == 2)
                    if i == 2:
                        for k in ("encoder", "decoder", "processor", "chunked_ce", "backward", "clipping",
                                  "normuon", "adamw", "registro_passi", "testa", "reinjection_sum"):
                            self.assertIn(k, rep["passi"][0]["fasi"])
            if i:
                self.assertTrue(torch.equal(rng[0], rng[i]))
                self.assertTrue(F.checkpoint_uguali(runs[0], dest)[0])
                self.assertEqual(F.predizioni(runs[0]), F.predizioni(dest))
                self.assertTrue(F.predizioni(dest))
                P.confronto(runs[0], dest)
        model = F.COSTRUITI[-1]
        model.set_projector_matmul("fp32")
        x = dict(png=prep["png"][ids[0]], domanda="Quanto?", chiave="foo")
        originale = model.vision.forward
        with torch.no_grad():
            res = P.controprova(model, proc, x, prep["cfg"]["contratto"], "cpu", 3)
        self.assertEqual(res["spento"], res["acceso"])
        self.assertEqual(model.vision.forward, originale)


if __name__ == "__main__":
    unittest.main(verbosity=2)
