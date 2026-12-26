"""Trainer ordinario su 50 scene sintetiche. Confronto di tutti gli stati dopo la ripresa."""
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"),str(ROOT/"src")]
import fixture_vl as F
import prevenzione_run as U


class Ricette(unittest.TestCase):
    def test_fuori_cadenza(self):
        with tempfile.TemporaryDirectory() as d:
            a = F.ambiente(Path(d))
            r = F.con(a["ric"], modello__vision_precision="bf16", modello__prodotti_proiettori="bf16",
                      piano__esempi_per_passo=8, addestramento__coda="nuova", addestramento__loss="chunked_ce",
                      addestramento__lr=.0005, addestramento__ottimizzatore__normuon__lr=.006,
                      addestramento__checkpoint_ogni_passi=4, addestramento__diagnostica_tensori_ogni_passi=2,
                      valutazione__valuta_ai_passi=[1,2,3], valutazione__insiemi=None,
                      valutazione__intermedie=[], valutazione__finali=[])
            cfg = U.ricetta.config_trainer(r)
            gruppi = U.gruppi(cfg, U.load_file(str(a["out_root"]/"iniziale/C/vl_adapter.safetensors")))
            self.assertEqual(gruppi["controlli"]["per_ottimizzatore"],dict(normuon=6,adamw=13))
            with F.finti(), patch.object(U.trainer,"predici_misurato",side_effect=AssertionError) as gen:
                for job, nome, limite in [("101","continuo",7),("102","ripreso",2),("103","ripreso",7)]:
                    f = F.scrivi(Path(d)/(nome+".json"),dict(r,destinazione="${OUTPUT_ROOT}/runs/"+nome))
                    self.assertEqual(U.trainer.esegui_ricetta(f,job,env=a["env"],device="cpu",
                                     log=F.SILENZIO,fino_al_passo=limite),0)
                    dest = a["out_root"]/"runs"/nome
                    self.assertEqual(U.trainer.ultimo_checkpoint(dest).name,f"passo-{limite:06d}")
                    self.assertFalse(F.predizioni(dest))
                gen.assert_not_called()
            cont = a["out_root"]/"runs/continuo"
            ok, nomi = F.checkpoint_uguali(cont,dest)
            self.assertTrue(ok)
            self.assertEqual(nomi,[f"passo-{i:06d}" for i in (1,2,3,4,7)])
            reg = U.VR.registri(dest)
            self.assertEqual(U.VR.esito_completato(dest,reg)["scelto"]["passo_iniziale"],2)
            self.assertEqual([x["passo"] for x in reg["passi"]], list(range(7)))
            self.assertEqual(F.senza_tempi(reg["passi"]),F.senza_tempi(U.VR.registri(cont)["passi"]))
            for j,p in enumerate(reg["passi"]):
                for n,g in gruppi["nomi"].items():
                    self.assertTrue(math.isclose(p["lr_tensori"][n], U.LR[g]*U.trainer.lr_lambda(cfg,7)(j)))
            self.assertEqual((cont/"consumati.tsv").read_bytes(),(dest/"piano.tsv").read_bytes())

    def test_quattro_config(self):
        configurazioni = []
        for v in U.A.VARIANTI:
            r,cfg,sha = U.trainer.carica_ricetta(ROOT/f"config/runs/prevenzione-c3-{v.lower()}.json")
            self.assertEqual(cfg["valuta_ai_passi"],[64,256,512])
            self.assertFalse(cfg["valutazioni_intermedie"] or cfg["valutazioni_finali"])
            self.assertEqual(cfg["diagnostica_tensori_ogni_passi"],16)
            self.assertEqual((r["piano"]["seme"], cfg["warmup_passi"], cfg["esempi_per_passo"]),(20261225,410,8))
            self.assertEqual((cfg["lr"],cfg["ottimizzatore"]["normuon"]["lr"]),(.0005,.006))
            configurazioni.append(cfg)
            print(v,sha,r["corpus"],r["destinazione"])
        self.assertEqual(len(set(map(U.Q.impronta,configurazioni))),1)


if __name__ == "__main__":
    unittest.main()
