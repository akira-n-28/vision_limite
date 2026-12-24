"""Fixture di accettazione per il confronto C3, senza modelli reali."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import recupero_sviluppo as S
from limite_vl import recupero_valutazione as E
from limite_vl.recupero_c3 import impronta
from limite_vl.recupero_pannelli import NT, T


class Sviluppo(unittest.TestCase):
    def test_tabella_e_ic(self):
        modelli = {}
        for m in "ABCR":
            rows = []
            for j in range(64):
                for i in range(2):
                    k = dict(famiglia=str(j), tipo="pendenza" if j < 32 else "apertura",
                             condizione="figura", id=f"{j}-{i}", membro=i, gold="3/2" if i else "-1")
                    # C vince su 32 pendenze. Aperture giuste per entrambi, A sbaglia un membro.
                    testo = r"\boxed{\frac{3}{2}}" if i else "-1"
                    if m == "A" and j < 32 and i:
                        testo = "senza conclusione"
                    rows.append(E.giudica(k, testo, limite=bool(i)))
            modelli[m] = E.famiglie(rows)
        rep = E.primario(modelli)
        self.assertEqual(rep["righe_A_colonne_C_01"], [[0, 32], [0, 32]])
        self.assertEqual(rep["C_meno_A_pp"], 50)
        self.assertEqual(rep["ic95_pp"], [50, 50])
        self.assertEqual(rep["successi"], dict(A=32, B=64, C=64, R=64))
        print("Fixture appaiata", rep)

    def test_sottoinsieme_comune_duplicato_chiave(self):
        attesi = [dict(id=str(j), condizione="figura") for j in range(4)]
        for m in "RABC":
            with self.subTest(m=m), self.assertRaisesRegex(ValueError, "incompleto"):
                E.indice_esatto(attesi[2:], attesi)
        with self.assertRaisesRegex(ValueError, "duplicati"):
            E.indice_esatto(attesi + attesi[:1], attesi)
        keys = [dict(r, ingresso=impronta(r)) for r in attesi]
        S.valida_chiavi(attesi, keys)
        keys[0]["ingresso"] = keys[1]["ingresso"]
        with self.assertRaisesRegex(ValueError, "chiave"):
            S.valida_chiavi(attesi, keys)

    def test_mm_nativa_e_membro_perso(self):
        chiavi = [dict(id=v, variante=v, famiglia="grafici", compito="grafici/valore", coppia="xy",
                       risposta=str(j), tipo_risposta="numero", opzioni=None, contesto=[], tolleranza_relativa=None)
                  for j, v in enumerate("ab")]
        ps = [dict(id=k["id"], testo=k["risposta"], eos=True, token_generati=1, modello="C") for k in chiavi]
        rep = E.esiti_mm(chiavi, ps)
        self.assertEqual(rep["per_famiglia"]["grafici"]["coppie"]["corretti"], 1)
        with self.assertRaisesRegex(ValueError, "incompleto"):
            E.esiti_mm(chiavi, ps[:1])
        with self.assertRaisesRegex(ValueError, "senza entrambe"):
            E.esiti_mm(chiavi[:1], ps[:1])

    def test_conservazione(self):
        def caso(i, cond, ok):
            return dict(id=str(i), condizione=cond, tipo="somma", gold="2", ok=ok)
        t, nt = [caso(1, T, False)], [caso(1, NT, True)]
        rows = E.conservati(t, nt)
        self.assertEqual(E.quota_conservati(rows), dict(numeratore=0, denominatore=0, quota=None))
        self.assertIsNone(rows[0]["conservato"])
        t.extend([caso(2, T, True), caso(3, T, True)])
        nt.extend([caso(2, NT, True), caso(3, NT, False)])
        self.assertEqual(E.quota_conservati(E.conservati(t, nt)), dict(numeratore=1, denominatore=2, quota=.5))

    def test_scambio_sotto_nome_atteso(self):
        with tempfile.TemporaryDirectory() as d, patch.object(S.run, "OUT", Path(d)):
            root = Path(d) / "987"
            root.mkdir()
            ck = root / "checkpoint/passo-000256"
            ck.mkdir(parents=True)
            file = ck / "vl_adapter.safetensors"
            (ck / "vl_config.json").write_text("{}")
            torch.save({"passo": 256}, ck / "stato.pt")
            save_file({"peso": torch.ones(3)}, str(file))
            rep = dict(job="987", variante="A", **S.run.impronte(ck))
            (root / "produzione.json").write_text(json.dumps(rep))
            def osserva(v, job):
                return dict(job=job, variante=v, **S.run.impronte(ck)), {}, []
            with patch.object(S.run, "produzione", osserva):
                S.run.verifica_produzione("A", "987")
                save_file({"peso": torch.zeros(3)}, str(file))
                with self.assertRaisesRegex(ValueError, "diversi dalla produzione"):
                    S.tech.carica("A", ck, S.P.sha256_file(file), {}, "cpu", job="987")


if __name__ == "__main__":
    unittest.main(verbosity=2)
