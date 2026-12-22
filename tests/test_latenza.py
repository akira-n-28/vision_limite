"""Lettura verificata del campione e greedy, senza asset esterni né CUDA."""
import io
import json
import sys
import tarfile
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import f1_architetture_latenza as lat
from limite_vl import f1_dati as F, pilota1_dati as D


class Latenza(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "campione.json"
        self.files = []
        self.rows = []
        for i, p in enumerate(("mm-sviluppo", "f1-sviluppo", "mm-sviluppo")):
            data = bytes([i])
            self.rows.append(dict(pacchetto=p, id=str(i), strato="a/b", sha256=D.sha256_bytes(data)))
        for p in sorted({e["pacchetto"] for e in self.rows}):
            js, tar = F.file_pacchetto(p)
            (self.root / js).parent.mkdir(parents=True)
            with (self.root / js).open("w") as out, tarfile.open(self.root / tar, "w") as tf:
                for r in reversed(self.rows):
                    if r["pacchetto"] != p:
                        continue
                    key = r["id"]
                    name = f"fig-{key}.png"
                    print(json.dumps(dict(id=key, immagine=name, domanda="q"+key)), file=out)
                    info = tarfile.TarInfo(name)
                    info.size = 1
                    tf.addfile(info, io.BytesIO(bytes([int(key)])))
            self.files.extend((js, tar))
        self.manifest()

    def manifest(self):
        files = [dict(file=f, sha256=D.sha256_bytes((self.root / f).read_bytes())) for f in self.files]
        (self.root / "manifest.json").write_text(json.dumps(dict(esito="conforme", file=files)))

    def campione(self):
        self.path.write_text(json.dumps(dict(elenco=self.rows)))
        return patch.object(lat, "CAMPIONE_SHA256", D.sha256_bytes(self.path.read_bytes()))

    def leggi(self):
        return lat.ingressi_campione(self.path, self.root)

    def test_una_lettura(self):
        with self.campione():
            orig = Path.read_bytes
            letture = Counter()

            def sostituisci(path):
                data = orig(path)
                letture[str(path.relative_to(self.root))] += 1
                path.write_bytes(b"alterato")
                return data

            with patch.object(Path, "read_bytes", sostituisci):
                out, ident = self.leggi()
            self.assertEqual(letture, Counter(self.files + ["campione.json", "manifest.json"]))
            self.assertEqual([(x["id"], x["domanda"], x["png"]) for x in out],
                             [(str(i), f"q{i}", bytes([i])) for i in range(3)])
            self.assertEqual(len({x["manifest_sha256"] for x in ident["pacchetti"].values()}), 1)

    def test_rifiuti(self):
        with self.campione():
            for name in [self.path.name, *self.files]:
                path = self.root / name
                raw = path.read_bytes()
                path.write_bytes(raw + b" ")
                with self.assertRaisesRegex(ValueError, "sha256"):
                    self.leggi()
                path.write_bytes(raw)
            self.rows[0]["sha256"] = self.rows[-1]["sha256"]
        with self.campione(), self.assertRaisesRegex(ValueError, "PNG"):
            self.leggi()
        self.rows[0]["pacchetto"] = "riservato"
        with self.campione(), self.assertRaisesRegex(ValueError, "pacchetto"):
            self.leggi()

    def test_greedy(self):
        x = dict(png=b"", domanda="")
        batch = dict(input_ids=torch.tensor([[0]]), attention_mask=torch.tensor([[1]]))
        for logits, gen, atteso, pari in [([1, 1, 1, 1], 0, 0, True), ([1, 2, 1, 1], 1, 1, False),
                                         ([1, 2, 1, 1], 2, 1, False)]:
            class Modello:
                def __call__(self, **kw):
                    return SimpleNamespace(hidden_states=torch.zeros(1, 1, 4))

                def logits(self, h):
                    return torch.tensor([[logits]], dtype=torch.bfloat16)

                def generate(self, ids, **kw):
                    return torch.tensor([[0, gen]])

            topk = torch.topk

            def altro_ordine(v, k):
                if pari:  # ordine ammesso in parità, indipendente dal backend
                    return SimpleNamespace(values=v[2:], indices=torch.tensor([2, 3]))
                return topk(v, k)

            with patch.object(D, "esempio"), patch("limite_vl.generation.left_pad", return_value=batch), \
                    patch.object(torch, "topk", altro_ordine):
                args = Modello(), None, x, "", "cpu"
                misura = lat.misura_una(*args, sync=lambda: None)
                check = lat.controllo_generate(*args)
            self.assertEqual(misura["token"], atteso)
            self.assertEqual(check["misurato"], atteso)
            self.assertEqual(check["uguale"], atteso == gen)
            self.assertEqual(misura["pareggio_esatto"], pari)
            self.assertEqual(check["distanza_primi_due"], 0 if pari else 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
