"""Percorso comune su snapshot ridotti, incluse inizializzazione, verifica e ripresa."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file

import fixture_vl as f
import test_caricamento as small
import pilota1_addestramento as T
from limite_vl import caricamento, memoria, ricetta


def processore(encoder, siti=None):
    p = f.ProcessoreFinto()
    p.memory = bool(siti)
    return p


class Trainer(unittest.TestCase):
    def test_rifiuta_ricetta_storica_con_lettori(self):
        for sites in ([],[3,3,27,39],[3,15,27,43],[3,15,True,39],list(memoria.SITI)):
            self.assertTrue(f.rifiutata(f.con(f.riferimento(),modello__memoria=sites)))

    def test_ripresa_e_rifiuti(self):
        with tempfile.TemporaryDirectory() as tmp, small.ambiente_hf(Path(tmp)/"hf"), \
                patch.object(caricamento,"processore",processore):
            weights = small.hub_piccolo(Path(tmp)/"hf")
            a = f.ambiente(Path(tmp))
            initial = {}
            for mode in ("c3","diretto","memoria","rms"):
                r = f.con(a["ric"],nome=mode,modello__pesi_sha256=weights,modello__vision_precision="bf16",
                          modello__prodotti_proiettori="bf16",modello__adapter_iniziale={"seme":0},
                          addestramento__coda="nuova",valutazione__generazione_batch=1,
                          valutazione__max_nuovi_token=2,valutazione__finali=[])
                r["addestramento"]["ottimizzatore"]["normuon"].pop("tensori")
                if mode!="c3":
                    r["modello"].update(rami_ausiliari=[],reiniezione="diretta")
                if mode in ("memoria","rms"):
                    r["modello"]["memoria"] = list(memoria.SITI)
                if mode=="rms":
                    r["modello"]["scala_lettori"] = "rms"
                path = T.inizializza(f.scrivi(Path(tmp)/"inizio.json",r),a["env"])
                initial[mode] = load_file(str(path.parent/"vl_adapter.safetensors"))
                r = ricetta.carica(path)
                runs = []
                for name in ("continuo","ripresa"):
                    r["destinazione"] = "${OUTPUT_ROOT}/runs/"+mode+"-"+name
                    dest = ricetta.percorsi(r,a["env"])["destinazione"]
                    runs.append(dest)
                    file = f.scrivi(Path(tmp)/"prova.json",r)
                    def run(job,last=None):
                        return T.esegui_ricetta(file,job,env=a["env"],device="cpu",log=f.SILENZIO,
                                                fino_al_passo=last)
                    if mode=="rms" and name=="continuo":
                        weights_path = path.parent/"vl_adapter.safetensors"
                        raw = weights_path.read_bytes()
                        weights_path.write_bytes(raw+b"x")
                        with self.assertRaisesRegex(ValueError,"sha256"):
                            run("iniziale")
                        self.assertFalse(dest.exists())
                        weights_path.write_bytes(raw)
                    if name=="ripresa":
                        self.assertEqual(run("inizio",2),0)
                        ck = T.ultimo_checkpoint(dest)
                        bad = ck/"stato.pt"
                        original = bad.read_bytes()
                        st = torch.load(bad,weights_only=True)
                        st["ottimizzatore"]["composto"]["normuon"]["param_groups"][0]["params"].reverse()
                        torch.save(st,bad)
                        registri = [dest/k for k in ("passi.jsonl","consumati.tsv","tentativi.jsonl")]
                        before = f.istantanea(*registri)
                        self.assertEqual(run("associazione"),1)
                        self.assertEqual(before,f.istantanea(*registri))
                        bad.write_bytes(original)
                        if mode=="rms":
                            vl = ck/"vl_config.json"
                            raw = vl.read_bytes()
                            vl.write_text(raw.decode().replace('"rms"', '"originale"'))
                            self.assertEqual(run("scala"),1)
                            self.assertEqual(before,f.istantanea(*registri))
                            vl.write_bytes(raw)
                        reg = registri[1]
                        raw = reg.read_bytes()
                        reg.write_bytes(raw.replace(b"s00",b"x00",1))
                        before = f.istantanea(*registri)
                        self.assertEqual(run("prefisso"),1)
                        self.assertEqual(before,f.istantanea(*registri))
                        reg.write_bytes(raw)
                    self.assertEqual(run("fine"),0)
                self.assertTrue(f.checkpoint_uguali(*runs)[0])
                self.assertEqual(*(f.predizioni(d) for d in runs))
                self.assertEqual(*((d/"consumati.tsv").read_bytes() for d in runs))
                x,y = [f.senza_tempi(f.dati.leggi_jsonl(d/"passi.jsonl")) for d in runs]
                self.assertEqual(x,y)
                if mode in ("memoria","rms"):
                    self.assertTrue(all(not z["token_immagine"] and z["accessi_query_cella"]>0 for z in x))
                    self.assertTrue(all(x[0]["norma_aggiornamento_tensori"][k]>0 if k.endswith("alpha")
                                        else x[0]["norma_aggiornamento_tensori"][k]==0 for k in initial[mode]))
            for k,v in initial["c3"].items():
                if k.startswith("projector."):
                    self.assertTrue(all(torch.equal(v,w[k]) for w in initial.values()))
            self.assertTrue(torch.equal(initial["c3"]["vision_token_embeds"],initial["diretto"]["vision_token_embeds"]))
