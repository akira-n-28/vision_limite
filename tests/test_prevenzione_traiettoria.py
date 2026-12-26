"""Fixture sintetiche. Nessun accesso alle chiavi reali."""
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src")]
from limite_vl import prevenzione_traiettoria as Q
from limite_vl import prevenzione as A, algebra_grafico as G


def coppia():
    i = G.Istanza((1,-4), (4,5), (0,-1), (2,3))
    b = G.controfattuale(i, "pendenza", 1)
    st = G.stile(Random(42))
    return list(A.pannello([dict(specifica=G.specifica(replace(x, stile=st)), membro=k, png=str(k), indice=0,
                                famiglia="a", tipo="pendenza", gold=dict(somma=G.gold(x,"somma")))
                            for k, x in enumerate((i,b))], traiettoria=True))


def record(r, c, testo):
    g = dict(testo=testo, eos=False, passi=Q.LIMITI[c], token_generati=Q.LIMITI[c],
             p_eos=.02, rango_eos=4, tempo_s=1) if testo is not None else None
    return dict(richiesta=dict(id=r["id"], png=r["png"], condizione=c, braccio="I", passo=0,
                               limite=Q.LIMITI[c]), checkpoint="I", g=g, riuso=None,
                ripetizioni_8grammi=0, ingresso={} if g else dict(astensione="due frasi"))


class Traiettoria(unittest.TestCase):
    def test_rilettura_json_solver_attivo(self):
        import json
        for r,k in coppia():
            for c, fonte, risposta in [("parziale","ordinata",k["ordinata"]),
                                        ("estratta","estrazione",k["fatti"])]:
                prec = {fonte: record(r, fonte, risposta)}
                x = Q.prepara(r, c, prec)
                self.assertEqual(x["prompt"], r["casi"][Q.TESTO])
                self.assertEqual(x["soluzione"][k["operazione"]], k["gold"])
                copia = json.loads(json.dumps(x))
                self.assertEqual(copia, x)
                copia["soluzione"]["curve"][0] = "alterato"
                self.assertNotEqual(copia, x)

    def test_rilettura_cieca_e_riuso(self):
        import tempfile
        from unittest.mock import patch
        import torch
        import fixture_vl as f
        import prevenzione_traiettoria as g
        proc = f.ProcessoreFinto()
        proc.tokenizer.chat_template = "fixture"
        proc.tokenizer.get_vocab = lambda: {"x":1}
        model = f.variante("C", lm=f.decoder_nuovo(), aux_reinjection="rms",
                           projector_input_norm="layernorm-affine", aux_norm_order="post-shuffle").eval()
        calls = []

        def simula(m, proc, b, vis, budget):
            calls.append(vis)
            if vis:
                for module in m.projector_modules().values():
                    for layer in (module.fc1, module.fc2):
                        layer(torch.zeros(1,layer.in_features))
            ids = [2]*min(132,budget-1)
            prompt = b["input_ids"][0].tolist()
            return dict(testo=proc.tokenizer.decode(ids), token_ids=ids+[g.H.processing.EOS_ID],
                        arresto="eos", eos=True, token_generati=len(ids), passi=len(ids)+1,
                        argmax=2, p_eos=.01, rango_eos=2, prompt_ids=prompt, token_prompt=len(prompt), tempo_s=1.)

        try:
            with tempfile.TemporaryDirectory() as td, patch.object(g,"OUT",Path(td)), \
                    patch.object(g.Z,"libero",side_effect=simula), patch.object(g.torch.cuda,"max_memory_reserved",return_value=1):
                r, _ = coppia()[0]
                r.update(dimensioni=[64,64],bianco="bianco.png")
                png = Path(td)/"33485/png"
                png.mkdir(parents=True)
                (png/(r["png"]+".png")).write_bytes(f.png(64,64,3))
                (png.parent/r["bianco"]).write_bytes(f.png(64,64,4))
                originali = {}
                for p,v in [(0,"I"),(1024,"S")]:
                    attese = [dict(record(r,c,"1")["richiesta"], passo=p, braccio=v) for c in Q.LIMITI]
                    out = Path(td)/v
                    out.mkdir()
                    args = proc,[r],attese,dict(passo=p,braccio=v),"d","1",originali
                    with patch.object(g,"verificato",side_effect=AssertionError("accesso alla chiave")):
                        rr = g.tappa(*args,modelli=(model,None),out=out)
                    arch = [g.H.leggi(x) for x in sorted(out.glob("*.json"))]
                    self.assertEqual(g.tappa(*args,archivio=arch),rr)
                    self.assertEqual(sum(x["g"] is None for x in rr),2)
                    originali[r["id"]] = next(x for x in rr if x["richiesta"]["condizione"] == Q.TESTO)
                    arch[0]["g"]["token_ids"][0] = 3
                    with self.assertRaises(ValueError):
                        g.tappa(*args,archivio=arch)
                self.assertEqual((len(calls),sum(calls)),(9,8))
        finally:
            model.remove_hooks()

    def test_coppia_e_discordanza(self):
        for errore in (False, True):
            esiti = []
            for j, (r, k) in enumerate(coppia()):
                for c, t in [("ordinata", "99" if j and errore else k["ordinata"]),
                             ("estrazione", k["fatti"]), ("estratta", None),
                             ("bianco", k["gold"]), (Q.TESTO, "99")]:
                    esiti.append(Q.correggi(record(r, c, t), k))
            s = Q.sintesi(esiti)
            self.assertEqual(s["entrambe"], 1 - errore)
            self.assertEqual(s["ordinata"]["corretto"], 2 - errore)
            self.assertEqual(s["estrazione"]["corretto"], 2)
            self.assertEqual(s["bianco"]["corretto"], 2)
            self.assertEqual(s["bianco"]["corretto_eos"], 0)
            self.assertEqual(s["estratta"]["astensioni"], 2)
            self.assertIsNone(s["mantenuti"])

    def test_completamento_del_membro_modificato(self):
        (r, k), (m, h) = coppia()
        a = record(r, "ordinata", k["ordinata"])
        b = record(m, "ordinata", h["ordinata"])
        with self.assertRaisesRegex(ValueError, "estranea"):
            Q.prepara(m, "parziale", dict(ordinata=a))
        x = Q.prepara(m, "parziale", dict(ordinata=b))
        self.assertEqual(x["prompt"], m["casi"][Q.TESTO])
        self.assertNotEqual(x["prompt"], r["casi"][Q.TESTO])
        b["g"]["testo"] = "?"
        self.assertIn("astensione", Q.prepara(m, "parziale", dict(ordinata=b)))

    def test_copertura_indipendente(self):
        rows = [record(r, "ordinata", "1") for r,k in coppia()]
        piano = [x["richiesta"] for x in rows]
        Q.copertura(piano, rows, "I")
        for err in (rows[:1], rows[:1]*2, rows[::-1], [rows[0],dict(rows[1], checkpoint="S")],
                    [rows[0],dict(rows[1], richiesta=dict(piano[1], condizione="estrazione"))]):
            with self.assertRaises(ValueError):
                Q.copertura(piano, err, "I")

    def test_riuso_e_rifiuti(self):
        x = record(coppia()[0][0], Q.TESTO, "5")
        x["ingresso"] = dict(ids=[1, 2], decoder="d", template="f1")
        q = dict(x["richiesta"], passo=1024, braccio="T")
        self.assertEqual(Q.riutilizza(q, x["ingresso"], x, "1")["job"], "1")
        for a,b in [(q, dict(x["ingresso"], ids=[2])), (q, dict(x["ingresso"], decoder="e")),
                    (dict(q, condizione="bianco"), x["ingresso"]), (dict(q, limite=32), x["ingresso"])]:
            with self.assertRaises(ValueError):
                Q.riutilizza(a, b, x, "1")


if __name__ == "__main__":
    unittest.main()
