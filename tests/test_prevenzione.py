"""Collaudi senza pesi e senza pannelli scientifici."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src")]
import prevenzione_riserve as R
from limite_vl import prevenzione as A, algebra_grafico as G, recupero_pannelli as V


class Fatti(unittest.TestCase):
    def setUp(self):
        self.i = G.Istanza((1,-4), (4,5), (0,-1), (2,3))
        self.f = G.premesse(self.i)

    def test_scambi(self):
        r, s = self.f.split(". ")
        t = s.replace("A(0, -1) and B(2, 3)", "B(2, 3) and A(0, -1)")+" "+r+"."
        self.assertEqual(A.ingresso(t, "q"), A.ingresso(self.f, "q"))
        self.assertTrue(A.valuta(t, "somma", self.f)["fedele"])
        t = t.replace("B(", "Z(")
        self.assertFalse(A.valuta(t, "somma", self.f)["fedele"])
        self.assertTrue(A.valuta(t, "somma", self.f)["equivalente"])

    def test_indipendenza(self):
        t = self.f.replace("B(2, 3)", "B(2, 1)")
        x = A.ingresso(t, "q")[1]["somma"]
        self.assertEqual(x, "3")
        v = A.valuta(t, "somma", self.f, x)
        self.assertTrue(v["coerente"])
        self.assertFalse(v["solver"] or v["simbolico"])
        self.assertTrue(A.valuta(t, "prodotto", self.f)["simbolico"])
        par = V.parziali(self.i, "retta_2")
        self.assertEqual(A.integra(par, "1", "q"), A.ingresso(t, "q"))
        self.assertIn("1/2", A.integra(par, "1/2", "q")[0])
        with self.assertRaises(ValueError):
            A.integra(par, "1. Answer 3", "q")

    def test_ordinata_esatta(self):
        par = V.parziali(self.i, "retta_2")
        for testo, numero in [("y = -2", "-2"), ("-2.0", "-2"), (r"\boxed{\frac{-4}{2}}", "-2"),
                              ("0.00", "0"), (r"\frac{2}{4}", "1/2")]:
            self.assertEqual(A.completa(par, testo, "q"), A.integra(par, numero, "q"))
        for testo in ("", "1/0", "y = 3 or 2", "<think>3", "100000000"):
            with self.assertRaisesRegex(ValueError, "^lettura:"):
                A.completa(par, testo, "q")
        with self.assertRaisesRegex(ValueError, "degeneri"):
            A.completa(V.parziali(self.i, "parabola"), "-4", "q")

    def test_ordinata_errata_al_solver_senza_gold(self):
        from unittest.mock import patch
        from contextlib import nullcontext
        import prevenzione_zero as z
        par = V.parziali(self.i, "retta_2")
        r = dict(id="a", grafico="a", domanda="q", ordinata="y?", parziale=par)
        for gold in ("3", "99"):
            with patch.object(z.N, "intervento", return_value=nullcontext()), \
                    patch.object(z, "batch", side_effect=lambda proc, q, *args: q), \
                    patch.object(z, "libero", side_effect=[dict(testo=t) for t in
                                 ("", self.f, "y = 1.0", "4", "3")]) as solver:
                res = z.percorso(None, None, None, ROOT, r, {"ordinata": gold})
                self.assertEqual(solver.call_args.args[2], A.integra(par, "1", "q")[0])
                self.assertEqual(res["solver"]["ordinata"]["implicata"]["somma"], "3")

    def test_rifiuti(self):
        for t in (self.f.split(". ")[1], self.f+" x=2", self.f.replace("B(2", "B(0"),
                  self.f.replace("P(4", "P(1"), self.f.replace("4, 5", "4, -4"),
                  self.f.replace("-1", "-100").replace("2, 3", "2, -100")):
            self.assertTrue(A.valuta(t, "somma", self.f)["astensione"], t)
        self.assertIsNone(A.valuta(self.f.replace("2, 3", "2, 99"), "somma", self.f)["astensione"])

    def test_procedure(self):
        self.assertEqual(len({q for j in range(8) for _, q, _ in A.procedure(j)}), 32)
        self.assertEqual(R.configurazione()["passi"][-1], 8192)

    def test_pannello(self):
        b = G.controfattuale(self.i, "pendenza", 1)
        from dataclasses import replace
        from random import Random
        st = G.stile(Random(42))
        rows = [dict(specifica=G.specifica(replace(i, stile=st)), membro=k, png=str(k), indice=0,
                     famiglia="a", tipo="pendenza", gold=dict(somma=G.gold(i,"somma")))
                for k, i in enumerate((self.i,b))]
        p, q = A.pannello(rows)
        self.assertEqual(p[0]["casi"]["parziale"], q[0]["casi"]["parziale"])
        self.assertNotEqual(p[0]["casi"]["bianco"], q[0]["casi"]["bianco"])
        self.assertEqual(p[0]["casi"]["estrazione"], q[0]["casi"]["estrazione"])


class Fattori(unittest.TestCase):
    def test_stile_indipendente_dall_ordine_dei_campi(self):
        import prevenzione_dati as d
        from random import Random
        stile = G.stile(Random(42))
        def riga(s):
            i = G.Istanza((1,-4), (4,5), (0,-1), (2,3), stile=s)
            return dict(specifica=G.specifica(i), finestra=0, gold={})
        righe = [riga(stile), riga(dict(reversed(list(stile.items()))))]
        self.assertEqual(d.distribuzione(righe)["stile"], {G.canonico(stile): 2})

    def test_prefisso_viste_spaiate(self):
        import prevenzione_cpu as cpu
        righe = [dict(origine=cpu.F.PREVENZIONE, compito="a/"+t, meta=dict(problema=p))
                 for t,p in [("lettura","x"), ("premesse","a"), ("figura","b"),
                             ("figura","a"), ("premesse","c")]]
        self.assertEqual([cpu.problemi_distinti(righe[:i]) for i in range(6)], [0,0,1,2,2,3])

    def test_otto(self):
        import prevenzione_dati as d
        from random import Random
        i = G.Istanza((1,-4), (4,5), (0,-1), (2,3), stile=G.stile(Random(42)))
        r = dict(geometria="g",png="sha",famiglia="f",split="test",problema="p",specifica=G.specifica(i))
        for j in range(24):
            rows = list(d.viste(r,j,j%2))
            d.verifica_viste(rows)
        rows[7]["meta"]["operazione"] = rows[3]["meta"]["operazione"]
        with self.assertRaisesRegex(ValueError,"operazione"):
            d.verifica_viste(rows)
        rows[7]["meta"]["operazione"] = rows[6]["meta"]["operazione"]
        rows[4]["meta"]["ruolo"] = rows[0]["meta"]["ruolo"]
        with self.assertRaisesRegex(ValueError,"punto ripetuto"):
            d.verifica_viste(rows)

    def test_componenti(self):
        import prevenzione_dati as d
        rr = [dict(scena=str(j),sha256=h,coppia=c,famiglia="formule") for j,(h,c) in
              enumerate([("a","c"),("b","c"),("b",None),("d",None),("e",None),("f",None)])]
        self.assertEqual(sorted(map(len,d.componenti(rr))), [1,1,1,3])
        sel = list(d.annidate(rr,dict(formule=3),2))
        self.assertIn({s["scena"] for s in sel[:3]},[set("012"),set("345")])


class Piano(unittest.TestCase):
    def test_confine(self):
        import tempfile
        import prevenzione_piano as l
        from prevenzione_cpu import H
        from dataclasses import replace
        rows = [dict(scena=str(j),passaggio=1+j//64,sha256=str(j%8),
                     origine="mm-1" if j%64<32 else l.F.PREVENZIONE,
                     compito=l.F.COMPITI_PREVENZIONE[(j//8)%4]) for j in range(128)]
        pn = l.piano.costruisci(rows,42,1,8)
        i = {r["scena"]:r for r in rows}
        with tempfile.TemporaryDirectory() as t:
            res = l.confine(pn,i,Path(t))
            self.assertEqual(res["registri"][9]["tenute"],72)
            for v in A.VARIANTI:
                ric = l.bozza(v,Path(t),"0"*64,8192)
                cfg = H.trainer.valida_config(l.ricetta.config_trainer(ric))
                self.assertEqual(cfg["inizializzazione"]["adapter_sha256"],H.SHA_I)
                self.assertEqual(cfg["warmup_passi"],410)
        self.assertEqual(pn,l.piano.costruisci(rows[::-1],42,1,8))
        with self.assertRaisesRegex(ValueError,"epoca"):
            l.piano.costruisci(rows,42,2,8)
        misti = [list(b) for b in pn.lotti]
        j = next(j for j in range(1,8) if l.tipo(i[misti[j][0]])!=l.tipo(i[misti[0][0]]))
        misti[j][0],misti[0][0] = misti[0][0],misti[j][0]
        with self.assertRaisesRegex(ValueError,"misto"):
            l.verifica_gruppi(replace(pn,lotti=misti),i)
        storico = [dict(scena=r["scena"]) for r in rows]
        self.assertEqual(l.piano.costruisci(storico,42,2,8).flusso(),l.dati.ordine(storico,42,2))


class Tecnica(unittest.TestCase):
    def test_interventi_a_zero(self):
        import torch
        import fixture_vl as f
        import prevenzione_zero as z
        import prevenzione_esito as e
        model = f.variante("C",lm=f.decoder_nuovo(),aux_reinjection="rms",
                           projector_input_norm="layernorm-affine",aux_norm_order="post-shuffle").eval()
        try:
            prima = z.T.impronta_adapter(model)
            proc = f.FakeProcessor("rows")
            b = z.left_pad([z.T.pilota.esempio_c3(proc,f.png(64,64,3),"Test?")])
            with torch.no_grad():
                x,_,_ = z.N.collaudo(model,b)
                for c in ("111","101","100","001","000"):
                    with z.N.intervento(model,c,iniziale=True) as a:
                        y = z.N.prefill(model,b)
                    self.assertTrue(a["residui_nulli"])
                    if c in ("111","101"):
                        self.assertTrue(torch.equal(x,y))
            self.assertEqual(e.effetti({"000":1,"001":2,"100":3,"101":5,z.TESTO:4})["interazione"],1)
            model.set_trainable("f1")
            params = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
            for n,p in params:
                p.grad = torch.zeros_like(p) if "fc1" in n else torch.randn_like(p)
            torch.nn.utils.clip_grad_norm_([p for _,p in params],1)
            cfg = z.T.trainer.carica_ricetta(z.H.ricette()[0])[1]
            cfg["warmup_passi"] = 410
            for mu,adam in R.configurazione()["copie_lr"]:
                cfg["lr"] = adam
                cfg["ottimizzatore"]["normuon"]["lr"] = mu
                stime = z.T.stima_copie(cfg,params,orizzonte=8192)
                self.assertEqual(len(stime),19)
                self.assertTrue(all(abs(s["lr"]-s["picco"]/410)<1e-10 for s in stime))
                self.assertTrue(any(s["rapporto"] is None for s in stime))
                self.assertEqual(prima,z.T.impronta_adapter(model))
        finally:
            model.remove_hooks()

    def test_launcher(self):
        import subprocess
        import prevenzione_calibrazione
        launcher = (ROOT/"slurm/recupero_c3.sbatch").read_text()
        corpo = launcher[launcher.index("op=$1"):launcher.index("export SEED=")]
        for op in ("riserve","dati","pacchetti","verifica","tecnica","zero","calibra","esito","training"):
            r = subprocess.run(["bash","-c",'set -eu; OUTPUT_ROOT=y; SLURM_JOB_ID=42; '+corpo+
                                'echo "$modo" "${args[@]}"',"fixture","prev-"+op,"sha","123"],
                               capture_output=True,text=True)
            if op=="training":
                self.assertEqual(r.returncode,2)
            else:
                self.assertEqual(r.stdout.split()[:2],["gpu" if op in ("zero","calibra") else "cpu",
                                                      "scripts/prevenzione_c3.py"])


if __name__ == "__main__":
    unittest.main()
