"""Casi noti senza checkpoint o chiavi scientifiche."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import prevenzione_ingressi as I
from prevenzione_ingressi import F
from test_prevenzione_traiettoria import coppia, record
import fixture_vl as fixture


class Finale(unittest.TestCase):
    def test_invarianza(self):
        pair = coppia()
        self.assertEqual(len({k["gold"] for _, k in pair}), 2)
        self.assertEqual(len({k["prodotto"] for _, k in pair}), 1)
        for valore, esito in [(pair[0][1]["prodotto"], True), ("45", False)]:
            voti = []
            for r, k in pair:
                x = record(r, "integrata", "\\boxed{"+valore+"}")
                x["richiesta"].update(pannello="finale", condizione="invarianza")
                voti.append(F.correggi_singola(x, k)["corretto"])
                with self.assertRaises(ValueError):
                    F.correggi_singola(x, pair[1-k["membro"]][1])
            print("Somme", [k["gold"] for _, k in pair], "prodotto", k["prodotto"], "risposta", valore, voti)
            self.assertEqual(voti, [esito, esito])

    def test_trasferimento(self):
        r, _ = coppia()[0]
        x = record(r, "bianco", r"\boxed{\frac{12}{7}}")
        x["richiesta"].update(pannello="trasferimento")
        k = dict(id=r["id"], tipo="sistema", gold="12/7", trattenuto=False)
        self.assertTrue(F.correggi_singola(x, k)["corretto"])
        self.assertFalse(F.correggi_singola(x, dict(k, gold="12/5"))["corretto"])

    def test_scambio_png_stessi_token(self):
        proc = fixture.ProcessoreFinto()
        png = {str(j): fixture.png(64, 96, j) for j in (1, 2)}
        info = {n: I.immagine(n, raw) for n, raw in png.items()}
        a = dict(immagine="1")
        def codifica(source):
            return I.codifica(proc, a, "same", source, info)[1]
        uno = codifica(png)
        a["immagine"] = "2"
        due = codifica(png)
        self.assertEqual(uno["ids"], due["ids"])
        self.assertNotEqual(uno["pixel"], due["pixel"])
        with self.assertRaisesRegex(ValueError, "byte PNG"):
            codifica({"2": png["1"]})


    def test_ripresa_e_rinvii(self):
        import tempfile
        from unittest.mock import patch
        import prevenzione_finale as Z
        r, k = coppia()[0]
        proc = fixture.ProcessoreFinto()
        proc.tokenizer.decode = lambda ids, **kw: "".join(map(chr, ids))
        png = {"test": fixture.png(64, 64, 7)}
        info = {"test": I.immagine("test", png["test"])}
        def richiesta(c):
            vis = c in F.Q.BREVI
            return dict(blocco="V", pannello="finale", condizione=c, id=r["id"], limite=F.LIMITI[c],
                        png=r["png"], immagine="test" if vis else None, modello="V" if vis else F.TESTO)
        rif = [dict(richiesta(F.TESTO), blocco="rif")]
        attese = [richiesta(c) for c in (*F.Q.BREVI, F.TESTO, *F.DINAMICHE)]
        rows = {r["id"]:r}
        prefissi = I.statici(proc, rows, attese, png, info)
        args = rows, png, info, prefissi, proc
        chiamate = []
        def simula(model, lm, proc, b, vis, limite):
            chiamate.append(limite)
            testo = {64: r"\boxed{0}", 128: k["fatti"], 3072: r"\boxed{4}"}[limite]
            ids = [*map(ord, testo), I.PR.EOS_ID]
            prompt = b["input_ids"][0].tolist()
            return dict(testo=testo, token_ids=ids, arresto="eos", eos=True, passi=len(ids),
                        token_generati=len(ids)-1, argmax=ids[0], p_eos=.1, rango_eos=2, prompt_ids=prompt,
                        token_prompt=len(prompt), tempo_s=1, picco_byte=1, riservata_byte=2,
                        prodotti={"fp32": 6} if vis else {})
        with tempfile.TemporaryDirectory() as d, patch.object(Z.G, "template", return_value=Z.TEMPLATE), \
                patch.object(Z.G, "genera_una", side_effect=simula):
            path = Path(d)
            originale, = Z.esegui(rif, *args, Z.PURO, {}, "1", modelli=(None,None), destinazione=path/"1")
            dati = (*args, {"braccio":"V"}, {r["id"]: originale})
            Z.esegui(attese[:2], *dati, "2", modelli=(None,None), destinazione=path/"2")
            (path/"2"/"0002.json.tmp").write_text("{")
            pref = Z.archivio(path/"2", 5, parziale=True)
            rr = Z.esegui(attese, *dati, "3", modelli=(None,None), destinazione=path/"3", salvati=pref)
            self.assertEqual(chiamate, [3072, 64, 128, 3072])
            self.assertEqual([x["job"] for x in rr], ["2","2","3","3","3"])
            self.assertEqual([bool(x["riuso"]) for x in rr], [False,False,True,True,False])
            self.assertIn("(2, 0)", rr[-1]["ingresso"]["prompt"])
            salvati = Z.archivio(path/"3", 5)
            self.assertEqual(rr, Z.esegui(attese, *dati, "3", salvati=salvati))
            a, x = attese[3], rr[3]["ingresso"]
            self.assertIsNone(Z.riuso(a, dict(x, ids=[1]), originale))
            self.assertIsNone(Z.riuso(a, dict(x, prompt=x["prompt"]+" "), originale))
            for variazione in (dict(limite=100), dict(modello="V"), dict(id="altro"), dict(pannello="mm")):
                with self.assertRaises(ValueError):
                    Z.riuso(dict(a, **variazione), x, originale)
            with self.assertRaises(ValueError):
                Z.riuso(a, x, dict(originale, riuso={"job":"0"}))
            with self.assertRaises(ValueError):
                Z.riuso(a, dict(x, decoder_sha="altro"), originale)
            salvati[0]["checkpoint"] = {"braccio":"VT"}
            with self.assertRaisesRegex(ValueError, "rilettura"):
                Z.esegui(attese, *dati, "3", salvati=salvati)
            print("Ripresa di due record, due rinvii diretti, solver su ordinata zero", chiamate)


    def test_bootstrap(self):
        from limite_vl.prevenzione_analisi import bootstrap
        dati = {v: {(t,j): (int(v=="VT" and t=="pendenza"),1) for t in ("pendenza","apertura")
                  for j in range(3)} for v in F.A.VARIANTI}
        b = bootstrap(dati)
        self.assertEqual(b["contrasti"][0]["ic95_pp"], [50,50])
        self.assertEqual(b["contrasti"][0]["stima_pp"], 50)
        nullo = bootstrap({v: dict.fromkeys(d, (0,0)) for v,d in dati.items()})
        self.assertEqual(b["indici"], nullo["indici"])
        for c in nullo["contrasti"]:
            self.assertEqual((c["ic95_pp"], c["stima_pp"], c["indefinite"]), ([None,None],None,10000))
        parziale = bootstrap({v:{k: (int(v=="VT"),1) if k==("pendenza",1) else (0,0) for k in d}
                               for v,d in dati.items()})["contrasti"][0]
        self.assertTrue(0 < parziale["indefinite"] < 10000)
        self.assertEqual(parziale["ic95_pp"], [100,100])
        print("Differenza nota, riferimento nullo e parziale", b["contrasti"][0], nullo["contrasti"][0], parziale)
        dati["V"].pop(("pendenza", 0))
        with self.assertRaises(ValueError):
            bootstrap(dati)

    def test_passaggi(self):
        from limite_vl.prevenzione_diagnosi import analizza
        from limite_vl.recupero_c3 import risposte
        i = F.A.G.Istanza((4,0),(2,-4),(-5,0),(-3,-4), nome_parabola="g", lettere=("W","L","R","H"))
        t = risposte(i, "prodotto")["C"]
        k = dict(fatti=t.splitlines()[0], operazione="prodotto", gold="6")
        def valuta(testo):
            return analizza(testo, k, dict(valore="6"))
        errato = valuta(t.replace("discriminant 76","discriminant 88"))
        self.assertEqual((errato["delta_atteso"], errato["delta_scritto"], errato["viete"]), ("76","88","esatto"))
        self.assertFalse(errato["delta_coerente"])
        doppio = t.replace("(-1)x^2 + (10)x + (-6)", "2x^2-20x+12").replace("76 >","304 >")
        self.assertEqual(valuta(doppio)["discriminante"], "esatto")
        self.assertEqual(valuta(doppio)["polinomio"], "esatto")
        self.assertEqual(valuta(t.replace("76 >", "test >"))["discriminante"], "non interpretabile")
        self.assertEqual(valuta("")["fatti"], "assente")


if __name__ == "__main__":
    unittest.main()
