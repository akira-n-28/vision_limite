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
import diagnosi_nt as N
import diagnosi_c3 as J
import diagnosi_rami as B
import diagnosi_esiti as Z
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


class PianoRami(unittest.TestCase):
    def test_scambio(self):
        a = D.G.Istanza((1, -4), (4, 5), (0, -1), (2, 3))
        u = dict(testo=D.G.domanda(a, "somma"), prompt=dict(png="a"))
        v = dict(testo=f"What is the y-coordinate of point {a.lettera('retta_2')}?", prompt=dict(png="a"))
        B.verifica_membro(u, v, "a", a, "pendenza", "retta_2", "3")
        for err in (dict(v, prompt=dict(png="b")), u):
            with self.assertRaisesRegex(ValueError, "abbinamento"):
                B.verifica_membro(u, err, "a", a, "pendenza", "retta_2", "3")

    def test_alterato(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "dati"
            f.write_bytes(b"{}")
            sha = P.sha256_file(f)
            self.assertEqual(run.verificati(f, sha), b"{}")
            f.write_bytes(b"{} ")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                run.verificati(f, sha)

    def test_blocchi(self):
        coppie = [dict(figura=[f"f{j}-0", f"f{j}-1"], ordinata=[f"o{j}-0", f"o{j}-1"]) for j in range(64)]
        nt = [dict(id=str(j), lunga=j < 4) for j in range(32)]
        blocchi, rows = B.elenco(coppie, nt)
        self.assertEqual(len(blocchi), 17)
        self.assertEqual(len(rows), 5376)
        for m in "RC":
            for gruppo in (B.ASSETTI, B.ASSETTI[1:], B.ASSETTI[1:3]):
                for i in range(len(gruppo)):
                    self.assertCountEqual([B.ordine(j, m, gruppo)[i] for j in range(2*len(gruppo))], gruppo*2)
            for pair in coppie:
                self.assertEqual(len({r["blocco"] for r in rows if r["modello"] == m and r["blocco"]
                                      and r["id"] in pair["figura"]+pair["ordinata"]}), 1)
        for mali in (rows[:-1], rows+rows[:1], [r for r in rows if r["id"] != "1"], rows[:1]+rows[:-1]):
            with self.assertRaisesRegex(ValueError, "copertura"):
                B.copertura(rows, mali)


class VerificaRami(unittest.TestCase):
    def test_effetti(self):
        nomi = B.CONTRASTI["interazione"]
        dati = {k: dict(zip("abc", seq)) for k, seq in zip(nomi, ([1, 0, 0], [1, 1, 1], [0, 1, 0], [0, 1, 0]))}
        r = Z.appaiati(dati, nomi)
        self.assertEqual(r["differenze"], dict(a=0, b=-1, c=-1))
        self.assertAlmostEqual(r["punti"], -200/3)
        r = Z.appaiati(dati, [B.P8, B.COMPLETO])
        self.assertEqual((r["guadagni"], r["perdite"]), (2, 0))
        del dati[B.P8]["b"]
        with self.assertRaisesRegex(ValueError, "incompleto"):
            Z.appaiati(dati, nomi)

    def test_sonda_non_finale(self):
        k = dict(condizione=D.V.NT, gold="2")
        g = dict(arresto="limite", token_generati=8, testo="f(3) = 2", eos=False, token_ids=[1]*8, tempo_s=1.)
        with self.assertRaisesRegex(ValueError, "incompleta"):
            Z.riepilogo(k, g)
        v = Z.riepilogo(k, dict(g, token_generati=3072, token_ids=[1]*3072))
        self.assertTrue(v["ok"] and v["limite"])
        self.assertEqual(v["forma"], "da esaminare")

    def test_audit(self):
        a = dict(principale=True, ramo8=True, ramo16=False, delimitatori=True, rms0=True, rms1=True,
                 patch=4, value_zero=4)
        i = dict(prompt=dict(prompt_ids=[N.PAD]*4))
        r = dict(assetto=B.P8, griglia=[[4, 4]], audit=a)
        Z.verifica_audit(r, i)
        with self.assertRaisesRegex(ValueError, "rami"):
            Z.verifica_audit(dict(r, assetto=B.P16), i)

    def test_launcher(self):
        import subprocess
        launcher = (R.ROOT / "slurm/recupero_c3.sbatch").read_text()
        body = launcher[launcher.index("op=$1"):launcher.index("export SEED=")]
        script = 'set -eu; OUTPUT_ROOT=out; SLURM_JOB_ID=42; '+body+'echo "$modo" "${args[@]}"'
        def prova(op, *args):
            return subprocess.run(["bash", "-c", script, "fixture", "rami-"+op, "sha", *args],
                                  capture_output=True, text=True)
        for op, args in [("piano", []), ("gpu", ["1", "collaudo"]), ("gpu", ["1", "grafici-C-0"]),
                         ("gpu", ["1", "nt-R-3"]), ("verifica", list(map(str, range(1, 19))))]:
            r = prova(op, *args)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(r.stdout.split(), ["gpu" if op=="gpu" else "cpu", "scripts/diagnosi_c3.py",
                                                "rami-"+op, "out/recupero-c3/42", *args])
        for op, args in [("piano", ["1"]), ("gpu", ["x", "collaudo"]), ("gpu", ["1", "nt-A-0"]),
                         ("gpu", ["1", "grafici-R-4"]), ("verifica", ["1"])]:
            self.assertEqual(prova(op, *args).returncode, 2)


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

    def test_alternativa_segno(self):
        a = D.G.Istanza((1, -4), (4, 5), (0, -1), (2, 3))
        b = D.G.controfattuale(a, "pendenza", -2)
        def tokens(i):
            prima, dopo = D.V.parziali(i, "retta_2").split("?")
            pezzi = [prima[:-1], " -" if i.B[1] < 0 else " ", str(abs(i.B[1])), dopo]
            return dict(ids=[5, 481 if i.B[1] < 0 else 220, abs(i.B[1]), 6],
                        segmenti=["premesse"]*4, pezzi=pezzi)
        for x, y in ((a, b), (b, a)):
            r = D.alternativa(x, y, "pendenza", tokens(x), tokens(y))
            self.assertTrue(r["allineata"])
            self.assertEqual(r["indice"], 1)
            self.assertEqual(r["token"], [tokens(x)["ids"][1], tokens(y)["ids"][1]])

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


class Copertura(unittest.TestCase):
    def test_piano_indipendente(self):
        piano = dict(nt=[dict(id=x, celle=D.CELLE) for x in ("a", "b")], testo="nt-R")
        for m in "RC":
            rows = [dict(id=x, modello=m, cella=c) for x in ("a", "b") for c in D.CELLE]
            if m == "R":
                rows.extend(dict(id=x, modello="Violetto", cella="T") for x in ("a", "b"))
            J.copertura(piano, "nt-"+m, rows)
            for err in (rows[8:], rows+rows[:1], rows[:1]+rows[:-1], list(reversed(rows))):
                with self.assertRaisesRegex(ValueError, "copertura"):
                    J.copertura(piano, "nt-"+m, err)

    def test_contrasti(self):
        piano = dict(nt=[dict(id="x", tipo="somma")], bit=["P", "R", "D"])
        dati = {("x", m, c): dict(breve=c[0]=="1", libera=dict(token_ids=[1], decisioni=[], arresto="sonda"),
                                 riferimento=dict(segmenti=dict(totale=dict(media=int(c, 2)))))
                for m in "RC" for c in D.CELLE}
        effetti = J.contrasti(dati, piano)
        self.assertEqual(len(effetti), 24)
        self.assertEqual({e["delta_nll"] for e in effetti if e["componente"] == "P"}, {-4})
        dati["x", "R", "000"]["libera"]["token_ids"].append(2)
        with self.assertRaisesRegex(ValueError, "000"):
            J.contrasti(dati, piano)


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
        J.verifica_generazione(g, self.tok, 5, 5, [])
        J.verifica_generazione(h, self.tok, 8, 3, [69, 2, 3])
        self.assertEqual(len(g["cache"]), len(g["decisioni"]))
        self.assertEqual(h["token_prompt"], g["token_prompt"]+3)
        self.assertLessEqual(len(h["token_ids"]), 5)
        t = dict(ids=[69, 2, 3, D.EOS], segmenti=["primo", "premesse", "premesse", "eos"])
        y = A.condizionata(self.model, self.batch, t, verifica=True,
                           coppia=dict(indice=2, allineata=True, token=[3, 10]))
        self.assertLess(y["ce_scarto"], 1e-5)
        self.assertEqual(y["segmenti"]["totale"]["n"], 4)
        print("Fixture C3, scarti cache e prefisso", g["cache"], y["troncato"])

    @torch.no_grad()
    def test_rami(self):
        import fixture_vl as F
        from contextlib import ExitStack
        m, batch = self.model, self.batch
        prima = D.tech.impronta_adapter(m)
        pad = batch["input_ids"] == N.PAD
        attivi = {B.P8: {0}, B.P16: {1}, B.COMPLETO: {0, 1}, B.SOLO: set(),
                  B.RAMI: {0, 1}, B.NULLO: set()}
        with F.perturbato(m, (8, 16)), ExitStack() as stack:
            # Osservatori estranei alla diagnostica, installati prima e dopo l'intervento.
            residui, pre, post = {}, {}, {}
            def salva(d, j):
                def hook(mod, args, out):
                    d[j] = (out if d is residui else out[0]).clone()
                return hook
            for b, j in m.aux:
                stack.enter_context(m.aux_projectors[str(b)].register_forward_hook(salva(residui, j)))
                stack.enter_context(m.language_model.model.layers[j].register_forward_hook(salva(pre, j), prepend=True))
                stack.enter_context(m.language_model.model.layers[j].register_forward_hook(salva(post, j)))
            def hooks():
                return [(tuple(mod._forward_hooks), tuple(mod._forward_pre_hooks)) for mod in m.modules()]
            ref = N.prefill(m, batch)
            iniziali = hooks()
            for c, on in attivi.items():
                with N.intervento(m, c, passate=2):
                    z = N.prefill(m, batch)
                    self.assertTrue(torch.equal(z, N.prefill(m, batch)))
                self.assertEqual(hooks(), iniziali)
                self.assertFalse(torch.equal(residui[0], residui[1]))
                for j in (0, 1):
                    self.assertTrue(residui[j].count_nonzero())
                    atteso = pre[j].clone()
                    if j in on:
                        atteso[pad] = F.modeling.reinjection_sum(pre[j][pad], residui[j], "rms")
                    self.assertTrue(torch.equal(atteso, post[j]))
                    self.assertEqual(torch.equal(post[j], pre[j]), j not in on)
                self.assertTrue(torch.equal(ref, N.prefill(m, batch)))
            def scambia(mod, args, output):
                m._armed[0], m._armed[1] = m._armed[1], m._armed[0]
            with self.assertRaisesRegex(ValueError, "residuo scambiato"):
                with N.intervento(m, B.P8), m.language_model.get_input_embeddings().register_forward_hook(scambia):
                    N.prefill(m, batch)
            self.assertEqual(hooks(), iniziali)
            self.assertTrue(torch.equal(ref, N.prefill(m, batch)))
        self.assertEqual(prima, D.tech.impronta_adapter(m))

    @torch.no_grad()
    def test_percorsi_nuovi(self):
        with patch.object(torch.cuda, "synchronize"):
            for c in B.ASSETTI:
                for q, t in (("figura", None), ("locale", dict(storia=[1, 2], token=[7, 8], membro=0)),
                             ("nll", dict(ids=[1, 2], segmenti=["We", "2-16"]))):
                    a, b = [B.misura_singola(self.model, self.batch, self.tok, c, q, 10, t) for _ in range(2)]
                    if q == "figura":
                        self.assertEqual(a["valore"]["token_ids"], b["valore"]["token_ids"])
                        J.verifica_generazione(a["valore"], self.tok, 10, 8, [])
                    else:
                        self.assertEqual(a, b)
                    if c == B.NULLO and q != "nll":
                        for r in (a, b):
                            r.update(assetto=c, compito=q, modello="C")
                        B.negativo(a, b)
                        b["valore"].update(token_ids=[-1], vocabolario="alterato")
                        with self.assertRaisesRegex(ValueError, "001"):
                            B.negativo(a, b)

    @torch.no_grad()
    def test_interventi(self):
        import fixture_vl as F
        model, batch = self.model, self.batch
        prima = D.tech.impronta_adapter(model)
        ref, spento, audit = N.collaudo(model, batch)
        self.assertEqual(audit, dict(patch=4, value_zero=4, rms0=True, rms1=True))
        self.assertFalse(torch.equal(ref, spento))
        with F.perturbato(model, (8, 16)):
            partenze = {}
            for cella in D.CELLE:
                verifica = cella in ("000", "111")
                with N.intervento(model, cella, passate=2 if verifica else 1), patch.object(torch.cuda, "synchronize"):
                    g = A.osserva(model, batch, self.tok, 2, 2, verifica=verifica)
                self.assertEqual("cache" in g, verifica)
                self.assertTrue(g["decisioni"])
                with N.intervento(model, cella):
                    partenze[cella] = N.prefill(model, batch)
            self.assertTrue(torch.equal(partenze["000"], spento))
            self.assertFalse(torch.equal(partenze["111"], partenze["101"]))
            self.assertTrue(torch.equal(partenze["111"], N.prefill(model, batch)))
        self.assertEqual(prima, D.tech.impronta_adapter(model))
        self.assertTrue(torch.equal(ref, N.prefill(model, batch)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
