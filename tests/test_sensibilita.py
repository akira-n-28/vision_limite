"""Solo fixture in memoria, nessun addestramento o modello modificato."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import sensibilita_piano as D
from sensibilita_piano import S


class Cifre:
    def __call__(self, x, **kw):
        return dict(input_ids=list(map(ord,x)))

    def decode(self, ids, **kw):
        return "".join(map(chr,ids))


def esempio(testo):
    return dict(ids=list(map(ord,testo)), testo=testo, maschera=1, posizioni=1, tensori={})


class Piano(unittest.TestCase):
    def test_prefisso_negativo_con_cifra(self):
        xx = list(map(esempio, ["x=-2?", "x=-4?"]))
        s = S.contrasto(Cifre(), xx, "algebra", ["-12","-14"])
        self.assertEqual((s["cifre"], s["prefisso"], s["posizione"]), (1, r"\boxed{-1", 3))
        self.assertEqual(s["token"], [50,52])
        t = S.contrasto(Cifre(), xx, "lettura", ["-2","-4"])
        self.assertEqual(t["prefisso"], "-")
        self.assertFalse(S.contrasto(Cifre(), [xx[0],esempio("x=-42?")], "lettura", ["-2","-4"])["allineata"])

    def test_copertura(self):
        vis = {f"{t}-{j:02}":dict(png=["a","b"], dimensioni=[544,544]) for t in S.INDICI for j in S.INDICI[t]}
        rows = S.matrice(vis)
        for err in (rows[1:], rows[1:]+[rows[-1]], [dict(rows[0], limite=3072)]+rows[1:]):
            with self.assertRaisesRegex(ValueError, "copertura"):
                S.copertura(err)

    def test_rinvio(self):
        r = dict(blocco="I", assetto="completo", nome="pendenza-13", membro="A", compito="algebra",
                 contesto="512", limite=8, ingresso="x", immagine="x", ordine=3, riuso=None)
        x = dict(ids=[1], png="a", tensori="x")
        args = [r,x,dict(pesi="I"),dict(eos=9),dict(storia=[])]
        r.update(identita=S.identita(*args))
        a = dict(r, contesto="nativo")
        self.assertEqual(S.rinvio(a,r),3)
        for j,k,v in [(0,"limite",9),(0,"assetto","001"),(1,"png","b"),(1,"tensori","y"),
                      (2,"pesi","V"),(3,"eos",10),(4,"storia",[4])]:
            dati = args.copy()
            dati[j] = dict(dati[j], **{k:v})
            with self.assertRaisesRegex(ValueError, "riuso"):
                S.rinvio(dict(a,identita=S.identita(*dati)), r)


class Misure(unittest.TestCase):
    def test_shift_cache_contaminazione(self):
        import torch
        from types import SimpleNamespace
        import sensibilita_misure as M
        b = dict(input_ids=torch.tensor([[3,4]]), attention_mask=torch.tensor([[1,1]]))
        M.limite_libero(b,b["input_ids"],None)
        for err,ids,cache in (("contaminato",torch.tensor([[3,4,5]]),None),
                              ("residua",b["input_ids"],SimpleNamespace(get_seq_length=lambda:1))):
            with self.assertRaisesRegex(ValueError,err):
                M.limite_libero(b,ids,cache)
        with self.assertRaisesRegex(ValueError,"shift"):
            M.stato(None,b,False,[5],3)
        lm = SimpleNamespace(model=lambda **kw:SimpleNamespace(last_hidden_state=kw["input_ids"][:,:,None]),
                             _softcapped_logits=lambda h:h*2)
        self.assertEqual(M.stato(lm,b,False,[5],2).item(),10)

    def test_libera_e_sonda(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import torch
        import sensibilita_c3 as R
        M = R.M
        z = torch.zeros(M.EOS+10)
        z[42] = z[43] = 4
        z[M.EOS] = 9
        b = dict(input_ids=torch.tensor([[3,4]]), attention_mask=torch.tensor([[1,1]]))
        g = dict(testo="",eos=True,token_ids=[M.EOS],arresto="eos",token_generati=0,token_prompt=2,
                 passi=1,argmax=M.EOS,prompt_ids=[3,4],tempo_s=1,ttft_s=1,picco_byte=1,riservata_byte=2,
                 prodotti={},p_eos=M.decisione(z)["eos"]["p"],rango_eos=1)

        class Emissione(torch.nn.Module):
            def forward(self,input_ids):
                return SimpleNamespace(logits=z[None,None])

        def chiamata(model,lm,proc,batch,vis,limite):
            self.assertIsNone(model)
            self.assertFalse(vis)
            self.assertEqual(limite,8)
            self.assertIs(batch,b)
            lm(input_ids=batch["input_ids"])
            return g

        lm = Emissione().eval()
        with torch.no_grad(), patch.object(M.G,"genera_una",chiamata):
            r,zz = M.libera(lm,None,b,"testo",False,8,True)
        self.assertFalse(lm._forward_hooks or lm._forward_pre_hooks)
        self.assertTrue(torch.equal(zz[0],z))
        t = dict(allineata=True,token=[42,43],storia=[],shift=1)
        s = r["sonda"] = dict(M.preferenza(z,t["token"],True),storia=[],shift=1,prodotti={},audit={})
        self.assertTrue(s["pareggio"])
        self.assertEqual(s["ranghi"],[2,2])
        x = dict(ids=[3,4])
        a = dict(limite=8,assetto="testo",blocco="rif")
        M.valida(r,a,x,t,Cifre())
        for err in (dict(margine=1),dict(logp=[0,0]),dict(shift=2)):
            with self.assertRaisesRegex(ValueError,"sonda"):
                M.valida(dict(r,sonda=dict(s,**err)),a,x,t,Cifre())
        with self.assertRaisesRegex(ValueError,"arresto"):
            M.valida(dict(r,g=dict(g,token_ids=[M.EOS,42])),a,x,t,Cifre())


class Analisi(unittest.TestCase):
    def test_segni(self):
        from limite_vl import sensibilita_analisi as L
        for z,atteso in [((2,2,-1,-1),(3,0)), ((2,-1,2,-1),(0,3)), ((-2,-2,1,1),(-3,0))]:
            x = L.quadrato(*z)
            self.assertEqual((x["testo"],x["figura"]),atteso)
        self.assertTrue(L.effetti(0,-1)["pari"])
        e = L.effetti(4,1)
        self.assertEqual(e["delta"],3)
        self.assertFalse(e["inversione"])

    def test_vuoti_troncati(self):
        from limite_vl import sensibilita_analisi as L

        def prova(ids,eos,testo=""):
            g = dict(token_ids=ids,eos=eos,passi=len(ids),testo=testo)
            a = L.breve(g)
            return a,L.libere(a,a)

        a,r = prova([151643],True)
        self.assertTrue(r["due_vuoti"] and a["immediato"])
        self.assertFalse(r["stesso_numero"])
        a,r = prova([1]*8,False,"4")
        self.assertTrue(r["incompleti_uguali"] and a["valore"] is None)
        self.assertFalse(r["terminate_uguali"])
        a,r = prova([1,2,3,4,151643],True,"-4")
        self.assertTrue(a["contenuto4"] and not a["entro4"] and r["stesso_numero"])
