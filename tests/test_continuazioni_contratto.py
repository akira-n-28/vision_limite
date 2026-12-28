from copy import deepcopy
import unittest

from PIL import Image
from test_matrice_valutazione import proc,Tokenizer
from limite_vl import continuazioni as K
import continuazioni_contratto as T
import continuazioni_dati as B


class Tok(Tokenizer):
    def decode(self,ids,**kw):
        spec = {151665:"<think>",151666:"</think>",151643:K.STOP}
        return "".join(spec.get(i,chr(i)) for i in ids)


def esempi(mem):
    p = proc(mem)
    p.tokenizer = Tok()
    im = Image.new("RGB",(96,64),"black")
    a = B.record("x","spazio","spazio/lato","Where?","left","png")
    b = B.record("y","testo","testo/sistema","Find x.",B.box(5),derivazione="x + 1 = 6.")
    return [(K.verifica(p,r,i)[0],K.prepara(p,r,i,True)) for r,i in [(a,im),(b,None)]]


class Contratto(unittest.TestCase):
    def test_prefill_eos(self):
        for mem in (False,True):
            for j,(e,p) in enumerate(esempi(mem)):
                target = e.input_ids[len(p):].tolist()
                for ind in (len(p),-1):
                    err = deepcopy(e)
                    err.labels[ind] = -100
                    with self.assertRaises(ValueError):
                        K.controlla(err,p,target,bool(j))
                err = deepcopy(e)
                err.labels[-2] = err.input_ids[-2] = K.pr.EOS_ID
                with self.assertRaises(ValueError):
                    K.controlla(err,p,err.labels[len(p):].tolist(),bool(j))

    def test_banca_e_micro(self):
        (v,_),(t,_) = esempi(True)
        es = [v,t]
        for ordine in ([t],[v,t],[t,v]):
            T.collate(ordine)
        batch = T.PackedCollator(max(map(len,es)))([[e] for e in es])
        batch["memory_layout"][1] = batch["memory_layout"][0]
        with self.assertRaisesRegex(ValueError,"banca"):
            K.controlla_lotto(batch,es)
        rows = [dict(patch=len(e.patches),utili=T.collate([e]),id=str(j))
                for j,e in enumerate([v]*6+[t]*2)]
        with self.assertRaisesRegex(ValueError,"solo testo"):
            K.visione_utile([[0,1],[6,7]],rows)
        self.assertFalse(any(g["solo_testo"] for g in T.partizione([v]*6+[t]*2,rows,2,True)))

    def test_ordine_target(self):
        a,b = [dict(id=i,target="x",utili=1) for i in range(2)]
        for err in ([b,a],[a,dict(b,target="y")]):
            with self.assertRaisesRegex(ValueError,"ordine"):
                K.confronta([a,b],err)

    def test_formato(self):
        r = dict(reasoning_content="math",risposta=B.box(2))
        s = "<think>math</think>"
        self.assertFalse(K.voto(s+B.box(3)+K.STOP,r)["corretto"])
        for t in (s+"</think>"+B.box(2),s+B.box(3)+B.box(2),"<think>"+B.box(2)+"</think>?",s):
            with self.assertRaises(ValueError):
                K.voto(t+K.STOP,r)
