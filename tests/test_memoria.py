"""Controlli FP32 su CPU. Vincoli fissati prima del confronto cache.

Stesso percorso: esatto. FP32 vs formula FP64: 1e-5 + 1e-4 relativo.
Cache vs pieno: max assoluto logit nativo <= 1e-4 (48 residui FP32,
riduzioni SDPA diverse), incremento massimo 1e-4. Nessuna deroga sui bypass.
"""
from contextlib import ExitStack
from dataclasses import replace
import json
import tempfile
import unittest

import numpy as np
import torch

import fixture_vl as f
from limite_vl import memoria as M, modeling as V
from limite_vl.collator import PackedCollator
from limite_vl.generation import left_pad, generate_batch


def esempio(n=9, seed=3, w=96):
    p = f.esempio(64,w,seed,[77],[1])
    ids = np.arange(10,10+n,dtype=np.int32)
    return replace(p,input_ids=ids,labels=np.full_like(ids,-100),memory_start=3)


def memoria(scala=None):
    m = f.modello(vision_aux=[],aux_reinjection="diretta",vision_token_rows=False,
                     scala_lettori=scala, memoria=list(M.SITI)).eval()
    # MUDD in eval costruisce costanti BF16. Sulla fixture FP32 si usa il
    # percorso nativo senza costanti, identico per controllo e candidato.
    m.language_model.train()
    return m


class Formula(unittest.TestCase):
    def test_fp64_grad_scala_gruppi_padding(self):
        for mode in ("originale", "rms"):
            for alpha in (-.43, .32):
                with self.subTest(mode=mode, alpha=alpha), ExitStack() as stack:
                    self.riferimento(mode, alpha, stack)

    def riferimento(self, mode, alpha, stack):
        torch.manual_seed(123)
        torch.backends.cuda.matmul.allow_tf32 = False
        r = M.Reader(40,V.ProjectorLinear)
        model = type("Copia", (), {"readers":{str(i):M.Reader(40,V.ProjectorLinear) for i in M.SITI}})()
        model.readers["3"] = r
        stack.enter_context(M.calibrazione(model, mode))
        r.alpha.data.fill_(alpha)
        h,z = [torch.randn(2,n,40,requires_grad=True) for n in (5,4)]
        with torch.no_grad():
            h.mul_(torch.tensor([.5,.25,1.,2.,4.])[None,:,None])
        mask = torch.tensor([[[0,0,0,0],[1,0,0,0],[1,1,1,0],[0,1,1,0],[1,0,1,0]]]*2).bool()
        y = r(h,r.project(z),mask)
        def norm(t):
            return t/(t.square().mean(-1,keepdim=True)+.000001).sqrt()
        def proj(x,layer):
            return (norm(x.double())@layer.weight.double().T).reshape(2,x.size(1),-1,4).transpose(1,2)
        q = norm(proj(h,r.q))
        k = norm(proj(z,r.k)).repeat_interleave(5,1)
        v = proj(z,r.v).repeat_interleave(5,1)
        logits = q@k.transpose(-1,-2)/2
        w = logits.masked_fill(~mask[:,None],-1e30).softmax(-1)*mask[:,None]
        branch = (w@v).transpose(1,2).flatten(2)@r.o.weight.double().T
        scale = (h.double().norm(dim=-1,keepdim=True)/40**.5 if mode=="rms" else torch.ones(()))
        ref = h.double()+scale.detach()*r.alpha.double().tanh()*branch
        params = (h,z,*r.parameters())
        g = torch.randn_like(y)
        got = torch.autograd.grad(y,params,g,retain_graph=True)
        gt = torch.autograd.grad(ref,params,g.double(),retain_graph=True)
        if mode=="rms":
            wrong = h.double()+scale*r.alpha.double().tanh()*branch
            self.assertGreater(float((torch.autograd.grad(wrong,h,g.double())[0]-gt[0]).abs().max()),1e-3)
        print("FP64 max forward",float((ref-y).detach().abs().max()),"grad",
              max(float((a-b).abs().max()) for a,b in zip(got,gt)))
        for a,b in zip((y,*got),(ref,*gt)):
            torch.testing.assert_close(a.double(),b.double(),atol=1e-5,rtol=1e-4)
        self.assertTrue(torch.equal(y[:,0],h[:,0]))
        self.assertFalse(got[1][:,-1].count_nonzero())
        other = z.detach().clone()
        other[:,-1].add_(100)
        self.assertTrue(torch.equal(y,r(h,r.project(other),mask)))
        for t in torch.autograd.grad(y[:,1].sum(),(r.q.weight,r.k.weight)):
            self.assertLess(float(t.abs().max()),1e-6)
        r.alpha.data.zero_()
        identity = r(h,r.project(z),mask)
        self.assertTrue(torch.equal(identity,h))
        identity.backward(g)
        torch.testing.assert_close(r.alpha.grad.double(),(branch*g*scale.detach()).sum(),atol=1e-5,rtol=1e-4)
        self.assertTrue(all(not t.grad.count_nonzero() for t in [z,r.q.weight,r.k.weight,r.v.weight,r.o.weight]))


    def test_confine_fusione(self):
        class Tokenizer:
            def apply_chat_template(self,history,**kw):
                return "".join(m["role"]+" "+m["content"] for m in history)

            def __call__(self,text,**kw):
                # "user Q" ha un unico token per spazio + prima lettera.
                end = text.index("user ")+4
                return dict(input_ids=[5,6,7],offset_mapping=[(0,end),(end,end+2),(end+2,len(text))])
        p = object.__new__(f.processing.LimiteVLProcessor)
        p.memory,p.special_tokens,p.tokenizer = True,[],Tokenizer()
        user = dict(role="user",content=[dict(type="image"),dict(type="text",text="Question")])
        e = esempio()
        x = p.encode([dict(role="system",content="history"),user],[(e.patches[0],e.grids[0])],
                     add_generation_prompt=True)
        self.assertEqual((x.memory_start,x.input_ids.tolist()),(1,[5,6,7]))
        with self.assertRaises(ValueError):
            p.render([user,user])

    @torch.no_grad()
    def test_c3_diretto(self):
        b = left_pad([f.esempio(64,96,7,[22],[])])
        c = f.modello()
        try:
            a = c(**b).hidden_states
        finally:
            c.remove_hooks()
        d = f.modello(vision_aux=[],aux_reinjection="diretta")
        try:
            self.assertTrue(torch.equal(a,d(**b).hidden_states))
        finally:
            d.remove_hooks()


class Integrazione(unittest.TestCase):
    def setUp(self):
        self.m = memoria()
        self.addCleanup(self.m.remove_hooks)
        self.m.set_trainable("f1")
        self.a,self.b = esempio(),esempio(12,6,64)
        self.batch = left_pad([self.a,self.b])

    def apri(self,alpha=.5):
        for r in self.m.readers.values():
            r.alpha.data.fill_(alpha)

    @torch.no_grad()
    def test_identita_uso_isolamento_genera(self):
        m = self.m
        ids = self.batch["input_ids"]
        plain = dict(input_ids=ids,attention_mask=self.batch["attention_mask"])
        base = m.language_model.model(**plain,use_cache=False).last_hidden_state
        self.assertTrue(torch.equal(base,m(**self.batch).hidden_states))
        alt = left_pad([esempio(seed=87),self.b])
        for r in m.readers.values():
            self.apri(0)
            r.alpha.fill_(.7)
            h,k = [m(**x).hidden_states for x in (self.batch,alt)]
            self.assertTrue(torch.equal(h[1],k[1]) and torch.equal(h[0,:6],k[0,:6]))
            self.assertFalse(torch.equal(h[0,6:],k[0,6:]))
        self.apri()
        forced = torch.tensor([[f.IMAGE_PAD_ID,f.VISION_START_ID,f.VISION_END_ID]])
        self.assertTrue(torch.equal(m(input_ids=forced).hidden_states,
                                    m.language_model.model(input_ids=forced,use_cache=False).last_hidden_state))
        ref = m(**alt).hidden_states
        def fail(*args):
            raise RuntimeError("interruzione")
        with m.readers["15"].register_forward_hook(fail):
            with self.assertRaisesRegex(RuntimeError,"interruzione"):
                m(**self.batch)
        self.assertIsNone(m._bank)
        self.assertTrue(torch.equal(m(**alt).hidden_states,ref))
        self.assertTrue(torch.equal(m(**plain).hidden_states,base))
        calls = []
        with ExitStack() as st:
            for r in m.readers.values():
                for x in (r.k,r.v,r.q):
                    st.enter_context(x.register_forward_hook(lambda x,*_:calls.append(x)))
            generate_batch(m,type("Tok",(),{"decode":lambda *a,**k:""})(),[self.a,self.b],3,device="cpu")
        for r in m.readers.values():
            self.assertEqual([calls.count(x) for x in (r.k,r.v,r.q)],[1,1,3])
        self.assertIsNone(m._bank)
        other = f.modello()
        try:
            for model in (m,other):
                with self.assertRaisesRegex(RuntimeError,"altro modello"):
                    model(**plain)
        finally:
            other.remove_hooks()
        m.remove_hooks()
        with self.assertRaises(RuntimeError):
            m(**self.batch)
        self.assertTrue(torch.equal(base,m.language_model.model(**plain,use_cache=False).last_hidden_state))

    @torch.no_grad()
    def test_rms_isole_cache_bf16_sonde(self):
        import segnale_memoria as S
        import memoria_gpu as G
        m = self.m
        self.apri(-.43)
        p = m.readers["3"]
        h = (torch.randn(1,3,p.q.weight.size(1))*4).bfloat16()
        z = torch.randn(1,4,h.size(-1))
        mask = torch.tensor([[[0]*4,[1,1,0,0],[1]*4]]).bool()
        kv = p.project(z)
        with S.osserva(m, rec := {}):
            direct = p(h,kv,mask)
        raw = p.alpha.tanh()*rec["3"]["O"]
        self.assertTrue(torch.equal(direct,torch.where(mask.any(-1,True),(h.float()+raw).bfloat16(),h)))
        plain = dict(input_ids=self.batch["input_ids"], attention_mask=self.batch["attention_mask"])
        no_image = m(**plain).hidden_states
        base = m(**self.batch).hidden_states
        with self.assertRaises(RuntimeError), M.calibrazione(m,"rms"):
            with S.osserva(m, rec := {}), G.sonda(m, probe := {}):
                actual = p(h,kv,mask)
            scale = h.float().square().mean(-1,True).sqrt()
            self.assertTrue(torch.equal(actual,torch.where(mask.any(-1,True),
                            (h.float()+scale*raw).bfloat16(),h)))
            self.assertFalse(torch.equal(actual,direct))
            self.assertAlmostEqual(probe["3"]["rms_relativo"],
                float((raw*scale)[:,1:].norm()/h.float()[:,1:].norm()),places=6)
            self.assertFalse(torch.equal(m(**self.batch).hidden_states,base))
            self.assertTrue(torch.equal(m(**plain).hidden_states,no_image))
            with M.calibrazione(m,"originale"):
                self.assertTrue(torch.equal(m(**self.batch).hidden_states,base))
            self.assertTrue(all(M.scala_rms(r) for r in m.readers.values()))
            self.assertFalse(M.scala_rms(M.Reader(40,V.ProjectorLinear)))
            with S.osserva(m, trace := {}):
                generate_batch(m,type("Tok",(),{"decode":lambda *a,**k:""})(),[self.a],3,device="cpu")
            self.assertEqual(list(trace),list(m.readers))
            self.assertIsNone(m._bank)
            raise RuntimeError("uscita")
        self.assertTrue(torch.equal(m(**self.batch).hidden_states,base))
        self.assertFalse(any(M.scala_rms(r) for r in m.readers.values()))

    def test_grad_f2_solo_fixture_e_coda(self):
        m = self.m
        self.apri()
        b = PackedCollator(14)([[self.a],[self.b]])
        b.pop("labels")
        with self.assertRaises(ValueError):
            PackedCollator(30)([[self.a,self.b]])
        with self.assertRaises(ValueError):
            m(**dict(b,memory_layout=torch.zeros(2,3,dtype=torch.long)))
        with self.assertRaises(ValueError):
            m(**dict(b,spatial_shapes=torch.ones(2,2,dtype=torch.long)))
        v = next(m.vision.encoder.layers[0].parameters())
        d = next(m.language_model.model.layers[0].parameters())
        v.requires_grad_(True)
        d.requires_grad_(True)
        try:
            with m.readers["3"].register_forward_hook(lambda mod,a,o:self.assertFalse(a[2][0,9:].any())):
                m(**b).hidden_states[:,8,0].sum().backward()
            for name,p in m.named_parameters():
                if p.requires_grad:
                    self.assertTrue(p.grad is not None and p.grad.abs().max()>0,name)
        finally:
            m.zero_grad(set_to_none=True)
            m.set_trainable("f1")

    @torch.no_grad()
    def test_continuazione_visiva(self):
        m = self.m
        self.apri()
        b = left_pad([self.a])
        token = torch.tensor([[42]])

        def snapshot(past):
            bank = past._limite_bank
            lengths = [past.get_seq_length(i) for i in range(len(past.layers))]
            tensors = [bank.layout, bank.cells]
            for layer in past.layers:
                tensors.extend((layer.keys, layer.values))
            for kv in bank.kv.values():
                tensors.extend(kv)
            return lengths, [x.clone() for x in tensors]

        def disarmato():
            self.assertIsNone(m._bank)
            self.assertIsNone(m._visible)
            self.assertFalse(m._busy or m._pending_sites or m._armed)

        for training, kwargs in ((True, dict(use_cache=True)), (False, {}), (False, dict(use_cache=False))):
            with self.subTest(training=training, kwargs=kwargs):
                m.training = False  # il decoder ridotto rimane in FP32
                past, ref = [m(**b, use_cache=True).past_key_values for _ in range(2)]
                bank = past._limite_bank
                before = snapshot(past)
                m.training = training
                try:
                    with self.assertRaisesRegex(ValueError, "use_cache=True"):
                        m(input_ids=token, past_key_values=past, **kwargs)
                finally:
                    m.training = False
                disarmato()
                self.assertIs(bank, past._limite_bank)
                torch.testing.assert_close(snapshot(past), before, rtol=0, atol=0)
                for bad in (b, dict(input_ids=token, spatial_shapes=b["spatial_shapes"])):
                    with self.assertRaises(ValueError):
                        m(**bad, past_key_values=past, use_cache=True)
                    disarmato()
                got, expected = [m(input_ids=token, past_key_values=p, use_cache=True)
                                 for p in (past, ref)]
                self.assertTrue(torch.equal(got.hidden_states, expected.hidden_states))
                torch.testing.assert_close(snapshot(past), snapshot(ref), rtol=0, atol=0)
                disarmato()
                plain = m(input_ids=token, use_cache=True)
                self.assertFalse(hasattr(plain.past_key_values, "_limite_bank"))
                self.assertTrue(torch.equal(plain.hidden_states, m.language_model.model(
                    input_ids=token, use_cache=True).last_hidden_state))
        m.train()
        self.assertIsNone(m(**b).past_key_values)
        with self.assertRaises(ValueError):
            m(**b, use_cache=True)
        disarmato()

    @torch.no_grad()
    def test_cache_1025_et_2x2(self):
        m = self.m
        for items in ([self.a],[esempio(1025),self.b]):
            b = left_pad(items)
            ids,mask = b["input_ids"],b["attention_mask"]
            token = ids[:,-1:]+1
            full = dict(input_ids=torch.cat([ids,token],1),attention_mask=torch.cat([mask,mask[:,-1:]],1))
            pre = dict(input_ids=ids,attention_mask=mask)
            def step(with_image):
                args = b if with_image else pre
                past = m(**args,use_cache=True).past_key_values
                return m(input_ids=token,attention_mask=full["attention_mask"],past_key_values=past,
                         use_cache=True).hidden_states
            def compare(with_image):
                a = step(with_image)
                c = m(**(dict(b,**full) if with_image else full)).hidden_states[:,-1:]
                x,y = m.logits(a),m.logits(c)
                t = x.topk(2).values
                err = float((x-y).abs().max())
                print("cache",ids.shape,with_image,err,"margine",(-t.diff()).tolist(),
                      "top",x.argmax(-1).tolist(),y.argmax(-1).tolist())
                return err
            native = compare(False)
            self.assertLessEqual(native,1e-4,"controllo nativo inconcludente")
            self.apri()
            self.assertLessEqual(compare(True),native+1e-4)
        outputs = {}
        for history in (False,True):
            for current in (False,True):
                self.apri(.5 if history else 0)
                cache = m(**self.batch,use_cache=True)
                if current:
                    self.assertTrue(torch.equal(prior,cache.hidden_states))
                prior = cache.hidden_states
                self.apri(.5 if current else 0)
                outputs[history,current] = m(input_ids=torch.tensor([[41],[42]]),
                    attention_mask=torch.cat([self.batch["attention_mask"],torch.ones(2,1,dtype=torch.long)],1),
                    past_key_values=cache.past_key_values,use_cache=True).hidden_states
        for j in (0,1):
            self.assertFalse(torch.equal(outputs[0,j],outputs[1,j]))
            self.assertFalse(torch.equal(outputs[j,0],outputs[j,1]))

    @torch.no_grad()
    def test_scala_persistente_e_calibrazione(self):
        m = self.m
        zero = m(**self.batch).hidden_states
        self.apri()
        direct = m(**self.batch).hidden_states
        with M.calibrazione(m,"rms"):
            ref = m(**self.batch).hidden_states
        self.assertFalse(torch.equal(direct,ref))
        m.remove_hooks()
        new = memoria("rms")
        self.addCleanup(new.remove_hooks)
        self.assertTrue(torch.equal(zero,new(**self.batch).hidden_states))
        new.load_adapter_state(m.adapter_state_dict())
        with self.assertRaises(ValueError), M.calibrazione(new,"originale"):
            pass
        self.assertTrue(torch.equal(ref,new(**self.batch).hidden_states))
        with tempfile.TemporaryDirectory() as d:
            new.save_adapter(d)
            new.remove_hooks()
            loaded = memoria("rms")
            self.addCleanup(loaded.remove_hooks)
            prior = f.adapter_cpu(loaded)
            path = f.Path(d)/V.ADAPTER_CONFIG
            raw = path.read_text()
            cfg = json.loads(raw)
            self.assertEqual(cfg.pop("scala_lettori"),"rms")
            for bad in [cfg,*[dict(cfg,scala_lettori=x) for x in ("originale","",None,True,["rms"])]]:
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    loaded.load_adapter(d,check_block=False)
                self.assertTrue(f.stessi_tensori(prior,loaded.adapter_state_dict()))
            path.write_text(raw)
            loaded.load_adapter(d)
            self.assertTrue(torch.equal(ref,loaded(**self.batch).hidden_states))
            with M.calibrazione(m,"originale"):
                self.assertEqual([r.scala for r in loaded.readers.values()],["rms"]*4)
        with self.assertRaises(ValueError):
            f.modello(scala_lettori="rms")

    def test_rifiuta_corruzioni_prima_di_mutare(self):
        m = self.m
        prior = f.adapter_cpu(m)
        with tempfile.TemporaryDirectory() as d:
            m.save_adapter(d)
            p = f.Path(d)/V.ADAPTER_CONFIG
            p.write_text(p.read_text().replace("39","43"))
            with self.assertRaises(ValueError):
                m.load_adapter(d,check_block=False)
        for v in (torch.tensor(float("nan")),torch.zeros(1),torch.ones((),dtype=torch.float64)):
            with self.assertRaises(ValueError):
                m.load_adapter_state({**prior,"readers.3.alpha":v,"projector.fc1.bias":prior["projector.fc1.bias"]+1})
        self.assertTrue(f.stessi_tensori(prior,m.adapter_state_dict()))

def variante(nome):
    xy, gate = M.VARIANTI[nome]
    m = f.modello(vision_aux=[], aux_reinjection="diretta", vision_token_rows=False,
                  scala_lettori="rms", memoria=list(M.SITI), variante=nome,
                  coordinate_chiavi=xy, gate_dinamico=gate).eval()
    m.language_model.train()
    return m


class Innesti(unittest.TestCase):
    def test_formula_indipendente_assi_gate_e_gradienti(self):
        import math
        torch.manual_seed(34)
        r = M.Reader(40,V.ProjectorLinear,scala_lettori="rms",coordinate_chiavi=True,gate_dinamico=True)
        with torch.no_grad():
            r.alpha.fill_(-.35)
            r.w.normal_(std=.12)
            r.u.weight.normal_(std=.2)
        h,z = [torch.randn(2,n,40,requires_grad=True) for n in (4,6)]
        h.data[:,2].mul_(4)
        mask = torch.tensor([[[0]*6,[1]*6,[1]*4+[0]*2,[1]*6]]*2).bool()
        dims = [(2,3),(3,2)]
        xy = torch.stack([M.coordinate(*hw,h.device) for hw in dims])
        k,v = r.project(z,xy)
        y = r(h,(k,v),mask)

        def f1(j,n):
            x = (2*j+1)/n-1
            return [x,math.sin(math.pi*x),math.cos(math.pi*x),math.sin(2*math.pi*x),math.cos(2*math.pi*x)]
        coords = torch.tensor([[f1(j,b)+f1(i,a) for i in range(a) for j in range(b)]
                               for a,b in dims],dtype=torch.float64)
        torch.testing.assert_close(xy.double(),coords,atol=6e-7,rtol=0)
        def norm(t):
            return t/(t.square().mean(-1,True)+1e-6).sqrt()
        def heads(t):
            return t.reshape(2,t.size(1),-1,4).transpose(1,2)
        x = norm(z.double())
        q = norm(heads(norm(h.double())@r.q.weight.double().T))
        kk = norm(heads(x@r.k.weight.double().T+coords@r.u.weight.double().T))
        vv = heads(x@r.v.weight.double().T)
        scores = q@kk.repeat_interleave(5,1).transpose(2,3)/2
        prob = scores.masked_fill(~mask[:,None],-1e30).softmax(-1)*mask[:,None]
        branch = (prob@vv.repeat_interleave(5,1)).transpose(1,2).flatten(2)@r.o.weight.double().T
        delta = (h.double().norm(dim=-1,keepdim=True)/40**.5).detach()*r.alpha.double().tanh()*branch
        gate = 2/(1+torch.exp(-(norm(h.double())@r.w.double())[:,:,None]))
        ref = h.double()+delta*gate
        params = (h,z,*r.parameters())
        grad = torch.randn_like(y)
        got = torch.autograd.grad(y,params,grad)
        want = torch.autograd.grad(ref,params,grad.double())
        for a,b in zip((y,k,v,*got),(ref,kk,vv,*want),strict=True):
            torch.testing.assert_close(a.double(),b.double(),atol=1e-5,rtol=1e-4)
        self.assertTrue(all(g.norm()>0 for g in got))
        self.assertTrue(torch.equal(y[:,0],h[:,0]))
        self.assertGreater((y-r(h,r.project(z,xy.roll(5,-1)),mask)).abs().max().item(),.01)
        self.assertGreater((ref-(h.double()+delta)*gate).abs().max().item(),.01)

    @torch.no_grad()
    def test_rng_zero_identita_e_config(self):
        b = left_pad([esempio(),esempio(11,7,64)])
        for nome in M.VARIANTI:
            m = variante(nome)
            try:
                for r in m.readers.values():
                    r.alpha.fill_(.5)
                if nome == "M0":
                    ref,rng,st = m(**b).hidden_states,torch.get_rng_state(),f.adapter_cpu(m)
                self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                self.assertTrue(torch.equal(ref,m(**b).hidden_states))
                m.set_projector_matmul("bf16")
                self.assertTrue(all(r.u is None or r.u.matmul=="bf16" for r in m.readers.values()))
                for k,v in m.adapter_state_dict().items():
                    self.assertTrue(torch.equal(v,st[k]) if k in st else not v.count_nonzero())
                with tempfile.TemporaryDirectory() as d:
                    m.save_adapter(d)
                    m.load_adapter(d)
                    path = f.Path(d)/V.ADAPTER_CONFIG
                    path.write_text(json.dumps(dict(json.loads(path.read_text()),
                        variante="Mxyg-B" if nome=="Mxyg" else "Mxyg")))
                    with self.assertRaises(ValueError):
                        m.load_adapter(d,check_block=False)
            finally:
                m.remove_hooks()
        cfg = dict(memoria=list(M.SITI),scala_lettori="rms",variante="Mg",gate_dinamico=True)
        for kw in (dict(gate_dinamico=1),dict(memoria=None),dict(variante="Mxy"),dict(scala_lettori="originale")):
            self.assertRaises(ValueError,M.opzioni,dict(cfg,**kw))
