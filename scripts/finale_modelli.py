"""Solo lettura di genitori e stati finali. Le sonde riusano il contratto del 33752."""
from contextlib import contextmanager
from time import monotonic

import torch
from safetensors.torch import load_file

import batteria_inferenza as F
import continuazioni_scienza as CS
import pilota1_addestramento as T
from finale_piano import CELLE, PURI, decoder, ingresso, specifica, impronta, esigi, leggi_json, P
from limite_vl import stato_tecnico as ST, caricamento, calibrazione as S

PRODUTTORI = dict(memoria="33621",diretto="33640",c3="33641")


def decoder_firma(pesi, sonda):
    w = {k:v for k,v in pesi.items() if k.startswith("language_model.")}
    esigi(len(w)==599, "inventario Violetto")
    return dict(decoder=impronta(w),inferenza=impronta(dict(pesi=w,logit=sonda)))


def inventario(root, certificato, pesante):
    stati = {}
    esigi(certificato["ammesso"] and len(certificato["celle"])==9,"33752")
    for cella in CELLE:
        via,fase = cella.split("-")
        base = fase=="P"
        nome = "scienza-"+(via+"-R0" if base else cella)
        run = root/nome
        h = certificato["celle"][nome]["2048"]
        ck = ST.destinazione(run,2048)
        f = ck/"continuazione.json"
        esigi(P.sha256_file(f)==h["manifesto"],"manifesto")
        m = ST.verifica(ck,h["manifesto"]) if pesante and not base else leggi_json(f)
        r = leggi_json(run/"ricetta.json")
        S.valida(r)
        esigi(m["passo"]==2048 and m["via"]==via and m["fase"]==r["fase"] and r["nome"]==nome
              and m["sha256"]==h["stato"] and m["byte"]==h["byte"]
              and m["extra"]["numerica"]==r["numerica"],"stato finale")
        a = m["extra"]["padre"]
        n,ric,adapter = S.ORIGINI[via]
        esigi((a["job"],a["run"],a["passo"],a["ricetta"],a["file"][F.ADAPTER])==
              (PRODUTTORI[via],n,8192,ric,adapter),"genitore")
        sig = decoder_firma(m["firma"]["pesi"],m["extra"]["imposti"]["fp32"]["richieste"]["testo"])
        esigi((sig["inferenza"]==certificato["puro"])==(base or fase=="R0"),"decoder atteso")
        stati[cella] = dict(**sig,checkpoint=a["identita"]["sha256"] if base else h["manifesto"],
                            passo=8192 if base else 2048,padre=adapter,prefisso=None if base else m["prefisso"])
    esigi(len({s["decoder"] for s in stati.values()})==len(PURI) and
          all(stati[c]["decoder"]==stati[decoder(c)]["decoder"] for c in CELLE),"sette decoder")
    return stati


def politica(lm,proc):
    return dict(config=lm.config.to_json_string(),generazione=lm.generation_config.to_dict(),
                testa=lm.head_precision_mode,attenzione=lm.config._attn_implementation,
                batch=1,cache=True,greedy=True,limite=3072,template=proc.tokenizer.chat_template)


def destinazione_r1(cella,stato,cert,tabella):
    radice,nome,job = tabella[cella]
    run = CS.ROOT.parent/radice/nome
    esigi(cert["cella"]==cella and cert["job"]==job and cert["run"]==str(run)
          and cert["identita"]==impronta(stato) and cert["manifesto"]==stato["checkpoint"]
          and stato["passo"]==2048 and nome.endswith("-R1"),"scambio di stato "+cella)
    return run


def carica(cella,stato,policy,addebita,cert=None):
    t0 = monotonic()
    via,fase = cella.split("-")
    base = fase=="P"
    if cert is None:
        run = CS.ROOT/("scienza-"+(via+"-R0" if base else cella))
    else:
        from r1_piano import CFG
        run = destinazione_r1(cella,stato,cert,CFG["stati"])
        esigi(P.sha256_file(run/"ricetta.json")==cert["ricetta"],"ricetta R1")
    nome = run.name
    prep = T.prepara_ricetta(run/"ricetta.json")
    cfg = prep["cfg"]
    adapter = prep["percorsi"]["adapter_iniziale"]
    esigi(prep["ricetta"]["nome"]==nome and cfg["via"]==via and cfg["fase"]==nome.split("-")[-1]
          and P.sha256_file(adapter/"vl_adapter.safetensors")==stato["padre"],"ricetta o adapter")
    device = torch.device("cuda:0")
    m,proc,_ = T.modello_reale(cfg,device,adapter)
    if base:
        a = prep["padre"]
        esigi(a["job"]==PRODUTTORI[via] and a["identita"]["sha256"]==stato["checkpoint"]
              and P.sha256_file(adapter/"identita.json")==stato["checkpoint"],"origine P")
        w = load_file(str(adapter/"vl_adapter.safetensors"))
        esigi(ST.firma(w)==ST.firma(m.adapter_state_dict()),"pesi adapter P")
        meta = leggi_json(ST.destinazione(run,2048)/"continuazione.json")
        # Confronto delle due basi congelate con quelle certificate in R0.
        fissi = ST.firma({k:v for k,v in T.tensori_di_stato(m) if k in meta["fissi"]})
        ST.confronto(meta["fissi"],fissi,"basi P")
        m.train()
        m.vision.eval()
    else:
        st = ST.Stato(T,m,cfg,device)
        meta = st.carica(ST.destinazione(run,2048),stato["checkpoint"],prep["piano"],storico=True)
        if cert is not None:
            esigi(meta["sha256"]==cert["sha256"] and impronta(meta["firma"])==cert["firma"]
                  and meta["extra"]["padre"]==prep["padre"] and len(meta["fissi"])==437
                  and meta["fase"]=="R1" and prep["percorsi"]["destinazione"]==run,"origine R1")
        esigi(meta["passo"]==2048 and meta["prefisso"]==stato["prefisso"]
              and meta["extra"]["numerica"]==cfg["numerica"],"stato a 2048")
        del st
    es = CS.CT.coppia(prep,proc)
    imp = CS.D.rileggi(T,m,cfg,es,device,addebita)
    sonda = imp["fp32"]["richieste"]["testo"]
    if not base:
        ST.confronto(meta["extra"]["imposti"],imp,"rilettura 2048")
    else:
        ST.confronto(meta["extra"]["imposti"]["fp32"]["richieste"]["testo"],sonda,"testo P")
    del prep,es
    m.eval()
    lm = m.language_model
    esigi(not m.training and not lm.training and lm.head_precision_mode=="oracle_exact"
          and lm.config._attn_implementation=="sdpa" and next(lm.parameters()).dtype==torch.bfloat16
          and lm.config.max_position_embeddings==F.contesto() and proc.memory==(via=="memoria")
          and lm.generation_config.eos_token_id in (151643,[151643]) and lm.generation_config.num_beams in (None,1)
          and all(p.device==device for p in m.parameters()) and torch.are_deterministic_algorithms_enabled()
          and not torch.is_deterministic_algorithms_warn_only_enabled(),"politica")
    ST.confronto(policy,politica(lm,proc),"politica 33753")
    pesi = ST.firma(dict(T.tensori_di_stato(m)))
    if not base:
        ST.confronto(pesi,meta["firma"]["pesi"],"pesi di lavoro")
    controlla_decoder(pesi,sonda,stato)
    info = dict(cella=cella,stato=stato,pesi=impronta(pesi),imposti=imp,politica=impronta(policy),
                secondi=monotonic()-t0,allocati=torch.cuda.max_memory_allocated(),
                riservati=torch.cuda.max_memory_reserved())
    if cert is not None:
        esigi(info["pesi"]==cert["pesi"] and impronta(imp)==cert["sonde"],"pesi e sonde R1")
        info.update(certificato=cert,sha256=meta["sha256"],firma=impronta(meta["firma"]),
                    decoder=decoder_firma(pesi,sonda),decoder_dtype=str(next(lm.parameters()).dtype))
    return m,proc,cfg,info


def controlla_decoder(pesi,sonda,stato):
    for k,x in decoder_firma(pesi,sonda).items():
        esigi(stato[k]==x,"decoder effettivo "+k)


@contextmanager
def sessione(cella,stato,policy,addebita,cert=None):
    m,proc,cfg,info = carica(cella,stato,policy,addebita,cert)
    try:
        with T.prodotti_in_valutazione(m,cfg):
            prec = caricamento.precisione_effettiva(m)
            esigi(prec["encoder_pesi"]==["torch.bfloat16"] and prec["encoder_calcolo"]=="bf16" and
                  prec["adapter"]==["torch.float32"] and prec["prodotti_proiettori"]=="fp32" and
                  set(prec["prodotti_strati"].values())=={"fp32"} and
                  len(prec["prodotti_strati"])==dict(c3=6,diretto=2,memoria=18)[cfg["via"]],"precisioni")
            yield Percorso(m,proc,dict(info,precisione=prec))
        esigi(impronta(ST.firma(dict(T.tensori_di_stato(m))))==info["pesi"],"mutazione in inferenza")
    finally:
        m.remove_hooks()


class Percorso:
    def __init__(self,m,proc,info):
        self.m,self.proc,self.info = m,proc,info
        self.osservatore = F.Osservatore()
        self.visti = set()
        self.puro = False

    def genera(self,r,d):
        esigi(r["dest"]==self.info["cella"],"cella")
        spec = specifica(r)
        puro = spec["modello"]=="puro"
        esigi(puro or not self.puro,"visivo dopo rimozione hook")
        m = self.m
        F.riposo(m)
        if puro and not self.puro:
            m.remove_hooks()
            F.riposo(m)
            esigi(not F.L.hook(m.language_model),"hook nel puro")
            pesi = ST.firma({k:v for k,v in T.tensori_di_stato(m) if k.startswith("language_model.")})
            controlla_decoder(pesi,self.info["imposti"]["fp32"]["richieste"]["testo"],self.info["stato"])
            self.puro = True
        b,sig = ingresso(self.proc,r,d,m.language_model.config.max_position_embeddings)
        ST.confronto(sig,r["contratto"],"ingresso effettivo")
        t = r["condizione"]
        sonda = "certificato" in self.info or t not in self.visti
        y = F.genera(self.osservatore,m.language_model if puro else m,self.proc,spec,b,sig["lotto"],sonda)
        self.visti.add(t)
        F.riposo(m)
        return dict(y,contratto=impronta(sig),stato=self.info["stato"],politica=self.info["politica"])
