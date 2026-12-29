"""Trainer tecnico in processi nuovi. Un crash reale fra rename della directory e puntatore."""
import json
from dataclasses import replace as modifica
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import torch
from unittest.mock import patch

from test_calibrazione import CT, T, F, I, S, ST, ricetta, piccoli
from limite_vl import registri_tecnici as R


def processo(root,job,limite,meta=1):
    r = S.tecnica("memoria","R0","stretta")
    cfg = ricetta.config_trainer(r)
    cfg["salvataggi"] = [meta,meta+2]
    run = root/r["nome"]
    es = piccoli()[::3]
    es[0] = modifica(es[0],input_ids=es[1].input_ids.copy(),labels=es[1].labels.copy(),memory_start=0)
    pn = S.Piano(S.SEME,1,8,1,tuple((f"a{i}",f"b{i}") for i in range(meta+2)))
    m = F.variante("A", lm=F.decoder_nuovo(), vision=F.siglip_piccolo().bfloat16(),
                   vision_feature_block=24, vision_precision="bf16", projector_input_norm="layernorm-affine",
                   vision_token_rows=False,memoria=[3,15,27,39],scala_lettori="rms")
    m.set_projector_matmul("bf16")
    # La fixture nasce con gate chiusi. Qui rappresenta un adapter già aggiornato.
    with torch.no_grad():
        for lettore in m.readers.values():
            lettore.alpha.fill_(.25)
    replace = os.replace

    def pubblica(tmp,f):
        if job=="caduta" and f.name=="ULTIMO":
            os._exit(73)
        replace(tmp,f)

    with ricetta.esclusiva(run,job), patch.object(T,"modello_reale",return_value=(m,None,{})), \
            patch.object(I,"esempi",return_value=es), patch.object(os,"replace",pubblica):
        data = dict(piano=pn,ricetta=r,cfg=cfg,percorsi=dict(destinazione=run,adapter_iniziale=None),
                    padre={},gruppi=[[[0,1]]]*(meta+2),micro={i:[dict(t=6,peso=1.)] for i in S.LOTTI},
                    scenes=[dict(scena=n) for n in pn.flusso()],pngs={},
                    rapporto=dict(destinazione=ricetta.stato_destinazione(run,r,cfg,pn)))
        return CT.avvio(T,data,"cpu",limite,job,time.time())


def leggi(f):
    return json.loads(f.read_bytes())


class Interruzione(unittest.TestCase):
    def test_arresto_al_nove(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            run = root/"tecnica-memoria-R0"
            self.assertEqual(processo(root,"inizio",8,8),0)
            rif = run/"riferimento.json"
            rif.rename(run/"continuo")
            with self.assertRaises(ValueError):
                processo(root,"manca",10,8)
            (run/"continuo").rename(rif)
            with patch.object(CT.Controllo,"prepara",side_effect=ValueError("errore dati al 9")):
                with self.assertRaisesRegex(ValueError,"errore dati al 9"):
                    processo(root,"dati",10,8)
            self.assertFalse((run/"parita-negativa.json").exists())
            originale = CT.Controllo.gradienti
            def perturba(ctrl,step):
                self.assertEqual(step,8)
                ctrl.stato.master.pesi["projector.norm.weight"].grad[0] += 1
                originale(ctrl,step)
            with patch.object(CT.Controllo,"gradienti",perturba):
                self.assertEqual(processo(root,"scarto",10,8),3)
            x = leggi(run/"parita-negativa.json")
            self.assertEqual(x["diversi"],["projector.norm.weight"])
            self.assertEqual(len(CT.leggi(run/"passi.jsonl")),8)
            self.assertEqual(len((run/"consumati.tsv").read_text().splitlines()),17)
            self.assertEqual(ST.ultimo(run)[0],ST.destinazione(run,8))
            print("Dati e riferimento mancante rifiutati, scarto effettivo al 9",x["diversi"])

    def test_crash_e_ripresa(self):
        def lancia(base,job,n,rc=0):
            p = subprocess.run([sys.executable,"-B",__file__,str(base),job,str(n)])
            print(job,"uscita",p.returncode,flush=True)
            self.assertEqual(p.returncode,rc)

        with tempfile.TemporaryDirectory() as d:
            a,b = [Path(d).resolve()/n for n in ("continua","ripresa")]
            for base in (a,b):
                lancia(base,"prefisso",1)
            lancia(a,"continua",3)
            lancia(b,"caduta",3,73)
            ca,cb = [p/"tecnica-memoria-R0" for p in (a,b)]
            self.assertEqual(ST.ultimo(cb)[0],ST.destinazione(cb,1))
            reg = cb/"passi.jsonl"
            prima = reg.read_bytes()
            # Prima il rifiuto a prefisso alterato. Nessun recupero parziale.
            reg.write_bytes(prima.replace(b'"passo": 0',b'"passo": 9',1))
            def foto():
                return {p:ST.P.sha256_file(p) for p in cb.rglob("*") if p.is_file()}
            corrotto = foto()
            lancia(b,"corrotto",3,1)
            self.assertEqual(foto(),corrotto)
            reg.write_bytes(prima)
            lancia(b,"ripresa",3)
            archivio, = cb.glob("interruzione-*")
            self.assertEqual((archivio/reg.name).read_bytes(),prima)
            self.assertEqual(leggi(archivio/"provenienza.json")["tentativo"]["job"],"caduta")
            self.assertTrue((archivio/"passo-000003/stato.pt").exists())
            self.assertEqual((ca/"consumati.tsv").read_bytes(),(cb/"consumati.tsv").read_bytes())
            self.assertEqual(leggi(ca/"riferimento.json"),leggi(cb/"riferimento.json"))
            for dest in (ca,cb):
                for f in dest.glob("ripresa-*.json"):
                    self.assertEqual(leggi(f),leggi(dest/"riferimento.json"))
                self.assertEqual(set(leggi(dest/"riferimento.json")["inferenza"]),{"bf16","fp32"})
            for base in (ca,cb):
                self.assertEqual([x["passo"] for x in CT.leggi(base/reg.name)],[0,1,2])
            for k in ("firma","prefisso","fissi"):
                self.assertEqual(*(leggi(ST.ultimo(p)[0]/"continuazione.json")[k] for p in (ca,cb)))
            self.assertEqual(leggi(cb/"esito-ripresa-1-3.json")["parita_bit"],2)
            prima = foto()
            lancia(b,"limite",3)
            self.assertEqual(prima,{k:v for k,v in foto().items() if k in prima})
            # Anche un file presente di zero byte ha perso il prefisso confermato.
            cons = cb/"consumati.tsv"
            originale = cons.read_bytes()
            cons.write_bytes(b"")
            vuoto = foto()
            lancia(b,"vuoto",3,1)
            self.assertEqual(foto(),vuoto)
            cons.write_bytes(originale)
            print("Per ramo 3 pubblicati + 1 riferimento. Ramo interrotto + 2 ricalcolati. Limite + 0.")

    def test_suffissi_r2_senza_puntatore(self):
        with tempfile.TemporaryDirectory() as d:
            r = S.specifica("c3","R2","b"*64)
            run = Path(d).resolve()/r["nome"]
            pn = S.Piano(S.SEME,1,8,1,tuple((str(i),) for i in range(8)))
            ricetta.registra_destinazione(run,r,ricetta.config_trainer(r),pn)
            with ricetta.esclusiva(run,"ripresa"):
                uid = R.inizia(run,"caduta","R2",4,r["bivio"],8)
                cons,passi = run/"consumati.tsv",run/"passi.jsonl"
                cartella = run/"checkpoint/.passo-000008.tmp"
                cartella.mkdir(parents=True)
                def verifica():
                    return R.verifica(run,pn,"R2",4,r["bivio"],None,8)
                cons.write_text(ST.prefisso(pn,"R2",6)[:-1])
                passi.write_text('{"passo": 4, "tentativo": "errato')
                self.assertRaises(ValueError,verifica)
                passi.write_text(json.dumps(dict(passo=4,tentativo=uid,ids=["4"]))+'\n{"passo": 5')
                cons.write_text(ST.prefisso(pn,"R1",5))
                self.assertRaises(ValueError,verifica)
                cons.write_text(ST.prefisso(pn,"R2",6)[:-1])
                # Simula l'interruzione anche dopo aver allineato un solo registro.
                reale = R.pubblica
                def una_volta(f,b):
                    if f==passi:
                        raise InterruptedError()
                    reale(f,b)
                with patch.object(R,"pubblica",una_volta):
                    self.assertRaises(InterruptedError,R.allinea,run,verifica())
                R.allinea(run,verifica())
                self.assertIsNone(R.allinea(run,verifica()))
                CT.controlla_registri(run,pn,"R2",4)
                self.assertFalse(cartella.exists())
                (run/"parita-negativa.json").touch()
                self.assertRaises(ValueError,verifica)


if __name__=="__main__":
    sys.exit(processo(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])))
