#!/usr/bin/env python3
"""Test CPU del passo accumulato del trainer (addestramento.esempi_per_microbatch, scheda §26.6): batch effettivo
`piano.esempi_per_passo` diviso in microbatch ordinati per lunghezza, gradienti pesati sui token supervisionati.
Controlla:
- logica a esito noto: train_utils.dividi_microbatch uguale alla divisione B32A del collaudo 32264 sul gruppo S1 (le 32
  lunghezze e i due microbatch registrati in collaudo.json) e a limite_vl.f1_precisione_mista.dividi_microbatch su casi
  casuali con pareggi; lotti finali (meno di 32, al più 16: un solo microbatch nell'ordine originale), nessun
  microbatch vuoto, ogni posizione una volta. train_utils.pesi_accumulo uguale ai pesi registrati dal 32264 per S1
  (71 e 46 token), pesi nulli con T = 0, un microbatch senza token con peso 0; token_supervisionati uguale al
  denominatore di chunked_ce, chunked_ce 0 e gradiente nullo senza token;
- validazione: campo facoltativo nella ricetta e nella config limite-vl-f1/7 (32/16 e 32/8 ammessi; 32, 33, 12, 0,
  negativi, booleani, decimali e stringhe rifiutati, anche fuori da f1/7); senza campo la config resta quella di prima,
  col campo compare in fondo e la destinazione registrata senza campo non si riprende con la ricetta che lo dichiara;
- equivalenza, dagli stessi pesi e stati (checkpoint comune dopo due passi, copiato in due cartelle): un passo del lotto
  fisico (campo assente) contro lo stesso lotto accumulato in due microbatch con token supervisionati volutamente
  diversi, sui modelli piccoli veri C3 (tests/test_f1_architetture.py), coi prodotti dei proiettori fp32 e bf16: loss
  pesata, gradiente accumulato prima del clipping (tensori catturati dal clipping del trainer), norme, aggiornamento
  dell'adapter come differenza fra tensori, stati di NorMuon e AdamW e schedule, per gruppo di tensori, entro FATTORE
  volte gli scarti misurati sulla stessa macchina rifacendo il lotto fisico con forme diverse (righe senza label e
  padding in più) o col gradiente perturbato all'epsilon di float32: il decoder è bf16 e su alcune CPU i kernel
  dipendono dalla forma. Fuori dal trainer gli stessi calcoli danno bit per bit i gradienti catturati e i passi rifatti
  riproducono i checkpoint. Controlli negativi: la media al 50% delle due loss e un aggiornamento con la stessa norma ma
  permutato escono dalle soglie di almeno SEPARAZIONE volte. Lotto finale a un solo microbatch: uguale bit per bit al
  percorso storico;
- ingresso ordinario (slurm/train.sbatch -> ricetta -> addestra) a 32/16 con la precisione mista su due corpus finti
  (70 scene: lotti 32, 32 e 6; 50 scene: lotti 32 e 18 = 16 + 2): una riga di passi.jsonl per aggiornamento con esempi e
  token del lotto, microbatch con posizioni, pesi e loss; consumati.tsv identico a piano.tsv; schedule, warmup e
  checkpoint sui passi del piano; contatori degli ottimizzatori uguali agli aggiornamenti; prodotti bf16 in ogni
  microbatch e fp32 nelle valutazioni; scelta registrata in ricetta.json, config.json, manifest ed esito;
- interruzione fra i due microbatch di un passo (dopo il backward del primo, gradienti presenti) e ripresa: registri e
  checkpoint senza il passo incompleto, ripresa dall'ultimo checkpoint con il passo rifatto, nessuna riga scartata o
  duplicata, risultato uguale esattamente al run continuo;
- collaudo d'integrazione B32A simulato (scripts/f1_precisione_mista.py integrazione-prepara e integrazione-confronto
  con la ricetta a 32/16): run finto a 16 al posto del 32194, stato del passo 2 come passo 1 del piano a 32 (ottimizzatori
  invariati, schedule a 32), trainer ordinario dalla destinazione preparata; il passo 1 coincide bit per bit col B32A
  rifatto fuori dal trainer dallo stato originale (stesso learning rate, che la schedule a 32 allo stesso indice non
  darebbe); confronto conforme e criteri su casi noti;
- verificatore del collaudo B32A: microbatch di ogni passo con pesi t_i / T e loss del passo coi pesi attesi su righe
  costruite (T = 0 compreso) e sulle 53 righe del training H100 (job 32452, se presenti), con la controprova dei pesi
  0,5 e 0,5 che il vecchio controllo accettava; condizione del chiamante (controlli_microbatch_b32a) con l'ultimo lotto
  da 12 senza token supervisionati (peso 0 accettato, peso 1 rifiutato) e sulle righe del 32452 (53 token, peso 1);
  nome della soglia nei criteri B32A e MISTA.
Importa torch e transformers: sul portatile o in un job CPU (slurm/tests_cpu.sbatch tests/test_accumulo.py). Con nomi di
test come argomenti esegue solo quelli (per esempio test_registri_b32a test_criteri_b32a)."""
from __future__ import annotations

import copy
import dataclasses
import json
import math
import os
import random
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import pilota1_addestramento as trainer  # noqa: E402
import test_f1_architetture as TA  # noqa: E402
import test_f1_ottimizzatore as TO  # noqa: E402
import test_ricetta as TR  # noqa: E402
from limite_vl import f1_precisione_mista as M  # noqa: E402
from limite_vl import modeling, provenance, train_utils  # noqa: E402
from limite_vl import piano as piani  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402
from limite_vl import ricetta as ricette  # noqa: E402
from limite_vl.collator import PackedCollator  # noqa: E402
from limite_vl.processing import IGNORE  # noqa: E402

FAILS: list[str] = []
SILENZIO = TR.SILENZIO
# Gruppo S1 del collaudo 32264 (passi 3.500 e 3.501 del run 32194): lunghezze delle 32 sequenze multimodali, microbatch
# B32A, token supervisionati e pesi registrati in collaudo-32264/collaudo.json (lotti_gruppi.S1).
S1_LUNGHEZZE = [353, 99, 309, 88, 285, 304, 394, 352, 96, 260, 349, 375, 414, 325, 351, 311, 261, 290, 310, 393, 76, 250,
                278, 429, 311, 99, 322, 331, 367, 83, 234, 311]
S1_MICROBATCH = [[1, 2, 3, 4, 5, 8, 9, 16, 17, 18, 20, 21, 22, 25, 29, 30],
                 [0, 6, 7, 10, 11, 12, 13, 14, 15, 19, 23, 24, 26, 27, 28, 31]]
S1_SUPERVISIONATI = [71, 46]
S1_PESI = [0.6068376068376068, 0.39316239316239315]
COLLAUDO_32264 = ROOT.parent / "rapporti/f1-precisione-mista-32263-32264/collaudo-32264/collaudo.json"
# Confronto fra lotto fisico e passo accumulato (test_equivalenza). Lotto fisico e microbatch fanno, esempio per esempio,
# lo stesso calcolo con forme diverse (righe e padding). Il decoder di Violetto calcola in bf16 e su alcune CPU i suoi
# kernel dipendono dalla forma: sul Mac (ARM) gli scarti dei gradienti sono ~1e-7, sullo Xeon 4216 del cluster (job
# 32433) ~5e-3 in tutti i tensori. La scala ammessa si misura quindi sulla stessa macchina: il lotto fisico rifatto con
# righe in più senza label e padding in più (SPOSTAMENTI: stesso gradiente in aritmetica esatta, forme diverse) e col
# gradiente perturbato di ±2^-23 per elemento (l'epsilon di float32). Ogni grandezza, per gruppo di tensori (loss,
# gradiente, aggiornamento, stati degli ottimizzatori), deve stare entro FATTORE volte il maggiore di questi scarti, e
# non sotto il minimo del gruppo: MINIMO, o MINIMO_DELIMITATORI per le righe dei delimitatori, che entrano nel decoder
# come .to(bf16) e il cui gradiente si somma sulle posizioni del lotto in bf16: due somme parziali (una per microbatch)
# contro una differiscono di qualche arrotondamento bf16 (2^-9 ciascuno, più la cancellazione fra le parziali), un
# effetto della divisione che i lotti spostati non riproducono (le righe senza label aggiungono zeri esatti). La media
# al 50% delle loss deve uscire dalle soglie del gradiente di almeno SEPARAZIONE volte; un aggiornamento permutato con
# la stessa norma deve uscire dalla soglia di ogni gruppo.
EMBED_DELIMITATORI = "vision_token_embeds"
FATTORE = 4.0
MINIMO = 1e-6
MINIMO_DELIMITATORI = 2.0 ** -7
SEPARAZIONE = 10.0
# Ingresso ordinario (test_ingresso): primo passo dello stesso lotto, accumulato e fisico, dagli stessi pesi; scarto
# relativo della loss osservato 1e-7 (Mac) e 1.7e-6 (cluster, job 32433); la media al 50% lo sposterebbe di ~2e-3.
TOLLERANZA_LOSS_INGRESSO = 1e-4


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""))
    if not cond:
        FAILS.append(name)


raises = TR.raises


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    """||a - b|| / ||b|| in float64 (0 se entrambi nulli)."""
    a, b = a.double(), b.double()
    nb = float(b.norm())
    return float((a - b).norm()) / nb if nb else (0.0 if float(a.norm()) == 0 else math.inf)


def rel_lista(a: list[torch.Tensor], b: list[torch.Tensor]) -> float:
    """Distanza relativa fra due elenchi di tensori come un solo vettore."""
    num = math.sqrt(sum(float((x.double() - y.double()).pow(2).sum()) for x, y in zip(a, b)))
    den = math.sqrt(sum(float(y.double().pow(2).sum()) for y in b))
    return num / den if den else (0.0 if num == 0 else math.inf)


# ---------------------------------------------------------------- logica a esito noto

def test_logica():
    parti = train_utils.dividi_microbatch(S1_LUNGHEZZE, 16)
    check("dividi_microbatch: gruppo S1 del 32264, gli stessi due microbatch registrati da B32A",
          parti == S1_MICROBATCH and [list(x) for x in M.dividi_microbatch(S1_LUNGHEZZE, 16)] == S1_MICROBATCH, parti)
    if COLLAUDO_32264.is_file():  # copia sul Mac del collaudo 32264: le costanti qui sopra sono quelle registrate
        lg = json.loads(COLLAUDO_32264.read_text(encoding="utf-8"))["lotti_gruppi"]["S1"]
        check("dividi_microbatch: costanti di S1 uguali a collaudo-32264/collaudo.json",
              lg["lunghezze"] == S1_LUNGHEZZE and lg["microbatch_B32A"] == S1_MICROBATCH
              and lg["B32A"]["supervisionati"] == S1_SUPERVISIONATI and lg["pesi_B32A"] == S1_PESI)
    rng = random.Random(7)
    casi = [[rng.choice((50, 60, 60, 70, 80)) for _ in range(32)] for _ in range(200)]  # molti pareggi
    check("dividi_microbatch: uguale a f1_precisione_mista.dividi_microbatch su 200 lotti da 32 con pareggi",
          all(train_utils.dividi_microbatch(x, 16) == [list(y) for y in M.dividi_microbatch(x, 16)] for x in casi))
    pari = [5] * 32
    check("dividi_microbatch: a lunghezze uguali spareggia la posizione (le prime 16, poi le altre)",
          train_utils.dividi_microbatch(pari, 16) == [list(range(16)), list(range(16, 32))])
    ok = True
    for n in (1, 2, 12, 16, 17, 18, 20, 31, 32):
        lung = [rng.randint(40, 400) for _ in range(n)]
        p = train_utils.dividi_microbatch(lung, 16)
        ordinati = [i for q in p for i in sorted(q, key=lambda i: (lung[i], i))]
        ok = ok and (sorted(i for q in p for i in q) == list(range(n)) and all(p) and all(q == sorted(q) for q in p)
                     and [len(q) for q in p] == ([n] if n <= 16 else [16, n - 16])
                     and ordinati == sorted(range(n), key=lambda i: (lung[i], i)))
    check("dividi_microbatch: lotti finali di 1-31 esempi senza duplicati, scarti o microbatch vuoti; fino a 16 un solo "
          "microbatch nell'ordine originale, oltre 16 i 16 più corti e il resto", ok)
    check("dividi_microbatch: capacità e lotto non validi rifiutati",
          all(raises(lambda c=c: train_utils.dividi_microbatch([1, 2], c), ValueError) for c in (0, -1, True, 1.5))
          and raises(lambda: train_utils.dividi_microbatch([], 16), ValueError))
    check("pesi_accumulo: S1 del 32264 (71 e 46 token supervisionati), gli stessi pesi registrati",
          train_utils.pesi_accumulo(S1_SUPERVISIONATI) == S1_PESI == M.pesi_microbatch(S1_SUPERVISIONATI))
    check("pesi_accumulo: T = 0 -> pesi nulli (chunked_ce del lotto fisico vale 0); microbatch senza token -> peso 0",
          train_utils.pesi_accumulo([0, 0]) == [0.0, 0.0] and train_utils.pesi_accumulo([5, 0]) == [1.0, 0.0]
          and train_utils.pesi_accumulo([7]) == [1.0])
    check("pesi_accumulo: token negativi, non interi o assenti rifiutati",
          all(raises(lambda t=t: train_utils.pesi_accumulo(t), ValueError) for t in ([], [-1, 3], [1.0, 2], [True])))
    # token_supervisionati e chunked_ce: denominatore e caso senza token, su una testa finta
    torch.manual_seed(0)
    head = torch.nn.Linear(8, 11)

    class Testa(torch.nn.Module):
        def _softcapped_logits(self, h):
            return head(h)

    hidden = torch.randn(3, 6, 8, requires_grad=True)
    labels = torch.full((3, 6), IGNORE)
    labels[0, 2:5] = torch.tensor([1, 2, 3])
    labels[1, 0] = 4  # posizione 0: nessuno stato la predice, fuori dalla loss dopo lo shift
    labels[2, 5] = 5
    t = train_utils.token_supervisionati(labels)
    loss = train_utils.chunked_ce(Testa(), hidden, labels)
    with torch.no_grad():
        somma = sum(float(torch.nn.functional.cross_entropy(head(hidden[r, p - 1]).float()[None], labels[r, p][None]))
                    for r in range(3) for p in range(1, 6) if labels[r, p] != IGNORE)
    vuoto = torch.full((3, 6), IGNORE)
    l0 = train_utils.chunked_ce(Testa(), hidden, vuoto)
    l0.backward()
    check("token_supervisionati = denominatore di chunked_ce (labels[:, 1:] != IGNORE: 4 posizioni, non la 0); "
          "senza token chunked_ce vale 0 con gradiente nullo",
          t == 4 and abs(float(loss) - somma / 4) <= 1e-6 * abs(somma) and float(l0) == 0.0
          and hidden.grad is not None and not bool(hidden.grad.any()), (t, float(loss), somma / 4))


# ---------------------------------------------------------------- validazione e identità

def test_validazione():
    rif = TR.riferimento()
    b32 = TR.con(rif, piano__esempi_per_passo=32)

    def cfg_di(ric):
        return trainer.valida_config(ricette.config_trainer(ricette.valida_ricetta(ric)))

    ok16 = TR.con(b32, addestramento__esempi_per_microbatch=16)
    c16 = cfg_di(ok16)
    check("validazione: 32/16 e 32/8 ammessi; nella config il campo compare in fondo, dopo la coda",
          list(c16)[-1] == "esempi_per_microbatch" and c16["esempi_per_microbatch"] == 16
          and trainer.esempi_per_microbatch(c16) == 16
          and cfg_di(TR.con(b32, addestramento__esempi_per_microbatch=8))["esempi_per_microbatch"] == 8)
    cattivi = (32, 33, 12, 0, -16, True, 16.0, "16", None)
    check("validazione: capacità uguale al batch, maggiore, non divisore, nulla, negativa, booleana, decimale, stringa o "
          "null rifiutate dalla ricetta",
          all(TR.rifiutata(TR.con(b32, addestramento__esempi_per_microbatch=v)) for v in cattivi))
    base = cfg_di(b32)
    check("validazione: valida_config rifiuta gli stessi valori e il campo fuori da limite-vl-f1/7",
          all(raises(lambda v=v: trainer.valida_config({**base, "esempi_per_microbatch": v}), ValueError)
              for v in cattivi)
          and raises(lambda: trainer.valida_config({**{k: v for k, v in base.items() if k != "coda"},
                                                    "formato": trainer.FORMATO_F1_6, "esempi_per_microbatch": 16}),
                     ValueError))
    check("identità: senza campo la config della ricetta di riferimento non ha la chiave (percorso storico)",
          "esempi_per_microbatch" not in cfg_di(rif) and trainer.esempi_per_microbatch(cfg_di(rif)) is None
          and ricette.differenze(cfg_di(ok16), cfg_di(b32)) == ["esempi_per_microbatch"])


# ---------------------------------------------------------------- equivalenza dagli stessi pesi e stati

RISPOSTA_LUNGA = "the value is read from the third panel of the figure, row two"


def scene_token_diversi(n: int):
    """Scene finte con risposte di lunghezza volutamente diversa: una su tre ha RISPOSTA_LUNGA (più token supervisionati
    e sequenza più lunga, quindi nel microbatch dei lunghi), le altre "first"."""
    scenes, pngs = TA.scene_finte(n)
    for i, s in enumerate(scenes):
        if i % 3 == 0:
            s["risposta"] = RISPOSTA_LUNGA
    return scenes, pngs


def config_diretta(mista: bool, micro: int | None, batch: int = 8) -> dict:
    """Config del trainer dalla ricetta di riferimento: batch `batch`, checkpoint a ogni passo, warmup 2, nessuna
    valutazione, diagnostica a ogni passo; precisione mista o storica; campo del microbatch se dato."""
    ric = TR.con(TR.riferimento(), piano__esempi_per_passo=batch, addestramento__checkpoint_ogni_passi=1,
                 addestramento__warmup_passi=2, valutazione__valuta_ai_passi=[], valutazione__intermedie=[],
                 valutazione__finali=[], valutazione__insiemi=None, valutazione__max_nuovi_token=4)
    if mista:
        ric = TR.con(ric, modello__vision_precision="bf16", modello__prodotti_proiettori="bf16")
    if micro is not None:
        ric = TR.con(ric, addestramento__esempi_per_microbatch=micro)
    return trainer.valida_config(ricette.config_trainer(ricette.valida_ricetta(ric)))


def modello(cfg):
    m, proc, _ = TR.modello_finto(cfg, "cpu")
    return m, proc


def stato_cartella(run: Path, passo: int) -> tuple[dict, dict]:
    from safetensors.torch import load_file

    d = run / trainer.CHECKPOINT_DIR / f"passo-{passo:06d}"
    return load_file(str(d / modeling.ADAPTER_WEIGHTS)), torch.load(d / "stato.pt", weights_only=True)


def da_stesso_stato(tmp: Path, nome: str, cfg_f: dict, cfg_a: dict, scenes, pngs, pn, passo: int) -> dict:
    """Prefisso di `passo` passi col lotto fisico, poi il passo `passo` da quel checkpoint in due copie: F senza campo
    (lotto fisico) e A con cfg_a (accumulato). Gradienti catturati dal clipping del trainer, prima del clipping."""
    pref = tmp / f"{nome}-prefisso"
    pref.mkdir()
    with TR.finti():
        m, proc = modello(cfg_f)
        trainer.addestra(m, proc, scenes, pngs, cfg_f, pref, "cpu", log=SILENZIO, max_passi=passo, piano=pn)
    out = {}
    originale = torch.nn.utils.clip_grad_norm_
    for tag, cfg in (("F", cfg_f), ("A", cfg_a)):
        run = tmp / f"{nome}-{tag}"
        shutil.copytree(pref, run)
        catturati = []

        def spia(params, max_norm, *a, **k):
            params = list(params)
            catturati.append([p.grad.detach().clone() for p in params])
            return originale(params, max_norm, *a, **k)

        with TR.finti(), TR.sostituiti(torch.nn.utils, clip_grad_norm_=spia):
            m, proc = modello(cfg)
            res = trainer.addestra(m, proc, scenes, pngs, cfg, run, "cpu", log=SILENZIO, riprendi=True, max_passi=1,
                                   piano=pn)
            nomi = [n for n, p in m.named_parameters() if p.requires_grad]
        w0, _ = stato_cartella(run, passo)
        w1, s1 = stato_cartella(run, passo + 1)
        out[tag] = {"run": run, "res": res, "nomi": nomi, "grad": dict(zip(nomi, catturati[0])), "passi_catturati":
                    len(catturati), "riga": dati.leggi_jsonl(run / "passi.jsonl")[passo], "w0": w0, "w1": w1, "s1": s1,
                    "delta": {k: w1[k] - w0[k] for k in w0}}
    return out


def ripeti_passo(cfg: dict, run: Path, passo: int, totale: int, grad: dict) -> dict:
    """Il passo degli ottimizzatori rifatto fuori dal trainer, dal checkpoint `passo` di `run`, col gradiente dato:
    modello, ottimizzatore e schedule costruiti e caricati come in addestra, poi clipping globale, opt.step() e
    sched.step() una volta. Pesi e stati dopo il passo, e i nomi dei tensori nell'ordine dello stato di ciascun
    ottimizzatore (per confrontare lo stato tensore per tensore)."""
    d = run / trainer.CHECKPOINT_DIR / f"passo-{passo:06d}"
    with TR.finti():
        m, _ = modello(cfg)
        m.load_adapter(str(d))
        m.set_trainable("f1")
        tr = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
        opt, sched, _ = trainer.costruisci_ottimizzatore(cfg, tr, totale, "cpu")
        st = torch.load(d / "stato.pt", weights_only=True)
        opt.load_state_dict(st["ottimizzatore"])
        sched.load_state_dict(st["schedule"])
        for n, p in tr:
            p.grad = grad[n].clone()
        torch.nn.utils.clip_grad_norm_([p for _, p in tr], cfg["grad_clip"])
        opt.step()
        sched.step()
        by_id = {id(p): n for n, p in tr}
        ordine = {k: [by_id[id(p)] for g in o.param_groups for p in g["params"]] for k, o in opt.ottimizzatori.items()}
        return {"w": {n: p.detach().clone() for n, p in tr}, "ottimizzatore": opt.state_dict(),
                "schedule": sched.state_dict(), "ordine": ordine}


def stati_per_tensore(ott: dict, ordine: dict) -> dict[tuple[str, str, str], torch.Tensor]:
    """(ottimizzatore, tensore, chiave) -> tensore dello stato (NorMuon: B, nu; AdamW: exp_avg, exp_avg_sq)."""
    out = {}
    for k, o in ott["composto"].items():
        for i, s in o["state"].items():
            for chiave, v in s.items():
                if torch.is_tensor(v) and chiave != "step":
                    out[(k, ordine[k][int(i)], chiave)] = v
    return out


def lotto(esempi: list, coda: str, righe_nulle: int = 0, padding: int = 0) -> dict:
    """Tensori del lotto come nel trainer (trainer.collate); con righe_nulle > 0 e padding > 0 il lotto «spostato»:
    righe in più copiate dagli esempi con tutte le label IGNORE (nessun token supervisionato: loss, denominatore e
    gradiente invariati in aritmetica esatta) e `padding` posizioni in più. Cambiano solo le forme del calcolo."""
    nulle = [dataclasses.replace(e, labels=np.full_like(e.labels, IGNORE))
             for e in (esempi[i % len(esempi)] for i in range(righe_nulle))]
    righe = list(esempi) + nulle
    out = PackedCollator(max(len(e) for e in righe) + padding, coda=coda)([[e] for e in righe])
    return {k: v for k, v in out.items() if torch.is_tensor(v)}


SPOSTAMENTI = {"spostato_1": (1, 8), "spostato_4": (4, 24)}  # (righe nulle, posizioni di padding in più)


def varianti(cfg: dict, run: Path, passo: int, scenes, pngs, pn, parti, pesi: list[float]) -> dict:
    """Dal checkpoint `passo`, sullo stesso modello in modalità di training (proiettori in train, encoder in eval), come in
    addestra: loss e gradiente del lotto fisico, dei lotti spostati (SPOSTAMENTI, stesso gradiente in aritmetica esatta),
    della somma dei backward di w_i · loss_i sui microbatch di `parti` (il passo accumulato) e della media al 50%."""
    with TR.finti():
        m, proc = modello(cfg)
        m.load_adapter(str(run / trainer.CHECKPOINT_DIR / f"passo-{passo:06d}"))
        m.set_trainable("f1")
        m.train()
        m.vision.eval()
        by = {s["scena"]: s for s in scenes}
        ex = [dati.esempio(proc, pngs[n], by[n]["domanda"], by[n]["risposta"], cfg["contratto"]) for n in pn.lotti[passo]]
        coda = trainer.coda_del_collator(cfg)

        def grad(lotti: list[dict], c: list[float]) -> tuple[list[float], dict]:
            m.zero_grad(set_to_none=True)
            perdite = []
            for b, ci in zip(lotti, c):
                loss = m(**b).loss
                (loss * ci).backward()
                perdite.append(float(loss.detach()))
            return perdite, {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.requires_grad}

        micro = [lotto([ex[i] for i in p], coda) for p in parti]
        out = {"fisico": grad([lotto(ex, coda)], [1.0]),
               **{k: grad([lotto(ex, coda, r, q)], [1.0]) for k, (r, q) in SPOSTAMENTI.items()},
               "pesato": grad(micro, pesi), "meta": grad(micro, [0.5] * len(micro))}
    return {k: {"loss": v[0], "g": v[1]} for k, v in out.items()}


def gruppi_tensori(nomi: list[str], muon: set[str]) -> dict[str, list[str]]:
    """Gruppi del confronto: AdamW (vettori e matrici fuori da NorMuon, ridotti in float32), matrici in NorMuon e righe
    dei delimitatori (iniettate nel decoder in bf16)."""
    return {"adamw": [n for n in nomi if n not in muon and n != EMBED_DELIMITATORI],
            "normuon": [n for n in nomi if n in muon], "delimitatori": [EMBED_DELIMITATORI]}


def distanze(a: dict, b: dict, gruppi: dict[str, list[str]]) -> dict[str, float]:
    return {g: rel_lista([a[n] for n in nn], [b[n] for n in nn]) for g, nn in gruppi.items()}


def distanze_stati(a: dict, b: dict) -> dict[str, float]:
    """Stati per tensore (stati_per_tensore) raggruppati per ottimizzatore e chiave, con le righe dei delimitatori a
    parte: distanza relativa di ciascun gruppo."""
    gruppi: dict[str, list] = {}
    for k in b:
        ott, n, chiave = k
        gruppi.setdefault(f"{'delimitatori' if n == EMBED_DELIMITATORI else ott}/{chiave}", []).append(k)
    return {g: rel_lista([a[k] for k in kk], [b[k] for k in kk]) for g, kk in sorted(gruppi.items())}


def soglie(*riferimenti: dict[str, float]) -> dict[str, float]:
    """Soglia di ogni grandezza: FATTORE volte il maggiore degli scarti di riferimento (lotti spostati, gradiente
    perturbato di ±2^-23), non sotto il minimo del gruppo (MINIMO_DELIMITATORI per le righe dei delimitatori)."""
    return {g: max(FATTORE * max(r[g] for r in riferimenti),
                   MINIMO_DELIMITATORI if g.startswith("delimitatori") else MINIMO) for g in riferimenti[0]}


def fmt(d: dict) -> str:
    return ", ".join(f"{k} {v:.1e}" for k, v in d.items())


def test_equivalenza(tmp: Path):
    """Un passo del lotto fisico contro lo stesso lotto in due microbatch, dallo stesso checkpoint. Lotto fisico e
    microbatch fanno, esempio per esempio, lo stesso calcolo: cambiano le forme (righe e padding, posizioni escluse dalla
    maschera) e l'ordine delle somme sugli esempi. Poiché il backward parte da loss_i · t_i / T, lo scalare che arriva al
    decoder è (t_i / T) / t_i = 1 / T come nel lotto fisico. Il decoder calcola in bf16 e su alcune CPU i suoi kernel
    dipendono dalla forma: la scala degli scarti ammessi si misura sulla stessa macchina coi lotti spostati (stesso
    gradiente in aritmetica esatta, forme diverse) e col gradiente perturbato all'epsilon di float32 (soglie). I passi
    degli ottimizzatori si rifanno fuori dal trainer da ciascun gradiente (ripeti_passo): uno solo, bit per bit."""
    scenes, pngs = scene_token_diversi(50)
    pn = piani.costruisci(scenes, 0, 1, 8)
    by = {s["scena"]: s for s in scenes}
    proc0 = TA.ProcessoreFinto("rows")

    def token_e_parti(passo):
        ex = [dati.esempio(proc0, pngs[n], by[n]["domanda"], by[n]["risposta"], "f1-prefill-vuoto")
              for n in pn.lotti[passo]]
        parti = train_utils.dividi_microbatch([len(e) for e in ex], 4)
        tok = [sum(int((e.labels[1:] != IGNORE).sum()) for e in (ex[i] for i in p)) for p in parti]
        return parti, tok

    # un passo con i token dei due microbatch volutamente diversi (almeno 1.5 volte)
    passo = next(s for s in range(2, len(pn.lotti) - 1) if (lambda t: max(t) >= 1.5 * min(t))(token_e_parti(s)[1]))
    parti, tok = token_e_parti(passo)
    for mista in (False, True):
        tag = "mista" if mista else "storica"
        cfg_f, cfg_a = config_diretta(mista, None), config_diretta(mista, 4)
        muon = set(cfg_f["ottimizzatore"]["normuon"]["tensori"])
        r = da_stesso_stato(tmp, f"eq-{tag}", cfg_f, cfg_a, scenes, pngs, pn, passo)
        F, A = r["F"], r["A"]
        nomi = F["nomi"]
        gr = gruppi_tensori(nomi, muon)
        mb = A["riga"]["microbatch"]
        w = train_utils.pesi_accumulo(tok)
        check(f"equivalenza {tag}: stesso checkpoint di partenza (passo {passo}) nelle due copie; microbatch del passo "
              f"accumulato quelli attesi, token supervisionati {tok} volutamente diversi, pesi t_i / T; un solo "
              "clipping per passo",
              all(torch.equal(F["w0"][k], A["w0"][k]) for k in F["w0"]) and [x["posizioni"] for x in mb] == parti
              and [x["token_supervisionati"] for x in mb] == tok and A["riga"]["token_supervisionati"] == sum(tok)
              and [x["peso"] for x in mb] == w and A["passi_catturati"] == F["passi_catturati"] == 1, (passo, mb))
        # gradienti fuori dal trainer: lotto fisico, lotti spostati, passo accumulato e media al 50%
        v = varianti(cfg_f, F["run"], passo, scenes, pngs, pn, parti, w)
        check(f"equivalenza {tag}: fuori dal trainer, il lotto fisico e la somma dei backward di loss_i · t_i / T sui "
              "microbatch danno bit per bit i gradienti catturati nel trainer (stesse forme, stesso calcolo)",
              all(torch.equal(v["fisico"]["g"][n], F["grad"][n]) and torch.equal(v["pesato"]["g"][n], A["grad"][n])
                  for n in nomi) and v["fisico"]["loss"][0] == F["riga"]["loss"])
        # passi degli ottimizzatori rifatti: col gradiente catturato riproducono il checkpoint, bit per bit
        rip = {k: ripeti_passo(c, X["run"], passo, len(pn.lotti), X["grad"]) for k, c, X in (("A", cfg_a, A),
                                                                                            ("F", cfg_f, F))}
        check(f"equivalenza {tag}: il checkpoint dopo il passo è un solo clipping, opt.step() e sched.step() col "
              "gradiente catturato, bit per bit (pesi, NorMuon, AdamW e schedule), nel passo accumulato e nel fisico",
              all(all(torch.equal(rip[k]["w"][n], X["w1"][n]) for n in nomi)
                  and TO.stati_uguali(rip[k]["ottimizzatore"], X["s1"]["ottimizzatore"])
                  and TO.stati_uguali(rip[k]["schedule"], X["s1"]["schedule"]) for k, X in (("A", A), ("F", F))))
        # riferimenti: lotti spostati e gradiente fisico perturbato di ±2^-23 per elemento
        gen = torch.Generator().manual_seed(0)
        perturbato = {n: g * (1 + 2.0 ** -23 * (torch.randint(0, 2, g.shape, generator=gen) * 2 - 1))
                      for n, g in F["grad"].items()}
        rif = {k: v[k]["g"] for k in SPOSTAMENTI} | {"perturbato": perturbato}
        rip_rif = {k: ripeti_passo(cfg_f, F["run"], passo, len(pn.lotti), g) for k, g in rif.items()}
        sf = stati_per_tensore(F["s1"]["ottimizzatore"], rip["F"]["ordine"])

        def misure(g: dict, w1: dict, stati: dict, loss: float | None) -> dict:
            return {"loss": {"loss": abs(loss - F["riga"]["loss"]) / abs(F["riga"]["loss"])} if loss is not None else None,
                    "gradiente": distanze(g, F["grad"], gr),
                    "aggiornamento": distanze({n: w1[n] - F["w0"][n] for n in nomi}, F["delta"], gr),
                    "stati": distanze_stati(stati, sf)}

        mA = misure(A["grad"], A["w1"], stati_per_tensore(A["s1"]["ottimizzatore"], rip["A"]["ordine"]), A["riga"]["loss"])
        mR = {k: misure(rif[k], rip_rif[k]["w"], stati_per_tensore(rip_rif[k]["ottimizzatore"], rip_rif[k]["ordine"]),
                        v[k]["loss"][0] if k in SPOSTAMENTI else None) for k in rif}
        s = {q: soglie(*[mR[k][q] for k in rif if mR[k][q] is not None]) for q in mA}
        ok = {q: all(mA[q][g] <= s[q][g] for g in mA[q]) for q in mA}
        rel_s = {k: fmt(mR[k]["gradiente"]) for k in SPOSTAMENTI}
        loss_s = ", ".join(f"{mR[k]['loss']['loss']:.1e}" for k in SPOSTAMENTI)
        check(f"equivalenza {tag}: loss pesata come quella del lotto fisico (scarto {mA['loss']['loss']:.1e}, soglia "
              f"{s['loss']['loss']:.1e} dai lotti spostati: {loss_s}); "
              "loss del passo = somma pesata delle loss dei microbatch",
              ok["loss"] and A["riga"]["loss"] == math.fsum(x["loss"] * x["peso"] for x in mb),
              (A["riga"]["loss"], F["riga"]["loss"]))
        dn = abs(A["riga"]["norma_gradiente"] - F["riga"]["norma_gradiente"]) / F["riga"]["norma_gradiente"]
        check(f"equivalenza {tag}: gradiente accumulato prima del clipping (catturato dal clipping del trainer) come quello "
              f"del lotto fisico, per gruppo: {fmt(mA['gradiente'])}; soglie {fmt(s['gradiente'])} (lotti spostati: "
              f"{'; '.join(rel_s.values())}); norma prima del clipping {dn:.1e}; norme per tensore di passi.jsonl coerenti",
              ok["gradiente"] and dn <= max(s["gradiente"].values())
              and all(abs(A["riga"]["norme_gradiente_tensori"][n] - float(A["grad"][n].norm()))
                      <= 1e-6 * float(A["grad"][n].norm()) for n in nomi), (mA["gradiente"], mR))
        check(f"equivalenza {tag}: aggiornamento dell'adapter come differenza fra tensori (w dopo - w prima, dai "
              f"checkpoint), per gruppo: {fmt(mA['aggiornamento'])}; soglie {fmt(s['aggiornamento'])} (passi rifatti dai "
              "gradienti dei lotti spostati e dal gradiente perturbato; Polar Express di NorMuon in bf16); aggiornamento "
              "non nullo; norme di passi.jsonl uguali a quelle dei delta dei checkpoint",
              ok["aggiornamento"] and all(bool(F["delta"][n].any()) for n in muon | {EMBED_DELIMITATORI})
              and all(math.isclose(X["riga"]["norma_aggiornamento_tensori"][n], float(X["delta"][n].norm()),
                                   rel_tol=1e-6, abs_tol=1e-12) for X in (A, F) for n in nomi),
              {k: mR[k]["aggiornamento"] for k in rif})
        perm = {n: x.flatten()[torch.randperm(x.numel(), generator=torch.Generator().manual_seed(0))].view_as(x)
                for n, x in F["delta"].items()}
        dperm = distanze(perm, F["delta"], gr)
        check(f"equivalenza {tag}: controllo negativo, l'aggiornamento fisico permutato ha la stessa norma per tensore ma "
              f"dista {fmt(dperm)}, oltre la soglia di ogni gruppo: il confronto fra tensori lo respinge, quello fra norme no",
              all(dperm[g] > s["aggiornamento"][g] for g in dperm)
              and all(abs(float(perm[n].double().norm()) - float(F["delta"][n].double().norm()))
                      <= 1e-12 * float(F["delta"][n].double().norm()) for n in perm))

        def senza_tensori(x):
            if torch.is_tensor(x):
                return None if x.ndim else float(x)  # step di AdamW: tensore scalare
            if isinstance(x, dict):
                return {k: senza_tensori(y) for k, y in x.items()}
            if isinstance(x, (list, tuple)):
                return [senza_tensori(y) for y in x]
            return x

        check(f"equivalenza {tag}: stati dopo il passo per gruppo: {fmt(mA['stati'])}; soglie {fmt(s['stati'])}; "
              f"contatori e iperparametri identici, {passo + 1} aggiornamenti in ogni stato",
              ok["stati"] and senza_tensori(A["s1"]["ottimizzatore"]) == senza_tensori(F["s1"]["ottimizzatore"])
              and A["s1"]["passo"] == F["s1"]["passo"] == passo + 1
              and all(int(x["step"]) == passo + 1 for o in A["s1"]["ottimizzatore"]["composto"].values()
                      for x in o["state"].values()), {k: mR[k]["stati"] for k in rif})
        check(f"equivalenza {tag}: schedule identica (passo {passo + 1}) e stessi learning rate nel passo",
              TO.stati_uguali(A["s1"]["schedule"], F["s1"]["schedule"])
              and A["riga"]["lr_tensori"] == F["riga"]["lr_tensori"]
              and all(x["last_epoch"] == passo + 1 for x in A["s1"]["schedule"]["composto"].values()))
        check(f"equivalenza {tag}: stessi esempi e token supervisionati del lotto, meno posizioni elaborate (padding "
              "separato), coppie (passo, ID) uguali; nessuna chiave nuova nella riga del lotto fisico",
              A["riga"]["esempi"] == F["riga"]["esempi"] == 8
              and A["riga"]["token_con_label"] == F["riga"]["token_con_label"]
              and A["riga"]["token_totali"] < F["riga"]["token_totali"]
              and (A["run"] / "consumati.tsv").read_bytes() == (F["run"] / "consumati.tsv").read_bytes()
              and "microbatch" not in F["riga"] and "token_supervisionati" not in F["riga"])
        # controllo negativo: la media al 50% delle loss dei due microbatch
        dm = distanze(v["meta"]["g"], v["fisico"]["g"], gr)
        dlm = abs(0.5 * sum(v["meta"]["loss"]) - v["fisico"]["loss"][0]) / v["fisico"]["loss"][0]
        check(f"equivalenza {tag}: controllo negativo, la media al 50% delle loss sposta il gradiente di {fmt(dm)} e la "
              f"loss di {dlm:.1e}, oltre {SEPARAZIONE:.0f} volte le soglie",
              all(dm[g] > SEPARAZIONE * s["gradiente"][g] for g in ("adamw", "normuon"))
              and dlm > SEPARAZIONE * s["loss"]["loss"], (w, dm, dlm))
        RISULTATI[tag] = {"passo": passo, "token": tok, "pesi": w, "accumulato": mA, "riferimenti": mR, "soglie": s,
                          "media_al_50": {"gradiente": dm, "loss": dlm}, "permutato": dperm}
        # lotto finale di 2 esempi: un solo microbatch, nell'ordine del piano, peso 1 -> percorso storico bit per bit
        ultimo = len(pn.lotti) - 1
        rf = da_stesso_stato(tmp, f"fin-{tag}", cfg_f, cfg_a, scenes, pngs, pn, ultimo)
        Ff, Af = rf["F"], rf["A"]
        check(f"lotto finale {tag}: {len(pn.lotti[ultimo])} esempi in un solo microbatch (peso 1, ordine del piano); "
              "loss, gradiente, aggiornamento, stati e schedule identici al percorso storico",
              len(pn.lotti[ultimo]) == 2 and [x["posizioni"] for x in Af["riga"]["microbatch"]] == [[0, 1]]
              and Af["riga"]["microbatch"][0]["peso"] == 1.0 and Af["riga"]["loss"] == Ff["riga"]["loss"]
              and all(torch.equal(Af["grad"][n], Ff["grad"][n]) for n in Ff["nomi"])
              and all(torch.equal(Af["w1"][n], Ff["w1"][n]) for n in Ff["w1"])
              and TO.stati_uguali(Af["s1"], Ff["s1"]) and Af["res"]["completo"] and Ff["res"]["completo"],
              Af["riga"]["microbatch"])


RISULTATI: dict = {}  # misure di test_equivalenza, in LIMITE_TEST_DIR/equivalenza-<job>.json se impostata


# ---------------------------------------------------------------- ingresso ordinario, lotti finali, interruzione

def ambiente_n(tmp: Path, n: int) -> dict:
    """Come test_ricetta.ambiente, con n scene dai token volutamente diversi (scene_token_diversi) e la ricetta B32A di
    prova: batch effettivo 32 in microbatch da 16, precisione mista, coda storica, checkpoint a ogni passo, warmup 2,
    valutazione intermedia (pilota-sviluppo) al passo 1 e finale."""
    data_root, out_root = tmp / "data", tmp / "outputs"
    scenes, pngs = scene_token_diversi(n)
    corpus, sets = TA.mm_finto(data_root, scenes, pngs)
    TR.neutre_finte(sets)
    env = {"DATA_ROOT": str(data_root), "OUTPUT_ROOT": str(out_root)}
    ric = TR.con(TR.riferimento(), modello__pesi_sha256={"violetto": "a" * 64, "siglip2": "b" * 64},
                 corpus={"percorso": "${DATA_ROOT}/mm-1",
                         "manifest_sha256": provenance.sha256_file(corpus / "manifest.json")},
                 valutazione__insiemi={"percorso": "${DATA_ROOT}/insiemi",
                                       "manifest_sha256": provenance.sha256_file(sets / "manifest.json")},
                 valutazione__valuta_ai_passi=[1], valutazione__intermedie=["pilota-sviluppo"],
                 valutazione__finali=["pilota-sviluppo"], valutazione__max_nuovi_token=4,
                 modello__vision_precision="bf16", modello__prodotti_proiettori="bf16",
                 piano__esempi_per_passo=32, addestramento__esempi_per_microbatch=16,
                 addestramento__warmup_passi=2, addestramento__checkpoint_ogni_passi=1,
                 destinazione="${OUTPUT_ROOT}/runs/b32a")
    iniziale = out_root / "iniziale/C"
    with TR.finti():  # pesi iniziali salvati con l'encoder FP32, come quelli del run reale (differenza ammessa)
        fp32 = TR.con(ric, modello__vision_precision="fp32", modello__prodotti_proiettori="fp32",
                      addestramento__esempi_per_microbatch=KeyError, piano__esempi_per_passo=16)
        m0, _, _ = TR.modello_finto(trainer.valida_config(ricette.config_trainer(fp32)), "cpu")
        m0.save_adapter(str(iniziale))
    ric = TR.con(ric, modello__adapter_iniziale__percorso="${OUTPUT_ROOT}/iniziale/C",
                 modello__adapter_iniziale__sha256=provenance.sha256_file(iniziale / modeling.ADAPTER_WEIGHTS))
    return {"tmp": tmp, "ric": ric, "env": env, "scenes": scenes, "pngs": pngs, "out_root": out_root}


def esegui(amb: dict, nome: str, ric: dict, job: str, interrompi_al_forward: int | None = None) -> tuple[int, Path]:
    """L'avvio ordinario (esegui_ricetta, come slurm/train.sbatch) della ricetta con destinazione runs/<nome>. Con
    interrompi_al_forward = k, un hook sul modello solleva InterruzioneSimulata al k-esimo forward di training (non
    quelli della generazione) e registra se in quel momento ci sono gradienti accumulati (INTERRUZIONI)."""
    r = TR.con(ric, destinazione=f"${{OUTPUT_ROOT}}/runs/{nome}")
    path = TR.scrivi(amb["tmp"] / f"ricette/{nome}.json", r)
    originale = TR.modello_finto  # il modello piccolo che TR.finti() mette al posto di quello reale

    def con_hook(cfg, device, adapter=None, controlla_blocco=True):
        m, proc, info = originale(cfg, device, adapter, controlla_blocco)
        conta = [0]

        def hook(module, args, kwargs):
            if module.training:
                conta[0] += 1
                if conta[0] == interrompi_al_forward:
                    INTERRUZIONI.append({"forward": conta[0], "gradienti_presenti": sorted(
                        n for n, p in module.named_parameters() if p.grad is not None)})
                    raise trainer.InterruzioneSimulata(f"al forward di training {conta[0]}, fra due microbatch")

        m.register_forward_pre_hook(hook, with_kwargs=True)
        return m, proc, info

    with TR.finti():
        if interrompi_al_forward is not None:
            trainer.modello_reale = con_hook
        codice = trainer.esegui_ricetta(path, job, env=amb["env"], device="cpu", log=SILENZIO)
    return codice, amb["out_root"] / f"runs/{nome}"


INTERRUZIONI: list[dict] = []


def lunghezze_lotto(amb: dict, nomi: list[str]) -> tuple[list[int], list[int]]:
    """Lunghezze delle sequenze multimodali e token supervisionati degli esempi, preparati a parte col processore finto."""
    by = {s["scena"]: s for s in amb["scenes"]}
    ex = [dati.esempio(TA.ProcessoreFinto("rows"), amb["pngs"][n], by[n]["domanda"], by[n]["risposta"],
                       "f1-prefill-vuoto") for n in nomi]
    return [len(e) for e in ex], [int((e.labels[1:] != IGNORE).sum()) for e in ex]


def controlla_run(amb: dict, dest: Path, tag: str, lotti_attesi: list[int], micro_attesi: list[list[int]]) -> dict:
    """Registri di un run B32A completo: passi.jsonl, consumati.tsv, checkpoint, schedule, stati, valutazioni."""
    cfg = json.loads((dest / "config.json").read_text())
    pn = piani.costruisci(amb["scenes"], 0, 1, 32)
    righe = dati.leggi_jsonl(dest / "passi.jsonl")
    check(f"{tag}: piano a 32 ({len(pn.lotti)} aggiornamenti, lotti {lotti_attesi}); una riga di passi.jsonl per "
          "aggiornamento, nell'ordine, con gli esempi dell'intero lotto",
          [len(b) for b in pn.lotti] == lotti_attesi and [r["passo"] for r in righe] == list(range(len(pn.lotti)))
          and [r["esempi"] for r in righe] == lotti_attesi, [r["esempi"] for r in righe])
    ok_div, ok_tok, ok_loss, dettagli = True, True, True, []
    for r, nomi in zip(righe, pn.lotti):
        lung, tok = lunghezze_lotto(amb, list(nomi))
        attese = train_utils.dividi_microbatch(lung, 16)
        mb = r["microbatch"]
        ok_div = ok_div and [x["posizioni"] for x in mb] == attese and [x["esempi"] for x in mb] == [len(p) for p in attese]
        if len(nomi) == 32:
            ok_div = ok_div and [list(x) for x in M.dividi_microbatch(lung, 16)] == attese
        t = [sum(tok[i] for i in p) for p in attese]
        ok_tok = ok_tok and ([x["token_supervisionati"] for x in mb] == t and r["token_supervisionati"] == sum(t)
                             and r["token_con_label"] == sum(t) and [x["peso"] for x in mb] == train_utils.pesi_accumulo(t)
                             and [x["lunghezza"] for x in mb] == [max(lung[i] for i in p) for p in attese])
        ok_loss = ok_loss and r["loss"] == math.fsum(x["loss"] * x["peso"] for x in mb)
        dettagli.append([len(x["posizioni"]) for x in mb])
    check(f"{tag}: microbatch di ogni passo = divisione stabile per lunghezza (16 corti, poi i lunghi; uguale a quella "
          f"del collaudo 32264 per i lotti da 32), dimensioni {micro_attesi}, nessuno vuoto; lunghezza col proprio padding",
          ok_div and dettagli == micro_attesi, dettagli)
    check(f"{tag}: t_i dei microbatch = token supervisionati dei loro esempi, T = token del lotto, pesi t_i / T; loss del "
          "passo = somma pesata delle loss dei microbatch", ok_tok and ok_loss)
    check(f"{tag}: consumati.tsv identico a piano.tsv (coppie (passo, ID) nell'ordine del piano, riordino solo dentro "
          "il passo)", (dest / "consumati.tsv").read_bytes() == pn.tsv().encode("utf-8"))
    lam = trainer.lr_lambda(cfg, len(pn.lotti))
    base = {n: (cfg["ottimizzatore"]["normuon"]["lr"] if n in cfg["ottimizzatore"]["normuon"]["tensori"] else cfg["lr"])
            for n in righe[0]["lr_tensori"]}
    check(f"{tag}: learning rate di ogni passo dalla schedule sui passi del piano (warmup {cfg['warmup_passi']} "
          f"aggiornamenti, coseno su {len(pn.lotti)})",
          all(math.isclose(r["lr_tensori"][n], base[n] * lam(r["passo"]), rel_tol=1e-12) for r in righe for n in base))
    ck = sorted(x.name for x in (dest / trainer.CHECKPOINT_DIR).iterdir() if x.is_dir())
    stati = {k: torch.load(dest / trainer.CHECKPOINT_DIR / k / "stato.pt", weights_only=True) for k in ck}
    check(f"{tag}: checkpoint a ogni aggiornamento; in ciascuno passo, last_epoch della schedule e contatori di NorMuon e "
          "AdamW uguali agli aggiornamenti fatti",
          ck == [f"passo-{k:06d}" for k in range(1, len(pn.lotti) + 1)]
          and all(st["passo"] == int(k[6:]) and all(s["last_epoch"] == int(k[6:])
                                                    for s in st["schedule"]["composto"].values())
                  and all(int(v["step"]) == int(k[6:]) for o in st["ottimizzatore"]["composto"].values()
                          for v in o["state"].values()) for k, st in stati.items()))
    check(f"{tag}: prodotti bf16 in ogni microbatch (6 fc per forward), ogni passo",
          all(r["prodotti_proiettori"] == {"bf16": 6 * len(r["microbatch"])} for r in righe),
          [r["prodotti_proiettori"] for r in righe])
    val = dati.leggi_jsonl(dest / "valutazioni.jsonl")
    check(f"{tag}: valutazioni al passo 1 e alla fine coi prodotti fp32 e batch 1",
          {(v["passo"], v["pacchetto"]) for v in val} == {(1, "pilota-sviluppo"), (len(pn.lotti), "pilota-sviluppo")}
          and all(set(v["prodotti_proiettori"]) == {"fp32"} and v["generazione_batch"] == 1
                  for v in val if not v.get("gia_presenti")))
    return {"righe": righe, "pn": pn, "cfg": cfg}


def test_ingresso(tmp: Path):
    amb = ambiente_n(tmp / "c70", 70)
    ric = amb["ric"]
    INTERRUZIONI.clear()
    codice, dest = esegui(amb, "continuo", ric, "a1")
    esito = json.loads((dest / "esito-a1.json").read_text())
    man = json.loads((dest / "manifest-a1.json").read_text())
    check("ingresso 32/16: run conforme dall'avvio ordinario; scelta registrata in ricetta.json, config.json, manifest "
          "ed esito (passi per numero di microbatch, microbatch eseguiti)",
          codice == 0 and esito["esito"] == "conforme"
          and json.loads((dest / "ricetta.json").read_text())["addestramento"]["esempi_per_microbatch"] == 16
          and json.loads((dest / "config.json").read_text())["esempi_per_microbatch"] == 16
          and man["microbatch"]["esempi_per_passo"] == 32 and man["microbatch"]["esempi_per_microbatch"] == 16
          and esito["addestramento"]["microbatch"] == {"esempi_per_passo": 32, "esempi_per_microbatch": 16,
                                                       "passi_per_numero_di_microbatch": {"1": 1, "2": 2},
                                                       "microbatch_eseguiti": 5},
          (codice, esito.get("errore"), esito.get("addestramento", {}).get("microbatch")))
    cont = controlla_run(amb, dest, "ingresso 32/16, 70 scene", [32, 32, 6], [[16, 16], [16, 16], [6]])
    # stessa ricetta senza il campo: percorso storico, nessuna chiave nuova, stessa loss del primo passo (stessi pesi)
    codice_s, dest_s = esegui(amb, "storico", TR.con(ric, addestramento__esempi_per_microbatch=KeyError), "s1")
    rs = dati.leggi_jsonl(dest_s / "passi.jsonl")
    es = json.loads((dest_s / "esito-s1.json").read_text())
    check("ingresso senza campo: percorso storico a un forward per passo (nessuna chiave microbatch in passi.jsonl ed "
          "esito, manifest con esempi_per_microbatch null); primo passo con la stessa loss del lotto accumulato",
          codice_s == 0 and es["esito"] == "conforme" and "microbatch" not in es["addestramento"]
          and all("microbatch" not in r and "token_supervisionati" not in r for r in rs)
          and json.loads((dest_s / f"manifest-s1.json").read_text())["microbatch"]["esempi_per_microbatch"] is None
          and abs(rs[0]["loss"] - cont["righe"][0]["loss"]) <= TOLLERANZA_LOSS_INGRESSO * rs[0]["loss"]
          and [r["token_con_label"] for r in rs] == [r["token_con_label"] for r in cont["righe"]]
          and all(a["token_totali"] >= b["token_totali"] for a, b in zip(rs, cont["righe"])),
          (rs[0]["loss"], cont["righe"][0]["loss"]))
    def rifiuta(r: dict, nome: str) -> bool:  # preparazione dell'avvio contro una destinazione registrata
        path = TR.scrivi(amb["tmp"] / f"ricette/rifiuto-{nome}.json", TR.con(r, destinazione=f"${{OUTPUT_ROOT}}/runs/{nome}"))
        with TR.finti():
            return TR.raises(lambda: trainer.prepara_ricetta(path, env=amb["env"], log=SILENZIO), ValueError,
                             "ricetta diversa")

    prima = TR.istantanea(dest, dest_s)
    check("ingresso: la destinazione registrata senza campo non si riprende con la ricetta che lo dichiara, e quella "
          "registrata col campo non si riprende senza; destinazioni intatte",
          rifiuta(ric, "storico") and rifiuta(TR.con(ric, addestramento__esempi_per_microbatch=KeyError), "continuo")
          and TR.istantanea(dest, dest_s) == prima)
    # interruzione fra i due microbatch del passo 1: forward 1-2 nel passo 0, 3 e 4 nel passo 1 -> stop prima del 4
    codice_i, dest_i = esegui(amb, "interrotto", ric, "i1", interrompi_al_forward=4)
    righe_i = dati.leggi_jsonl(dest_i / "passi.jsonl")
    cons_i = (dest_i / "consumati.tsv").read_text().splitlines()[1:]
    esito_i = json.loads((dest_i / "esito-i1.json").read_text())
    check("interruzione fra i microbatch del passo 1: dopo il backward del primo (gradienti accumulati presenti), prima "
          "del forward del secondo; tentativo non conforme, registri e checkpoint fermi al passo 1 (nessuna riga, "
          "nessuna coppia e nessun checkpoint del passo incompleto)",
          codice_i == 1 and "InterruzioneSimulata" in esito_i["errore"] and len(INTERRUZIONI) == 1
          and INTERRUZIONI[0]["gradienti_presenti"] and [r["passo"] for r in righe_i] == [0]
          and len(cons_i) == 32 and all(x.startswith("0\t") for x in cons_i)
          and trainer.ultimo_checkpoint(dest_i).name == "passo-000001"
          and not (dest_i / trainer.CHECKPOINT_DIR / "passo-000002").exists(), (INTERRUZIONI, esito_i.get("errore")))
    codice_r, _ = esegui(amb, "interrotto", ric, "i2")
    esito_r = json.loads((dest_i / "esito-i2.json").read_text())
    tent = dati.leggi_jsonl(dest_i / "tentativi.jsonl")
    check("ripresa dopo l'interruzione: dall'ultimo checkpoint (passo 1), passo 1 rifatto per intero; nessuna riga "
          "scartata o duplicata; due tentativi, il primo senza fine; valutazione del passo 1 già presente",
          codice_r == 0 and esito_r["esito"] == "conforme" and esito_r["addestramento"]["passo_iniziale"] == 1
          and esito_r["addestramento"]["microbatch"]["passi_per_numero_di_microbatch"] == {"1": 1, "2": 1}
          and [r["passo"] for r in dati.leggi_jsonl(dest_i / "passi.jsonl")] == [0, 1, 2]
          and not (dest_i / "passi-scartati.jsonl").exists()
          and [(e["evento"], e.get("passo_iniziale")) for e in tent] == [("inizio", 0), ("inizio", 1), ("fine", None)]
          and any(v.get("gia_presenti") and v["passo"] == 1 for v in esito_r.get("valutazioni", [])),
          [(e["evento"], e.get("passo_iniziale")) for e in tent])
    ok, nomi = TR.checkpoint_uguali(dest_i, dest)
    check("ripresa dopo l'interruzione: uguale esattamente al run continuo (checkpoint con adapter, NorMuon, AdamW e "
          "schedule, loss e microbatch di passi.jsonl, consumati.tsv, predizioni)",
          ok and TR.senza_tempi(dati.leggi_jsonl(dest_i / "passi.jsonl")) == TR.senza_tempi(cont["righe"])
          and (dest_i / "consumati.tsv").read_bytes() == (dest / "consumati.tsv").read_bytes()
          and TR.predizioni(dest_i) == TR.predizioni(dest), nomi)
    controlla_run(amb, dest_i, "ripresa", [32, 32, 6], [[16, 16], [16, 16], [6]])
    # 50 scene: lotto finale di 18 = 16 corti + 2
    amb50 = ambiente_n(tmp / "c50", 50)
    codice50, dest50 = esegui(amb50, "c50", amb50["ric"], "b1")
    check("ingresso 32/16, 50 scene: conforme, passi per numero di microbatch {2: 2}",
          codice50 == 0 and json.loads((dest50 / "esito-b1.json").read_text())["addestramento"]["microbatch"][
              "passi_per_numero_di_microbatch"] == {"2": 2})
    controlla_run(amb50, dest50, "ingresso 32/16, 50 scene", [32, 18], [[16, 16], [16, 2]])


# ---------------------------------------------------------------- collaudo d'integrazione B32A simulato (§26.6)

def b32a_fuori_dal_trainer(cfg: dict, ck: Path, totale: int, scenes, pngs, nomi: list[str]) -> dict:
    """Il B32A del collaudo 32264 rifatto fuori dal trainer sul modello piccolo: dallo stato `ck` (pesi, ottimizzatori e
    schedule del run a 16, piano di `totale` passi), esempi del gruppo, divisione e pesi di limite_vl.f1_precisione_mista,
    padding separato con la coda della config, backward di loss_i · w_i, clipping, opt.step() e sched.step(); come
    cmd_collaudo (aggiornamento, ripetizione) e gruppo_lotti. Anche la loss del lotto fisico (B32F) dallo stesso stato."""
    import f1_precisione_mista as PM

    with TR.finti():
        m, proc = modello(cfg)
        m.load_adapter(str(ck))
        m.set_trainable("f1")
        tr = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
        params = [p for _, p in tr]
        opt, sched, _ = trainer.costruisci_ottimizzatore(cfg, tr, totale, "cpu")
        st = torch.load(ck / "stato.pt", weights_only=True)
        opt.load_state_dict(st["ottimizzatore"])
        sched.load_state_dict(st["schedule"])
        lr = trainer.lr_per_tensore(opt, tr)
        m.train()
        m.vision.eval()
        by = {s["scena"]: s for s in scenes}
        ex = [dati.esempio(proc, pngs[n], by[n]["domanda"], by[n]["risposta"], cfg["contratto"]) for n in nomi]
        coda = trainer.coda_del_collator(cfg)
        lung = [len(e) for e in ex]
        parti = [list(p) for p in M.dividi_microbatch(lung)]
        lotti = [{k: v for k, v in trainer.collate([ex[i] for i in p], coda).items() if torch.is_tensor(v)}
                 for p in parti]
        sup = [int((b["labels"][:, 1:] != IGNORE).sum()) for b in lotti]
        pesi = M.pesi_microbatch(sup)
        with torch.no_grad():
            fisico = {k: v for k, v in trainer.collate(ex, coda).items() if torch.is_tensor(v)}
            loss_f = float(m(**fisico).loss)
        theta0 = {n: p.detach().clone() for n, p in tr}
        perdite = []
        for b, w in zip(lotti, pesi):
            loss = m(**b).loss
            (loss * w).backward()
            perdite.append(float(loss.detach()))
        g = {n: p.grad.detach().clone() for n, p in tr}
        norma = float(torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"]))
        opt.step()
        sched.step()
        w1 = {n: p.detach().clone() for n, p in tr}
    g_lotti = PM.descrivi_lotti({"lotti": lotti, "lunghezze": lung, "parti": parti})
    return {"loss": math.fsum(l * w for l, w in zip(perdite, pesi)), "loss_B32F": loss_f, "norma": norma, "g": g,
            "w1": w1, "delta": {n: w1[n] - theta0[n] for n in w1}, "lr": lr, "pesi": pesi, "parti": parti,
            "lunghezze": lung, "lotti": g_lotti}


def numeri_b32a(rif: dict, rumore: float, scala: float = 1.0) -> tuple[dict, dict]:
    """numeri_batch["S1"] e lotti_gruppi["S1"] nel formato del collaudo 32264 dal B32A rifatto fuori dal trainer (tre
    ripetizioni uguali, norme per gruppo moltiplicate per `scala`, lo stesso rumore fra ripetizioni per ogni gruppo)."""
    q = {"loss": {"B32A": [rif["loss"]] * 3, "B32F": [rif["loss_B32F"]] * 3},
         "norma_prima_del_clip": {"B32A": [rif["norma"]] * 3, "B32F": [rif["norma"]] * 3}}
    for chiave, nome in (("g", "gradienti"), ("delta", "aggiornamento")):
        q[nome] = {g: {"norma_B32A": v * scala, "entro_B32A_max": rumore}
                   for g, v in M.norme_gruppi({n: float(t.double().norm()) for n, t in rif[chiave].items()}).items()}
    lotti = {"B32A": rif["lotti"], "pesi_B32A": rif["pesi"], "lunghezze": rif["lunghezze"],
             "microbatch_B32A": rif["parti"]}
    return q, lotti


def test_integrazione_b32a(tmp: Path):
    """Collaudo simulato di scripts/f1_precisione_mista.py integrazione-prepara e integrazione-confronto col batch 32:
    run finto a 16 esempi per passo e prodotti fp32 al posto del 32194 (70 scene: lotti 16, 16, 16, 16 e 6), costanti
    del protocollo sostituite (stato del passo 2 -> passo 1 del piano a 32, lotti 32, 32 e 6; warmup 1, così il
    learning rate del passo 2 del piano a 16 e quello del passo 1 del piano a 32 differiscono), destinazione B32A
    preparata, trainer ordinario dal passo 1, confronto col B32A rifatto fuori dal trainer dallo stato originale (il
    collaudo finto del 32264): stesso learning rate, stessa loss, stesso aggiornamento bit per bit sulla CPU."""
    import f1_precisione_mista as PM

    amb = ambiente_n(tmp, 70)
    env, out_root = amb["env"], amb["out_root"]
    base = TR.con(amb["ric"], addestramento__warmup_passi=1, valutazione__valuta_ai_passi=[2])
    rif = TR.con(base, nome="sim-32194", modello__vision_precision="fp32", modello__prodotti_proiettori="fp32",
                 piano__esempi_per_passo=16, addestramento__esempi_per_microbatch=KeyError,
                 destinazione="${OUTPUT_ROOT}/runs/sim-32194")
    rif_path = TR.scrivi(tmp / "ricette/sim-32194.json", rif)
    b32a_path = TR.scrivi(tmp / "ricette/sim-b32a.json", TR.con(base, nome="sim-b32a",
                                                                destinazione="${OUTPUT_ROOT}/runs/sim-b32a"))
    run, dest = out_root / "runs/sim-32194", out_root / "runs/sim-b32a"
    ck = run / "checkpoint/passo-000002"
    with TR.finti():
        codice_rif = trainer.esegui_ricetta(rif_path, "9100", env=env, device="cpu", log=SILENZIO)
    prima = TR.istantanea(run)
    costanti = {"PASSO_STATO": 2, "PASSO_B32A": 1, "PASSI_TOTALI_RUN": 5, "PASSI_TOTALI_B32A": 3, "ULTIMO_LOTTO_B32A": 6,
                "CHECKPOINT_STATO": "runs/sim-32194/checkpoint/passo-000002",
                "STATO_SHA256": {f: provenance.sha256_file(ck / f) for f in PM.FILE_STATO},
                "PASSI_RUN_SHA256": provenance.sha256_file(run / "passi.jsonl"),
                "CONSUMATI_RUN_SHA256": provenance.sha256_file(run / "consumati.tsv"),
                "RICETTA_RIFERIMENTO": str(rif_path)}
    ambiente_job = {"SLURM_JOB_ID": "9101", **env}
    vecchio = {k: os.environ.get(k) for k in ambiente_job}
    os.environ.update(ambiente_job)
    try:
        with TR.finti(), TR.sostituiti(M, **costanti):
            prep = PM.main(["integrazione-prepara", "--ricetta", str(b32a_path), "--checkpoint", str(ck), "--run",
                            str(run), "--out", str(tmp / "integrazione/prepara")])
            preparata = TR.istantanea(dest)
            registri = {f: (dest / f).read_text() for f in ("consumati.tsv", "passi.jsonl")}
            rifiutata = PM.main(["integrazione-prepara", "--ricetta", str(b32a_path), "--checkpoint", str(ck), "--run",
                                 str(run), "--out", str(tmp / "integrazione/prepara-di-nuovo")])
            intatta = TR.istantanea(dest) == preparata
            codice = trainer.esegui_ricetta(b32a_path, "9102", env=env, device="cpu", log=SILENZIO)
            cfg = json.loads((dest / "config.json").read_text())
            pn16 = piani.costruisci(amb["scenes"], 0, 1, 16)
            nomi_s1 = list(pn16.lotti[2] + pn16.lotti[3])
            ref = b32a_fuori_dal_trainer(cfg, ck, 5, amb["scenes"], amb["pngs"], nomi_s1)
            q, lotti = numeri_b32a(ref, 0.01)
            col = TR.scrivi(tmp / "integrazione/collaudo.json", {"esito": "conforme", "numeri_batch": {"S1": q},
                                                                 "lotti_gruppi": {"S1": lotti}})
            with TR.sostituiti(M, COLLAUDO_32264_SHA256=provenance.sha256_file(col)):
                conf = PM.main(["integrazione-confronto", "--dest", str(dest), "--collaudo", str(col), "--run",
                                str(run), "--out", str(tmp / "integrazione/confronto")])
    finally:
        for k, v in vecchio.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    rp = json.loads((tmp / "integrazione/prepara/integrazione-prepara.json").read_text())
    org = json.loads((dest / "origine-passo-000001.json").read_text())
    st = torch.load(dest / "checkpoint/passo-000001/stato.pt", weights_only=True)
    st0 = torch.load(ck / "stato.pt", weights_only=True)
    lam32, lam16 = trainer.lr_lambda(cfg, 3), trainer.lr_lambda(cfg, 5)
    check("integrazione B32A simulata: run finto a 16, destinazione B32A preparata dallo stato del passo 2 (passo 1 del "
          "piano a 32), seconda preparazione rifiutata senza toccare la destinazione; run a 16 intatto",
          codice_rif == 0 and prep == 0 and rifiutata == 1 and intatta and rp["esito"] == "conforme"
          and rp["collaudo"] == "B32A" and TR.istantanea(run) == prima, [k for k, v in rp["controlli"].items() if not v])
    check("integrazione B32A simulata: differenze dalla ricetta a 16 (batch e microbatch necessari), piano a 32 a "
          "coppie di minibatch, consumati con gli esempi del run a 16 fino al passo 1, una riga ricostruita",
          rp["ricetta"]["differenze_dal_32194"] == ["addestramento.esempi_per_microbatch", "destinazione",
                                                    "modello.prodotti_proiettori", "modello.vision_precision", "nome",
                                                    "piano.esempi_per_passo"]
          and rp["controlli"]["piano_a_32_coi_minibatch_del_32194_a_coppie"]
          and registri["consumati.tsv"].splitlines()[1:] == [f"0\t{n}" for n in pn16.lotti[0] + pn16.lotti[1]]
          and [json.loads(x)["passi_32194"] for x in registri["passi.jsonl"].splitlines()] == [[0, 1]],
          rp["ricetta"]["differenze_dal_32194"])
    check("integrazione B32A simulata: stato del passo 1 = ottimizzatori del passo 2 invariati (learning rate dei gruppi "
          "compresi), schedule al passo 1 di 3; il learning rate dei gruppi (passo 2 del piano a 16) differisce da quello "
          "della schedule a 32 al passo 1: lo stesso indice non darebbe lo stesso learning rate",
          st["passo"] == 1 and PM.stati_uguali(st["ottimizzatore"], st0["ottimizzatore"])
          and all(s["last_epoch"] == 1 and s["_step_count"] == 2 for s in st["schedule"]["composto"].values())
          and lam16(2) != lam32(1)
          and org["learning_rate"]["lr"]["adamw"]["gruppi_dello_stato"] == [cfg["lr"] * lam16(2)] * len(
              org["learning_rate"]["lr"]["adamw"]["gruppi_dello_stato"]),
          (lam16(2), lam32(1), org["learning_rate"]["lr"]))
    righe = dati.leggi_jsonl(dest / "passi.jsonl")
    w1 = stato_cartella(dest, 2)[0]
    check("integrazione B32A simulata: il trainer riprende dal passo 1; il passo 1 è esattamente il B32A rifatto fuori dal "
          "trainer dallo stato originale (stesso learning rate del passo 2 del run a 16, stessi microbatch e pesi, loss, "
          "norma prima del clipping e pesi dopo il passo identici); passo 2 con la schedule a 32",
          codice == 0 and [r["passo"] for r in righe] == [0, 1, 2] and righe[1]["lr_tensori"] == ref["lr"]
          and [x["posizioni"] for x in righe[1]["microbatch"]] == ref["parti"]
          and [x["peso"] for x in righe[1]["microbatch"]] == ref["pesi"] and righe[1]["loss"] == ref["loss"]
          and righe[1]["norma_gradiente"] == ref["norma"] and all(torch.equal(w1[n], ref["w1"][n]) for n in ref["w1"])
          and all(math.isclose(v, (cfg["ottimizzatore"]["normuon"]["lr"] if n in cfg["ottimizzatore"]["normuon"]["tensori"]
                                   else cfg["lr"]) * lam32(2), rel_tol=1e-12) for n, v in righe[2]["lr_tensori"].items()),
          (righe[1]["loss"], ref["loss"], righe[1]["lr_tensori"] == ref["lr"]))
    rc = json.loads((tmp / "integrazione/confronto/integrazione.json").read_text())
    check("integrazione B32A simulata: confronto conforme (loss e norma prima del clipping identiche al B32A rifatto, "
          "norme per gruppo dell'aggiornamento entro 1e-5: float32 nel trainer, float64 nel riferimento, pesi identici "
          "sopra; microbatch uguali, "
          "learning rate, microbatch di ogni passo, scelta registrata, consumati, stato finale, valutazioni fp32, "
          "aggiornamento dai checkpoint)",
          conf == 0 and rc["esito"] == "conforme" and rc["collaudo"] == "B32A"
          and rc["passo_1750"]["loss"]["scarto_relativo_B32A"] == 0
          and rc["passo_1750"]["norma_prima_del_clip"]["scarto_relativo"] == 0
          and all(x["scarto_relativo"] <= 1e-5 for x in rc["passo_1750"]["aggiornamento"].values())
          and rc["microbatch"]["passi_per_numero_di_microbatch"] == {"2": 1, "1": 1}
          and rc["stato_finale"]["aggiornamenti_degli_ottimizzatori"] == [4],
          ({k: v for k, v in rc["controlli"].items() if not v}, rc["passo_1750"]["aggiornamento"],
           rc["microbatch"]["passi_per_numero_di_microbatch"], rc["stato_finale"]))
    r1 = righe[1]
    scambiati = {**lotti, "pesi_B32A": lotti["pesi_B32A"][::-1]}
    altro_lr = M.confronto_b32a({**r1, "loss": r1["loss"] * (1 + 2e-3)}, q, lotti)
    check("integrazione B32A: criteri su casi noti (pesi dei microbatch scambiati, loss spostata di 2e-3, norme per "
          "gruppo +5% fuori dal rumore 1% e dentro il rumore 6%)",
          all(M.confronto_b32a(r1, q, lotti)["controlli"].values())
          and not M.confronto_b32a(r1, q, scambiati)["controlli"]["microbatch_uguali_al_32264"]
          and not altro_lr["controlli"]["loss_entro_1e-3_dalla_B32A_32264"]
          and not M.confronto_b32a(r1, numeri_b32a(ref, 0.01, 1.05)[0], lotti)["controlli"][
              "aggiornamento_per_gruppo_entro_il_rumore_32264"]
          and M.confronto_b32a(r1, numeri_b32a(ref, 0.06, 1.05)[0], lotti)["controlli"][
              "aggiornamento_per_gruppo_entro_il_rumore_32264"]
          and M.ammessa("piano.esempi_per_passo", M.DIFFERENZE_AMMESSE_B32A)
          and not M.ammessa("piano.esempi_per_passo") and not M.ammessa("piano.seme", M.DIFFERENZE_AMMESSE_B32A))


# ---------------------------------------------------------------- registri del collaudo B32A (verificatore)

# Le 53 righe di passi.jsonl del training B32A su H100 (job 32452, passi 1.750-1.802), nel rapporto sul Mac; altrove
# LIMITE_PASSI_B32A, o la parte sulle righe reali è saltata.
PASSI_B32A_32452 = Path(os.environ.get("LIMITE_PASSI_B32A", ROOT.parent / "rapporti/b32a-integrazione-32450-32453/run/"
                                                                         "passi-dal-1750.jsonl"))
INTEGRAZIONE_32453 = PASSI_B32A_32452.parent.parent / "integrazione.json"


def vecchio_controllo_pesi(r: dict) -> bool:
    """Controllo dei pesi di verifica_righe_b32a prima di questa correzione: pesi registrati che sommano a 1 e
    riproducono la loss del passo, senza confronto coi token."""
    mb = r["microbatch"]
    return (r["loss"] == math.fsum(x["loss"] * x["peso"] for x in mb)
            and abs(math.fsum(x["peso"] for x in mb) - 1.0) <= 1e-12)


def riga_b32a(passo: int, token: list[int], perdite: list[float], esempi: list[int] | None = None) -> dict:
    """Riga di passi.jsonl di un passo B32A con i campi letti dal verificatore, pesi e loss come nel trainer."""
    esempi = esempi or [M.ESEMPI_MICRO] * len(token)
    pesi = train_utils.pesi_accumulo(token)
    inizio = [sum(esempi[:i]) for i in range(len(esempi))]
    return {"passo": passo, "esempi": sum(esempi), "token_supervisionati": sum(token), "token_con_label": sum(token),
            "loss": math.fsum(x * w for x, w in zip(perdite, pesi)),
            "prodotti_proiettori": {"bf16": len(M.STRATI_PROIETTORI) * len(token)},
            "microbatch": [{"posizioni": list(range(a, a + n)), "esempi": n, "token_supervisionati": t, "peso": w,
                            "loss": x} for a, n, t, w, x in zip(inizio, esempi, token, pesi, perdite)]}


def a_meta(r: dict) -> dict:
    """Copia della riga coi pesi dei microbatch a 0,5 e la loss del passo ricalcolata coerentemente con quei pesi."""
    q = copy.deepcopy(r)
    for x in q["microbatch"]:
        x["peso"] = 0.5
    q["loss"] = math.fsum(x["loss"] * x["peso"] for x in q["microbatch"])
    return q


def test_registri_b32a():
    """Controllo dei microbatch di ogni passo del verificatore (scripts/f1_precisione_mista.py, verifica_righe_b32a,
    usata da controlli_b32a in integrazione-confronto): pesi t_i / T e loss coi pesi attesi. Righe costruite (lotto
    pieno, ultimo lotto, T = 0) e, se presenti, le 53 righe reali del 32452 con la controprova a 0,5 e 0,5."""
    import f1_precisione_mista as PM

    tot = M.PASSI_TOTALI_B32A
    giusta = riga_b32a(1760, [71, 46], [0.19, 0.11])
    meta = a_meta(giusta)
    ultima = riga_b32a(tot - 1, [53], [0.26], [M.ULTIMO_LOTTO_B32A])
    zero = riga_b32a(1761, [0, 0], [0.0, 0.0])
    zero_meta = a_meta(zero)
    _, d_giusta = PM.verifica_righe_b32a([giusta, ultima], tot)
    _, d_meta = PM.verifica_righe_b32a([meta], tot)
    _, d_zero = PM.verifica_righe_b32a([zero], tot)
    _, d_zero_meta = PM.verifica_righe_b32a([zero_meta], tot)
    check("registri B32A, righe costruite: pesi t_i / T (71 e 46 token) e ultimo lotto da 12 a peso 1 accettati; pesi "
          "0,5 e 0,5 con la loss ricalcolata, accettati dal vecchio controllo, rifiutati per i due pesi e per la loss coi "
          "pesi attesi; T = 0 coi pesi nulli e loss 0 di pesi_accumulo accettato, coi pesi 0,5 rifiutato per i pesi "
          "(le loss dei microbatch senza token valgono 0, come chunked_ce)",
          d_giusta == [] and d_zero == [] and vecchio_controllo_pesi(meta)
          and [(d["passo"], d["microbatch"], d["controllo"]) for d in d_meta]
          == [(1760, 0, "peso_t_i_su_T"), (1760, 1, "peso_t_i_su_T"), (1760, None, "loss_del_passo_coi_pesi_attesi")]
          and [(d["microbatch"], d["controllo"]) for d in d_zero_meta] == [(0, "peso_t_i_su_T"), (1, "peso_t_i_su_T")]
          and zero["loss"] == 0.0 and [x["peso"] for x in zero["microbatch"]] == [0.0, 0.0],
          [PM.testo_discordanza(d) for d in d_giusta + d_meta + d_zero + d_zero_meta])
    if not PASSI_B32A_32452.exists():
        print(f"saltato: righe reali del 32452 assenti ({PASSI_B32A_32452})")
        return
    righe = dati.leggi_jsonl(PASSI_B32A_32452)
    conteggio, disc = PM.verifica_righe_b32a(righe, tot)
    n_micro = sum(len(r["microbatch"]) for r in righe)
    check(f"registri B32A, le {len(righe)} righe del 32452 (passi {righe[0]['passo']}-{righe[-1]['passo']}): tutti i "
          f"{n_micro} microbatch accettati, pesi uguali a t_i / T e loss del passo coi pesi attesi; ultimo lotto da 12 in "
          "un microbatch a peso 1",
          len(righe) == 53 and [r["passo"] for r in righe] == list(range(M.PASSO_B32A, tot)) and disc == []
          and conteggio == {"2": 52, "1": 1} and n_micro == 105
          and righe[-1]["microbatch"][0]["esempi"] == M.ULTIMO_LOTTO_B32A and righe[-1]["microbatch"][0]["peso"] == 1.0,
          ([PM.testo_discordanza(d) for d in disc[:5]], conteggio, n_micro))
    i = next(k for k, r in enumerate(righe) if r["passo"] > M.PASSO_B32A and len(r["microbatch"]) == 2
             and r["microbatch"][0]["token_supervisionati"] != r["microbatch"][1]["token_supervisionati"])
    r = righe[i]
    q = a_meta(r)
    _, dq = PM.verifica_righe_b32a(righe[:i] + [q] + righe[i + 1:], tot)
    tok = [x["token_supervisionati"] for x in r["microbatch"]]
    motivi = [PM.testo_discordanza(d) for d in dq]
    print("controprova:", f"passo {r['passo']}, token supervisionati {tok}, pesi registrati "
          f"{[x['peso'] for x in r['microbatch']]}", *motivi, sep="\n  ")
    check(f"registri B32A, controprova sul passo {r['passo']} (token {tok[0]} e {tok[1]}): coi pesi 0,5 e 0,5 e la loss "
          "ricalcolata con quei pesi il vecchio controllo accetta la riga, il verificatore la rifiuta per la discordanza "
          "fra pesi e token in entrambi i microbatch (e la loss del passo coi pesi attesi), nessun altro passo toccato",
          vecchio_controllo_pesi(q) and vecchio_controllo_pesi(r)
          and [(d["passo"], d["microbatch"], d["controllo"]) for d in dq]
          == [(r["passo"], 0, "peso_t_i_su_T"), (r["passo"], 1, "peso_t_i_su_T"),
              (r["passo"], None, "loss_del_passo_coi_pesi_attesi")]
          and [(d["t_i"], d["T"]) for d in dq[:2]] == [(tok[0], sum(tok)), (tok[1], sum(tok))], motivi)


def con_peso_finale(righe: list[dict], peso: float) -> list[dict]:
    """Copia delle righe col peso dell'unico microbatch dell'ultima sostituito; loss e token invariati."""
    q = copy.deepcopy(righe)
    q[-1]["microbatch"][0]["peso"] = peso
    return q


def vecchia_condizione_ultimo_lotto(c: dict, righe: list[dict]) -> bool:
    """Controllo della struttura in controlli_b32a prima di questa correzione: in più il peso 1 dell'ultimo microbatch,
    anche con T = 0."""
    return c["microbatch_di_ogni_passo_due_da_16_e_uno_nell_ultimo_lotto"] and righe[-1]["microbatch"][0]["peso"] == 1.0


def test_ultimo_lotto_b32a():
    """Condizione del chiamante (controlli_microbatch_b32a, usata da controlli_b32a in integrazione-confronto) sui passi
    1.750-1.802 del piano a 32: il peso dell'ultimo microbatch si confronta con t_i / T in verifica_righe_b32a, mentre
    struttura, numero di microbatch e posizioni restano nel controllo della struttura. Ultimo lotto da 12 senza token
    supervisionati e loss 0: peso 0 accettato, peso 1 rifiutato per il peso. Le 53 righe reali del 32452 (ultimo lotto
    con 53 token, peso 1), se presenti, sono accettate; con l'ultima riga senza token l'esito è quello delle righe
    costruite."""
    import f1_precisione_mista as PM

    tot, p0 = M.PASSI_TOTALI_B32A, M.PASSO_B32A
    struttura, pesi = ("microbatch_di_ogni_passo_due_da_16_e_uno_nell_ultimo_lotto",
                       "pesi_t_i_su_T_e_loss_coi_pesi_attesi_in_ogni_passo")
    zero = riga_b32a(tot - 1, [0], [0.0], [M.ULTIMO_LOTTO_B32A])

    def esame(righe: list[dict]) -> tuple[dict, dict, list[tuple]]:
        res, c = PM.controlli_microbatch_b32a(righe, tot, p0)
        return res, c, [(d["passo"], d["microbatch"], d["controllo"], d["registrato"], d["atteso"])
                        for d in res["discordanze"]]

    def ultimo_senza_token(base: list[dict], tag: str) -> None:
        r0, c0, d0 = esame(base)
        r1, c1, d1 = esame(con_peso_finale(base, 1.0))
        check(f"ultimo lotto B32A senza token ({tag}): 12 esempi, t_i = T = 0, loss 0; peso 0 accettato da entrambi i "
              "controlli (il vecchio controllo con peso 1 lo rifiutava), peso 1 rifiutato solo per il peso "
              "(registrato 1, atteso 0), struttura, conteggi e posizioni accettati in entrambi i casi",
              len(base) == tot - p0 and base[-1]["passo"] == tot - 1 and base[-1]["esempi"] == M.ULTIMO_LOTTO_B32A
              and base[-1]["token_supervisionati"] == 0 and base[-1]["loss"] == 0.0
              and base[-1]["microbatch"][0]["peso"] == 0.0
              and c0 == {struttura: True, pesi: True} and d0 == [] and not vecchia_condizione_ultimo_lotto(c0, base)
              and c1 == {struttura: True, pesi: False} and d1 == [(tot - 1, 0, "peso_t_i_su_T", 1.0, 0.0)]
              and r0["passi_per_numero_di_microbatch"] == r1["passi_per_numero_di_microbatch"] == {"2": tot - p0 - 1,
                                                                                                    "1": 1},
              (c0, d0, c1, d1, r0["passi_per_numero_di_microbatch"]))

    # righe costruite: lotti pieni con t_1 != t_2 (pesi diversi da 0,5) e l'ultimo lotto senza token
    costruite = [riga_b32a(p, [40 + p % 37, 90 - p % 23], [0.2 + (p % 5) / 100, 0.1]) for p in range(p0, tot - 1)]
    ultimo_senza_token(costruite + [zero], "righe costruite")
    if not PASSI_B32A_32452.exists():
        print(f"saltato: righe reali del 32452 assenti ({PASSI_B32A_32452})")
        return
    righe = dati.leggi_jsonl(PASSI_B32A_32452)
    res, c, d = esame(righe)
    fin = righe[-1]["microbatch"][0]
    check(f"ultimo lotto B32A, le {len(righe)} righe del 32452: entrambi i controlli del chiamante accettati, nessuna "
          f"discordanza; ultimo lotto da 12 in un microbatch con {fin['token_supervisionati']} token supervisionati e "
          "peso 1, posizioni nell'ordine del piano",
          len(righe) == tot - p0 and c == {struttura: True, pesi: True} and d == [] and res["discordanze_totali"] == 0
          and res["passi_per_numero_di_microbatch"] == {"2": tot - p0 - 1, "1": 1}
          and fin["esempi"] == M.ULTIMO_LOTTO_B32A and fin["token_supervisionati"] == 53 and fin["peso"] == 1.0
          and fin["posizioni"] == list(range(M.ULTIMO_LOTTO_B32A)) and vecchia_condizione_ultimo_lotto(c, righe),
          (c, d, fin))
    ultimo_senza_token(righe[:-1] + [zero], "52 righe del 32452 e l'ultima senza token")


def test_criteri_b32a():
    """Nome della soglia dell'aggiornamento per gruppo nei criteri: entro_B32A_max nel criterio B32A (la chiave che
    confronto_b32a legge), entro_MISTA_max nel criterio MISTA; le altre tolleranze uguali; il JSON del 32453 invariato."""
    tb, tm = M.CRITERIO_B32A["tolleranze"], M.CRITERIO_INTEGRAZIONE["tolleranze"]
    check("criteri: B32A con entro_B32A_max, MISTA con entro_MISTA_max; stesse chiavi nello stesso ordine e stessi "
          "valori per il resto (TOLLERANZE_INTEGRAZIONE invariato)",
          tb["aggiornamento_gruppo"] == "entro_B32A_max" and tm["aggiornamento_gruppo"] == "entro_MISTA_max"
          and tm is M.TOLLERANZE_INTEGRAZIONE and list(tb) == list(tm)
          and {k: v for k, v in tb.items() if k != "aggiornamento_gruppo"}
          == {k: v for k, v in tm.items() if k != "aggiornamento_gruppo"}, (tb, tm))
    if not PASSI_B32A_32452.exists():
        print(f"saltato: righe reali del 32452 assenti ({PASSI_B32A_32452})")
        return
    # il confronto del passo 1.750 con numeri del 32264 che hanno solo la chiave del criterio B32A per il rumore
    r = dati.leggi_jsonl(PASSI_B32A_32452)[0]
    soglia = tb["aggiornamento_gruppo"]
    q = {"loss": {"B32A": [r["loss"]] * 3, "B32F": [r["loss"] * 1.001] * 3},
         "norma_prima_del_clip": {"B32A": [r["norma_gradiente"]] * 3}}
    for chiave, nome in (("norme_gradiente_tensori", "gradienti"), ("norma_aggiornamento_tensori", "aggiornamento")):
        q[nome] = {g: {"norma_B32A": v, soglia: 0.02} for g, v in M.norme_gruppi(r[chiave]).items()}
    out = M.confronto_integrazione(r, q, cond="B32A", altra="B32F")
    storico = json.loads(INTEGRAZIONE_32453.read_text()) if INTEGRAZIONE_32453.exists() else None
    check("criteri: la soglia nominata dal criterio B32A è quella che il confronto legge (numeri con la sola chiave "
          "entro_B32A_max: soglie dell'aggiornamento 0,02); il JSON storico del 32453 riporta ancora entro_MISTA_max",
          all(x["soglia"] == 0.02 and x["rumore_B32A_32264"] == 0.02 for x in out["aggiornamento"].values())
          and (storico is None
               or storico["criterio"]["tolleranze"]["aggiornamento_gruppo"] == "entro_MISTA_max"),
          (out["aggiornamento"], storico and storico["criterio"]["tolleranze"]))


# ---------------------------------------------------------------- main

TEST = {"test_logica": lambda tmp: test_logica(), "test_validazione": lambda tmp: test_validazione(),
        "test_equivalenza": lambda tmp: test_equivalenza(tmp / "equivalenza"),
        "test_ingresso": lambda tmp: test_ingresso(tmp / "ingresso"),
        "test_integrazione_b32a": lambda tmp: test_integrazione_b32a(tmp / "integrazione-b32a"),
        "test_registri_b32a": lambda tmp: test_registri_b32a(),
        "test_ultimo_lotto_b32a": lambda tmp: test_ultimo_lotto_b32a(),
        "test_criteri_b32a": lambda tmp: test_criteri_b32a()}

if __name__ == "__main__":
    scelti = sys.argv[1:] or list(TEST)  # nomi dei test da eseguire; senza argomenti tutti, in quest'ordine
    ignoti = [t for t in scelti if t not in TEST]
    if ignoti:
        sys.exit(f"test sconosciuti {ignoti}; disponibili {list(TEST)}")
    base = os.environ.get("LIMITE_TEST_DIR")
    if base:
        os.makedirs(base, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as d:
        tmp = Path(d)
        (tmp / "equivalenza").mkdir()
        for t in scelti:
            TEST[t](tmp)
    if base and RISULTATI:  # misure del confronto fisico/accumulato, per il rapporto (una per job)
        nome = f"equivalenza-{os.environ.get('SLURM_JOB_ID', 'locale')}.json"
        Path(base, nome).write_text(json.dumps(RISULTATI, indent=1) + "\n", encoding="utf-8")
    print("\nfalliti:", FAILS or "nessuno")
    sys.exit(1 if FAILS else 0)
