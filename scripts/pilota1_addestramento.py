#!/usr/bin/env python3
"""Trainer comune da ricetta, verifica del piano, inizializzazione e inferenza da checkpoint.
Per il percorso corrente vedere README.md e config/runs/README.md.

Protocollo iniziale dei tre encoder del pilota 1 (docs/SCHEDA_PILOTA_1.md §8): SigLIP2 so400m NaFlex, Kanana-2 medium e
Kanana-2 tiny con lo stesso Violetto, sugli insiemi del job 31880. Riusa il percorso del passo tecnico del job 31878:
LimiteVLProcessor con l'ordine delle patch del modello, max_patches = patch esatte dell'immagine, PackedCollator con un
esempio per riga, set_trainable("f1"), AdamW sui soli parametri addestrabili. Modello e processore vengono dal percorso
comune a training e inferenza (limite_vl.caricamento, modello_reale), con gli snapshot e le revisioni del job 31878.

**Scelte comuni del primo confronto** (la config le dichiara e il manifest le registra):
- risoluzione nativa, ordine delle patch proprio di ogni encoder;
- encoder congelato in FP32 (`vision_precision: "fp32"`), Violetto congelato in BF16;
- proiettore 2x2 + MLP (4C -> 2560 -> 1280) nuovo per ogni run, col seme della config, più le righe addestrabili di
  <|vision_start|> e <|vision_end|> inizializzate da Violetto;
- `projector_input_norm: "layernorm"`: la stessa LayerNorm per patch, senza parametri appresi, prima del 2x2
  (modeling.PixelShuffleProjector), scelta sperimentale comune ai tre encoder.

**Dati.** Solo le scene di `insieme == "addestramento"` di coppie.jsonl, filtrate prima di costruire o mescolare i lotti
(limite_vl.pilota1_dati), coi PNG di png/addestramento.tar verificati sugli sha256 registrati e i file sugli sha256 del
manifest degli insiemi. Le scene effettivamente usate si scrivono in consumati.tsv e a fine run si verificano: tutte di
addestramento, ciascuna una volta per epoca.

**Valutazione.** `predici` dà al modello solo immagine e domanda di valutazione/<insieme>/ingressi.jsonl (o
ingressi_neutri.jsonl per il controllo T2) e scrive predizioni con l'ID opaco e il testo generato. La chiave non si
apre: il punteggio si calcola dopo, con scripts/pilota1_punteggio.py. Il riservato richiede --conferma-riservato.

Sottocomandi:
- `inizializza RICETTA`: prepara su CPU adapter e ricetta definitiva in `${OUTPUT_ROOT}/iniziali/<nome>`;
- `ricetta RICETTA [--fino-al-passo N]`: l'ingresso unico del training (`sbatch slurm/train.sbatch config/runs/<run>.json`),
  con checkpoint ogni `checkpoint_ogni_passi` passi e alla fine (adapter, ottimizzatore, schedule, passo) e ripresa
  dall'ultimo checkpoint. Con --fino-al-passo N si arriva a N aggiornamenti dall'inizio del run, con checkpoint a N
  e piano e schedule completi.
- `ricetta RICETTA --verifica --out DIR [--riferimento-consumati TSV --criterio coppie|sequenza]`: verifica CPU.
- `predici --run RUN --insiemi D --insieme sviluppo|riservato [--neutre] --out FILE`;
- `predici --run RUN --pacchetto DIR --out FILE`: stesse regole su un pacchetto diagnostico (ingressi.jsonl e
  immagini.tar in DIR), con gli sha256 registrati nel manifest.json della cartella madre, che deve essere conforme.
Il sottocomando storico `addestra --config` dei run registrati, 32194 compreso, e i suoi launcher sono ritirati: si
leggono alla revisione e295126 (`git show e295126:scripts/pilota1_addestramento.py`). La funzione addestra resta il
ciclo di training della ricetta e dei collaudi.

**Ricetta** (`limite-vl-ricetta/1`, limite_vl.ricetta). Un JSON per run identifica modello e adapter iniziale, corpus,
piano di consumo, addestramento, valutazioni e destinazione; i percorsi usano le radici di config/paths.env. La ricetta
si traduce nella config piatta limite-vl-f1/7 (ricette.config_trainer, poi valida_config), quindi ciclo di training,
ottimizzatori, checkpoint e valutazioni sono quelli di addestra. L'identità del corpus (sha256 del manifest nella
ricetta, poi file, selezione e PNG col manifest originale; gli insiemi allo stesso modo) vincola anche i pacchetti di
valutazione, verificati al primo caricamento con i manifest letti all'avvio, prima di riusarne o generarne le
predizioni. L'identità è separata dal piano di consumo (limite_vl.piano: seme,
epoche, esempi per passo, con pilota1_dati.ordine e lotti): il batch o il seme cambiano nella sola ricetta. Il piano
verificato si registra nella destinazione (piano.tsv, piano.json, nel formato di consumati.tsv) e si passa ad
`addestra`, che lo consuma così com'è; il flusso registrato dalla preparazione vincola il piano solo a parità di seme ed
epoche. Una destinazione esistente si riprende solo con ricetta, config e piano uguali. Un solo job scrive in una
destinazione: l'avvio prende l'esclusiva (limite_vl.ricetta.esclusiva) prima di decidere fra creazione e ripresa e la
tiene fino all'ultima scrittura; un secondo job si ferma con uscita 4 prima di scrivere. La registrazione pubblica
insieme ricetta, config e piano. In ripresa consumati.tsv deve contenere, fino all'ultimo checkpoint, le coppie
(passo, ID) del piano nella stessa posizione (piano.verifica_registro). `--verifica` (job CPU) esegue la stessa
preparazione (prepara_ricetta), scrive il rapporto e piano.tsv in DIR e si ferma prima di CUDA; con un riferimento
valuta il criterio richiesto e distingue la preparazione valida dal criterio rispettato (uscite 0, 1 e 3).

**Formato F1** (`limite-vl-f1/1`, docs/SCHEDA_PILOTA_1.md §11): le scene vengono dalla selezione del mix
(limite_vl.f1_dati, scripts/f1_mix.py prepara) invece che dagli insiemi del pilota; ordine, lotti, parametri
addestrabili, congelamento e registri sono gli stessi. In più:
- checkpoint anche ai passi di `valuta_ai_passi`;
- dopo quei checkpoint, predizioni sui pacchetti di `valutazioni_intermedie`; dopo il checkpoint finale, su quelli di
  `valutazioni_finali`. I pacchetti F1 stanno nella cartella F1, quelli del pilota (`pilota-sviluppo`,
  `pilota-sviluppo-neutre`) negli insiemi del job 31880. Le predizioni vanno in predizioni/<pacchetto>-passo-<passo>.jsonl;
  un file già completo (una riga per ID del pacchetto, nell'ordine) non si rifà, quindi una ripresa completa solo quelle
  mancanti; uno troncato o con un prefisso delle righe si rigenera, un file estraneo ferma il run. Il file definitivo
  compare solo completo (pilota1_dati.scrivi_predizioni). Le chiavi non si aprono: il punteggio si calcola dopo, con
  scripts/f1_punteggio.py.

**Formato F1/2** (`limite-vl-f1/2`, continuazione del primo run F1): come F1, più due blocchi.
- `ottimizzatore`: {"tipo": "adamw"} (AdamW su tutti i tensori addestrabili, lo stesso codice e lo stesso checkpoint
  dei formati precedenti, che restano in AdamW) oppure {"tipo": "normuon", "normuon": {...}}: NorMuon
  (limite_vl.optim.normuon, Algoritmo 1 del report di Violetto) sui tensori elencati per nome, che devono essere
  matrici addestrabili, e AdamW con lr, betas, eps e weight decay della config sugli altri. Ogni tensore addestrabile
  compare esattamente una volta; una LambdaLR per ottimizzatore con la stessa funzione; clipping globale su tutti i
  tensori prima dei due passi; checkpoint e ripresa con lo stato di entrambi.
- `inizializzazione`: sha256 di vl_adapter.safetensors dei pesi iniziali (l'adapter iniziale della ricetta). Il run
  parte da quei pesi con ottimizzatore e schedule nuovi; una ripresa parte invece dall'ultimo checkpoint del run, con
  gli stati salvati. La selezione è nel formato 2 (limite_vl.f1_dati) e il flusso dei lotti deve essere quello
  registrato dalla preparazione (`ordine` nel manifest dei dati).
Per ogni passo passi.jsonl registra anche, per tensore, il learning rate del suo gruppo, ||ΔW||_F, ||W||_F prima del
passo e il loro rapporto, e il tempo di clipping e ottimizzatore. Norme dei gradienti, ||ΔW||_F, ||W||_F e rapporto si
misurano ai passi della cadenza della config (diagnostica_tensori, a ogni passo salvo F1/7 con il campo facoltativo).

**Formato F1/3** (`limite-vl-f1/3`, confronto fra livelli di SigLIP2, scheda §15): come F1/2, più `vision_feature_block`,
l'indice da zero del blocco di SigLIP2 la cui uscita, dopo la post_layernorm congelata, alimenta il proiettore
(VLConfig.vision_feature_block; 26 = ultimo blocco di SO400M, il percorso storico). Il modello si costruisce con quel
blocco in training, ripresa e `predici`; i checkpoint lo registrano in vl_config.json e load_adapter rifiuta un
checkpoint di un altro blocco. I pesi iniziali, comuni ai rami, hanno il blocco nullo o uguale.

**Formato F1/4** (`limite-vl-f1/4`, sei architetture, scheda §18): come F1/3, più `rami_ausiliari`, l'elenco dei rami
ausiliari (VLConfig.vision_aux: [{"blocco_vit": k, "inserimento": "ingresso" | j}], vuoto per il solo principale). Il
modello li costruisce in training, ripresa e `predici`; i checkpoint li registrano in vl_config.json e load_adapter
rifiuta rami diversi. Con NorMuon, `ottimizzatore.normuon.tensori` deve elencare tutte e sole le matrici dell'adapter
(proiettore e rami); bias e delimitatori restano in AdamW. I pesi iniziali hanno gli stessi rami della config.
Con `projector_input_norm` "layernorm-affine" (scheda §19) il proiettore principale e ogni ramo hanno γ e β propri
(norm.weight, norm.bias): stanno in AdamW, in un gruppo con weight decay zero (stessi lr, betas ed eps), qualunque sia
`weight_decay` della config.
**Formato F1/5** (`limite-vl-f1/5`, reiniezione riscalata, scheda §21): come F1/4, più `reiniezione`, la modalità della
somma nei punti di reiniezione (VLConfig.aux_reinjection): "diretta" (h + r, la somma di F1/4) oppure "rms"
(h + rms(h).detach() · r, con l'RMS lungo i canali di ogni token immagine); "rms" vale solo con almeno un ramo
reiniettato. I checkpoint la registrano in vl_config.json e load_adapter rifiuta una modalità diversa. I pesi iniziali
possono avere un'altra modalità (un vl_config.json senza il campo è della somma diretta) soltanto se la seconda matrice
e il bias d'uscita di ogni ramo reiniettato sono a zero: allora la modalità non cambia il forward
(verifica_inizializzazione).
**Formato F1/6** (`limite-vl-f1/6`, norm dei rami dopo il 2×2, scheda §23): come F1/5, più `norma_rami`, l'ordine della
norm nei rami ausiliari (VLConfig.aux_norm_order): "post-shuffle" (il default nuovo: 2×2 sulle feature grezze, poi
LayerNorm affine sui 4.608 canali del blocco, con γ e β di 4.608 elementi propri del ramo, block_norm.weight e
block_norm.bias, in AdamW senza weight decay come le altre norm apprese) oppure "pre-shuffle" (LayerNorm per patch, poi
2×2, come i rami dei formati precedenti). I formati precedenti sono sempre "pre-shuffle". I checkpoint registrano
l'ordine in vl_config.json e load_adapter rifiuta un ordine diverso; i pesi iniziali devono avere lo stesso ordine della
config (verifica_inizializzazione), senza esenzioni.
**Formato F1/7** (`limite-vl-f1/7`, coda del collator, scheda §27.4): come F1/6, più `coda`, le posizioni della coda di
padding (PackedCollator): "nuova" (il default dal 2026-12-08: con un esempio per riga proseguono, nessuna maschera
densa) oppure "storica" (ripartono da 0, come in tutti i run registrati; per i confronti stretti con quelli). I formati
precedenti usano sempre la coda storica, l'unica del collator fino al 50b1afa (coda_del_collator). Il manifest registra
la coda effettiva in `coda_collator`. Facoltativo `diagnostica_tensori_ogni_passi` (intero >= 0, presente solo se la
ricetta lo dichiara): cadenza delle statistiche per tensore di passi.jsonl, cioè norme dei gradienti prima del clipping,
copia dei pesi prima di opt.step() e norme dell'aggiornamento dopo. Assente o 1 a ogni passo, come nei formati
precedenti; 0 mai; N > 1 ai passi assoluti con (passo + 1) % N == 0, anche dopo una ripresa (diagnostica_al_passo). Nei
passi senza misura le quattro chiavi restano nella riga con valore null; loss, clipping, ottimizzatore, schedule,
registri, checkpoint e valutazioni non cambiano. Il manifest della ricetta e l'esito registrano la cadenza effettiva.
Facoltativo `prodotti_proiettori` (solo "bf16", presente solo se la ricetta chiede la precisione mista; assente = "fp32",
il percorso storico): con `vision_precision` "bf16" è la precisione mista del collaudo 32264 (scheda §26), cioè SigLIP2
congelato in BF16 e prodotti bf16 di fc1 e fc2 del principale e dei rami con pesi master, bias, accumulo e uscita float32
(modeling.set_projector_matmul, applicato da modello_reale alla costruzione). Le valutazioni del run seguono la
convenzione delle valutazioni scientifiche: encoder BF16 (la torre del run), prodotti dei proiettori fp32 e
`generazione_batch` 1 (prodotti_in_valutazione); il modo del training torna all'uscita della generazione, prima del
backward successivo. addestra verifica il modo prima del primo passo, dopo ogni valutazione e in ogni passo, dai forward
di fc1 e fc2 (sonda_prodotti), e lo scrive nella riga di passi.jsonl; le valutazioni registrano i forward fp32. Senza il
campo nulla cambia: niente sonda, nessuna chiave in più in passi.jsonl e valutazioni.jsonl.
Nella config piatta il campo facoltativo `loss` ammette solo "supervised_chunked_ce". Se manca si usa "chunked_ce".
La ricetta indica sempre la funzione in `addestramento.loss`. La scelta vale per ogni microbatch del run.
Facoltativo `esempi_per_microbatch` (intero, presente solo se la ricetta lo dichiara; assente = un solo forward e
backward per passo, il percorso storico): passo accumulato su un batch effettivo di `esempi_per_passo` esempi (B32A del
collaudo 32264 con 32 e 16). La capacità deve essere minore di esempi_per_passo e suo divisore (ricetta.microbatch_ammesso).
Ogni passo parte dai lotti del piano: esempi preparati una volta, posizioni ordinate in modo stabile per lunghezza della
sequenza multimodale con la posizione come spareggio, microbatch consecutivi di `esempi_per_microbatch` (il primo coi
più corti), ciascuno collato col proprio padding e nell'ordine originale al suo interno (train_utils.dividi_microbatch);
un lotto finale più corto ha meno microbatch, nessuno vuoto. Per il microbatch i, t_i = posizioni con labels[:, 1:] !=
IGNORE (denominatore di entrambe le loss). Il backward di loss_i · t_i / T (T = somma dei t_i del passo) segue il forward
dello stesso microbatch, prima del successivo. La loss del passo è la stessa media pesata, cioè la loss del lotto
fisico. Con T = 0 pesi e loss sono 0 (train_utils.pesi_accumulo). Clipping globale, NorMuon e AdamW,
schedule e azzeramento dei gradienti una volta per passo; nei passi della cadenza le norme per tensore misurano i
gradienti accumulati prima del clipping e l'aggiornamento complessivo. Warmup, schedule, checkpoint, valutazioni e
cadenza contano i passi del piano, cioè gli aggiornamenti; consumati.tsv resta nell'ordine del piano (il riordino vale
solo dentro il passo). passi.jsonl ha una riga per aggiornamento, con esempi e token dell'intero lotto, più
`token_supervisionati` (T) e `microbatch` (posizioni nel lotto, esempi, lunghezza col padding, t_i, peso e loss di
ciascuno, nell'ordine di esecuzione). Un'interruzione fra due microbatch lascia il passo incompleto e senza tracce nei
registri: i checkpoint si scrivono solo dopo l'aggiornamento e l'azzeramento, quindi senza gradienti accumulati, e la
ripresa riparte dall'ultimo checkpoint rifacendo l'intero passo. Il manifest registra la scelta in `microbatch`, l'esito
i passi per numero di microbatch.
In ogni formato i gruppi effettivi dell'ottimizzatore si controllano dopo la costruzione: ogni tensore addestrabile
compare in esattamente un gruppo, nessun altro tensore vi compare e γ e β stanno in AdamW con weight decay zero
(gruppi_effettivi).

Il training scrive manifest-<job>.json ed esito-<job>.json nella cartella del run. Su Lagrange solo in un job GPU
(inizializzazione e verifica della ricetta in job CPU); le funzioni si provano su CPU in tests/test_pilota1_addestramento.py e
tests/test_ricetta.py.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import platform
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from limite_vl import caricamento, f1_dati  # noqa: E402
from limite_vl import piano as piani  # noqa: E402
from limite_vl import pilota1_dati as dati  # noqa: E402
from limite_vl import provenance  # noqa: E402
from limite_vl import ricetta as ricette  # noqa: E402
from limite_vl import train_utils  # noqa: E402
# Blocchi, norm apprese, pesi, precisione e GPU dal percorso comune; vl_config e controlla_modello restano anche nomi
# del trainer per i collaudi e i test che costruiscono il modello da sé.
from limite_vl.caricamento import (BLOCCHI_DECODER, BLOCCHI_ENCODER, controlla_modello, gpu, norm_adapter,  # noqa: E402,F401
                                   pesi, precisione_effettiva, vl_config)
from limite_vl.collator import CODA_NUOVA, CODA_STORICA, CODE, PackedCollator  # noqa: E402
from limite_vl.f1_dati import FILE_INSIEMI, verifica_file_insiemi  # noqa: E402,F401
from limite_vl.processing import IGNORE, IMAGE_PAD_ID  # noqa: E402

FORMATO_CONFIG = "pilota1-addestramento/1"
FORMATO_F1 = "limite-vl-f1/1"
FORMATO_F1_2 = "limite-vl-f1/2"
FORMATO_F1_3 = "limite-vl-f1/3"
FORMATO_F1_4 = "limite-vl-f1/4"
FORMATO_F1_5 = "limite-vl-f1/5"
FORMATO_F1_6 = "limite-vl-f1/6"
FORMATO_F1_7 = "limite-vl-f1/7"
CONFIG = {  # chiave -> tipo; tutte obbligatorie, nessuna in più
    "formato": str, "encoder": str, "seme": int, "epoche": int, "esempi_per_passo": int, "lr": float,
    "warmup_passi": int, "schedule": str, "betas": list, "eps": float, "weight_decay": float, "grad_clip": float,
    "contratto": str, "risoluzione": str, "vision_precision": str, "projector_input_norm": str,
    "checkpoint_ogni_passi": int, "max_nuovi_token": int, "generazione_batch": int, "valuta_sviluppo_alla_fine": bool}
CONFIG_F1 = {**{k: v for k, v in CONFIG.items() if k != "valuta_sviluppo_alla_fine"},
             "valuta_ai_passi": list, "valutazioni_intermedie": list, "valutazioni_finali": list}
# limite-vl-f1/2: come F1, più l'ottimizzatore e i pesi iniziali. lr, betas, eps e weight_decay restano quelli di
# AdamW, che nel ramo NorMuon ottimizza i tensori non elencati in ottimizzatore.normuon.tensori.
CONFIG_F1_2 = {**CONFIG_F1, "ottimizzatore": dict, "inizializzazione": dict}
# limite-vl-f1/3: come F1/2, più il blocco di SigLIP2 che alimenta il proiettore (scheda §15).
CONFIG_F1_3 = {**CONFIG_F1_2, "vision_feature_block": int}
# limite-vl-f1/4: come F1/3, più i rami ausiliari (scheda §18).
CONFIG_F1_4 = {**CONFIG_F1_3, "rami_ausiliari": list}
# limite-vl-f1/5: come F1/4, più la modalità della somma nei punti di reiniezione (scheda §21).
CONFIG_F1_5 = {**CONFIG_F1_4, "reiniezione": str}
# limite-vl-f1/6: come F1/5, più l'ordine della norm nei rami ausiliari (scheda §23).
CONFIG_F1_6 = {**CONFIG_F1_5, "norma_rami": str}
# limite-vl-f1/7: come F1/6, più la coda del collator (scheda §27.4).
CONFIG_F1_7 = {**CONFIG_F1_6, "coda": str}
SCHEMI = {FORMATO_CONFIG: CONFIG, FORMATO_F1: CONFIG_F1, FORMATO_F1_2: CONFIG_F1_2, FORMATO_F1_3: CONFIG_F1_3,
          FORMATO_F1_4: CONFIG_F1_4, FORMATO_F1_5: CONFIG_F1_5, FORMATO_F1_6: CONFIG_F1_6, FORMATO_F1_7: CONFIG_F1_7}
FORMATI_F1 = (FORMATO_F1, FORMATO_F1_2, FORMATO_F1_3, FORMATO_F1_4, FORMATO_F1_5, FORMATO_F1_6, FORMATO_F1_7)
FORMATI_INIZIALIZZAZIONE = (FORMATO_F1_2, FORMATO_F1_3, FORMATO_F1_4, FORMATO_F1_5,
                            FORMATO_F1_6, FORMATO_F1_7)  # ottimizzatore, pesi iniziali, ordine
FORMATI_BLOCCO = (FORMATO_F1_3, FORMATO_F1_4, FORMATO_F1_5, FORMATO_F1_6,
                  FORMATO_F1_7)  # vision_feature_block nella config
FORMATI_RAMI = (FORMATO_F1_4, FORMATO_F1_5, FORMATO_F1_6, FORMATO_F1_7)  # rami_ausiliari nella config
FORMATI_REINIEZIONE = (FORMATO_F1_5, FORMATO_F1_6, FORMATO_F1_7)  # reiniezione nella config
FORMATI_NORMA_RAMI = (FORMATO_F1_6, FORMATO_F1_7)  # norma_rami nella config
FORMATI_CODA = (FORMATO_F1_7,)  # coda nella config; negli altri formati la storica (coda_del_collator)
# Campo facoltativo di limite-vl-f1/7: cadenza delle statistiche per tensore di passi.jsonl (diagnostica_tensori).
DIAGNOSTICA_TENSORI = "diagnostica_tensori_ogni_passi"
FORMATI_DIAGNOSTICA = (FORMATO_F1_7,)
CHIAVI_DIAGNOSTICA = ("norme_gradiente_tensori", "norma_aggiornamento_tensori", "norma_pesi_prima_tensori",
                      "aggiornamento_relativo_tensori")  # in passi.jsonl: null nei passi senza misura
# Campo facoltativo di limite-vl-f1/7: prodotti dei proiettori nel training (precisione mista, scheda §26, job 32264).
PRODOTTI_PROIETTORI = "prodotti_proiettori"
FORMATI_PRODOTTI = (FORMATO_F1_7,)
PRODOTTI_STORICI = "fp32"  # campo assente: set_projector_matmul non chiamato, come in tutti i run registrati
PRODOTTI_MISTI = ("bf16",)  # valori ammessi del campo
# Convenzione delle valutazioni scientifiche del run misto: encoder BF16 (la torre del run), prodotti dei proiettori
# fp32, generazione_batch 1 (controllato da valida_config).
PRODOTTI_VALUTAZIONE = "fp32"
# Campo facoltativo di limite-vl-f1/7: capacità del microbatch del passo accumulato (batch effettivo esempi_per_passo
# diviso in microbatch ordinati per lunghezza, gradienti pesati sui token supervisionati). Assente: un solo forward e
# backward per passo, il percorso storico.
MICROBATCH = "esempi_per_microbatch"
FORMATI_MICROBATCH = (FORMATO_F1_7,)
PRECISIONI_ENCODER = ("fp32", "tf32", "bf16")  # vision_precision ammesse
OTTIMIZZATORI = ("adamw", "normuon")
CAMPI_NORMUON = {"tensori": list, "lr": float, "momentum": float, "beta2": float, "weight_decay": float, "reduce": str,
                 "shape_lr_mult": bool}
CAMPI_INIZIALIZZAZIONE = {"adapter_sha256": str, "origine": str}
ENCODER = ("siglip2", "kanana-medium", "kanana-tiny")
SCHEDULE = ("costante", "coseno")
CHECKPOINT_DIR = "checkpoint"
ULTIMO = "ULTIMO"


# ---------------------------------------------------------------- config e dati

def carica_config(path: Path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    return valida_config(cfg)


def valida_config(cfg: dict) -> dict:
    schema = SCHEMI.get(cfg.get("formato"))
    if schema is None:
        raise ValueError(f"config: formato {cfg.get('formato')!r}, atteso uno di {sorted(SCHEMI)}")
    opzionali = {**({DIAGNOSTICA_TENSORI: int} if cfg["formato"] in FORMATI_DIAGNOSTICA else {}),
                 **({PRODOTTI_PROIETTORI: str} if cfg["formato"] in FORMATI_PRODOTTI else {}),
                 **({"loss": str, **ricette.OPZIONALI["modello"]} if cfg["formato"] == FORMATO_F1_7 else {}),
                 **({MICROBATCH: int} if cfg["formato"] in FORMATI_MICROBATCH else {})}
    missing, extra = sorted(set(schema) - set(cfg)), sorted(set(cfg) - set(schema) - set(opzionali))
    if missing or extra:
        raise ValueError(f"config: mancano {missing}, in più {extra}")
    schema = {**schema, **{k: t for k, t in opzionali.items() if k in cfg}}
    for k, t in schema.items():
        ok = isinstance(cfg[k], (int, float)) and not isinstance(cfg[k], bool) if t is float else isinstance(cfg[k], t)
        if t is int and isinstance(cfg[k], bool):
            ok = False
        if not ok:
            raise ValueError(f"config: {k}={cfg[k]!r} non è {t.__name__}")
    ricette.controlla_memoria(cfg)
    from limite_vl.modeling import PROJECTOR_NORMS

    checks = {"formato": cfg["formato"] in SCHEMI, "encoder": cfg["encoder"] in ENCODER,
              "schedule": cfg["schedule"] in SCHEDULE, "contratto": cfg["contratto"] in dati.CONTRATTI,
              "risoluzione": cfg["risoluzione"] == "nativa", "vision_precision": cfg["vision_precision"] in PRECISIONI_ENCODER,
              "projector_input_norm": cfg["projector_input_norm"] in PROJECTOR_NORMS,
              "betas": len(cfg["betas"]) == 2, "epoche": cfg["epoche"] >= 1, "esempi_per_passo": cfg["esempi_per_passo"] >= 1,
              "checkpoint_ogni_passi": cfg["checkpoint_ogni_passi"] >= 1, "lr": cfg["lr"] > 0}
    if cfg["formato"] in FORMATI_F1:
        steps = cfg["valuta_ai_passi"]
        known = set(f1_dati.PACCHETTI_F1) | set(f1_dati.PACCHETTI_PILOTA)
        checks["valuta_ai_passi"] = (all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in steps)
                                     and steps == sorted(set(steps)))
        for k in ("valutazioni_intermedie", "valutazioni_finali"):
            checks[k] = (all(x in known for x in cfg[k]) and len(set(cfg[k])) == len(cfg[k]))
    if cfg["formato"] in FORMATI_INIZIALIZZAZIONE:
        checks.update(_controlli_ottimizzatore(cfg["ottimizzatore"]))
        ini = cfg["inizializzazione"]
        checks["inizializzazione"] = (set(ini) == set(CAMPI_INIZIALIZZAZIONE)
                                      and all(isinstance(ini[k], t) for k, t in CAMPI_INIZIALIZZAZIONE.items())
                                      and len(ini["adapter_sha256"]) == 64
                                      and set(ini["adapter_sha256"]) <= set("0123456789abcdef"))
    if cfg["formato"] in FORMATI_BLOCCO:
        checks["vision_feature_block"] = (cfg["encoder"] in BLOCCHI_ENCODER
                                          and 0 <= cfg["vision_feature_block"] < BLOCCHI_ENCODER[cfg["encoder"]])
    if cfg["formato"] in FORMATI_RAMI:
        checks.update(_controlli_rami(cfg) if checks["vision_feature_block"] else {"rami_ausiliari": False})
    if cfg["formato"] in FORMATI_REINIEZIONE:
        from limite_vl.modeling import AUX_INPUT, AUX_REINJECTION

        reiniettati = checks["rami_ausiliari"] and any(
            r.get("inserimento") != AUX_INPUT for r in cfg["rami_ausiliari"] if isinstance(r, dict))
        checks["reiniezione"] = cfg["reiniezione"] in AUX_REINJECTION and (cfg["reiniezione"] == "diretta" or reiniettati)
    if cfg["formato"] in FORMATI_NORMA_RAMI:
        from limite_vl.modeling import AUX_NORM_ORDERS

        checks["norma_rami"] = cfg["norma_rami"] in AUX_NORM_ORDERS
    if cfg["formato"] in FORMATI_CODA:
        checks["coda"] = cfg["coda"] in CODE
    if DIAGNOSTICA_TENSORI in cfg:
        checks[DIAGNOSTICA_TENSORI] = cfg[DIAGNOSTICA_TENSORI] >= 0
    if "loss" in cfg:
        checks["loss"] = cfg["loss"] == ricette.LOSS_SUPERVISIONATA
    if PRODOTTI_PROIETTORI in cfg:  # precisione mista: encoder BF16 e valutazioni a batch 1
        checks[PRODOTTI_PROIETTORI] = (cfg[PRODOTTI_PROIETTORI] in PRODOTTI_MISTI and cfg["vision_precision"] == "bf16"
                                       and cfg["generazione_batch"] == 1)
    if MICROBATCH in cfg:  # almeno due microbatch pieni per lotto pieno; uno solo è il percorso storico, senza campo
        checks[MICROBATCH] = ricette.microbatch_ammesso(cfg["esempi_per_passo"], cfg[MICROBATCH])
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        raise ValueError(f"config: valori non ammessi per {bad}")
    return cfg


def matrici_adapter(rami, memoria=(), xy=False) -> list[str]:
    """Nomi delle matrici dell'adapter (proiettore e rami ausiliari), nell'ordine dei moduli."""
    from limite_vl.modeling import aux_spec

    names = ["projector.fc1.weight", "projector.fc2.weight"]
    for block, _ in aux_spec(rami):
        names += [f"aux_projectors.{block}.fc1.weight", f"aux_projectors.{block}.fc2.weight"]
    names.extend(f"readers.{site}.{s}.weight" for site in memoria for s in ("qkvou" if xy else "qkvo"))
    return names


def _controlli_rami(cfg: dict) -> dict[str, bool]:
    """limite-vl-f1/4: rami ausiliari validi per l'encoder (blocchi entro quello del principale) e per Violetto
    (inserimenti entro BLOCCHI_DECODER); con NorMuon, tensori = tutte e sole le matrici dell'adapter."""
    from limite_vl.modeling import aux_spec

    blocks = BLOCCHI_ENCODER[cfg["encoder"]]
    main = None if cfg["vision_feature_block"] == blocks - 1 else cfg["vision_feature_block"]
    try:
        aux_spec(cfg["rami_ausiliari"], blocks, main, BLOCCHI_DECODER)
    except ValueError:
        return {"rami_ausiliari": False}
    out = {"rami_ausiliari": True}
    if cfg["ottimizzatore"].get("tipo") == "normuon" and isinstance(cfg["ottimizzatore"].get("normuon"), dict):
        out["normuon_sulle_matrici"] = (sorted(cfg["ottimizzatore"]["normuon"].get("tensori", []))
                                        == sorted(matrici_adapter(cfg["rami_ausiliari"], cfg.get("memoria",()), cfg.get("coordinate_chiavi"))))
    return out


def _controlli_ottimizzatore(spec: dict) -> dict[str, bool]:
    """Blocco `ottimizzatore` di limite-vl-f1/2: {"tipo": "adamw"} oppure {"tipo": "normuon", "normuon": {...}} con
    tutte e sole le chiavi di CAMPI_NORMUON."""
    tipo = spec.get("tipo")
    out = {"ottimizzatore.tipo": tipo in OTTIMIZZATORI,
           "ottimizzatore.chiavi": set(spec) == ({"tipo"} if tipo == "adamw" else {"tipo", "normuon"})}
    if tipo == "normuon" and isinstance(spec.get("normuon"), dict):
        nm = spec["normuon"]
        typed = set(nm) == set(CAMPI_NORMUON) and all(
            (isinstance(nm[k], (int, float)) and not isinstance(nm[k], bool)) if t is float else isinstance(nm[k], t)
            for k, t in CAMPI_NORMUON.items())
        out["ottimizzatore.normuon"] = typed and (
            nm["lr"] > 0 and 0 <= nm["momentum"] < 1 and 0 <= nm["beta2"] < 1 and nm["weight_decay"] >= 0
            and nm["reduce"] in ("auto", "cols", "rows") and len(nm["tensori"]) > 0
            and len(set(nm["tensori"])) == len(nm["tensori"]) and all(isinstance(x, str) for x in nm["tensori"]))
    elif tipo == "normuon":
        out["ottimizzatore.normuon"] = False
    return out


def lr_lambda(cfg: dict, total: int):
    warm = cfg["warmup_passi"]

    def f(step: int) -> float:
        if warm and step < warm:
            return (step + 1) / warm
        if cfg["schedule"] == "costante":
            return 1.0
        progress = (step - warm) / max(1, total - warm)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return f


class OttimizzatoreComposto:
    """Più ottimizzatori torch avanzati insieme a ogni passo (ramo NorMuon: NorMuon sulle matrici, AdamW sul resto).
    state_dict e load_state_dict per nome: una ripresa recupera lo stato di tutti."""

    def __init__(self, ottimizzatori: dict[str, torch.optim.Optimizer]):
        self.ottimizzatori = dict(ottimizzatori)

    @property
    def param_groups(self) -> list[dict]:
        return [g for o in self.ottimizzatori.values() for g in o.param_groups]

    def step(self) -> None:
        for o in self.ottimizzatori.values():
            o.step()

    def zero_grad(self, set_to_none: bool = True) -> None:
        for o in self.ottimizzatori.values():
            o.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict:
        return {"composto": {k: o.state_dict() for k, o in self.ottimizzatori.items()}}

    def load_state_dict(self, state: dict) -> None:
        parts = state.get("composto") if isinstance(state, dict) else None
        if not isinstance(parts, dict) or set(parts) != set(self.ottimizzatori):
            raise ValueError(f"stato dell'ottimizzatore con parti {sorted(parts or [])}, attese {sorted(self.ottimizzatori)}")
        for k, o in self.ottimizzatori.items():
            o.load_state_dict(parts[k])


class ScheduleComposto:
    """Una LambdaLR per ottimizzatore, con la stessa funzione: stessa forma della schedule per tutti i gruppi."""

    def __init__(self, schedule: dict[str, torch.optim.lr_scheduler.LambdaLR]):
        self.schedule = dict(schedule)

    def step(self) -> None:
        for s in self.schedule.values():
            s.step()

    def state_dict(self) -> dict:
        return {"composto": {k: s.state_dict() for k, s in self.schedule.items()}}

    def load_state_dict(self, state: dict) -> None:
        parts = state.get("composto") if isinstance(state, dict) else None
        if not isinstance(parts, dict) or set(parts) != set(self.schedule):
            raise ValueError(f"stato della schedule con parti {sorted(parts or [])}, attese {sorted(self.schedule)}")
        for k, s in self.schedule.items():
            s.load_state_dict(parts[k])


def gruppi_ottimizzatore(cfg: dict, trainable: list[tuple[str, torch.nn.Parameter]]) -> dict[str, str]:
    """nome del tensore -> ottimizzatore ("adamw" o "normuon"). Senza blocco `ottimizzatore` (formati precedenti) tutto
    in AdamW. Ogni tensore addestrabile compare esattamente una volta; i tensori di NorMuon devono essere matrici
    addestrabili e presenti per nome."""
    spec = cfg.get("ottimizzatore", {"tipo": "adamw"})
    names = [n for n, _ in trainable]
    if len({id(p) for _,p in trainable})!=len(names) or any(p.dtype!=torch.float32 for _,p in trainable):
        raise RuntimeError("identità o master dei tensori addestrabili")
    if len(set(names)) != len(names):
        raise RuntimeError(f"tensori addestrabili con nomi ripetuti: {names}")
    if spec["tipo"] == "adamw":
        return {n: "adamw" for n in names}
    muon = spec["normuon"]["tensori"]
    shapes = {n: tuple(p.shape) for n, p in trainable}
    unknown = sorted(set(muon) - set(names))
    not_2d = sorted(n for n in muon if n in shapes and len(shapes[n]) != 2)
    if unknown or not_2d or len(set(muon)) != len(muon):
        raise RuntimeError(f"tensori di NorMuon non validi: sconosciuti {unknown}, non 2D {not_2d}, elenco {muon}")
    out = {n: ("normuon" if n in set(muon) else "adamw") for n in names}
    if sorted(out) != sorted(names) or sum(v == "normuon" for v in out.values()) != len(muon):
        raise RuntimeError("assegnazione dei tensori agli ottimizzatori incoerente")
    if "fase" in cfg:
        for n in names:
            if n.startswith(("language_model.", "vision.")):
                if n in muon:
                    raise ValueError("NorMuon riservato ai collegamenti")
                out[n] = "violetto" if n.startswith("language_model.") else "siglip2"
    return out


def costruisci_ottimizzatore(cfg: dict, trainable: list[tuple[str, torch.nn.Parameter]], total: int, device):
    """(ottimizzatore, schedule, assegnazione). Solo AdamW: torch.optim.AdamW e LambdaLR come nei run precedenti, con lo
    stesso formato del checkpoint. Con NorMuon: NorMuon sulle matrici elencate, AdamW (stessi lr, betas, eps, weight
    decay e fused del ramo AdamW) sugli altri tensori, una LambdaLR per ottimizzatore con la stessa funzione."""
    groups = gruppi_ottimizzatore(cfg, trainable)
    fused = torch.device(device).type == "cuda"
    adam_kw = dict(lr=cfg["lr"], betas=tuple(cfg["betas"]), eps=cfg["eps"], weight_decay=cfg["weight_decay"], fused=fused)
    cal = cfg.get("numerica",{}).get("calendario")
    if cal and (cfg["warmup_passi"]!=cal["comuni"] or total!=cal["totale"]):
        raise ValueError("calendario comune incoerente")
    lam = lr_lambda(cfg, total)
    norms = set(norm_adapter(n for n, _ in trainable))

    def adam_params(names_ok) -> list:
        """Parametri di AdamW: un gruppo come nei run precedenti, più uno con weight decay zero per γ e β."""
        rest = [p for n, p in trainable if names_ok(n) and n not in norms]
        gb = [p for n, p in trainable if names_ok(n) and n in norms]
        return [{"params": rest}, {"params": gb, "weight_decay": 0.0}] if gb else rest

    if all(v == "adamw" for v in groups.values()):
        opt = torch.optim.AdamW(adam_params(lambda n: True), **adam_kw)
        gruppi_effettivi(opt, trainable, groups)
        return opt, torch.optim.lr_scheduler.LambdaLR(opt, lam), groups
    from limite_vl.optim.normuon import NorMuon
    from limite_vl.architetture import politica

    nm = cfg["ottimizzatore"]["normuon"]
    by_name = dict(trainable)
    muon = NorMuon([by_name[n] for n in nm["tensori"]], lr=nm["lr"], momentum=nm["momentum"], beta2=nm["beta2"],
                   weight_decay=nm["weight_decay"], reduce=nm["reduce"], shape_lr_mult=nm["shape_lr_mult"],
                   politica=politica(cfg))
    adam = torch.optim.AdamW(adam_params(lambda n: groups[n] == "adamw"), **adam_kw)
    parts = {"normuon": muon, "adamw": adam}
    funzioni = {"normuon": lam, "adamw": lam}
    for base in ("violetto", "siglip2"):
        if base in groups.values():
            lr, durata = cfg["basi"][base]
            parts[base] = torch.optim.AdamW([p for n, p in trainable if groups[n] == base], **dict(adam_kw, lr=lr))
            cal = cfg.get("numerica",{}).get("calendario")
            if cal:
                durata = cal["totale"]
                if base=="siglip2":
                    durata = cal.get("durata_torre", durata-cal["bivio"])
                salita = cal["torre" if base=="siglip2" else "comuni"]
                funzioni[base] = lr_lambda(dict(cfg,warmup_passi=salita),durata)
            else:
                funzioni[base] = lr_lambda(cfg, durata)
    opt = OttimizzatoreComposto(parts)
    sched = ScheduleComposto({k: torch.optim.lr_scheduler.LambdaLR(o, funzioni[k]) for k, o in parts.items()})
    gruppi_effettivi(opt, trainable, groups)
    return opt, sched, groups


def gruppi_effettivi(opt, trainable: list[tuple[str, torch.nn.Parameter]], groups: dict[str, str] | None = None) -> dict:
    """Dai param_groups effettivi di ogni ottimizzatore: ogni tensore addestrabile compare in esattamente un gruppo,
    nessun altro tensore compare, (con groups) ciascuno sta nell'ottimizzatore assegnato e γ e β delle norm apprese
    (norm_adapter) stanno in AdamW con weight decay zero. RuntimeError altrimenti."""
    parts = opt.ottimizzatori if isinstance(opt, OttimizzatoreComposto) else {"adamw": opt}
    by_id = {id(p): n for n, p in trainable}
    seen: dict[int, int] = {}
    per: dict[str, list[str]] = {}
    wd: dict[str, float] = {}
    foreign = 0
    for key, o in parts.items():
        names = []
        for g in o.param_groups:
            for p in g["params"]:
                seen[id(p)] = seen.get(id(p), 0) + 1
                if id(p) in by_id:
                    names.append(by_id[id(p)])
                    wd[by_id[id(p)]] = float(g.get("weight_decay", 0.0))
                else:
                    foreign += 1
        per[key] = names
    out = {"tensori_addestrabili": len(by_id), "occorrenze": sum(seen.values()),
           "per_ottimizzatore": {k: len(v) for k, v in per.items()},
           "elementi_per_ottimizzatore": {k: sum(p.numel() for n, p in trainable if n in set(v)) for k, v in per.items()},
           "ripetuti": sorted(by_id[i] for i, c in seen.items() if c > 1 and i in by_id),
           "mancanti": sorted(n for i, n in by_id.items() if i not in seen), "estranei": foreign,
           "fuori_posto": sorted(n for k, v in per.items() for n in v if groups is not None and groups.get(n) != k),
           "weight_decay_per_tensore": wd}
    norms = norm_adapter(n for n, _ in trainable)
    out["norm_apprese"] = {n: {"ottimizzatore": next((k for k, v in per.items() if n in v), None), "weight_decay": wd.get(n)}
                           for n in norms}
    out["norm_apprese_in_adamw_senza_weight_decay"] = all(
        v["ottimizzatore"] == "adamw" and v["weight_decay"] == 0.0 for v in out["norm_apprese"].values())
    out["una_volta"] = (not out["ripetuti"] and not out["mancanti"] and not foreign and not out["fuori_posto"]
                        and out["occorrenze"] == len(by_id) == len(trainable)
                        and out["norm_apprese_in_adamw_senza_weight_decay"])
    if not out["una_volta"]:
        raise RuntimeError(f"gruppi effettivi dell'ottimizzatore non validi: {out}")
    return out


def lr_per_tensore(opt, trainable: list[tuple[str, torch.nn.Parameter]]) -> dict[str, float]:
    """Learning rate del gruppo che contiene ciascun tensore, al passo corrente (dopo la schedule)."""
    by_id = {id(p): g["lr"] for g in opt.param_groups for p in g["params"]}
    return {n: float(by_id[id(p)]) for n, p in trainable}


def descrivi_gruppi(opt, trainable: list[tuple[str, torch.nn.Parameter]], groups: dict[str, str]) -> list[dict]:
    """Gruppi effettivi: ottimizzatore, nome, forma, numero di elementi e iperparametri del gruppo di ogni tensore."""
    by_id = {}
    for g in opt.param_groups:
        hyper = {k: (list(v) if isinstance(v, tuple) else v) for k, v in g.items() if k != "params"}
        for p in g["params"]:
            by_id[id(p)] = hyper
    return [{"tensore": n, "ottimizzatore": groups[n], "forma": list(p.shape), "elementi": p.numel(),
             "dtype": str(p.dtype), "iperparametri": by_id[id(p)]} for n, p in trainable]


def coda_del_collator(cfg: dict) -> str:
    """Coda del collator per la config: quella dichiarata nei formati con `coda` (limite-vl-f1/7); negli altri la
    storica, l'unica del collator fino al 50b1afa e quindi quella dei run registrati con quei formati (scheda §27.4)."""
    return cfg["coda"] if cfg["formato"] in FORMATI_CODA else CODA_STORICA


def diagnostica_tensori(cfg: dict) -> int:
    """Cadenza delle statistiche per tensore: il campo facoltativo di limite-vl-f1/7 se c'è, altrimenti 1 (a ogni passo,
    come in tutti i run registrati)."""
    return cfg.get(DIAGNOSTICA_TENSORI, 1)


def diagnostica_al_passo(ogni: int, passo: int) -> bool:
    """Statistiche per tensore al passo assoluto `passo` (da zero, quindi dopo passo + 1 passi completati): mai con
    ogni == 0, altrimenti quando (passo + 1) % ogni == 0; con ogni == 1 a ogni passo. Il passo è quello del piano,
    quindi una ripresa conserva la cadenza del run continuo."""
    return ogni > 0 and (passo + 1) % ogni == 0


def esempi_per_microbatch(cfg: dict) -> int | None:
    """Capacità del microbatch del passo accumulato: il campo facoltativo di limite-vl-f1/7 se c'è, altrimenti None (un
    solo forward e backward per passo, il percorso di tutti i run registrati)."""
    return cfg.get(MICROBATCH)


def prodotti_proiettori(cfg: dict) -> str:
    """Prodotti dei proiettori nel training: il campo facoltativo di limite-vl-f1/7 se c'è ("bf16"), altrimenti "fp32",
    il percorso storico di tutti i run registrati."""
    return cfg.get(PRODOTTI_PROIETTORI, PRODOTTI_STORICI)


def applica_prodotti(cfg: dict, model) -> str:
    """Modo dei prodotti del training sul modello appena costruito (modello_reale): set_projector_matmul("bf16") per la
    precisione mista, niente per il percorso storico. Restituisce il modo effettivo del modello."""
    modo = prodotti_proiettori(cfg)
    if modo != PRODOTTI_STORICI:
        model.set_projector_matmul(modo)
    return model.projector_matmul


@contextlib.contextmanager
def sonda_prodotti(model):
    """Forward di fc1 e fc2 dei proiettori (principale e rami) contati per modo dei prodotti (ProjectorLinear.matmul)
    letto al momento del forward: la precisione usata dal modello, non quella dichiarata. Hook tolti all'uscita."""
    visti: dict[str, int] = {}

    def conta(module, args) -> None:
        visti[module.matmul] = visti.get(module.matmul, 0) + 1

    hooks = [m.register_forward_pre_hook(conta) for p in model.projector_modules().values() for m in (p.fc1, p.fc2)]
    hooks.extend(getattr(r,s).register_forward_pre_hook(conta)
                 for r in getattr(model,"readers",{}).values() for s in r.prodotti)
    try:
        yield visti
    finally:
        for h in hooks:
            h.remove()


@contextlib.contextmanager
def prodotti_in_valutazione(model, cfg: dict):
    """Generazione di un run in precisione mista con la convenzione delle valutazioni scientifiche: la torre BF16 del run,
    prodotti dei proiettori PRODOTTI_VALUTAZIONE (fp32), batch 1 (valida_config). All'uscita, anche dopo un'eccezione,
    torna il modo precedente (quello del training), prima del backward successivo. Restituisce i forward di fc1 e fc2
    per modo (sonda_prodotti). Per i run storici non tocca il modello e restituisce None."""
    if prodotti_proiettori(cfg) == PRODOTTI_STORICI:
        yield None
        return
    prima = model.projector_matmul
    model.set_projector_matmul(PRODOTTI_VALUTAZIONE)
    try:
        with sonda_prodotti(model) as visti:
            yield visti
    finally:
        model.set_projector_matmul(prima)


def precisione_attesa(cfg: dict, strati) -> dict:
    """precisione_effettiva attesa dalla config: torre BF16 solo con vision_precision "bf16", prodotti della config in
    ogni strato, adapter float32."""
    modo = prodotti_proiettori(cfg)
    return {"encoder_pesi": ["torch.bfloat16" if cfg["vision_precision"] == "bf16" else "torch.float32"],
            "encoder_calcolo": cfg["vision_precision"], "prodotti_proiettori": modo,
            "prodotti_strati": dict.fromkeys(strati, modo), "adapter": ["torch.float32"]}


def conteggi_cpu(examples, lotti):
    patch = [sum(len(x) for x in e.patches) for e in examples]
    celle = [n//4 for n in patch]
    visual = sum(int((e.input_ids==IMAGE_PAD_ID).sum()) for e in examples)
    utili = sum(map(len,examples))
    return dict(patch_valide=sum(patch),celle_valide=sum(celle),token_immagine=visual,
                token_testo=utili-visual-2*sum(len(e.grids) for e in examples if e.memory_start is None),
                padding=sum(b["input_ids"].numel() for b in lotti)-utili,
                denominatore=sum(int((e.labels[1:]!=IGNORE).sum()) for e in examples),
                accessi_query_cella=sum(4*n*(len(e)-e.memory_start) for e,n in zip(examples,celle)
                                          if e.memory_start is not None))


def collate(examples: list, coda: str = CODA_NUOVA) -> dict:
    """Un esempio per riga, come il passo del job 31878; `coda` del PackedCollator (il default, la nuova, vale per i
    chiamanti senza config; il training usa coda_del_collator)."""
    return PackedCollator(max(len(e) for e in examples), coda=coda)([[e] for e in examples])


def tensori_di_stato(module: torch.nn.Module, completa: bool = False) -> list[tuple[str, torch.Tensor]]:
    """Parametri e buffer persistenti (lo stato del modello, come in state_dict); con completa=True anche i buffer non
    persistenti. Quelli di Violetto (`_inference_*`) sono costanti bf16 derivate dai pesi: train() li azzera ed eval()
    li ricalcola sul dispositivo corrente, quindi dipendono dalla modalità e non sono pesi (collaudo GPU, job 31905)."""
    out = list(module.named_parameters())
    for prefix, sub in module.named_modules():
        skip = set() if completa else set(getattr(sub, "_non_persistent_buffers_set", ()))
        for name, buf in sub._buffers.items():
            if buf is not None and name not in skip:
                out.append((f"{prefix}.{name}" if prefix else name, buf))
    return out


def impronta(module: torch.nn.Module, completa: bool = False) -> dict[str, str]:
    """sha256 dei byte di ogni tensore di stato (tensori_di_stato), copiati su CPU uno alla volta: congelamento bit per
    bit dei pesi, indipendente dalla modalità train/eval. completa=True aggiunge i buffer non persistenti (diagnosi)."""
    out = {}
    for name, t in tensori_di_stato(module, completa):
        data = t.detach().to("cpu").contiguous().reshape(-1)  # anche i tensori scalari
        out[name] = hashlib.sha256(data.view(torch.uint8).numpy().tobytes() if data.numel() else b"").hexdigest()
    return out


# ---------------------------------------------------------------- checkpoint

def identita_checkpoint(run, d, model, opt):
    nomi = getattr(opt, "nomi_master", None) or {id(p):n for n,p in model.named_parameters()}
    scale = {}
    if getattr(getattr(model, "config", None), "variante", None):
        scale["variante"] = model.config.variante
    if getattr(getattr(model, "config", None), "scala_lettori", None) is not None:
        scale["scala_lettori"] = {s:r.scala for s,r in model.readers.items()}
    return {**scale, "gruppi":[[nomi[id(p)] for p in g["params"]] for g in opt.param_groups],
            "file":{str(p.relative_to(run)):provenance.sha256_file(p)
                    for p in (d/"stato.pt",d/"vl_config.json",d/"vl_adapter.safetensors",
                              run/"config.json",run/"ricetta.json",run/"piano.tsv") if p.is_file()}}


def salva_checkpoint(run: Path, model, opt, sched, step: int) -> Path:
    d = run / CHECKPOINT_DIR / f"passo-{step:06d}"
    model.save_adapter(str(d))
    torch.save({"passo": step, "ottimizzatore": opt.state_dict(), "schedule": sched.state_dict()}, d / "stato.pt")
    (d/"identita.json").write_text(json.dumps(identita_checkpoint(run,d,model,opt))+"\n")
    tmp = run / CHECKPOINT_DIR / (ULTIMO + ".tmp")
    tmp.write_text(d.name + "\n")
    os.replace(tmp, run / CHECKPOINT_DIR / ULTIMO)
    return d


def ultimo_checkpoint(run: Path) -> Path | None:
    p = run / CHECKPOINT_DIR / ULTIMO
    return run / CHECKPOINT_DIR / p.read_text().strip() if p.is_file() else None


class InterruzioneSimulata(Exception):
    """Interruzione provocata dal callback dopo_passo (prove di ripresa su CPU e nel collaudo GPU)."""


def ora() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def impronta_sintetica(digests: dict[str, str]) -> str:
    """sha256 dell'elenco ordinato (nome, sha256) di un'impronta: un solo valore per confrontare due caricamenti."""
    return hashlib.sha256("\n".join(f"{k}\t{v}" for k, v in sorted(digests.items())).encode()).hexdigest()


def allinea_passi(run: Path, start: int, batches: list[list[str]], tentativo: int) -> dict:
    """Allinea passi.jsonl all'ultimo checkpoint valido, come consumati.tsv: tiene i passi < start, che devono essere
    0..start-1, ciascuno una volta, nell'ordine e con gli esempi dei lotti; sposta gli altri (scritti dopo l'ultimo
    checkpoint da un tentativo interrotto) in passi-scartati.jsonl, col numero del tentativo che li scarta."""
    path = run / "passi.jsonl"
    rows = dati.leggi_jsonl(path) if path.is_file() else []
    kept = [r for r in rows if r["passo"] < start]
    dropped = [r for r in rows if r["passo"] >= start]
    if [r["passo"] for r in kept] != list(range(start)) or any(r["esempi"] != len(batches[r["passo"]]) for r in kept):
        raise RuntimeError(f"passi.jsonl non corrisponde ai lotti fino all'ultimo checkpoint (passo {start})")
    if dropped:
        with open(run / "passi-scartati.jsonl", "a", encoding="utf-8") as fh:
            fh.writelines(json.dumps({**r, "scartato_dal_tentativo": tentativo}) + "\n" for r in dropped)
    tmp = run / "passi.jsonl.tmp"
    tmp.write_text("".join(json.dumps(r) + "\n" for r in kept), encoding="utf-8")
    os.replace(tmp, path)
    return {"mantenuti": len(kept), "scartati": len(dropped), "passi_scartati": [r["passo"] for r in dropped]}


def riepilogo_tempi(run: Path) -> dict:
    """Tempi per tentativo (passi eseguiti, mantenuti e scartati, secondi dei passi, interrotto se manca la fine) e costo
    dei passi del run, cioè la somma dei secondi dei passi in passi.jsonl, uno per passo."""
    events = dati.leggi_jsonl(run / "tentativi.jsonl") if (run / "tentativi.jsonl").is_file() else []
    kept = dati.leggi_jsonl(run / "passi.jsonl") if (run / "passi.jsonl").is_file() else []
    dropped = dati.leggi_jsonl(run / "passi-scartati.jsonl") if (run / "passi-scartati.jsonl").is_file() else []
    attempts = {}
    for e in events:
        a = attempts.setdefault(e["tentativo"], {"tentativo": e["tentativo"], "id": e.get("id"), "interrotto": True})
        if e["evento"] == "inizio":
            a.update(inizio=e["ora"], passo_iniziale=e["passo_iniziale"])
        else:
            a.update(fine=e["ora"], passo_finale=e["passo_finale"], interrotto=False)
    for a in attempts.values():
        mine_kept = [r for r in kept if r.get("tentativo") == a["tentativo"]]
        mine_dropped = [r for r in dropped if r.get("tentativo") == a["tentativo"]]
        steps = sorted(mine_kept + mine_dropped, key=lambda r: r["passo"])
        a.update(passi_eseguiti=[r["passo"] for r in steps], passi_mantenuti=[r["passo"] for r in mine_kept],
                 passi_scartati=[r["passo"] for r in mine_dropped],
                 secondi_passi_eseguiti=round(sum(r["secondi"] for r in steps), 3),
                 secondi_passi_scartati=round(sum(r["secondi"] for r in mine_dropped), 3),
                 ultimo_passo_ora=steps[-1]["ora"] if steps else None)
    return {"tentativi": [attempts[k] for k in sorted(attempts)], "passi_del_run": len(kept),
            "secondi_passi_del_run": round(sum(r["secondi"] for r in kept), 3),
            "esempi_del_run": sum(r["esempi"] for r in kept),
            "secondi_passi_scartati": round(sum(r["secondi"] for r in dropped), 3)}


def leggi_consumati(path: Path, fino_a: int) -> list[tuple[int, str]]:
    """Righe (passo, scena) di consumati.tsv dei passi < fino_a; le altre (dopo l'ultimo checkpoint) si scartano."""
    if not path.is_file():
        return []
    rows = [(int(a), b) for a, b in (x.split("\t") for x in path.read_text(encoding="utf-8").splitlines()[1:] if x)]
    return [r for r in rows if r[0] < fino_a]


# ---------------------------------------------------------------- addestramento

def controlla_piano(pn: piani.Piano, cfg: dict, scenes: list[dict]) -> None:
    """Il piano passato ad addestra: seme, epoche ed esempi per passo della config, scene tutte fra quelle date."""
    if not isinstance(pn, piani.Piano):
        raise TypeError(f"piano di tipo {type(pn).__name__}, atteso limite_vl.piano.Piano")
    want = {"seme": cfg["seme"], "epoche": cfg["epoche"], "esempi_per_passo": cfg["esempi_per_passo"]}
    got = {k: getattr(pn, k) for k in want}
    if got != want:
        raise ValueError(f"piano con {got}, config con {want}")
    foreign = sorted(set(pn.flusso()) - {s["scena"] for s in scenes})
    if foreign:
        raise ValueError(f"piano con {len(foreign)} scene fuori dalle scene date, per esempio {foreign[:3]}")


def forward_backward(model, batch, loss_fn, modo, visti_passo, dove, peso=None, profilo=None):
    """Un microbatch del trainer comune. Nessuna modifica ai pesi."""
    mista = modo is not None
    if profilo is not None:
        profilo.fase("forward")
    with sonda_prodotti(model) if mista else contextlib.nullcontext() as visti:
        loss = model(**batch, loss_fn=loss_fn).loss
    if mista:  # modo dei prodotti visto da ogni fc1 e fc2 nel forward (il backward lo segue)
        if set(visti) != {modo}:
            raise RuntimeError(f"{dove}: prodotti dei proiettori {visti}, attesi {modo!r}")
        for k, v in visti.items():
            visti_passo[k] = visti_passo.get(k, 0) + v
    if profilo is not None:
        profilo.fase("controllo_loss")
    if not torch.isfinite(loss.detach()):
        raise FloatingPointError(f"{dove}: loss non finita")
    # backward prima del forward successivo: le attivazioni del microbatch si liberano qui
    if profilo is not None:
        profilo.fase("backward")
    (loss if peso is None else loss * peso).backward()
    return loss.detach()


def addestra(model, processor, scenes: list[dict], pngs: dict[str, bytes], cfg: dict, run: Path, device,
             log=print, riprendi: bool = False, max_passi: int | None = None, dopo_passo=None,
             tentativo_id: str | None = None, valuta=None, piano: piani.Piano | None = None,
             profilo=None, verifica_lotto=None, matrice=None, tecnico=None) -> dict:
    """Training sulle scene date (già filtrate all'addestramento). max_passi limita i passi aggiuntivi del tentativo.
    piano: il piano di consumo verificato e registrato dall'ingresso della ricetta (limite_vl.piano), consumato così
    com'è; senza piano (comandi storici) si costruisce dalla config con lo stesso costruttore (ordine e lotti). Il
    risultato registra l'identità del piano consumato e, a fine run, che consumati.tsv sia il suo flusso.
    profilo: osservatore opzionale di profilazione. Prima del reset può leggere i picchi della preparazione.
    Senza osservatore nessun evento, sincronizzazione o copia aggiuntiva.
    Un solo lotto di esempi CPU può essere pronto in anticipo. Il tokenizer lavora su un solo lotto alla volta
    e non attraversa checkpoint o valutazioni. secondi_dati misura l'attesa residua, collazione e copie incluse.
    dopo_passo(passo): chiamato dopo aver scritto il passo nei registri e prima del suo eventuale checkpoint; se solleva
    un'eccezione (InterruzioneSimulata) il tentativo si interrompe lì. Ogni chiamata è un tentativo, registrato in
    tentativi.jsonl (inizio e, se arriva in fondo, fine); passi.jsonl e consumati.tsv si allineano all'ultimo
    checkpoint valido prima di ripartire. Prima di modificare un registro, consumati.tsv si confronta col piano
    (piano.verifica_registro): fino all'ultimo checkpoint ogni riga deve essere la coppia (passo, scena) del piano nella
    stessa posizione, altrimenti la ripresa è rifiutata e i registri restano com'erano; le righe successive, scritte da
    un tentativo interrotto, si scartano. A fine tentativo l'intero registro si confronta allo stesso modo col piano.
    valuta(passo): valutazione intermedia o finale (formato F1), chiamata dopo il checkpoint dei passi di
    `valuta_ai_passi` e di quello finale; in una ripresa da uno di quei checkpoint, prima di ripartire. Deve saltare
    i pacchetti già completi; dopo la chiamata il modello torna in addestramento con l'encoder in eval.
    Statistiche per tensore (norme dei gradienti, copia dei pesi prima del passo, norme dell'aggiornamento) solo ai
    passi di diagnostica_al_passo con la cadenza della config; negli altri passi le CHIAVI_DIAGNOSTICA valgono null.
    Precisione mista (prodotti_proiettori "bf16"): il modello arriva col modo del training (modello_reale), verificato
    prima del primo passo, dopo ogni valutazione (che genera coi prodotti fp32, prodotti_in_valutazione) e in ogni passo
    dai forward di fc1 e fc2 (sonda_prodotti, scritti nella riga di passi.jsonl); un modo diverso ferma il tentativo."""
    loss_fn = {ricette.LOSS_STORICA: train_utils.chunked_ce,
               ricette.LOSS_SUPERVISIONATA: train_utils.supervised_chunked_ce}[cfg.get("loss", ricette.LOSS_STORICA)]
    if tecnico is not None:
        controlla_piano(piano, cfg, scenes)
        st = tecnico.stato
        return _ciclo(model, processor, cfg, run, device, log, piano.lotti, tecnico.start, tecnico.end,
                      st.trainable, st.opt, st.sch, st.gruppi, loss_fn, tecnico=tecnico)
    if "fase" in cfg:
        raise ValueError("fase senza controllo tecnico")
    model.set_trainable("f1")
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    expected = model.adapter_parameter_names()
    if {n for n, _ in trainable} != expected:
        raise RuntimeError(f"parametri addestrabili {sorted(n for n, _ in trainable)}, attesi {sorted(expected)}")
    params = [p for _, p in trainable]
    if piano is None:
        piano = piani.costruisci(scenes, cfg["seme"], cfg["epoche"], cfg["esempi_per_passo"])
    controlla_piano(piano, cfg, scenes)
    batches = piano.lotti
    total = len(batches)
    opt, sched, groups = costruisci_ottimizzatore(cfg, trainable, total, device)
    by_name = {s["scena"]: s for s in scenes}
    start = 0
    last = ultimo_checkpoint(run)
    if last is not None:
        if not riprendi:
            raise FileExistsError(f"{run} ha già un checkpoint: usare --riprendi")
        identity = last/"identita.json"
        if identity.exists() or "memoria" in cfg:
            if not identity.is_file() or json.loads(identity.read_text())!=identita_checkpoint(run,last,model,opt):
                raise ValueError("identità checkpoint, piano o associazione ottimizzatore")
        state = torch.load(last / "stato.pt", map_location=device, weights_only=True)
        start = state["passo"]
        if type(start) is not int or not 0<=start<=total or last.name!=f"passo-{start:06d}":
            raise ValueError("passo checkpoint")
        log(f"ripresa da {last.name}, passo {start} di {total}")
    tentativi_path = run / "tentativi.jsonl"
    attempt = sum(1 for e in (dati.leggi_jsonl(tentativi_path) if tentativi_path.is_file() else [])
                  if e["evento"] == "inizio")
    consumed_path = run / "consumati.tsv"
    try:  # prima di toccare i registri: allinea_passi controlla passi.jsonl prima di scriverlo
        registro = piani.verifica_registro(consumed_path, piano, start)
    except ValueError as exc:
        raise RuntimeError(f"consumati.tsv non corrisponde al piano fino all'ultimo checkpoint (passo {start}): {exc}; "
                           "registri non modificati") from None
    if last is not None:
        opt.load_state_dict(state["ottimizzatore"])
        sched.load_state_dict(state["schedule"])
        gruppi_effettivi(opt,trainable,groups)
        model.load_adapter(str(last))
    end = total if max_passi is None else min(total, start + max_passi)
    adapter_start = impronta_sintetica({n: hashlib.sha256(p.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8)
                                                          .numpy().tobytes()).hexdigest() for n, p in trainable})
    if verifica_lotto is not None and (last is None or start!=verifica_lotto.inizio or
            end!=verifica_lotto.limite or attempt!=verifica_lotto.tentativo or
            adapter_start!=impronta_file_adapter(last/"vl_adapter.safetensors")):
        raise ValueError("adapter o tentativo di ripresa")
    if matrice is not None:
        if last is not None or start or attempt or end != total or riprendi:
            raise ValueError("la matrice richiede un solo tentativo da zero")
        matrice.avvio(adapter_start, trainable, opt)
    aligned = allinea_passi(run, start, batches, attempt)
    tmp_consumed = run / "consumati.tsv.tmp"
    tmp_consumed.write_text(piani.INTESTAZIONE + "".join(f"{a}\t{b}\n" for a, b in piano.coppie()[:registro["tenute"]]),
                            encoding="utf-8")
    os.replace(tmp_consumed, consumed_path)
    frozen_modules = {"vision": model.vision, "language_model": model.language_model}
    frozen_before = {k: impronta(m) for k, m in frozen_modules.items()}
    model.train()
    model.vision.eval()
    eval_steps = set(cfg.get("valuta_ai_passi", ()))
    modo = prodotti_proiettori(cfg)
    mista = modo != PRODOTTI_STORICI
    if mista and model.projector_matmul != modo:  # anche dopo una ripresa: il modello è nuovo
        raise RuntimeError(f"prodotti dei proiettori {model.projector_matmul!r} prima del passo {start}, attesi {modo!r}")

    def evaluate(step_done: int) -> None:
        valuta(step_done)
        model.train()
        model.vision.eval()
        if mista and model.projector_matmul != modo:  # la generazione deve aver ripristinato il modo del training
            raise RuntimeError(f"prodotti dei proiettori {model.projector_matmul!r} dopo la valutazione del passo "
                               f"{step_done}, attesi {modo!r}")

    gruppi = descrivi_gruppi(opt, trainable, groups)
    effettivi = gruppi_effettivi(opt, trainable, groups)
    if matrice is not None:
        matrice.zero(gruppi, effettivi, {k: impronta_sintetica(v) for k, v in frozen_before.items()})
    with open(tentativi_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"tentativo": attempt, "evento": "inizio", "ora": ora(), "id": tentativo_id,
                             "passo_iniziale": start, "passo_finale_previsto": end, "allineamento": aligned,
                             "registro_consumati": registro,
                             "impronta_addestrabili_iniziale": adapter_start, "gruppi": gruppi,
                             "gruppi_effettivi": effettivi}) + "\n")
    if valuta is not None and start and (start in eval_steps or start == total):
        evaluate(start)  # ripresa da un checkpoint di valutazione: completa le predizioni mancanti
    t_run = time.time()
    step_seconds, misurati, sondati, per_microbatch = _ciclo(
        model, processor, cfg, run, device, log, batches, start, end, trainable, opt, sched, groups, loss_fn,
        attempt, by_name, pngs, profilo, verifica_lotto, matrice, dopo_passo, valuta, evaluate)
    ogni_diagnostica, micro = diagnostica_tensori(cfg), esempi_per_microbatch(cfg)
    if end < total and end > start and end % cfg["checkpoint_ogni_passi"] and end not in eval_steps:
        salva_checkpoint(run, model, opt, sched, end)
    model.eval()
    frozen_after = {k: impronta(m) for k, m in frozen_modules.items()}
    changed = {k: sorted(n for n in frozen_before[k] if frozen_before[k][n] != frozen_after[k][n])[:5] for k in frozen_modules}
    consumed = [s for _, s in leggi_consumati(consumed_path, end)]
    try:  # l'intero registro: le coppie del piano fino a `end`, nessuna riga in più
        fin = piani.verifica_registro(consumed_path, piano, end)
        registro_err = (None if not fin["scartate"] and not fin["troncata"] else
                        f"{fin['scartate']} righe oltre il passo {end}" + (", riga finale troncata" if fin["troncata"] else ""))
    except ValueError as exc:
        registro_err = str(exc)
    out = {"tentativo": attempt, "passi_totali": total, "passo_iniziale": start, "passo_finale": end,
           "completo": end == total, "secondi": round(time.time() - t_run, 1), "secondi_passi": round(step_seconds, 3),
           "allineamento": aligned, "registro_consumati": registro,
           "congelati_identici": {k: not v for k, v in changed.items()}, "congelati_cambiati": changed,
           "tensori_congelati": {k: len(v) for k, v in frozen_before.items()},
           "impronta_congelati": {k: {"prima": impronta_sintetica(frozen_before[k]), "dopo": impronta_sintetica(frozen_after[k])}
                                  for k in frozen_modules},
           "parametri_addestrabili": sum(p.numel() for p in params),
           "impronta_addestrabili_iniziale": adapter_start, "gruppi": gruppi, "gruppi_effettivi": effettivi,
           "diagnostica_tensori": {"ogni_passi": ogni_diagnostica, "passi_misurati": misurati},
           "prodotti_proiettori": {"addestramento": modo, "valutazione": PRODOTTI_VALUTAZIONE if mista else modo,
                                   "passi_sondati": sondati},
           **({} if micro is None else {"microbatch": {
               "esempi_per_passo": cfg["esempi_per_passo"], "esempi_per_microbatch": micro,
               "passi_per_numero_di_microbatch": {str(k): v for k, v in sorted(per_microbatch.items())},
               "microbatch_eseguiti": sum(k * v for k, v in per_microbatch.items())}}),
           "sha256_flusso_completo": dati.sha256_bytes("\n".join(s for b in batches for s in b).encode()),
           "piano": piano.identita()}
    if end == total:
        out["consumati"] = dati.verifica_consumati(consumed, scenes, cfg["epoche"])
        out["consumati"]["uguali_al_piano"] = registro_err is None  # ogni coppia (passo, scena) del piano
        out["consumati"]["errore_registro"] = registro_err
        out["consumati"]["ok"] = out["consumati"]["ok"] and out["consumati"]["uguali_al_piano"]
    else:
        out["consumati"] = {"consumate": len(consumed), "uguali_ai_lotti": registro_err is None,
                            "errore_registro": registro_err,
                            "fuori_addestramento": sorted(set(consumed) - set(by_name))[:10],
                            "sha256_sequenza": dati.sha256_bytes("\n".join(consumed).encode()),
                            "ok": registro_err is None and set(consumed) <= set(by_name)}
    steps = dati.leggi_jsonl(run / "passi.jsonl")
    out["passi_registrati"] = {"passi": len(steps), "in_ordine_una_volta": [r["passo"] for r in steps] == list(range(end)),
                               "esempi_uguali_ai_lotti": all(r["esempi"] == len(batches[r["passo"]]) for r in steps)}
    out["ok"] = (out["consumati"]["ok"] and all(out["congelati_identici"].values())
                 and out["passi_registrati"]["in_ordine_una_volta"] and out["passi_registrati"]["esempi_uguali_ai_lotti"])
    with open(tentativi_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"tentativo": attempt, "evento": "fine", "ora": ora(), "id": tentativo_id, "passo_finale": end,
                             "secondi": out["secondi"], "secondi_passi": out["secondi_passi"]}) + "\n")
    return out


def _ciclo(model, processor, cfg, run, device, log, batches, start, end, trainable, opt, sched, groups,
           loss_fn, attempt=0, by_name=None, pngs=None, profilo=None, verifica_lotto=None, matrice=None,
           dopo_passo=None, valuta=None, evaluate=None, tecnico=None):
    """Unico ciclo di prefetch, accumulo, clipping globale e avanzamento dei gruppi."""
    total = len(batches)
    params = [p for _,p in trainable]
    consumed_path = run/"consumati.tsv"
    modo = prodotti_proiettori(cfg)
    mista = modo != PRODOTTI_STORICI
    eval_steps = set(cfg.get("valuta_ai_passi", ()))
    step_seconds = 0.0
    coda = coda_del_collator(cfg)
    ogni_diagnostica = diagnostica_tensori(cfg)
    micro = esempi_per_microbatch(cfg)
    misurati = 0
    sondati = 0
    per_microbatch: dict[int, int] = {}  # passo accumulato: numero di microbatch -> passi eseguiti
    opt.zero_grad(set_to_none=True)  # nessun gradiente prima del primo passo (il modello arriva senza)


    def prepara(indice, nomi):
        if tecnico:
            return tecnico.prepara(indice, nomi)
        return [dati.esempio(processor, pngs[n], by_name[n]["domanda"], by_name[n]["risposta"], cfg["contratto"])
                for n in nomi]

    prossimo = None
    with (open(consumed_path, "a", encoding="utf-8") as cons,
          open(run / "passi.jsonl", "a", encoding="utf-8") as steps_log,
          ThreadPoolExecutor(max_workers=1) as cpu):
        for step in range(start, end):
            if profilo is not None:
                profilo.inizio(step, model, processor, opt)
            if tecnico:
                tecnico.inizio(step)
            t0 = time.time()
            names = batches[step]
            examples = prepara(step, names) if prossimo is None else prossimo.result()
            prossimo = None
            if profilo is not None:
                profilo.fase("lotti")
            if micro is None:  # percorso storico: il lotto intero nell'ordine del piano, un forward e un backward
                parti = None
                lotto = collate(examples, coda)
                if verifica_lotto is not None:
                    verifica_lotto(step,names,examples,lotto["labels"])
                if matrice is not None:
                    matrice.lotto(step, names, examples, lotto)
                lotti = [{k: v.to(device) for k, v in lotto.items() if torch.is_tensor(v)}]
                del lotto
            elif tecnico:
                parti, lotti, token = tecnico.lotto(step, examples)
                pesi = train_utils.pesi_accumulo(token)
            else:  # passo accumulato: microbatch per lunghezza, ciascuno col proprio padding, esempi preparati una volta
                parti = train_utils.dividi_microbatch([len(e) for e in examples], micro)
                lotti = [{k: v.to(device) for k, v in collate([examples[i] for i in p], coda).items()
                          if torch.is_tensor(v)} for p in parti]
                token = [train_utils.token_supervisionati(b["labels"]) for b in lotti]
                pesi = train_utils.pesi_accumulo(token)
            data_seconds = time.time() - t0
            salva = (tecnico.salva_al(step+1) if tecnico else
                     (step+1) % cfg["checkpoint_ogni_passi"] == 0 or step+1 == total or step+1 in eval_steps)
            if step + 1 < end and not salva:
                prossimo = cpu.submit(prepara, step + 1, batches[step + 1])
            elif step + 1 == end:
                cpu.shutdown()  # anche la chiusura del lavoratore rientra nel tempo dell'ultimo passo
            if any(p.grad is not None for p in params):  # niente accumulo residuo da un passo precedente
                raise RuntimeError(f"passo {step}: gradienti presenti prima del primo forward del passo")
            if torch.device(device).type == "cuda":
                if profilo is not None:
                    profilo.picco_dati()
                torch.cuda.reset_peak_memory_stats(device)
            perdite = []
            visti_passo: dict[str, int] = {}
            with tecnico.numerica() if tecnico else contextlib.nullcontext():
                for i, batch in enumerate(lotti):
                    dove = f"passo {step}" + ("" if parti is None else f", microbatch {i}")
                    fn = loss_fn
                    if tecnico and "soglie" in cfg.get("numerica",{}):
                        fn = tecnico.per_riga(loss_fn)
                    perdite.append(forward_backward(model, batch, fn, modo if mista else None,
                                                    visti_passo, dove, None if parti is None else pesi[i],
                                                    tecnico if tecnico and "tratto" in cfg else profilo))
                    if tecnico:
                        tecnico.stato.master.accumula()
            if profilo is not None:
                profilo.fase("scalari_grad")
            if mista:
                sondati += 1
            if parti is None:
                loss_passo = float(perdite[0])
            else:  # la loss del lotto fisico: sum_i w_i loss_i (train_utils.pesi_accumulo)
                perdite_micro = [float(x) for x in perdite]
                loss_passo = math.fsum(x * w for x, w in zip(perdite_micro, pesi))
                per_microbatch[len(lotti)] = per_microbatch.get(len(lotti), 0) + 1
            misura = diagnostica_al_passo(ogni_diagnostica, step)  # passo assoluto: la cadenza sopravvive alla ripresa
            # gradienti per tensore prima del clipping, solo ai passi misurati
            tensor_norms = ({n: float(p.grad.norm()) if p.grad is not None else None for n, p in trainable}
                            if misura else None)
            if torch.device(device).type == "cuda":
                torch.cuda.synchronize(device)
            t_opt = time.time()
            if profilo is not None:
                profilo.fase("clipping")
            if tecnico:
                tecnico.gradienti(step)
            if tecnico and "soglie" in cfg.get("numerica",{}):
                norm = tecnico.taglia(step)
            else:
                norm = torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
                if tecnico:
                    tecnico.coefficiente = float(torch.clamp(cfg["grad_clip"]/(norm+1e-6),max=1.))
            if profilo is not None:
                profilo.fase("controllo_norma_lr")
            if not torch.isfinite(norm):
                raise FloatingPointError(f"passo {step}: gradiente non finito")
            lrs = lr_per_tensore(opt, trainable)
            lr = next(lrs[n] for n, _ in trainable if groups[n] == "adamw") if "adamw" in groups.values() else None
            # copia dei pesi prima di opt.step() solo ai passi misurati: negli altri nessun clone dei parametri
            if profilo is not None:
                profilo.fase("copia_diagnostica")
            before = [p.detach().clone() for _, p in trainable] if misura else None
            if profilo is not None:
                profilo.fase("ottimizzatori")
            if tecnico:
                tecnico.prenota(step)
            with tecnico.aggiornamento() if tecnico and "tratto" in cfg else contextlib.nullcontext():
                opt.step()
            if tecnico:
                tecnico.stato.master.ricopia()
            if torch.device(device).type == "cuda":
                torch.cuda.synchronize(device)
            opt_seconds = time.time() - t_opt
            if profilo is not None:
                profilo.fase("aggiornamento_diagnostica")
            if misura:  # aggiornamento misurato dopo il passo, una sola copia verso la CPU
                with torch.no_grad():
                    upd_w = torch.stack([torch.linalg.vector_norm((p.detach() - b).float())
                                         for (_, p), b in zip(trainable, before)]
                                        + [torch.linalg.vector_norm(b.float()) for b in before]).tolist()
                del before
                k = len(trainable)
                aggiornamento = {
                    "norma_aggiornamento_tensori": {n: upd_w[i] for i, (n, _) in enumerate(trainable)},
                    "norma_pesi_prima_tensori": {n: upd_w[k + i] for i, (n, _) in enumerate(trainable)},
                    "aggiornamento_relativo_tensori": {n: (upd_w[i] / upd_w[k + i] if upd_w[k + i] else None)
                                                       for i, (n, _) in enumerate(trainable)}}
                misurati += 1
            else:  # misure assenti: null, mai zero
                aggiornamento = dict.fromkeys(CHIAVI_DIAGNOSTICA[1:])
            if profilo is not None:
                profilo.fase("schedule_zero_grad")
            sched.step()
            opt.zero_grad(set_to_none=True)
            if profilo is not None:
                profilo.fase("registro_consumi")
            if not tecnico:
                cons.writelines(f"{step}\t{n}\n" for n in names)
                cons.flush()
            if torch.device(device).type == "cuda":
                torch.cuda.synchronize(device)
            # esempi e token dell'intero lotto (somme sui microbatch; token_totali: posizioni elaborate, padding compreso)
            if profilo is not None:
                profilo.fase("scalari_registro")
            rec = {"passo": step, "tentativo": attempt, "ora": ora(), "esempi": len(names), "loss": loss_passo,
                   "lr": lr, "lr_tensori": lrs, "norma_gradiente": float(norm), "norme_gradiente_tensori": tensor_norms,
                   **aggiornamento, "secondi_ottimizzatore": round(opt_seconds, 4),
                   "token_con_label": sum(int((e.labels != IGNORE).sum()) for e in examples),
                   **conteggi_cpu(examples,lotti),
                   "token_totali": sum(int(b["input_ids"].numel()) for b in lotti), "secondi": round(time.time() - t0, 3),
                   "secondi_dati": round(data_seconds, 3)}
            if parti is not None:  # passo accumulato: denominatore della loss e microbatch nell'ordine di esecuzione
                rec["token_supervisionati"] = sum(token)
                rec["microbatch"] = [{"posizioni": p, "esempi": len(p), "lunghezza": int(b["input_ids"].shape[1]),
                                      "token_supervisionati": t, "peso": w, "loss": x}
                                     for p, b, t, w, x in zip(parti, lotti, token, pesi, perdite_micro)]
            if mista:
                rec["prodotti_proiettori"] = visti_passo
            if torch.device(device).type == "cuda":
                rec["memoria_picco_byte"] = torch.cuda.max_memory_allocated(device)
                rec["memoria_riservata_picco_byte"] = torch.cuda.max_memory_reserved(device)
            step_seconds += rec["secondi"]
            if profilo is not None:
                profilo.fase("registro_passi")
            if tecnico:
                tecnico.registra(step, rec, cons, steps_log, salva)
                continue
            steps_log.write(json.dumps(rec) + "\n")
            steps_log.flush()
            if profilo is not None:
                profilo.fine()
            if dopo_passo is not None:
                dopo_passo(step)
            if salva:
                salva_checkpoint(run, model, opt, sched, step + 1)
                if valuta is not None and (step + 1 in eval_steps or step + 1 == total):
                    evaluate(step + 1)
            if step % 50 == 0 or step + 1 == end:
                lr_txt = ", ".join(f"{o} {max(v for n, v in lrs.items() if groups[n] == o):.3g}"
                                   for o in sorted(set(groups.values())))
                log(f"passo {step + 1}/{total}: loss {rec['loss']:.4f}, lr {lr_txt}, norma {rec['norma_gradiente']:.3g}, "
                    f"{rec['secondi']} s")
    return step_seconds, misurati, sondati, per_microbatch


# ---------------------------------------------------------------- predizioni

def predici(model, processor, righe: list[dict], immagini: dict[str, bytes], cfg: dict, device, generate=None,
            registro: dict | None = None) -> list[dict]:
    """Predizioni con soli immagine e domanda: [{id, testo, eos, token_generati}] nell'ordine delle righe. Per un run in
    precisione mista la generazione usa i prodotti fp32 dei proiettori e poi ripristina il modo del training
    (prodotti_in_valutazione); `registro` riceve allora i forward di fc1 e fc2 per modo e il dtype della torre."""
    if tuple(cfg.get("memoria",()))!=getattr(model,"sites",()):
        raise ValueError("identità Memoria in valutazione")
    if "memoria" in cfg:
        from limite_vl.memoria import verifica_scala
        verifica_scala(model, cfg)
    if generate is None:
        from limite_vl.generation import generate_all as generate
    model.eval()
    examples = [dati.esempio(processor, immagini[r["immagine"]], r["domanda"], None, cfg["contratto"]) for r in righe]
    with prodotti_in_valutazione(model, cfg) as visti:
        results = generate(model, processor.tokenizer, examples, cfg["max_nuovi_token"],
                           batch_size=cfg["generazione_batch"], device=device)
    if visti is not None:
        if set(visti) - {PRODOTTI_VALUTAZIONE}:
            raise RuntimeError(f"valutazione con prodotti dei proiettori {visti}, attesi {PRODOTTI_VALUTAZIONE!r}")
        if registro is not None:
            registro.update({"prodotti_proiettori": visti,
                             "encoder_pesi": sorted({str(p.dtype) for p in model.vision.parameters()})})
    return [{"id": r["id"], "testo": res["text"], "eos": bool(res["eos"]), "token_generati": int(res["new_tokens"])}
            for r, res in zip(righe, results)]


def predici_misurato(model, processor, righe: list[dict], immagini: dict[str, bytes], cfg: dict, device) -> tuple[list[dict], dict]:
    """predici con tempo, memoria di picco della GPU e conteggi di EOS e token generati."""
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    precisione: dict = {}  # solo per un run in precisione mista
    preds = predici(model, processor, righe, immagini, cfg, device, registro=precisione)
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    info = {"righe": len(preds), "secondi": round(time.time() - t0, 1), "generazione_batch": cfg["generazione_batch"],
            "max_nuovi_token": cfg["max_nuovi_token"], "senza_eos": sum(not p["eos"] for p in preds),
            "token_generati_totali": sum(p["token_generati"] for p in preds), **precisione}
    if torch.device(device).type == "cuda":
        info["memoria_picco_byte"] = torch.cuda.max_memory_allocated(device)
        info["memoria_riservata_picco_byte"] = torch.cuda.max_memory_reserved(device)
    return preds, info


def pacchetto(insiemi: Path, insieme: str, neutre: bool,
              manifest: tuple[dict, str] | None = None) -> tuple[list[dict], dict[str, bytes], dict]:
    """Righe e immagini di valutazione/<insieme>/ (ingressi o ingressi neutri), con gli sha256 del manifest degli
    insiemi: `manifest` (contenuto, sha256) già verificato da chi chiama (prepara_ricetta), altrimenti quello su disco.
    Ogni file si legge una volta: righe e immagini vengono dai byte verificati."""
    sub = f"valutazione/{insieme}"
    ingressi, tar = (f"{sub}/ingressi_neutri.jsonl", f"{sub}/neutre.tar") if neutre else (f"{sub}/ingressi.jsonl",
                                                                                         f"{sub}/immagini.tar")
    letti: dict[str, bytes] = {}
    ident = verifica_file_insiemi(insiemi, (ingressi, tar), manifest, letti)
    rows = dati.ingressi_valutazione(insiemi / ingressi, letti[ingressi])
    images = dati.immagini_tar(insiemi / tar, {r["immagine"] for r in rows}, letti[tar])
    return rows, images, ident


def pacchetto_diagnostico(cartella: Path) -> tuple[list[dict], dict[str, bytes], dict]:
    """Righe e immagini di un pacchetto diagnostico <madre>/<condizione>/, con gli sha256 di <madre>/manifest.json
    (campo pacchetti) e il suo esito conforme."""
    manifest_path = cartella.parent / "manifest.json"
    manifest, sha = f1_dati.leggi_manifest(cartella.parent)
    if manifest.get("esito") != "conforme":
        raise ValueError(f"{manifest_path}: esito {manifest.get('esito')!r}")
    recorded = manifest["pacchetti"][cartella.name]
    out = {"manifest": str(manifest_path), "manifest_sha256": sha,
           "job_preparazione": manifest.get("job_id"), "condizione": cartella.name, "file": {}}
    letti = {}
    for name in ("ingressi.jsonl", "immagini.tar"):
        letti[name] = (cartella / name).read_bytes()
        digest = hashlib.sha256(letti[name]).hexdigest()
        if recorded.get(name) != digest:
            raise ValueError(f"{cartella / name}: sha256 {digest[:16]} diverso dal manifest")
        out["file"][f"{cartella.name}/{name}"] = digest
    rows = dati.ingressi_valutazione(cartella / "ingressi.jsonl", letti["ingressi.jsonl"])
    images = dati.immagini_tar(cartella / "immagini.tar", {r["immagine"] for r in rows}, letti["immagini.tar"])
    return rows, images, out


PILOTA_VALUTAZIONE = ("valutazione/sviluppo/ingressi.jsonl", "valutazione/sviluppo/immagini.tar",
                      "valutazione/sviluppo/ingressi_neutri.jsonl", "valutazione/sviluppo/neutre.tar")


def pacchetto_valutazione(nome: str, dati_f1: Path, insiemi: Path,
                          manifest: dict | None = None) -> tuple[list[dict], dict[str, bytes], dict]:
    """Righe, immagini e identità di un pacchetto di valutazione del formato F1 (f1_dati.PACCHETTI_*): i pacchetti del
    corpus da `dati_f1` (manifest conforme, f1_dati.verifica_file), quelli del pilota, con le immagini originali o
    neutre, dagli insiemi (pacchetto, senza requisiti sull'esito). `manifest`: {"corpus", "insiemi"} (contenuto,
    sha256) letti e verificati da prepara_ricetta, contro i quali si verificano i file al caricamento, senza rileggere
    i manifest; senza (chiamanti senza ricetta), i manifest su disco. Ogni file si legge una volta: righe e immagini
    vengono dai byte verificati."""
    if nome in f1_dati.PACCHETTI_PILOTA:
        return pacchetto(insiemi, "sviluppo", nome == "pilota-sviluppo-neutre",
                         None if manifest is None else manifest["insiemi"])
    if nome not in f1_dati.PACCHETTI_F1:
        raise ValueError(f"pacchetto {nome!r}")
    ingressi, tar = f1_dati.file_pacchetto(nome)
    letti: dict[str, bytes] = {}
    ident = f1_dati.verifica_file(dati_f1, (ingressi, tar), None if manifest is None else manifest["corpus"], letti)
    rows = dati.ingressi_valutazione(dati_f1 / ingressi, letti[ingressi])
    return rows, dati.immagini_tar(dati_f1 / tar, {r["immagine"] for r in rows}, letti[tar]), ident


def predizioni_da_riprendere(out: Path, rows: list[dict]) -> dict:
    """Ripresa di un file di predizioni di un pacchetto (le valutazioni di addestra e le predizioni di sviluppo a fine
    run): dati.stato_predizioni con gli ID delle righe, nell'ordine. "completo" si riusa; un file troncato o con un
    prefisso delle righe (tentativo interrotto durante la scrittura, col codice che scriveva direttamente nel file
    definitivo) si toglie e il pacchetto si rigenera; "assente" si genera. Un file estraneo (ValueError) e gli errori di
    lettura fermano il run."""
    stato = dati.stato_predizioni(out, [r["id"] for r in rows])
    if stato["stato"] in ("troncato", "prefisso"):
        out.unlink()
    return stato


def valutatore(model, processor, cfg: dict, run: Path, dati_f1: Path, insiemi: Path, total: int, device, esito: dict,
               log=print, predici_fn=None, manifest: dict | None = None):
    """La funzione valuta(passo) di addestra per il formato F1: predizioni sui pacchetti del passo (intermedi o
    finali), un file per pacchetto e passo, saltando quelli già completi (predizioni_da_riprendere: gli ID del pacchetto
    nell'ordine) e rigenerando quelli incompleti, con lo stato sostituito nel registro; registro in valutazioni.jsonl.
    Ogni pacchetto si carica e si verifica al primo uso (pacchetto_valutazione, coi manifest della ricetta in
    `manifest`), prima di riusarne o generarne le predizioni, poi resta in memoria per i passi successivi."""
    predici_fn = predici_fn or predici_misurato
    cache: dict[str, tuple] = {}

    def valuta(passo: int) -> None:
        names = cfg["valutazioni_finali"] if passo == total else cfg["valutazioni_intermedie"]
        (run / "predizioni").mkdir(exist_ok=True)
        for nome in names:
            if nome not in cache:
                cache[nome] = pacchetto_valutazione(nome, dati_f1, insiemi, manifest)
            rows, images, ident = cache[nome]
            out = run / "predizioni" / f"{nome}-passo-{passo:06d}.jsonl"
            stato = predizioni_da_riprendere(out, rows)
            if stato["stato"] == "completo":
                rec = {"passo": passo, "pacchetto": nome, "file": str(out), "righe": len(rows), "gia_presenti": True}
            else:
                preds, info = predici_fn(model, processor, rows, images, cfg, device)
                dati.scrivi_predizioni(out, preds)
                rec = {"passo": passo, "pacchetto": nome, "file": str(out), **info, "file_pacchetto": ident["file"]}
                if stato["stato"] != "assente":
                    rec["sostituito"] = stato
            esito.setdefault("valutazioni", []).append(rec)
            with open(run / "valutazioni.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps({**rec, "ora": ora()}) + "\n")
            log(f"valutazione passo {passo}: {nome}, {rec['righe']} righe" + (" (già presenti)" if rec.get("gia_presenti") else
                                                                            f", {rec.get('secondi')} s")
                + (f" (rigenerato: file {stato['stato']} con {stato['righe_valide']} righe valide)"
                   if "sostituito" in rec else ""))

    return valuta


# ---------------------------------------------------------------- modello reale (GPU)

def modello_reale(cfg: dict, device, adapter: Path | None = None, controlla_blocco: bool = True):
    """Modello della config (encoder, precisione, norm del proiettore e, nei formati F1/3 e F1/4, blocco di SigLIP2 e
    rami ausiliari) con l'adapter dato, dal percorso comune a training e inferenza (caricamento.costruisci: snapshot,
    seme della config, from_pretrained, controlla_modello, processore). controlla_blocco=False solo per i pesi iniziali
    comuni ai rami (adapter iniziale della ricetta), verificati da verifica_inizializzazione; checkpoint di
    ripresa e di `predici` devono avere il blocco della config. I rami ausiliari dell'adapter devono essere sempre
    quelli della config (load_adapter). Con prodotti_proiettori "bf16" (precisione mista) il modello esce col modo dei
    prodotti del training (applica_prodotti); la torre BF16 la carica from_pretrained da vision_precision."""
    model, processor, info = caricamento.costruisci(cfg, device, adapter=adapter, controlla_blocco=controlla_blocco)
    applica_prodotti(cfg, model)
    return model, processor, info


def impronta_file_adapter(path: Path) -> str:
    """impronta_sintetica dei tensori di vl_adapter.safetensors, calcolata come impronta_addestrabili_iniziale di
    addestra (sha256 dei byte di ogni tensore, per nome): all'avvio di un run nuovo le due devono coincidere."""
    from safetensors.torch import load_file

    return impronta_sintetica({k: hashlib.sha256(v.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
                               for k, v in load_file(str(path)).items()})


def verifica_inizializzazione(cfg: dict, cartella: Path, projector_hidden: int | None = None,
                              aux_hidden: int | None = None) -> dict:
    """Pesi iniziali di limite-vl-f1/2, /3 e /4: sha256 di vl_adapter.safetensors uguale a
    inizializzazione.adapter_sha256, vl_config.json con norm del proiettore, precisione dell'encoder e larghezza nascosta
    (default: quella di VLConfig, 2560) compatibili con la config, blocco dell'encoder nullo (pesi comuni ai rami) o
    uguale a quello della config, rami ausiliari uguali a quelli della config (assenti = nessuno) con la larghezza
    nascosta di VLConfig (1280). Modalità della reiniezione (aux_reinjection del vl_config.json, assente = "diretta")
    uguale a quella della config (reiniezione, assente = "diretta"), oppure diversa soltanto se la seconda matrice e il
    bias d'uscita di ogni ramo reiniettato sono a zero nel file, così il forward iniziale non dipende dalla modalità.
    Con i rami, ordine della norm nei rami (aux_norm_order del vl_config.json, assente = "pre-shuffle") uguale a quello
    della config (norma_rami, assente = "pre-shuffle"), senza esenzioni: i tensori della norm cambiano. Precisione
    dell'encoder (vision_precision del vl_config.json) uguale a quella della config, oppure diversa soltanto nel run in
    precisione mista (prodotti_proiettori "bf16", encoder BF16): l'encoder congelato non è nei pesi dell'adapter, che si
    verificano comunque con sha256, impronta dei tensori, norm, larghezze, blocco, rami, reiniezione e ordine; così il
    run misto parte dagli stessi pesi iniziali del riferimento, registrati con l'encoder FP32. Il risultato riporta le due
    precisioni e se la differenza è stata ammessa."""
    from limite_vl.modeling import (ADAPTER_CONFIG, ADAPTER_WEIGHTS, AUX_INPUT, AUX_NORM_ORDER_LEGACY,
                                    AUX_REINJECTION_LEGACY, VLConfig, aux_json, aux_spec)

    if projector_hidden is None:
        projector_hidden = VLConfig.projector_hidden
    if aux_hidden is None:
        aux_hidden = VLConfig.aux_hidden

    path = cartella / ADAPTER_WEIGHTS
    digest = provenance.sha256_file(path)
    if digest != cfg["inizializzazione"]["adapter_sha256"]:
        raise ValueError(f"{path}: sha256 {digest[:16]} diverso da inizializzazione.adapter_sha256")
    vl = json.loads((cartella / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    from limite_vl.memoria import siti, scala, opzioni
    if opzioni(vl) != opzioni(cfg) or vl.get("variante") != cfg.get("variante"):
        raise ValueError("variante iniziale")
    if scala(vl) != scala(cfg):
        raise ValueError("scala Memoria diversa dall’iniziale")
    if siti(vl.get("memoria"))!=siti(cfg.get("memoria")):
        raise ValueError("siti Memoria diversi dall'iniziale")
    if "memoria" in cfg:
        from safetensors.torch import load_file
        pesi_iniziali = load_file(str(path))
        nomi = {f"readers.{s}.{x}" for s in cfg["memoria"] for x in
                ("q.weight","k.weight","v.weight","o.weight","alpha")}
        extra = {f"readers.{s}.{x}" for s in cfg["memoria"]
                 for x, attivo in zip(("u.weight", "w"), opzioni(cfg)) if attivo}
        nomi.update(extra)
        if (any(pesi_iniziali[k].count_nonzero() for k in extra & pesi_iniziali.keys())
                or vl.get("vision_token_rows") is not False or vl.get("vision_feature_block")!=24
                or vl.get("vision_precision")!=cfg["vision_precision"]
                or {n for n in pesi_iniziali if not n.startswith("projector.")}!=nomi
                or any(t.dtype!=torch.float32 or not torch.isfinite(t).all()
                       or (n.endswith(".alpha") and (t.shape or t.item()!=0))
                       or (n.endswith(".o.weight") and not t.any()) for n,t in pesi_iniziali.items())):
            raise ValueError("iniziale Memoria incompatibile")
    want = {"projector_input_norm": cfg["projector_input_norm"], "vision_precision": cfg["vision_precision"],
            "projector_hidden": projector_hidden}
    precisione = {"pesi_iniziali": vl.get("vision_precision"), "config": cfg["vision_precision"],
                  "prodotti_proiettori": prodotti_proiettori(cfg)}
    precisione["differenza_ammessa"] = (precisione["pesi_iniziali"] != precisione["config"]
                                        and precisione["prodotti_proiettori"] != PRODOTTI_STORICI
                                        and precisione["pesi_iniziali"] in PRECISIONI_ENCODER)
    if precisione["differenza_ammessa"]:
        del want["vision_precision"]
    if any(vl.get(k) != v for k, v in want.items()):
        raise ValueError(f"{cartella / ADAPTER_CONFIG}: {({k: vl.get(k) for k in want})} invece di {want}")
    blocco = vl.get("vision_feature_block")
    if blocco is not None and blocco != cfg.get("vision_feature_block"):
        raise ValueError(f"{cartella / ADAPTER_CONFIG}: blocco {blocco!r}, config {cfg.get('vision_feature_block')!r}")
    rami, rami_cfg = aux_spec(vl.get("vision_aux")), aux_spec(cfg.get("rami_ausiliari"))
    if rami != rami_cfg:
        raise ValueError(f"{cartella / ADAPTER_CONFIG}: rami ausiliari {aux_json(rami)}, config {aux_json(rami_cfg)}")
    if rami and vl.get("aux_hidden") != aux_hidden:
        raise ValueError(f"{cartella / ADAPTER_CONFIG}: aux_hidden {vl.get('aux_hidden')!r} invece di {aux_hidden}")
    ordine_file, ordine_cfg = vl.get("aux_norm_order", AUX_NORM_ORDER_LEGACY), cfg.get("norma_rami", AUX_NORM_ORDER_LEGACY)
    if rami and ordine_file != ordine_cfg:
        raise ValueError(f"{cartella / ADAPTER_CONFIG}: norm dei rami {ordine_file!r}, config {ordine_cfg!r}")
    modo_file, modo_cfg = vl.get("aux_reinjection", AUX_REINJECTION_LEGACY), cfg.get("reiniezione", "diretta")
    nulle = None
    if modo_file != modo_cfg:
        from safetensors.torch import load_file

        tensori = load_file(str(path))
        nomi = [f"aux_projectors.{b}.fc2.{t}" for b, d in rami if d != AUX_INPUT for t in ("weight", "bias")]
        nulle = bool(nomi) and all(n in tensori and not bool(tensori[n].any()) for n in nomi)
        if not nulle:
            raise ValueError(f"{cartella / ADAPTER_CONFIG}: reiniezione {modo_file!r}, config {modo_cfg!r}, con uscite "
                             "dei rami reiniettati non nulle")
    return {"cartella": str(cartella), "adapter_sha256": digest, "origine": cfg["inizializzazione"]["origine"],
            "vl_config": vl, "blocco_iniziale": blocco, "impronta_tensori": impronta_file_adapter(path),
            "reiniezione": {"pesi_iniziali": modo_file, "config": modo_cfg,
                            "uscite_dei_rami_reiniettati_nulle": nulle},
            "norma_rami": {"pesi_iniziali": ordine_file, "config": ordine_cfg}, "precisione_encoder": precisione}


def identita(args, cfg: dict | None, con_gpu: bool = True) -> dict:
    """Job, nodo, codice, comando, config, GPU e versioni. con_gpu=False (verifica della ricetta) non interroga CUDA."""
    import transformers

    return {"job_id": os.environ.get("SLURM_JOB_ID"), "nodo": platform.node(), "codice": provenance.code_identity(ROOT),
            "comando": sys.argv, "config": cfg, "gpu": gpu() if con_gpu else None,
            "versioni": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                         "transformers": transformers.__version__},
            "offline": {v: os.environ.get(v) for v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}}


# ---------------------------------------------------------------- ingresso della ricetta (limite-vl-ricetta/1)

def stampa(s: str) -> None:
    print(s, flush=True)


def carica_ricetta(path: Path) -> tuple[dict, dict, str]:
    """(ricetta validata, config del trainer validata da valida_config, sha256 del file)."""
    raw = Path(path).read_bytes()
    ric = ricette.valida_ricetta(json.loads(raw.decode("utf-8")))
    cfg = ricette.config_trainer(ric)
    if "fase" not in ric:  # la specifica tecnica è validata integralmente, inclusi i valori
        cfg = valida_config(cfg)
    if cfg["formato"] != FORMATO_F1_7:
        raise ValueError(f"config del trainer nel formato {cfg['formato']!r}, atteso {FORMATO_F1_7!r}")
    return ric, cfg, hashlib.sha256(raw).hexdigest()


def inizializza(path: Path, env=None) -> Path:
    """Pubblica insieme i pesi iniziali, la config VL, la ricetta per il trainer e la provenienza. Nessun dato del corpus."""
    import safetensors

    from limite_vl.inizializzazione import salva_iniziale
    from limite_vl.modeling import ADAPTER_CONFIG, ADAPTER_WEIGHTS

    ric = ricette.valida_preparazione(json.loads(path.read_text(encoding="utf-8")))
    modello = ric["modello"]
    seme = modello["adapter_iniziale"]["seme"]
    percorso = "${OUTPUT_ROOT}/iniziali/" + ric["nome"]
    out = ricette.risolvi(percorso, os.environ if env is None else env)
    provenance.refuse_existing(out)
    if modello["encoder"] not in BLOCCHI_ENCODER:
        raise ValueError(f"encoder senza vision_feature_block: {modello['encoder']!r}")
    # In preparazione si può omettere l'elenco deducibile dai rami. Se dichiarato lo controlla valida_config.
    opt = ric["addestramento"]["ottimizzatore"]
    if opt.get("tipo") == "normuon" and isinstance(opt.get("normuon"), dict):
        opt["normuon"].setdefault("tensori", matrici_adapter(modello["rami_ausiliari"],modello.get("memoria",()), modello.get("coordinate_chiavi")))
    ricette.controlla_pesi(ric, pesi(modello))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=f".{out.name}.") as tmp:
        stage = Path(tmp) / "adapter"
        semi = salva_iniziale(modello, seme, stage)
        modello["adapter_iniziale"] = {
            "percorso": percorso, "sha256": provenance.sha256_file(stage / ADAPTER_WEIGHTS),
            "origine": f"limite_vl.inizializzazione, seme {seme}, principale nn.Linear, " +
                       ("lettori indipendenti, gate nulli" if "memoria" in modello else
                        "delimitatori gaussiani alla scala RMS di Violetto" +
                        (", fc1 per blocco e fc2 nulla nei rami" if modello["rami_ausiliari"] else "")) +
                       " (inizializzazione.json)"}
        provenance.write_new_json(stage / "ricetta.json", ric)
        _, cfg, sha = carica_ricetta(stage / "ricetta.json")
        verifica = verifica_inizializzazione(cfg, stage)
        provenance.write_new_json(stage / "inizializzazione.json", {
            "codice": provenance.code_identity(ROOT), "job_id": os.environ.get("SLURM_JOB_ID"),
            "torch": torch.__version__, "safetensors": safetensors.__version__, **semi,
            "ricetta_sha256": sha, "vl_config_sha256": provenance.sha256_file(stage / ADAPTER_CONFIG),
            "impronta_tensori": verifica["impronta_tensori"]})
        provenance.refuse_existing(out)
        stage.rename(out)
    return out / "ricetta.json"


# Codici d'uscita del sottocomando `ricetta` (slurm/train.sbatch e slurm/train_verifica_cpu.sbatch li riportano nel
# ledger); argparse usa 2 per gli argomenti non validi.
USCITA_CONFORME = 0
USCITA_NON_CONFORME = 1  # preparazione non valida, run rifiutato o non conforme
USCITA_CRITERIO = 3  # verifica: preparazione valida, criterio del confronto coi consumati di riferimento non rispettato
USCITA_OCCUPATA = 4  # avvio: un altro processo tiene l'esclusiva della destinazione, nessuna scrittura


def prepara_ricetta(path: Path, env=None, log=stampa, caricata: tuple | None = None) -> dict:
    """Avvio comune di `ricetta` e `ricetta --verifica`, fino al confine con CUDA (nessun dispositivo, nessun modello,
    nessuna scrittura):
    1. ricetta e config del trainer validate; percorsi risolti con le radici di config/paths.env;
    2. corpus: manifest.json letto una volta (f1_dati.leggi_manifest), col suo sha256 uguale alla ricetta prima di
       interpretarne il JSON dagli stessi byte; da quel contenuto esito conforme e sha256 di selezione, tar dei PNG e
       pacchetti F1 della config (f1_dati.verifica_file), poi le scene della selezione (f1_dati.scene_selezione);
       insiemi del pilota allo stesso modo, coi soli sha256 dei file di valutazione (verifica_file_insiemi);
    3. piano di consumo dalle scene e dalla sezione `piano` (limite_vl.piano), legato al flusso registrato nel campo
       `ordine` dello stesso manifest quando seme ed epoche coincidono;
    4. adapter iniziale (verifica_inizializzazione) e pesi di Violetto e dell'encoder (pesi) contro la ricetta;
    5. PNG del tar con gli sha256 della selezione;
    6. destinazione: nuova, oppure ripresa con ricetta, config e piano uguali (ricette.stato_destinazione).
    Restituisce ricetta, config, percorsi, scene, PNG, piano, i manifest letti (corpus e insiemi, (contenuto, sha256):
    il valutatore vi verifica i pacchetti al caricamento) e il rapporto per il manifest; ValueError al primo controllo
    che fallisce. `caricata`: (ricetta, config, sha256) già restituiti da carica_ricetta per lo stesso file."""
    ric, cfg, sha = carica_ricetta(path) if caricata is None else caricata
    paths = ricette.percorsi(ric, env)
    if "fase" in ric:
        import calibrazione_ingresso
        return calibrazione_ingresso.prepara(ric, cfg, paths)
    report = {"ricetta": {"file": str(path), "sha256": sha, "nome": ric["nome"], "contenuto": ric},
              "percorsi": {k: (None if v is None else str(v)) for k, v in paths.items()},
              "coda_collator": coda_del_collator(cfg), "diagnostica_tensori_ogni_passi": diagnostica_tensori(cfg),
              "microbatch": {"esempi_per_passo": cfg["esempi_per_passo"], "esempi_per_microbatch": esempi_per_microbatch(cfg),
                             "passo": "storico, un forward e un backward" if esempi_per_microbatch(cfg) is None else
                             "accumulato: microbatch per lunghezza, gradienti pesati sui token supervisionati"}}
    man_corpus = f1_dati.leggi_manifest(paths["corpus"], ric["corpus"]["manifest_sha256"],
                                        "corpus.manifest_sha256 della ricetta")
    man_insiemi = None if paths["insiemi"] is None else f1_dati.leggi_manifest(
        paths["insiemi"], ric["valutazione"]["insiemi"]["manifest_sha256"],
        "valutazione.insiemi.manifest_sha256 della ricetta")
    packs = sorted({p for p in cfg["valutazioni_intermedie"] + cfg["valutazioni_finali"] if p in f1_dati.PACCHETTI_F1})
    names = ["selezione.jsonl", "png/addestramento.tar"] + [f for p in packs for f in f1_dati.file_pacchetto(p)]
    report["dati_f1"] = f1_dati.verifica_file(paths["corpus"], names, man_corpus)
    report["insiemi"] = (None if man_insiemi is None
                         else verifica_file_insiemi(paths["insiemi"], PILOTA_VALUTAZIONE, man_insiemi))
    scenes, counts = f1_dati.scene_selezione(paths["corpus"] / "selezione.jsonl")
    report["dati"] = {**counts, "tar": "png/addestramento.tar"}
    pn = piani.costruisci(scenes, cfg["seme"], cfg["epoche"], cfg["esempi_per_passo"], ric["piano"]["esempi_per_riga"])
    confronto = piani.confronta_preparazione(man_corpus[0].get("ordine"), pn)  # ordine del manifest già verificato
    report["piano"] = {**pn.identita(), "confronto_preparazione": confronto}
    log(f"corpus {paths['corpus']}: {len(scenes)} scene; piano: {report['piano']['passi']} passi, ultimo lotto di "
        f"{report['piano']['ultimo_lotto']}, flusso {report['piano']['sha256_flusso'][:16]}")
    report["inizializzazione"] = verifica_inizializzazione(cfg, paths["adapter_iniziale"])
    report["pesi"] = pesi(cfg)
    report["pesi_ricetta"] = ricette.controlla_pesi(ric, report["pesi"])
    pngs = dati.carica_png(paths["corpus"] / "png/addestramento.tar", scenes)
    report["png"] = {"tar": "png/addestramento.tar", "verificati": len(pngs)}
    report["destinazione"] = ricette.stato_destinazione(paths["destinazione"], ric, cfg, pn)
    if report["destinazione"]["stato"] == "ripresa":
        last = ultimo_checkpoint(paths["destinazione"])
        report["destinazione"]["ultimo_checkpoint"] = None if last is None else last.name
    log(f"destinazione {paths['destinazione']}: {report['destinazione']['stato']}")
    return {"ricetta": ric, "cfg": cfg, "percorsi": paths, "scene": scenes, "png": pngs, "piano": pn,
            "manifest": {"corpus": man_corpus, "insiemi": man_insiemi}, "rapporto": report}


def verifica_ricetta(path: Path, job: str, out: Path, riferimento: Path | None = None, criterio: str | None = None,
                     env=None, log=stampa) -> int:
    """`ricetta RICETTA --verifica --out DIR [--riferimento-consumati TSV --criterio coppie|sequenza]`, in un job CPU.
    prepara_ricetta, poi DIR/verifica-<job>.json e DIR/piano.tsv; si ferma prima di ogni chiamata a CUDA (nessun
    dispositivo, nessun modello, nessuna scrittura nella destinazione). Il rapporto tiene distinti:
    - `preparazione`: valida, oppure non valida con l'errore (un controllo fallito o CUDA inizializzata);
    - `confronto_consumati`: con un riferimento, il confronto col piano e il criterio richiesto (piano.CRITERI) con
      `esito` (rispettato, non rispettato, fallito con `errore` se il riferimento non si legge o è malformato, non
      eseguito se la preparazione non è valida) e `rispettato`; null senza riferimento. `coppie` serve a riprodurre un
      run, `sequenza` a un piano con gli stessi ID e confini dei lotti diversi;
    - `esito`: conforme solo con la preparazione valida e, se richiesto, il criterio rispettato.
    Uscita 0 conforme, 1 preparazione non valida, 3 preparazione valida e confronto non superato (criterio non
    rispettato o riferimento malformato); la causa compare nel rapporto e nella riga CONFRONTO dell'output."""
    t0 = time.time()
    if (riferimento is None) != (criterio is None):
        raise ValueError("--riferimento-consumati e --criterio vanno dati insieme")
    if criterio is not None and criterio not in piani.CRITERI:
        raise ValueError(f"criterio {criterio!r}, ammessi {sorted(piani.CRITERI)}")
    provenance.refuse_existing(out)
    out.mkdir(parents=True)
    rep: dict = {**identita(None, None, con_gpu=False), "modalita": "verifica-cpu", "ricetta": {"file": str(path)}}
    prep = None
    try:
        prep = prepara_ricetta(path, env, log)
        rep.update(config=prep["cfg"], **prep["rapporto"])
        (out / "piano.tsv").write_text(prep["piano"].tsv(), encoding="utf-8")
        rep["preparazione"] = {"esito": "valida"}
    except Exception as exc:
        rep["preparazione"] = {"esito": "non valida", "errore": f"{type(exc).__name__}: {exc}"}
        traceback.print_exc()
    rep["cuda_inizializzata"] = bool(torch.cuda.is_initialized())
    if rep["cuda_inizializzata"] and rep["preparazione"]["esito"] == "valida":
        rep["preparazione"] = {"esito": "non valida", "errore": "CUDA inizializzata durante la verifica"}
    valida = rep["preparazione"]["esito"] == "valida"
    if riferimento is None:
        rep["confronto_consumati"] = None
    elif not valida:
        rep["confronto_consumati"] = {"file": str(riferimento), "criterio": criterio,
                                      "definizione": piani.CRITERI[criterio], "esito": "non eseguito",
                                      "rispettato": None, "motivo": "confronto non eseguito: preparazione non valida"}
    else:
        try:
            conf = piani.confronta_consumati(prep["piano"], riferimento, criterio)
            rep["confronto_consumati"] = {**conf, "esito": "rispettato" if conf["rispettato"] else "non rispettato"}
        except Exception as exc:  # riferimento illeggibile o malformato: il confronto fallisce con la causa
            rep["confronto_consumati"] = {"file": str(riferimento), "criterio": criterio,
                                          "definizione": piani.CRITERI[criterio], "esito": "fallito",
                                          "rispettato": False, "errore": f"{type(exc).__name__}: {exc}"}
    conf = rep["confronto_consumati"]
    rispettato = conf is None or conf["rispettato"] is True
    rep["esito"] = "conforme" if valida and rispettato else "non conforme"
    if not valida:
        rep["errore"] = rep["preparazione"]["errore"]
    elif conf is not None and conf["esito"] == "fallito":
        rep["errore"] = f"confronto col criterio {criterio} fallito: {conf['errore']}"
    elif not rispettato:
        rep["errore"] = f"criterio {criterio} non rispettato: {piani.CRITERI[criterio]}"
    code = USCITA_CONFORME if rep["esito"] == "conforme" else USCITA_NON_CONFORME if not valida else USCITA_CRITERIO
    rep["uscita"] = code
    rep["durata_s"] = round(time.time() - t0, 1)
    target = out / f"verifica-{job}.json"
    provenance.write_new_json(target, rep)
    print("PREPARAZIONE: " + ("valida" if valida else f"non valida ({rep['preparazione']['errore']})"), flush=True)
    if conf is not None:
        stato = {"rispettato": "rispettato", "non rispettato": "NON rispettato", "non eseguito": "non eseguito",
                 "fallito": f"FALLITO ({conf.get('errore')})"}[conf["esito"]]
        print(f"CONFRONTO con {riferimento}, criterio {criterio} ({piani.CRITERI[criterio]}): {stato}", flush=True)
    print(f"ESITO: {rep['esito']}, uscita {code} ({rep['durata_s']} s) -> {target}", flush=True)
    return code


def esegui_ricetta(path: Path, job: str, verifica: bool = False, out: Path | None = None,
                   riferimento: Path | None = None, criterio: str | None = None, env=None, device=None,
                   log=stampa, fino_al_passo: int | None = None, profilo=None, continua=False) -> int:
    """Ingresso unico del training (`ricetta RICETTA`) e sua verifica CPU (`--verifica`, verifica_ricetta).

    Avvio ordinario: ricetta validata; dispositivo CUDA (o `device`); esclusiva della destinazione (ricette.esclusiva),
    presa prima di decidere fra creazione e ripresa e tenuta fino all'ultima scrittura del job. Con l'esclusiva:
    prepara_ricetta; per una destinazione nuova la registrazione di ricetta, config, piano.tsv e piano.json, pubblicati
    insieme; modello con l'adapter iniziale; manifest-<job>.json; addestra con il piano registrato, con ripresa se la
    destinazione è una ripresa compatibile; valutazioni della config; esito-<job>.json. Uscita 0 se conforme, 1 se
    non conforme o interrotto da un errore registrato nell'esito, 4 se un altro processo tiene l'esclusiva: allora il
    job si ferma prima di ogni scrittura nella destinazione. Un controllo della preparazione fallito solleva ValueError
    prima del modello."""
    if continua and (verifica or fino_al_passo is None):
        raise ValueError("continuazione senza limite o con verifica")
    if fino_al_passo is not None:
        if verifica:
            raise ValueError("--fino-al-passo non ammesso con --verifica")
        if type(fino_al_passo) is not int or fino_al_passo <= 0:
            raise ValueError("--fino-al-passo richiede un intero positivo")
    if verifica:
        if out is None:
            raise ValueError("--verifica richiede --out, una cartella nuova")
        return verifica_ricetta(path, job, out, riferimento, criterio, env, log)
    if riferimento is not None or criterio is not None:
        raise ValueError("--riferimento-consumati e --criterio valgono solo con --verifica")
    t0 = time.time()
    caricata = carica_ricetta(path)
    dest = ricette.percorsi(caricata[0], env)["destinazione"]
    if "tratto" in caricata[0]:
        if continua or any(x is not None for x in (profilo,device,env,fino_al_passo)):
            raise ValueError("solo copia isolata dal job tecnico")
        import architetture_copie
        return architetture_copie.esegui(path,caricata,job)
    if "fase" in caricata[0]:
        if continua or profilo is not None:
            raise ValueError("fase tecnica incompatibile")
        import calibrazione_trainer
        calibrazione_trainer.guardia(path, caricata[0], dest, job)
        if ("autorizzazione" not in caricata[0] and fino_al_passo in (None, caricata[1]["salvataggi"][-1])
                and not os.path.lexists(dest)):
            # Anche con un solo ingresso CLI la ripresa al bivio richiede un altro processo.
            import subprocess
            n = caricata[1]["salvataggi"][0]
            subprocess.run([sys.executable, "-u", "-B", __file__, "ricetta", str(path),
                            "--fino-al-passo", str(n)], check=True)
    if device is None:
        if not torch.cuda.is_available():
            sys.exit("CUDA non disponibile")
        device = torch.device("cuda", 0)
    with contextlib.ExitStack() as stack:
        try:
            lock = stack.enter_context(ricette.esclusiva(dest, job, ricetta=str(path), ricetta_sha256=caricata[2]))
        except ricette.DestinazioneOccupata as exc:
            print(f"DESTINAZIONE OCCUPATA: {exc}", file=sys.stderr, flush=True)
            return USCITA_OCCUPATA
        celle = {f"mv-{v}-{s}" for v in ("c3","diretto") for s in ("compatta","esplicita")}
        if (celle.intersection((path.stem, dest.name, caricata[0]["nome"]))
                or os.environ.get("SLURM_JOB_NAME","").startswith("mv-mt-")):
            if continua or os.path.lexists(dest) or os.path.lexists(ricette.cartella_registrazione(dest)):
                raise ValueError("la matrice richiede una destinazione nuova")
            import matrice_catena as MC
            controllo = MC.prima(path, fino_al_passo, caricata, job, dest, device)
            code = _addestra_ricetta(path, job, caricata, lock, env, device, log, t0, fino_al_passo,
                                      profilo, matrice=controllo)
            if code == 0:
                controllo.certifica()
            return code
        if continua:
            import continuazione_job as K
            controlla = K.prima(path,fino_al_passo,caricata,job,dest,True)
            code = _addestra_ricetta(path, job, caricata, lock, env, device, log, t0, fino_al_passo, profilo, controlla)
            if code==0:
                K.conclusione(job)
            return code
        if (path.name.startswith("mv-sviluppo-1024-") or dest.name.startswith("mv-sviluppo-1024-")
                or caricata[0]["nome"].startswith("mv-sviluppo-1024-")
                or os.environ.get("SLURM_JOB_NAME","").startswith(("mv-sv-t-","mv-ct-t-","mv-cp-t-"))):
            raise ValueError("sviluppo senza continuazione autorizzata")
        return _addestra_ricetta(path, job, caricata, lock, env, device, log, t0, fino_al_passo, profilo)


def _addestra_ricetta(path: Path, job: str, caricata: tuple, lock: dict, env, device, log, t0: float,
                      fino_al_passo: int | None, profilo=None, verifica_lotto=None, matrice=None) -> int:
    """Corpo dell'avvio ordinario di esegui_ricetta, con l'esclusiva della destinazione già presa."""
    prep = prepara_ricetta(path, env, log, caricata=caricata)
    ric, cfg, paths, pn = prep["ricetta"], prep["cfg"], prep["percorsi"], prep["piano"]
    dest = paths["destinazione"]
    if "fase" in ric:
        import calibrazione_trainer
        return calibrazione_trainer.avvio(sys.modules[__name__], prep, device, fino_al_passo, job, t0)
    nuova = prep["rapporto"]["destinazione"]["stato"] == "nuova"
    if matrice is not None:
        if not nuova or os.path.lexists(dest) or os.path.lexists(ricette.cartella_registrazione(dest)):
            raise ValueError("destinazione della matrice occupata")
        matrice.preparazione(prep, fino_al_passo)
    max_passi = None
    if fino_al_passo is not None:
        # Sotto esclusiva, prima del run o del manifest, bastano i metadati di stato.pt.
        # addestra carica i tensori sul dispositivo e gestisce anche la ripresa con zero passi.
        if fino_al_passo > len(pn.lotti):
            raise ValueError(f"--fino-al-passo {fino_al_passo} supera i {len(pn.lotti)} passi del piano")
        ultimo = ultimo_checkpoint(dest)
        inizio = 0
        if ultimo is not None:
            inizio = torch.load(ultimo / "stato.pt", weights_only=True, map_location="meta", mmap=True)["passo"]
            if type(inizio) is not int or inizio < 0 or ultimo.name != f"passo-{inizio:06d}":
                raise ValueError(f"checkpoint {ultimo} incoerente con il passo {inizio} di stato.pt")
        if fino_al_passo < inizio:
            raise ValueError(f"--fino-al-passo {fino_al_passo} precede il checkpoint al passo {inizio}")
        if verifica_lotto is not None and (nuova or inizio!=verifica_lotto.inizio or
                                           fino_al_passo!=verifica_lotto.limite):
            raise ValueError("stato di continuazione")
        max_passi = fino_al_passo - inizio
        log(f"--fino-al-passo {fino_al_passo} su {len(pn.lotti)} passi, ripartenza da {inizio}, "
            f"{max_passi} aggiornamenti previsti")
    report = {**identita(None, cfg), **prep["rapporto"], "esclusiva": lock}
    if nuova:
        report["registrazione"] = ricette.registra_destinazione(dest, ric, cfg, pn)
    model, processor, report["modello"] = modello_reale(cfg, device, adapter=paths["adapter_iniziale"],
                                                        controlla_blocco=False)
    report["modello"]["prodotti_proiettori"] = model.projector_matmul
    effettiva = precisione_effettiva(model)
    report["precisione"] = {"richiesta": {"vision_precision": ric["modello"]["vision_precision"],
                                          "prodotti_proiettori": ric["modello"]["prodotti_proiettori"]},
                            "addestramento": effettiva,
                            "attesa": precisione_attesa(cfg, effettiva["prodotti_strati"]),
                            "valutazione": {"encoder_pesi": effettiva["encoder_pesi"],
                                            "prodotti_proiettori": (PRODOTTI_VALUTAZIONE if prodotti_proiettori(cfg)
                                                                    != PRODOTTI_STORICI else effettiva["prodotti_proiettori"]),
                                            "generazione_batch": cfg["generazione_batch"]}}
    if matrice is not None:
        matrice.modello(report)
    provenance.write_new_json(dest / f"manifest-{job}.json", report)
    esito: dict = {"job_id": job, "ricetta": ric["nome"], "destinazione": str(dest)}
    if fino_al_passo is not None:
        esito["fino_al_passo"] = fino_al_passo
    try:
        if model.projector_matmul != ric["modello"]["prodotti_proiettori"]:
            raise RuntimeError(f"prodotti dei proiettori {model.projector_matmul!r}, ricetta "
                               f"{ric['modello']['prodotti_proiettori']!r}")
        if effettiva != report["precisione"]["attesa"]:
            raise RuntimeError(f"precisione del modello {effettiva}, attesa {report['precisione']['attesa']}")
        valuta = valutatore(model, processor, cfg, dest, paths["corpus"], paths["insiemi"], len(pn.lotti), device,
                            esito, log=log, manifest=prep["manifest"])
        a = addestra(model, processor, prep["scene"], prep["png"], cfg, dest, device, log=log, riprendi=not nuova,
                     valuta=valuta, piano=pn, max_passi=max_passi, profilo=profilo, verifica_lotto=verifica_lotto,
                     **({} if matrice is None else {"matrice": matrice}))
        esito["addestramento"] = a
        if a["passo_iniziale"] == 0:
            a["inizializzazione_verificata"] = a["impronta_addestrabili_iniziale"] == report["inizializzazione"]["impronta_tensori"]
            a["ok"] = a["ok"] and a["inizializzazione_verificata"]
        a["piano_registrato"] = not ricette.differenze(a["piano"], json.loads((dest / "piano.json").read_text()))
        a["ok"] = a["ok"] and a["piano_registrato"]
        esito["esito"] = "conforme" if a["ok"] else "non conforme"
    except Exception as exc:
        esito["errore"] = f"{type(exc).__name__}: {exc}"
        esito["esito"] = "non conforme"
        traceback.print_exc()
    esito["durata_s"] = round(time.time() - t0, 1)
    target = dest / f"esito-{job}.json"
    provenance.write_new_json(target, esito)
    print(f"ESITO: {esito['esito']} ({esito['durata_s']} s) -> {target}", flush=True)
    return USCITA_CONFORME if esito["esito"] == "conforme" else USCITA_NON_CONFORME


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predici")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--checkpoint", help="nome della cartella in checkpoint/ (default: l'ultimo)")
    p.add_argument("--insiemi", type=Path)
    p.add_argument("--insieme", choices=("sviluppo", "riservato"))
    p.add_argument("--pacchetto", type=Path, help="pacchetto diagnostico al posto di --insiemi e --insieme")
    p.add_argument("--neutre", action="store_true", help="controllo T2: immagini bianche della stessa dimensione")
    p.add_argument("--conferma-riservato", action="store_true", help="una valutazione per run, annotata nel ledger")
    p.add_argument("--out", type=Path, required=True, help="predizioni.jsonl (file nuovo)")
    p.add_argument("--solo-id", type=Path, help="file con gli ID da valutare (verifica su poche immagini)")
    p.add_argument("--generazione-batch", type=int, help="sostituisce generazione_batch della config del run")
    i = sub.add_parser("inizializza", help="CPU: adapter nuovo e ricetta in ${OUTPUT_ROOT}/iniziali/<nome>")
    i.add_argument("ricetta", type=Path, help="ricetta con il solo seme in modello.adapter_iniziale")
    r = sub.add_parser("ricetta", help="ingresso unico: training (o verifica CPU) da una ricetta limite-vl-ricetta/1")
    r.add_argument("ricetta", type=Path, help="config/runs/<run>.json")
    r.add_argument("--fino-al-passo", type=int, metavar="N",
                   help="ferma il training dopo N aggiornamenti complessivi, con piano e schedule invariati")
    r.add_argument("--continua",action="store_true")
    r.add_argument("--verifica", action="store_true",
                   help="solo CPU: stessi caricamento, controlli e piano dell'avvio ordinario, poi stop prima di CUDA")
    r.add_argument("--out", type=Path, help="con --verifica: cartella nuova per verifica-<job>.json e piano.tsv")
    r.add_argument("--riferimento-consumati", type=Path,
                   help="con --verifica e --criterio: consumati.tsv di un run da confrontare col piano")
    r.add_argument("--criterio", choices=sorted(piani.CRITERI),
                   help="con --riferimento-consumati: " + "; ".join(f"{k}: {v}" for k, v in piani.CRITERI.items()))
    args = ap.parse_args()
    if args.cmd == "inizializza":
        print(inizializza(args.ricetta))
        return 0
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("pilota1_addestramento.py va eseguito in un job SLURM")
    job = os.environ["SLURM_JOB_ID"]
    if args.cmd == "ricetta":
        if args.continua:
            from continuazione_origini import LIMITE
            if sys.argv[1:]!=["ricetta",str(args.ricetta),"--fino-al-passo",str(LIMITE),"--continua"]:
                ap.error("continuazione non canonica")
        if not args.verifica and (args.out or args.riferimento_consumati or args.criterio):
            sys.exit("--out, --riferimento-consumati e --criterio valgono solo con --verifica")
        if args.verifica and not args.out:
            sys.exit("--verifica richiede --out, una cartella nuova")
        if (args.riferimento_consumati is None) != (args.criterio is None):
            sys.exit("--riferimento-consumati e --criterio vanno dati insieme: coppie per riprodurre un run, sequenza "
                     "per gli stessi ID con altri confini dei lotti")
        return esegui_ricetta(args.ricetta, job, verifica=args.verifica, out=args.out,
                              riferimento=args.riferimento_consumati, criterio=args.criterio,
                              fino_al_passo=args.fino_al_passo,continua=args.continua)
    if (args.pacchetto and (args.insiemi or args.insieme or args.neutre)) or (
            not args.pacchetto and not (args.insiemi and args.insieme)):
        sys.exit("servono --insiemi e --insieme, oppure solo --pacchetto (senza --neutre)")
    if args.insieme == "riservato" and not args.conferma_riservato:
        sys.exit("il riservato si valuta una volta per run: serve --conferma-riservato")
    if not torch.cuda.is_available():
        sys.exit("CUDA non disponibile")
    device = torch.device("cuda", 0)
    t0 = time.time()
    cfg = valida_config(json.loads((args.run / "config.json").read_text()))
    ck = args.run / CHECKPOINT_DIR / args.checkpoint if args.checkpoint else ultimo_checkpoint(args.run)
    if ck is None or not ck.is_dir():
        sys.exit(f"checkpoint assente in {args.run}")
    provenance.refuse_existing(args.out)
    report = identita(args, cfg)
    report["checkpoint"] = str(ck)
    if args.pacchetto:
        rows, images, report["pacchetto"] = pacchetto_diagnostico(args.pacchetto)
    else:
        rows, images, report["pacchetto"] = pacchetto(args.insiemi, args.insieme, args.neutre)
    if args.solo_id:
        wanted = [x for x in args.solo_id.read_text().split() if x]
        known = {r["id"] for r in rows}
        if set(wanted) - known:
            sys.exit(f"ID non presenti negli ingressi: {sorted(set(wanted) - known)[:5]}")
        rows = [r for r in rows if r["id"] in set(wanted)]
        report["solo_id"] = {"file": str(args.solo_id), "id": len(rows)}
    if args.generazione_batch:
        cfg = {**cfg, "generazione_batch": args.generazione_batch}
        report["generazione_batch"] = args.generazione_batch
    model, processor, report["modello"] = modello_reale(cfg, device, adapter=ck)
    provenance.write_new_json(args.out.with_suffix(f".manifest-{job}.json"), report)
    esito = {"job_id": job}
    try:
        preds, info = predici_misurato(model, processor, rows, images, cfg, device)
        dati.scrivi_predizioni(args.out, preds)
        esito.update(esito="conforme", predizioni=str(args.out), **info)
    except Exception as exc:
        esito.update(esito="non conforme", errore=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
    esito["durata_s"] = round(time.time() - t0, 1)
    target = args.out.with_suffix(f".esito-{job}.json")
    provenance.write_new_json(target, esito)
    print(f"ESITO: {esito['esito']} ({esito['durata_s']} s) -> {target}", flush=True)
    return 0 if esito["esito"] == "conforme" else 1


if __name__ == "__main__":
    sys.exit(main())
