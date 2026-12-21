"""Encoder SigLIP2 in BF16 sul checkpoint C3 (docs/SCHEDA_PILOTA_1.md §24, job 32236-32240): le definizioni che il
confronto ha registrato e che l'efficienza del §25 (limite_vl.f1_efficienza, scripts/f1_efficienza.py) riusa.

- **Checkpoint**: C3 al passo 3.605 (run 32194, `outputs/f1-architetture-3/run/C/checkpoint/passo-003605`), in sola
  lettura, con l'adapter ADAPTER_SHA256 e l'architettura ARCHITETTURA.
- **Config e condizioni**: la config registrata di C3 (`config/runs/f1-architetture-3-C.json`, CONFIG_SHA256);
  config_condizione la copia col solo `vision_precision` della condizione FP32 o BF16. Con BF16 l'encoder è in bfloat16,
  compresa la `post_layernorm`, e le feature tornano float32 al confine con i proiettori (modeling._encode_groups).
- **Pacchetti**: i sette di sviluppo (PACCHETTI, RIGHE_PACCHETTO); il riservato resta chiuso. Il campione della
  riproduzione ha le prime RIGHE_CAMPIONE righe di ciascuno; un disaccordo è ammesso come quasi-pareggio bf16
  (QUASI_PAREGGIO) e le uscite si confrontano ID per ID (confronta_predizioni).
- **Latenza e memoria**: i 40 ingressi del campione CAMPIONE_LATENZA_SHA256 e i metodi LATENZA e MEMORIA.

I sottocomandi del confronto FP32/BF16 (verifica, collaudo, inferenza, memoria, latenza, punteggio), i loro launcher,
le costanti del 32224 e la lettura registrata si leggono alla revisione 20d5672, per esempio con
`git show 20d5672:src/limite_vl/f1_encoder_bf16.py`.

Solo libreria standard.
"""
from __future__ import annotations

import copy
import hashlib
import json

from . import f1_selezione_3 as S3

VARIANTE = "C3"
RUN = "outputs/f1-architetture-3/run/C"
JOB_RUN = 32194
PASSO = 3605
CHECKPOINT = f"{RUN}/checkpoint/passo-{PASSO:06d}"
ADAPTER_SHA256 = "8b5e5c19c8c887cc49478161c2ae2f36750bfde7164979472cc2b265f7603e80"
CONFIG = S3.CONFIG[VARIANTE]
CONFIG_SHA256 = S3.CONFIG_SHA256[VARIANTE]
ARCHITETTURA = (24, ((8, 0), (16, 1)), "rms", S3.NORMA_RAMI)
GPU_RUN = "23fa2f27-82fd-0d5c-540f-29ab2bef077a"  # H100 dei run 32162-32224

CONDIZIONI = ("FP32", "BF16")
PRECISIONE = {"FP32": "fp32", "BF16": "bf16"}  # VLConfig.vision_precision
ATTENZIONE = "sdpa"  # encoder e decoder, in entrambe le condizioni

# pacchetti di sviluppo valutati: quelli del primario e del supplemento, poi i descrittivi (sviluppo v4, elenco)
PACCHETTI_PRIMARIO = ("pilota-sviluppo", "lettere-sviluppo", "mm-sviluppo", "mm-sviluppo-stile-nuovo", "supplemento-32090")
PACCHETTI_DESCRITTIVI = ("f1-sviluppo", "elenco-sviluppo")
PACCHETTI = PACCHETTI_PRIMARIO + PACCHETTI_DESCRITTIVI
RIGHE_CAMPIONE = 8  # riproduzione FP32: le prime 8 righe di ogni pacchetto (56 in tutto)
QUASI_PAREGGIO = S3.QUASI_PAREGGIO  # 0,125
MAX_NUOVI_TOKEN = 32
TOLLERANZA_NORM = 1e-4  # ingresso della prima matrice contro il calcolo indipendente in float64 (scarto relativo)

# righe dei pacchetti di sviluppo (predizioni del run 32194 al passo 3.605, rapporto 32191-32197)
RIGHE_PACCHETTO = {"elenco-sviluppo": 214, "f1-sviluppo": 2608, "lettere-sviluppo": 180, "mm-sviluppo": 756,
                   "mm-sviluppo-stile-nuovo": 384, "pilota-sviluppo": 900, "supplemento-32090": 124}

# campione della latenza (job 32127, config/diagnosi/f1-architetture-2-rami-campione.json): i 40 ingressi del §25
CAMPIONE_LATENZA_SHA256 = "fede23cf0e41e74ba51b81bbba3fc5b2f87efc77f4f83ab30e88fd1c511256bc"

LATENZA = {
    "ingressi": "i 40 esempi di config/diagnosi/f1-architetture-2-rami-campione.json (job 32127, sha256 fede23cf…): "
                "geometria v4 2 per famiglia, grafici, formule e pagine 4 per stile noto e 4 per stile nuovo, 4 PlotQA "
                "(compresi i due grafici da 40×76 patch) e 4 UniMER; byte dei PNG e domande dei pacchetti, sha256 "
                "controllati",
    "modelli": "C3 al passo 3.605 in FP32 e in BF16 (stesso adapter, stessi snapshot), caricati insieme nello stesso "
               "job sulla stessa H100",
    "batch": 1, "riscaldamento": 3, "giri": 5, "ripetizioni": 5,
    "ordine": "nel giro k le condizioni nell'ordine FP32, BF16 ruotato di k posizioni (alternate); dentro la condizione "
              "gli ingressi nell'ordine del campione, ciascuno ripetuto `ripetizioni` volte di fila",
    "ttft": "dal PNG in memoria e dal testo della domanda (decodifica, patch, token) al primo token greedy sulla CPU: "
            "processore, copia sulla GPU, forward con la cache (encoder, proiettori, decoder), logit dell'ultima "
            "posizione, argmax e .item()",
    "prefill": "dal lotto già sulla GPU (sincronizzato) alla fine del forward con la cache e dei logit dell'ultima "
               "posizione (sincronizzato)",
    "sintesi": "per variante e giro la media sui 40 ingressi della mediana delle ripetizioni; latenza = mediana dei "
               "giri; variabilità = massimo − minimo dei giri",
    "parita": "|TTFT_FP32 − TTFT_BF16| ≤ massimo fra le due variabilità",
    "controllo": "il token di ogni misura cronometrata (argmax calcolato dentro il tempo) è uguale a quello di "
                 "generate() con un token nuovo nella stessa condizione, salvo quasi-pareggi bf16 (distanza fra i primi "
                 "due logit ≤ 0,125, calcolata dopo la fine del tempo); l'argmax cronometrato è uno dei massimi dei "
                 "logit e i pareggi esatti si riportano; lo stesso per il controllo separato del §22.5",
    "descrittivo": "tempo di encoder e proiettori (encode_visual sincronizzato) per ingresso, 5 ripetizioni dopo i giri, "
                   "fuori dalla lettura"}

MEMORIA = {
    "processi": "un processo nuovo per condizione (FP32, poi BF16), una sola configurazione residente",
    "ingressi": "i 40 ingressi della latenza, batch 1",
    "dopo_il_caricamento": "torch.cuda.memory_allocated e memory_reserved dopo il caricamento e la sincronizzazione; "
                           "occupata sul dispositivo da torch.cuda.mem_get_info",
    "picco": "per ingresso, dopo reset_peak_memory_stats: forward con la cache e logit (come la TTFT), poi generate() "
             "greedy di al più 32 token; picco allocato (max_memory_allocated) e riservato (max_memory_reserved), per "
             "ingresso e massimo sui 40",
    "unita": "GiB = 2^30 byte"}


def json_canonico(x) -> bytes:
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def config_condizione(cfg: dict, condizione: str) -> dict:
    """Config della condizione: quella registrata di C3 col solo vision_precision della condizione (copia)."""
    if condizione not in CONDIZIONI:
        raise ValueError(f"condizione {condizione!r}, ammesse {CONDIZIONI}")
    out = copy.deepcopy(cfg)
    out["vision_precision"] = PRECISIONE[condizione]
    return out


def differenze_config(a: dict, b: dict) -> list[str]:
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def sha256_config(cfg: dict) -> str:
    return hashlib.sha256(json_canonico(cfg)).hexdigest()


def campione_riproduzione(righe_per_pacchetto: dict[str, list[dict]]) -> dict[str, list[str]]:
    """ID del campione della riproduzione FP32: le prime RIGHE_CAMPIONE righe di ogni pacchetto, nell'ordine del file."""
    if sorted(righe_per_pacchetto) != sorted(PACCHETTI):
        raise ValueError(f"pacchetti {sorted(righe_per_pacchetto)}, attesi {sorted(PACCHETTI)}")
    return {p: [r["id"] for r in righe_per_pacchetto[p][:RIGHE_CAMPIONE]] for p in PACCHETTI}


def stesse_uscite(a: dict, b: dict) -> bool:
    """Stessa predizione: testo, EOS e token generati."""
    return (a["testo"], bool(a["eos"]), int(a["token_generati"])) == (b["testo"], bool(b["eos"]), int(b["token_generati"]))


def confronta_predizioni(nuove: list[dict], archiviate: list[dict]) -> dict:
    """Confronto ID per ID (stessi ID, una volta ciascuno): uguali, diversi (ID) e ID mancanti o in più."""
    na, nb = {p["id"]: p for p in nuove}, {p["id"]: p for p in archiviate}
    comuni = sorted(set(na) & set(nb))
    diversi = [i for i in comuni if not stesse_uscite(na[i], nb[i])]
    return {"righe": len(nuove), "righe_archiviate": len(archiviate), "comuni": len(comuni),
            "uguali": len(comuni) - len(diversi), "diversi": diversi,
            "mancanti": sorted(set(nb) - set(na)), "in_piu": sorted(set(na) - set(nb)),
            "duplicati": len(nuove) - len(na),
            "identiche": not diversi and set(na) == set(nb) and len(nuove) == len(na) == len(archiviate)}
