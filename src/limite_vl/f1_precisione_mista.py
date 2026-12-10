"""Precisione mista e batch per i training di C3 (docs/SCHEDA_PILOTA_1.md §26; incarico di Davide del 2026-12-06):
collaudo breve su H100, registrato qui prima del job. Davide ha scelto la precisione mista per i training successivi;
il collaudo ne misura il guadagno e indica il batch da portare alla ricerca degli iperparametri. Training completo,
ricerca dei learning rate, loss nuova e qualità finale restano per la fase successiva.

**Stato e dati.** Config registrata di C3 (`config/runs/f1-architetture-3-C.json`, loss storica `chunked_ce`) dallo
stato del passo 3.500 del run 32194 (adapter, NorMuon/AdamW e schedule; sha256 della verifica 32241, sola lettura).
Minibatch reali del run ricostruiti come nel trainer e controllati contro `consumati.tsv` e `passi.jsonl`.

**1. Precisione a batch 16** sui minibatch 3.500-3.507 del collaudo 32245, stesso stato, stessi learning rate:
- RIF (riferimento 32194): SigLIP2 e proiettori in FP32, Violetto in BF16;
- MISTA (scelta di Davide): SigLIP2 e Violetto congelati in BF16; prodotti di fc1 e fc2 del principale e dei rami in BF16
  (`set_projector_matmul("bf16")`); pesi addestrabili, stati degli ottimizzatori, norm, GELU, RMS e somma della
  reiniezione in FP32; LayerNorm affine dopo lo shuffle nei rami 8 e 16 (GESTIONE_MISTA).
Un solo processo: un modello, un adapter e un ottimizzatore; le due torri di SigLIP2 (FP32 e BF16 = FP32 arrotondata)
restano caricate e si scambiano fuori dai tempi. Esame dei dtype su un passo completo per condizione (registro degli
operatori aten per regione, dtype di pesi, gradienti e stati), prodotti dei proiettori contro float64 sugli stessi
fattori (uscita, gradiente dell'ingresso e della matrice). Confronto numerico per minibatch, dallo stesso stato, con
RIPETIZIONI ripetizioni alternate per condizione: loss, finitezza dei gradienti, norma prima del clip, differenza relativa
dell'aggiornamento dei proiettori (principale, 8, 16) col rumore fra ripetizioni della stessa condizione. Tempi di passi
completi (forward, loss, backward, clip, ottimizzatori, schedule) dopo il riscaldamento, a giri alternati (TEMPI).

**2. Batch con la precisione mista** su gruppi di 32 esempi reali: le coppie di minibatch consecutivi (2k, 2k + 1) del
run, cioè i lotti che vedrebbe un training a batch 32 nello stesso ordine. Quattro gruppi standard dai minibatch del
punto 1 e quattro lunghi (`gruppi_lunghi` su `passi.jsonl`: lunghezza riempita massima, poi somma, poi k).
- B16: due passi ordinari da 16 (i minibatch originali), riferimento di velocità sui 32 esempi;
- B32F: un passo sui 32 esempi nell'ordine originale, padding unico;
- B32A: due microbatch da 16 dentro il gruppo, i 16 più corti e i 16 più lunghi per lunghezza della sequenza
  multimodale (`dividi_microbatch`), padding separato; loss di ciascun microbatch pesata sul totale dei token
  supervisionati dei 32 esempi (`pesi_microbatch`), gradiente accumulato; clip, ottimizzatori e schedule una volta.
Esempi al secondo, tempo per passo o aggiornamento, variabilità fra giri, posizioni di padding, picco di memoria
allocata; per B32F contro B32A anche loss e aggiornamento dallo stesso stato. Un esaurimento di memoria di B32F si
registra col gruppo e la prova continua con B32A.

**3. Integrazione nel trainer operativo** (scheda §26.5, dopo la decisione di Davide sulla precisione mista): la
ricetta RICETTA_INTEGRAZIONE è quella del 32194 con `vision_precision` e `prodotti_proiettori` "bf16" (DIFFERENZE_AMMESSE:
stesso piano, coda STORICA, ottimizzatori, adapter iniziale e cadenza diagnostica a ogni passo). La sua destinazione
riparte dallo stato del passo 3.500 del 32194 (adapter, ottimizzatori e schedule, con consumati.tsv e passi.jsonl fino
al passo 3.500), copiato in sola lettura e verificato (integrazione-prepara); poi il normale slurm/train.sbatch, con
un'interruzione durante la valutazione dopo il primo passo e la ripresa. Il passo 3.500 del trainer si confronta con la
MISTA del collaudo 32264 sullo stesso stato, minibatch e coda (TOLLERANZE_INTEGRAZIONE): loss, norma del gradiente
prima del clip, norme per gruppo dei gradienti e dell'aggiornamento; più la precisione effettiva di torre, proiettori,
adapter e stati degli ottimizzatori, la sonda dei prodotti in ogni passo e in ogni valutazione e l'aggiornamento del
passo 3.500 riletto dai checkpoint 3.500 e 3.501. I passi successivi si riportano accanto al 32194, senza criterio.

Solo libreria standard; il riservato resta chiuso.
"""
from __future__ import annotations

import statistics

from . import f1_efficienza as FE

SERIE = "f1-precisione-mista"
VARIANTE = FE.VARIANTE  # C3
RUN = FE.RUN
JOB_RUN = FE.JOB_RUN  # 32194
CONFIG = FE.CONFIG
CONFIG_SHA256 = FE.CONFIG_SHA256
ARCHITETTURA = FE.ARCHITETTURA
PASSO_STATO = FE.PASSO_STATO_LOSS  # 3.500
CHECKPOINT_STATO = FE.CHECKPOINT_LOSS
PASSI_TOTALI_RUN = FE.PASSI_TOTALI_RUN  # 3.605
# sha256 dello stato del passo 3.500 registrati dalla verifica 32241 (verifica.json, sha256 VERIFICA_32241_SHA256)
STATO_SHA256 = {"vl_adapter.safetensors": "4130583c5b0bcbfff136758aeef1c65abb951e4f9cf7ebff2403774a6844d071",
                "stato.pt": "ba66490d9fcc99511504d5d557dde875dbf918fc7e0fe11bc2e8a70706e9072c",
                "vl_config.json": "1c5c64e005a401b73f79198c685d26ea23b6c4d2269095e245213cbabf8e2173"}
JOB_VERIFICA_32241 = 32241
VERIFICA_32241 = "outputs/f1-efficienza/verifica-32241/verifica.json"
VERIFICA_32241_SHA256 = "6cb24ba0bf16ef4b2d165d7f402de88c4de39a9dd437efbbaa2e4e3a1b93fb87"
PASSI_RUN_SHA256 = "e95afafca293f7102b66616b799a2c214ecfdb22d29f95e114b2c341926d1a38"  # run/C/passi.jsonl del 32194
CONSUMATI_RUN_SHA256 = "026d2edafacd436dd94c5540059f18ba1d61923a34a75f0bf6b7de0fc05c3476"  # run/C/consumati.tsv
GIB = 2 ** 30

# ---------------------------------------------------------------- 1. precisione a batch 16

CONDIZIONI = ("RIF", "MISTA")
RIF, MISTA = CONDIZIONI
VISION_PRECISION = {"RIF": "fp32", "MISTA": "bf16"}  # VLConfig.vision_precision (pesi e calcolo dell'encoder)
PRODOTTI_PROIETTORI = {"RIF": "fp32", "MISTA": "bf16"}  # set_projector_matmul
DTYPE_ENCODER = {"RIF": "torch.float32", "MISTA": "torch.bfloat16"}
GESTIONE_MISTA = {
    "encoder": "SigLIP2 congelato in bf16: la torre FP32 del riferimento arrotondata a bf16 (load_vision_tower con dtype "
               "bf16, come from_pretrained con vision_precision bf16), attenzione sdpa, TF32 spento, sotto no_grad; "
               "feature convertite in float32 al confine coi proiettori (_encode_groups, scheda §24)",
    "decoder": "Violetto congelato in bf16, invariato rispetto al riferimento",
    "prodotti_proiettori": "fc1 e fc2 del principale e dei rami 8 e 16 (ProjectorLinear con matmul bf16): ingresso "
                           "float32 e matrice float32 convertiti in bf16 a ogni forward, torch.mm(bf16, bf16, "
                           "out_dtype=float32), bias float32 sommato in float32; nel backward gradiente in arrivo "
                           "arrotondato a bf16, gradiente dell'ingresso e della matrice con fattori bf16, accumulo e "
                           "uscita float32",
    "pesi_e_stati": "pesi addestrabili (proiettori, γ e β, block_norm, delimitatori) e gradienti float32; stati di NorMuon "
                    "(B, nu) e di AdamW float32; Polar Express di NorMuon in bf16 come nel riferimento",
    "norm_gelu": "LayerNorm per patch del principale, block_norm (LayerNorm affine dopo lo shuffle) dei rami 8 e 16 e GELU "
                 "in float32",
    "reiniezione": "RMS dello stato e somma (reinjection_sum) in float32, un solo arrotondamento al dtype del decoder",
    "loss": "chunked_ce storica (testa di Violetto su tutte le posizioni, media sui token supervisionati)"}
PASSI = tuple(range(3500, 3508))  # minibatch reali del collaudo 32245
RIPETIZIONI = 3  # per condizione e minibatch, alternate
SEME_PASSO = FE.SEME_PASSO  # torch.manual_seed prima di ogni forward
PASSO_RIPRODUZIONE = 3500  # RIF riproduce loss e norma del gradiente del run (tolleranze di FE.TOLLERANZE_LOSS)
TOLLERANZE = {
    "prodotti_float64": 1e-4,  # uscita di fc1 e fc2, gradiente dell'ingresso e della matrice contro float64 (L2 relativo)
    "riproduzione_loss_relativa": FE.TOLLERANZE_LOSS["riproduzione_loss_relativa"],  # 1e-3
    "riproduzione_norma_gradiente_relativa": FE.TOLLERANZE_LOSS["riproduzione_norma_gradiente_relativa"],  # 1e-2
    "decoder_bf16_minimo": 0.99}  # quota degli elementi dei pesi di Violetto in bf16 (come nel §24)
TEMPI = {"riscaldamento": 2, "giri": 5,
         "ordine": "nel giro g, per il minibatch di indice i, le condizioni nell'ordine RIF, MISTA ruotato di g + i "
                   "posizioni; torre dell'encoder, prodotti dei proiettori e stato (adapter, ottimizzatori, schedule) "
                   "preparati e ripristinati prima di ogni passo, fuori dal tempo",
         "passo": "sincronizzazione, poi zero_grad, forward fino agli stati, chunked_ce, backward, clip del gradiente "
                  "(grad_clip della config), passo degli ottimizzatori e della schedule, sincronizzazione; minibatch già "
                  "sulla GPU: i tempi non comprendono il caricamento dei dati",
         "sintesi": "per giro media sui minibatch; mediana dei giri e variabilità (massimo − minimo dei giri); esempi "
                    "al secondo = 16 / tempo per passo",
         "memoria": "picco allocato per passo dopo reset_peak_memory_stats, massimo sui passi; con le due torri "
                    "dell'encoder residenti si riporta anche il valore netto, senza i byte della torre inattiva"}
LETTURA_PRECISIONE = [
    "guadagno della precisione mista a batch 16 = tempo per passo RIF − MISTA (mediane dei giri); distinguibile se "
    "supera la variabilità maggiore delle due condizioni; accelerazione = RIF / MISTA",
    "memoria: differenza dei picchi netti",
    "confronto numerico descrittivo: la scelta della precisione mista è di Davide; loss, norme e aggiornamenti si "
    "riportano col rumore fra ripetizioni della stessa condizione; il collaudo è conforme se i controlli tecnici "
    "registrati sono veri (gradienti finiti compresi)"]

PROIETTORI = ("principale", "8", "16")
PREFISSI = {"principale": "projector.", "8": "aux_projectors.8.", "16": "aux_projectors.16.",
            "delimitatori": "vision_token_embeds"}
MATMUL_ATEN = ("mm", "addmm", "bmm", "baddbmm", "matmul", "linear", "_scaled_dot_product_flash_attention",
               "_scaled_dot_product_efficient_attention", "_scaled_dot_product_cudnn_attention",
               "_scaled_dot_product_attention_math", "_flash_attention_forward", "_efficient_attention_forward",
               "convolution", "_convolution", "cudnn_convolution")
VISTE_ATEN = FE.VISTE_ATEN
FLOAT = ("torch.float32", "torch.bfloat16", "torch.float16", "torch.float64")
F32, B16 = "torch.float32", "torch.bfloat16"


def gruppo_tensore(nome: str) -> str | None:
    """Proiettore (o delimitatori) di un tensore addestrabile."""
    for g, pre in PREFISSI.items():
        if nome == pre or nome.startswith(pre):
            return g
    return None


def floating(dtypes: list[str]) -> list[str]:
    return [d for d in dtypes if d in FLOAT]


def operatori_proiettore(ops: list[dict], condizione: str, forme_attivazioni: list[list[int]],
                         forme_matrici: list[list[int]]) -> dict:
    """Registro di una chiamata di un proiettore nel forward del training (ops nell'ordine: {"op", "ingressi" (dtype),
    "forme", "uscite"}). forme_attivazioni = [[token, ingressi di fc1], [token, ingressi di fc2]], forme_matrici = forme
    di fc1.weight e fc2.weight.
    RIF: esattamente due moltiplicazioni (famiglia MATMUL_ATEN) con soli fattori float32 e uscita float32, nessuna
    uscita bf16. MISTA: esattamente due mm con fattori bf16 e uscita float32; fuori dalle viste le sole uscite bf16 sono
    quattro conversioni (_to_copy) da float32, le due attivazioni e le due matrici, con le forme attese. In entrambe:
    norm (native_layer_norm) e una GELU con ingressi e uscite float32."""
    mat = [o for o in ops if o["op"] in MATMUL_ATEN]
    norm = [o for o in ops if o["op"] in ("native_layer_norm", "layer_norm")]
    gelu = [o for o in ops if o["op"] == "gelu"]
    bf16_out = [o for o in ops if B16 in o["uscite"] and o["op"] not in VISTE_ATEN]
    out = {"moltiplicazioni": len(mat), "norm": len(norm), "gelu": len(gelu), "uscite_bf16": len(bf16_out)}
    norm_ok = bool(norm) and all(set(floating(o["ingressi"])) == {F32} and set(floating(o["uscite"])) == {F32}
                                 for o in norm)
    gelu_ok = len(gelu) == 1 and gelu[0]["ingressi"] == [F32] and gelu[0]["uscite"] == [F32]
    if condizione == RIF:
        mat_ok = len(mat) == 2 and all(set(floating(o["ingressi"])) == {F32} and o["uscite"] == [F32] for o in mat)
        conv_ok = not bf16_out
    elif condizione == MISTA:
        mat_ok = len(mat) == 2 and all(o["op"] == "mm" and o["ingressi"] == [B16, B16] and o["uscite"] == [F32]
                                       for o in mat)
        forme = sorted(list(o["forme"][0]) for o in bf16_out)
        attese = sorted([list(f) for f in forme_attivazioni] + [list(f) for f in forme_matrici])
        conv_ok = (len(bf16_out) == 4 and all(o["op"] == "_to_copy" and o["ingressi"] == [F32] for o in bf16_out)
                   and forme == attese)
    else:
        raise ValueError(f"condizione {condizione!r}")
    out.update(moltiplicazioni_ok=mat_ok, conversioni_ok=conv_ok, norm_ok=norm_ok, gelu_ok=gelu_ok,
               ok=bool(mat_ok and conv_ok and norm_ok and gelu_ok))
    return out


def operatori_reiniezione(ops: list[dict]) -> dict:
    """Registro di una chiamata di reinjection_sum (modalità rms): RMS (pow, mean, sqrt) e somma (mul, add) con soli
    ingressi e uscite float32; un solo arrotondamento al dtype del decoder (una conversione float32 → bf16, l'ultima
    operazione non di vista)."""
    calcolo = [o for o in ops if o["op"] not in VISTE_ATEN and o["op"] != "_to_copy"]
    nomi = {o["op"] for o in calcolo}
    conv_bf16 = [o for o in ops if o["op"] == "_to_copy" and o["uscite"] == [B16]]
    ultima = [o for o in ops if o["op"] not in VISTE_ATEN][-1:] if ops else []
    ok_f32 = bool(calcolo) and all(set(floating(o["ingressi"])) <= {F32} and set(floating(o["uscite"])) <= {F32}
                                   for o in calcolo)
    rms = {"pow", "mean", "sqrt"} <= nomi and {"mul", "add"} <= nomi
    out = {"operazioni": sorted(nomi), "calcolo_float32": ok_f32, "rms_e_somma": rms,
           "un_solo_arrotondamento": len(conv_bf16) == 1 and ultima == conv_bf16 and conv_bf16[0]["ingressi"] == [F32]}
    out["ok"] = bool(out["calcolo_float32"] and out["rms_e_somma"] and out["un_solo_arrotondamento"])
    return out


def conteggio_firme(ops: list[dict]) -> dict[str, int]:
    """Multinsieme delle firme (operatore, dtype degli ingressi, dtype delle uscite) fuori dalle viste."""
    out: dict[str, int] = {}
    for o in ops:
        if o["op"] in VISTE_ATEN:
            continue
        k = f"{o['op']}|{','.join(o['ingressi'])}|{','.join(o['uscite'])}"
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def moltiplicazioni_backward(ops: list[dict]) -> dict[str, int]:
    """Moltiplicazioni del backward per firma dei dtype: bf16 × bf16 → float32 e soli float32."""
    mat = [o for o in ops if o["op"] in MATMUL_ATEN]
    return {"bf16_float32": sum(floating(o["ingressi"]) == [B16, B16] and o["uscite"] == [F32] for o in mat),
            "float32": sum(set(floating(o["ingressi"])) == {F32} and set(floating(o["uscite"])) == {F32} for o in mat),
            "totale": len(mat)}


def backward_differenziale(rif: dict[str, int], mista: dict[str, int], chiamate: int) -> dict:
    """Backward delle due condizioni (moltiplicazioni_backward): le sole differenze attese sono i prodotti dei
    proiettori, 4 per proiettore e chiamata (gradiente dell'ingresso e della matrice di fc1 e fc2), cioè 12 per chiamata
    dei tre proiettori: in MISTA bf16 × bf16 → float32, in RIF float32."""
    attese = 12 * chiamate
    d_b16 = mista["bf16_float32"] - rif["bf16_float32"]
    d_f32 = rif["float32"] - mista["float32"]
    return {"chiamate": chiamate, "attese": attese, "in_piu_bf16_in_mista": d_b16, "in_piu_float32_in_rif": d_f32,
            "ok": chiamate > 0 and d_b16 == attese and d_f32 == attese and rif["totale"] == mista["totale"]}


def lettura_precisione(tempi: dict[str, dict], memoria_netta: dict[str, float]) -> dict:
    """tempi[c] = {"mediana_s", "ampiezza_s"} per passo da 16; memoria_netta[c] = picco allocato netto (byte)."""
    t_r, t_m = tempi[RIF]["mediana_s"], tempi[MISTA]["mediana_s"]
    guadagno = t_r - t_m
    soglia = max(tempi[RIF]["ampiezza_s"], tempi[MISTA]["ampiezza_s"])
    return {"guadagno_s": guadagno, "guadagno_percentuale": 100 * guadagno / t_r, "accelerazione": t_r / t_m,
            "soglia_variabilita_s": soglia, "distinguibile": guadagno > soglia,
            "esempi_al_secondo": {c: 16 / tempi[c]["mediana_s"] for c in CONDIZIONI},
            "risparmio_memoria_byte": memoria_netta[RIF] - memoria_netta[MISTA]}


# ---------------------------------------------------------------- 2. batch con la precisione mista

ESEMPI_GRUPPO = 32
ESEMPI_MICRO = 16
GRUPPI_STANDARD = ((3500, 3501), (3502, 3503), (3504, 3505), (3506, 3507))
N_LUNGHI = 4
GRUPPI_LUNGHI = ((2910, 2911), (2668, 2669), (1772, 1773), (762, 763))  # gruppi_lunghi su passi.jsonl del 32194
CONFIG_BATCH = ("B16", "B32F", "B32A")
RIF_BATCH = "B16"
RIPETIZIONI_BATCH = 3  # B32F contro B32A, per gruppo, alternate
TEMPI_BATCH = {"riscaldamento": 1, "giri": 5,
               "ordine": "riscaldamento: per gruppo B32F, B32A, B16 (prova della memoria di B32F); giri: nel giro g, per "
                         "il gruppo di indice i, le configurazioni nell'ordine B16, B32F, B32A ruotato di g + i posizioni; "
                         "stato ripristinato prima di ogni misura, fuori dal tempo",
               "misura": "sincronizzazione, poi tutti i passi della configurazione sui 32 esempi (B16 due passi "
                         "completi; B32F un passo; B32A due forward e backward accumulati e un aggiornamento), "
                         "sincronizzazione; lotti già sulla GPU: i tempi non comprendono il caricamento dei dati",
               "sintesi": "per giro esempi al secondo = 32 × gruppi / somma dei tempi; mediana dei giri e variabilità "
                          "(massimo − minimo dei giri); tempo per passo (B16: metà del tempo dei due passi) o per "
                          "aggiornamento (B32F, B32A), mediana",
               "dati": "a parte, descrittivo: costruzione degli esempi dai PNG (processor), ordinamento, collate e copia "
                       "sulla GPU per configurazione e gruppo, 3 ripetizioni, mediana",
               "memoria": "picco allocato per misura dopo reset_peak_memory_stats; massimo sui giri, per tipo di gruppo; "
                          "la torre FP32 dell'encoder è liberata prima di questa parte"}
MARGINE_MEMORIA = 0.90  # picco allocato ammesso, quota della memoria totale della GPU
GUADAGNO_MINIMO = 0.10  # guadagno di esempi al secondo su B16 per proporre il batch effettivo 32
LETTURA_BATCH = [
    "riferimento: B16 (ricetta attuale, due passi per 32 esempi)",
    "una configurazione a batch effettivo 32 è eseguibile se completa tutti gli 8 gruppi senza esaurire la memoria e "
    "se il suo picco allocato resta entro 0,90 della memoria totale della GPU",
    "guadagno = esempi al secondo / quelli di B16 − 1 (mediane dei giri); distinguibile se la differenza di esempi al "
    "secondo supera la variabilità maggiore delle due configurazioni",
    "proposta per il confronto dei learning rate: la configurazione a batch effettivo 32 eseguibile con più esempi al "
    "secondo, se il suo guadagno è distinguibile e almeno del 10%; altrimenti batch 16",
    "B32F contro B32A (loss, aggiornamento, rumore fra ripetizioni) e padding si riportano senza cambiare la proposta; "
    "decide Davide"]


def coppie_run(passi: list[dict]) -> list[dict]:
    """Coppie di minibatch consecutivi (2k, 2k + 1) del run: lunghezza riempita di ciascun minibatch = token_totali /
    esempi (ogni esempio in una riga, padding alla riga più lunga)."""
    by = {int(r["passo"]): r for r in passi}
    n = len(by)
    if sorted(by) != list(range(n)):
        raise ValueError("passi.jsonl: passi mancanti o ripetuti")
    lung = {s: int(by[s]["token_totali"]) // int(by[s]["esempi"]) for s in by}
    return [{"k": k, "passi": (2 * k, 2 * k + 1), "massima": max(lung[2 * k], lung[2 * k + 1]),
             "somma": lung[2 * k] + lung[2 * k + 1]} for k in range(n // 2)]


def gruppi_lunghi(passi: list[dict], n: int = N_LUNGHI) -> tuple[tuple[int, int], ...]:
    """I gruppi lunghi: le n coppie (2k, 2k + 1) con la lunghezza riempita massima più alta, a parità la somma più alta,
    poi k più piccolo."""
    ordinate = sorted(coppie_run(passi), key=lambda x: (-x["massima"], -x["somma"], x["k"]))
    return tuple(tuple(x["passi"]) for x in ordinate[:n])


def dividi_microbatch(lunghezze: list[int], micro: int = ESEMPI_MICRO) -> tuple[list[int], list[int]]:
    """Indici dei microbatch di B32A: ordinamento stabile per (lunghezza, posizione); i primi `micro` sono i corti, gli
    altri i lunghi; dentro ciascun microbatch l'ordine originale."""
    if len(lunghezze) != 2 * micro:
        raise ValueError(f"{len(lunghezze)} esempi, attesi {2 * micro}")
    ordine = sorted(range(len(lunghezze)), key=lambda i: (lunghezze[i], i))
    return sorted(ordine[:micro]), sorted(ordine[micro:])


def pesi_microbatch(supervisionati: list[int]) -> list[float]:
    """Peso della loss media di ciascun microbatch: token supervisionati del microbatch / totale dei 32 esempi, così la
    somma pesata è la loss media sui token supervisionati del gruppo (quella di B32F)."""
    tot = sum(supervisionati)
    if tot <= 0:
        raise ValueError("nessun token supervisionato nel gruppo")
    return [n / tot for n in supervisionati]


def posizioni_padding(lunghezze_per_lotto: list[list[int]]) -> int:
    """Posizioni di padding: per lotto righe × lunghezza massima − somma delle lunghezze (un esempio per riga)."""
    return sum(len(l) * max(l) - sum(l) for l in lunghezze_per_lotto if l)


def lettura_batch(esiti: dict[str, dict], memoria_totale: int) -> dict:
    """esiti[cfg] = {"esempi_s" (mediana dei giri), "ampiezza_esempi_s", "gruppi_completati", "gruppi",
    "picco_allocato" (byte, massimo)}."""
    rif = esiti[RIF_BATCH]
    valut = {}
    for cfg in CONFIG_BATCH:
        if cfg == RIF_BATCH:
            continue
        e = esiti[cfg]
        if not e.get("gruppi_completati") or e.get("esempi_s") is None:
            valut[cfg] = {"eseguibile": False, "entro_margine": False, "guadagno": None, "distinguibile": False,
                          "candidata": False}
            continue
        eseguibile = e["gruppi_completati"] == e["gruppi"]
        margine = e["picco_allocato"] <= MARGINE_MEMORIA * memoria_totale
        guadagno = e["esempi_s"] / rif["esempi_s"] - 1
        dist = (e["esempi_s"] - rif["esempi_s"]) > max(e["ampiezza_esempi_s"], rif["ampiezza_esempi_s"])
        valut[cfg] = {"eseguibile": eseguibile, "entro_margine": margine, "guadagno": guadagno, "distinguibile": dist,
                      "candidata": bool(eseguibile and margine and dist and guadagno >= GUADAGNO_MINIMO)}
    cand = [c for c in valut if valut[c]["candidata"]]
    if cand:
        scelta = max(cand, key=lambda c: esiti[c]["esempi_s"])
        motivo = (f"batch effettivo 32 ({scelta}): eseguibile su tutti i gruppi entro il margine di memoria, "
                  f"{100 * valut[scelta]['guadagno']:+.1f}% esempi al secondo su B16, oltre la variabilità")
        batch = 32
    else:
        scelta, batch = RIF_BATCH, 16
        motivo = "batch 16: nessuna configurazione a batch effettivo 32 eseguibile con un guadagno distinguibile ≥ 10%"
    return {"valutazione": valut, "scelta": scelta, "batch": batch, "motivo": motivo,
            "margine_memoria_byte": MARGINE_MEMORIA * memoria_totale, "guadagno_minimo": GUADAGNO_MINIMO}


def sintesi_giri(valori: list[float]) -> dict:
    return {"per_giro": valori, "mediana": statistics.median(valori), "ampiezza": max(valori) - min(valori)}


CRITERIO = {
    "stato": {"run": RUN, "job": JOB_RUN, "passo": PASSO_STATO, "cartella": CHECKPOINT_STATO, "sha256": STATO_SHA256,
              "verifica_32241": {"file": VERIFICA_32241, "sha256": VERIFICA_32241_SHA256},
              "passi_run_sha256": PASSI_RUN_SHA256, "consumati_run_sha256": CONSUMATI_RUN_SHA256},
    "config": {"file": CONFIG, "sha256": CONFIG_SHA256, "loss": "chunked_ce"},
    "precisione": {"condizioni": {c: {"vision_precision": VISION_PRECISION[c], "prodotti_proiettori":
                                      PRODOTTI_PROIETTORI[c], "decoder": "bf16"} for c in CONDIZIONI},
                   "gestione_mista": GESTIONE_MISTA, "passi": list(PASSI), "ripetizioni": RIPETIZIONI,
                   "seme": SEME_PASSO, "passo_riproduzione": PASSO_RIPRODUZIONE, "tolleranze": TOLLERANZE,
                   "tempi": TEMPI, "lettura": LETTURA_PRECISIONE},
    "batch": {"configurazioni": list(CONFIG_BATCH), "gruppi_standard": [list(g) for g in GRUPPI_STANDARD],
              "gruppi_lunghi": [list(g) for g in GRUPPI_LUNGHI],
              "regola_gruppi_lunghi": "coppie (2k, 2k + 1) di passi.jsonl ordinate per lunghezza riempita massima "
                                      "decrescente, somma decrescente, k crescente; le prime 4",
              "microbatch": "16 più corti e 16 più lunghi per lunghezza della sequenza multimodale (ordinamento stabile), "
                            "padding separato, loss pesata sui token supervisionati del gruppo",
              "ripetizioni": RIPETIZIONI_BATCH, "tempi": TEMPI_BATCH, "margine_memoria": MARGINE_MEMORIA,
              "guadagno_minimo": GUADAGNO_MINIMO, "lettura": LETTURA_BATCH},
    "solo_addestramento": "minibatch del training del run 32194; nessuna valutazione, il riservato resta chiuso",
}


# ---------------------------------------------------------------- 3. integrazione nel trainer operativo (§26.5)

RICETTA_INTEGRAZIONE = "config/runs/c3-mm1-mista-collaudo.json"
RICETTA_RIFERIMENTO = "config/runs/c3-mm1-riferimento-32194.json"
# Campi della ricetta del collaudo che possono differire da quella del 32194 (percorsi puntati di ricetta.differenze, o
# loro prefissi): i due campi della precisione, nome, scopo, valutazioni e destinazione. Devono differire almeno i due
# campi della precisione.
DIFFERENZE_AMMESSE = ("nome", "scopo", "modello.vision_precision", "modello.prodotti_proiettori", "valutazione.insiemi",
                      "valutazione.valuta_ai_passi", "valutazione.intermedie", "valutazione.finali", "destinazione")
DIFFERENZE_NECESSARIE = ("modello.vision_precision", "modello.prodotti_proiettori")
COLLAUDO_32264 = "outputs/f1-precisione-mista/collaudo-32264/collaudo.json"
COLLAUDO_32264_SHA256 = "fb953f3c368ea40d6efd2aa401a25f9f5afabad4e3d3c08009577b026a00cac2"
PASSO_INTEGRAZIONE = PASSO_STATO  # primo passo del trainer dallo stato copiato, l'unico con lo stato del 32264
GRUPPI_INTEGRAZIONE = ("principale", "8", "16", "delimitatori", "proiettori")
STRATI_PROIETTORI = ("principale.fc1", "principale.fc2", "8.fc1", "8.fc2", "16.fc1", "16.fc2")
TOLLERANZE_INTEGRAZIONE = {
    # loss e norma del gradiente prima del clip contro la MISTA del 32264: le tolleranze di riproduzione del collaudo
    "loss_relativa": TOLLERANZE["riproduzione_loss_relativa"],  # 1e-3, contro la prima ripetizione
    "norma_gradiente_relativa": TOLLERANZE["riproduzione_norma_gradiente_relativa"],  # 1e-2, contro la media delle tre
    # norma per gruppo del gradiente: 1e-2, o il rumore fra le ripetizioni MISTA del 32264 per quel gruppo se è maggiore
    "gradiente_gruppo_relativa": TOLLERANZE["riproduzione_norma_gradiente_relativa"],
    # norma per gruppo dell'aggiornamento: entro il rumore fra le ripetizioni MISTA del 32264 (entro_MISTA_max)
    "aggiornamento_gruppo": "entro_MISTA_max",
    # aggiornamento del passo 3.500 riletto dai checkpoint 3.500 e 3.501 contro le norme di passi.jsonl
    "aggiornamento_checkpoint_relativa": 1e-4,
}


def ammessa(diff: str, ammesse: tuple[str, ...] = DIFFERENZE_AMMESSE) -> bool:
    """Differenza della ricetta del collaudo da quella del 32194 fra le `ammesse` (o dentro una di esse)."""
    return any(diff == a or diff.startswith((a + ".", a + "[")) for a in ammesse)


def norme_gruppi(norme: dict[str, float]) -> dict[str, float]:
    """Norme per tensore -> norme per gruppo (GRUPPI_INTEGRAZIONE; "proiettori" = principale, 8 e 16)."""
    quad: dict[str, float] = dict.fromkeys(GRUPPI_INTEGRAZIONE, 0.0)
    for nome, v in norme.items():
        g = gruppo_tensore(nome)
        if g is None:
            raise ValueError(f"tensore {nome!r} fuori dai gruppi")
        quad[g] += v * v
        if g in PROIETTORI:
            quad["proiettori"] += v * v
    return {g: q ** 0.5 for g, q in quad.items()}


def confronto_integrazione(passo: dict, numeri_32264: dict, cond: str = "MISTA", altra: str = "RIF") -> dict:
    """Riga di un passo di passi.jsonl del trainer contro i numeri del collaudo 32264 per la stessa condizione e lo
    stesso stato: loss, norma prima del clip, norme per gruppo di gradienti e aggiornamenti, coi criteri di
    TOLLERANZE_INTEGRAZIONE. Precisione (§26.5): numeri_precisione["3500"], cond MISTA e altra RIF. Batch effettivo 32
    (§26.6): numeri_batch["S1"], cond B32A e altra B32F (confronto_b32a)."""
    t = TOLLERANZE_INTEGRAZIONE
    q = numeri_32264
    loss_m, loss_r = q["loss"][cond][0], q["loss"][altra][0]
    norme_m = q["norma_prima_del_clip"][cond]
    media = statistics.fmean(norme_m)
    out = {"loss": {"trainer": passo["loss"], f"{cond}_32264": q["loss"][cond], f"{altra}_32264": q["loss"][altra],
                    f"scarto_relativo_{cond}": abs(passo["loss"] - loss_m) / abs(loss_m),
                    f"scarto_relativo_{altra}": abs(passo["loss"] - loss_r) / abs(loss_r)},
           "norma_prima_del_clip": {"trainer": passo["norma_gradiente"], f"{cond}_32264": norme_m,
                                    "scarto_relativo": abs(passo["norma_gradiente"] - media) / media,
                                    "ampiezza_relativa_32264": (max(norme_m) - min(norme_m)) / media},
           "gradienti": {}, "aggiornamento": {}}
    for chiave, dest, nome_32264 in (("norme_gradiente_tensori", "gradienti", "gradienti"),
                                     ("norma_aggiornamento_tensori", "aggiornamento", "aggiornamento")):
        gruppi = norme_gruppi(passo[chiave])
        for g in GRUPPI_INTEGRAZIONE:
            rif = q[nome_32264][g]
            scarto = abs(gruppi[g] - rif[f"norma_{cond}"]) / rif[f"norma_{cond}"]
            soglia = (max(t["gradiente_gruppo_relativa"], rif[f"entro_{cond}_max"]) if dest == "gradienti"
                      else rif[f"entro_{cond}_max"])
            out[dest][g] = {"trainer": gruppi[g], f"{cond}_32264": rif[f"norma_{cond}"], "scarto_relativo": scarto,
                            f"rumore_{cond}_32264": rif[f"entro_{cond}_max"], "soglia": soglia, "ok": scarto <= soglia}
    articolo = "alla" if cond == "MISTA" else "a"
    out["controlli"] = {
        f"loss_entro_1e-3_dalla_{cond}_32264": out["loss"][f"scarto_relativo_{cond}"] <= t["loss_relativa"],
        f"loss_piu_vicina_{articolo}_{cond}_che_{'al' if altra == 'RIF' else 'a'}_{altra}":
            abs(passo["loss"] - loss_m) < abs(passo["loss"] - loss_r),
        "norma_prima_del_clip_entro_1e-2": out["norma_prima_del_clip"]["scarto_relativo"] <= t["norma_gradiente_relativa"],
        "gradienti_per_gruppo": all(x["ok"] for x in out["gradienti"].values()),
        "aggiornamento_per_gruppo_entro_il_rumore_32264": all(x["ok"] for x in out["aggiornamento"].values())}
    return out


# ---------------------------------------------------------------- 4. batch effettivo 32 nel trainer operativo (§26.6)

RICETTA_B32A = "config/runs/c3-mm1-mista-b32a-collaudo.json"
# Oltre alle differenze del §26.5: batch effettivo e capacità del microbatch, necessarie entrambe.
CAMPI_B32A = ("piano.esempi_per_passo", "addestramento.esempi_per_microbatch")
DIFFERENZE_AMMESSE_B32A = DIFFERENZE_AMMESSE + CAMPI_B32A
DIFFERENZE_NECESSARIE_B32A = DIFFERENZE_NECESSARIE + CAMPI_B32A
GRUPPO_B32A = "S1"  # minibatch 3.500 e 3.501 del 32194: il gruppo del 32264 che parte dallo stato del passo 3.500
PASSO_B32A = PASSO_STATO // 2  # 1.750: nel piano a 32 (stesso flusso) il lotto dei minibatch 3.500 e 3.501
PASSI_TOTALI_B32A = 1803  # 57.676 esempi: 1.802 lotti da 32 e l'ultimo da 12, come l'ultimo minibatch del 32194
ULTIMO_LOTTO_B32A = 12
# Tolleranze del confronto B32A: quelle del §26.5 (confronto_integrazione con cond B32A), col nome della soglia
# dell'aggiornamento per gruppo che il confronto usa davvero, il rumore fra le ripetizioni B32A del 32264. Il criterio
# MISTA (CRITERIO_INTEGRAZIONE) resta con entro_MISTA_max. Il JSON del job 32453 riporta ancora entro_MISTA_max.
TOLLERANZE_B32A = {**TOLLERANZE_INTEGRAZIONE, "aggiornamento_gruppo": "entro_B32A_max"}


def confronto_b32a(passo: dict, numeri_s1: dict, lotti_s1: dict) -> dict:
    """Riga del passo 1.750 del trainer con batch effettivo 32 in microbatch da 16 contro il B32A del collaudo 32264 sul
    gruppo S1, dallo stesso stato: confronto_integrazione con cond B32A e altra B32F (stesse tolleranze, rumore fra le
    ripetizioni B32A), più i microbatch, che devono coincidere esattamente con quelli del 32264 (posizioni nel gruppo,
    pesi t_i / T, token supervisionati, lunghezze col proprio padding, posizioni elaborate)."""
    out = confronto_integrazione(passo, numeri_s1, cond="B32A", altra="B32F")
    b = lotti_s1["B32A"]
    mb = passo.get("microbatch") or []
    out["microbatch"] = {
        "trainer": [{k: x[k] for k in ("posizioni", "esempi", "lunghezza", "token_supervisionati", "peso", "loss")}
                    for x in mb],
        "B32A_32264": {"posizioni": lotti_s1["microbatch_B32A"], "pesi": lotti_s1["pesi_B32A"],
                       "token_supervisionati": b["supervisionati"], "lunghezza": b["lunghezza"],
                       "token_processati": b["token_processati"]},
        "token_totali_trainer": passo.get("token_totali")}
    out["controlli"]["microbatch_uguali_al_32264"] = (
        passo.get("esempi") == ESEMPI_GRUPPO and [x["posizioni"] for x in mb] == lotti_s1["microbatch_B32A"]
        and [x["peso"] for x in mb] == lotti_s1["pesi_B32A"]
        and [x["token_supervisionati"] for x in mb] == b["supervisionati"]
        and passo.get("token_supervisionati") == sum(b["supervisionati"])
        and [x["lunghezza"] for x in mb] == b["lunghezza"] and passo.get("token_totali") == b["token_processati"])
    return out


CRITERIO_B32A = {
    "ricetta": RICETTA_B32A, "riferimento": RICETTA_RIFERIMENTO, "differenze_ammesse": list(DIFFERENZE_AMMESSE_B32A),
    "differenze_necessarie": list(DIFFERENZE_NECESSARIE_B32A),
    "stato": {"run": RUN, "job": JOB_RUN, "passo_32194": PASSO_STATO, "passo_piano_32": PASSO_B32A,
              "cartella": CHECKPOINT_STATO, "sha256": STATO_SHA256, "passi_run_sha256": PASSI_RUN_SHA256,
              "consumati_run_sha256": CONSUMATI_RUN_SHA256},
    "piano": {"esempi_per_passo": ESEMPI_GRUPPO, "esempi_per_microbatch": ESEMPI_MICRO, "passi": PASSI_TOTALI_B32A,
              "ultimo_lotto": ULTIMO_LOTTO_B32A, "lotto_k": "minibatch 2k e 2k + 1 del 32194, nell'ordine"},
    "learning_rate": "il passo 1.750 usa il learning rate dello stato del passo 3.500 (quello del passo 3.500 del 32194 "
                     "e del 32264); la schedule riparte dal passo 1.750 del piano a 32 (1.803 aggiornamenti)",
    "collaudo_32264": {"file": COLLAUDO_32264, "sha256": COLLAUDO_32264_SHA256, "gruppo": GRUPPO_B32A,
                       "condizione": "B32A", "altra": "B32F"},
    "gruppi": list(GRUPPI_INTEGRAZIONE), "tolleranze": TOLLERANZE_B32A,
    "valutazioni": "encoder BF16 (la torre del run), prodotti dei proiettori fp32, generazione_batch 1",
}


CRITERIO_INTEGRAZIONE = {
    "ricetta": RICETTA_INTEGRAZIONE, "riferimento": RICETTA_RIFERIMENTO, "differenze_ammesse": list(DIFFERENZE_AMMESSE),
    "differenze_necessarie": list(DIFFERENZE_NECESSARIE),
    "stato": {"run": RUN, "job": JOB_RUN, "passo": PASSO_STATO, "cartella": CHECKPOINT_STATO, "sha256": STATO_SHA256,
              "passi_run_sha256": PASSI_RUN_SHA256, "consumati_run_sha256": CONSUMATI_RUN_SHA256},
    "collaudo_32264": {"file": COLLAUDO_32264, "sha256": COLLAUDO_32264_SHA256, "passo": PASSO_INTEGRAZIONE},
    "gruppi": list(GRUPPI_INTEGRAZIONE), "strati": list(STRATI_PROIETTORI), "tolleranze": TOLLERANZE_INTEGRAZIONE,
    "valutazioni": "encoder BF16 (la torre del run), prodotti dei proiettori fp32, generazione_batch 1",
}
