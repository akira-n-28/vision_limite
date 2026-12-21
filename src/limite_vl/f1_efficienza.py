"""Efficienza di C3 a parità di architettura, pesi e dati (docs/SCHEDA_PILOTA_1.md §25; incarico di Davide del
2026-12-06): condizioni, misure, tolleranze e letture registrati prima dei confronti. Resta aperto il punto 2.

**1. Precisione dei proiettori in inferenza** (job 32242, 32243, 32244 e 32246): concluso e ritirato. Condizioni PF32 e
PBF16, gestione registrata della variante, archivio e punteggio di riferimento del §24, registro degli operatori aten,
latenza, memoria e lettura si leggono alla revisione 876af14, per esempio con
`git show 876af14:src/limite_vl/f1_efficienza.py`. Le matrici bf16 dei proiettori restano in modeling
(`set_projector_precision`, `ProjectorLinearBF16`).

**2. Training F1, logit sulle sole posizioni supervisionate** (`train_utils.supervised_chunked_ce` contro
`chunked_ce`). Collaudo breve con la config di training registrata di C3 (encoder FP32, Violetto BF16, proiettori FP32;
riferimento_c3.CONFIG), dallo stato del checkpoint del passo 3.500 del run 32194 (adapter, NorMuon/AdamW e schedule, in
sola lettura) sui minibatch reali dei passi 3.500-3.507 (stesso ordine del run, controllato contro consumati.tsv). Loss,
gradienti di tutti i tensori addestrabili e un aggiornamento dell'adapter si confrontano fra i percorsi con ripetizioni
interne a ciascun percorso come misura del rumore dei kernel (TOLLERANZE_LOSS); il passo completo si cronometra dopo il
riscaldamento, a giri alternati, col picco di memoria.

**3. Throughput delle valutazioni a batch 1, 2, 4 e 8** (job 32247 e 32248): concluso e ritirato. Il campione di 448
esempi, le quote, le classi di lunghezza delle risposte e la lettura del confronto si leggono alla revisione d082c5e,
per esempio con `git show d082c5e:src/limite_vl/f1_efficienza.py`. Il riferimento scientifico resta batch 1.

Solo libreria standard.
"""
from __future__ import annotations

from . import riferimento_c3 as R

SERIE = "f1-efficienza"
GPU_RUN = "23fa2f27-82fd-0d5c-540f-29ab2bef077a"  # H100 dei run 32162-32224, riportata nei risultati GPU

# ---------------------------------------------------------------- 2. loss sulle posizioni supervisionate

PERCORSI_LOSS = ("tutte", "supervisionate")  # chunked_ce, supervised_chunked_ce
PASSO_STATO_LOSS = 3500
CHECKPOINT_LOSS = f"{R.RUN}/checkpoint/passo-{PASSO_STATO_LOSS:06d}"
PASSI_LOSS = tuple(range(3500, 3508))  # minibatch reali del run 32194
PASSI_EQUIVALENZA = PASSI_LOSS[:4]
PASSO_AGGIORNAMENTO = 3500
RIPETIZIONI_EQUIVALENZA = 3  # per percorso, alternate
SEME_PASSO = 20261206  # torch.manual_seed prima di ogni forward (eventuale dropout uguale nei due percorsi)
PASSI_TOTALI_RUN = 3605
TOLLERANZE_LOSS = {
    "loss_relativa_minima": 1e-5,
    "gradiente_relativo_minimo": 1e-3,
    "aggiornamento_relativo_minimo": 1e-2,
    "fattore_rumore": 2.0,
    "riproduzione_loss_relativa": 1e-3,
    "riproduzione_norma_gradiente_relativa": 1e-2}
TEMPI_LOSS = {"riscaldamento": 2, "giri": 5,
              "ordine": "nel giro g, per il minibatch di indice i, i percorsi nell'ordine tutte, supervisionate ruotato di "
                        "g + i posizioni; stato (adapter, ottimizzatore) ripristinato prima di ogni passo, fuori dal tempo",
              "passo": "sincronizzazione, poi zero_grad, forward fino agli stati, loss, backward, clip del gradiente "
                       "(grad_clip della config) e passo dell'ottimizzatore, sincronizzazione; minibatch già sulla GPU",
              "sintesi": "per giro media sui minibatch; mediana dei giri e variabilità (massimo − minimo dei giri); "
                         "risparmio = tutte − supervisionate in ms e in percentuale",
              "memoria": "picco allocato (e riservato) per passo dopo reset_peak_memory_stats; massimo sui passi"}
LETTURA_LOSS = [
    "equivalente se tutti i controlli registrati sono veri: loss, gradienti, aggiornamento, lotto senza supervisione, "
    "stessa struttura dei gradienti",
    "più veloce se il risparmio mediano per passo supera la variabilità maggiore dei due percorsi",
    "raccomandazione: supervisionate per i training successivi se equivalente e più veloce o con un picco di memoria "
    "minore; l'adozione nel trainer è una modifica successiva (decide Davide)"]


def entro_tolleranza(fra: float, entro: float, minimo: float, fattore: float = TOLLERANZE_LOSS["fattore_rumore"]) -> bool:
    """Distanza fra i percorsi al più fattore × la distanza massima fra ripetizioni dello stesso percorso, o al più il
    minimo registrato se il rumore è più piccolo."""
    return fra <= max(fattore * entro, minimo)


def lettura_loss(controlli: dict[str, bool], tempi: dict[str, dict], memoria: dict[str, float]) -> dict:
    """tempi[p] = {"mediana_s", "ampiezza_s"}; memoria[p] = picco allocato massimo (byte)."""
    eq = all(controlli.values())
    risp = tempi["tutte"]["mediana_s"] - tempi["supervisionate"]["mediana_s"]
    soglia = max(tempi["tutte"]["ampiezza_s"], tempi["supervisionate"]["ampiezza_s"])
    piu_veloce = risp > soglia
    meno_memoria = memoria["supervisionate"] < memoria["tutte"]
    if not eq:
        racc = "tutte: il percorso nuovo non è equivalente (" + ", ".join(k for k, v in controlli.items() if not v) + ")"
    elif piu_veloce or meno_memoria:
        racc = "supervisionate per i training successivi: equivalente e " + (
            "più veloce oltre la variabilità" if piu_veloce else "senza guadagno di tempo distinguibile") + (
            ", con un picco di memoria minore" if meno_memoria else "")
    else:
        racc = "indifferente: equivalente, senza risparmi distinguibili"
    return {"equivalente": eq, "risparmio_s": risp, "risparmio_percentuale": 100 * risp / tempi["tutte"]["mediana_s"],
            "soglia_variabilita_s": soglia, "piu_veloce": piu_veloce,
            "risparmio_memoria_byte": memoria["tutte"] - memoria["supervisionate"], "meno_memoria": meno_memoria,
            "raccomandazione": racc}


# Diagnosi del collaudo 32245 (scheda §25.5), registrata dopo il 32245 e prima del job di diagnosi. Il 32245 non è
# conforme per un solo controllo: al passo 3.501 sei gradienti del principale superano 2 × il rumore fra ripetizioni
# (rapporto 2,38-2,60), con loss uguale bit per bit e coseni ≥ 0,9996. Il suo esito non cambia; la diagnosi ne cerca la
# causa. Ipotesi: la testa di Violetto ("oracle_exact") arrotonda a bf16 i logit e, nel backward, il gradiente degli
# stati (prodotto bf16 sulle 151.680 righe del vocabolario); il kernel dipende dal numero di righe (6.608-6.976 in
# chunked_ce, 58-75 in supervised_chunked_ce), quindi gli arrotondamenti cambiano con la selezione.
JOB_LOSS = 32245
LOSS_32245_SHA256 = "83df1bf4a40c5a41b90611cc9125e8e7a2c9bc07242ddba96b091e647d56997a"
DIAGNOSI_LOSS = {
    "stato_e_minibatch": "come nel 32245: stato del passo 3.500 (sha256 della verifica 32241), minibatch 3.500-3.503, "
                         "precisione storica, train() con l'encoder in eval(), seme fissato prima di ogni forward",
    "gradiente_degli_stati": "per passo, stati finali del decoder (dopo la norm) da un forward senza gradiente, poi "
                             "gradiente della loss rispetto agli stati nei due percorsi, 3 ripetizioni alternate: con la "
                             "testa del modello (stati bf16) e con la testa in float32 (stati float32)",
    "testa_float32": "stessa formula di _softcapped_logits (a · sigmoid((logit + b) / c)) con logit = F.linear su stati e "
                     "matrice della testa convertiti in float32 (TF32 spento); la replica in bf16 della formula deve "
                     "coincidere bit per bit con _softcapped_logits del modello",
    "gradienti_testa_float32": "gradienti di tutti i tensori addestrabili coi due percorsi e la testa in float32 (stati "
                               "bf16 del decoder convertiti in float32 dentro la testa), 3 ripetizioni alternate, "
                               "distanze e tolleranze del §25.2 (TOLLERANZE_LOSS)",
    "soglia_gradiente_stati_float32": 1e-4,  # distanza relativa (norma L2) fra i percorsi, testa float32
    "ripetizioni": 3}
LETTURA_DIAGNOSI_LOSS = [
    "ipotesi confermata se: (a) nelle posizioni non supervisionate il gradiente degli stati è zero in entrambi i "
    "percorsi; (b) con la testa in float32 il gradiente degli stati differisce fra i percorsi al più di 1e-4 relativo; "
    "(c) con la testa in float32 loss e gradienti di tutti i tensori addestrabili sono entro le tolleranze registrate del "
    "§25.2 a ogni passo",
    "se confermata: la differenza del 32245 viene dagli arrotondamenti bf16 della testa, che dipendono dal numero di "
    "righe; i due percorsi calcolano la stessa funzione; l'esito del 32245 resta non conforme per la regola registrata",
    "altrimenti: differenza non spiegata dalla testa, il percorso nuovo non si raccomanda"]


def lettura_diagnosi_loss(righe_nulle: bool, distanza_stati_float32: float, loss_float32_ok: bool,
                          gradienti_float32_ok: bool) -> dict:
    """Lettura registrata della diagnosi: distanza_stati_float32 = massimo sui passi della distanza relativa fra i
    gradienti degli stati dei due percorsi con la testa in float32."""
    criteri = {"righe_non_supervisionate_nulle": righe_nulle,
               "gradiente_stati_float32_entro_soglia":
                   distanza_stati_float32 <= DIAGNOSI_LOSS["soglia_gradiente_stati_float32"],
               "loss_float32_entro_tolleranza": loss_float32_ok,
               "gradienti_float32_entro_tolleranza": gradienti_float32_ok}
    ok = all(criteri.values())
    return {"criteri": criteri, "ipotesi_confermata": ok,
            "lettura": LETTURA_DIAGNOSI_LOSS[1] if ok else LETTURA_DIAGNOSI_LOSS[2]}


CRITERIO = {
    "loss": {"percorsi": list(PERCORSI_LOSS), "config": {"file": R.CONFIG, "sha256": R.CONFIG_SHA256},
             "stato": CHECKPOINT_LOSS, "passi": list(PASSI_LOSS), "passi_equivalenza": list(PASSI_EQUIVALENZA),
             "passo_aggiornamento": PASSO_AGGIORNAMENTO, "ripetizioni": RIPETIZIONI_EQUIVALENZA, "seme": SEME_PASSO,
             "tolleranze": TOLLERANZE_LOSS, "tempi": TEMPI_LOSS, "lettura": LETTURA_LOSS},
}

# Diagnosi distinta dal collaudo e dalla lettura del §25.5. Nessun passo preliminare sul minibatch 3.500.
PASSO_FP64 = 3501
VERIFICA_33250_SHA256 = "a1cd1a8200eb84d968162050a8ed72b9803a172c5a356b3f3434c6423bbf685d"
# manifest-32194.json, dati_f1.file. La selezione vincola anche i digest dei singoli PNG letti da carica_png.
SELEZIONE_32194_SHA256 = "f356b216cd94a957be56c98587b73f68fbbe35fb46de6cc44ea9124b7cfaac94"
DIAGNOSI_FP64 = {
    "stato": CHECKPOINT_LOSS, "minibatch": PASSO_FP64, "verifica_33250_sha256": VERIFICA_33250_SHA256,
    "loss_32245_sha256": LOSS_32245_SHA256, "seme_forward": SEME_PASSO, "ripetizioni": RIPETIZIONI_EQUIVALENZA,
    "tolleranze_fra_percorsi": TOLLERANZE_LOSS,
    "lettura": [
        "Stessi stati e pesi effettivi. Confrontare errori assoluti e relativi della media e distanze L2 relative "
        "dal gradiente FP64. Minore errore indica maggiore accuratezza su questo lotto, senza soglia di equivalenza.",
        "L'arrotondamento singolo del gradiente FP64 a BF16 misura il solo limite di rappresentazione. Confrontare "
        "anche la distanza da questo vettore, senza sottrarre le norme degli errori.",
        "Propagare tre volte questo stesso vettore BF16 per misurare la variabilità a valle e confrontare le distanze "
        "dei gradienti e dei delta da questa controprova. Il decoder e gli aggiornamenti restano in precisione storica.",
        "Per i soli due percorsi operativi, massimi fra le nove coppie e dentro ogni terna normalizzati alla prima "
        "misura storica (tutte). Applicare le tolleranze del §25.2 per tensore. Il totale è descrittivo.",
        "La validità tecnica è separata dai superamenti delle tolleranze. Un passo non misura il training prolungato."]}
