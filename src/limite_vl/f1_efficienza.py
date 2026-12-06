"""Efficienza di C3 a parità di architettura, pesi e dati (docs/SCHEDA_PILOTA_1.md §25; incarico di Davide del
2026-12-06): tre interventi con condizioni, campioni, misure, tolleranze e letture registrati prima dei confronti.

**1. Precisione dei proiettori in inferenza.** Checkpoint C3 del run 32194 al passo 3.605 in sola lettura (adapter
`8b5e5c19…`, lo stesso del §24), config registrata di C3 con `vision_precision` "bf16" (la condizione BF16 del §24, sha256
CONFIG_P_SHA256) in entrambe le condizioni:
- PF32 (riferimento): fc1 e fc2 del principale e dei rami in float32, cioè la condizione BF16 del job 32238;
- PBF16: le stesse sei matrici in bfloat16, preparate una volta dopo il caricamento dell'adapter e fuori da ogni tratto
  cronometrato (`set_projector_precision("bf16")`, `modeling.ProjectorLinearBF16`).
Gestione registrata della variante (GESTIONE_PBF16): ingresso di ogni matrice float32 convertito una volta in bf16;
prodotto bf16 × bf16 con accumulo e uscita float32 (torch.mm con out_dtype, nessun arrotondamento dell'uscita); bias
float32 sommato in float32 dopo il prodotto; GELU in float32 sull'uscita float32 di fc1; LayerNorm per patch del
principale, block_norm dei rami, RMS e somma della reiniezione in float32 come nel riferimento; uscita del principale
arrotondata a bf16 dall'hook degli embedding e residui dei rami in float32, come nel riferimento. I dtype si verificano
sul percorso reale con un registro degli operatori aten (TorchDispatchMode) attivo solo dentro i proiettori.
Qualità sui sette pacchetti di sviluppo del §24 a batch 1 (greedy, 32 token); il riferimento rigenerato si confronta con
le 5.166 uscite BF16 archiviate dal 32238 (disaccordi ammessi solo come quasi-pareggi ≤ 0,125 al primo token diverso).
Punteggio, IC95 e famiglie come nel §24. Latenza col metodo del 32223 (TTFT e prefill) più il tempo per token successivo
(TPOT) e i soli proiettori; memoria in un processo per condizione. Lettura (`lettura_proiettori`): la regola del §24 con
PF32 come riferimento fisso; se il guadagno di TTFT non supera la variabilità resta PF32.

**2. Training F1, logit sulle sole posizioni supervisionate** (`train_utils.supervised_chunked_ce` contro
`chunked_ce`). Collaudo breve con la config di training registrata di C3 (encoder FP32, Violetto BF16, proiettori FP32),
dallo stato del checkpoint del passo 3.500 del run 32194 (adapter, NorMuon/AdamW e schedule, in sola lettura) sui
minibatch reali dei passi 3.500-3.507 (stesso ordine del run, controllato contro consumati.tsv). Loss, gradienti di tutti
i tensori addestrabili e un aggiornamento dell'adapter si confrontano fra i percorsi con ripetizioni interne a ciascun
percorso come misura del rumore dei kernel (TOLLERANZE_LOSS); il passo completo si cronometra dopo il riscaldamento, a
giri alternati, col picco di memoria.

**3. Throughput delle valutazioni a batch 1, 2, 4 e 8** con la configurazione d'inferenza scelta al punto 1 e il
raggruppamento per lunghezza di `generation.generate_all`, su un campione di sviluppo fissato da `campione_batch` (seme e
quote registrati) nella verifica CPU, prima di ogni job GPU. Esempi al secondo, picco di memoria e concordanza per ID con
batch 1 su testo, EOS e lunghezza; l'effetto delle divergenze sul punteggio si misura sostituendo le uscite del campione
in quelle complete del riferimento. Il riferimento scientifico resta batch 1.

Solo libreria standard; il riservato resta chiuso.
"""
from __future__ import annotations

import random

from . import f1_encoder_bf16 as E
from . import f1_selezione as S

SERIE = "f1-efficienza"
VARIANTE = E.VARIANTE  # C3
RUN = E.RUN
JOB_RUN = E.JOB_RUN  # 32194
PASSO = E.PASSO  # 3.605
CHECKPOINT = E.CHECKPOINT
ADAPTER_SHA256 = E.ADAPTER_SHA256
CONFIG = E.CONFIG
CONFIG_SHA256 = E.CONFIG_SHA256
ARCHITETTURA = E.ARCHITETTURA
QUASI_PAREGGIO = E.QUASI_PAREGGIO  # 0,125
MAX_NUOVI_TOKEN = E.MAX_NUOVI_TOKEN  # 32
PACCHETTI = E.PACCHETTI
RIGHE_PACCHETTO = E.RIGHE_PACCHETTO
RIGHE_CAMPIONE = E.RIGHE_CAMPIONE  # 8 righe per pacchetto, 56 in tutto
GIB = 2 ** 30

# ---------------------------------------------------------------- 1. precisione dei proiettori

CONDIZIONI_P = ("PF32", "PBF16")
RIF_P, PROVA_P = "PF32", "PBF16"
PRECISIONE_PROIETTORI = {"PF32": "fp32", "PBF16": "bf16"}  # set_projector_precision
CONDIZIONE_ENCODER = "BF16"  # E.config_condizione(base, "BF16"): vision_precision "bf16" in entrambe
CONFIG_P_SHA256 = "203f1602683f8d5ae947a75073597cc1d2e38617afb15c635126272ffb5a051a"  # E.sha256_config, 32238
JOB_ARCHIVIO_P = 32238
ARCHIVIO_P = "outputs/f1-encoder-bf16/inferenza-32238/BF16/predizioni"
ARCHIVIO_P_SHA256 = {
    "elenco-sviluppo": "e832f6fd04b8494b837c60638133c2b207ca393cdcb6c4fc1705b6a1e03a8648",
    "f1-sviluppo": "0e78300ef6fb5f61560a946d475518244f931188215595f5acda25826a7f3f46",
    "lettere-sviluppo": "a132a75c489b6637cdd5b91d4b49144a9fd37336ec42b2793a5a82d8359080d9",
    "mm-sviluppo": "b53a7acb25ccb487d7ffef802ce6b9cc20123d02c5d3073de5af9a017d4c0239",
    "mm-sviluppo-stile-nuovo": "e25c31ce6a4e5754a6a651e533b36a979c532dc39a905ac66788eb31fa5b62c5",
    "pilota-sviluppo": "00293ecd24b225abaf3c223a0864782b3f5430ebd71381fe4580824969ec4a40",
    "supplemento-32090": "55fcaa77d4e96a3ecafc4ece57d62ec89efb923a8cd5d4a05f69c59d4397ad86"}
# punteggio della condizione BF16 nel 32240 (punteggi.json, sha256 PUNTEGGIO_32240_SHA256): riferimento atteso se PF32
# riproduce l'archivio
PUNTEGGIO_32240 = "outputs/f1-encoder-bf16/punteggio-32240/punteggi.json"
PUNTEGGIO_32240_SHA256 = "87b8d9614c66bff925e55c742b68780c64462078ef00ec05c6079d9834524f65"
PUNTEGGI_32240_BF16 = {"geometria": 0.9522222222222222, "grafici": 0.3017971264101929, "formule": 0.9673240339907007,
                       "pagine": 0.1919342130708851, "primario": 0.6033193989235002,
                       "sensibilita_esposizioni": 0.7808949287005559, "plotqa": 0.0, "unimer": 0.0}
TTFT_32239_BF16_S = 0.0438988471403718  # descrittivo (altro job)

PROIETTORI = ("principale", "8", "16")
MATRICI = ("fc1", "fc2")
TOLLERANZA_MATMUL = 1e-4  # uscita di fc1 e fc2 contro il calcolo in float64 sugli stessi fattori (scarto relativo L2)
TOLLERANZA_NORM = E.TOLLERANZA_NORM  # ingresso di fc1 contro il calcolo indipendente in float64
GESTIONE_PBF16 = {
    "pesi": "fc1.weight e fc2.weight del principale e dei rami 8 e 16 arrotondati una volta a bfloat16 da "
            "set_projector_precision dopo il caricamento dell'adapter, fuori dai tratti cronometrati; le matrici float32 "
            "non restano in memoria",
    "bias": "float32, sommati in float32 all'uscita float32 del prodotto",
    "ingresso": "float32 dopo la norm del proiettore, convertito una volta in bfloat16 dentro ProjectorLinearBF16",
    "accumulo": "torch.mm(bf16, bf16, out_dtype=float32): accumulo float32 di cuBLAS e uscita float32 non arrotondata",
    "gelu": "float32, sull'uscita float32 di fc1 (più il bias)",
    "norm": "LayerNorm per patch del principale e block_norm dei rami in float32, come nel riferimento",
    "reiniezione": "RMS e somma in float32 (reinjection_sum), residui dei rami in float32",
    "uscita_principale": "float32, arrotondata a bf16 dall'hook degli embedding come nel riferimento"}

LATENZA_P = {
    **{k: E.LATENZA[k] for k in ("ingressi", "batch", "riscaldamento", "giri", "ripetizioni", "ttft", "prefill",
                                 "sintesi")},
    "modelli": "C3 al passo 3.605 con l'encoder BF16, proiettori PF32 e PBF16, caricati insieme nello stesso job sulla "
               "stessa H100",
    "ordine": "nel giro k le condizioni nell'ordine PF32, PBF16 ruotato di k posizioni; dentro la condizione gli ingressi "
              "nell'ordine del campione, ciascuno ripetuto `ripetizioni` volte di fila",
    "controllo": "token cronometrato uguale a generate() salvo quasi-pareggi ≤ 0,125, argmax fra i massimi, pareggi "
                 "esatti riportati, come nel §24",
    "tpot": {"metodo": "dopo i giri della TTFT, per ingresso e ripetizione generate() greedy con max_new_tokens=1 e con "
                       "max_new_tokens=min_new_tokens=32 (EOS soppresso, sempre 31 passi di decodifica), sincronizzati; "
                       "TPOT = (t32 − t1)/31",
             "giri": 3, "ripetizioni": 2, "sintesi": "come la TTFT: mediana dei giri della media sugli ingressi della "
                                                     "mediana delle ripetizioni; variabilità = massimo − minimo dei giri"},
    "proiettori": {"metodo": "feature dell'encoder di ciascun ingresso catturate una volta (stessi tensori float32 per le "
                             "due condizioni); un passaggio = principale + rami 8 e 16, come in _encode_groups; eventi "
                             "CUDA per iterazione",
                   "giri": 3, "riscaldamento": 10, "iterazioni": 30,
                   "ordine": "condizioni alternate per ingresso e ruotate di giro in giro",
                   "sintesi": "per giro media sugli ingressi della mediana delle iterazioni; mediana dei giri e "
                              "variabilità"},
    "descrittivo": "encoder e proiettori (encode_visual sincronizzato), 5 ripetizioni per ingresso"}

MEMORIA_P = {**E.MEMORIA,
             "processi": "un processo nuovo per condizione (PF32, poi PBF16), una sola configurazione residente",
             "dopo_il_caricamento": E.MEMORIA["dopo_il_caricamento"] + "; per PBF16 dopo la preparazione delle matrici "
                                                                       "bf16 (le float32 liberate)"}

LETTURA_P = [
    "riferimento fisso: PF32 (proiettori FP32, encoder BF16)",
    "PBF16 ammessa per la qualità con primario ≥ PF32 − 3 punti e ogni famiglia ≥ PF32 − 5 punti (stime esatte, estremi "
    "inclusi)",
    "PBF16 più veloce se TTFT_PF32 − TTFT_PBF16 > massimo fra le due variabilità dei giri",
    "scelta: PBF16 se ammessa e più veloce; altrimenti resta PF32, anche quando il guadagno è indistinguibile dal rumore",
    "memoria, TPOT, soli proiettori e IC95 si riportano senza cambiare la lettura; decide Davide"]


def lettura_proiettori(stime: dict[str, dict], latenza: dict[str, dict]) -> dict:
    """stime[c] coi punteggi (Fraction) di PF32 e PBF16; latenza[c] = {"ttft": s, "ampiezza": s}."""
    ref, x = stime[RIF_P], stime[PROVA_P]
    motivi = []
    if x["primario"] < ref["primario"] - S.MARGINE_COMPLESSIVO:
        motivi.append(f"primario {float(x['primario'] - ref['primario']) * 100:+.2f} punti da PF32, oltre −3")
    for f in S.FAMIGLIE:
        if x[f] < ref[f] - S.MARGINE_FAMIGLIA:
            motivi.append(f"{f} {float(x[f] - ref[f]) * 100:+.2f} punti da PF32, oltre −5")
    ammessa = not motivi
    guadagno = latenza[RIF_P]["ttft"] - latenza[PROVA_P]["ttft"]
    soglia = max(latenza[RIF_P]["ampiezza"], latenza[PROVA_P]["ampiezza"])
    piu_veloce = guadagno > soglia
    if ammessa and piu_veloce:
        scelta, motivo = PROVA_P, "PBF16: ammessa per la qualità e più veloce al primo token oltre la variabilità"
    elif not ammessa:
        scelta, motivo = RIF_P, "PF32: PBF16 esclusa per la qualità (" + "; ".join(motivi) + ")"
    else:
        scelta, motivo = RIF_P, ("PF32: PBF16 ammessa ma il guadagno al primo token non supera la variabilità delle "
                                 "misure ripetute")
    return {"riferimento": RIF_P, "pbf16_ammessa": ammessa, "motivi_esclusione": motivi, "guadagno_ttft_s": guadagno,
            "soglia_variabilita_s": soglia, "pbf16_piu_veloce": piu_veloce, "scelta": scelta, "motivo": motivo,
            "differenze": {k: float(x[k] - ref[k]) for k in S.PUNTEGGI if k in x and k in ref}}


VISTE_ATEN = ("t", "transpose", "view", "_unsafe_view", "reshape", "_reshape_alias", "expand", "as_strided", "alias",
              "detach", "permute", "slice", "select", "unsqueeze", "squeeze", "split", "split_with_sizes")


def operatori_attesi(ops: list[dict], condizione: str, forme_conversioni: list[list[int]]) -> dict:
    """Controllo del registro degli operatori di un passaggio di un proiettore (TorchDispatchMode): ops = [{"op": nome
    del pacchetto aten, "ingressi": [dtype dei tensori], "forme": [forme], "uscite": [dtype]}] nell'ordine;
    forme_conversioni = [[token, ingressi di fc1], [token, ingressi di fc2]].
    PF32: due moltiplicazioni fra matrici (mm, addmm, matmul, bmm, linear) con soli tensori float32; nessuna uscita bf16.
    PBF16: esattamente due moltiplicazioni (fc1, fc2), mm con due ingressi bf16 e uscita float32; fuori dalle viste
    (VISTE_ATEN), le sole uscite bf16 sono due conversioni (_to_copy) da float32 delle attivazioni, con le forme attese:
    le matrici non si convertono nel forward. In entrambe: norm (native_layer_norm) e una GELU con ingressi e uscite
    float32."""
    mat = [o for o in ops if o["op"] in ("mm", "addmm", "matmul", "bmm", "linear")]
    norm = [o for o in ops if o["op"] in ("native_layer_norm", "layer_norm")]
    gelu = [o for o in ops if o["op"] == "gelu"]
    f32, b16 = "torch.float32", "torch.bfloat16"
    bf16_out = [o for o in ops if b16 in o["uscite"] and o["op"] not in VISTE_ATEN]
    out = {"moltiplicazioni": len(mat), "norm": len(norm), "gelu": len(gelu), "uscite_bf16": len(bf16_out)}
    norm_ok = bool(norm) and all(set(o["ingressi"]) == {f32} and set(o["uscite"]) == {f32} for o in norm)
    gelu_ok = len(gelu) == 1 and gelu[0]["ingressi"] == [f32] and gelu[0]["uscite"] == [f32]
    if condizione == RIF_P:
        mat_ok = len(mat) == 2 and all(set(o["ingressi"]) == {f32} and o["uscite"] == [f32] for o in mat)
        conv_ok = not bf16_out
    elif condizione == PROVA_P:
        mat_ok = len(mat) == 2 and all(o["op"] == "mm" and o["ingressi"] == [b16, b16] and o["uscite"] == [f32]
                                       for o in mat)
        conv_ok = ([o["op"] for o in bf16_out] == ["_to_copy", "_to_copy"]
                   and all(o["ingressi"] == [f32] for o in bf16_out)
                   and [list(o["forme"][0]) for o in bf16_out] == [list(f) for f in forme_conversioni])
    else:
        raise ValueError(f"condizione {condizione!r}")
    out.update(moltiplicazioni_ok=mat_ok, conversioni_ok=conv_ok, norm_ok=norm_ok, gelu_ok=gelu_ok,
               ok=bool(mat_ok and conv_ok and norm_ok and gelu_ok))
    return out


# ---------------------------------------------------------------- 2. loss sulle posizioni supervisionate

PERCORSI_LOSS = ("tutte", "supervisionate")  # chunked_ce, supervised_chunked_ce
PASSO_STATO_LOSS = 3500
CHECKPOINT_LOSS = f"{RUN}/checkpoint/passo-{PASSO_STATO_LOSS:06d}"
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


# ---------------------------------------------------------------- 3. throughput a batch 1, 2, 4, 8

BATCH = (1, 2, 4, 8)
PASSAGGI_BATCH = 3  # passaggi completi del campione per batch, ordine dei batch ruotato di passaggio in passaggio
RISCALDAMENTO_BATCH = 16  # esempi del campione generati a ogni batch prima delle misure
SEME_CAMPIONE = 20261206
QUOTE_CAMPIONE = {"pilota-sviluppo": 64, "lettere-sviluppo": 32, "mm-sviluppo": 96, "mm-sviluppo-stile-nuovo": 64,
                  "supplemento-32090": 64, "f1-sviluppo": 96, "elenco-sviluppo": 32}
ESEMPI_CAMPIONE = sum(QUOTE_CAMPIONE.values())  # 448
LUNGHEZZA_MEDIA, LUNGHEZZA_LUNGA = 4, 12  # token generati nell'archivio del 32238 (BF16, batch 1)
LETTURA_BATCH = [
    "riferimento: batch 1 nello stesso job, con la configurazione scelta al punto 1",
    "batch b equivalente sul campione se tutte le uscite sono uguali a batch 1 per testo, EOS e token generati",
    "divergenze: conteggi per pacchetto, posizione del primo token diverso, distanza dei primi due logit a batch 1 in "
    "quel punto, ed effetto sul punteggio con le uscite del campione sostituite in quelle complete del riferimento",
    "il riferimento scientifico resta batch 1: un batch equivalente sul campione è un'opzione per valutazioni "
    "diagnostiche finché l'equivalenza non è verificata sull'intero sviluppo"]


def classe_lunghezza(uscita: dict) -> str:
    """breve (1-3 token), media (4-11), lunga (≥ 12 token o senza EOS), dall'uscita archiviata a batch 1."""
    if not uscita["eos"] or int(uscita["token_generati"]) >= LUNGHEZZA_LUNGA:
        return "lunga"
    return "media" if int(uscita["token_generati"]) >= LUNGHEZZA_MEDIA else "breve"


def campione_batch(per_pacchetto: dict[str, list[dict]]) -> list[dict]:
    """Campione del punto 3. per_pacchetto[p] = [{"id", "patch", "token_generati", "eos"}] nell'ordine del file degli
    ingressi. Per pacchetto: terzili del numero di patch (per rango, a parità l'ID), classe di lunghezza della risposta,
    celle (terzile, classe) mescolate con random.Random(f"{SEME_CAMPIONE}/{p}") in ordine di chiave, poi un esempio per
    cella a turno finché la quota è piena (le celle vuote si saltano). Ordine d'uscita: pacchetti di PACCHETTI, poi l'ordine
    di estrazione."""
    if sorted(per_pacchetto) != sorted(QUOTE_CAMPIONE):
        raise ValueError(f"pacchetti {sorted(per_pacchetto)}, attesi {sorted(QUOTE_CAMPIONE)}")
    out = []
    for p in PACCHETTI:
        righe = per_pacchetto[p]
        quota = QUOTE_CAMPIONE[p]
        if len(righe) < quota or len({r["id"] for r in righe}) != len(righe):
            raise ValueError(f"{p}: {len(righe)} righe per una quota di {quota}, o ID ripetuti")
        rango = {r["id"]: i for i, r in enumerate(sorted(righe, key=lambda r: (int(r["patch"]), r["id"])))}
        celle: dict[tuple[int, str], list[dict]] = {}
        for r in righe:
            t = rango[r["id"]] * 3 // len(righe)
            celle.setdefault((t, classe_lunghezza(r)), []).append(r)
        rng = random.Random(f"{SEME_CAMPIONE}/{p}")
        chiavi = sorted(celle, key=lambda k: (k[0], ("breve", "media", "lunga").index(k[1])))
        for k in chiavi:
            rng.shuffle(celle[k])
        scelte = []
        while len(scelte) < quota:
            for k in chiavi:
                if celle[k] and len(scelte) < quota:
                    r = celle[k].pop()
                    scelte.append({"pacchetto": p, "id": r["id"], "patch": int(r["patch"]),
                                   "token_generati": int(r["token_generati"]), "eos": bool(r["eos"]),
                                   "terzile_patch": k[0], "lunghezza": k[1]})
        out.extend(scelte)
    return out


def lettura_batch(concordanza: dict[int, dict], throughput: dict[int, float]) -> dict:
    """concordanza[b] = {"uguali", "esempi"} contro batch 1; throughput[b] = esempi al secondo."""
    eq = {b: concordanza[b]["uguali"] == concordanza[b]["esempi"] for b in BATCH if b != 1}
    migliori = [b for b in BATCH if b != 1 and eq[b]]
    b_max = max(migliori) if migliori else None
    return {"equivalenti_sul_campione": eq, "batch_maggiore_equivalente": b_max,
            "accelerazione_su_batch_1": {b: throughput[b] / throughput[1] for b in BATCH},
            "raccomandazione": ("batch 1 per le valutazioni scientifiche; " + (
                f"batch {b_max} equivalente sul campione ({throughput[b_max] / throughput[1]:.2f}× gli esempi al secondo) "
                f"per valutazioni diagnostiche, da verificare sull'intero sviluppo prima di usarlo nei punteggi"
                if b_max else "nessun batch maggiore di 1 equivalente sul campione"))}


CRITERIO = {
    "checkpoint": {"run": RUN, "job": JOB_RUN, "passo": PASSO, "cartella": CHECKPOINT, "adapter_sha256": ADAPTER_SHA256},
    "proiettori": {
        "condizioni": {c: {"vision_precision": "bf16", "proiettori": PRECISIONE_PROIETTORI[c]} for c in CONDIZIONI_P},
        "config": {"file": CONFIG, "sha256": CONFIG_SHA256, "condizione_encoder": CONDIZIONE_ENCODER,
                   "sha256_config_condizione": CONFIG_P_SHA256},
        "gestione_pbf16": GESTIONE_PBF16, "proiettori": list(PROIETTORI), "matrici": list(MATRICI),
        "tolleranza_matmul": TOLLERANZA_MATMUL, "tolleranza_norm": TOLLERANZA_NORM,
        "riproduzione": f"PF32 sulle prime {RIGHE_CAMPIONE} righe dei sette pacchetti (collaudo) e su tutte le 5.166 "
                        f"(inferenza) contro le uscite BF16 del {JOB_ARCHIVIO_P}; disaccordi solo come quasi-pareggi "
                        f"≤ {QUASI_PAREGGIO}",
        "archivio": {"cartella": ARCHIVIO_P, "sha256": ARCHIVIO_P_SHA256},
        "pacchetti": list(PACCHETTI), "punteggio": "primario e famiglie del §22.3 coi correttori e i pesi del 32224",
        "bootstrap": S.CRITERIO["bootstrap"], "latenza": LATENZA_P, "memoria": MEMORIA_P, "lettura": LETTURA_P,
        "margine_complessivo": float(S.MARGINE_COMPLESSIVO), "margine_famiglia": float(S.MARGINE_FAMIGLIA)},
    "loss": {"percorsi": list(PERCORSI_LOSS), "config": {"file": CONFIG, "sha256": CONFIG_SHA256},
             "stato": CHECKPOINT_LOSS, "passi": list(PASSI_LOSS), "passi_equivalenza": list(PASSI_EQUIVALENZA),
             "passo_aggiornamento": PASSO_AGGIORNAMENTO, "ripetizioni": RIPETIZIONI_EQUIVALENZA, "seme": SEME_PASSO,
             "tolleranze": TOLLERANZE_LOSS, "tempi": TEMPI_LOSS, "lettura": LETTURA_LOSS},
    "batch": {"batch": list(BATCH), "passaggi": PASSAGGI_BATCH, "riscaldamento": RISCALDAMENTO_BATCH,
              "campione": {"seme": SEME_CAMPIONE, "quote": QUOTE_CAMPIONE, "esempi": ESEMPI_CAMPIONE,
                           "lunghezza": {"media_da": LUNGHEZZA_MEDIA, "lunga_da": LUNGHEZZA_LUNGA},
                           "fonte_lunghezze": ARCHIVIO_P},
              "configurazione": "quella scelta dalla lettura del punto 1", "lettura": LETTURA_BATCH},
    "solo_sviluppo": True,
}
