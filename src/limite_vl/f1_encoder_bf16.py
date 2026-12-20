"""Encoder SigLIP2 in BF16 sul checkpoint C3, sola inferenza (docs/SCHEDA_PILOTA_1.md §24; incarico di Davide del
2026-12-05): condizioni, controlli, misure, statistica e lettura registrati prima di esaminare le uscite BF16.

**Checkpoint.** C3 al passo 3.605 (run 32194, `outputs/f1-architetture-3/run/C/checkpoint/passo-003605`), in sola
lettura; `vl_adapter.safetensors` con lo sha256 ADAPTER_SHA256, controllato all'inizio di ogni job prima delle misure.

**Condizioni** (CONDIZIONI): lo stesso snapshot di SigLIP2 e di Violetto, lo stesso adapter, la config registrata di C3
(`config/runs/f1-architetture-3-C.json`, sha256 controllato) con il solo `vision_precision` diverso:
- FP32 (riferimento): encoder in float32, TF32 spento durante l'encoder (il percorso dei run e del 32224);
- BF16: encoder in bfloat16, compresa la sua `post_layernorm`.
In entrambe: principale 24, rami 8 e 16 reiniettati dopo i blocchi 0 e 1 del decoder; feature in float32 al confine
fra encoder e proiettori (modeling._encode_groups), quindi LayerNorm per patch del principale, block_norm dei rami,
matrici e bias dei proiettori in FP32; Violetto in BF16; RMS e somma della reiniezione in FP32; attenzione "sdpa" in
encoder e decoder; generazione greedy a batch 1, al più 32 token, contratto della config.

**Riproduzione FP32** (collaudo, porta della catena): le prime RIGHE_CAMPIONE righe di ciascuno dei PACCHETTI,
nell'ordine del file degli ingressi, rigenerate in FP32 col codice nuovo, devono essere uguali alle predizioni
archiviate del run al passo 3.605 (testo, EOS, token generati); un disaccordo è ammesso solo come quasi-pareggio bf16 al
primo token diverso (distanza fra i primi due logit ≤ QUASI_PAREGGIO).

**Riferimento FP32 per la qualità:** le predizioni FP32 rigenerate per intero nel job di inferenza, nello stesso job e
con lo stesso codice delle BF16. Il punteggio le confronta ID per ID con quelle archiviate: se coincidono, il
riferimento è anche il 32224 (primario 60,06, coordinate 122/150, PlotQA 0/64, UniMER 0/60); i disaccordi si riportano
con la distanza dei logit al primo token diverso.

**Qualità** (sullo sviluppo; il riservato resta chiuso): ID, correttori, pesi e componenti del 32224 (f1_selezione);
primario, quattro famiglie, sensibilità e conteggi per componente nelle due condizioni; BF16 − FP32 con IC95 appaiati
col bootstrap del §22.6 (S.BOOTSTRAP, 10.000 repliche con default_rng(20261206) in S3.bootstrap_componenti).
Per le coordinate del pilota si contano le coppie risolte solo in FP32, solo in BF16 e in entrambe le condizioni.
PlotQA (64) e UniMER (60) restano a parte, con le uscite senza EOS al limite di 32 token. Si riportano anche
sviluppo v4, elenco delle lettere e uscite uguali fra le condizioni per pacchetto.

**Latenza** (LATENZA): metodo del 32223 (§22.5) sui 40 ingressi registrati, le due condizioni caricate insieme sulla
stessa H100 e alternate (nel giro k l'ordine FP32, BF16 ruotato di k posizioni), cronometrate entrambe di nuovo.

**Memoria** (MEMORIA): una sola configurazione residente alla volta, in un processo nuovo per condizione, sugli stessi
40 ingressi: GiB allocati dopo il caricamento e picco allocato durante l'inferenza, separati dalla memoria riservata
dall'allocatore e da quella occupata sul dispositivo.

**Lettura registrata** (`lettura`, analoga al §22.4 con FP32 come riferimento fisso):
1. BF16 è ammessa per la qualità se il suo primario è al più 3 punti sotto FP32 e ogni famiglia al più 5 punti sotto
   (stime esatte, estremi inclusi);
2. BF16 è più veloce se TTFT_FP32 − TTFT_BF16 supera il massimo fra le due variabilità (massimo − minimo dei giri);
3. raccomandazione: BF16 per l'inferenza di C3 se 1 e 2, altrimenti FP32. Memoria, tempo di generazione e IC95 si
   riportano e non cambiano la lettura. La decisione resta di Davide.

Solo libreria standard.
"""
from __future__ import annotations

import copy
import hashlib
import json

from . import f1_selezione as S
from . import f1_selezione_3 as S3

SERIE = "f1-encoder-bf16"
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
RIFERIMENTO, PROVA = "FP32", "BF16"
PRECISIONE = {"FP32": "fp32", "BF16": "bf16"}  # VLConfig.vision_precision
DTYPE_ENCODER = {"FP32": "torch.float32", "BF16": "torch.bfloat16"}
ATTENZIONE = "sdpa"  # encoder e decoder, in entrambe le condizioni

# pacchetti di sviluppo valutati: quelli del primario e del supplemento, poi i descrittivi (sviluppo v4, elenco)
PACCHETTI_PRIMARIO = ("pilota-sviluppo", "lettere-sviluppo", "mm-sviluppo", "mm-sviluppo-stile-nuovo", "supplemento-32090")
PACCHETTI_DESCRITTIVI = ("f1-sviluppo", "elenco-sviluppo")
PACCHETTI = PACCHETTI_PRIMARIO + PACCHETTI_DESCRITTIVI
RIGHE_CAMPIONE = 8  # riproduzione FP32: le prime 8 righe di ogni pacchetto (56 in tutto)
QUASI_PAREGGIO = S3.QUASI_PAREGGIO  # 0,125
MAX_NUOVI_TOKEN = 32
TOLLERANZA_NORM = 1e-4  # ingresso della prima matrice contro il calcolo indipendente in float64 (scarto relativo)

# predizioni archiviate del run 32194 al passo 3.605 (rapporto 32191-32197, run/C/predizioni)
PREDIZIONI_ARCHIVIATE_SHA256 = {
    "elenco-sviluppo": "05d22154d9244f49c1ce5530e555a949671b7465385b09430a541227fdcc6392",
    "f1-sviluppo": "7877c6ae6b5f21436322329a76e3b485c7eee62e0055dbad3c255f56325b2791",
    "lettere-sviluppo": "a132a75c489b6637cdd5b91d4b49144a9fd37336ec42b2793a5a82d8359080d9",
    "mm-sviluppo": "f62f87f841767162756239230ef03626afaa0e8d9c40ab0bf047e5e011571982",
    "mm-sviluppo-stile-nuovo": "6858c938be7ef0410bae0a27aa6697411abb016d68a365385282197e0b9a6aa0",
    "pilota-sviluppo": "3c50749c5dd70f18e8cf94c0f8a9d1e65bb219fb13d5d39a75408e72f1842c08",
    "supplemento-32090": "59c3b5b21465f8f87edb6ac3ef169ffb950af005d07b4915efae5139109e7223"}
RIGHE_PACCHETTO = {"elenco-sviluppo": 214, "f1-sviluppo": 2608, "lettere-sviluppo": 180, "mm-sviluppo": 756,
                   "mm-sviluppo-stile-nuovo": 384, "pilota-sviluppo": 900, "supplemento-32090": 124}

# punteggio 32224 di C3 al passo 3.605 (punteggi.json, passi.C3.3605), riprodotto dalla verifica CPU prima dei job GPU
PUNTEGGIO_32224 = "outputs/f1-architetture-3/punteggio-32224/punteggi.json"
PUNTEGGIO_32224_SHA256 = "bd8d7809c0cf5bf4073add0d664651cfacccb290c0cf1e0d017e1cb2fba320f8"
PUNTEGGI_32224 = {"geometria": 0.9488888888888889, "grafici": 0.31106827175322527, "formule": 0.967125621292288,
                  "pagine": 0.17546180257336227, "primario": 0.600636146126941,
                  "sensibilita_esposizioni": 0.7786085975474966, "plotqa": 0.0, "unimer": 0.0}
COMPONENTI_32224 = {
    "formule|mm-sviluppo-stile-nuovo|formule/dettaglio": (41, 44),
    "formule|mm-sviluppo-stile-nuovo|formule/trascrizione": (82, 84),
    "formule|mm-sviluppo|formule/dettaglio": (87, 90), "formule|mm-sviluppo|formule/trascrizione": (161, 162),
    "geometria|lettere-sviluppo|coord/pair_lr": (30, 30), "geometria|lettere-sviluppo|coord/pair_ud": (30, 30),
    "geometria|lettere-sviluppo|coord/quadrant": (30, 30), "geometria|pilota-sviluppo|coords": (122, 150),
    "geometria|pilota-sviluppo|intersections": (132, 150), "geometria|pilota-sviluppo|quadrant": (150, 150),
    "grafici|mm-sviluppo-stile-nuovo|grafici/confronto": (5, 31), "grafici|mm-sviluppo-stile-nuovo|grafici/serie": (20, 41),
    "grafici|mm-sviluppo-stile-nuovo|grafici/valore": (9, 56), "grafici|mm-sviluppo|grafici/confronto": (22, 61),
    "grafici|mm-sviluppo|grafici/serie": (34, 77), "grafici|mm-sviluppo|grafici/valore": (29, 114),
    "pagine|mm-sviluppo-stile-nuovo|pagine/campo": (8, 43), "pagine|mm-sviluppo-stile-nuovo|pagine/cella": (3, 46),
    "pagine|mm-sviluppo-stile-nuovo|pagine/unita": (6, 39), "pagine|mm-sviluppo|pagine/campo": (24, 87),
    "pagine|mm-sviluppo|pagine/cella": (9, 92), "pagine|mm-sviluppo|pagine/unita": (20, 73),
    "supplemento|plotqa|confronto": (0, 16), "supplemento|plotqa|massimo": (0, 16), "supplemento|plotqa|serie": (0, 16),
    "supplemento|plotqa|valore": (0, 16), "supplemento|unimer|trascrizione": (0, 60)}
UNIMER_AL_LIMITE_32224 = 35  # uscite UniMER senza EOS con 32 token

# latenza di C3 nel 32223 (altro job): solo descrittiva
LATENZA_32223 = {"ttft_s": 0.07141074165701866, "ampiezza_s": 0.0005302160978317288, "prefill_s": 0.06826826948672533,
                 "parametri_visivi_attivi": 412349520}
CAMPIONE_LATENZA = "config/diagnosi/f1-architetture-2-rami-campione.json"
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

LETTURA = [
    "riferimento fisso: FP32",
    "BF16 ammessa per la qualità con primario ≥ FP32 − 3 punti e ogni famiglia ≥ FP32 − 5 punti (stime esatte, estremi "
    "inclusi)",
    "BF16 più veloce se TTFT_FP32 − TTFT_BF16 > massimo fra le due variabilità",
    "raccomandazione: BF16 per l'inferenza di C3 se ammessa e più veloce, altrimenti FP32; memoria, tempo di "
    "generazione e IC95 si riportano senza cambiare la lettura; decide Davide"]

CRITERIO = {
    "checkpoint": {"run": RUN, "job": JOB_RUN, "passo": PASSO, "cartella": CHECKPOINT, "adapter_sha256": ADAPTER_SHA256},
    "config": {"file": CONFIG, "sha256": CONFIG_SHA256, "campo_diverso": "vision_precision"},
    "condizioni": {c: {"vision_precision": PRECISIONE[c], "encoder": DTYPE_ENCODER[c]} for c in CONDIZIONI},
    "comune": "principale 24, rami 8 e 16 dopo i blocchi 0 e 1 del decoder; feature in float32 al confine fra encoder e "
              "proiettori; norm, matrici e bias dei proiettori in FP32; Violetto in BF16; RMS e somma della "
              "reiniezione in FP32; attenzione sdpa; greedy a batch 1, al più 32 token",
    "riproduzione_fp32": f"prime {RIGHE_CAMPIONE} righe di {', '.join(PACCHETTI)} contro le predizioni archiviate del "
                         f"run {JOB_RUN} al passo {PASSO}; disaccordi solo come quasi-pareggi ≤ {QUASI_PAREGGIO}",
    "riferimento_qualita": "FP32 rigenerato per intero nel job di inferenza, confrontato ID per ID con l'archivio",
    "pacchetti": list(PACCHETTI),
    "punteggio": "primario e famiglie del §22.3 coi correttori e i pesi del 32224",
    "bootstrap": S.BOOTSTRAP,
    "latenza": LATENZA, "memoria": MEMORIA, "lettura": LETTURA,
    "margine_complessivo": float(S.MARGINE_COMPLESSIVO), "margine_famiglia": float(S.MARGINE_FAMIGLIA),
    "solo_sviluppo": True,
}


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


def ordine_giro(k: int, condizioni=CONDIZIONI) -> list[str]:
    """Condizioni del giro k: FP32, BF16 ruotato di k posizioni."""
    k %= len(condizioni)
    return list(condizioni[k:]) + list(condizioni[:k])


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


def coppie_coordinate(corr: dict[str, dict[str, int]], grappoli: list[list[str]]) -> dict:
    """Coppie delle coordinate del pilota (grappoli della struttura) risolte, cioè con entrambe le risposte corrette:
    solo FP32, solo BF16, in entrambe, in nessuna."""
    sol = {c: [all(corr[c][i] for i in g) for g in grappoli] for c in CONDIZIONI}
    a, b = sol[RIFERIMENTO], sol[PROVA]
    return {"coppie": len(grappoli), "solo_FP32": sum(x and not y for x, y in zip(a, b)),
            "solo_BF16": sum(y and not x for x, y in zip(a, b)), "entrambe": sum(x and y for x, y in zip(a, b)),
            "nessuna": sum(not x and not y for x, y in zip(a, b)), "FP32": sum(a), "BF16": sum(b)}


def lettura(stime: dict[str, dict], latenza: dict[str, dict]) -> dict:
    """Lettura registrata: stime[c] coi punteggi (Fraction) di FP32 e BF16; latenza[c] = {"ttft": s, "ampiezza": s}.
    Ammissione di BF16 coi margini del §22.4 rispetto a FP32, poi la latenza."""
    ref, x = stime[RIFERIMENTO], stime[PROVA]
    motivi = []
    if x["primario"] < ref["primario"] - S.MARGINE_COMPLESSIVO:
        motivi.append(f"primario {float(x['primario'] - ref['primario']) * 100:+.2f} punti da FP32, oltre −3")
    for f in S.FAMIGLIE:
        if x[f] < ref[f] - S.MARGINE_FAMIGLIA:
            motivi.append(f"{f} {float(x[f] - ref[f]) * 100:+.2f} punti da FP32, oltre −5")
    ammessa = not motivi
    guadagno = latenza[RIFERIMENTO]["ttft"] - latenza[PROVA]["ttft"]
    soglia = max(latenza[RIFERIMENTO]["ampiezza"], latenza[PROVA]["ampiezza"])
    piu_veloce = guadagno > soglia
    if ammessa and piu_veloce:
        scelta, motivo = PROVA, "BF16: ammessa per la qualità e più veloce al primo token oltre la variabilità"
    elif not ammessa:
        scelta, motivo = RIFERIMENTO, "FP32: BF16 esclusa per la qualità (" + "; ".join(motivi) + ")"
    else:
        scelta, motivo = RIFERIMENTO, "FP32: BF16 ammessa ma non più veloce oltre la variabilità delle misure ripetute"
    return {"riferimento": RIFERIMENTO, "bf16_ammessa": ammessa, "motivi_esclusione": motivi,
            "guadagno_ttft_s": guadagno, "soglia_variabilita_s": soglia, "bf16_piu_veloce": piu_veloce,
            "scelta": scelta, "motivo": motivo,
            "differenze": {k: float(x[k] - ref[k]) for k in S.PUNTEGGI if k in x and k in ref}}
