"""Coda di padding del collator su H100 (docs/SCHEDA_PILOTA_1.md §27; via libera di Davide del 2026-12-07): collaudo
breve registrato qui prima del job. Il commit `50b1afa` fa proseguire le posizioni nella coda di padding delle righe con
un solo esempio (PackedCollator, quindi `collate` del trainer F1). Prima la coda ripartiva da 0: transformers vedeva un
documento in più e, con `sdpa`, costruiva in ogni lotto con righe di lunghezza diversa due maschere dense (globale e a
finestra) passate a tutti i 48 layer del decoder. Su CPU le due code danno la stessa loss (differenza 0; rapporto
`correzioni-revisione-0512c18-50b1afa`, prova 7). Il collaudo misura su H100 quello che la CPU non dice: kernel di
attenzione scelto, tempo del passo, memoria e differenze numeriche sui minibatch reali. La diagnosi del §27.2 (sezione
in fondo, `CRITERIO_DIAGNOSI`) confronta le due strade cuDNN con l'attenzione del decoder in float32.

**Stato e dati.** Quelli del §26: config registrata di C3, stato del passo 3.500 del run 32194 (adapter, NorMuon/AdamW e
schedule, in sola lettura), minibatch reali 3.500-3.507 da 16 esempi, uguali a quelli della verifica 32263.

**Code.** STORICA: posizioni della coda da 0 (collator fino al `0512c18`, quindi i run 32162-32224 e i collaudi del
§25-26). NUOVA: posizioni che proseguono (collator dal `50b1afa`). I lotti si costruiscono una volta con la `collate` del
trainer (NUOVA); la STORICA cambia le sole `position_ids` della coda, ricavate con `posizioni_riga` dalle lunghezze
degli esempi. `input_ids`, label, pixel e posizioni dei token reali restano gli stessi tensori.

**Precisioni.** RIF (quella dei run storici: SigLIP2 e proiettori FP32, Violetto BF16) e MISTA (scelta di Davide per i
training successivi, §26). In entrambe Violetto è in BF16, quindi l'attenzione del decoder è la stessa.

**GQA.** Violetto ha 10 teste di query e 2 di chiave e valore. Con una maschera esplicita transformers 5.6.2 non usa la
GQA nativa di `sdpa` (`use_gqa_in_sdpa` richiede `attention_mask is None`): ripete K e V su tutte le teste (`repeat_kv`)
e nel backward somma i gradienti del gruppo in bf16 fuori dal kernel. Con la coda NUOVA il kernel riceve
`enable_gqa=True`. Su CPU, col C3 piccolo, il forward è identico bit per bit fra le code e i gradienti dell'adapter
differiscono di 1,46·10⁻² relativo in modo deterministico; forzando la stessa gestione della GQA nelle due code la
differenza è 0. I controlli (punto 3) separano quindi la GQA dal kernel.

**Misure**, in un'unica allocazione:
1. esame su un passo completo per precisione e coda (minibatch 3.500): chiamate di `scaled_dot_product_attention` nel
   decoder (maschera presente, forma, dtype e byte; `is_causal`) e operatori aten dei kernel di attenzione nel forward
   del decoder e nel backward;
2. confronto numerico per minibatch dallo stesso stato, RIPETIZIONI ripetizioni alternate per coda: loss, norma prima
   del clip, gradienti e aggiornamenti dei proiettori, col rumore fra ripetizioni della stessa coda; maschere di ogni
   minibatch dalla prima ripetizione;
3. controlli in MISTA con la stessa gestione della GQA nelle due code (`repeat_kv`, come la STORICA): col kernel di
   default (`stessa_gqa`) e con CONTROLLO_KERNEL imposto (`stessa_gqa_stesso_kernel`); un errore si registra senza
   fermare il collaudo;
4. tempi di passi completi per precisione, code alternate (TEMPI), e picco di memoria allocata.

Solo libreria standard; nessun checkpoint scritto, il riservato resta chiuso.
"""
from __future__ import annotations

from . import f1_precisione_mista as PMX

SERIE = "f1-coda"
VARIANTE = PMX.VARIANTE  # C3
RUN = PMX.RUN
JOB_RUN = PMX.JOB_RUN  # 32194
CONFIG = PMX.CONFIG
CONFIG_SHA256 = PMX.CONFIG_SHA256
ARCHITETTURA = PMX.ARCHITETTURA
PASSO_STATO = PMX.PASSO_STATO  # 3.500
CHECKPOINT_STATO = PMX.CHECKPOINT_STATO
STATO_SHA256 = PMX.STATO_SHA256
PASSI_TOTALI_RUN = PMX.PASSI_TOTALI_RUN
PASSI_RUN_SHA256 = PMX.PASSI_RUN_SHA256
CONSUMATI_RUN_SHA256 = PMX.CONSUMATI_RUN_SHA256
ESEMPI = PMX.ESEMPI_MICRO  # 16 esempi per minibatch, uno per riga
GIB = PMX.GIB

# verifica del §26 (job 32263, conforme): stessi minibatch 3.500-3.507
JOB_VERIFICA_32263 = 32263
VERIFICA_32263 = "outputs/f1-precisione-mista/verifica-32263"
VERIFICA_32263_SHA256 = {"verifica.json": "50665cff41f463dde047d74ffee8e128e34972e0b743cbe55d48944d9d14025a",
                         "gruppi.json": "66f5c12228803fcd8be3a549081896da3987df2686912de60fe061a1edf5946d"}

CODE = ("STORICA", "NUOVA")
STORICA, NUOVA = CODE
PRECISIONI = PMX.CONDIZIONI  # ("RIF", "MISTA")
RIF, MISTA = PRECISIONI
VISION_PRECISION = PMX.VISION_PRECISION
PRODOTTI_PROIETTORI = PMX.PRODOTTI_PROIETTORI
PASSI = PMX.PASSI  # 3.500-3.507
PASSO_ESAME = 3500
PASSO_RIPRODUZIONE = PMX.PASSO_RIPRODUZIONE  # 3.500: RIF con la coda STORICA riproduce il run
RIPETIZIONI = 3
SEME_PASSO = PMX.SEME_PASSO
FINESTRA = 1024  # sliding_window di Violetto: fino a questa lunghezza la coda NUOVA non richiede maschere
CONTROLLO_KERNEL = "EFFICIENT_ATTENTION"  # torch.nn.attention.SDPBackend
CONTROLLI = {"stessa_gqa": None, "stessa_gqa_stesso_kernel": CONTROLLO_KERNEL}  # nome -> backend imposto (None: default)
TESTE_VIOLETTO = {"query": 10, "chiave_valore": 2}  # copia MLX locale di Violetto; il collaudo le rilegge dalle forme
RIPETIZIONI_CONTROLLO = 2
TOLLERANZE = {
    "riproduzione_loss_relativa": PMX.TOLLERANZE["riproduzione_loss_relativa"],  # 1e-3
    "riproduzione_norma_gradiente_relativa": PMX.TOLLERANZE["riproduzione_norma_gradiente_relativa"],  # 1e-2
    "loss_fra_code_relativa": 1e-3}  # stessa tolleranza con cui un job riproduce la loss del run
TEMPI = {"riscaldamento": 2, "giri": 5,
         "ordine": "per precisione (prima RIF, poi MISTA): nel giro g, per il minibatch di indice i, le code nell'ordine "
                   "STORICA, NUOVA ruotato di g + i posizioni; torre dell'encoder, prodotti dei proiettori e stato "
                   "(adapter, ottimizzatori, schedule) preparati e ripristinati prima di ogni passo, fuori dal tempo",
         "passo": "come nel §26: sincronizzazione, zero_grad, forward fino agli stati, chunked_ce, backward, clip, passo "
                  "degli ottimizzatori e della schedule, sincronizzazione; lotti già sulla GPU",
         "sintesi": "per giro media sui minibatch; mediana dei giri e variabilità (massimo − minimo dei giri)",
         "memoria": "picco allocato per passo dopo reset_peak_memory_stats, massimo sui passi"}
STRUMENTI_DISATTIVI_NEI_TEMPI = "registro di sdpa e degli operatori attivo solo in esame, confronto e controllo"
LETTURA = [
    "guadagno della coda nuova, per precisione = tempo per passo STORICA − NUOVA (mediane dei giri); distinguibile se "
    "supera la variabilità maggiore delle due code; percentuale sul tempo della STORICA",
    "memoria: differenza dei picchi allocati massimi",
    "kernel e GQA: operatori aten di attenzione nel forward del decoder e nel backward, enable_gqa e teste di K e V "
    "passate al kernel, per coda (descrittivo)",
    "loss equivalente se per ogni minibatch e precisione |loss STORICA − loss NUOVA| (mediana fra le coppie di "
    "ripetizioni) ≤ 1e-3 × |loss STORICA|, la tolleranza con cui un job riproduce la loss del run",
    "gradienti e aggiornamenti dei proiettori: descrittivi, col rapporto fra la differenza fra code e il rumore entro "
    "una coda, e con la differenza RIF − MISTA del §26 (7-17% degli aggiornamenti) come scala",
    "controlli: descrittivi; con la stessa GQA indicano quanta parte della differenza fra code viene dalla gestione "
    "della GQA e quanta dal kernel",
    "proposta: la coda nuova resta per i training successivi se la loss è equivalente in entrambe le precisioni e i "
    "gradienti sono finiti; altrimenti si torna alla coda storica in attesa di una diagnosi; il guadagno si riporta in "
    "ogni caso; decide Davide"]


def posizioni_riga(lunghezze: list[int], lunghezza_riga: int, coda: str) -> list[int]:
    """position_ids di una riga con gli esempi di lunghezze date, impacchettati in ordine e seguiti dalla coda di padding:
    le posizioni ripartono da 0 a ogni esempio; nella coda STORICA ripartono da 0, nella NUOVA proseguono se la riga ha un
    solo esempio e ripartono da 0 altrimenti (PackedCollator dal `50b1afa`)."""
    if coda not in CODE:
        raise ValueError(f"coda {coda!r}")
    if not lunghezze or any(n <= 0 for n in lunghezze):
        raise ValueError(f"lunghezze {lunghezze!r}")
    pos = [i for n in lunghezze for i in range(n)]
    resto = lunghezza_riga - len(pos)
    if resto < 0:
        raise ValueError(f"{len(pos)} token in una riga da {lunghezza_riga}")
    inizio = len(pos) if (coda == NUOVA and len(lunghezze) == 1) else 0
    return pos + list(range(inizio, inizio + resto))


def maschere_attese(lunghezze_righe: list[int], coda: str) -> bool:
    """Maschere esplicite attese nel decoder per un lotto di righe con un esempio ciascuna: con la STORICA se almeno una
    riga ha una coda (lunghezze diverse); con la NUOVA mai, se nessuna riga supera la finestra."""
    lmax = max(lunghezze_righe)
    if coda == STORICA:
        return any(n < lmax for n in lunghezze_righe)
    if lmax > FINESTRA:
        raise ValueError(f"riga da {lmax} token oltre la finestra di {FINESTRA}: la maschera a finestra serve comunque")
    return False


def lettura_tempi(tempi: dict[str, dict], memoria: dict[str, int]) -> dict:
    """tempi[coda] = {"mediana_s", "ampiezza_s"} per passo da 16; memoria[coda] = picco allocato massimo (byte)."""
    t_s, t_n = tempi[STORICA]["mediana_s"], tempi[NUOVA]["mediana_s"]
    guadagno = t_s - t_n
    soglia = max(tempi[STORICA]["ampiezza_s"], tempi[NUOVA]["ampiezza_s"])
    return {"guadagno_s": guadagno, "guadagno_percentuale": 100 * guadagno / t_s, "soglia_variabilita_s": soglia,
            "distinguibile": guadagno > soglia, "esempi_al_secondo": {c: ESEMPI / tempi[c]["mediana_s"] for c in CODE},
            "risparmio_memoria_byte": memoria[STORICA] - memoria[NUOVA]}


def lettura_loss(loss: dict[str, dict[int, dict[str, list[float]]]]) -> dict:
    """loss[precisione][passo][coda] = loss delle ripetizioni. Differenza fra code = mediana di |l_S − l_N| sulle coppie
    di ripetizioni, relativa a |prima loss STORICA|; equivalente se ≤ la tolleranza in ogni minibatch e precisione."""
    tol = TOLLERANZE["loss_fra_code_relativa"]
    per = {}
    for prec, passi in loss.items():
        per[prec] = {}
        for s, v in passi.items():
            diffs = sorted(abs(a - b) for a in v[STORICA] for b in v[NUOVA])
            k = len(diffs)
            med = diffs[k // 2] if k % 2 else (diffs[k // 2 - 1] + diffs[k // 2]) / 2
            rel = med / abs(v[STORICA][0]) if v[STORICA][0] else float("inf")
            per[prec][s] = {"differenza_relativa": rel, "entro_tolleranza": rel <= tol}
    tutti = [x["entro_tolleranza"] for p in per.values() for x in p.values()]
    massimo = max((x["differenza_relativa"] for p in per.values() for x in p.values()), default=None)
    return {"per_minibatch": per, "tolleranza": tol, "equivalente": bool(tutti) and all(tutti),
            "massima_differenza_relativa": massimo}


def proposta(equivalente: bool, finiti: bool) -> str:
    if equivalente and finiti:
        return "coda NUOVA per i training successivi: loss equivalente in entrambe le precisioni, gradienti finiti"
    return "coda STORICA in attesa di una diagnosi: " + ("loss non equivalente" if not equivalente else "gradienti non finiti")


CRITERIO = {
    "stato": {"run": RUN, "job": JOB_RUN, "passo": PASSO_STATO, "cartella": CHECKPOINT_STATO, "sha256": STATO_SHA256,
              "passi_run_sha256": PASSI_RUN_SHA256, "consumati_run_sha256": CONSUMATI_RUN_SHA256,
              "verifica_32263": {"cartella": VERIFICA_32263, "sha256": VERIFICA_32263_SHA256}},
    "config": {"file": CONFIG, "sha256": CONFIG_SHA256, "loss": "chunked_ce"},
    "code": {STORICA: "posizioni della coda da 0 (collator fino al 0512c18)",
             NUOVA: "posizioni che proseguono nella coda delle righe con un solo esempio (collator dal 50b1afa)"},
    "precisioni": {p: {"vision_precision": VISION_PRECISION[p], "prodotti_proiettori": PRODOTTI_PROIETTORI[p],
                       "decoder": "bf16"} for p in PRECISIONI},
    "passi": list(PASSI), "passo_esame": PASSO_ESAME, "passo_riproduzione": PASSO_RIPRODUZIONE,
    "ripetizioni": RIPETIZIONI, "seme": SEME_PASSO, "finestra": FINESTRA,
    "controlli": {"varianti": CONTROLLI, "gqa": "repeat_kv in entrambe le code (use_gqa_in_sdpa → False)",
                  "precisione": MISTA, "ripetizioni": RIPETIZIONI_CONTROLLO},
    "teste_violetto": TESTE_VIOLETTO,
    "tolleranze": TOLLERANZE, "tempi": TEMPI, "strumenti": STRUMENTI_DISATTIVI_NEI_TEMPI, "lettura": LETTURA,
    "solo_addestramento": "minibatch del training del run 32194; nessuna valutazione, il riservato resta chiuso",
}


# ---------------------------------------------------------------- diagnosi (§27.2, via libera di Davide del 2026-12-08)
# Il collaudo 32325 ha trovato la loss diversa fra le code fino a 3,65e-2 relativo, dal kernel cuDNN con e senza maschera.
# La diagnosi misura quale delle due strade cuDNN sta più vicina a un riferimento con l'attenzione del decoder in float32,
# dallo stesso stato e sugli stessi minibatch. Registrata prima del job.
JOB_COLLAUDO = 32325
COLLAUDO = "outputs/f1-coda/collaudo-32325"
COLLAUDO_SHA256 = "ccd5567e7a65c41889f54e64ff62f73599593eb204f45d296babbe5146b01939"  # collaudo.json
DEFAULT, F32, EFF = "default", "f32", "EFFICIENT_ATTENTION"
STRADE = {"STORICA": (STORICA, DEFAULT), "NUOVA": (NUOVA, DEFAULT),  # nome -> (coda, attenzione del decoder)
          "STORICA_F32": (STORICA, F32), "NUOVA_F32": (NUOVA, F32)}
RIFERIMENTO_DI = {"STORICA": "STORICA_F32", "NUOVA": "NUOVA_F32"}  # strada cuDNN -> riferimento della stessa coda
STRADA_EFF = ("STORICA_EFF", STORICA, EFF)  # contesto: kernel efficient imposto, coda STORICA (K e V ripetuti)
RIPETIZIONI_DIAGNOSI = 3
RIPETIZIONI_EFF = 2
RIFERIMENTO = ("attenzione del decoder in float32: in ogni chiamata di scaled_dot_product_attention dentro il forward del "
               "decoder q, k e v passano da bf16 a float32 e il calcolo usa il kernel MATH; la GQA si fa dentro il kernel "
               "(use_gqa_in_sdpa → True nel decoder) in entrambe le code; l'uscita torna in bf16; TF32 spento; encoder, "
               "proiettori, resto del decoder, loss e ottimizzatori invariati")
TOLLERANZA_RIFERIMENTO = 1e-5  # loss STORICA_F32 contro NUOVA_F32, relativa: il riferimento non dipende dalla coda
GRUPPO_GRADIENTI = "proiettori"
LETTURA_DIAGNOSI = [
    "distanza dal riferimento, per precisione e minibatch, di ciascuna strada cuDNN (STORICA, NUOVA) dal riferimento "
    "float32 della stessa coda: loss = |l − l_rif| / |l_rif| (mediana sulle coppie di ripetizioni); gradienti dei "
    "proiettori = norma della differenza relativa alla norma del riferimento (mediana sulle coppie)",
    "per precisione: mediane sugli 8 minibatch delle distanze; NUOVA più vicina se la sua mediana è minore per la loss "
    "e per i gradienti, STORICA più vicina se è minore la sua per entrambe, altrimenti nessuna più vicina",
    "complessiva: lo stesso verdetto nelle due precisioni, altrimenti nessuna più vicina",
    "proposta: STORICA più vicina → coda STORICA per i training successivi; NUOVA più vicina o nessuna più vicina → coda "
    "NUOVA per i training successivi, con la STORICA per i confronti con i run storici; con il riferimento incoerente o "
    "valori non finiti la diagnosi non conclude e resta la STORICA; decide Davide",
    "descrittivi: conteggio dei minibatch in cui la NUOVA è più vicina, rumore fra ripetizioni, aggiornamenti, kernel "
    "efficient contro il riferimento, uguaglianza con le loss del collaudo 32325"]


def mediana(xs: list[float]) -> float:
    s = sorted(xs)
    k = len(s)
    if not k:
        raise ValueError("mediana di un elenco vuoto")
    return s[k // 2] if k % 2 else (s[k // 2 - 1] + s[k // 2]) / 2


def distanza_loss(loss: list[float], loss_rif: list[float]) -> float:
    """Mediana di |l − l_rif| sulle coppie di ripetizioni, relativa a |prima loss del riferimento|."""
    if not loss_rif[0]:
        return float("inf")
    return mediana([abs(a - b) for a in loss for b in loss_rif]) / abs(loss_rif[0])


def lettura_diagnosi(dist: dict[str, dict[int, dict[str, dict[str, float]]]]) -> dict:
    """dist[precisione][passo] = {"loss": {STORICA: d, NUOVA: d}, "gradienti": {STORICA: d, NUOVA: d}}."""
    per, verdetti = {}, {}
    for prec, passi in dist.items():
        med = {m: {cd: mediana([v[m][cd] for v in passi.values()]) for cd in CODE} for m in ("loss", "gradienti")}
        nuova_piu_vicina = {m: sum(v[m][NUOVA] < v[m][STORICA] for v in passi.values()) for m in ("loss", "gradienti")}
        if all(med[m][NUOVA] < med[m][STORICA] for m in med):
            verdetto = NUOVA
        elif all(med[m][STORICA] < med[m][NUOVA] for m in med):
            verdetto = STORICA
        else:
            verdetto = "nessuna"
        per[prec] = {"mediane": med, "minibatch_con_la_nuova_piu_vicina": nuova_piu_vicina, "minibatch": len(passi),
                     "verdetto": verdetto}
        verdetti[prec] = verdetto
    vs = set(verdetti.values())
    return {"per_precisione": per, "verdetto": vs.pop() if len(vs) == 1 else "nessuna"}


def proposta_diagnosi(verdetto: str, riferimento_coerente: bool, finiti: bool) -> str:
    if not (riferimento_coerente and finiti):
        return ("diagnosi non conclusiva (" + ("riferimento incoerente fra le code" if not riferimento_coerente
                                               else "valori non finiti") + "): resta la coda STORICA")
    if verdetto == STORICA:
        return ("coda STORICA per i training successivi: più vicina al riferimento float32 per loss e gradienti in "
                "entrambe le precisioni")
    motivo = ("più vicina al riferimento float32 per loss e gradienti in entrambe le precisioni" if verdetto == NUOVA
              else "nessuna delle due strade più vicina al riferimento float32 in modo coerente")
    return f"coda NUOVA per i training successivi ({motivo}); la STORICA resta per i confronti con i run storici"


CRITERIO_DIAGNOSI = {
    "collaudo": {"job": JOB_COLLAUDO, "cartella": COLLAUDO, "collaudo_json_sha256": COLLAUDO_SHA256},
    "stato": CRITERIO["stato"], "config": CRITERIO["config"], "code": CRITERIO["code"],
    "precisioni": CRITERIO["precisioni"], "passi": list(PASSI), "passo_esame": PASSO_ESAME, "seme": SEME_PASSO,
    "strade": {k: {"coda": c, "attenzione_del_decoder": a} for k, (c, a) in STRADE.items()},
    "riferimento_di": RIFERIMENTO_DI, "riferimento": RIFERIMENTO,
    "contesto": {"strada": STRADA_EFF[0], "coda": STRADA_EFF[1], "kernel": STRADA_EFF[2], "ripetizioni": RIPETIZIONI_EFF},
    "ripetizioni": RIPETIZIONI_DIAGNOSI, "ordine": "per precisione e minibatch, strade ruotate di una posizione per "
                                                    "ripetizione; stato ripristinato prima di ogni passo",
    "tolleranza_riferimento": TOLLERANZA_RIFERIMENTO, "gruppo_gradienti": GRUPPO_GRADIENTI,
    "riproduzione": {"passo": PASSO_RIPRODUZIONE, "tolleranze": {k: TOLLERANZE[k] for k in (
        "riproduzione_loss_relativa", "riproduzione_norma_gradiente_relativa")}},
    "lettura": LETTURA_DIAGNOSI,
    "solo_addestramento": CRITERIO["solo_addestramento"],
}
