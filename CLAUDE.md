# vision_limite (Limite-VL) su Lagrange — istruzioni per Claude Code

Progetto: aggiungere la visione a Limite 1B - Violetto su una H100 NVL del cluster Lagrange, per leggere immagini,
documenti e formule, collegare più immagini e risolvere problemi di matematica e scienze.

## Stato e decisioni attuali (da leggere per primo; aggiornato il 2026-12-06)

- **Decisione di Davide del 2026-12-01: SigLIP2 SO400M NaFlex è l'encoder di Limite-VL**, sulla base della prima
  tabella sullo sviluppo (job 31915). I run di Kanana-2 restano come confronto.
- **Esperimento di sola inferenza sulle coordinate (scheda §10.3, job 31928-31931), concluso.** L'anello attorno al
  punto nominato porta le coordinate esatte da 11 a 21 su 300 (+3,3 punti [+0,9; +5,7]). I numeri delle tacche
  ingranditi di 1,25 non hanno effetto rilevabile. Il modello non traduce la posizione nei valori degli assi. Rapporto in
  `rapporti/pilota1-coordinate-31930/` sul Mac; la sua proposta di scongelare Violetto è superata (punto seguente).
- **Decisione di Davide del 2026-12-01: primo run F1 del proiettore.** SigLIP2 SO400M NaFlex e i pesi originali di
  Violetto restano congelati; si addestrano il proiettore 2×2 + MLP, nuovo, e i due vettori dei delimitatori
  dell'immagine. Il riferimento è il run 31912. Ricetta, dati e comando nella scheda §11.
- **Primo run F1 concluso** (job 31949, punteggio 31950; scheda §11.8; `rapporti/f1-run-31949/`). Sullo sviluppo v4 la
  media dei compiti arriva al 62,3%, con conteggi, forme, grafici e numeri scritti appresi. Lettere e posizioni non si
  legano (etichette, relazioni fra punti, lato degli assi, quadranti al livello del caso; coordinate 1/126). Sullo
  sviluppo del pilota le coppie restano 30,2 punti sotto il 31912 [−33,9; −26,1].
- **Continuazione F1, conclusa il 2026-12-02** (scheda §12; decisione di Davide del 2026-12-01). AdamW contro NorMuon
  sulle due matrici del proiettore, dai pesi del passo 3080 del 31949, sul mix da 8.000 esposizioni del job 31978:
  3.600 immagini delle coppie del 31880, 1.200 di 600 coppie con le lettere scambiate, 3.200 del mix F1. NorMuon
  (formato `limite-vl-f1/2`) è verificato contro l'Algoritmo 1 del report di Violetto; collaudo H100 nel job 31979.
  - **Esito dei due run da 500 passi** (job 31980-31981, punteggio corretto 31983): si resta su AdamW. NorMuon dà +1,6
    punti di coppie del pilota [−1,1; +4,3], sotto il margine di 5. Il criterio registrato cade sul costo (rapporto
    1,20), che però dipende dalla GPU assegnata e non dall'ottimizzatore (+4 ms per passo).
  - **Rispetto al passo 3080:** entrambi migliorano il pilota di 18-19 punti (intersections +36-39, quadrant +17-19,
    coords fermo) senza perdere lo sviluppo v4 (64,4% e 63,5%).
  - **Lettere:** nessuno dei due impara le coppie con le lettere scambiate (0-1 coppie su 30 per compito).
  - **Diagnosi delle lettere** (job 31985-31987, scheda §13.1): il checkpoint AdamW del 31981 fallisce anche su 90
    coppie di training viste (1, 1 e 0 coppie su 30; `right` con gold `left` 29/30 su pair_lr); scambiare le lettere
    cambia la risposta in 1-3 coppie su 30. Le domande sulla presenza di un'etichetta restano al caso.
  - **Piano F1 da zero, AdamW contro NorMuon** (scheda §13.2, proposta): ricetta comune da 57.676 esempi (3.605 passi)
    con una domanda nuova, l'elenco delle etichette da sinistra a destra; calibrazione del lr di NorMuon sui primi lotti;
    i training partono dopo la scelta della ricetta da parte di Davide.
  - **Confronto F1 da zero avviato** (via libera di Davide del 2026-12-02; scheda §14): preparazione 31988 (57.676
    esempi, elenco verificato sulle scene reali, pesi iniziali `80712d02…`), calibrazione 31989 (lr di NorMuon 0,012,
    costo 1,004 sulla stessa H100); training AdamW 31991, poi NorMuon 31992 (afterany), punteggio CPU 31993 (afterok).
  - **Esito (scheda §14.5): NorMuon** secondo il criterio registrato. Coppie del pilota +16,0 punti [+12,1; +19,7]
    (intersections 83,3% contro 44,0%, quadrant 24,0% contro 15,3%, coords 0), sviluppo v4 78,7% contro 70,3% (+8,4
    [+6,5; +10,4]), costo 1,004. L'elenco si impara in entrambi (87-88% di sequenze esatte, 99% delle lettere), le coppie
    con le lettere scambiate no (0-2 su 30 per compito). Prossimo passo da decidere con Davide.
- **Confronto F1 fra livelli di SigLIP2** (via libera di Davide del 2026-12-02; scheda §15). Tre rami da un proiettore
  nuovo con la ricetta del 31992 (NorMuon 0,012, stesso mix da 57.676 esposizioni nello stesso ordine): A sul blocco 26
  (ultimo, riferimento), B sul 25, C sul 24, con la stessa `post_layernorm` congelata. Una sola copia dei pesi iniziali
  coi delimitatori estratti a caso (seme 1, scala delle righe di Violetto), che corregge quelli copiati nel 31988. Regola
  registrata prima dei run (§15.4): un ramo sostituisce A solo con almeno +3 punti di coppie del pilota, IC95 sopra 0 e
  tenuta; altrimenti resta A. Ordine dei run C, A, B. Fase successiva già decisa: blocchi 8, 16 e 24.
  - **Job:** preparazione 32045 (conforme, pesi iniziali `5a0d619a…`); collaudo GPU 32046; run 32047 (C), 32048 (A) e
    32049 (B), ciascuno con `afterok:32046` e `afterany` dal precedente; punteggio CPU 32050 con `afterok` dai tre.
    Tutti sul commit `8042760`, con `--kill-on-invalid-dep=yes`.
  - **Esito (scheda §15.8):** collaudo conforme (22/22), tre run e punteggio conformi sulla stessa H100. Per la regola
    vince C, il blocco 24: coppie del pilota +25,3 punti [+21,4; +28,9] su A, B +6,7 [+3,2; +10,1], sviluppo v4 90,7%
    contro 78,2%. Col blocco 24 il legame lettera-posizione si impara (lettere scambiate 68/90 contro 4; quadrant 90,0%
    contro 24,0%); la loss di C si stacca da A fra i passi 2.400 e 2.800. Costo ×0,94 per passo. Un seme per ramo.
- **Campione multimodale di revisione** (incarico di Davide del 2026-12-03; scheda §16). Grafici, formule, tabelle e
  pagine da generatori sintetici nuovi (`src/limite_vl/mm_*.py`, `scripts/campione_mm.py`):
  - 180 esempi, split per istanza decisi prima della resa, uno stile nuovo solo nello sviluppo;
  - controlli del layout e delle coppie, decontaminazione contro `pannello-v3`, processor e collator F1;
  - galleria offline con risposta prima del gold.

  Job CPU 32075, 32076 e 32078 (`slurm/campione_mm_cpu.sbatch`): consegnato il 32078, conforme
  (`rapporti/campione-mm-32078/` sul Mac). Davide ha confermato le 180 gold; F11 chiuso (somiglianza accidentale).
- **Mix F1 multimodale per le sei architetture** (incarico di Davide del 2026-12-03; scheda §17). 57.676 esposizioni
  (34.606 geometria da zero-1, 8.651 grafici, 8.651 formule, 5.768 pagine), seme e ordine fissati una volta per le sei
  varianti; sviluppo `mm-sviluppo`, `mm-sviluppo-stile-nuovo`, `supplemento-32090`; punteggio multimodale da
  `scripts/f1_mm_punteggio.py`. Preparazione 32093 conforme (`data/f1/mm-1`, chiavi in `data/f1/mm-1-chiave`), collaudo
  CPU 32094 conforme (40/40), riproducibilità byte per byte (32096). Coppia riservata
  `pilota1-riservato-quadrant-0000` esposta per errore ed esclusa dal punteggio cieco (§17.3). Pronti per il collaudo
  delle sei architetture, che è un incarico GPU successivo (`rapporti/f1-mm-32093/` sul Mac).
- **Sei architetture F1 e LayerNorm per patch appresa** (incarico di Davide del 2026-12-03, scheda §18; decisione del
  2026-12-04, scheda §19).
  - **Varianti** (blocchi da zero): A principale 24; B 24 con 8 e 16 all'ingresso; C 24 con 8 e 16 reiniettati dopo i
    blocchi 0 e 1 del decoder; D principale 26; E 26 con 8, 16 e 24 all'ingresso; F 26 con 8, 16 e 24 dopo i blocchi
    0, 1 e 2.
  - **Codice:**
    - rami in `src/limite_vl/modeling.py` (`vision_aux`, una passata del ViT, fusione prima della RMSNorm iniziale,
      reiniezione con hook armato nel prefill e consumato una volta);
    - trainer `limite-vl-f1/4`;
    - strumenti in `scripts/f1_architetture.py` (`inizializza`, `estendi`, `configura`, `collaudo`, `scala`).
  - **Ricetta dei run completi** (serie `f1-architetture-2`):
    - LayerNorm per patch prima del 2×2 con γ e β propri del principale e di ogni ramo (1.152 elementi, 1 e 0, AdamW
      senza weight decay);
    - SigLIP2, compresa la `post_layernorm`, e Violetto congelati;
    - la LayerNorm dopo il 2×2 è un esperimento successivo.
  - **Job:** serie 1 con 32108 (pesi iniziali), 32109 (verifiche sui dati), 32110 (collaudo GPU, 136/136) e 32111
    (scala); serie 2 con 32112 (pesi iniziali) e 32113 (collaudo GPU, 169/169, uguale bit per bit alla serie 1 al
    passo zero).
  - **Esito:** sei config `config/runs/f1-architetture-2-<X>.json` pronte. Pesi iniziali in
    `outputs/f1-architetture-2/iniziale`. Sei run da circa 9,6 ore GPU (8,6-16,4).
  - **Verifiche sui dati:** nessun duplicato nel training, mix intatto; campione storico 106 + 2 + 78 = 186.
  - **Da decidere con Davide prima di C ed F:** i rami reiniettati partono con un segnale da 2 a 4 ordini di grandezza
    più debole (scala dello stato ai blocchi 0-2), e col clipping globale bias, γ e β scendono sotto l'epsilon di AdamW.
  - **Diagnosi di sola inferenza al passo 12** (scheda §20; job 32127 e 32131, CPU, conformi;
    `rapporti/f1-diagnosi-rami-32127-32131/` sul Mac).
    - I rami producono ovunque lo stesso residuo, RMS circa 0,003.
    - Nei reiniettati il bf16 del decoder cambia solo il 2,4%, lo 0,2% e lo 0,024% degli elementi (blocchi 0, 1 e 2),
      e l'effetto sulle predizioni non ha verso (p = 0,64).
    - Nei fusi cambia l'89% degli elementi e spegnerli peggiora 35/40 esempi in B e 38/40 in E.
    - Proposta di Claude: collaudo mirato della scala in C ed F (`h + rms(h).detach() · r`); decide Davide.
  - **Reiniezione riscalata in C e F** (incarico di Davide del 2026-12-04, scheda §21): stessi pesi iniziali (32112) e
    minibatch (32113), cambia solo la somma nei punti di reiniezione (`aux_reinjection` "rms", formato
    `limite-vl-f1/5`, config `config/runs/f1-architetture-2-rms-{C,F}.json`). Regola registrata prima dei job:
    d = NLL_diretta (32131) − NLL_RMS al passo 12 sui 40 esempi del campione, bootstrap stratificato al 95% (seme
    20261205); RMS se l'intervallo è sopra zero, diretta se sotto, altrimenti inconcludente. Catena: test CPU, collaudo
    GPU di 12 passi, diagnosi e confronto CPU (`slurm/f1_reiniezione_rms_*.sbatch`). Niente training completi.
    - **Esito** (job 32144-32146, conformi; scheda §21.6; `rapporti/f1-reiniezione-rms-32144-32146/` sul Mac): RMS
      per C (d medio +0,072, IC95 [+0,038; +0,105], 33/40 positivi) e per F (+0,044 [+0,016; +0,073], 26/40). Dopo la
      somma riscalata cambia il 53-55% degli elementi dello stato; spegnere i rami peggiora 33/40 esempi (C) e 27/40
      (F). PlotQA esterno negativo (4 esempi). I run completi di C ed F con `f1-architetture-2-rms-{C,F}` partono solo
      col via libera di Davide.
  - **Sei training completi A-F** (incarico di Davide del 2026-12-05, scheda §22): A, B, D, E con
    `config/runs/f1-architetture-2-<X>.json`, C ed F con la reiniezione riscalata `f1-architetture-2-rms-{C,F}.json`,
    tutti dal passo zero coi pesi iniziali del 32112. Criterio registrato prima del primo lancio
    (`src/limite_vl/f1_selezione.py`):
    - punteggio primario al passo 3.605, 25% per geometria, grafici, formule e pagine;
    - ammesse le varianti entro 3 punti dal riferimento e 5 per famiglia; fra queste la più veloce al primo token;
    - a parità entro la variabilità, meno parametri visivi attivi.
    Catena: verifica CPU, prova breve della latenza, sei run GPU (una GPU per volta), latenza e punteggio
    (`slurm/f1_architetture_*.sbatch`). Durante i run il clone sul cluster non si aggiorna.
    - **Esito** (job 32162-32171, conformi, commit `5e977c3`, stessa H100; scheda §22.10;
      `rapporti/f1-architetture-run-32162-32171/` sul Mac): per la regola registrata la scelta è **F** (primario 59,50,
      unica ammessa). C è la finalista vicina: 59,08 nel primario ma 6,84 punti sotto F nelle pagine, oltre il margine
      di 5; è più veloce di 3,06 ms (71,16 contro 74,22) e prima nella sensibilità. PlotQA e UniMER restano a 0-2 su
      64 e 0-1 su 60. Checkpoint in `outputs/f1-architetture-2/run/<X>/checkpoint/passo-003605`. Davide decide fra F e
      un secondo seme di C e F.
  - **Norm dei rami dopo il 2×2 in C e F** (incarico di Davide del 2026-12-05, scheda §23). Nuovo default dei rami
    DeepStack (`VLConfig.aux_norm_order` "post-shuffle"):
    - raggruppamento 2×2, poi LayerNorm affine sui 4.608 canali con γ e β propri di ogni ramo, poi l'MLP;
    - principale con la LayerNorm per patch, reiniezione RMS in FP32;
    - un `vl_config.json` senza il campo vale "pre-shuffle", quindi i checkpoint storici si rileggono come prima;
    - trainer `limite-vl-f1/6` con `norma_rami` obbligatorio.

    Strumenti in `scripts/f1_architetture_3.py` e `scripts/f1_architetture_3_latenza.py`; confronti e regola in
    `src/limite_vl/f1_selezione_3.py`. Catena (`slurm/f1_architetture_3_*.sbatch`): preparazione CPU, verifica CPU,
    collaudo GPU, run C e F da 3.605 passi (seme 0, ricetta del §22.2), latenza, punteggio. Uscite in
    `outputs/f1-architetture-3/`. Durante la catena il clone sul cluster non si aggiorna.
    - **Esito** (job 32191-32195, 32223, 32224, conformi; latenza 32196 non conforme per un controllo rettificato nel
      §23.8; scheda §23.9; `rapporti/f1-architetture-3-run-32191-32197/` sul Mac): per la regola registrata fra le due
      nuove la scelta è **C3** (primario 60,06, unica ammessa). F3 è esclusa per la geometria (−6,89 punti, oltre 5).
      C3 è più veloce di 2,85 ms (71,41 contro 74,26). Rispetto ai riferimenti storici C3 − C2 +0,98 [−0,55; +2,53] e
      F3 − F2 −1,08 [−2,88; +0,75] punti di primario; coordinate 122 contro 123 e 79 contro 89 su 150. Checkpoint in
      `outputs/f1-architetture-3/run/<X>/checkpoint/passo-003605`. Un seme; Davide decide fra C3 e un secondo seme.
  - **Encoder SigLIP2 in BF16 sul checkpoint C3** (incarico di Davide del 2026-12-05, scheda §24): sola inferenza sullo
    sviluppo, FP32 contro BF16 col solo `vision_precision` diverso, stesso snapshot e stesso adapter (passo 3.605 del
    32194, in sola lettura). Le feature passano in float32 al confine fra encoder e proiettori
    (`modeling._encode_groups`); con l'encoder FP32 il percorso non cambia. Protocollo e lettura registrati prima delle
    uscite BF16 in `src/limite_vl/f1_encoder_bf16.py`; strumenti in `scripts/f1_encoder_bf16.py`; catena
    (`slurm/f1_encoder_bf16_*.sbatch`): verifica CPU, collaudo GPU, inferenza GPU, costi GPU (memoria in un processo per
    condizione, latenza del 32223), punteggio CPU. Uscite in `outputs/f1-encoder-bf16/`. La precisione mista dei
    proiettori è una prova successiva.
    - **Esito** (job 32236-32240, conformi, commit `e1e7416`, stessa H100 NVL `55e37d33…` per i tre job GPU; scheda
      §24.7; `rapporti/f1-encoder-bf16-32236-32240/` sul Mac): per la lettura registrata **BF16**. FP32 rigenera
      l'archivio del 32194 in 5.166/5.166 righe. TTFT 70,29 → 43,90 ms (−26,40), picco allocato 4,173 → 3,316 GiB
      (−0,857), allocati dopo il caricamento −0,771 GiB. Primario 60,06 → 60,33, +0,27 [−0,31; +0,84]; pagine +1,65
      [+0,57; +3,05] unico IC95 lontano dallo zero; grafici −0,93 [−2,69; +0,57]; coordinate 122 → 124 su 150;
      PlotQA 0/64 e UniMER 0/60 in entrambe. Batch 1, un checkpoint; decide Davide.
  - **Efficienza di C3 a parità di architettura, pesi e dati** (incarico di Davide del 2026-12-06, scheda §25):
    matrici fc1 e fc2 dei proiettori in bf16 in inferenza (`set_projector_precision`, solo inferenza, encoder BF16 in
    entrambe le condizioni), loss sulle sole posizioni supervisionate (`train_utils.supervised_chunked_ce`, collaudo
    dallo stato del passo 3.500 di C3 senza toccare il trainer), throughput delle valutazioni a batch 1, 2, 4 e 8 su
    un campione di 448 esempi. Protocollo in `src/limite_vl/f1_efficienza.py`, strumenti in `scripts/f1_efficienza.py`,
    catena `slurm/f1_efficienza_*.sbatch`, uscite in `outputs/f1-efficienza/`. Durante la catena il clone sul cluster
    non si aggiorna.
    - **Esito** (job 32241-32249, commit `1039e8d` e diagnosi su `418949a`, stessa H100 NVL `55e37d33…`; scheda §25.6;
      `rapporti/f1-efficienza-32241-32249/` sul Mac):
      - proiettori: **resta PF32**. PBF16 −0,13 [−0,48; +0,23] punti di primario; TTFT −0,37 ms, entro la
        variabilità di 0,93 ms; −0,057 GiB.
      - loss: collaudo 32245 **non conforme** (gradienti oltre 2 × il rumore al passo 3.501), diagnosi 32249 con
        l'ipotesi della testa non confermata. Il trainer resta su `chunked_ce`. Misurati −69,2 ms (−7,5%) e −15,65
        GiB di picco per passo.
      - batching: batch 1 resta il riferimento. Batch 2, 4 e 8 danno ×1,55, ×2,47 e ×4,00 esempi/s sul campione, con
        uscite uguali a batch 1 in 442, 437 e 440 su 448.
  - **Precisione mista e batch per i training di C3** (incarico di Davide del 2026-12-06, scheda §26): Davide ha scelto
    la precisione mista per i training successivi (SigLIP2 e Violetto congelati in BF16, prodotti di fc1 e fc2 dei
    proiettori in bf16 con `set_projector_matmul`, pesi, stati, norm, RMS e somma della reiniezione in FP32). Collaudo
    GPU breve in un'unica allocazione dallo stato del passo 3.500 di C3: RIF contro MISTA a batch 16 sui minibatch
    3.500-3.507 (dtype del percorso eseguito, confronto numerico, tempi di passi completi), poi B16, B32 fisico e B32 in
    due microbatch ordinati per lunghezza su 8 gruppi di 32 esempi reali (4 standard, 4 lunghi). Il trainer non cambia.
    Protocollo in `src/limite_vl/f1_precisione_mista.py`, strumenti in `scripts/f1_precisione_mista.py`, catena
    `slurm/f1_precisione_mista_*.sbatch`, uscite in `outputs/f1-precisione-mista/`.
    - **Esito** (job 32263-32264, commit `e0b4eaa`, H100 NVL `23fa2f27…`; scheda §26.4;
      `rapporti/f1-precisione-mista-32263-32264/` sul Mac), conformi (11/11 e 24/24):
      - precisione a batch 16: 902,6 → 341,0 ms per passo (×2,65), picco netto 39,24 → 38,41 GiB; dtype verificati
        nel percorso eseguito; gradienti finiti, aggiornamenti dei proiettori diversi del 7-17% (rumore 2-5%);
      - batch con MISTA: B16 44,60, B32 fisico 47,09 (78,77 GiB), B32 in due microbatch ordinati 50,67 esempi/s
        (+13,6%, 41,97 GiB), equivalente al fisico entro il rumore. Lettura registrata: batch effettivo 32 (B32A).
        Decide Davide.
  - **Coda di padding del collator su H100** (via libera di Davide del 2026-12-07, scheda §27): coda STORICA (posizioni
    da 0, maschere dense nel decoder) contro NUOVA (posizioni che proseguono, dal `50b1afa`) dallo stato del passo
    3.500 di C3, in RIF e MISTA. Protocollo in `src/limite_vl/f1_coda.py`, strumenti in `scripts/f1_coda.py`, catena
    `slurm/f1_coda_*.sbatch`, uscite in `outputs/f1-coda/`.
    - **Esito** (job 32324-32325, conformi, commit `4a5ab8a`, H100 NVL `23fa2f27…`; scheda §27.1;
      `rapporti/f1-coda-32324-32325/` sul Mac): NUOVA −1,76% di tempo per passo in RIF, −4,36% in MISTA, −1,67 GiB.
      Loss diversa fino a 3,65·10⁻² relativo, oltre la tolleranza di 10⁻³: per la lettura registrata coda STORICA in
      attesa di una diagnosi. La differenza viene dal kernel cuDNN con e senza maschera (con `EFFICIENT_ATTENTION`
      imposto le code coincidono bit per bit nella loss). Dal `50b1afa` il collator usa la NUOVA. Decide Davide.
- **Decisione di Davide del 2026-11-30.** Il primo esperimento confronta tre encoder preaddestrati con lo stesso Limite
  1B Violetto: SigLIP2 SO400M NaFlex (`google/siglip2-so400m-patch16-naflex`), Kanana-2 Medium e Kanana-2 Tiny
  (`kakaocorp/kanana-2-vision-encoder-medium`, `-tiny`). Nel primo confronto encoder e decoder sono congelati e ogni run
  parte con un proiettore nuovo. L'encoder da zero è rinviato, il ViT di Qwen è escluso e la tesi non prevede RL.
- **Pubblicazione.** L'obiettivo è pubblicare tesi, codice e pesi. Per i pesi derivati da Kanana valgono le condizioni
  della Kanana Open License (scheda §2.2).
- **Riferimento operativo:** [`docs/SCHEDA_PILOTA_1.md`](docs/SCHEDA_PILOTA_1.md), con protocollo, insiemi, correttore e
  stato dei job. La [pipeline](PIPELINE_ADDESTRAMENTO_LIMITE_VL.md) v1.5 resta il riferimento per il protocollo dei dati
  (gold, split, decontaminazione, audit) e come storia. Le sue parti sul ViT di Qwen, su F4 (RL) e sulle interpolazioni
  sono superate: lo ricorda il richiamo in testa al documento. La pipeline è un progetto, non una configurazione
  eseguibile, e non autorizza a lanciare job.
- **Stato.** Il job CPU 31876 ha verificato gli ingressi dei tre encoder. Il job GPU 31878 ha eseguito un solo passo
  tecnico per encoder, che non è un addestramento. Il job CPU 31880 ha preparato gli insiemi (600 coppie di
  addestramento, 150 di sviluppo e 300 riservate per compito, separate per geometria) e il correttore. Il job CPU 31895
  ha verificato il correttore corretto (risposta finale prima di `\boxed{}`, esclusioni e conflitti), la metrica dagli ID
  attesi e il percorso dei dati del trainer comune (`scripts/pilota1_addestramento.py`), e ha selezionato le coppie della
  revisione visiva delle intersezioni. Il primo confronto usa risoluzione nativa, encoder in FP32, Violetto in BF16 e una
  LayerNorm per patch senza parametri prima del 2×2 (scheda §8). Davide ha letto correttamente le 10 coppie della
  revisione cieca: le coppie segnalate restano nel punteggio primario e si riportano a parte. I job CPU 31900-31906
  hanno verificato le correzioni del correttore e la ripresa con registri allineati. Il collaudo GPU breve dei tre
  encoder (job 31905 e 31907) ha verificato il percorso tecnico e misurato memoria e tempi. Con la configurazione
  comune e il protocollo registrati prima dei run (scheda §8, `bef56cb`) i tre addestramenti comparativi sono conclusi
  (job 31912-31914) e valutati sullo sviluppo (job 31915, scheda §10).
  - **SigLIP2:** media delle coppie 35,1%, contro 26,9% di Medium e 24,0% di Tiny. Batte Tiny oltre il margine di 5
    punti; Medium è dominato.
  - **Per compito:** l'immagine migliora intersezioni e quadranti, non le coordinate (0–1 coppie su 150 per tutti).
  - Il riservato resta chiuso.
- **Si riusa:** il generatore sintetico v4 (`synth.py`), i verificatori geometrici (`synth_check.py`, `pilota1.py`), la
  preparazione dei batch (`processing.py`, `collator.py`), i checkpoint di Violetto (`b1f3d572`) e di SigLIP2
  (`cc24074f`) e la struttura del proiettore 2×2 + MLP. I pesi dei precedenti adapter F1/F2 restano fuori dal pilota.
- **Account e modo di lavoro.** Dal 2026-11-29 il progetto vive in `/home/lebone/vision_limite`, account `lebone`; la
  radice storica `/home/prignano/vision_limite` resta nei dati di provenienza. Il codice si sviluppa sul Mac, nel clone
  `repo/` sotto la cartella di avvio, che ha il suo `CLAUDE.md`. I comandi sul cluster passano dal master SSH di Davide
  (`CLAUDE.local.md`), e le regole del frontend qui sotto valgono per quei comandi.
- **Storia delle decisioni:**
  - 2026-10-12: progetto solo di ricerca;
  - 2026-10-30: pipeline v1.5, con confronto SigLIP2 / ViT di Qwen e fasi F0-F4 compreso l'RL;
  - 2026-11-28: indirizzo della tesi con encoder da zero (branch `claude/pilota-1`, `e512796`) e prima scheda (`9888c9e`);
  - 2026-11-30: tre encoder preaddestrati, Qwen escluso, niente RL, pubblicazione di tesi, codice e pesi;
  - 2026-12-01: SigLIP2 SO400M NaFlex encoder di Limite-VL.

**Perimetro della prima versione** (v1.5, decisione dell'utente del 2026-10-30; la tesi parte dal pilota sui sintetici
propri della scheda).
- **Comprende:** matematica/STEM, geometria e formule stampate; grafici, tabelle, OCR e documenti a pagina singola;
  visione generale di supporto; pochi compiti con più immagini, legati alla matematica e al confronto visivo;
  l'inglese.
- **Rimanda:** documenti a più pagine e ragionamento fra pagine; training dedicato al manoscritto (MathWriting);
  video.
- **Manoscritto:** non è un requisito di F0, una quota del mix né un criterio di avanzamento. Gli esempi manoscritti
  incidentali restano, senza classificazioni costose per toglierli.
- **Raccolte documentali miste:** solo esempi autonomi a pagina singola, senza troncare domande che richiedono altre
  pagine.

- Stato reale del codice e prossimi interventi: [`docs/F0_IMPLEMENTATION_PLAN.md`](docs/F0_IMPLEMENTATION_PLAN.md).
- Migrazione, artefatti e percorsi non toccati: [`docs/MIGRATION_REPORT.md`](docs/MIGRATION_REPORT.md),
  [`docs/ARTIFACT_INVENTORY.tsv`](docs/ARTIFACT_INVENTORY.tsv), [`docs/REPOSITORY_INDEX.tsv`](docs/REPOSITORY_INDEX.tsv).
- Rilievi delle revisioni indipendenti: [`docs/REVIEW_ACTIONS.md`](docs/REVIEW_ACTIONS.md). I rapporti in `docs/reviews/`
  restano immutati.
- Pannello di valutazione e decontaminazione (D6, da approvare nei dettagli):
  [`docs/PANNELLO_VALUTAZIONE.md`](docs/PANNELLO_VALUTAZIONE.md). Download `p10-pannello` eseguiti e verificati (job
  30463); ruoli fissati in `pannello-v3` (job 30469). Le righe `p9-pannello` (più pagine) sono rimandate e commentate.
- Campione candidato di F0, lacune del training e prossimo lotto:
  [`docs/F0_CAMPIONE_CANDIDATO.md`](docs/F0_CAMPIONE_CANDIDATO.md).

La strategia precedente (F1, F1b, F1c, ponte teacher di F2, gate f2-cert, replay generato da Violetto) è in
`archive/pipeline-precedente/`, con la copia integrale delle vecchie istruzioni. Non si riprendono i run storici, non
si rilanciano i loro launcher e non si usano i vecchi esiti come gold o come prova che una scelta sia validata.

Il progetto era **solo di ricerca** (decisione dell'utente, 2026-10-12): la licenza di un dataset non era un
motivo per escluderlo (es. MAVIS-Geometry senza licenza dichiarata, `images.zip` di LLaVA-Pretrain "per la
ricerca"). Si citano sempre le fonti, i dati non si ridistribuiscono e si rispettano le richieste di
rimozione. **Superato dal 2026-11-28/30:** Davide intende pubblicare tesi, codice e pesi. Per ogni dato che entra nei
pesi pubblicati va quindi verificata la licenza per l'uso previsto. Il primo pilota usa solo sintetici propri, senza
diritti di terzi su immagini e risposte.

## Dove si lavora

| Luogo | Cosa si fa |
| --- | --- |
| Mac di Davide (Claude Code, dal 2026-11-29) | Sviluppo nel clone `repo/`, test in un ambiente temporaneo con le versioni del lock, rapporti leggeri in `../rapporti/`; i commit arrivano al cluster con bundle incrementali (`../consegne/bundle-*`); `uv lock` se il frontend lo ferma |
| Frontend `lagrangectl` (comandi via il master SSH) | Git, `sbatch`/`squeue`/`sacct`/`scancel` sui propri job, lettura di log, download e lock con gli script del kit. Nessun altro programma, nemmeno di sola libreria standard |
| Job SLURM su `lagrange0` | Tutto il calcolo: test, import di torch, tokenizzazione, hash, estrazione, shard, training, valutazione |

Il pacchetto del portatile contiene documenti, non codice da sovrapporre in blocco alla cartella del cluster.

## All'inizio di ogni sessione

1. Leggere **tutto** `LAGRANGE.md` (guida del cluster, incluso il chiarimento sui download
   del 2026-10-06), poi questo file, poi le sezioni della pipeline e di `docs/F0_IMPLEMENTATION_PLAN.md` che
   riguardano il lavoro richiesto.
2. `hostname; whoami; pwd; echo "${SLURM_JOB_ID:-nessun job}"`. I comandi sul cluster girano
   sul frontend `lagrangectl` come `lebone` (via il master SSH dal Mac): se l'host o l'utente sono altri, fermarsi
   e chiedere. Controllare anche branch, commit e modifiche non committate sul Mac e sul cluster.
3. `squeue -u "$USER"` e `tail -n 20 runs/ledger.tsv`: sapere cosa è già in corso prima
   di lanciare qualsiasi cosa. Mai duplicare un job dopo una disconnessione.
4. `source config/paths.env`.

## Regole che non si negoziano

- Il frontend ha 3.8 GiB di RAM condivisi da tutti. Lì si fanno solo:
  - editing e git;
  - `sbatch`/`squeue`/`sacct`/`scancel` sui propri job;
  - lettura di log e di piccoli file con `tail`, `grep`, `ls`, `stat`, `df`;
  - i passi del kit per download e lock, che sui nodi offline non si possono fare: `fetch.sh`, `fetch_manifest.sh`,
    `build_manifests.sh` (con `hf_manifest.py`), `uvlock_manifest.py`, `link_hf_snapshot.py`, `setup_env.sh lock`.
- **Ogni altro programma va in un job CPU** (decisione dell'utente del 2026-10-29), anche uno script di sola libreria
  standard piccolo e veloce: verifiche e calcoli di controllo, `compile()` dei sorgenti, generatori di figure, indici
  o inventari. Gli script stanno nel repository, non in `/tmp`, che i nodi di calcolo non vedono, e si lanciano con un
  launcher in `slurm/`.
- **Mai sul frontend:** `import torch`, test, tokenizzazione, parsing di Parquet/JSON grandi,
  hash completi, estrazione di archivi, installazioni, compilazioni, caricamento di pesi.
  Tutto questo va in un job SLURM, anche "solo per provare".
- I job di calcolo sono offline. Niente proxy, tunnel, download nei job. Un file mancante
  fa fallire il job con un messaggio chiaro: non si sostituisce e non si scarica al volo.
- Download solo con `scripts/fetch.sh` / `scripts/fetch_manifest.sh` (uno alla volta,
  10 MiB/s, soglie di memoria della guida già codificate); l'unico altro comando di rete
  ammesso è `uv lock` tramite `scripts/setup_env.sh lock`, che lo esegue sotto
  `scripts/guarded_run.sh`. Non lanciare `curl`, `wget`, `pip download`, `uv sync`,
  `huggingface-cli` o `hf_transfer` direttamente. Non abbassare le soglie e non riavviare
  in loop dopo uno stop per memoria: riferire all'utente.
- Destinazioni solo dentro `/home/lebone/vision_limite`, nei percorsi di `config/paths.env`; mai
  `/dev/shm`, mai la root del frontend, mai file grandi dentro il repository.
- QoS `castelnuovo_qos`: in totale 1 GPU, 12 CPU, 150 GB di RAM fra tutti i job attivi (la stessa QoS e l'account
  `castelnuovo` anche per `lebone`: job 31876-31880).
  Non usare altre QoS o account, non toccare `CUDA_VISIBLE_DEVICES`, non usare
  `LD_LIBRARY_PATH` per forzare librerie CUDA.
- **Una sola cartella.** Tutto il progetto vive in `/home/lebone/vision_limite` (la radice del progetto
  sul cluster) e usa solo ciò che sta lì dentro: niente interpreti, venv, codice, cache o
  dati di altri progetti o di altre cartelle della home, nemmeno
  in sola lettura. Fa eccezione la cartella di recupero `/home/lebone/limite-vl-recupero` (kit, bundle Git, copie
  conservate). Quello che serve si scarica con gli script del kit o si scrive nel repository.
- Non cancellare file che non ha creato questo progetto. Niente `du`/`find`/`rg` ricorsivi
  su tutta `/home`. Dataset, checkpoint e ambienti del progetto non si cancellano senza una proposta
  (motivo, dimensione, dipendenze, recuperabilità) approvata dall'utente.
- Nessun segreto in comandi, log o repository. Il token Hugging Face sta in
  `$HF_TOKEN_FILE` (permessi 600) e viene letto dagli script; non stamparlo mai.

## Percorsi

Tutto sotto `/home/lebone/vision_limite`, definito in `config/paths.env`. La radice è il
repository git; le cartelle pesanti sono sottocartelle escluse da `.gitignore`:

| Cartella | Contenuto | In git |
| --- | --- | --- |
| `./` (CLAUDE.md, pipeline, config, scripts, slurm, src, tests, env, downloads, docs, runs/ledger.tsv) | codice, configurazione e documenti correnti | sì |
| `archive/pipeline-precedente/` | ricette, launcher e istruzioni della strategia precedente (`MOVES.tsv`) | sì |
| `data/` | dataset, shard, manifest delle ammissioni (`data/manifests/`), liste di decontaminazione, log e stato dei download, specifiche degli snapshot | no |
| `hf/` | cache Hugging Face con le revisioni fissate | no |
| `wheels/`, `tools/` | wheel scaricate, binario di uv | no |
| `venvs/` | `build-<jobid>` e i link `current`, `evals-current` ai build adottati | no |
| `cache/` | cache di uv, Triton, Inductor, vLLM | no |
| `outputs/` | log dei job, checkpoint, manifest dei run, report | no |
| `secrets/` | token Hugging Face (cartella 700, file 600) | no |
| `third_party/<repo>/` | repository esterni clonati, commit annotato nel README | no |

L'inventario degli artefatti fuori da git (stato, dipendenze, dimensioni, azione proposta) è
`docs/ARTIFACT_INVENTORY.tsv`. Mai `git add -A` senza controllare `git status`: nulla delle cartelle escluse deve
entrare in git. Le cartelle dei log devono esistere **prima** di `sbatch` (`mkdir -p outputs/logs`).

## Download

Catalogo: `downloads/sources.tsv` (identità, revisioni, filtri; letto da `build_manifests.sh`) e
`downloads/catalog_status.tsv` (disponibilità locale, verifica degli hash, ruolo nella pipeline, ammissione).
Scaricato non vuol dire ammesso: ogni sorgente resta candidata fino ai controlli di F0 (pipeline §4). Nuovi
trasferimenti solo su richiesta esplicita dell'utente.

1. Controllare lo spazio: `df -hT /home; df -i /home`. Nessuna quota personale per l'account
   storico (confermato dall'utente il 2026-10-07; per `lebone` la quota resta da accertare), ma /home è condiviso: avvisare l'utente prima che il progetto
   superi 1 TB in totale o se lo spazio libero su /home scende sotto 2 TB.
2. Generare i manifest con `downloads/build_manifests.sh <gruppo>` (righe di
   `downloads/sources.tsv`; quelle con VERIFICARE vanno prima corrette controllando la
   pagina del repository Hugging Face). Per le wheel: `scripts/uvlock_manifest.py`.
3. Avviare: `nohup setsid scripts/fetch_manifest.sh downloads/manifests/<gruppo>.tsv >
   /home/lebone/vision_limite/data/logs/fetch-<data>.log 2>&1 &` (creare prima la cartella).
   Un solo `fetch_manifest.sh` alla volta. Stop gentile: `touch /home/lebone/vision_limite/data/.fetch.stop`.
   Gli script del kit hanno ancora come default la radice storica: dopo `source config/paths.env` esportare
   `FETCH_STATE_DIR=$DATA_ROOT FETCH_ALLOWED_ROOT=$PROJECT_ROOT/` (come nei gruppi `pilota1-encoder` del 2026-11-30) e
   passare a `link_hf_snapshot.py` le sole specifiche nuove: quelle storiche puntano a `/home/prignano`.
4. A download finito: `scripts/link_hf_snapshot.py` (crea gli snapshot nella cache HF) e
   `sbatch --parsable slurm/verify_hashes.sbatch downloads/manifests/<gruppo>.tsv`.
5. Gli archivi (es. `images.zip` di LLaVA-Pretrain) si estraggono e si convertono in shard
   da circa 1 GB in un job CPU. Mai milioni di file piccoli su GlusterFS.

## Backup e ripristino (incarico del 2026-11-12)

Nel ramo tesi, la procedura originale si consulta con `git show 081d761:docs/BACKUP_RIPRISTINO.md`. Anche gli elenchi di `docs/backup/` e gli strumenti di ripristino si trovano a quella revisione.
- **Destinazione.** Generazione `g1-20261112`, backup **selezionato** nel Drive istituzionale, cartella privata
  `LimiteVL-backup/`. È il nucleo: 43 volumi, 138 GiB, più il codice salvato per ultimo (decisione dell'utente del
  2026-11-13). Il resto è documentato per il recupero in `docs/backup/`.
- **Supplemento.** `s1-20261113` (stessa cartella privata, prefisso `s1-`, dipende da g1): codice e storia Git al
  commit `78bc704`, esiti MAVIS-C9, `UniMER-Test.zip`; 2 volumi, 0,19 GiB, completo (job 31112). Rispetto a g1 è
  cambiato solo il codice, e non ci sono file rimossi. Il ripristino base più supplemento, riscaricato da Drive, è
  conforme (job 31117, `slurm/backup_composizione.sbatch`). Il percorso incrementale (`piano --precedente`) è
  rifiutato: un aggiornamento è un supplemento autonomo con `--dipende-da`, ripristinato dopo la base (procedura
  §§9-10).
- **Completezza.** Esito e codice d'uscita; un file atteso non archiviato, un inventario con errori, un marcatore di
  un altro piano o un file non volatile cambiato dopo l'inventario la bloccano (riesame di g1 superato, job 31107).
- **Caricamento in background.** `GUARD_CGROUP=off`: l'account non ha il "linger" e alla disconnessione systemd
  chiude il suo ambito.
- **Client.** rclone v1.76.0 in `tools/rclone/`, verificato col job 30939. Remote `lvl-ist`, ambito `drive.file`,
  client OAuth proprio dell'utente: quello condiviso di rclone dava 403 ed è in ritiro.
- **Deroga sul frontend.** Rclone solo tramite `scripts/backup_rclone.sh` (sotto `guarded_run.sh`) e solo per
  configurare il client, caricare volumi già pronti e fare piccole prove di recupero. Inventari, archivi, hash ed
  estrazioni vanno nei job `slurm/backup_*.sbatch`.
- **Stop per memoria.** Regola A dell'utente: dopo uno stop per MemAvailable si riparte solo con 10 minuti di fila
  sopra 1 GiB, al più 20 stop in tutto (5 all'inizio, 20 dal 2026-11-13; numero in
  `trasferimento/stato/g1-20261112/max-stop-memoria`). Lo stop per RSS è definitivo. Le soglie non cambiano.
- **`trasferimento/`.** Staging, stato, inventari, piani e log: escluso da git e dal backup. In `trasferimento/rclone/`
  stanno token e segreto del client (permessi 600): non mostrarli e mai rclone con `--log-level DEBUG`, che li stampa.

## Ambiente (venv in vision_limite/venvs, senza carico sul frontend)

Ambiente adottato nell'account `lebone`: `venvs/current` → `build-31843` (job 31843, freeze uguale a `build-29382`
dell'account storico salvo la radice: Python 3.12, torch 2.11.0+cu129, transformers 5.6.2, vLLM 0.26.0+cu129, plugin
Limite). Il client del valutatore era in `venvs/evals-current` → `evals-build-29390` nell'account storico. Lock e
pyproject in `env/` e `env-evals/` sono artefatti riproducibili. Kanana-2 tiny e medium funzionano con transformers
5.6.2 dell'ambiente adottato, codice dallo snapshot verificato (`kanana_code`, jobs 31876 e 31878): per il pilota non
serve un nuovo build. Un encoder diverso richiederebbe la verifica prima del confronto, con un nuovo build e l'ok
dell'utente, senza toccare quello adottato.

Tutto passa da `scripts/setup_env.sh`, una fase per comando; `status` dice sempre il prossimo passo.

1. `slurm/f0_gpu_probe.sbatch` → driver ≥ 580: copiare `env/pyproject.cu13.template.toml` in
   `env/pyproject.toml` (e il `uv.lock` ufficiale in `env/uv.lock`); driver 570: partire da
   `env/pyproject.cu12.template.toml` verificando l'URL di vLLM. Chiedere conferma all'utente.
   Su Lagrange (driver 570.211.01) vale il caso B: `env/pyproject.toml` prende torch,
   torchvision e torchaudio dall'indice cu129. Le build PyPI di torchvision e torchaudio sono
   per il torch cu130 e con torch cu129 non caricano le estensioni (job 29375).
2. `scripts/setup_env.sh uv` — scarica il binario di uv con `fetch.sh` e invia
   `slurm/extract_tools.sbatch` (verifica SHA-256 ed estrazione in allocazione).
3. `scripts/setup_env.sh lock` — `uv lock --no-build` sotto `scripts/guarded_run.sh`: un download
   alla volta, nessuna build, stop se la RSS supera 128 MiB o MemAvailable scende sotto 768 MiB.
   Misurato su un grafo con vLLM e transformers (226 pacchetti): circa 45 MB scaricati, RSS
   massima 116-127 MiB, quindi vicino alla soglia. Se viene fermato (codici 20/21) **non
   riprovare in loop**: chiedere all'utente di generare `env/uv.lock` sul portatile
   (`cd env && uv lock --no-build`), fare pull e poi `SKIP_RESOLVE=1 scripts/setup_env.sh lock`.
4. `scripts/setup_env.sh wheels` — download delle wheel in background (circa 4 GB con torch, ~7 minuti
   a 10 MiB/s), sopravvive alla disconnessione. Controllare con `status`.
5. `scripts/setup_env.sh install` — invia `slurm/env_install.sbatch`: venv offline in
   `/home/lebone/vision_limite/venvs/build-<jobid>`, hash verificati, plugin Limite compilato offline.
6. Leggere il log del job; con l'ok dell'utente `ln -sfn build-<jobid> venvs/current`.
7. Primo test GPU dell'ambiente: `slurm/f0_checks.sbatch`.

Mai `pip install`, `uv sync`, `uv pip install` o creazione di venv sul frontend.

## SLURM

Risorse di partenza (stimare sempre il carico reale; il totale non deve superare la QoS):

| Tipo di job | GPU | CPU | RAM | Tempo |
| --- | --- | --- | --- | --- |
| Sonda / smoke | 1 | 2 | 12G | 00:15:00 |
| Verifiche F0 | 1 | 8 | 64G | 01:30:00 |
| Generazione con vLLM | 1 | 8 | 96G | ≤ 12:00:00, a shard con ripresa |
| Training (piloti e fasi) | 1 | 8 | 120G | ≤ 24:00:00, con ripresa dal checkpoint |
| CPU: test, hash, estrazione, shard, render | 0 | 2-4 | 4-24G | ≤ 12:00:00 |

Le CPU di Slurm su lagrange0 sono thread, non core: `--cpus-per-task=4` dà due coppie di thread
sorelli, cioè 2 core fisici (job 29418, CPU 0, 1, 48, 49). `srun` le vede tutte anche senza
`--cpus-per-task`. Per i pool di processi (shard, DataLoader) contare i core fisici, non le CPU.
Nei job non scrivere un file per campione: il job 29414 ha creato 168 mila file in pochi minuti e la
cancellazione su GlusterFS ha richiesto più di un'ora.

Procedura per ogni job:

1. Script in `slurm/`, con percorsi letterali nelle direttive `#SBATCH` e il prologo
   (`source slurm/prologue.sh; lagrange_prologue gpu|cpu`). I launcher in `archive/` non si usano.
2. Un solo invio: `jobid=$(sbatch --parsable slurm/<script>.sbatch [argomenti])`, poi
   annotare subito in `runs/ledger.tsv`: data, job ID, nome, `submitted`, scopo e config.
3. Controllo: `squeue -j $jobid -o '%.18i %.8T %.10M %R'`, `tail -n 50` sul log in
   `/home/lebone/vision_limite/outputs/logs/`, a fine job `sacct -j $jobid --format=JobID,State,ExitCode,Elapsed,AllocTRES,MaxRSS -P`.
4. Pending per `QOSMaxGRESPerUser` = un altro nostro job usa la GPU: aspettare, non aggirare.
5. Job lunghi: salvare checkpoint e posizione nel dataset almeno ogni ora; il job
   successivo riparte dall'ultimo checkpoint (`--dependency=afterany:<jobid>` per concatenarli).
6. Ogni run scrive un manifest (config effettiva, commit git, eventuale diff, dati con hash,
   seed, job ID) in `/home/lebone/vision_limite/outputs/<run>/manifest.json`.

## Fasi e decisioni

**Sequenza attuale (2026-11-30):**
1. F0: dati e protocollo del pilota.
2. Primo pilota: tre encoder congelati con Violetto congelato e un proiettore nuovo per run (scheda §8).
3. Conferma su grafici prodotti indipendentemente, prima di scegliere l'encoder per tutto Limite-VL (scheda §1).
4. Fasi successive di adattamento e supervisione matematica, da fissare con Davide.
5. Valutazione finale.

La tesi non prevede RL: F4, F4-M e F3-M della pipeline v1.5 sono fuori. La sequenza storica della v1.5 era F0 dati,
protocollo e piloti → F1 allineamento → F2 adattamento congiunto con ViT addestrabile → F3 specializzazione → F3-M →
F4 RL verificabile → F4-M → valutazione finale. Gli insiemi del primo pilota sono pronti (job 31880); i suoi
addestramenti richiedono l'ok di Davide e le decisioni elencate nella scheda.

- Claude Code **non passa alla fase successiva da solo** e non avvia senza ok esplicito dell'utente: training,
  piloti GPU, generazioni teacher, audit con agenti, download, scansioni pesanti. Stesso per: adottare un
  ambiente, superare 1 TB di spazio totale, lanciare job più lunghi di 24 ore, cambiare dati, architettura o
  iperparametri approvati. A fine fase riporta le misure per capacità (pipeline §15) e aspetta.
- **Decisioni aperte**, da chiudere col protocollo della pipeline (§§3.3-3.5, 6.2-6.5, 16, 18) e non adottate per
  default (il checkpoint Qwen da cui estrarre il ViT non è più una decisione: Qwen è escluso dal 2026-11-30; quelle del
  pilota sono nella scheda §§8-10): budget in ore GPU o euro; contratto di risposta diretta/ragionata;
  layer del ViT, proiettore e fusione; DeepStack; rami visivi verso MUDD e value embeddings; precisione; risoluzione e
  token per immagine; mix, volumi e durate; metriche primarie, margini e soglie; budget degli audit per sorgente.
- La baseline implementata (SigLIP2 so400m NaFlex, ultimo hidden state, pixel shuffle 2x2 e MLP 4608 → 2560 → 1280,
  feature visive negli embedding prima della norm iniziale, value embeddings azzerati sulle posizioni immagine) è il
  riferimento dei confronti, non una scelta approvata.
- Controlli dei dati (pipeline §5): prima ciò che è vero per costruzione e i controlli del codice sul 100%, agenti solo
  su campioni e casi selezionati. Ogni audit con agenti ha budget di chiamate e token dichiarato e approvato prima; il
  consumo va nel ledger a ogni giro; al tetto ci si ferma e si riferisce. Il consenso fra agenti non è verità. Gli
  audit precedenti non contano come audit (decisione del 2026-10-26): orientano i controlli nuovi, non giustificano
  decisioni.
- Stime campionarie solo con `src/limite_vl/estimate.py` (C8, S4 §9; nucleo tecnico adottato dall'utente il
  2026-11-05). Un'affermazione per strato; l'unità estratta deve essere quella della quantità; gli esiti non approvati
  (incerti, mancanti, approvazioni non indipendenti) contano come errori; nessuna certificazione. La corrispondenza fra
  gli esiti di una revisione e quelli di C8 si fissa con l'utente prima di guardarli.
- Le soglie numeriche e le ricette della strategia precedente (≤ 1% sulle risposte e ≤ 2% sui fatti della regola del
  2026-10-19, 300M token di F1-clean, picchi NorMuon al 15%) non valgono più (confermato dall'utente il 2026-10-28):
  soglie, volumi e iperparametri si fissano prima dei piloti, con l'utente.

## Fatti verificati sul codice di Limite (`modeling_limite.py` @ b1f3d572)

Evidenza tecnica sul checkpoint fissato e sulla baseline. Non decide l'architettura; dove la pipeline chiede una
nuova verifica (precisione, controlli di §3.2) i vecchi job orientano ma non bastano.

- `LimiteModel.forward` rifiuta `inputs_embeds` (ValueError): servono `input_ids` perché i
  value embeddings sono un secondo lookup per token. Il modello VL
  (`src/limite_vl/modeling.py`, scelta confermata dall'utente il 2026-10-09) non copia il ciclo
  dei layer. Usa due forward hook sul `LimiteForCausalLM` originale:
  - su `embed_tokens`: le posizioni `<|image_pad|>` ricevono l'output del proiettore prima della
    `rms_norm` iniziale; `<|vision_start|>` e `<|vision_end|>` ricevono le righe addestrabili
    `vision_token_embeds`;
  - su `value_embeds`: il contributo sulle posizioni `<|image_pad|>` viene azzerato
    (`VLConfig.image_value_embeds = "zero"`; `"token"` usa il vettore comune di `<|image_pad|>`).
  Ciclo dei layer, MUDD, cache e `generate()` restano quelli originali. Su solo testo gli
  hidden state sono identici bit per bit a Violetto, in train e in eval (job 29400).
- Lo stato iniziale `rms_norm(embed_tokens(input_ids))` è anche il tap x(0) del MUDD: per questo
  le feature visive entrano prima della norm.
- Nessun supporto al gradient checkpointing (`gradient_checkpointing_enable` dà ValueError):
  wrapper per layer con `torch.utils.checkpoint` (non rientrante), validato da
  `scripts/f0_checks.py` (job 29378: stessa loss, gradienti con diff. relativa 8·10⁻⁸).
- La loss ufficiale materializza tutti i logit in fp32: usare la loss a blocchi con
  `model._softcapped_logits` (vedi `chunked_ce` in `scripts/f0_checks.py`; job 29378:
  identica alla loss ufficiale).
- `forward` va chiamato con `use_cache=False` esplicito: senza, legge `config.use_cache`, che
  la config di Limite non definisce, e con transformers 5.6.2 dà AttributeError (job 29377).
  La generazione lo passa da sé.
- Token visivi già nel vocabolario: `<|vision_start|>` 151652, `<|image_pad|>` 151655,
  `<|vision_end|>` 151653.
- Il codice del modello si importa dalla copia in `third_party/limite-modeling/`, creata da
  `scripts/vendor_limite_modeling.py` e caricata da `limite_vl.limite_code.load()` solo se gli
  SHA-256 coincidono. Niente `trust_remote_code` nel training. Il tokenizer si carica come
  `Qwen2Tokenizer`: `AutoTokenizer` legge l'`auto_map` della config e chiede se eseguire codice
  remoto.
- In eval il MUDD usa costanti bf16 (`_inference_dense1` ecc.): con il decoder in fp32 i confronti
  numerici vanno fatti in modalità train. Limite non ha dropout.
- Contesto dello snapshot: 131.072 posizioni nominali, 48 layer (12 globali, 36 locali con finestra 1024). Il
  processor impone a parte un tetto software di 768 token per immagine (`processing.MAX_IMAGE_TOKENS`): sono tre
  vincoli distinti (pipeline §3.4).
- Packing: con `position_ids` che ripartono a ogni esempio e `attention_mask=None`, transformers
  costruisce la maschera a blocchi. Job 29402, in fp32: loss per token di due esempi
  impacchettati uguali a quelle degli esempi da soli entro 2.5·10⁻⁵; senza reset delle
  posizioni la differenza è 0.85. Le pagine di uno stesso esempio non vanno separate così (pipeline §3.4).
- Attenzione nel training: usare `flex_attention`, impostata a runtime con
  `config._attn_implementation`.
  - Con sdpa, finestra locale e packing diventano maschere dense.
  - Job 29402: in fp32 flex coincide con sdpa entro 4.7·10⁻⁵.
  - Riga da 32k, decoder addestrabile, gradient checkpointing: 15.4 mila token/s con flex
    contro 4.6 mila con sdpa.
  - Righe da 4k: nessun guadagno (12.9 mila contro 12.6 mila).
- `flash-attn` non è nell'ambiente; la copia dentro vLLM ha solo il forward.
- flex_attention e dynamo: transformers compila `create_block_mask` e dynamo ricompila per ogni tipo di
  maschera (righe impacchettate, layer globali e a finestra, prefill e decodifica). Con il limite di default
  (8) la validazione a tre sorgenti lo supera e le maschere tornano in eager: 2 mila token/s invece di
  16 mila (job 29441). `train_utils.allow_flex_recompiles()` lo alza a 64; se nel log compare
  `recompile_limit`, il run va fermato.
- Encoder SigLIP2 so400m: in bf16 si allontana molto da fp32 (job 29446: differenza relativa media 26%
  sull'ultimo hidden state, coseno 0.96; 13% dopo il proiettore di f1-mid) e l'output cambia del 5-13% con
  la composizione del batch (job 29445). In fp32 non dipende dal padding (1e-5). TF32: 1.9% (0.7% dopo il
  proiettore) a circa 4 volte il costo di bf16 sull'encoder. Default del codice `VLConfig.vision_precision = "tf32"`;
  misure con encoder congelato: con il ViT addestrabile la precisione va riverificata. Sul checkpoint C3, a batch 1
  e con le feature convertite in float32 prima dei proiettori, l'encoder bf16 non cambia la qualità sullo sviluppo
  in modo distinguibile e toglie 26 ms di TTFT (scheda §24.7); con `sdpa` PyTorch passa dal kernel CUTLASS fp32 a
  quello flash di cuDNN.
- SigLIP2 NaFlex è addestrato con sequenze fino a 1024 patch (articolo di SigLIP 2); la baseline usa fino a 2304
  patch per i diagrammi (`processing.DIAGRAM_MAX_PATCHES`). Risoluzione e token per immagine sono decisioni aperte.
- `encode_images` passa le immagini nell'encoder a gruppi di lunghezza simile (al più 32768 patch con il
  padding): con formule, foto e diagrammi nello stesso micro-batch il padding fino a 2304 patch sarebbe
  quasi tutto il lavoro. In fp32 coincide con il gruppo unico entro 7.6·10⁻⁷ (job 29447). Con il ViT non
  congelato il ramo autograd è già presente (niente `no_grad`).
- Gradient checkpointing sul modello VL (job 29402): in fp32 i gradienti del proiettore
  differiscono di 4·10⁻⁷. In bf16 la differenza (circa 1%) è uguale a quella fra due backward
  identici senza checkpointing, cioè è il non determinismo dei kernel.
- Testa di Violetto in modo `oracle_exact`: logit e gradiente degli stati sono prodotti bf16 sulle 151.680 righe del
  vocabolario, e il kernel dipende dal numero di righe. Applicarla alle sole posizioni supervisionate cambia gli
  arrotondamenti del gradiente degli stati (25-27% degli elementi, per lo più 1 ulp). Anche con la testa in float32
  resta 4·10⁻⁴; nel decoder bf16 queste differenze arrivano all'1% circa sui gradienti dell'adapter (scheda §25.5-25.6).

## Formato delle risposte di Violetto

Fatti osservati sul checkpoint; il processor oggi li segue. Il contratto di risposta della nuova pipeline (risposta
diretta o ragionata, template, label, stop, prefill) va versionato prima del primo aggiornamento del decoder
(pipeline §3.3): il template dello snapshot impone sempre ragionamento passo passo e `\boxed{}` e rifiuta system
prompt diversi.

- Violetto chiude la risposta con `<|endoftext|>` (151643) subito dopo il testo, senza
  `<|im_end|>` (generazione greedy, job 29400). Il chat template invece scrive
  `<|im_end|>\n` dopo ogni turno dell'assistente.
- Il ragionamento è `<think>...</think>` senza a capo, seguito dalla risposta (soluzioni del
  valutatore, job 29393). Il template, con `reasoning_content`, scriverebbe
  `<think>\n...\n</think>\n\n`.
- `LimiteVLProcessor` segue il formato generato, non il template:
  - ultimo turno: contenuto + `<|endoftext|>`, con label;
  - turni intermedi: label solo sul contenuto; `<|im_end|>\n` resta nell'input senza label;
  - immagini sempre prima del testo nel messaggio utente (niente interleaving).
- `<think>` (151665) e `</think>` (151666) sono token aggiunti non speciali. Il processor li
  ammette solo nei testi dell'assistente e nel prefill.
- Il prefill `<think></think>` senza label delle didascalie (`F1_PREFILL`, opzione B del 2026-10-09) è uno strumento
  della F1 precedente. La pipeline lo ammette come strumento dichiarato di F1, ma la modalità d'uso finale si valuta
  senza prefill nascosti.
- Sonda D3 (job 30910, `scripts/contract_probe.py`, `docs/contratto/sonda-1.md`; S3 §2). Sono proprietà meccaniche, non
  il comportamento del modello:
  - **Intestazioni.** Il template dello snapshot rifiuta anche il system VL `You are a helpful assistant.`.
    L'intestazione canonica è di 27 token, quella VL di 12, e il system VL non è un prefisso in token del canonico.
  - **Template della sonda.** È lo snapshot più un system iniziale canonico o VL: senza system, o col system canonico,
    rende testo e token identici allo snapshot e alla resa del valutatore ufficiale.
  - **Processor operativo.** Accetta tag duplicati o malformati: prefill più tag nel contenuto, `reasoning_content` più
    `<think>`, `</think>` senza `<think>`, due blocchi. Le regole vanno messe nel contratto (C3).
  - **Proposta, non approvata.** B, cioè `<think></think>` con label nelle dirette, da F2; gli stessi token col prefill
    dichiarato in F1; baseline canonica separata. D3 resta aperta: nessun contratto è attivato.

## Fatti sui dati locali

Struttura e provenienza, non qualità: nessuna sorgente è ammessa o gold. Stato per sorgente in
`downloads/catalog_status.tsv` e `docs/ARTIFACT_INVENTORY.tsv`.

- LLaVA-Pretrain @ 70f9d1e5: 29 shard in `data/shards/llava-pretrain/70f9d1e5/` (558 mila didascalie,
  circa 312 token per esempio con l'immagine a 1024 patch). Byte originali dello zip; lo sharding non ha decodificato i
  pixel. Confronto preliminare con PixMo in `docs/F0_CAMPIONE_CANDIDATO.md` §7.8.
- PixMo-Cap @ 3e42775e (`scripts/pixmo_inventory.py`, job 30813; `docs/F0_CAMPIONE_CANDIDATO.md` §7):
  - **Copertura.** I 25 parquet locali sono il prefisso dei 75 file, non un campione casuale: 235.897 righe su 707.647
    esempi della scheda. Negli shard ci sono 235.896 record; manca solo `pixmo-00024-007342`, con l'immagine illeggibile.
  - **Collegamento.** La chiave `pixmo-<file>-<riga>` conta anche le righe scartate. L'inventario
    `outputs/pixmo_inventory/completo-1/inventario` ha una riga per riga del parquet, con `record_id` e digest.
  - **Trasformazione.** Il JPEG dello shard è ridimensionato e ricodificato, quindi non ha i pixel dell'originale. La
    trasformazione di `shard_parquet.convert` rifatta sugli originali dà gli stessi byte in tutti i record.
  - **run4.** Riprodotto riga per riga dal codice corrente: sono segnali di rischio, non esclusioni.
  - **Duplicati.** Per byte ci sono 116 gruppi su 692 righe. I più grandi hanno la stessa immagine con URL e didascalie
    tutti diversi: 297 righe col file 161×81 di `i.imgur.com`, 146 con un 80×80 di `i.ebayimg.com`. Sono probabili
    segnaposto, da guardare a vista.
  - **EXIF.** Lo shard non applica l'orientamento EXIF (59 immagini con 3, 6 o 8).
  - **Pannello.** Nessun pixel identico a `pannello-v3`; 248 candidati.
  - **Manifest e reader** (job 30814-30817; `docs/F0_CAMPIONE_CANDIDATO.md` §8). `data/manifests/pixmo-cap-candidato-1`
    (`794787ab…`) deriva dall'inventario senza rileggere le immagini.
    - **Gruppi:** unione transitiva di pixel dell'originale, pixel e byte del JPEG dello shard e URL esatto.
    - **Quarantena (798 record):** 248 candidati, 18 gruppi di possibili segnaposto (526 righe, cautelativa, non un
      errore dimostrato) e 59 EXIF; nessuna solo ereditata. run4 resta evidenza.
    - **Ammessi:** 223.343 in train e 11.755 in dev (5%), candidati per i soli controlli operativi. La fedeltà delle
      didascalie ai pixel resta da valutare e il training va deciso a parte.
    - **Reader:** `pixmo-cap` sta in `manifest.TASKED` (compito `pixmo_caption`) e in `MANIFEST_REQUIRED`, quindi gli
      shard locali non si leggono senza manifest. Config di collaudo `config/runs/f0-c7-reader-pixmo.json`.
- MAVIS-Caption non esiste su Hugging Face; le didascalie vengono da CaraJ/MAVIS-Geometry @ 9c80fff3
  (`RuleBaseGeo.zip`), una parte di MAVIS-Instruct.
  - Struttura dello zip (job 29415): 199.603 cartelle `RuleBaseGeo/depthK/<i>/`, 50 mila per profondità
    0-3. Ogni cartella contiene `<n>_annotation.json` (`text_en`/`text_zh`, `choices`, `answer_index`) e tre
    immagini: `caption.jpg` (text_dominant, misure della didascalia disegnate), `text.jpg` (text_lite),
    `vision_dominant.jpg`. Nel 18% dei campioni `caption.jpg` e `vision_dominant.jpg` sono identiche. Le
    didascalie vanno solo con `caption.jpg`.
  - Shard (job 29419): 199.050 campioni in 11 tar in `data/shards/mavis-geometry/9c80fff3-caption/`, PNG già a
    2304 patch e JSON con `text_en`, scelte e dimensioni; esclusi `d3-3228` e 552 didascalie duplicate.
  - `src/limite_vl/f1_schema.py` e `f1_mavis.py` costruiscono descrizione canonica e domande da
    `diagram_generation` (job 30033, 30052: andata e ritorno su 199.050). La coerenza fra due descrizioni non prova
    la fedeltà ai pixel (`mavis_gen.py`). I valori razionali (denominatori 2 e 3) sono disegnati come decimali a due
    cifre (job 30049): valore esatto, visualizzato e richiesto vanno separati (pipeline §5.6). Separati dal C9
    (versione 4, sotto): dei 22.712 record con razionali non interi, 22.506 hanno solo decimali esatti (1.5 = 3/2) e
    206 hanno 249 lati p/3 arrotondati (14.67 per 44/3); i target di lettura restano il visualizzato.
  - Manifest candidato `data/manifests/mavis-geometry-candidato-1` (job 30630, `scripts/mavis_manifest.py`, S2 §3):
    199.050 record in gruppi per stessi byte del PNG o stesso diagram_generation, dev al 5% per profondità.
    - `shape_type` è in quarantena come compito; gli altri compiti restano. Coerenza con le annotazioni verificata,
      fedeltà all'immagine da verificare. Non è letto dai loader.
    - `f1_mavis_check.py` (run2) usava la chiave `mavis-<id>`, il loader usa quella del tar: le scelte casuali delle
      domande differiscono, e il manifest usa quelle del loader.
    - Riverificato in sola lettura (job 30635, e job 30640 con le evidenze obbligatorie vincolate al manifest): 15
      controlli su 15. Il controllo sul cambio di seme è stato tolto dalle verifiche di MAVIS e UniMER: la dipendenza
      dal seme si prova nei test.
  - Versione 2 `data/manifests/mavis-geometry-candidato-2` (job 30652, `scripts/panel_decontam.py`, S2 §3): la
    versione 1 con la decontaminazione esterna contro `pannello-v3`, sugli originali di `RuleBaseGeo.zip` e sui PNG.
    Non è letta dai loader e non certifica nulla.
    - Nessun pixel identico, nemmeno verso MathVerse.
    - Candidati in 664 record (109 gruppi): pHash verso MathVision, MV-MATH, We-Math, MathVerse e MathVista; 5 testi
      con cifre ripetute verso UniMER-Test. 693 record passano in quarantena per gruppo; `shape_type` resta in
      quarantena.
    - Decisa con una regola di frequenza (`panel-decontam/1`) ora abolita: ignorava in ogni campo i 10-gram presenti
      in più di 25 record. Resta immutata come genitore della versione 3.
    - Verifica della versione nuova 21 su 21. Nessun candidato è risolto.
  - Versione 3 `data/manifests/mavis-geometry-candidato-3` (job 30676, `85b835a`, `panel_decontam.py riesame`, S2 §3):
    decisioni testuali di candidato-2 ricalcolate sulla stessa scansione, senza rileggere immagini (soli JSON dagli
    shard).
    - **Regole testuali esplicite** (`panel-decontam/2`). La frequenza nella sorgente non decide nulla: una
      corrispondenza è senza effetto solo se ogni suo 10-gram è coperto da una regola del suo campo.
      - L'unica regola è `enumerazione_punti_loader`: dieci etichette consecutive della riga `Points:` della
        descrizione del loader, legata al manifest da `descrizione_sha256`.
      - In ogni altro campo la stessa sequenza resta un candidato.
    - I 50 record con `is equal to 1 what is the area of the` verso MathVision 753 tornano candidati: senza una regola
      deterministica adeguata, i loro 47 gruppi vanno in quarantena. Sono 1.591 record in più, 1.406 dei quali in due
      gruppi di figure identiche di profondità 0.
    - Nessuna riammissione; stessi record, gruppi e split di candidato-2; evidenze e motivi conservati.
    - Verifica della catena 25 su 25: candidato-1, candidato-2 con la sua regola storica, poi candidato-3.
    - `verifica-manifest` non si applica a un genitore già derivato. Nessun candidato è risolto.
    - È il manifest che i reader applicano (C7, sotto): `mavis_f1` sceglie solo fra i compiti ammessi, mai `shape_type`.
  - Versione 4 `data/manifests/mavis-geometry-candidato-4` (C9, job 30776, `scripts/mavis_c9.py`, S2 §3 C9):
    `manifest.json` `77e1849e…`. Derivata da candidato-3, con stessi record, gruppi, split, stati ed evidenze; **nessuna
    config la usa**.
    - **Costruzione.** `src/limite_vl/mavis_c9.py`, `mavis-c9/1`: il loader la usa solo per un record che dichiara
      `costruzione_qa`. Senza dichiarazione resta la storica (`f1_mavis.mavis_questions`, invariata): i manifest
      esistenti si rileggono con gli stessi digest (job 30777, c7-3 uguale a c7-2).
    - **Valori.** Per ogni misura il record ha esatto, visualizzato previsto (regola del renderer di
      `f1_schema.latex_value`, non letto dai pixel) e risposta di lettura (il visualizzato, target invariati).
      - *Rispetto alle annotazioni*: verificati coi JSON originali (job 30781, verifica corretta, candidato invariato).
        Nessuna discrepanza su 1.232.153 misure.
      - *Rappresentazione prevista dal renderer*: un'etichetta incoerente, in `d3-44919` `side:EH` (`√841` scritto
        `\sqrt{841}` ma etichettato `intero`), documentata e lasciata in candidato-4; corretta nella versione 5.
      - *Fedeltà ai pixel*: da verificare a vista.
    - **`shape_type`.** Insieme fisso per famiglia: acute/right/obtuse triangle; rectangle/rhombus/square.
      - Una sola opzione è vera secondo le annotazioni (tipo dichiarato e misure esatte); le altre sono confutate dalle
        sole misure stampate. Altrimenti la domanda è omessa col motivo.
      - Escluse `parallelogram` e `sector` (sempre vere), `isosceles` (mai confutabile), `kite` e `trapezoid` (ambigue).
      - Recuperabili 118.118 su 383.592: isosceli 50.550, rettangoli 57.310, rombi 3.223, triangoli rettangoli coi
        cateti uguali 7.035. Omessi quadrati, settori, parallelogrammi generici, isosceli con un solo lato e angolo
        acuto, triangoli rettangoli senza il segno dell'angolo retto come misura (52.748).
      - **Resta esclusa dal percorso operativo**: non è gold e va approvata con la verifica a vista.
    - Controllo testuale delle domande nuove contro `pannello-v3`: nessuna corrispondenza. Verifica 7 su 7. Reader col
      candidato C9 sul primo shard (job 30779, `docs/reader_smoke/c9-lettore-1.json`): 8 su 8, stessi esempi del
      genitore.
  - Versione 5 `data/manifests/mavis-geometry-candidato-5` (job 30785, `scripts/mavis_c9.py correzione`, S2 §3 C9):
    `manifest.json` `314a0a52…`, derivata da candidato-4 (invariato) per un solo metadato; **nessuna config la usa**.
    - **Regola.** `mavis_c9.representation` descrive la scrittura prevista dal renderer, non il valore: una scrittura con
      una radice è `radice` anche se il valore è razionale. Il valore matematico dei confronti (`parse_exact`, √841 =
      29), esatto, visualizzato, target, domande, opzioni e decisioni geometriche non cambiano.
    - **Esito.** Un solo cambio, `d3-44919` `side:EH` `intero` → `radice`, con l'evidenza della correzione; 199.049
      record byte per byte uguali al genitore, nessuna ulteriore differenza; valori contro i JSON originali senza
      discrepanze né incoerenze (1.232.153 misure). Verifica 13 su 13 (`docs/manifests/mavis-geometry-candidato-5.json`).
  - Revisione visiva mirata `revisioni/mavis-c9-campione-1` (`scripts/mavis_review_package.py`, S2 §3): 80 schede
    diagnostiche da candidato-5 con le quote dell'utente, caption.jpg originali con gli sha256 della scansione, primo
    giudizio separato dalla soluzione. Da fare dall'utente sul portatile; gli esiti non ammettono nulla e non sono gold.
- UniMER @ 2343ddd9 (job 29436, 29438): l'immagine `images/<indice>.png` ha come formula la riga `<indice>` di
  `train.txt`; le righe vuote sono HME100K (tolto per copyright) e le formule a mano di CROHME (meno dell'1%) non si
  separano per indice. Shard in `data/shards/unimer/2343ddd9/` (985.450 campioni, test spe/cpe/sce/hwe in `test/`),
  varianti `2343ddd9-x4` e `2343ddd9-dense` (con `lines/`). Formula senza gli spazi del formato im2latex
  (`latex.despace`), immagine al più 2x e 1024 patch (`processing.capped_size`). Controlli e rietichettature in
  `outputs/unimer_check/run4`, sovrapposizioni col test in `outputs/unimer_overlap/run2`.
  - Manifest candidato `data/manifests/unimer-candidato-1` (job 30625, `scripts/unimer_manifest.py`, S2 §4), sugli
    shard densi: 985.450 formule e 30.685 righe ritagliate, coi loro genitori, in gruppi per stessi byte del PNG.
  - run4 e run2 sono importati per chiave e ricalcolati dalle regole correnti, uguali ai loro file. Dev al 5%, seme 0.
  - Non certifica nulla e i loader non lo leggono.
  - Riverificato in sola lettura coi verificatori di `c271d6e` (job 30634, `scripts/manifest_recheck.py`) e coi
    controlli di `aed2e2b` (job 30639): 28 controlli su 28, nessuna anomalia.
    - Le 30.685 righe ritagliate hanno il PNG della formula e fasce strutturalmente valide; ogni stato è il più grave
      richiesto dalle evidenze.
    - La classificazione degli shard è quella dei record; le 8 evidenze obbligatorie sono registrate e uguali su disco.
    - Le fasce non provano la corrispondenza visiva.
  - Versione 2 `data/manifests/unimer-candidato-2` (job 30651, `scripts/panel_decontam.py`, S2 §4): la versione 1
    con la decontaminazione esterna contro `pannello-v3`. Pixel sugli originali di `UniMER-1M.zip`, sui PNG e sui
    ritagli; formule contro UniMER-Test e OCRBench; nessun pHash sulle formule. È il manifest che i reader applicano
    (C7, sotto).
    - Ritrova solo i casi di run2: l'immagine di UniMER-Test (un gruppo, già escluso) e le 404 formule lunghe (già in
      quarantena). Nessun cambio di stato.
    - Formule brevi uguali: evidenze senza effetto.
    - Verifica della versione nuova 20 su 20.
- Reader col manifest di UniMER e MAVIS (C7, 2026-11-06, S1 §9; `manifest.TASKED`, `stream.make_sources`, `data`):
  - **Config e identità.** La config `config/runs/f0-c7-reader-unimer-mavis.json` (collaudo, non ricetta) seleziona
    `unimer-candidato-2` (`97af1033…`) per `unimer_formula`, `unimer_line` e `unimer_line_select`, e
    `mavis-geometry-candidato-3` (`f3cca473…`) per `mavis_f1`. Il manifest va identificato con `manifest_sha256`.
  - **Arresti.** Gli shard di `data/shards/unimer` e `data/shards/mavis-geometry` senza manifest non si leggono. Errori
    espliciti anche per tipo, insieme o revisione incompatibili e per shard alterati; liste `exclude` o `relabel`
    nella config sono rifiutate.
  - **Ammissione.** Si leggono solo i record ammessi dello split col compito del tipo; la validazione è il dev del
    manifest. Il reader controlla gli sha256 di JSON e PNG prima delle rietichettature e allega al campione la
    decisione del record. I loader la applicano: UniMER il compito e l'etichetta nuova, `mavis_f1` le domande filtrate
    per compito prima della scelta, mai `shape_type`, coi digest del manifest.
  - **Contatori.** Per sorgente e compito, e `too_long` per sorgente.
  - **Non protetti.** I loader chiamati direttamente (`iter_shard`) e gli script "da adeguare" che non passano da
    `make_sources`.
  - **Verifica.** Test CPU nei job 30686-30688 (`tests/test_reader_manifest.py` 48 su 48, regressioni superate).
    Smoke test sui manifest e sugli shard reali nel job 30688 (`docs/reader_smoke/c7-2.json`, 22 controlli su 22):
    - il primo shard di ogni sorgente, letto per intero in train e in dev, consegna esattamente i record ammessi;
    - gli esempi a campione e un breve flusso misto non contengono `shape_type`.

    Sono letture parziali: non verificano tutto il flusso e non collaudano il training. Dopo C9 lo smoke test con la
    stessa config dà gli stessi esiti (job 30777, `docs/reader_smoke/c7-3.json`).
- Sintetici v3 (`data/shards/synth/v3`, job 29756; il codice attuale ne riproduce esattamente le domande): `intersections`
  conta entro ±R mentre il disegno arriva a ±(R+1), con 37 target errati e 364 domande al bordo disegnato;
  `shape_type` e `label_type` sono domande aperte con più risposte vere (`docs/specs/S2_AMMISSIONE_PRIME_FAMIGLIE.md`
  §2). Una risposta calcolata dalla specifica del generatore non è corretta finché non è verificata contro il disegno.
  In v3 inoltre 589 scene shapes su 15.000 hanno una figura che esce dagli assi, per esempio `synth-0000043`. La
  versione 4 di `synth.py` corregge questi punti, e `version=3` riproduce v3. La verifica indipendente è in
  `src/limite_vl/synth_check.py` (taglio sull'area degli assi, tratti disegnati, violazioni bloccanti) e
  `scripts/synth_semantics_check.py`. Il report tiene separati semantica della scena, corrispondenza col PNG dello
  shard (digest `png_sha256` nel layout v4, altrimenti ridisegno con confronto di byte e pixel) ed esito del campione
  (S2 §2.4). La suite CPU è passata il 2026-10-29 (job 30392, `b544b97`): `tests/test_synth.py`, con il disegno vero,
  conta 96 controlli, compresi gli esiti per campione. Il controllo sugli shard (job 30393,
  `outputs/synth_check/c1c2-run1`) ha dato questi risultati:
  - ridisegna tutti i 60.900 PNG di v3 con byte identici e ritrova i difetti noti;
  - sulle 20.000 scene v4 in memoria il checker non segnala nessuna risposta errata;
  - fa segnalazioni nuove, presenti anche in v4, analizzate nei job 30400 e 30420 (S2 §2.5):
    - delle 75 coppie controfattuali polygon con una misura cambiata, 9 contraddicono un angolo dichiarato,
      provato con limiti esatti;
    - nei polygon la misura di un lato collide con l'etichetta del punto segnato sullo stesso lato;
    - all'origine degli assi si sovrappongono quasi solo i riquadri dei testi;
    - le coordinate senza etichetta si leggono contando le tacche.

  Correzioni di v4 (`b0b90c5`, solo da v4):
  - le coppie polygon hanno una sola misura scritta e la variante è la figura riscalata;
  - il punto segnato non sta su un lato con la misura, e si toglie se non ci sono lati liberi;
  - le tacche -1 restano senza numero;
  - il checker legge una coordinata anche dalle tacche vicine, solo se la scala è univoca. Il layout registra le
    tacche senza valori nel gid.

  Esito dei job 30417-30420:
  - v3 resta identica;
  - su 20.000 scene v4 il checker approva 19.976 scene, e restano 25 sovrapposizioni fra etichette di punti e tacche
    in coord;
  - le 300 coppie v4 sono tutte approvate;
  - `m_side` scende da 2.471 a 2.110 domande.

  "Verificato" nel report vuol dire approvato dal checker, che legge il layout e non i pixel: non è correttezza
  dimostrata né qualità certificata.

  Shard v4 in `data/shards/synth/v4` (job 30447, `284e8f1`): dimensioni, chiavi, semi e split di v3. Candidato
  controllato dai job 30448-30449 (`scripts/synth_candidate.py`, `outputs/synth_candidate/v4-run1`, S2 §2.6):
  - artefatti integri e riproducibili dalla chiave, nessun errore matematico;
  - train 57.141 `candidato`, 67 in quarantena per testi sovrapposti, 2.792 `function` esclusi perché hanno lo
    stesso stato di un record di test o delle coppie;
  - lo stato di una scena è la specifica senza chiave, versione e stile. Le scene `function` ne hanno pochi.

  Manifest delle ammissioni `data/manifests/synth-v4-candidato-1` (job 30451, `630d00a`, S2 §2.7, S1 §9):
  - train 54.271, dev 2.870 (5% per famiglia, seme 0, gruppi indivisibili), quarantena 67, esclusi 2.792;
  - test 300 e coppie 600, riservati, con 10 gruppi `function` in comune;
  - gli shard v4 si leggono solo con un manifest (campi `manifest` e `split` della sorgente).

  Versione 2 `data/manifests/synth-v4-candidato-2` (job 30518, `fe85a97`, S2 §2.9): la versione 1 con la
  decontaminazione esterna contro `pannello-v3`.
  - Esiti: 0 pixel identici, 0 candidati testuali; 264 record con candidati pHash, tutti con somiglianza dei pixel
    sotto 0,80. I candidati vanno in quarantena per gruppo, senza riammissioni.
  - Ammessi: train 53.997, dev 2.864, test 296, coppie 584. Quarantena 367, esclusi 2.792. Split e gruppi ereditati.
  - Ogni record ha l'evidenza `decontaminazione_pannello`, con un'anteprima di 10 corrispondenze; l'elenco completo sta
    nella scansione. `manifest_check.py` verifica anche le versioni derivate, separando il genitore immediato
    dall'assegnazione originale, che ritrova risalendo la catena `ereditato_da` con gli sha256 (job 30556, S2 §2.11).
  - I fogli per l'audit delle golden answer sono in `outputs/synth_gold_review/campione-2` (job 30556, S2 §2.11), con la
    stessa selezione di `campione-1` (job 30522, S2 §2.10). Contengono tutte le 755 corrispondenze dei candidati, il
    prompt del loader nel primo passaggio e le soluzioni per variante delle coppie.
  - La revisione umana l'ha fatta l'utente sul portatile, col pacchetto offline `revisioni/synth-v4-campione-2`
    (tracciato in git, S2 §2.12; job 30557-30559). Gli esiti sono in `revisioni/synth-v4-campione-2/risultati/` e restano
    byte per byte come caricati. Le regole del file:
    - la soluzione di un'unità si mostra solo dopo i primi giudizi delle unità sullo stesso record o sulla stessa
      scena, che restano fissati;
    - le esposizioni non si perdono in importazioni e ripristini;
    - il file è nel formato `synth-v4-revisione-avanzamento/2`, con migrazione dal formato 1.

    Il JavaScript si esegue nei job con Duktape, libreria di sistema di `lagrange0` usata via ctypes, su un DOM
    simulato: `review_package.py esegui-js`, job 30562-30566. Non usare Node in `~/.nvm` né Firefox snap, che stanno
    fuori dal progetto. Non è una prova in un browser: il collaudo resta `verifica.html` sul portatile.
  - **Esiti della revisione: consegnati e integrati** (S2 §2.13).
    - **Consegna e integrazione.** Consegna del 2026-11-11 (commit `201839b`, `777e30c`). Integrazione verificata nel job
      30915 (`scripts/review_results.py`, adattatore su `review_package.py` e `logica.js`; rapporti in
      `docs/revisioni/`): 31 controlli su 31. TSV rigenerati uguali byte per byte, cronologia ricalcolata, 555 primi
      giudizi indipendenti su 555.
    - **Esiti.** Conteggi confermati: 380 + 175 unità, 655 righe, 264 candidati con 755 corrispondenze (249 no, 15
      incerti, 0 sì). Giudizi finali tutti positivi.
    - **Prime risposte:** 5 differiscono dal target dopo le equivalenze di scrittura, tutte con un'autocorrezione.
      - Non sono cinque errori semantici dimostrati, né una misura della sensibilità del revisore.
      - `C-shapes-009` (0 per no, presenza di un cerchio) è una possibile equivalenza semantica.
      - Le note restano quelle originali.
    - **Riesame tecnico dei 15 incerti**, separato dal giudizio umano: 14 scene y = x + 1 a contenuto diverso;
      `synth-0016025` irrisolto.
      - Integrazione-3 (job 30917, 37 controlli su 37) ne verifica gli ingressi contro le identità registrate: index.json
        ed elements.jsonl.gz contro candidato-2, i parquet consultati contro `downloads/manifests`.
      - Materiale e proposta sono uguali byte per byte a integrazione-2.
    - **Proposta:** 362 riammissioni (201 candidati no, 94 membri dei loro gruppi, 67 quarantene visive), 4 coppie
      riservate dopo il riesame tecnico, 1 irrisolto, 2.792 esclusi per contaminazione interna che restano. Applicata in
      `synth-v4-candidato-3` (sotto). Nessuna stima C8: la corrispondenza verso C8 resta una proposta.
  - **Scorciatoia testuale di function/exists** (S2 §2.14, job 30916; `docs/inventari/synth-v4-scorciatoia-exists-lotto-1.json`).
    - **Che cos'è.** In v3 e v4 i grafici presenti si chiamano f e g e quelli chiesti come assenti h, p, q, quindi il nome
      dà la risposta. Le golden answer sono vere: il problema è nella distribuzione delle domande, che il checker non vede
      e la revisione visiva non esclude.
    - **Misura.** La regola testuale (f, g → yes; h, p, q → no) è esatta su 30.150 QA del pool, sulle 11.054 scelte dal
      loader in candidato-2 e sulle 150 del test storico di `f1c_eval.py`.
    - **Altre domande di presenza** (coord, polygon, shapes exists; has_type): stesso vocabolario per sì e no, ma due
      effetti misurati e non corretti:
      - contesto: un'etichetta nominata da un'altra domanda del prompt è sempre presente;
      - sbilanciamenti: lettere estreme dei polygon, rectangle in has_type.
  - **Politica delle domande** (`manifest.TASKED_BY_POLICY`, campo `politica_domande`, `synth-domande/1`). Un manifest dei
    sintetici che la dichiara rende synth_qa una sorgente per compito famiglia/tipo, su train, test e coppie.
    - **Sorgente:** manifest_sha256 obbligatorio, niente liste della config, decisione del record allegata.
    - **Loader:** `data.synth_qa_sample` toglie i compiti esclusi prima di `pick_synth_questions`, col pool legato a
      `qa_sha256`; senza domande ammesse si ferma con NoAdmittedTask, senza ripiego.
    - **Senza politica** (candidato-1 e -2) la lettura resta per record: col codice nuovo il candidato-2 passa 45
      controlli su 45 (job 30922). Una coppia si giudica dalla sua domanda, mai exists.
  - **Generatore v5** (`synth.py`, solo esplicito; default 4; v3 e v4 riprodotti).
    - **Function:** nomi f, g, h, p, q per presenti e assenti, estratti dopo la geometria; una sola exists per scena,
      `da_sola`, messa in un esempio senza altre domande; intersezioni coi nomi disegnati, controllate anche dal checker.
    - **Diagnostica** fuori dai manifest (`docs/inventari/synth-v5-diagnostica-lotto-1.json`): regola per etichetta 0,518
      contro 1,000 di v4; 60 scene disegnate verificate dal layout.
    - **Nessun corpus v5** è stato generato.
  - **`synth-v4-candidato-3`** (job 30921; manifest.json `95a4ac34…`, records `fb8fca14…`). Derivato da candidato-2, che
    resta immutato.
    - **Riammissioni:** le 366 della revisione, con le 4 coppie del riesame accettato dopo la verifica degli ingressi.
      `synth-0016025` resta in quarantena; restano i 2.792 esclusi.
    - **Evidenza:** una per ogni record della proposta, nel blocco `revisione_umana` del meta. Nel meta `revisione` è la
      revisione della sorgente.
    - **Compiti:** function/exists esclusa anche nei record riammessi.
    - **Invarianti:** record, gruppi, split, immagini, JSON e QA.
    - **Verifica:** 70 controlli su 70 col reader reale su tutti gli split (job 30923, `config/runs/f0-c7-reader-synth.json`,
      collaudo e non ricetta).
    - **Stato:** l'uso operativo va approvato. Mancano ancora varianti e contratto.

  Nessun dato è certificato. Per controllare la compilazione usare `compile()` in un job, non `ast.parse`, che non vede
  gli errori della tabella dei simboli.
- MMFineReason @ 7c93f724: le descrizioni di Qwen3-VL-235B sono testo di un modello, non fatti (circa 10% di
  affermazioni false nel campione del 2026-10-19, che non conta come audit); contiene Geo3K e la famiglia WeMath.
  Caption, risposta e CoT sono oggetti distinti (pipeline §5.7).
- Evidenze di decontaminazione storiche: `data/decontam/p6/` (benchmark visivi, regola del 2026-10-14),
  `data/decontam/f1eval/` (Geoperception e VisOnlyQA, job 30034-30039), `data/decontam/text/replay/` (replay testuale,
  regola del 2026-10-16), `outputs/split_duplicates/run1`. Le liste `exclude.txt` grezze sono solo candidati. Nel
  nuovo manifest si importano come evidenze con motivo, versione e stato (pipeline §5.8), senza applicarle alla
  cieca e senza cancellarle.
- Pannello (`pannello-v3`, job 30469, codice `c9765ca`), descritto in `docs/PANNELLO_VALUTAZIONE.md`.
  - **Indice** `data/decontam/pannello-v3`: una voce per immagine, cioè 99.713 voci e 92.658 immagini, nessuna
    illeggibile.
    - pHash e sha256 dei pixel nella convenzione dichiarata `rgb-su-bianco/1`, con le trasparenze su bianco: oggi
      `processing.to_rgb_v1`, la `to_rgb` fino al commit `0512c18` congelata. La `to_rgb` corrente (`rgb-su-bianco/2`)
      corregge grigi a 16 bit, palette con alfa e trasparenza a chiave e non entra negli indici.
    - `verifica.json`: tutte le 92.658 voci ritrovano la propria immagine.
    - ChartQA è letto da due file esatti, val e test.
  - **Convenzione delle immagini** (`limite_vl.decontam`):
    - `decontam.py scan` e `decontam_review.py` usano quella dell'indice;
    - un indice che non la dichiara richiede `--convention`. Gli storici p6 e f1eval sono `grigio-diretto/0`, mai
      riscritti; pannello-v1 e v2 sono `rgb-su-bianco/1`.
  - **Gruppi e ruoli** `data/panel/pannello-v3`, seme 0.
  - **Legami confermati:** pixel identici, provenienza dichiarata, oppure testo identico nella forma conservativa per i
    benchmark di solo testo (`exact_text`; `normalize_words` toglie operatori e segni e dà solo candidati). DocVQA si
    raggruppa per documento UCSF, MUIRBench per coppia rispondibile/non rispondibile.
  - **Candidati ed evidenze:** solo somiglianze, tenute separate dai legami.
    - Nel test ci sono 1.300 evidenze dirette, 191 forti. L'inammissibilità alla metrica primaria vale per gruppo: 743
      gruppi. Possono restare esclusi: risolverli tutti non è un prerequisito per avanzare (utente, 2026-11-04).
    - Il confronto pHash è completo, senza troncamenti.
    - Il test utilizzabile è il campo `metrica_primaria` di `elements.jsonl.gz`. Anche il confronto fra versioni
      (`compare_panels`) lo usa quando c'è; la regola di v2 vale solo per i formati precedenti (job 30517).
  - Sorgenti di training confrontate: i sintetici v4 (job 30518, scansione in `data/decontam/pannello-v3/synth-v4`),
    UniMER e MAVIS (job 30651-30652, `data/decontam/pannello-v3/unimer` e `mavis-geometry`), PixMo-Cap (job 30813,
    `data/decontam/pannello-v3/pixmo-cap`).
    Sette record di sviluppo sintetico hanno candidati verso elementi di test: la revisione umana ne giudica sei a
    contenuto diverso. Il settimo, `synth-pair-00074-b` verso DynaMath 96, è a contenuto diverso per il riesame tecnico,
    che `synth-v4-candidato-3` accetta dopo la verifica degli ingressi. Non è più materiale per `pannello-v4`
    (`docs/PANNELLO_VALUTAZIONE.md` §8; S2 §§2.13-2.14).
  - `pannello-v1` (job 30465) e `pannello-v2` (job 30466) sono superati e mai usati.
  - Gli script sono `scripts/panel_index.py` (anche `--verify`) e `scripts/panel_groups.py`, lanciati da
    `slurm/panel_groups.sbatch`; i test sono in `tests/test_panel.py`. Le uscite si scrivono una volta: una modifica dà
    `pannello-v4`.
- Identità esatte fra le sorgenti (primo sottoinsieme di C6, job 30818-30819, `scripts/exact_overlap.py`;
  `docs/F0_CAMPIONE_CANDIDATO.md` §9):
  - **Ingressi:** byte e pixel `rgb-su-bianco/1` di originali, shard e ritagli delle righe, presi da
    `synth-v4-candidato-2`, `unimer-candidato-2`, `mavis-geometry-candidato-3` e `pixmo-cap-candidato-1` e dalle
    scansioni che citano, senza rileggere immagini; copertura del 100% (1.511.981 voci).
  - **Esito:** nessuna classe di digest uguali fra gruppi diversi, quindi nessuna sovrapposizione fra sorgenti, nessun
    legame nuovo dentro una sorgente e nessun conflitto train/dev. I gruppi non cambiano.
  - **Limiti:** non vede quasi-duplicati, non copre LLaVA e MMFineReason e non è la decontaminazione globale.
  - **Ritagli uguali:** dentro una stessa riga ritagliata di UniMER ci sono 11 classi di ritagli con pixel uguali. Sono
    classi di digest, non 11 record né per forza coppie, e da sole non provano annotazioni discordi né esempi sbagliati:
    `transcribe_line` riceve il ritaglio, `transcribe_line_select` l'immagine intera e il numero della riga, e il loader
    usa una sola riga per record (§9.4, con la precisazione sul rapporto del job 30819, che resta immutato).

## Strumenti congelati

Restano importabili e testati, non si sviluppano più e non guidano l'ammissione dei nuovi dati: `scripts/f2_pilot.py`
(congela per sha256 sé stesso, `src/limite_vl/f2_claims.py`, `src/limite_vl/stem_audit.py` e le istruzioni usate),
`scripts/f2_certify.py`, `scripts/f2_build.py`, `src/limite_vl/f2_records.py` (gate fail-closed di `MixedRowStream` per
le sorgenti `f2_solution`), `scripts/stem_audit_*.py`, le istruzioni e la politica in `config/audit/` (indice e sha256 in
`config/audit/INDEX.md`). Non modificare quei file né `config/audit/f2_policy.json`: i manifest e i certificati storici
li citano per percorso e hash. `tests/test_f2_gate.py` importa torch: solo in un job.

## Ottimizzatore

Punto di partenza della pipeline (§14), da calibrare nei piloti: AdamW in tutte le fasi, con gruppi disgiunti per
decoder, ViT, collegamenti e righe visive da F2. NorMuon (`src/limite_vl/optim/`, Algoritmo 1 del report; coefficienti
di Polar Express da modded-nanogpt @ 4ea6b937, MIT; test in `tests/test_normuon.py`) resta un'alternativa. Nel
confronto degli encoder stesso ottimizzatore e stessa procedura per tutti i candidati. Le regole sui nomi dei
parametri in `groups.py` sono ipotesi da verificare con `f0_checks.py` (sezione `7_param_groups`).
- **Trainer F1** (`scripts/pilota1_addestramento.py`, formato `limite-vl-f1/2`, scheda §12.2): NorMuon sui tensori
  elencati per nome (le due matrici del proiettore), AdamW sul resto; ogni tensore una volta; i formati precedenti
  restano in AdamW. `--parti-da` parte da un checkpoint con ottimizzatore e schedule nuovi, `--riprendi` recupera gli
  stati di tutti gli ottimizzatori.
- **Verifica** (`tests/test_normuon_algoritmo1.py`, riferimento indipendente in `tests/normuon_riferimento.py`): stadi in
  fp32 a 10⁻⁷, Polar Express controllato operazione per operazione. La riga 13 dà una statistica per colonna sulle
  matrici larghe: 4.608 valori per fc1 [2560, 4608] e 2.560 per fc2 [1280, 2560].
- **Sui gradienti veri del proiettore** il rango effettivo è basso: Polar Express in bf16 dista da float64 fino al 9%
  (stesso valore per l'emulazione dell'algoritmo) e amplifica il non determinismo del backward (3,5-6,4%
  dell'aggiornamento fra due riprese identiche; job 31979).

## Struttura del repository

- `CLAUDE.md`, `LAGRANGE.md`, `README.md` — istruzioni; `PIPELINE_ADDESTRAMENTO_LIMITE_VL.md` — riferimento corrente;
  `ISTRUZIONI_MIGRAZIONE_LAGRANGE.md` — incarico della migrazione del 2026-10-28
- `docs/` — stato del repository, piano F0, pannello di valutazione, campione candidato di F0, inventario degli
  artefatti, indice dei file, rilievi e rapporti delle revisioni; `docs/inventari/`: rapporti degli inventari tecnici per
  sorgente (PixMo-Cap; scorciatoia di function/exists e diagnostica v5 dei sintetici); `docs/indice_globale/`: riepiloghi
  dei confronti fra sorgenti (C6); `docs/contratto/`: rapporti
  della sonda del contratto di risposta (D3); `docs/revisioni/`: integrazione verificata degli esiti delle revisioni
  umane, riesami tecnici e proposte di ammissione
- `config/paths.env` — percorsi e variabili offline; `config/runs/` — nessuna ricetta di training finché non ci sono
  ricette collaudate, solo le config di collaudo di C7 (`f0-c7-reader-unimer-mavis.json`, `f0-c7-reader-pixmo.json`,
  `f0-c7-reader-synth.json`, non ricette);
  `config/audit/` — istruzioni e politica degli audit storici (congelate)
- `downloads/` — `sources.tsv`, `catalog_status.tsv`, `build_manifests.sh`, `manifests/`
- `scripts/` — ambiente, download, verifica, ispezione e shard dei dati, controlli deterministici, decontaminazione,
  valutazione, codice di Limite, F0; anche i trainer e gli strumenti F2/F1c storici, importati da altri strumenti
  (stato di ogni file in `docs/REPOSITORY_INDEX.tsv`)
- `slurm/` — `prologue.sh` e i launcher correnti; quelli storici sono in `archive/pipeline-precedente/slurm/`
- `env/`, `env-evals/` — pyproject e lock dell'ambiente principale e del client del valutatore
- `third_party/` — `limite-violetto` (plugin vLLM e valutatore @ 7ddad34f), `verifiers` @ d30a3f48,
  `limite-modeling` (copia verificata del codice del modello)
- `src/limite_vl/` — codice del progetto:
  - `modeling.py`: modello VL (SigLIP2 o Kanana-2 tiny e medium, proiettore che raggruppa le patch secondo
    `PATCH_ORDER`, hook);
  - `processing.py`: immagini in patch a griglia pari nell'ordine dell'encoder, chat in token e label;
  - `kanana_code.py`: import verificato del codice di Kanana-2 dalla cache HF e sha256 dei pesi;
  - `pilota1.py`, `pilota1_correttore.py`: coppie del primo pilota con la loro istanza, correttore delle risposte
    aperte e metrica per coppie;
  - `collator.py`: packing e collate;
  - `data.py`: lettura degli shard tar ed esempi per tipo di sorgente (un'immagine per `Sample`);
  - `stream.py`: flusso misto e riprendibile di micro-batch, esclusioni, rietichettature e filtro del manifest (per
    UniMER, MAVIS, PixMo-Cap e i sintetici con la politica delle domande anche per compito, con la decisione del record
    allegata al campione);
  - `manifest.py`: identità sha256, gruppi e split, lettura verificata del manifest delle ammissioni e ammissione per
    compito di UniMER, MAVIS e PixMo-Cap (`TASKED`, S1 §9) e dei sintetici che dichiarano `politica_domande`
    (`TASKED_BY_POLICY`, S2 §2.14);
  - `data_lists.py`: liste obbligatorie e loro provenienza;
  - `latex.py`, `latex_render.py`: formule e confronto fra trascrizioni;
  - `mavis_c9.py`: valori esatti e visualizzati e `shape_type` con opzioni di MAVIS (C9), col controllo indipendente;
  - `synth.py`, `synth_check.py`, `mavis_gen.py`, `f1_schema.py`, `f1_mavis.py`, `mavis.py`: sintetici (versioni 3, 4 e
    5 esplicita), la loro verifica indipendente, MAVIS;
  - `decontam.py`, `transcripts.py`, `mmfine.py`, `replay.py`: decontaminazione, PixMo, MMFineReason, replay testuale;
  - `estimate.py`: stime campionarie con limiti esatti (C8);
  - `train_utils.py`: loss a blocchi e checkpointing per layer; `generation.py`: generazione;
  - `limite_code.py`: import verificato del codice di Limite; `optim/`: NorMuon e gruppi;
  - `provenance.py`: hash di testi e file, identità del codice, file nuovi senza sovrascrivere;
  - storici ma importati: `f1c.py`, `facts.py`, `f2.py`, `f2_records.py`, `f2_claims.py`, `stem_audit.py`.
- `tests/` — test CPU, lanciati tutti da `slurm/tests_cpu.sbatch`
- `archive/pipeline-precedente/` — ricette, launcher e istruzioni della strategia precedente
- `runs/ledger.tsv` — registro dei job (testo piccolo, versionato)
