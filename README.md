# Limite-VL · C3

Limite-VL studia quanto un’interfaccia visiva addestrabile permetta a Violetto 1B di leggere e confrontare figure matematiche, grafici, formule e pagine. In C3 l’encoder SigLIP2 SO400M NaFlex e Violetto restano congelati. Il proiettore principale legge il blocco visivo 24. Due proiettori ausiliari leggono i blocchi 8 e 16 e reiniettano le feature dopo i primi due blocchi del decoder. C3 è l'architettura di riferimento attuale; la scelta definitiva resta aperta, e un'architettura nuova riusa trainer, ricette JSON, launcher e valutazione comune.

## Dove iniziare

| Per lavorare su | Riferimenti |
| --- | --- |
| Modello e ingresso visivo | [Modello](src/limite_vl/modeling.py), [preparazione delle immagini](src/limite_vl/processing.py), [collator](src/limite_vl/collator.py), [caricamento di C3 e del processore](src/limite_vl/caricamento.py) comune a trainer e inferenza, [riferimento C3 delle valutazioni](src/limite_vl/riferimento_c3.py) (32194, passo 3.605) |
| Training C3 | Ingresso unico: `sbatch slurm/train.sbatch config/runs/<run>.json`, con la [ricetta](src/limite_vl/ricetta.py) del run, il [piano di consumo](src/limite_vl/piano.py) e la verifica CPU [`slurm/train_verifica_cpu.sbatch`](slurm/train_verifica_cpu.sbatch); [ricetta di riferimento del run 32194](config/runs/c3-mm1-riferimento-32194.json) per il [trainer](scripts/pilota1_addestramento.py). Storico: [config registrata del 32194](config/runs/f1-architetture-3-C.json); il launcher della serie 3, variante `C`, è ritirato dalla punta del ramo: `git show 8f8a87e:slurm/f1_architetture_3_run.sbatch` |
| Dati e valutazione | [Preparazione del mix](scripts/f1_mm.py), [supplemento esterno](scripts/supplemento_indipendente.py), [specifiche dei dati](docs/specs/README.md), pilota di [algebra dal grafico](scripts/algebra_grafico.py) con [generatore](src/limite_vl/algebra_grafico.py) e [correttore](src/limite_vl/algebra_grafico_correttore.py). [Valutazione di un run](src/limite_vl/valutazione_run.py) con `sbatch slurm/evaluate.sbatch <run> …` ([ingresso](scripts/f1_punteggio.py)) e [valutazione comune delle predizioni di un passo](src/limite_vl/f1_valutazione.py), indipendenti dall'architettura: chiavi, completezza, punteggi dei pacchetti, primario e supplemento, contributo dell'immagine, una lettura per file. |
| Risultati e decisioni | [Scheda del pilota](docs/SCHEDA_PILOTA_1.md), §§23–28 per C3, e [registro dei job](runs/ledger.tsv) per risalire al run e agli artefatti |
| Ambiente e controlli | [Ambiente Python](env/README.md), [percorsi su Lagrange](config/paths.env), [test](tests), [launcher dei test mirati](slurm/tests_cpu.sbatch) |

Un training nuovo parte da una ricetta `limite-vl-ricetta/1`, un JSON per run con modello e adapter iniziale, corpus, piano di consumo, addestramento, valutazioni e destinazione sotto `outputs/runs/`; batch e seme si cambiano nella sola ricetta. La verifica CPU attraversa gli stessi controlli e lo stesso piano dell'avvio e si ferma prima di CUDA. Il launcher del 32194 documenta ambiente, dati e adapter iniziale del run storico; con il sottocomando `addestra --config` che invocava, si legge alla revisione eseguita dal job, `8f8a87e`, ed è rimasto invariato fino a `e295126`. Gli snapshot, gli shard e i checkpoint utilizzati dai job si trovano su Lagrange. Per replicare una misura storica, la scheda e il registro indicano la revisione del codice effettivamente eseguita.

### Preparare un adapter iniziale su CPU

Per riusare un adapter verificato basta la ricetta con `percorso`, `sha256` e `origine`. Il riferimento 32194 continua a usare il file del job 32191. Per un esperimento nuovo, ad esempio, copia [la ricetta di riferimento](config/runs/c3-mm1-riferimento-32194.json) in `config/runs/prova.json`, imposta `nome` a `prova`, aggiorna `scopo`, scegli `${OUTPUT_ROOT}/runs/prova` come `destinazione` e `nuova` come `addestramento.coda`. Sostituisci tutto il valore di `modello.adapter_iniziale` con

```json
{"seme": 0}
```

In questa fase puoi omettere `addestramento.ottimizzatore.normuon.tensori`. Il comando ricava le matrici dal principale e dai rami, oppure controlla l'elenco se presente. Con gli snapshot locali in `HF_HOME` e `OUTPUT_ROOT` assoluto, dalla radice del progetto esegui

```sh
python scripts/pilota1_addestramento.py inizializza config/runs/prova.json
```

Il comando stampa il percorso di `ricetta.json`, pronta per il trainer. La pubblica in `$OUTPUT_ROOT/iniziali/prova/` con `vl_adapter.safetensors`, `vl_config.json` e `inizializzazione.json` (semi, scala, impronte e revisione). La cartella deve essere nuova. Per cambiare l'ordine dei dati riusa questa ricetta con un altro `piano.seme` e una nuova destinazione.

[L'inizializzazione](src/limite_vl/inizializzazione.py) usa il seme `s` (intero da 0 a 2³⁰−1) per il principale, `s+1` per i delimitatori gaussiani alla scala RMS delle due righe di Violetto e `(20261203+s)×100+k` per la prima matrice e il bias del ramo visivo `k`. La seconda proiezione dei rami parte a zero, le norm affini da γ = 1 e β = 0. Anche con `s=0` si generano nuovi pesi, senza garanzia di identità byte per byte col 32191.

Su Lagrange carica `config/paths.env` e prepara i pesi con il [launcher CPU](slurm/train_inizializza_cpu.sbatch). Attendi la fine del job e usa la ricetta definitiva indicata nel log per la verifica CPU. Avvia il training solo dopo una verifica conforme.

```sh
sbatch slurm/train_inizializza_cpu.sbatch config/runs/prova.json
sbatch slurm/train_verifica_cpu.sbatch "$OUTPUT_ROOT/iniziali/prova/ricetta.json"
sbatch slurm/train.sbatch "$OUTPUT_ROOT/iniziali/prova/ricetta.json"
```

### Valutare un run

Un run concluso si valuta in un job CPU, con le chiavi aperte solo lì:

```sh
sbatch slurm/evaluate.sbatch "$OUTPUT_ROOT/runs/<run>" --chiave "$DATA_ROOT/f1/mm-1-chiave" \
  --chiave-pilota "$DATA_ROOT/pilota-1/insiemi-1-chiave"
```

Passi e pacchetti da valutare vengono dalla config e dai registri del run; corpus e insiemi dagli sha256 registrati dalla ricetta o, per i run precedenti come il 32194 (`outputs/f1-architetture-3/run/C`), dai manifest dei job. Ogni chiave deve avere lo sha256 del `file_chiave` del manifest originale; `--chiave-pilota` serve solo se il run valuta lo sviluppo del pilota, e del riservato non si apre nulla. Le uscite vanno in una cartella nuova (`--out`, predefinita `$OUTPUT_ROOT/valutazioni/<run>-<job>`): `valutazione.json` con identità, controlli, mancanze, punteggi per passo, primario se il passo ne prevede tutti i pacchetti, supplemento, informazione visiva e costi, e `per_id.jsonl` con l'esito 0/1 di ogni passo, pacchetto e ID per i confronti appaiati. `stato` è `completa` solo se il run è completato e ogni passo e pacchetto previsto c'è, completo e con chiavi e dati verificati; altrimenti è `parziale` (uscita 3) e i passi disponibili restano consultabili.

L’8 dicembre 2026 la configurazione di riferimento per le valutazioni scientifiche usa SigLIP2 in BF16, proiettori in FP32 e batch 1. Davide ha scelto la precisione mista per i prossimi training. Nel collaudo H100 32325 la nuova coda di padding ha ridotto tempo e memoria per passo, ma la differenza di loss supera la soglia prevista. La diagnosi 32327 non trova una coda più accurata dell'altra rispetto all'attenzione in float32. Davide ha adottato la nuova coda per i prossimi training: le ricette nuove la dichiarano col formato `limite-vl-f1/7`, mentre le config registrate restano con la coda storica dei loro run, disponibile anche come opzione per i confronti stretti. [Scheda, §27.1-27.4](docs/SCHEDA_PILOTA_1.md)

## Materiale storico

Il ramo `tesi/c3-essenziale` parte dal commit completo `081d7617dc1dfa1753b8230dd68c1411078934ba`. Conserva gli esiti umani originali dei [sintetici](revisioni/synth-v4-campione-2/risultati) e di [MAVIS](revisioni/mavis-c9-campione-1/risultati), i moduli e i rispettivi `SHA256SUMS`. Le immagini e i file JavaScript generati per alimentare le due interfacce sono nel commit di partenza. Per riaprire entrambe le revisioni offline, esportare le cartelle complete, estrarre lo ZIP e aprire il rispettivo `index.html`.

```sh
git archive --format=zip --output=../revisioni-081d761.zip 081d761 -- revisioni
```

La stessa revisione conserva i comandi storici F1c, F2 e replay, i launcher del vecchio account e gli strumenti di backup e migrazione. Per consultare un singolo file si può usare, ad esempio, `git show 081d761:docs/BACKUP_RIPRISTINO.md`. Il [protocollo scientifico](PIPELINE_ADDESTRAMENTO_LIMITE_VL.md) e la [scheda del pilota](docs/SCHEDA_PILOTA_1.md) documentano l’evoluzione delle scelte.

Il vecchio trainer a shard `scripts/train_f1.py`, con config piatte a `sources`, ripresa e checkpoint propri, è ritirato insieme agli strumenti che ne importavano le funzioni: `check_train_config`, `check_vision_padding`, `check_vision_precision`, `stream_stats`, `eval_f1_val`, `eval_f1_formulas` e `f1_error_gen`. Si leggono alla revisione `a2f4e4c`, per esempio con `git show a2f4e4c:scripts/train_f1.py`.

Sono ritirati anche i launcher delle serie architetturali e della reiniezione RMS (`slurm/f1_architetture*.sbatch` e `slurm/f1_reiniezione_rms*.sbatch`: preparazione, collaudo, diagnosi, latenza, verifica e punteggio) e il sottocomando GPU `collaudo` di `scripts/f1_architetture.py`, `scripts/f1_reiniezione_rms.py` e `scripts/f1_architetture_3.py`. Si leggono alla revisione `3a7b6b1`: `git ls-tree --name-only 3a7b6b1 slurm/` elenca i launcher, e per esempio `git show 3a7b6b1:slurm/f1_architetture_3_punteggio_cpu.sbatch` mostra quello del punteggio della serie 3.

Sono ritirati inoltre il collaudo CPU del corpus mm-1 (`scripts/f1_mm_collaudo.py` con `slurm/f1_mm_collaudo_cpu.sbatch`, job 32094) e il confronto di riproducibilità della sua preparazione (`slurm/f1_mm_riproducibilita_cpu.sbatch`, job 32096), con gli esiti nella scheda del pilota, §17.5. Si leggono alla revisione `39777e7`, per esempio con `git show 39777e7:scripts/f1_mm_collaudo.py`.

È ritirato anche il flusso misto del vecchio trainer a shard: `MixedRowStream` di `src/limite_vl/stream.py`, con campionamento pesato, buffer di mescolamento, packing, micro-batch, ripresa dallo stato dei worker e il controllo di `Source.certification` sulle sorgenti F2, e le sue fasi in `scripts/reader_smoke.py` e `scripts/manifest_check.py`, con le opzioni `--stream-batches` e `--max-len`. `stream.py` conserva sorgenti, ammissione e lettura verificata degli shard grezzi per i collaudi dei manifest; il trainer di C3 non lo usa. Si leggono alla revisione `d3fe696`, per esempio con `git show d3fe696:src/limite_vl/stream.py`. La lettura è un iteratore finito di un'epoca per worker (`epoch_samples`), coi contatori dei soli record dell'epoca; il reader continuo `SourceReader`, con `next()`, epoca, posizione e guardia dei worker senza campioni, si legge alla revisione `bed6e48`.

Sono ritirati inoltre il packing dinamico del vecchio trainer a shard, cioè `pack_first_fit` e `iter_packed_rows` di `src/limite_vl/collator.py`, che sceglievano quali esempi impacchettare in una riga, e il collaudo GPU F0 del modello VL `scripts/f0_vl_checks.py` (job 29400 e 29402). Con loro escono `llava_pretrain_example` di `src/limite_vl/data.py` e il controllo di `tests/test_vl_data.py` sul primo shard di LLaVA-Pretrain. `PackedCollator` compone ancora righe di uno o più esempi scelti dal chiamante. Si leggono alla revisione `8a05a7b`, per esempio con `git show 8a05a7b:scripts/f0_vl_checks.py`.

Per la reiniezione riscalata ([scheda del pilota](docs/SCHEDA_PILOTA_1.md), §21.6, con le rettifiche del §22.9), [scripts/f1_reiniezione_rms.py](scripts/f1_reiniezione_rms.py) non ha più sottocomandi e conserva `verifica_formula`, usata dalle verifiche dell'encoder BF16 e dell'efficienza. I sottocomandi storici `configura`, che produceva `config/runs/f1-architetture-2-rms-{C,F}.json` dalle config della serie 2, e `confronto`, che applicava la regola registrata del §21.4 alla diagnosi diretta 32131 e a quella sui checkpoint RMS, coi controlli del collaudo 32145, si leggono alla revisione `f6bc4c7`, per esempio con `git show f6bc4c7:scripts/f1_reiniezione_rms.py`.

Per le sei architetture A–F ([scheda del pilota](docs/SCHEDA_PILOTA_1.md), §§18-19), [scripts/f1_architetture.py](scripts/f1_architetture.py) non ha più sottocomandi. Conserva le funzioni diagnostiche condivise: catture e confronti di tracce, MUDD, perturbazioni dei rami, parità della cache, analisi dei passi del trainer ed esempi del lotto diagnostico. Le usano i test. Le dodici config `config/runs/f1-architetture-{1,2}-<X>.json` e i loro pesi iniziali restano registrati, e gli adapter nuovi si preparano dalla ricetta ([Preparare un adapter iniziale su CPU](#preparare-un-adapter-iniziale-su-cpu)). I sottocomandi storici `inizializza` (adapter iniziali delle sei varianti dai pesi del job 32045), `estendi` (pesi della serie 2 da quelli della serie 1, con γ = 1 e β = 0), `configura` (config delle due serie) e `scala` (ampiezza degli stati nei punti della somma, §18.5, job 32111) si leggono alla revisione `8fff3c1`, per esempio con `git show 8fff3c1:scripts/f1_architetture.py`. La diagnosi dei rami (§20, e §21 per la reiniezione riscalata), cioè `scripts/f1_architetture_diagnosi.py` coi sottocomandi `campione` e `diagnosi` e il suo test, si legge alla revisione `55816cc`. Il campione registrato dei 40 esempi del job 32127, `config/diagnosi/f1-architetture-2-rami-campione.json`, resta invariato: lo usano le verifiche dell'encoder BF16, dell'efficienza e della loss.

Per il confronto fra le sei architetture A–F ([scheda del pilota](docs/SCHEDA_PILOTA_1.md), §22), la CLI di `scripts/f1_architetture_punteggio.py` e la simulazione dei sei run si leggono alla revisione `795316a`. La versione del modulo precedente al passaggio delle metriche a [f1_valutazione.py](src/limite_vl/f1_valutazione.py) si legge alla revisione `51bd8a3`.

Per la serie 3, [scripts/f1_architetture_3.py](scripts/f1_architetture_3.py) non ha più sottocomandi e conserva le funzioni diagnostiche usate dagli script dell'encoder BF16 e dell'efficienza e dai test di BF16, efficienza e precisione mista. Gli adapter nuovi si preparano dalla ricetta ([Preparare un adapter iniziale su CPU](#preparare-un-adapter-iniziale-su-cpu)); per riprodurre le condizioni del 32194 la ricetta di riferimento usa l'adapter originale del job 32191. I sottocomandi storici `inizializza` e `configura`, che convertivano i pesi del passo zero del job 32112 e le config della serie 2 nei pesi e nelle config di C3 e F3, si leggono alla revisione `e70b5d6`, per esempio con `git show e70b5d6:scripts/f1_architetture_3.py`. La revisione `5947968` conserva i sottocomandi ritirati `verifica` e `punteggio`, le regole di scelta e le simulazioni dei quattro run C3, F3, C2 e F2. Per consultare lo script si può usare `git show 5947968:scripts/f1_architetture_3.py`. Il punteggio storico del job 32224 resta associato alla revisione `84693c7` ([scheda del pilota](docs/SCHEDA_PILOTA_1.md), §23.9).

Le due CLI di latenza ritirate si leggono con `git show b1f80aa:scripts/f1_architetture_latenza.py` (A–F) e `git show b1f80aa:scripts/f1_architetture_3_latenza.py` (C2/F2/C3/F3). [f1_architetture_latenza.py](scripts/f1_architetture_latenza.py) conserva le funzioni di misura condivise da BF16 ed efficienza.

È ritirato il punteggio del primo run F1 col confronto col run 31912 (`scripts/f1_punteggio.py` con `slurm/f1_valutazione_cpu.sbatch`, scheda del pilota, §11): `scripts/f1_punteggio.py` è ora l'ingresso della valutazione di un run e il launcher è `slurm/evaluate.sbatch`. La versione precedente si legge alla revisione `63fb554`, per esempio con `git show 63fb554:scripts/f1_punteggio.py`.

È ritirato anche il confronto fra le due code di padding del collator ([scheda del pilota](docs/SCHEDA_PILOTA_1.md), §27, job 32324-32327): `scripts/f1_coda.py` coi sottocomandi `verifica`, `collaudo` e `diagnosi`, il protocollo `src/limite_vl/f1_coda.py`, `tests/test_f1_coda.py` coi collaudi simulati e i launcher `slurm/f1_coda_*.sbatch`. Si leggono alla revisione `333a418`, per esempio con `git show 333a418:scripts/f1_coda.py`. Le due code restano nel [collator](src/limite_vl/collator.py) e nel trainer; [tests/test_f1_precisione_mista.py](tests/test_f1_precisione_mista.py) verifica che, con la stessa gestione della GQA, diano la stessa loss e gli stessi gradienti.

Sono ritirati anche i collaudi d'integrazione della precisione mista e dell'accumulo nel trainer operativo ([scheda del pilota](docs/SCHEDA_PILOTA_1.md), §§26.5-26.6): i sottocomandi `integrazione-prepara` e `integrazione-confronto` di `scripts/f1_precisione_mista.py`, le regole e le tolleranze dei confronti in `src/limite_vl/f1_precisione_mista.py`, i launcher `slurm/f1_precisione_mista_integrazione_cpu.sbatch` e `slurm/f1_precisione_mista_interrompi_cpu.sbatch` e le simulazioni di `tests/test_ricetta.py` e `tests/test_accumulo.py`. Si leggono alla revisione `8033ff2`, per esempio con `git show 8033ff2:slurm/f1_precisione_mista_integrazione_cpu.sbatch`. Le ricette dei collaudi restano in `config/runs/`; precisione mista e accumulo restano nel trainer, verificati da `tests/test_ricetta.py` e `tests/test_accumulo.py`.

Sono ritirati anche i sottocomandi `verifica` e `collaudo` della precisione mista e del batch ([scheda del pilota](docs/SCHEDA_PILOTA_1.md), §26, job 32263 e 32264): `scripts/f1_precisione_mista.py`, il protocollo `src/limite_vl/f1_precisione_mista.py`, i launcher `slurm/f1_precisione_mista_verifica_cpu.sbatch` e `slurm/f1_precisione_mista_collaudo.sbatch`, le letture e il collaudo simulato di `tests/test_f1_precisione_mista.py`, con la variabile `LIMITE_SALTA_COLLAUDI_SIMULATI`. L'ultima revisione che li contiene è `7ce1d4b`, per esempio con `git show 7ce1d4b:scripts/f1_precisione_mista.py`. [tests/test_f1_precisione_mista.py](tests/test_f1_precisione_mista.py) verifica i prodotti bf16 dei proiettori con pesi master float32 e le due code a parità di GQA.
