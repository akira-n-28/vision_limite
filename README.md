# Limite-VL · C3

Limite-VL studia quanto un’interfaccia visiva addestrabile permetta a Violetto 1B di leggere e confrontare figure matematiche, grafici, formule e pagine. In C3 l’encoder SigLIP2 SO400M NaFlex e Violetto restano congelati. Il proiettore principale legge il blocco visivo 24. Due proiettori ausiliari leggono i blocchi 8 e 16 e reiniettano le feature dopo i primi due blocchi del decoder.

## Dove iniziare

| Per lavorare su | Riferimenti |
| --- | --- |
| Modello e ingresso visivo | [Modello](src/limite_vl/modeling.py), [preparazione delle immagini](src/limite_vl/processing.py), [collator](src/limite_vl/collator.py), [caricamento di C3 e del processore](src/limite_vl/caricamento.py) comune a trainer e inferenza, [riferimento C3 delle valutazioni](src/limite_vl/riferimento_c3.py) (32194, passo 3.605) |
| Training C3 | Ingresso unico: `sbatch slurm/train.sbatch config/runs/<run>.json`, con la [ricetta](src/limite_vl/ricetta.py) del run, il [piano di consumo](src/limite_vl/piano.py) e la verifica CPU [`slurm/train_verifica_cpu.sbatch`](slurm/train_verifica_cpu.sbatch); [ricetta di riferimento del run 32194](config/runs/c3-mm1-riferimento-32194.json) per il [trainer](scripts/pilota1_addestramento.py). Storico: [config registrata del 32194](config/runs/f1-architetture-3-C.json); il launcher della serie 3, variante `C`, è ritirato dalla punta del ramo: `git show 8f8a87e:slurm/f1_architetture_3_run.sbatch` |
| Dati e valutazione | [Preparazione del mix](scripts/f1_mm.py), [supplemento esterno](scripts/supplemento_indipendente.py), [specifiche dei dati](docs/specs/README.md), pilota di [algebra dal grafico](scripts/algebra_grafico.py) con [generatore](src/limite_vl/algebra_grafico.py) e [correttore](src/limite_vl/algebra_grafico_correttore.py). Il punteggio della serie 3 (`punteggio` di [`scripts/f1_architetture_3.py`](scripts/f1_architetture_3.py)) resta legato agli artefatti dei job 32109 e 32171; il consolidamento della valutazione è un incarico successivo |
| Risultati e decisioni | [Scheda del pilota](docs/SCHEDA_PILOTA_1.md), §§23–28 per C3, e [registro dei job](runs/ledger.tsv) per risalire al run e agli artefatti |
| Ambiente e controlli | [Ambiente Python](env/README.md), [percorsi su Lagrange](config/paths.env), [test](tests), [launcher dei test mirati](slurm/tests_cpu.sbatch) |

Un training nuovo parte da una ricetta `limite-vl-ricetta/1`, un JSON per run con modello e adapter iniziale, corpus, piano di consumo, addestramento, valutazioni e destinazione sotto `outputs/runs/`; batch e seme si cambiano nella sola ricetta. La verifica CPU attraversa gli stessi controlli e lo stesso piano dell'avvio e si ferma prima di CUDA. Il launcher del 32194 documenta ambiente, dati e adapter iniziale del run storico; con il sottocomando `addestra --config` che invocava, si legge alla revisione eseguita dal job, `8f8a87e`, ed è rimasto invariato fino a `e295126`. Gli snapshot, gli shard e i checkpoint utilizzati dai job si trovano su Lagrange. Per replicare una misura storica, la scheda e il registro indicano la revisione del codice effettivamente eseguita.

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

È ritirato anche il flusso misto del vecchio trainer a shard: `MixedRowStream` di `src/limite_vl/stream.py`, con campionamento pesato, buffer di mescolamento, packing, micro-batch, ripresa dallo stato dei worker e il controllo di `Source.certification` sulle sorgenti F2, e le sue fasi in `scripts/reader_smoke.py` e `scripts/manifest_check.py`, con le opzioni `--stream-batches` e `--max-len`. `stream.py` conserva sorgenti, ammissione e lettura verificata degli shard grezzi per i collaudi dei manifest; il trainer di C3 non lo usa. Si leggono alla revisione `d3fe696`, per esempio con `git show d3fe696:src/limite_vl/stream.py`.
