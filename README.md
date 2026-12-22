# Limite-VL

Quanto aiuta l’immagine Violetto 1B nella matematica, e a quale costo? Il riferimento di correttezza è **C3 su mm-1, job 32194, passo 3.605**. SigLIP2 SO400M NaFlex e Violetto restano congelati. Il proiettore principale legge il blocco visivo 24. I rami dai blocchi 8 e 16 reiniettano le informazioni dopo il primo e il secondo blocco del decoder. Architettura definitiva e training principale restano aperti. Il confronto delle due loss si è chiuso al passo 2.000.

Per un run usa un solo [JSON](config/runs/README.md). Il [manifest del corpus](scripts/f1_mm.py) identifica i dati, il [piano](src/limite_vl/piano.py) ne fissa ordine e lotti, la [ricetta](src/limite_vl/ricetta.py) li collega al modello e al training. Le varianti supportate condividono [caricamento](src/limite_vl/caricamento.py), [trainer](scripts/pilota1_addestramento.py), valutazione e launcher.

## Dati e ambiente

Gli esempi si riferiscono a job autorizzati su Lagrange. Segui [le regole del cluster](CLAUDE.md) e la [guida all’ambiente](env/README.md). Dalla radice del progetto carica `source config/paths.env`. Snapshot, shard e checkpoint sono locali al cluster. I programmi di calcolo girano nei job offline.

Riusa il corpus verificato. Per prepararlo servono gli originali, i manifest di ammissione e cartelle di uscita nuove. Attendi e controlla ogni esito prima di passare allo stadio dipendente.

| Stadio | Comando CPU |
| --- | --- |
| Sviluppo del pilota, da escludere dagli insiemi | `sbatch slurm/pilota1_sviluppo.sbatch` |
| Insiemi e chiave separata | `sbatch slurm/pilota1_insiemi.sbatch` |
| proiettore-1 da synth-v4-candidato-3 e insiemi | `sbatch slurm/f1_preparazione_cpu.sbatch` |
| continuazione-1 da proiettore-1 | `sbatch slurm/f1_mix_cpu.sbatch continuazione-1` |
| zero-1 da proiettore-1 e continuazione-1 | `sbatch slurm/f1_mix_cpu.sbatch zero-1` |
| Campione MM | `sbatch slurm/campioni_cpu.sbatch campione` |
| Verifica del supplemento già revisionato | `sbatch slurm/campioni_cpu.sbatch supplemento "$DATA_ROOT/supplemento-indipendente/753af13"` |
| mm-1 da zero-1, campione MM e supplemento | `sbatch slurm/f1_mm_prep_cpu.sbatch` |

L’ultimo launcher legge esplicitamente le uscite **32078 e 32090**, i PNG del supplemento, gli insiemi, il pannello v3 e OCRBench. I nuovi job scrivono in cartelle proprie. Controlla percorsi e impronte prima di usare un corpus.

## Inizializzazione, verifica e ripresa

La [ricetta di riferimento](config/runs/c3-mm1-riferimento-32194.json) identifica l’adapter del 32191 con `percorso`, `sha256` e `origine`. Con un adapter identificato passa direttamente alla verifica. Per inizializzare nuovi pesi, l’esempio presuppone una ricetta approvata `config/runs/prova.json`, con nome `prova`, destinazione `${OUTPUT_ROOT}/runs/prova` e solo `{"seme": 0}` in `modello.adapter_iniziale`. Il seme da solo non ricrea i pesi storici.

```sh
sbatch slurm/train_inizializza_cpu.sbatch config/runs/prova.json
# A inizializzazione riuscita, usa la ricetta definitiva indicata nel log.
ricetta="$OUTPUT_ROOT/iniziali/prova/ricetta.json"
sbatch slurm/train_verifica_cpu.sbatch "$ricetta"
# Dopo la verifica conforme
sbatch slurm/train.sbatch "$ricetta"
```

La verifica CPU controlla anche il piano e si ferma prima di CUDA. Per **riprendere**, ripeti `sbatch slurm/train.sbatch "$ricetta"` a job fermo. Il trainer confronta ricetta, config, piano e coppie consumate fino al checkpoint. Un altro scrittore attivo causa l’uscita 4. Una modifica del piano o del training richiede una nuova destinazione.

## Inferenza e valutazione

Per predizioni cieche, questa è la riga da usare **dentro un launcher GPU** dopo il prologo. Il checkpoint predefinito è l’ultimo. Usa `--checkpoint NOME` per sceglierlo, `--solo-id FILE` per un sottoinsieme e `--neutre` per immagini bianche di uguale risoluzione.

```sh
srun "$RUN_PYTHON" -B scripts/pilota1_addestramento.py predici --run "$OUTPUT_ROOT/runs/prova" \
  --insiemi "$DATA_ROOT/pilota-1/insiemi-1" --insieme sviluppo --out "$OUTPUT_ROOT/sviluppo-$SLURM_JOB_ID.jsonl"
```

Per un pacchetto diagnostico usa `--pacchetto DIR` al posto di entrambi gli argomenti degli insiemi, senza `--neutre`. Tieni separate le chiavi. Il riservato resta chiuso. Per un file di predizioni usa il punteggio [del pilota](scripts/pilota1_punteggio.py) o [MM](scripts/f1_mm_punteggio.py) secondo il formato.

Per [valutare l’intero run](src/limite_vl/valutazione_run.py) dai suoi registri, fornisci le chiavi in un job CPU. La chiave del pilota serve solo se il run ne valuta lo sviluppo.

```sh
sbatch slurm/evaluate.sbatch "$OUTPUT_ROOT/runs/prova" --chiave "$DATA_ROOT/f1/mm-1-chiave" \
  --chiave-pilota "$DATA_ROOT/pilota-1/insiemi-1-chiave"
```

Leggi `valutazione.json` e `per_id.jsonl` nella nuova cartella di valutazione. L’uscita 0 indica completezza, la 3 una valutazione parziale. Controlla mancanze e discordanze prima dei confronti appaiati. Il primario richiede tutti i suoi pacchetti.

## Prove e storico

```sh
sbatch slurm/tests_cpu.sbatch tests/test_reader_manifest.py tests/test_ricetta.py
sbatch slurm/tests_cpu.sbatch --asset tests/test_f1_data.py
sbatch slurm/tests_cpu.sbatch --estesi tests/test_normuon.py
```

Senza file il launcher seleziona tutti i `tests/test_*.py`. Di base esegue le prove ridotte. `--asset` richiede gli originali locali, `--estesi` include verifiche più costose. Le opzioni si possono combinare. In locale i test interessati leggono rispettivamente `LIMITE_TEST_ASSET=1` e `LIMITE_TEST_ESTESI=1`.

Per protocolli e misure consulta la [scheda](docs/SCHEDA_PILOTA_1.md) e il [ledger](runs/ledger.tsv). Per il 32194 il comando effettivo è in `git show 8f8a87e:slurm/f1_architetture_3_run.sbatch`, variante C. Il file era ancora identico a `e295126`, ultima versione prima del ritiro. Per la vecchia pipeline consulta `9d977b6`, per lo stato precedente a questo consolidamento `9d2341e`. Le proposte della pipeline e gli audit storici non autorizzano nuove ammissioni o nuovi run.
