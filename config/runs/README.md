# Config dei run

**Ricette dell'ingresso unico** (formato `limite-vl-ricetta/1`, [schema](../../src/limite_vl/ricetta.py)). Un JSON per
run, lanciato con `sbatch slurm/train.sbatch config/runs/<run>.json` dopo la verifica CPU
`sbatch slurm/train_verifica_cpu.sbatch config/runs/<run>.json`. Identifica modello e adapter iniziale, corpus (cartella
e sha256 del manifest), piano di consumo (seme, epoche, esempi per passo ed esempi per riga), addestramento, valutazioni
e destinazione sotto `${OUTPUT_ROOT}/runs/`; i percorsi usano le radici di `config/paths.env`. Il trainer la traduce
nella config piatta `limite-vl-f1/7` e registra nella destinazione ricetta, config e piano (`piano.tsv`, nel formato di
`consumati.tsv`). Un cambio di batch o seme si fa nella sola ricetta, con una destinazione nuova: una destinazione
esistente si riprende solo con ricetta, config e piano uguali e con `consumati.tsv` uguale al piano, coppia per coppia,
fino all'ultimo checkpoint. Un solo job scrive in una destinazione (lock `.<nome>.lock` accanto alla destinazione): un
secondo job esce con 4 prima di scrivere. Per confrontare il piano con un run già eseguito la verifica vuole il criterio:
`sbatch slurm/train_verifica_cpu.sbatch config/runs/<run>.json <consumati.tsv> coppie` per riprodurlo (ogni coppia
uguale), `... sequenza` per gli stessi ID con un altro batch (confini dei lotti diversi). Il campo facoltativo
`addestramento.diagnostica_tensori_ogni_passi` fissa la cadenza delle statistiche per tensore di `passi.jsonl` (norme dei
gradienti e degli aggiornamenti): assente o 1 a ogni passo, come nei run registrati, 0 mai, N ogni N passi completati
del piano, anche dopo una ripresa; nei passi senza misura i quattro campi valgono null. Il risultato dell'addestramento
non cambia; il campo dichiarato entra nella ricetta e nella config registrate. La precisione mista del collaudo 32264
(scheda §26) si sceglie con i due campi del modello, `"vision_precision": "bf16"` e `"prodotti_proiettori": "bf16"`:
SigLIP2 congelato in BF16 e prodotti bf16 di fc1 e fc2 del proiettore principale e dei rami, con pesi master, bias,
accumulo e uscita float32. Richiede `"generazione_batch": 1`: le valutazioni del run usano l'encoder BF16, i prodotti
fp32 dei proiettori e batch 1, poi il training riprende coi prodotti bf16. `"prodotti_proiettori": "fp32"` resta il
percorso storico e non entra nella config del trainer, quindi le ricette storiche e le loro destinazioni non cambiano.
Il campo facoltativo `addestramento.esempi_per_microbatch` (scheda §26.6) divide il batch effettivo
`piano.esempi_per_passo` in microbatch ordinati per lunghezza, col proprio padding e un backward pesato sui token
supervisionati, e fa un solo aggiornamento per lotto: per 32/16 `"esempi_per_passo": 32` nel piano e
`"esempi_per_microbatch": 16` in `addestramento` (divisore di `esempi_per_passo`, minore di esso). Senza campo resta il
forward unico del lotto, e le ricette e le destinazioni registrate non cambiano.

Con `sbatch slurm/train.sbatch config/runs/<run>.json --fino-al-passo 500` il tentativo termina con un checkpoint
dopo 500 aggiornamenti complessivi. Dal checkpoint 300 ne esegue altri 200. Al passo 500 può completare una
valutazione prevista e interrotta senza aggiornare i pesi. Il limite deve essere un intero positivo compreso fra
il passo già raggiunto e la fine del piano. Vale per il solo tentativo e lascia invariati ricetta, piano e scheduler.
Un prefisso conforme termina con successo e `completo=false`. La valutazione finale resta alla fine del piano.
Per proseguire usare la stessa ricetta con un limite maggiore o senza limite per completare il run.

Il campo obbligatorio `addestramento.loss` della ricetta ammette `"chunked_ce"` (scelta storica) e
`"supervised_chunked_ce"` (sperimentale). La seconda applica la testa di Violetto solo alle posizioni che predicono
una label valida. Entrambe usano la media sui token supervisionati, anche con accumulo. In `config.json` la chiave
`loss` compare solo per `"supervised_chunked_ce"`. Se manca, il trainer usa `chunked_ce`. Per cambiare loss occorre
una destinazione nuova. La ripresa verifica la ricetta e la config registrate prima di toccare i checkpoint e i registri.

- `c3-mm1-riferimento-32194.json`: la ricetta effettiva del run 32194 (C3 su mm-1) per il confronto stretto col trainer
  storico, con la coda STORICA esplicita; la sua config del trainer è quella registrata qui sotto salvo formato e coda.
  Non è la ricetta del training principale F1 (batch, learning rate, warmup e mix da decidere; coda NUOVA).
- `c3-mm1-mista-collaudo.json`: collaudo dell'integrazione della precisione mista (scheda §26.5), la ricetta del 32194
  con i due campi in bf16, valutazioni ridotte e una destinazione propria, che riparte dallo stato del passo 3.500 del
  32194 (`sbatch slurm/f1_precisione_mista_integrazione_cpu.sbatch prepara`, poi `slurm/train.sbatch`). Non è una
  ricetta di training.
- `c3-mm1-mista-ripresa.json`: la stessa ricetta con un'altra destinazione, per la ripresa durante la valutazione del
  passo 3.501 (`prepara` con questa ricetta, poi `slurm/train.sbatch` e `slurm/f1_precisione_mista_interrompi_cpu.sbatch`
  con una dipendenza «after» dal job GPU). Non è una ricetta di training.
- `c3-mm1-mista-b32a-collaudo.json`: collaudo del batch effettivo 32 in microbatch da 16 (scheda §26.6), la ricetta del
  collaudo misto con 32 esempi per passo e `esempi_per_microbatch` 16; riparte dallo stato del passo 3.500 del 32194
  come passo 1.750 del piano a 32 (`prepara` con questa ricetta, poi `slurm/train.sbatch` e `confronto`). Non è una
  ricetta di training.
  I due launcher citati qui sopra, coi sottocomandi `integrazione-prepara` e `integrazione-confronto` di
  `scripts/f1_precisione_mista.py`, sono ritirati: si leggono alla revisione `8033ff2`.

**Config registrate** (formati del trainer, lanciate dai launcher storici col sottocomando `addestra --config`, ritirati dopo la revisione `e295126`: `git show e295126:slurm/<launcher>`). La [configurazione C3](f1-architetture-3-C.json)
identifica la ricetta del run 32194. La cartella conserva anche le configurazioni dei confronti precedenti. Gli esiti sono nella [scheda del pilota](../../docs/SCHEDA_PILOTA_1.md). Per le ricette precedenti alla migrazione del 28 ottobre, l’elenco con gli hash si consulta con `git show 081d761:archive/pipeline-precedente/MOVES.tsv`.

Le config registrate usano formati precedenti a `limite-vl-f1/7` e quindi la coda di padding STORICA del collator,
quella dei loro run; una ricetta nuova dichiara `coda` col formato `limite-vl-f1/7` (scheda §27.4).

Una config entra qui solo quando sono implementati e collaudati il manifest dei dati, il trainer e i contratti che
usa (`docs/F0_IMPLEMENTATION_PLAN.md`) e l'utente ha approvato dati, architettura e budget del run. Una config di
prova di un collaudo F0 dichiara nel campo `notes` che non è una ricetta di training.

Config di collaudo presenti, nessuna è una ricetta:
- `f0-c7-reader-unimer-mavis.json`: le sorgenti di UniMER (formule e righe ritagliate) e di MAVIS coi manifest candidati
  identificati dal loro sha256, per lo smoke test di C7 (`scripts/reader_smoke.py`, `slurm/reader_smoke.sbatch`).
- `f0-c7-reader-pixmo.json`: la sorgente di PixMo-Cap col manifest candidato, per lo smoke test del reader
  (`slurm/pixmo_manifest.sbatch lettore`).
- `f0-c7-reader-synth.json`: le quattro sorgenti dei sintetici v4 (train, dev, test, coppie) con `synth-v4-candidato-3`
  identificato dal suo sha256, per la verifica del reader col filtro delle domande (`scripts/manifest_check.py --config`,
  `slurm/synth_qa_policy.sbatch verifica`; S2 §2.14).

Ricette approvate:
- `pilota1-confronto-1-siglip2.json`, `pilota1-confronto-1-kanana-medium.json`, `pilota1-confronto-1-kanana-tiny.json`:
  i tre addestramenti comparativi del pilota 1 (`scripts/pilota1_addestramento.py`, formato `pilota1-addestramento/1`),
  identici salvo l'encoder. Configurazione proposta nella scheda §8 dopo il collaudo GPU (job 31907) e approvata da
  Davide il 2026-12-01 col protocollo di valutazione (scheda §8); lanciati da `slurm/pilota1_run.sbatch <encoder>`
  (ritirato, a `e295126`).
- `f1-livello-1-ultimo.json`, `f1-livello-1-penultimo.json`, `f1-livello-1-terzultimo.json`: il confronto F1 fra livelli
  di SigLIP2 (scheda §15, formato `limite-vl-f1/3`), identici salvo `vision_feature_block` (26, 25 e 24), con la ricetta
  del run 31992 e i pesi iniziali comuni di `outputs/f1-livello-1/iniziale` (sha256 registrato dopo il job di
  inizializzazione). Approvati da Davide il 2026-12-02; lanciati da `slurm/f1_livello_run.sbatch <ramo>`
  (ritirato, a `e295126`).
