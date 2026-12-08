# Config dei run

La [configurazione C3](f1-architetture-3-C.json) identifica la ricetta del run 32194. La cartella conserva anche le configurazioni dei confronti precedenti. Gli esiti sono nella [scheda del pilota](../../docs/SCHEDA_PILOTA_1.md). Per le ricette precedenti alla migrazione del 28 ottobre, l’elenco con gli hash si consulta con `git show 081d761:archive/pipeline-precedente/MOVES.tsv`.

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
  Davide il 2026-12-01 col protocollo di valutazione (scheda §8); lanciati da `slurm/pilota1_run.sbatch <encoder>`.
- `f1-livello-1-ultimo.json`, `f1-livello-1-penultimo.json`, `f1-livello-1-terzultimo.json`: il confronto F1 fra livelli
  di SigLIP2 (scheda §15, formato `limite-vl-f1/3`), identici salvo `vision_feature_block` (26, 25 e 24), con la ricetta
  del run 31992 e i pesi iniziali comuni di `outputs/f1-livello-1/iniziale` (sha256 registrato dopo il job di
  inizializzazione). Approvati da Davide il 2026-12-02; lanciati da `slurm/f1_livello_run.sbatch <ramo>`.
