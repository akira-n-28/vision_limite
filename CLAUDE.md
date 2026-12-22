# Limite-VL · Sviluppo C3

Lavora dal punto d’ingresso indicato nel [README](README.md). Per protocolli, scelte e misure usa la sola sezione pertinente della [scheda del pilota](docs/SCHEDA_PILOTA_1.md). Le ricette dei run e il [ledger](runs/ledger.tsv) identificano configurazione, revisione e job.

Per ogni nuovo run usa una ricetta JSON e riusa il trainer, la valutazione e i launcher comuni. Per le opzioni già supportate basta la ricetta. Evita di importare catene di vecchi collaudi. Verifica la logica con un caso dall’esito noto e prova l’ingresso normale su un piccolo input reale prima della prova estesa. Identifica commit, dati e configurazione nella consegna. Per nuovi dati documenta gold, split, provenienza e licenze compatibili con la pubblicazione di tesi, codice e pesi.

## Per un incarico su Lagrange

Prima di operare sul cluster leggi la [guida Lagrange](LAGRANGE.md). Verifica host `lagrangectl`, account `lebone`, radice del progetto, branch e modifiche locali. Controlla la coda e le ultime righe del ledger prima di inviare o riprendere un job. Carica `config/paths.env`. Mantieni la stessa revisione per i job in coda o in esecuzione.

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

Per dettagli tecnici precedenti sul decoder, formati di risposta, sorgenti dati, ambiente o backup, consulta la sezione pertinente della guida completa con `git show e8b85c0:CLAUDE.md`.
