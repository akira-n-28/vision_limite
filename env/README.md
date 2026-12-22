# Ambienti offline su Lagrange

Il progetto vive in `/home/lebone/vision_limite`. Usare i file registrati del rispettivo ambiente e i percorsi di `config/paths.env`. I template CUDA sono riferimenti storici. Non sostituire i lock per ripristinare un ambiente.

| ENV_NAME | Uso | Progetto e lock | Manifest in downloads/manifests | Build e link in venvs |
| --- | --- | --- | --- | --- |
| main (default) | Training e serving con torch, vLLM e plugin Violetto | env | wheels.tsv | build-<jobid>, current |
| evals | Client della valutazione testuale senza torch o vLLM | env-evals | wheels-evals.tsv | evals-build-<jobid>, evals-current |

Sul frontend seguire le regole in [CLAUDE.md](../CLAUDE.md). Eseguire un passo alla volta, attendere il completamento e controllare il log prima del successivo. Per il client anteporre `ENV_NAME=evals` a ogni comando.

```bash
scripts/setup_env.sh status
scripts/setup_env.sh uv
SKIP_RESOLVE=1 scripts/setup_env.sh lock
scripts/setup_env.sh wheels
scripts/setup_env.sh install
```

- Se uv manca, il passo `uv` usa il kit per il tarball e il file SHA-256. Il job CPU `env_install.sbatch` con `ENV_MODE=uv` verifica il digest prima di estrarre. Non richiede ancora lock o wheel. Con entrambi i file già disponibili si può inviare direttamente quel job con `ENV_MODE=uv sbatch slurm/env_install.sbatch`.
- `SKIP_RESOLVE=1` genera il manifest delle wheel dal lock esistente. Una nuova risoluzione, quando autorizzata, passa solo per `scripts/setup_env.sh lock` sotto `guarded_run.sh`. Rispettare gli arresti per memoria.
- `wheels` avvia i trasferimenti in serie. Per verificare gli hash dei file usare `sbatch slurm/verify_hashes.sbatch downloads/manifests/wheels.tsv` o il manifest evals corrispondente.
- `install` invia il job CPU offline. La build è nuova e i link restano invariati. Prima di adottarla controllare log, freeze, import e autorizzazione. Il collaudo delle librerie CUDA richiede un job GPU separato.
