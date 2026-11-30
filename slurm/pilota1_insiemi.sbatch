#!/usr/bin/env bash
# Insiemi del pilota 1 per il confronto dei tre encoder (scripts/pilota1_insiemi.py; docs/SCHEDA_PILOTA_1.md §§7-8):
# addestramento, sviluppo nuovo e riservato per quadrant, coords e intersections dal generatore v4, con separazione per
# geometria da corpus v4, dev di candidato-3 e insieme di sviluppo del job 31850. Prima i test del correttore, del
# generatore degli insiemi e delle coppie (tests/test_pilota1_correttore.py, tests/test_pilota1_insiemi.py,
# tests/test_pilota1.py): se falliscono non si genera nulla. Solo CPU. Uscite in data/pilota-1/insiemi-1 e chiave in
# data/pilota-1/insiemi-1-chiave (cartelle nuove).
#SBATCH --job-name=lvl-p1-insiemi
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=-
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
# disegno con matplotlib: configurazione e cache dei font dentro il progetto; file temporanei dei test nella cache
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib" TMPDIR="$CACHE_ROOT/tmp/$SLURM_JOB_ID"
mkdir -p "$MPLCONFIGDIR" "$TMPDIR"
trap 'rm -rf -- "$TMPDIR"' EXIT
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

out="$DATA_ROOT/pilota-1/insiemi-1"
key="$DATA_ROOT/pilota-1/insiemi-1-chiave"
for t in tests/test_pilota1_correttore.py tests/test_pilota1_insiemi.py tests/test_pilota1.py; do
  if ! srun "$RUN_PYTHON" -B "$t"; then
    ledger_note failed "pilota 1, insiemi per i tre encoder: $t fallito, nessun insieme generato"
    exit 1
  fi
done
if srun "$RUN_PYTHON" -u -B scripts/pilota1_insiemi.py --out "$out" --chiave "$key" "$@"; then
  ledger_note ok "pilota 1, insiemi per i tre encoder -> $out (manifest.json, coppie.jsonl, png/, valutazione/) e chiave in $key"
else
  ledger_note failed "pilota 1, insiemi per i tre encoder: controllo fallito -> $out"
  exit 1
fi
