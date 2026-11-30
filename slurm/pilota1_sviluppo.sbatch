#!/usr/bin/env bash
# Insieme di sviluppo del primo pilota visivo (scripts/pilota1_sviluppo.py; docs/SCHEDA_PILOTA_1.md sul branch
# claude/pilota-1): coppie con la stessa domanda e risposte aperte diverse per quadrant, coords e intersections (10 per
# compito, salvo --coppie), verificate contro il disegno. Prima i test di tests/test_pilota1.py: se falliscono non si
# genera nulla. Solo CPU. Uscite in data/pilota-1/sviluppo-1 (cartella nuova).
#SBATCH --job-name=lvl-pilota1-dev
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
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
# disegno con matplotlib: configurazione e cache dei font dentro il progetto, come in slurm/tests_cpu.sbatch
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

out="$DATA_ROOT/pilota-1/sviluppo-1"
if ! srun "$RUN_PYTHON" -B tests/test_pilota1.py; then
  ledger_note failed "pilota 1, insieme di sviluppo: tests/test_pilota1.py fallito, nessuna scena generata"
  exit 1
fi
if srun "$RUN_PYTHON" -u -B scripts/pilota1_sviluppo.py --out "$out" "$@"; then
  ledger_note ok "pilota 1, insieme di sviluppo -> $out (manifest.json, esiti.json, scene.tsv, tavola.png)"
else
  ledger_note failed "pilota 1, insieme di sviluppo: controllo fallito o coppie mancanti -> $out"
  exit 1
fi
