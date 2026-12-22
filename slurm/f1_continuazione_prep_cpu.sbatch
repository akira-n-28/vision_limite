#!/usr/bin/env bash
# Preparazione CPU del corpus continuazione-1 per zero-1 (scheda del pilota, §12.3).
# Verifica le coppie con le lettere scambiate e prepara il mix da 8.000 esposizioni.
# Dati e chiavi separati. Il riservato resta chiuso.
#SBATCH --job-name=lvl-f1c-prep
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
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
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
if ! srun "$RUN_PYTHON" -B tests/test_lettere.py; then
  ledger_note failed "Preparazione continuazione-1: tests/test_lettere.py fallito"
  exit 1
fi
dati="$DATA_ROOT/f1/continuazione-1"
chiave="$DATA_ROOT/f1/continuazione-1-chiave"
if srun "$RUN_PYTHON" -u -B scripts/f1_continuazione.py prepara --insiemi "$DATA_ROOT/pilota-1/insiemi-1" \
     --chiave-pilota "$DATA_ROOT/pilota-1/insiemi-1-chiave" --f1 "$DATA_ROOT/f1/proiettore-1" \
     --f1-chiave "$DATA_ROOT/f1/proiettore-1-chiave" --out "$dati" --chiave "$chiave"; then
  ledger_note ok "Preparazione continuazione-1: test superato, mix e pacchetti -> $dati, chiavi -> $chiave"
else
  ledger_note failed "Preparazione continuazione-1 fallita -> $dati"
  exit 1
fi
