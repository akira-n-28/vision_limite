#!/usr/bin/env bash
# Preparazione CPU del corpus zero-1 per mm-1 (docs/SCHEDA_PILOTA_1.md §§14, 17).
# Dopo i test, prepara il mix, verifica gli elenchi e copia i pacchetti di valutazione.
# Uscite in data/f1/zero-1 e data/f1/zero-1-chiave. Il riservato resta chiuso.
#SBATCH --job-name=lvl-f1z-prep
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
for t in tests/test_elenco.py tests/test_f1_zero.py tests/test_lettere.py; do
  if ! srun "$RUN_PYTHON" -B "$t"; then
    ledger_note failed "Preparazione zero-1: $t fallito"
    exit 1
  fi
done
out="$DATA_ROOT/f1/zero-1"
key="$DATA_ROOT/f1/zero-1-chiave"
if srun "$RUN_PYTHON" -u -B scripts/f1_zero.py prepara --insiemi "$DATA_ROOT/pilota-1/insiemi-1" \
     --chiave-pilota "$DATA_ROOT/pilota-1/insiemi-1-chiave" --f1 "$DATA_ROOT/f1/proiettore-1" \
     --f1-chiave "$DATA_ROOT/f1/proiettore-1-chiave" --continuazione "$DATA_ROOT/f1/continuazione-1" \
     --continuazione-chiave "$DATA_ROOT/f1/continuazione-1-chiave" --out "$out" --chiave "$key"; then
  ledger_note ok "Preparazione zero-1: test superati, mix e pacchetti -> $out, chiavi -> $key"
else
  ledger_note failed "Preparazione zero-1 fallita -> $out"
  exit 1
fi
