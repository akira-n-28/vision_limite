#!/usr/bin/env bash
# Insiemi del pilota con chiavi separate ed esclusione dello sviluppo precedente.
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
# disegno con matplotlib: configurazione e cache dei font dentro il progetto; file temporanei nella cache
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib" TMPDIR="$CACHE_ROOT/tmp/$SLURM_JOB_ID"
mkdir -p "$MPLCONFIGDIR" "$TMPDIR"
trap 'rm -rf -- "$TMPDIR"' EXIT
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

out="$DATA_ROOT/pilota-1/insiemi-1"
key="$DATA_ROOT/pilota-1/insiemi-1-chiave"
if srun "$RUN_PYTHON" -u -B scripts/pilota1_insiemi.py --out "$out" --chiave "$key" "$@"; then
  ledger_note ok "pilota 1, insiemi per i tre encoder -> $out (manifest.json, coppie.jsonl, png/, valutazione/) e chiave in $key"
else
  ledger_note failed "pilota 1, insiemi per i tre encoder: controllo fallito -> $out"
  exit 1
fi
