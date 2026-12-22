#!/usr/bin/env bash
# Uso con un solo stadio, continuazione-1 oppure zero-1.
#SBATCH --job-name=lvl-f1-mix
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
[[ $# == 1 ]] || exit 2
case "$1" in
  continuazione-1) script=f1_continuazione ;;
  zero-1) script=f1_zero ;;
  *) echo "Uso: $0 continuazione-1|zero-1" >&2; exit 2 ;;
esac
export SEED=0 CONFIG_PATH=-
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
out="$DATA_ROOT/f1/$1"
set -- "scripts/$script.py" prepara --insiemi "$DATA_ROOT/pilota-1/insiemi-1" \
  --chiave-pilota "$DATA_ROOT/pilota-1/insiemi-1-chiave" --f1 "$DATA_ROOT/f1/proiettore-1" \
  --f1-chiave "$DATA_ROOT/f1/proiettore-1-chiave"
if [[ $script == f1_zero ]]; then
  set -- "$@" --continuazione "$DATA_ROOT/f1/continuazione-1" --continuazione-chiave "$DATA_ROOT/f1/continuazione-1-chiave"
fi
if srun "$RUN_PYTHON" -u -B "$@" --out "$out" --chiave "$out-chiave"; then
  ledger_note ok "Mix e pacchetti -> $out, chiavi -> $out-chiave"
else
  rc=$?
  ledger_note failed "Preparazione fallita -> $out"
  exit "$rc"
fi
