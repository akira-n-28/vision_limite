#!/usr/bin/env bash
# Campione di revisione oppure verifica del supplemento indipendente.
#SBATCH --job-name=lvl-campioni
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=20261203
case "${1:-}" in
  campione)
    [[ $# == 1 ]] || exit 2
    export CONFIG_PATH=config/runs/f1-livello-1-terzultimo.json
    out="$OUTPUT_ROOT/campione-mm/$SLURM_JOB_ID"
    set -- scripts/campione_mm.py --uscita "$out" --seme "$SEED"
    ;;
  supplemento)
    [[ $# == 2 && -n $2 ]] || { echo "Indicare la cartella dei candidati" >&2; exit 2; }
    export CONFIG_PATH=-
    out="$OUTPUT_ROOT/supplemento-indipendente/$SLURM_JOB_ID"
    set -- scripts/supplemento_indipendente.py verifica --candidati "$2" --revisione "$2/revisione.json" --uscita "$out"
    ;;
  *) echo "Uso: $0 campione | supplemento CANDIDATI" >&2; exit 2 ;;
esac
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
mkdir -p "${out%/*}"
if srun "$RUN_PYTHON" -u -B "$@"; then
  ledger_note ok "Verifica conforme -> $out"
else
  rc=$?
  ledger_note failed "Verifica fallita -> $out"
  exit "$rc"
fi
