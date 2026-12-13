#!/usr/bin/env bash
# Pilota di algebra dal grafico (docs/SCHEDA_PILOTA_1.md §28), job CPU: punteggio delle predizioni di un job di
# inferenza col correttore registrato (scripts/algebra_grafico.py punteggio): conteggi per compito e condizione, numero
# principale, coppie controfattuali, costo, tavola degli esempi.
# Uso: sbatch --dependency=afterok:<inferenza> --kill-on-invalid-dep=yes slurm/algebra_grafico_punteggio_cpu.sbatch <job inferenza>
#SBATCH --job-name=lvl-algebra-punteggio
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
job=${1:?job di inferenza}
source /home/lebone/vision_limite/config/paths.env
cfg=config/algebra_grafico/sviluppo-1.json
export SEED=0 CONFIG_PATH=$cfg
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR"
inf="$OUTPUT_ROOT/algebra-grafico/inferenza-${job}"
out="$OUTPUT_ROOT/algebra-grafico/punteggio-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/algebra_grafico.py punteggio --config "$cfg" --inferenza "$inf" --out "$out"; then
  ledger_note ok "algebra dal grafico: punteggio dell'inferenza $job -> $out/punteggio.json"
else
  ledger_note failed "algebra dal grafico: punteggio dell'inferenza $job non riuscito -> $out"
  exit 1
fi
