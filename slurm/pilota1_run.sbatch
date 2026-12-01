#!/usr/bin/env bash
# Un addestramento comparativo del pilota 1 (docs/SCHEDA_PILOTA_1.md §8, protocollo registrato il 2026-12-01):
# scripts/pilota1_addestramento.py addestra con config/runs/pilota1-confronto-1-<encoder>.json, 675 passi, poi le
# predizioni del checkpoint finale su tutte le 900 immagini di sviluppo, prima reali e poi bianche (T2), greedy a batch
# 1. Se la cartella del run esiste riprende dall'ultimo checkpoint valido (--riprendi). Il riservato non si tocca.
# Uso: sbatch slurm/pilota1_run.sbatch <siglip2|kanana-medium|kanana-tiny>. Uscite in outputs/pilota1-confronto-1/<encoder>.
#SBATCH --job-name=lvl-p1-run
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
enc="${1:?encoder: siglip2, kanana-medium o kanana-tiny}"
case "$enc" in siglip2|kanana-medium|kanana-tiny) ;; *) echo "encoder $enc non previsto" >&2; exit 2;; esac
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH="config/runs/pilota1-confronto-1-$enc.json"
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
test -f "$CONFIG_PATH"
source slurm/prologue.sh
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/pilota1-confronto-1"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

out="$OUTPUT_ROOT/pilota1-confronto-1/$enc"
extra=()
if [ -d "$out" ]; then extra=(--riprendi); echo "ripresa di $out"; fi
if srun "$RUN_PYTHON" -u -B scripts/pilota1_addestramento.py addestra --config "$CONFIG_PATH" \
     --insiemi "$DATA_ROOT/pilota-1/insiemi-1" --out "$out" ${extra[@]+"${extra[@]}"}; then
  ledger_note ok "pilota 1, run $enc: 675 passi e predizioni sullo sviluppo (reali e bianche) -> $out"
else
  ledger_note failed "pilota 1, run $enc: non conforme o interrotto -> $out (ripartire con lo stesso comando)"
  exit 1
fi
