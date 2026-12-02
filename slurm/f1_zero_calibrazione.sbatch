#!/usr/bin/env bash
# Confronto F1 da zero (docs/SCHEDA_PILOTA_1.md §14.3), calibrazione su H100: scripts/f1_zero_calibrazione.py con la
# config AdamW dei run, dalla copia unica dei pesi casuali (outputs/f1-zero-1/iniziale) e sui primi lotti di training:
# AdamW e NorMuon a 0,014 per 150 passi, rapporto degli aggiornamenti ai passi 100-149, eventuale conferma, costo a blocchi
# alternati sulla stessa GPU. Nessuna valutazione; il riservato non si tocca. Uscite in outputs/f1-zero-1/calibrazione-<job>.
#SBATCH --job-name=lvl-f1z-calib
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=config/runs/f1-zero-1-adamw.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
test -f "$CONFIG_PATH"
source slurm/prologue.sh
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
out="$OUTPUT_ROOT/f1-zero-1/calibrazione-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_zero_calibrazione.py --config "$CONFIG_PATH" --dati "$DATA_ROOT/f1/zero-1" \
     --parti-da "$OUTPUT_ROOT/f1-zero-1/iniziale" --out "$out"; then
  ledger_note ok "F1 da zero: calibrazione conforme, lr di NorMuon e costo a blocchi -> $out/calibrazione.json"
else
  ledger_note failed "F1 da zero: calibrazione non conforme -> $out"
  exit 1
fi
