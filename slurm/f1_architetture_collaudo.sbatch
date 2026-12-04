#!/usr/bin/env bash
# Collaudo GPU breve delle sei architetture F1 (docs/SCHEDA_PILOTA_1.md §18): scripts/f1_architetture.py collaudo sulle
# config config/runs/f1-architetture-1-{A..F}.json, coi pesi iniziali di outputs/f1-architetture-1/iniziale e i lotti
# reali di data/f1/mm-1. Per variante: gruppi dell'ottimizzatore, estrazione in una passata, passo zero contro A o D,
# perturbazioni e tap del MUDD, solo testo, cache contro forward, 12 passi del trainer (schedule sui 3.605 passi),
# gradienti, checkpoint multilivello, misure di memoria, tempo e prefill; stima delle ore dei run completi. Nessun
# training completo. Esce con 1 se un controllo fallisce. Il riservato non si tocca.
# Uso: sbatch slurm/f1_architetture_collaudo.sbatch. Uscite in outputs/f1-architetture-1/collaudo-<job>.
#SBATCH --job-name=lvl-f1a-collaudo
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=config/runs/f1-architetture-1-A.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
for x in A B C D E F; do test -f "config/runs/f1-architetture-1-$x.json"; done
source slurm/prologue.sh
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/f1-architetture-1"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
nvidia-smi --query-gpu=pci.bus_id,name --format=csv,noheader || true

out="$OUTPUT_ROOT/f1-architetture-1/collaudo-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_architetture.py collaudo --configs config/runs \
     --iniziali "$OUTPUT_ROOT/f1-architetture-1/iniziale" --dati "$DATA_ROOT/f1/mm-1" \
     --insiemi "$DATA_ROOT/pilota-1/insiemi-1" --tempi-livello "$OUTPUT_ROOT/f1-livello-1" --out "$out"; then
  ledger_note ok "F1 sei architetture, collaudo GPU conforme -> $out/collaudo.json"
else
  ledger_note failed "F1 sei architetture, collaudo GPU non conforme -> $out/collaudo.json"
  exit 1
fi
