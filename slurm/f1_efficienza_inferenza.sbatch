#!/usr/bin/env bash
# Efficienza di C3 (docs/SCHEDA_PILOTA_1.md §25), inferenza GPU: scripts/f1_efficienza.py inferenza sui sette
# pacchetti di sviluppo con PF32 e PBF16 (encoder BF16), greedy a batch 1 con al più 32 token, ordine delle condizioni
# alternato per pacchetto; PF32 confrontate ID per ID con le 5.166 uscite BF16 del 32238. Il riservato resta chiuso.
# Uso: sbatch --dependency=afterok:<collaudo> --kill-on-invalid-dep=yes slurm/f1_efficienza_inferenza.sbatch
#SBATCH --job-name=lvl-effic-inferenza
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=config/runs/f1-architetture-3-C.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/f1-efficienza"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
nvidia-smi --query-gpu=pci.bus_id,name,uuid,clocks.max.sm,power.limit --format=csv,noheader || true
base="$OUTPUT_ROOT/f1-efficienza"
c3="$OUTPUT_ROOT/f1-architetture-3/run/C"
arch="$OUTPUT_ROOT/f1-encoder-bf16/inferenza-32238/BF16/predizioni"
camp=config/diagnosi/f1-architetture-2-rami-campione.json
out="$base/inferenza-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_efficienza.py inferenza --checkpoint "$c3/checkpoint/passo-003605" \
     --archivio "$arch" --dati "$DATA_ROOT/f1/mm-1" --insiemi "$DATA_ROOT/pilota-1/insiemi-1" --out "$out"; then
  ledger_note ok "F1 efficienza di C3, inferenza PF32 e PBF16 sullo sviluppo conforme -> $out/inferenza.json"
else
  ledger_note failed "F1 efficienza di C3, inferenza non conforme o interrotta -> $out"
  exit 1
fi
