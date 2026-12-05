#!/usr/bin/env bash
# Encoder SigLIP2 in BF16 sul checkpoint C3 (docs/SCHEDA_PILOTA_1.md §24), inferenza GPU: scripts/f1_encoder_bf16.py
# inferenza sui sette pacchetti di sviluppo (pilota, lettere, elenco, sviluppo v4, multimodali e supplemento) in FP32 e
# in BF16, greedy a batch 1 con al più 32 token, ordine delle condizioni alternato per pacchetto; FP32 confrontate ID per
# ID con le predizioni archiviate del run 32194. Il riservato resta chiuso.
# Uso: sbatch --dependency=afterok:<collaudo> --kill-on-invalid-dep=yes slurm/f1_encoder_bf16_inferenza.sbatch
#SBATCH --job-name=lvl-encbf16-inferenza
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
mkdir -p "$MPLCONFIGDIR"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
nvidia-smi --query-gpu=pci.bus_id,name,uuid,clocks.max.sm,power.limit --format=csv,noheader || true
c3="$OUTPUT_ROOT/f1-architetture-3/run/C"
out="$OUTPUT_ROOT/f1-encoder-bf16/inferenza-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_encoder_bf16.py inferenza --checkpoint "$c3/checkpoint/passo-003605" \
     --archivio "$c3/predizioni" --dati "$DATA_ROOT/f1/mm-1" --insiemi "$DATA_ROOT/pilota-1/insiemi-1" --out "$out"; then
  ledger_note ok "F1 encoder BF16 su C3, inferenza FP32 e BF16 sullo sviluppo conforme -> $out/inferenza.json"
else
  ledger_note failed "F1 encoder BF16 su C3, inferenza non conforme o interrotta -> $out"
  exit 1
fi
