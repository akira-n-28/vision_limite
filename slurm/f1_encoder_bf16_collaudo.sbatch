#!/usr/bin/env bash
# Encoder SigLIP2 in BF16 sul checkpoint C3 (docs/SCHEDA_PILOTA_1.md §24), collaudo GPU: scripts/f1_encoder_bf16.py
# collaudo con le due condizioni (FP32 e BF16) caricate insieme dallo stesso snapshot e dallo stesso adapter (passo
# 3.605 del run 32194, in sola lettura): dtype effettivi dell'encoder, del principale e dei rami 8 e 16, delle norm, di
# fc1, dei residui e del decoder; confine float32 esatto fra encoder e proiettori; ingresso di fc1 contro il calcolo in
# float64; somma della reiniezione in FP32; pesi uguali; riproduzione FP32 delle 56 righe registrate; prova BF16;
# scarto FP32/BF16 sui 40 ingressi della latenza. Esce con 1 se un controllo fallisce.
# Uso: sbatch --dependency=afterok:<verifica> --kill-on-invalid-dep=yes slurm/f1_encoder_bf16_collaudo.sbatch
#SBATCH --job-name=lvl-encbf16-collaudo
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=01:00:00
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
out="$OUTPUT_ROOT/f1-encoder-bf16/collaudo-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_encoder_bf16.py collaudo --checkpoint "$c3/checkpoint/passo-003605" \
     --archivio "$c3/predizioni" --dati "$DATA_ROOT/f1/mm-1" --insiemi "$DATA_ROOT/pilota-1/insiemi-1" \
     --campione config/diagnosi/f1-architetture-2-rami-campione.json --out "$out"; then
  ledger_note ok "F1 encoder BF16 su C3, collaudo GPU conforme -> $out/collaudo.json"
else
  ledger_note failed "F1 encoder BF16 su C3, collaudo GPU non conforme o interrotto -> $out"
  exit 1
fi
