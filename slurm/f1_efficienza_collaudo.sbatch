#!/usr/bin/env bash
# Efficienza di C3 (docs/SCHEDA_PILOTA_1.md §25), collaudo GPU della precisione dei proiettori: scripts/f1_efficienza.py
# collaudo con PF32 e PBF16 (encoder BF16 in entrambe) caricate insieme dallo stesso snapshot e dallo stesso adapter
# (passo 3.605 del 32194, in sola lettura): dtype dei pesi, matrici PBF16 = PF32 arrotondate, registro degli operatori
# aten nei tre proiettori, fc1 e fc2 contro il float64 sugli stessi fattori, GELU, norm, confine, reiniezione e residui
# sui 40 ingressi della latenza; riproduzione PF32 delle 56 righe contro le uscite BF16 del 32238; prova PBF16.
# Uso: sbatch --dependency=afterok:<verifica> --kill-on-invalid-dep=yes slurm/f1_efficienza_collaudo.sbatch
#SBATCH --job-name=lvl-effic-collaudo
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
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/f1-efficienza"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
nvidia-smi --query-gpu=pci.bus_id,name,uuid,clocks.max.sm,power.limit --format=csv,noheader || true
base="$OUTPUT_ROOT/f1-efficienza"
c3="$OUTPUT_ROOT/f1-architetture-3/run/C"
arch="$OUTPUT_ROOT/f1-encoder-bf16/inferenza-32238/BF16/predizioni"
camp=config/diagnosi/f1-architetture-2-rami-campione.json
out="$base/collaudo-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_efficienza.py collaudo --checkpoint "$c3/checkpoint/passo-003605" \
     --archivio "$arch" --dati "$DATA_ROOT/f1/mm-1" --insiemi "$DATA_ROOT/pilota-1/insiemi-1" --campione "$camp" \
     --out "$out"; then
  ledger_note ok "F1 efficienza di C3, collaudo GPU dei proiettori PF32 e PBF16 conforme -> $out/collaudo.json"
else
  ledger_note failed "F1 efficienza di C3, collaudo GPU non conforme o interrotto -> $out"
  exit 1
fi
