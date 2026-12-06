#!/usr/bin/env bash
# Efficienza di C3 (docs/SCHEDA_PILOTA_1.md §25), collaudo GPU della loss sulle sole posizioni supervisionate:
# scripts/f1_efficienza.py loss dallo stato del passo 3.500 del run 32194 (adapter, ottimizzatore e schedule, in sola
# lettura), sui minibatch reali 3.500-3.507 con la precisione storica (encoder FP32): loss, gradienti di tutti i tensori
# addestrabili e un aggiornamento con chunked_ce e con supervised_chunked_ce, lotto senza supervisione, riproduzione
# del passo 3.500 del run; tempo del passo completo dopo il riscaldamento e picco di memoria. Nessun checkpoint scritto.
# Uso: sbatch --dependency=afterok:<verifica>,afterany:<costi> --kill-on-invalid-dep=yes \
#        slurm/f1_efficienza_loss.sbatch <job verifica>
#SBATCH --job-name=lvl-effic-loss
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
ver_job="${1:?uso: sbatch slurm/f1_efficienza_loss.sbatch <job verifica>}"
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
out="$base/loss-${SLURM_JOB_ID}"
test -f "$base/verifica-$ver_job/verifica.json"
if srun "$RUN_PYTHON" -u -B scripts/f1_efficienza.py loss --verifica "$base/verifica-$ver_job" \
     --checkpoint-loss "$c3/checkpoint/passo-003500" --dati "$DATA_ROOT/f1/mm-1" --run "$c3" --out "$out"; then
  ledger_note ok "F1 efficienza di C3, loss sulle posizioni supervisionate: collaudo conforme -> $out/loss.json"
else
  ledger_note failed "F1 efficienza di C3, loss sulle posizioni supervisionate non conforme o interrotta -> $out"
  exit 1
fi
