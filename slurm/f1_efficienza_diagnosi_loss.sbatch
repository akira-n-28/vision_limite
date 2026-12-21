#!/usr/bin/env bash
# Efficienza di C3 (docs/SCHEDA_PILOTA_1.md §25.5), diagnosi del collaudo 32245 (non conforme per i gradienti):
# scripts/f1_efficienza.py diagnosi-loss dallo stato del passo 3.500 del run 32194 (in sola lettura) sui minibatch reali
# 3.500-3.503 con la precisione storica: gradiente degli stati finali nei due percorsi con la testa di Violetto (bf16) e
# con la testa in float32, gradienti degli addestrabili con la testa in float32; lettura registrata in
# limite_vl.f1_efficienza (DIAGNOSI_LOSS). Nessun checkpoint scritto.
# Uso: sbatch --kill-on-invalid-dep=yes slurm/f1_efficienza_diagnosi_loss.sbatch <job verifica> <job loss>
# Diagnosi FP64 con aggiornamenti in memoria sul solo minibatch 3.501: stessi argomenti 33250 32245 --fp64
#SBATCH --job-name=lvl-effic-diagnosi-loss
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
ver_job="${1:?uso: sbatch slurm/f1_efficienza_diagnosi_loss.sbatch <job verifica> <job loss>}"
loss_job="${2:?uso: sbatch slurm/f1_efficienza_diagnosi_loss.sbatch <job verifica> <job loss>}"
shift 2
nota="diagnosi del collaudo $loss_job"
if (( $# )); then
  [[ $# == 1 && $1 == --fp64 && $ver_job == 33250 && $loss_job == 32245 ]] || exit 2
  nota="diagnosi FP64 del $loss_job, verifica $ver_job, minibatch 3501, esito tecnico"
fi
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
out="$base/diagnosi-loss-${SLURM_JOB_ID}"
test -f "$base/verifica-$ver_job/verifica.json"
test -f "$base/loss-$loss_job/loss.json"
echo "$nota"
if srun "$RUN_PYTHON" -u -B scripts/f1_efficienza.py diagnosi-loss "$@" --verifica "$base/verifica-$ver_job" \
     --loss "$base/loss-$loss_job" --checkpoint-loss "$c3/checkpoint/passo-003500" --dati "$DATA_ROOT/f1/mm-1" \
     --run "$c3" --out "$out"; then
  ledger_note ok "F1 efficienza di C3, $nota conforme -> $out/diagnosi.json"
else
  ledger_note failed "F1 efficienza di C3, $nota non conforme o interrotta -> $out"
  exit 1
fi
