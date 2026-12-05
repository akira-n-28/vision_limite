#!/usr/bin/env bash
# Encoder SigLIP2 in BF16 sul checkpoint C3 (docs/SCHEDA_PILOTA_1.md §24), costi sulla stessa H100 in un job GPU:
# 1. memoria: scripts/f1_encoder_bf16.py memoria in due processi nuovi, prima FP32 poi BF16, una sola configurazione
#    residente; GiB allocati dopo il caricamento e picchi sui 40 ingressi della latenza, separati dalla memoria riservata;
# 2. latenza: scripts/f1_encoder_bf16.py latenza col metodo del 32223 (§22.5), le due condizioni caricate insieme e
#    alternate, token cronometrato controllato contro generate(); tempo di encoder e proiettori, descrittivo.
# Uso: sbatch --dependency=afterok:<collaudo>,afterany:<inferenza> --kill-on-invalid-dep=yes slurm/f1_encoder_bf16_costi.sbatch
#SBATCH --job-name=lvl-encbf16-costi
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
ck="$OUTPUT_ROOT/f1-architetture-3/run/C/checkpoint/passo-003605"
camp=config/diagnosi/f1-architetture-2-rami-campione.json
out="$OUTPUT_ROOT/f1-encoder-bf16/costi-${SLURM_JOB_ID}"
mkdir "$out"
for c in FP32 BF16; do
  if ! srun "$RUN_PYTHON" -u -B scripts/f1_encoder_bf16.py memoria --condizione "$c" --checkpoint "$ck" \
       --dati "$DATA_ROOT/f1/mm-1" --campione "$camp" --out "$out/memoria-$c.json"; then
    ledger_note failed "F1 encoder BF16 su C3, memoria $c non conforme o interrotta -> $out"
    exit 1
  fi
done
if srun "$RUN_PYTHON" -u -B scripts/f1_encoder_bf16.py latenza --checkpoint "$ck" --dati "$DATA_ROOT/f1/mm-1" \
     --campione "$camp" --out "$out/latenza"; then
  ledger_note ok "F1 encoder BF16 su C3, memoria (un processo per condizione) e latenza conformi -> $out"
else
  ledger_note failed "F1 encoder BF16 su C3, latenza non conforme o interrotta -> $out/latenza"
  exit 1
fi
