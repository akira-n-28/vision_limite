#!/usr/bin/env bash
# Efficienza di C3 (docs/SCHEDA_PILOTA_1.md §25), costi sulla stessa H100 in un job GPU:
# 1. memoria: scripts/f1_efficienza.py memoria in due processi nuovi, prima PF32 poi PBF16, una sola configurazione
#    residente; GiB allocati dopo il caricamento (e la preparazione delle matrici) e picchi sui 40 ingressi;
# 2. latenza: TTFT e prefill col metodo del 32223, TPOT, soli proiettori con eventi CUDA, encoder e proiettori.
# Uso: sbatch --dependency=afterok:<collaudo>,afterany:<inferenza> --kill-on-invalid-dep=yes slurm/f1_efficienza_costi.sbatch
#SBATCH --job-name=lvl-effic-costi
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
ck="$c3/checkpoint/passo-003605"
out="$base/costi-${SLURM_JOB_ID}"
mkdir "$out"
for c in PF32 PBF16; do
  if ! srun "$RUN_PYTHON" -u -B scripts/f1_efficienza.py memoria --condizione "$c" --checkpoint "$ck" \
       --dati "$DATA_ROOT/f1/mm-1" --campione "$camp" --out "$out/memoria-$c.json"; then
    ledger_note failed "F1 efficienza di C3, memoria $c non conforme o interrotta -> $out"
    exit 1
  fi
done
if srun "$RUN_PYTHON" -u -B scripts/f1_efficienza.py latenza --checkpoint "$ck" --dati "$DATA_ROOT/f1/mm-1" \
     --campione "$camp" --out "$out/latenza"; then
  ledger_note ok "F1 efficienza di C3, memoria (un processo per condizione), TTFT, TPOT e proiettori conformi -> $out"
else
  ledger_note failed "F1 efficienza di C3, latenza non conforme o interrotta -> $out/latenza"
  exit 1
fi
