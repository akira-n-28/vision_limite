#!/usr/bin/env bash
# Precisione mista e batch per i training di C3 (docs/SCHEDA_PILOTA_1.md §26), collaudo GPU in un'unica allocazione:
# scripts/f1_precisione_mista.py collaudo dallo stato del passo 3.500 del run 32194 (adapter, NorMuon/AdamW e schedule,
# in sola lettura). 1. RIF (SigLIP2 e proiettori FP32) contro MISTA (SigLIP2 BF16, prodotti dei proiettori bf16, pesi,
# stati, norm, RMS e somma della reiniezione FP32) a batch 16 sui minibatch reali 3.500-3.507: dtype del percorso
# eseguito, prodotti contro float64, loss, gradienti e aggiornamenti dallo stesso stato, tempi di passi completi a giri
# alternati. 2. Con MISTA, B16, B32F e B32A (microbatch corti e lunghi, loss pesata sui token supervisionati) su 8
# gruppi di 32 esempi reali (4 standard, 4 lunghi): esempi al secondo, padding, picco di memoria, esaurimenti di memoria,
# B32F contro B32A. Nessun checkpoint scritto.
# Uso: sbatch --dependency=afterok:<verifica> --kill-on-invalid-dep=yes slurm/f1_precisione_mista_collaudo.sbatch <job verifica>
#SBATCH --job-name=lvl-pmista-collaudo
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
ver_job="${1:?uso: sbatch slurm/f1_precisione_mista_collaudo.sbatch <job verifica>}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=config/runs/f1-architetture-3-C.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/f1-precisione-mista"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
nvidia-smi --query-gpu=pci.bus_id,name,uuid,clocks.max.sm,power.limit --format=csv,noheader || true
base="$OUTPUT_ROOT/f1-precisione-mista"
c3="$OUTPUT_ROOT/f1-architetture-3/run/C"
out="$base/collaudo-${SLURM_JOB_ID}"
test -f "$base/verifica-$ver_job/verifica.json"
if srun "$RUN_PYTHON" -u -B scripts/f1_precisione_mista.py collaudo --verifica "$base/verifica-$ver_job" \
     --checkpoint "$c3/checkpoint/passo-003500" --dati "$DATA_ROOT/f1/mm-1" --run "$c3" --out "$out"; then
  ledger_note ok "F1 precisione mista di C3, collaudo GPU conforme (precisione a batch 16, batch 16/32) -> $out/collaudo.json"
else
  ledger_note failed "F1 precisione mista di C3, collaudo GPU non conforme o interrotto -> $out"
  exit 1
fi
