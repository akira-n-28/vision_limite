#!/usr/bin/env bash
# Coda di padding del collator su H100 (docs/SCHEDA_PILOTA_1.md §27), collaudo GPU in un'unica allocazione:
# scripts/f1_coda.py collaudo dallo stato del passo 3.500 del run 32194 (adapter, NorMuon/AdamW e schedule, in sola
# lettura), minibatch reali 3.500-3.507 da 16 esempi. Coda STORICA (posizioni da 0, collator fino al 0512c18) contro
# NUOVA (posizioni che proseguono, dal 50b1afa), in RIF e in MISTA: maschere e kernel di attenzione del decoder, loss,
# gradienti e aggiornamenti dallo stesso stato, controllo a parità di kernel, tempi di passi completi a giri alternati
# e picco di memoria. Nessun checkpoint scritto.
# Uso: sbatch --dependency=afterok:<verifica> --kill-on-invalid-dep=yes slurm/f1_coda_collaudo.sbatch <job verifica>
#SBATCH --job-name=lvl-coda-collaudo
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
ver_job="${1:?uso: sbatch slurm/f1_coda_collaudo.sbatch <job verifica>}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=config/runs/f1-architetture-3-C.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/f1-coda"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
nvidia-smi --query-gpu=pci.bus_id,name,uuid,clocks.max.sm,power.limit --format=csv,noheader || true
base="$OUTPUT_ROOT/f1-coda"
c3="$OUTPUT_ROOT/f1-architetture-3/run/C"
out="$base/collaudo-${SLURM_JOB_ID}"
test -f "$base/verifica-$ver_job/verifica.json"
if srun "$RUN_PYTHON" -u -B scripts/f1_coda.py collaudo --verifica "$base/verifica-$ver_job" \
     --checkpoint "$c3/checkpoint/passo-003500" --dati "$DATA_ROOT/f1/mm-1" --run "$c3" --out "$out"; then
  ledger_note ok "F1 coda del collator, collaudo GPU conforme (maschere, kernel, loss, tempi STORICA/NUOVA) -> $out/collaudo.json"
else
  ledger_note failed "F1 coda del collator, collaudo GPU non conforme o interrotto -> $out"
  exit 1
fi
