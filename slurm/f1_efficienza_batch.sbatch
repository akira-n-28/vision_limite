#!/usr/bin/env bash
# Efficienza di C3 (docs/SCHEDA_PILOTA_1.md §25), throughput delle valutazioni: scripts/f1_efficienza.py batch con la
# configurazione scelta dal punteggio del punto 1, sul campione di 448 esempi fissato dalla verifica: generazione
# greedy con raggruppamento per lunghezza a batch 1, 2, 4 e 8, tre passaggi con l'ordine dei batch ruotato; esempi al
# secondo, picco di memoria e uscite per ID contro batch 1 (testo, EOS, lunghezza), divergenze con la distanza dei
# primi due logit a batch 1.
# Uso: sbatch --dependency=afterok:<punteggio>,afterany:<loss> --kill-on-invalid-dep=yes \
#        slurm/f1_efficienza_batch.sbatch <job verifica> <job punteggio>
#SBATCH --job-name=lvl-effic-batch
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
uso="uso: sbatch slurm/f1_efficienza_batch.sbatch <job verifica> <job punteggio>"
ver_job="${1:?$uso}" pun_job="${2:?$uso}"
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
for j in "verifica-$ver_job/verifica.json" "punteggio-$pun_job/punteggi.json"; do
  test -f "$base/$j"
done
out="$base/batch-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_efficienza.py batch --verifica "$base/verifica-$ver_job" \
     --punteggio "$base/punteggio-$pun_job" --checkpoint "$c3/checkpoint/passo-003605" --dati "$DATA_ROOT/f1/mm-1" \
     --insiemi "$DATA_ROOT/pilota-1/insiemi-1" --out "$out"; then
  ledger_note ok "F1 efficienza di C3, batching 1/2/4/8 sul campione misurato -> $out/batch.json"
else
  ledger_note failed "F1 efficienza di C3, batching non conforme o interrotto -> $out"
  exit 1
fi
