#!/usr/bin/env bash
# Diagnosi della coda di padding su H100 (docs/SCHEDA_PILOTA_1.md §27.2), GPU in un'unica allocazione:
# scripts/f1_coda.py diagnosi dallo stato del passo 3.500 del run 32194 (in sola lettura), minibatch reali 3.500-3.507.
# Per precisione (RIF e MISTA) e minibatch: strade cuDNN STORICA e NUOVA e riferimento con l'attenzione del decoder in
# float32 (kernel MATH, GQA nel kernel) per ciascuna coda, 3 ripetizioni ruotate; kernel efficient come contesto.
# Distanze dal riferimento di loss e gradienti dei proiettori, lettura registrata in src/limite_vl/f1_coda.py
# (CRITERIO_DIAGNOSI). Confronto con le loss del collaudo 32325. Nessun checkpoint scritto.
# Uso: sbatch --dependency=afterok:<verifica> --kill-on-invalid-dep=yes slurm/f1_coda_diagnosi.sbatch <job verifica>
#SBATCH --job-name=lvl-coda-diagnosi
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
ver_job="${1:?uso: sbatch slurm/f1_coda_diagnosi.sbatch <job verifica>}"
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
out="$base/diagnosi-${SLURM_JOB_ID}"
test -f "$base/verifica-$ver_job/verifica.json"
test -f "$base/collaudo-32325/collaudo.json"
if srun "$RUN_PYTHON" -u -B scripts/f1_coda.py diagnosi --verifica "$base/verifica-$ver_job" \
     --checkpoint "$c3/checkpoint/passo-003500" --dati "$DATA_ROOT/f1/mm-1" --run "$c3" \
     --collaudo "$base/collaudo-32325" --out "$out"; then
  ledger_note ok "F1 coda del collator, diagnosi GPU conforme (strade cuDNN contro l'attenzione in float32) -> $out/diagnosi.json"
else
  ledger_note failed "F1 coda del collator, diagnosi GPU non conforme o interrotta -> $out"
  exit 1
fi
