#!/usr/bin/env bash
# Preparazione GPU del confronto del pilota 1 (docs/SCHEDA_PILOTA_1.md §§7.3, 10):
# T1 sulla sola domanda di sviluppo con Violetto congelato in bf16, greedy a batch 1
# e prefill f1-prefill-vuoto. Punteggio con la chiave separata. Il riservato resta chiuso.
#SBATCH --job-name=lvl-p1-prep-gpu
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=-
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/pilota1-confronto-1/controlli"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

sets="$DATA_ROOT/pilota-1/insiemi-1"
key="$DATA_ROOT/pilota-1/insiemi-1-chiave/sviluppo/chiave.jsonl"
t1="$OUTPUT_ROOT/pilota1-confronto-1/controlli/t1-${SLURM_JOB_ID}"
trap 'ledger_note failed "pilota 1, preparazione GPU: T1 o punteggio fallito -> $t1"' ERR
srun "$RUN_PYTHON" -u -B scripts/pilota1_controlli.py t1 --insiemi "$sets" --out "$t1"
srun "$RUN_PYTHON" -u -B scripts/pilota1_punteggio.py --chiave "$key" --insieme sviluppo --coppie "$sets/coppie.jsonl" \
  --predizioni "$t1/predizioni-t1.jsonl" --out "$t1/punteggio-t1.json"
trap - ERR
ledger_note ok "pilota 1, preparazione GPU: T1 e punteggio sullo sviluppo -> $t1"
