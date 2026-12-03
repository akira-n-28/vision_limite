#!/usr/bin/env bash
# Collaudo CPU del mix F1 multimodale (docs/SCHEDA_PILOTA_1.md §17): scripts/f1_mm_collaudo.py su data/f1/mm-1 con la
# config di collaudo delle sei architetture (F1/3, blocco 24): file, conteggi e ordine contro la preparazione, percorso
# dei dati del trainer col processor e il collator reali, training finto con interruzione e ripresa, correttore dei
# pacchetti multimodali e del supplemento dallo stesso ingresso delle predizioni del modello, un passo reale su CPU.
# -> outputs/f1-mm-1/collaudo-<job>/collaudo.json. Nessuna GPU; il riservato resta chiuso.
#SBATCH --job-name=lvl-f1mm-coll
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=config/runs/f1-mm-1-collaudo.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
mkdir -p "$OUTPUT_ROOT/f1-mm-1"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
out="$OUTPUT_ROOT/f1-mm-1/collaudo-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_mm_collaudo.py --dati "$DATA_ROOT/f1/mm-1" --chiave "$DATA_ROOT/f1/mm-1-chiave" \
     --insiemi "$DATA_ROOT/pilota-1/insiemi-1" --config "$CONFIG_PATH" --out "$out" --passo-reale; then
  ledger_note ok "mix F1 multimodale, collaudo CPU conforme -> $out/collaudo.json"
else
  ledger_note failed "mix F1 multimodale, collaudo CPU non conforme -> $out/collaudo.json"
  exit 1
fi
