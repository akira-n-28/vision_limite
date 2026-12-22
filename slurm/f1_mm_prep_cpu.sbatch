#!/usr/bin/env bash
# Prepara mm-1 da zero-1, campione MM e supplemento. Scheda del pilota §17.
#SBATCH --job-name=lvl-f1mm-prep
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
[[ $# == 0 ]] || exit 2
source /home/lebone/vision_limite/config/paths.env
export SEED=20261204 CONFIG_PATH=config/runs/f1-mm-1-collaudo.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
out="$DATA_ROOT/f1/mm-1"
sup="$OUTPUT_ROOT/supplemento-indipendente/32090"
if srun "$RUN_PYTHON" -u -B scripts/f1_mm.py prepara --zero1 "$DATA_ROOT/f1/zero-1" --zero1-chiave "$DATA_ROOT/f1/zero-1-chiave" \
     --campione "$OUTPUT_ROOT/campione-mm/32078" --supplemento "$sup/manifest.jsonl" \
     --supplemento-immagini "$DATA_ROOT/supplemento-indipendente/753af13/immagini" \
     --insiemi "$DATA_ROOT/pilota-1/insiemi-1" --pannello "$DATA_ROOT/decontam/pannello-v3" \
     --ocrbench "$PROJECT_ROOT/hf/hub/datasets--echo840--OCRBench/snapshots/92a54bd1384387c178d5a07140a2d85e0a3d12e1/data/test-00000-of-00001.parquet" \
     --out "$out" --chiave "$DATA_ROOT/f1/mm-1-chiave"; then
  ledger_note ok "mix F1 multimodale, preparazione conforme: 57.676 esposizioni e pacchetti di sviluppo -> $out (manifest.json)"
else
  ledger_note failed "mix F1 multimodale, preparazione non conforme -> $out (manifest.json)"
  exit 1
fi
