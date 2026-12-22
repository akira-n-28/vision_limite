#!/usr/bin/env bash
# Coppie di sviluppo e controlli per la revisione cieca delle intersezioni (§7.1.6).
#SBATCH --job-name=lvl-p1-revisione
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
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
lagrange_prologue cpu
mkdir -p "$OUTPUT_ROOT/pilota1-revisione"
sets="$DATA_ROOT/pilota-1/insiemi-1"
sel="$OUTPUT_ROOT/pilota1-revisione/intersezioni-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/pilota1_revisione_selezione.py --insiemi "$sets" --out "$sel"; then
  ledger_note ok "pilota 1, selezione per la revisione delle intersezioni -> $sel"
else
  ledger_note failed "pilota 1, selezione per la revisione delle intersezioni: controllo fallito -> $sel"
  exit 1
fi
