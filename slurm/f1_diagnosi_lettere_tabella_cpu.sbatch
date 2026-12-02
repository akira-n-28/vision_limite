#!/usr/bin/env bash
# Diagnosi delle lettere (docs/SCHEDA_PILOTA_1.md §13), tabella CPU: coppie di training (inferenza del job GPU) e di
# sviluppo (predizioni salvate dal run 31981 al passo 500), con le chiavi; NorMuon (31980) e passo 3080 (collaudo 31979)
# come contesto sullo sviluppo. Il riservato resta chiuso. Uscite in outputs/f1-diagnosi-lettere-1/tabella-<job>.
#SBATCH --job-name=lvl-f1d-tabella
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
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
c="$OUTPUT_ROOT/f1-continuazione-1"
out="$OUTPUT_ROOT/f1-diagnosi-lettere-1/tabella-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_diagnosi_lettere.py tabella \
     --pred-addestramento "$OUTPUT_ROOT/f1-diagnosi-lettere-1/predizioni-addestramento-90-adamw-passo-000500.jsonl" \
     --chiave-addestramento "$DATA_ROOT/f1/diagnosi-lettere-1-chiave/addestramento-90/chiave.jsonl" \
     --pred-sviluppo "$c/adamw/predizioni/lettere-sviluppo-passo-000500.jsonl" \
     --chiave-sviluppo "$DATA_ROOT/f1/continuazione-1-chiave/lettere-sviluppo/chiave.jsonl" \
     --contesto "normuon passo 500=$c/normuon/predizioni/lettere-sviluppo-passo-000500.jsonl" \
     --contesto "passo 3080=$c/collaudo-31979/predizioni/lettere-sviluppo-passo-003080.jsonl" --out "$out"; then
  ledger_note ok "F1, diagnosi delle lettere: tabella train/sviluppo -> $out/TABELLA.md"
else
  ledger_note failed "F1, diagnosi delle lettere: tabella non conforme -> $out"
  exit 1
fi
