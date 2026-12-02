#!/usr/bin/env bash
# Diagnosi delle lettere (docs/SCHEDA_PILOTA_1.md §13), preparazione CPU: test, poi 90 coppie di training con le lettere
# scambiate (30 pair_lr, 30 pair_ud, 30 quadrant, celle come nello sviluppo), scelte prima di ogni predizione, viste una
# volta dal run AdamW 31981 (consumati.tsv), in un pacchetto con ID opachi; chiave a parte. Nessuna GPU; il riservato
# resta chiuso. Uscite in data/f1/diagnosi-lettere-1 e data/f1/diagnosi-lettere-1-chiave.
#SBATCH --job-name=lvl-f1d-prep
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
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
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
if ! srun "$RUN_PYTHON" -B tests/test_f1_diagnosi_lettere.py; then
  ledger_note failed "F1, diagnosi delle lettere: tests/test_f1_diagnosi_lettere.py fallito"
  exit 1
fi
out="$DATA_ROOT/f1/diagnosi-lettere-1"
if srun "$RUN_PYTHON" -u -B scripts/f1_diagnosi_lettere.py prepara --dati "$DATA_ROOT/f1/continuazione-1" \
     --run "$OUTPUT_ROOT/f1-continuazione-1/adamw" --out "$out" --chiave "$DATA_ROOT/f1/diagnosi-lettere-1-chiave"; then
  ledger_note ok "F1, diagnosi delle lettere: 90 coppie di training scelte, viste dal 31981, pacchetto cieco -> $out"
else
  ledger_note failed "F1, diagnosi delle lettere: preparazione non conforme -> $out"
  exit 1
fi
