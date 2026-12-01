#!/usr/bin/env bash
# Collaudo H100 breve della continuazione F1 (docs/SCHEDA_PILOTA_1.md §12), dopo la preparazione CPU: i due rami
# (AdamW e NorMuon) dagli stessi pesi del passo 3080, 40 passi ciascuno sui primi lotti del mix, due riprese dal passo
# 20, NorMuon contro il riferimento indipendente sulle matrici vere, riduzioni bf16, tempi e memoria, learning rate di
# NorMuon proposto; predizioni del passo 3080 sulle coppie di sviluppo delle lettere. Non avvia i run da 500 passi;
# il riservato resta chiuso. Uso: sbatch slurm/f1_continuazione_collaudo.sbatch.
# Uscite in outputs/f1-continuazione-1/collaudo-<job>.
#SBATCH --job-name=lvl-f1c-collaudo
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
export SEED=0 CONFIG_PATH=config/runs/f1-continuazione-1-adamw.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
test -f "$CONFIG_PATH"
source slurm/prologue.sh
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/f1-continuazione-1"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

out="$OUTPUT_ROOT/f1-continuazione-1/collaudo-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_continuazione_collaudo.py --config "$CONFIG_PATH" --dati "$DATA_ROOT/f1/continuazione-1" \
     --insiemi "$DATA_ROOT/pilota-1/insiemi-1" --parti-da "$OUTPUT_ROOT/f1-proiettore-1/run/checkpoint/passo-003080" \
     --predizioni-31949 "$OUTPUT_ROOT/f1-proiettore-1/run/predizioni/pilota-sviluppo-passo-003080.jsonl" --out "$out"; then
  ledger_note ok "F1, continuazione: collaudo H100 dei rami AdamW e NorMuon conforme -> $out/collaudo.json"
else
  ledger_note failed "F1, continuazione: collaudo H100 non conforme -> $out/collaudo.json"
  exit 1
fi
