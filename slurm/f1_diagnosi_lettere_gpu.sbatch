#!/usr/bin/env bash
# Diagnosi delle lettere (docs/SCHEDA_PILOTA_1.md §13), inferenza: scripts/pilota1_addestramento.py predici col checkpoint
# finale AdamW del run 31981 (passo-000500) sulle sole 180 immagini del pacchetto data/f1/diagnosi-lettere-1/
# addestramento-90; stessa config del run (contratto f1-prefill-vuoto, risoluzione nativa, greedy a batch 1, al più 32
# token), quindi lo stesso preprocessing e la stessa generazione della valutazione al passo 500. Nessun training.
# Uscite in outputs/f1-diagnosi-lettere-1/.
#SBATCH --job-name=lvl-f1d-gpu
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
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
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
mkdir -p "$OUTPUT_ROOT/f1-diagnosi-lettere-1"
out="$OUTPUT_ROOT/f1-diagnosi-lettere-1/predizioni-addestramento-90-adamw-passo-000500.jsonl"
if srun "$RUN_PYTHON" -u -B scripts/pilota1_addestramento.py predici --run "$OUTPUT_ROOT/f1-continuazione-1/adamw" \
     --checkpoint passo-000500 --pacchetto "$DATA_ROOT/f1/diagnosi-lettere-1/addestramento-90" --out "$out"; then
  ledger_note ok "F1, diagnosi delle lettere: 180 predizioni del checkpoint AdamW 31981 passo 500 sulle coppie di training -> $out"
else
  ledger_note failed "F1, diagnosi delle lettere: inferenza non riuscita -> $out"
  exit 1
fi
