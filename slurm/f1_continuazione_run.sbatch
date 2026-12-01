#!/usr/bin/env bash
# Un ramo della continuazione F1 (docs/SCHEDA_PILOTA_1.md §12): scripts/pilota1_addestramento.py addestra con
# config/runs/f1-continuazione-1-<ramo>.json (limite-vl-f1/2) sul mix di data/f1/continuazione-1, dai pesi del passo
# 3080 del run 31949 con ottimizzatore e schedule nuovi: 500 passi a batch 16, predizioni al passo 250 e alla fine.
# Se la cartella del run esiste riprende dall'ultimo checkpoint (--riprendi, con gli stati salvati) e completa le
# predizioni mancanti. Il riservato non si tocca. Uso: sbatch slurm/f1_continuazione_run.sbatch adamw|normuon.
# Uscite in outputs/f1-continuazione-1/<ramo>.
#SBATCH --job-name=lvl-f1c-run
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
ramo="${1:?uso: sbatch slurm/f1_continuazione_run.sbatch adamw|normuon}"
case "$ramo" in adamw|normuon) ;; *) echo "ramo non valido: $ramo" >&2; exit 2 ;; esac
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH="config/runs/f1-continuazione-1-${ramo}.json"
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
test -f "$CONFIG_PATH"
source slurm/prologue.sh
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/f1-continuazione-1"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

out="$OUTPUT_ROOT/f1-continuazione-1/$ramo"
extra=()
if [ -d "$out" ]; then extra=(--riprendi); echo "ripresa di $out"; fi
if srun "$RUN_PYTHON" -u -B scripts/pilota1_addestramento.py addestra --config "$CONFIG_PATH" \
     --dati "$DATA_ROOT/f1/continuazione-1" --insiemi "$DATA_ROOT/pilota-1/insiemi-1" \
     --parti-da "$OUTPUT_ROOT/f1-proiettore-1/run/checkpoint/passo-003080" --out "$out" ${extra[@]+"${extra[@]}"}; then
  ledger_note ok "F1, continuazione, ramo $ramo: 500 passi e predizioni ai passi 250 e 500 -> $out"
else
  ledger_note failed "F1, continuazione, ramo $ramo: non conforme o interrotto -> $out (ripartire con lo stesso comando)"
  exit 1
fi
