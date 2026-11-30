#!/usr/bin/env bash
# Collaudo GPU breve del trainer comune del pilota 1 sui tre encoder (scripts/pilota1_collaudo_gpu.py;
# docs/SCHEDA_PILOTA_1.md §10), in sequenza: SigLIP2 so400m, Kanana-2 medium, Kanana-2 tiny. Per ciascuno, coi pesi reali:
# 8 passi sugli stessi esempi di addestramento (stesso ordine, seme e batch), interruzione simulata dopo il passo 4 e
# ripresa dal checkpoint con AdamW fused; loss, gradienti, aggiornamento, congelamento, continuità, memoria e tempi;
# generazione greedy singola e in batch su 8 immagini di sviluppo (solo ID opachi, nessuna chiave). Non è un
# addestramento comparativo e non tocca il riservato. Uscite in outputs/pilota1-collaudo/gpu-<job>.
#SBATCH --job-name=lvl-p1-collaudo-gpu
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
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/pilota1-collaudo"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

out="$OUTPUT_ROOT/pilota1-collaudo/gpu-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/pilota1_collaudo_gpu.py --insiemi "$DATA_ROOT/pilota-1/insiemi-1" --out "$out"; then
  ledger_note ok "pilota 1, collaudo GPU dei tre encoder (8 passi, interruzione e ripresa, generazione singola e in batch): esiti conformi -> $out"
else
  ledger_note failed "pilota 1, collaudo GPU dei tre encoder: almeno un esito non conforme o errore -> $out"
  exit 1
fi
