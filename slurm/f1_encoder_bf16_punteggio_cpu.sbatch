#!/usr/bin/env bash
# Encoder SigLIP2 in BF16 sul checkpoint C3 (docs/SCHEDA_PILOTA_1.md §24), punteggio CPU: scripts/f1_encoder_bf16.py
# punteggio coi correttori, i pesi e il bootstrap del 32224 (§22.3, §22.6): primario, famiglie e conteggi per compito di
# FP32 e BF16, BF16 − FP32 con IC95 appaiati, coordinate solo FP32 o solo BF16, PlotQA e UniMER con le uscite senza EOS
# al limite, FP32 contro l'archivio e il 32224, latenza, memoria e lettura registrata. Esce con 1 se il confronto non è
# valido. Solo sviluppo; il riservato resta chiuso.
# Uso: sbatch --dependency=afterok:<inferenza>:<costi> --kill-on-invalid-dep=yes \
#        slurm/f1_encoder_bf16_punteggio_cpu.sbatch <job inferenza> <job costi>
#SBATCH --job-name=lvl-encbf16-punteggio
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
inf_job="${1:?uso: sbatch slurm/f1_encoder_bf16_punteggio_cpu.sbatch <job inferenza> <job costi>}"
costi_job="${2:?uso: sbatch slurm/f1_encoder_bf16_punteggio_cpu.sbatch <job inferenza> <job costi>}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=-
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
base="$OUTPUT_ROOT/f1-encoder-bf16"
test -f "$base/inferenza-$inf_job/inferenza.json"
test -f "$base/costi-$costi_job/latenza/latenza.json"
out="$base/punteggio-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_encoder_bf16.py punteggio --inferenza "$base/inferenza-$inf_job" \
     --costi "$base/costi-$costi_job" --archivio "$OUTPUT_ROOT/f1-architetture-3/run/C/predizioni" \
     --chiave "$DATA_ROOT/f1/mm-1-chiave" --chiave-pilota "$DATA_ROOT/pilota-1/insiemi-1-chiave" --out "$out"; then
  ledger_note ok "F1 encoder BF16 su C3: punteggio valido e lettura registrata applicata -> $out/TABELLA.md"
else
  ledger_note failed "F1 encoder BF16 su C3: confronto non valido o punteggio non riuscito -> $out"
  exit 1
fi
