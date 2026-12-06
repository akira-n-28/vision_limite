#!/usr/bin/env bash
# Efficienza di C3 (docs/SCHEDA_PILOTA_1.md §25), punteggio CPU della precisione dei proiettori: scripts/f1_efficienza.py
# punteggio coi correttori, i pesi e il bootstrap del 32224: primario, famiglie e conteggi per compito di PF32 e PBF16,
# PBF16 − PF32 con IC95 appaiati, coordinate solo PF32 o solo PBF16, PlotQA e UniMER, latenza (TTFT, TPOT, soli
# proiettori), memoria e lettura registrata (§24), che sceglie la configurazione del batching. Solo sviluppo.
# Uso: sbatch --dependency=afterok:<inferenza>:<costi> --kill-on-invalid-dep=yes \
#        slurm/f1_efficienza_punteggio_cpu.sbatch <job collaudo> <job inferenza> <job costi>
#SBATCH --job-name=lvl-effic-punteggio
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
uso="uso: sbatch slurm/f1_efficienza_punteggio_cpu.sbatch <job collaudo> <job inferenza> <job costi>"
col_job="${1:?$uso}" inf_job="${2:?$uso}" costi_job="${3:?$uso}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=-
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/f1-efficienza"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
base="$OUTPUT_ROOT/f1-efficienza"
c3="$OUTPUT_ROOT/f1-architetture-3/run/C"
arch="$OUTPUT_ROOT/f1-encoder-bf16/inferenza-32238/BF16/predizioni"
camp=config/diagnosi/f1-architetture-2-rami-campione.json
for j in "collaudo-$col_job/collaudo.json" "inferenza-$inf_job/inferenza.json" "costi-$costi_job/latenza/latenza.json"; do
  test -f "$base/$j"
done
out="$base/punteggio-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_efficienza.py punteggio --collaudo "$base/collaudo-$col_job" \
     --inferenza "$base/inferenza-$inf_job" --costi "$base/costi-$costi_job" --chiave "$DATA_ROOT/f1/mm-1-chiave" \
     --chiave-pilota "$DATA_ROOT/pilota-1/insiemi-1-chiave" --out "$out"; then
  ledger_note ok "F1 efficienza di C3: punteggio dei proiettori valido e lettura registrata applicata -> $out/TABELLA.md"
else
  ledger_note failed "F1 efficienza di C3: confronto dei proiettori non valido o punteggio non riuscito -> $out"
  exit 1
fi
