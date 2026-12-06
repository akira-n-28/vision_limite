#!/usr/bin/env bash
# Efficienza di C3 (docs/SCHEDA_PILOTA_1.md §25), sintesi CPU: scripts/f1_efficienza.py sintesi. Batch 1 del job di
# batching contro l'inferenza della configurazione scelta, effetto delle divergenze sul punteggio (uscite del campione
# sostituite in quelle complete), tabella dei tre interventi (proiettori, loss, batching). Solo sviluppo.
# Uso: sbatch --dependency=afterok:<punteggio>:<batch>,afterany:<loss> --kill-on-invalid-dep=yes \
#        slurm/f1_efficienza_sintesi_cpu.sbatch <job punteggio> <job batch> <job loss> <job inferenza>
#SBATCH --job-name=lvl-effic-sintesi
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
uso="uso: sbatch slurm/f1_efficienza_sintesi_cpu.sbatch <job punteggio> <job batch> <job loss> <job inferenza>"
pun_job="${1:?$uso}" bat_job="${2:?$uso}" loss_job="${3:?$uso}" inf_job="${4:?$uso}"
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
out="$base/sintesi-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_efficienza.py sintesi --punteggio "$base/punteggio-$pun_job" \
     --batch "$base/batch-$bat_job" --loss "$base/loss-$loss_job" --inferenza "$base/inferenza-$inf_job" \
     --chiave "$DATA_ROOT/f1/mm-1-chiave" --chiave-pilota "$DATA_ROOT/pilota-1/insiemi-1-chiave" --out "$out"; then
  ledger_note ok "F1 efficienza di C3: sintesi dei tre interventi -> $out/SINTESI.md"
else
  ledger_note failed "F1 efficienza di C3: sintesi non valida -> $out"
  exit 1
fi
