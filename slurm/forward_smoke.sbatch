#!/usr/bin/env bash
# Collaudo minimo di inferenza (scripts/forward_smoke.py): un solo forward di Limite 1B - Violetto su una GPU con
# venvs/current, offline, dallo snapshot locale fissato. Controlla device, forma e valori finiti dei logits; esce con
# codice diverso da zero se un controllo fallisce. Rapporto in outputs/forward_smoke/forward-<jobid>.json.
#SBATCH --job-name=lvl-forward-smoke
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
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
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

mkdir -p "$OUTPUT_ROOT/forward_smoke"
out="$OUTPUT_ROOT/forward_smoke/forward-${SLURM_JOB_ID}.json"
if srun "$RUN_PYTHON" -u -B scripts/forward_smoke.py --out "$out"; then
  ledger_note ok "forward di Violetto su GPU con venvs/current: controlli superati -> $out"
else
  ledger_note failed "forward di Violetto su GPU con venvs/current: controllo fallito o errore -> $out"
  exit 1
fi
