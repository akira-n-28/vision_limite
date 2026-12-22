#!/usr/bin/env bash
# sbatch [--gres=gpu:1] slurm/profilazione.sbatch SHA SHA256 FASE PROTOCOLLO [--verifica ID] [--pilota ID]
# Solo verifica su CPU. Le fasi GPU richiedono --gres e afterok dei prerequisiti.
#SBATCH --job-name=lvl-profilo
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:35:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err
set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
cd "$PROJECT_ROOT"
export SEED=- CONFIG_PATH=${4:?protocollo} PROTOCOLLO_SHA256=${2:?SHA256} REVISIONE=${1:?SHA} OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
source slurm/prologue.sh
shift 2
modo=gpu
case "$1" in
  verifica) modo=cpu ;;
  pilota|misura|inferenza) ;;
  *) exit 2 ;;
esac
nota="profilazione $* a $REVISIONE -> $OUTPUT_ROOT/profili/$SLURM_JOB_ID"
trap 'code=$?; if (( code )); then ledger_note failed "$nota (uscita $code)"; else ledger_note ok "$nota"; fi' EXIT
lagrange_prologue "$modo"
test "$(git rev-parse HEAD)" = "$REVISIONE"
git diff HEAD
test -z "$(git status --porcelain -- . ':(exclude)runs/ledger.tsv')"
set -x
srun "$RUN_PYTHON" -u -B scripts/profilazione.py "$@"
