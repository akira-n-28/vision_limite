#!/usr/bin/env bash
#SBATCH --partition=mat
#SBATCH --account=castelnuovo
#SBATCH --qos=castelnuovo_qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err
set -euo pipefail
op=$1
sha=$2
shift 2
[[ $sha == "${C3_SHA:?}" && $sha =~ ^[0-9a-f]{40}$ && $op == "$SLURM_JOB_NAME" ]] || exit 2
[[ ${SLURM_RESTART_COUNT:-0} == 0 && $SLURM_JOB_ID =~ ^[1-9][0-9]*$ ]] || exit 2
modo=cpu
case "$op" in
  mv-bat-piano) n=0 ;;
  mv-bat-vis)   n=1; modo=gpu ;;
  mv-bat-puro)  n=2; modo=gpu ;;
  mv-bat-fine)  n=3 ;;
  *) exit 2 ;;
esac
[[ $# == "$n" ]] || exit 2
for j in "$@"; do [[ $j =~ ^[1-9][0-9]*$ ]] || exit 2; done
[[ $(IFS=:; echo "$*") == "$BAT_PRIOR" ]] || exit 2
if [[ $BAT_CERTIFICA == 1 ]]; then
  [[ $modo == gpu && -n "$BAT_INCIDENTI" ]] || exit 2
  modo=cpu
else
  [[ $BAT_CERTIFICA == 0 ]] || exit 2
fi
source /home/lebone/vision_limite/config/paths.env
cd "$PROJECT_ROOT"
source slurm/prologue.sh
source slurm/sviluppo.sh
out="$OUTPUT_ROOT/recupero-c3/$SLURM_JOB_ID"
export SEED=20261225 CONFIG_PATH=scripts/batteria_job.py TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
[[ $(git rev-parse HEAD) == "$sha" && $(git branch --show-current) == tesi/c3-essenziale ]]
[[ ! -e "$out" && ! -L "$out" && $HF_HUB_OFFLINE == 1 && $TRANSFORMERS_OFFLINE == 1 ]]
trap sviluppo_esito EXIT
git diff --exit-code HEAD -- . ':(exclude)runs/ledger.tsv'
lagrange_prologue "$modo"
printf ' %q' srun "$RUN_PYTHON" -u -B "$CONFIG_PATH" "$op" "$out" "$@"
echo
srun "$RUN_PYTHON" -u -B "$CONFIG_PATH" "$op" "$out" "$@"
