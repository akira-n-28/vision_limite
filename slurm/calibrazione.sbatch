#!/usr/bin/env bash
#SBATCH --partition=mat
#SBATCH --account=castelnuovo
#SBATCH --qos=castelnuovo_qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --no-requeue
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err
set -euo pipefail
op=$1
sha=$2
shift 2
[[ $sha == "${C3_SHA:?}" && $sha =~ ^[0-9a-f]{40}$ && $op == "$SLURM_JOB_NAME" ]] || exit 2
[[ ${SLURM_RESTART_COUNT:-0} == 0 && $SLURM_JOB_ID =~ ^[1-9][0-9]*$ ]] || exit 2
mode=gpu
case "$op" in
  mv-bw-controllo) n=0; mode=cpu ;;
  mv-bw-math) n=1 ;;
  mv-bw-spazio) n=2; mode=cpu ;;
  mv-bw-copie) n=3 ;;
  mv-bw-finale) n=4; mode=cpu ;;
  *) exit 2 ;;
esac
[[ $# == "$n" ]] || exit 2
export TR_PRIOR=""
for j in "$@"; do [[ $j =~ ^[1-9][0-9]*$ ]] || exit 2; TR_PRIOR+=":$j"; done
source /home/lebone/vision_limite/config/paths.env
cd "$PROJECT_ROOT"
source slurm/prologue.sh
out="$OUTPUT_ROOT/recupero-c3/$SLURM_JOB_ID"
export SEED=20261229 CONFIG_PATH=src/limite_vl/calibrazione.py TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib" PYTHONHASHSEED=0
[[ $(git rev-parse HEAD) == "$sha" && $(git branch --show-current) == tesi/c3-essenziale ]]
[[ ! -e "$out" && ! -L "$out" && $HF_HUB_OFFLINE == 1 && $TRANSFORMERS_OFFLINE == 1 ]]
esito_trainer() {
    local code=$? digest
    if [[ $code == 0 && -f $out/indice.json ]]; then
        digest=$(sha256sum "$out/indice.json") || exit 1
        ledger_note ok "sviluppo backward-57d61b9 $sha indice ${digest%% *} (uscita 0)" || exit 1
        exit 0
    fi
    if [[ $code == 0 ]]; then code=1; fi
    ledger_note failed "sviluppo backward-57d61b9 $sha $out (uscita $code)"
    exit "$code"
}
trap esito_trainer EXIT
git diff --exit-code HEAD -- . ':(exclude)runs/ledger.tsv'
lagrange_prologue "$mode"
export TMPDIR="$OUTPUT_ROOT/recupero-c3/.tmp-$SLURM_JOB_ID"
mkdir "$TMPDIR"
if [[ $op == mv-bw-controllo ]]; then
    [[ -z ${SLURM_JOB_GPUS:-} && -z ${SLURM_STEP_GPUS:-} ]]
    PYTHONPATH=src:scripts:tests srun "$RUN_PYTHON" -B -m unittest -v test_calibrazione.Ripresa test_backward test_interruzione
fi
srun "$RUN_PYTHON" -u -B scripts/calibrazione_job.py
