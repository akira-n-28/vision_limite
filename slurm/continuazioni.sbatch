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
case "$op" in
  mv-nm-tensori|mv-nm-origini|mv-nm-copie|mv-nm-chiusura|mv-ri-piano|mv-ri-parita|mv-ri-c3|mv-ri-memoria|mv-ri-diretto|mv-ri-verifica)
    exec bash /home/lebone/vision_limite/slurm/calibrazione.sbatch "$op" "$sha" "$@" ;;
  mv-p2-dati) n=0 ;;
  mv-p2-token) n=1 ;;
  *) exit 2 ;;
esac
[[ $# == "$n" && -z ${SLURM_JOB_GPUS:-} && -z ${SLURM_STEP_GPUS:-} ]] || exit 2
for j in "$@"; do [[ $j =~ ^[1-9][0-9]*$ ]] || exit 2; done
source /home/lebone/vision_limite/config/paths.env
cd "$PROJECT_ROOT"
source slurm/prologue.sh

out="$OUTPUT_ROOT/recupero-c3/$SLURM_JOB_ID"
export SEED=2026122902 CONFIG_PATH=config/continuazioni_v2.json TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
[[ $(git rev-parse HEAD) == "$sha" && $(git branch --show-current) == tesi/c3-essenziale ]]
[[ ! -e "$out" && ! -L "$out" && $HF_HUB_OFFLINE == 1 && $TRANSFORMERS_OFFLINE == 1 ]]
esito_dati() {
    local code=$? digest
    if [[ $code == 0 && -f $out/indice.json ]]; then
        digest=$(sha256sum "$out/indice.json") || exit 1
        ledger_note ok "sviluppo preparazione-8471fb9 $sha indice ${digest%% *} (uscita 0)" || exit 1
        exit 0
    fi
    if [[ $code == 0 ]]; then code=1; fi
    ledger_note failed "sviluppo preparazione-8471fb9 $sha $out (uscita $code)"
    exit "$code"
}
trap esito_dati EXIT
git diff --exit-code HEAD -- . ':(exclude)runs/ledger.tsv'
lagrange_prologue cpu
printf ' %q' srun "$RUN_PYTHON" -u -B scripts/continuazioni_job.py "$op" "$sha" "$@"
echo
srun "$RUN_PYTHON" -u -B scripts/continuazioni_job.py "$op" "$sha" "$@"
