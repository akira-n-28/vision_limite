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
  mv-nm-tensori) n=0 ;;
  mv-nm-origini) n=0; mode=cpu ;;
  mv-nm-copie) n=1 ;;
  mv-nm-chiusura) n=2; mode=cpu ;;
  mv-p2-spazio) n=2; mode=cpu ;;
  mv-p2-diretto) n=3 ;;
  mv-p2-c3) n=4 ;;
  mv-p2-memoria) n=5 ;;
  mv-p2-fine) n=6; mode=cpu ;;
  mv-ri-piano) n=0; mode=cpu ;;
  mv-ri-parita) n=1 ;;
  mv-ri-c3) n=2 ;;
  mv-ri-memoria) n=3 ;;
  mv-ri-diretto) n=4 ;;
  mv-ri-verifica) n=5; mode=cpu ;;
  mv-sc-dati) n=0; mode=cpu ;;
  mv-sc-token) n=1; mode=cpu ;;
  mv-sc-spazio) n=2; mode=cpu ;;
  mv-sc-c3) n=3 ;;
  mv-sc-memoria) n=4 ;;
  mv-sc-diretto) n=5 ;;
  mv-sc-controllo) n=6; mode=cpu ;;
  mv-sc-intermedia) n=7 ;;
  mv-sc-esiti) n=8; mode=cpu ;;
  *) exit 2 ;;
esac
[[ $# == "$n" ]] || exit 2
export TR_PRIOR=""
for j in "$@"; do [[ $j =~ ^[1-9][0-9]*$ ]] || exit 2; TR_PRIOR+=":$j"; done
source /home/lebone/vision_limite/config/paths.env
cd "$PROJECT_ROOT"
source slurm/prologue.sh
out="$OUTPUT_ROOT/recupero-c3/$SLURM_JOB_ID"
export SEED=2026122902 CONFIG_PATH=config/continuazioni_v2.json TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib" PYTHONHASHSEED=0
protocollo=preparazione-8471fb9
ingresso=scripts/calibrazione_job.py
if [[ $op == mv-nm-tensori ]]; then
    protocollo=normuon-confronto-c04fb0e
    ingresso=scripts/normuon_confronto.py
    export SEED=2026123103 CONFIG_PATH=config/normuon_confronto.json
    export PYTHONPATH=src:scripts:tests CUBLAS_WORKSPACE_CONFIG=:4096:8
elif [[ $op == mv-nm-* ]]; then
    protocollo=normuon-calibrazione-c04fb0e
    ingresso=scripts/architetture_job.py
    export SEED=2026123103 CONFIG_PATH=config/architetture_tecnica.json
    export PYTHONPATH=src:scripts:tests CUBLAS_WORKSPACE_CONFIG=:4096:8
    if [[ $mode == cpu ]]; then export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; fi
elif [[ $op == mv-ri-* ]]; then
    protocollo=replay-5e0b483
    ingresso=scripts/replay_job.py
    export SEED=2026122903 CONFIG_PATH=config/replay_immagini.json
    if [[ $mode == cpu ]]; then export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; fi
elif [[ $op == mv-sc-* ]]; then
    protocollo=scienza-360dec1
    ingresso=scripts/continuazioni_job.py
    export SEED=2026122903 CONFIG_PATH=config/continuazioni_scienza.json
    if [[ $mode == cpu ]]; then export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; fi
fi
[[ $(git rev-parse HEAD) == "$sha" && $(git branch --show-current) == tesi/c3-essenziale ]]
[[ ! -e "$out" && ! -L "$out" && $HF_HUB_OFFLINE == 1 && $TRANSFORMERS_OFFLINE == 1 ]]
esito_trainer() {
    local code=$? digest
    if [[ $code == 0 && -f $out/indice.json ]]; then
        digest=$(sha256sum "$out/indice.json") || exit 1
        ledger_note ok "sviluppo $protocollo $sha indice ${digest%% *} (uscita 0)" || exit 1
        exit 0
    fi
    if [[ $code == 0 ]]; then code=1; fi
    ledger_note failed "sviluppo $protocollo $sha $out (uscita $code)"
    exit "$code"
}
trap esito_trainer EXIT
git diff --exit-code HEAD -- . ':(exclude)runs/ledger.tsv'
lagrange_prologue "$mode"
export TMPDIR="$OUTPUT_ROOT/recupero-c3/.tmp-$SLURM_JOB_ID"
mkdir "$TMPDIR"
if [[ $op == mv-p2-spazio ]]; then
    [[ -z ${SLURM_JOB_GPUS:-} && -z ${SLURM_STEP_GPUS:-} ]]
    PYTHONPATH=src:scripts:tests srun "$RUN_PYTHON" -B -m unittest -v test_calibrazione.Ripresa test_preparazione.NumericaV2
fi
if [[ $op == mv-sc-spazio ]]; then
    [[ -z ${SLURM_JOB_GPUS:-} && -z ${SLURM_STEP_GPUS:-} ]]
    srun env PYTHONPATH=src:scripts:tests "$RUN_PYTHON" -B -m unittest -v test_scienza_trainer.Transizione
fi
printf ' %q' srun "$RUN_PYTHON" -u -B "$ingresso"
echo
srun "$RUN_PYTHON" -u -B "$ingresso"
