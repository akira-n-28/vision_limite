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
mode=cpu
case "$op" in
  mv-f-ammissione) n=0 ;;
  mv-f-nucleo) n=1; mode=gpu ;;
  mv-f-raccordo) n=2 ;;
  mv-f-diagnosi) n=3; mode=gpu ;;
  mv-f-esiti) n=4 ;;
  mv-rb-piano) n=0 ;;
  mv-rb-inferenza) n=1; mode=gpu ;;
  mv-rb-voto) n=2 ;;
  *) exit 2 ;;
esac
[[ $# == "$n" ]] || exit 2
for j in "$@"; do [[ $j =~ ^[1-9][0-9]*$ ]] || exit 2; done
if [[ ${FIN_SOLO_CPU:-0} == 1 ]]; then
    [[ -n ${FIN_INCIDENTI:-} && $mode == gpu ]] || exit 2
    mode=cpu
fi
source /home/lebone/vision_limite/config/paths.env
cd "$PROJECT_ROOT"
source slurm/prologue.sh
out="$OUTPUT_ROOT/recupero-c3/$SLURM_JOB_ID"
export SEED=2026123001 CONFIG_PATH=config/continuazioni_finale.json TOKENIZERS_PARALLELISM=false
nome=batteria-21a7b66
prove=(test_finale_voto test_finale_piano test_finale_registro)
if [[ $op == mv-rb-* ]]; then
    export SEED=2026123101 CONFIG_PATH=config/replay_batteria.json
    nome=replay-batteria-8d0c76f
    prove+=(test_r1_piano test_r1_stati test_r1_job)
fi
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib" PYTHONHASHSEED=0
[[ $(git rev-parse HEAD) == "$sha" && $(git rev-parse 'HEAD^{tree}') == "$R2_TREE" ]]
[[ $(git branch --show-current) == tesi/c3-essenziale ]]
[[ ! -e "$out" && ! -L "$out" && $HF_HUB_OFFLINE == 1 && $TRANSFORMERS_OFFLINE == 1 ]]
esito_finale() {
    local code=$? digest
    if [[ $code == 0 && -f $out/indice.json ]]; then
        digest=$(sha256sum "$out/indice.json") || exit 1
        ledger_note ok "sviluppo $nome $sha indice ${digest%% *} (uscita 0)" || exit 1
        exit 0
    fi
    if [[ $code == 0 ]]; then code=1; fi
    ledger_note failed "sviluppo $nome $sha $out (uscita $code)"
    exit "$code"
}
trap esito_finale EXIT
git diff --exit-code HEAD -- . ':(exclude)runs/ledger.tsv'
lagrange_prologue "$mode"
export TMPDIR="$OUTPUT_ROOT/recupero-c3/.tmp-$SLURM_JOB_ID"
mkdir "$TMPDIR"
if [[ $mode == cpu ]]; then
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    [[ -z ${SLURM_JOB_GPUS:-} && -z ${SLURM_STEP_GPUS:-} ]]
fi
if [[ $n == 0 ]]; then
    srun env PYTHONPATH=src:scripts:tests "$RUN_PYTHON" -B -m unittest -v "${prove[@]}"
fi
printf ' %q' srun "$RUN_PYTHON" -u -B scripts/finale_job.py "$@"
echo
srun "$RUN_PYTHON" -u -B scripts/finale_job.py "$@"
