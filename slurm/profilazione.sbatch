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
# Per confronti: SHA_A DIGEST FASE FILE --coppia SHA_B CPU_A CPU_B [BREVE_A BREVE_B]
# Worktree staccati già preparati, senza cambio di checkout né scritture nei loro ledger.
radice=/home/lebone/vision_limite
export SEED=- CONFIG_PATH=${4:?protocollo} PROTOCOLLO_SHA256=${2:?SHA256} OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
fase=${3:?fase}
modo=gpu
case "$fase" in
  verifica) modo=cpu ;;
  pilota|misura|inferenza|naturale|breve|regime) ;;
  *) exit 2 ;;
esac
cd "$radice"
nota="profilazione $* -> $radice/outputs/profili/$SLURM_JOB_ID"

esegui() {
  export REVISIONE=$1
  shift
  local sorgente="$radice/cache/profili/$REVISIONE"
  if [[ ! -d $sorgente ]]; then sorgente=$radice; fi
  cd "$sorgente"
  test "$(git rev-parse HEAD)" = "$REVISIONE"
  test -z "$(git status --porcelain -- . ':(exclude)runs/ledger.tsv')"
  cmp "$0" slurm/profilazione.sbatch
  source config/paths.env
  source slurm/prologue.sh
  PROJECT_ROOT="$sorgente" lagrange_prologue "$modo"
  git diff HEAD
  sha256sum slurm/{profilazione.sbatch,prologue.sh} scripts/profilazione.py
  srun "$RUN_PYTHON" -u -B scripts/profilazione.py "$fase" "$CONFIG_PATH" "$@"
}
registra() {
  local code=$? stato=ok
  if (( code )); then stato=failed; fi
  PROJECT_ROOT="$radice" ledger_note "$stato" "$nota (uscita $code)"
}

# Il prologo e il ledger operativo sono quelli del primo lato.
primo="$radice/cache/profili/$1"
if [[ ! -d $primo ]]; then primo=$radice; fi
source "$primo/slurm/prologue.sh"
trap registra EXIT
set -x
if [[ ${5:-} == --coppia ]]; then
  [[ $fase == naturale || $fase == breve || $fase == regime ]]
  [[ $CONFIG_PATH == /* && $1 != "$6" ]]
  a=(--verifica "$7")
  b=(--verifica "$8")
  if [[ $fase == regime ]]; then
    a+=(--breve "${9:?}")
    b+=(--breve "${10:?}")
  fi
  esegui "$1" "${a[@]}" --replica 0
  esegui "$6" "${b[@]}" --replica 0
  if [[ $fase != breve ]]; then
    esegui "$6" "${b[@]}" --replica 1
    esegui "$1" "${a[@]}" --replica 1
  fi
else
  esegui "$1" "${@:5}"
fi
