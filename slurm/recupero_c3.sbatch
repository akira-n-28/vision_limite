#!/usr/bin/env bash
#SBATCH --job-name=lvl-recupero
#SBATCH --partition=mat
#SBATCH --account=castelnuovo
#SBATCH --qos=castelnuovo_qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
cd "$PROJECT_ROOT"
source slurm/prologue.sh
op=$1
sha=$2
shift 2
out="$OUTPUT_ROOT/recupero-c3/$SLURM_JOB_ID"
modo=cpu
case "$op" in
  mv-mt-cpu|mv-mt-fine)
      [[ $sha == "${C3_SHA:?}" && $sha =~ ^[0-9a-f]{40}$ && $op == "$SLURM_JOB_NAME" ]] || exit 2
      [[ $op == mv-mt-cpu && $# == 0 || $op == mv-mt-fine && $# == 5 ]] || exit 2
      for id in "$@"; do [[ $id =~ ^[1-9][0-9]*$ ]] || exit 2; done
      [[ -z ${SLURM_JOB_GPUS:-} && -z ${SLURM_STEP_GPUS:-} ]] || exit 2
      args=(scripts/matrice_catena.py "$op" "$out" "$@") ;;
  mv-mat-estendi|mv-mat-controllo)
      [[ $sha == "${C3_SHA:?}" && $sha =~ ^[0-9a-f]{40}$ && $op == "$SLURM_JOB_NAME" ]] || exit 2
      [[ $op == mv-mat-estendi && $# == 0 || $op == mv-mat-controllo && $# == 1 && ${1:-} =~ ^[1-9][0-9]*$ ]] || exit 2
      [[ -z ${SLURM_JOB_GPUS:-} && -z ${SLURM_STEP_GPUS:-} ]] || exit 2
      (( SLURM_CPUS_ON_NODE <= 8 && SLURM_MEM_PER_NODE <= 65536 ))
      args=(scripts/matrice_job.py "$op" "$out" "$@") ;;
  mv-sol-cpu|mv-sol-rc|mv-sol-re|mv-sol-puro|mv-sol-sonde|mv-sol-fine)
      [[ $sha == "${C3_SHA:?}" && $sha =~ ^[0-9a-f]{40}$ && $op == "$SLURM_JOB_NAME" ]] || exit 2
      for id in "$@"; do [[ $id =~ ^[1-9][0-9]*$ ]] || exit 2; done
      case "$op" in
        mv-sol-cpu) n=0 ;;
        mv-sol-rc) n=1; modo=gpu ;;
        mv-sol-re) n=2; modo=gpu ;;
        mv-sol-puro) n=3; modo=gpu ;;
        mv-sol-sonde) n=4; modo=gpu ;;
        mv-sol-fine) n=5 ;;
      esac
      [[ $# == "$n" ]] || exit 2
      args=(scripts/soluzione_job.py "$op" "$out" "$@") ;;
  mv-cp-cpu|mv-cp-v-oc|mv-cp-v-rc|mv-cp-v-re|mv-cp-v-oe|mv-cp-fine)
      [[ $sha == "${C3_SHA:?}" && $sha =~ ^[0-9a-f]{40}$ && $op == "$SLURM_JOB_NAME" ]] || exit 2
      for id in "$@"; do [[ $id =~ ^[1-9][0-9]*$ ]] || exit 2; done
      case "$op" in
        mv-cp-cpu) n=0 ;;
        mv-cp-v-oc) n=5; modo=gpu ;;
        mv-cp-v-rc) n=6; modo=gpu ;;
        mv-cp-v-re) n=7; modo=gpu ;;
        mv-cp-v-oe) n=8; modo=gpu ;;
        mv-cp-fine) n=9 ;;
      esac
      [[ $# == "$n" ]] || exit 2
      args=(scripts/continuazione_job.py "$op" "$out" "$@") ;;
  mv-sv-cpu|mv-sv-zero|mv-sv-v-oc|mv-sv-v-rc|mv-sv-v-re|mv-sv-v-oe|mv-sv-fine)
      [[ $sha == "${C3_SHA:?}" && $sha =~ ^[0-9a-f]{40}$ && $op == "$SLURM_JOB_NAME" ]] || exit 2
      for id in "$@"; do [[ $id =~ ^[1-9][0-9]*$ ]] || exit 2; done
      case "$op" in
        mv-sv-cpu) n=0 ;;
        mv-sv-zero) n=1; modo=gpu ;;
        mv-sv-v-oc) n=6; modo=gpu ;;
        mv-sv-v-rc) n=7; modo=gpu ;;
        mv-sv-v-re) n=8; modo=gpu ;;
        mv-sv-v-oe) n=9; modo=gpu ;;
        mv-sv-fine) n=10 ;;
      esac
      [[ $# == "$n" ]] || exit 2
      args=(scripts/sviluppo_job.py "$op" "$out" "$@") ;;
  mv-rms-cpu|mv-rms-fisso|mv-rms-compatta|mv-rms-esplicita)
      [[ $sha == "${C3_SHA:?}" && $sha =~ ^[0-9a-f]{40}$ && $op == "$SLURM_JOB_NAME" ]] || exit 2
      for id in "$@"; do [[ $id =~ ^[1-9][0-9]*$ ]] || exit 2; done
      case "$op" in
        mv-rms-cpu) [[ $# == 0 ]] || exit 2 ;;
        mv-rms-fisso) [[ $# == 1 ]] || exit 2; modo=gpu ;;
        mv-rms-compatta) [[ $# == 2 ]] || exit 2; modo=gpu ;;
        mv-rms-esplicita) [[ $# == 3 ]] || exit 2; modo=gpu ;;
      esac
      args=(scripts/rms_memoria.py "$op" "$out" "$@") ;;
  mv-ingressi|mv-segnale|mv-percorsi)
      [[ $sha == "${C3_SHA:?}" && $sha =~ ^[0-9a-f]{40}$ && $op == "$SLURM_JOB_NAME" ]]
      for id in "$@"; do [[ $id =~ ^[0-9]+$ ]] || exit 2; done
      case "$op" in
        mv-ingressi) [[ $# == 0 ]] || exit 2 ;;
        mv-segnale) [[ $# == 1 ]] || exit 2; modo=gpu ;;
        mv-percorsi) [[ $# == 2 ]] || exit 2; modo=gpu ;;
      esac
      args=(scripts/diagnosi_memoria.py "$op" "$out" "$@") ;;
  mv-pre|mv-cpu|mv-cache|mv-c3|mv-diretto|mv-memoria)
      for id in "$@"; do [[ $id =~ ^[0-9]+$ ]] || exit 2; done
      case "$op" in
        mv-pre) [[ $# == 0 ]] || exit 2 ;;
        mv-cpu) [[ $# == 1 ]] || exit 2 ;;
        mv-cache) [[ $# == 2 ]] || exit 2; modo=gpu ;;
        mv-c3) [[ $# == 3 ]] || exit 2; modo=gpu ;;
        mv-diretto) [[ $# == 4 ]] || exit 2; modo=gpu ;;
        mv-memoria) [[ $# == 5 ]] || exit 2; modo=gpu ;;
      esac
      [[ $sha == "${C3_SHA:?}" ]]
      args=(scripts/memoria_cpu.py "$op" "$out" "$@") ;;
  pv-valori-pre|pv-valori-gpu|pv-valori-cpu)
      case "$op" in
        pv-valori-pre) [[ $# == 0 ]] || exit 2 ;;
        pv-valori-gpu)
            [[ $# == 2 && $1 =~ ^[0-9]+$ && $2 =~ ^(I|T|VT)$ ]] || exit 2
            modo=gpu ;;
        pv-valori-cpu)
            [[ $# == 4 ]] || exit 2
            for id in "$@"; do [[ $id =~ ^[0-9]+$ ]] || exit 2; done ;;
      esac
      args=(scripts/valori_c3.py "$op" "$out" "$@") ;;
  pv-premesse-pre|pv-premesse-gpu|pv-premesse-cpu|pv-premesse-rapporto)
      case "$op" in
        pv-premesse-pre) [[ $# == 0 ]] || exit 2 ;;
        pv-premesse-rapporto) [[ $# == 1 && $1 =~ ^[0-9]+$ ]] || exit 2 ;;
        pv-premesse-gpu)
            [[ ( $# == 2 || $# == 3 ) && $1 =~ ^[0-9]+$ && $2 =~ ^(rif|I|S|V|T|VT)$ &&
               ${3:-0} =~ ^[0-9]+$ ]] || exit 2
            modo=gpu ;;
        pv-premesse-cpu)
            [[ $# == 7 ]] || exit 2
            for id in "$@"; do [[ $id =~ ^[0-9]+$ ]] || exit 2; done ;;
      esac
      args=(scripts/sensibilita_c3.py "$op" "$out" "$@") ;;
  pv-finale-pre|pv-finale-genera|pv-finale-rileggi|pv-finale-voti|pv-finale-analisi)
      case "$op" in
        pv-finale-pre) [[ $# == 0 ]] || exit 2 ;;
        pv-finale-genera)
            [[ ( $# == 3 || $# == 4 ) && $1 =~ ^[0-9]+$ && $2 =~ ^(rif|I|S|V|T|VT)$ &&
               $3 =~ ^[0-9]+$ && ${4:-0} =~ ^[0-9]+$ ]] || exit 2
            modo=gpu ;;
        pv-finale-rileggi|pv-finale-analisi) [[ $# == 1 && $1 =~ ^[0-9]+$ ]] || exit 2 ;;
        pv-finale-voti) [[ $# == 7 ]] || exit 2
            for id in "$@"; do [[ $id =~ ^[0-9]+$ ]] || exit 2; done ;;
      esac
      args=(scripts/prevenzione_finale.py "$op" "$out" "$@") ;;
  pv-fonti|pv-controllo|pv-memoria|pv-genera|pv-punteggio)
      case "$op" in
        pv-fonti) [[ $# == 0 ]] || exit 2 ;;
        pv-controllo) [[ $# == 5 ]] || exit 2 ;;
        pv-memoria) [[ $# == 1 ]] || exit 2; modo=gpu ;;
        pv-genera) [[ $# == 5 && $3 =~ ^(I|S|V|T|VT)$ ]] || exit 2; modo=gpu ;;
        pv-punteggio) [[ $# == 1 ]] || exit 2 ;;
      esac
      args=(scripts/prevenzione_traiettoria.py "$op" "$out" "$@") ;;
  prev-riserve|prev-dati|prev-pacchetti|prev-verifica|prev-tecnica|prev-zero|prev-calibra|prev-esito)
      for id in "$@"; do [[ $id =~ ^[0-9]+$ ]] || exit 2; done
      case "$op" in prev-zero|prev-calibra) modo=gpu ;; esac
      args=(scripts/prevenzione_c3.py "$op" "$out" "$@") ;;
  dati) [[ $# == 0 ]] || exit 2
        out="$DATA_ROOT/recupero-c3/$SLURM_JOB_ID"
        args=(scripts/recupero_dati.py "$out") ;;
  pacchetti) [[ $# == 1 && $1 =~ ^[0-9]+$ ]] || exit 2
             out="$DATA_ROOT/recupero-c3/pacchetti-$SLURM_JOB_ID"
             args=(scripts/recupero_pacchetti.py "$DATA_ROOT/recupero-c3/$1" "$out") ;;
  verifica) [[ $# == 0 ]] || exit 2
            args=(scripts/recupero_verifica.py "$out") ;;
  tecnico) [[ $# == 1 && $1 =~ ^[0-9]+$ ]] || exit 2
           modo=gpu
           args=(scripts/recupero_tecnico.py "$out" "$OUTPUT_ROOT/recupero-c3/$1") ;;
  diagnosi-piano|diagnosi-gpu|diagnosi-verifica|rami-piano|rami-gpu|rami-verifica)
      case "$op" in
        rami-piano) [[ $# == 0 ]] || exit 2 ;;
        rami-gpu) [[ $# == 2 && $1 =~ ^[0-9]+$ && $2 =~ ^(collaudo|(grafici|nt)-[CR]-[0-3])$ ]] || exit 2 ;;
        rami-verifica) [[ $# == 18 ]] || exit 2
                       for id in "$@"; do [[ $id =~ ^[0-9]+$ ]] || exit 2; done ;;
      esac
      [[ $op != *-gpu ]] || modo=gpu
      args=(scripts/diagnosi_c3.py "$op" "$out" "$@") ;;
  pannelli|ricette|esito|inferenza|punteggio)
      [[ $op != inferenza ]] || modo=gpu
      args=(scripts/recupero_sviluppo.py "$op" "$out" "$@") ;;
  *) exit 2 ;;
esac
export SEED=20261223 CONFIG_PATH=src/limite_vl/recupero_c3.py
if [[ $op == mv-mt-* ]]; then
  export SEED=20261225 CONFIG_PATH=scripts/matrice_catena.py TOKENIZERS_PARALLELISM=false
elif [[ $op == mv-mat-* ]]; then
  export SEED=20261228 CONFIG_PATH=config/matrice_estensione.json TOKENIZERS_PARALLELISM=false
elif [[ $op == mv-sol-* ]]; then
  export SEED=20261225 CONFIG_PATH=scripts/soluzione_piano.py TOKENIZERS_PARALLELISM=false
elif [[ $op == mv-sv-* || $op == mv-cp-* ]]; then
  export SEED=20261225 CONFIG_PATH=scripts/sviluppo_piano.py TOKENIZERS_PARALLELISM=false
elif [[ $op == mv-* ]]; then
  export SEED=20261225 CONFIG_PATH=config/runs/prevenzione-c3-vt.json TOKENIZERS_PARALLELISM=false
elif [[ ${args[0]} == scripts/prevenzione_c3.py || $op == pv-* ]]; then
  export SEED=20261225 CONFIG_PATH=config/prevenzione_c3.json TOKENIZERS_PARALLELISM=false
  [[ -z $(git ls-files --others --exclude-standard) ]]
elif [[ ${args[0]} == scripts/diagnosi_c3.py ]]; then
  export CONFIG_PATH=config/diagnosi_c3.json
  [[ $op != rami-* ]] || export CONFIG_PATH=config/diagnosi_rami.json
  [[ -z $(git ls-files --others --exclude-standard) ]]
elif [[ ${args[0]} == scripts/recupero_sviluppo.py ]]; then
  export CONFIG_PATH=scripts/recupero_sviluppo.py
  [[ $op != punteggio && $op != pannelli ]] || export SEED=20261224
  [[ -z $(git ls-files --others --exclude-standard) ]]
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
trap 'code=$?; stato=failed; if [[ $code == 0 ]]; then stato=ok; fi; ledger_note "$stato" "recupero C3 $sha ${args[*]} (uscita $code)"' EXIT
if [[ $op == mv-sv-* || $op == mv-cp-* || $op == mv-sol-* || $op == mv-mat-* || $op == mv-mt-* ]]; then
  source slurm/sviluppo.sh
  trap sviluppo_esito EXIT
fi
lagrange_prologue "$modo"
if [[ $op == mv-* || $op == pv-finale-* || $op == pv-premesse-* || $op == pv-valori-* ]]; then
  assegnazione=$(scontrol show job -o "$SLURM_JOB_ID")
  [[ " $assegnazione " == *" Partition=mat "* && " $assegnazione " == *" Account=castelnuovo "* &&
     " $assegnazione " == *" QOS=castelnuovo_qos "* ]]
  (( SLURM_CPUS_ON_NODE <= 12 && SLURM_MEM_PER_NODE > 0 && SLURM_MEM_PER_NODE <= 153600 ))
  [[ $HF_HUB_OFFLINE == 1 && $TRANSFORMERS_OFFLINE == 1 ]]
fi
if [[ $op == pv-* ]]; then
  [[ $sha == "${C3_SHA:?}" ]]
  "$RUN_PYTHON" -B scripts/prevenzione_guardia.py "$op"
fi
[[ $(git rev-parse HEAD) == "$sha" ]]
git diff --exit-code HEAD -- . ':(exclude)runs/ledger.tsv'
test -x "$RUN_PYTHON"
test ! -e "$out"
mkdir -p "$MPLCONFIGDIR"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
printf ' %q' srun "$RUN_PYTHON" -u -B "${args[@]}"
echo
srun "$RUN_PYTHON" -u -B "${args[@]}"
