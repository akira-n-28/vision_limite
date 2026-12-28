#!/usr/bin/env bash
# Ingresso unico del training: scripts/pilota1_addestramento.py ricetta <run>.json (formato limite-vl-ricetta/1,
# limite_vl.ricetta). La ricetta identifica modello e adapter iniziale, corpus, piano di consumo (seme, epoche, esempi
# per passo), addestramento, valutazioni e destinazione (sotto $OUTPUT_ROOT/runs/). Il launcher passa al trainer
# l'eventuale limite e gestisce risorse, ambiente e provenienza (slurm/prologue.sh, ledger). Il trainer verifica
# corpus, piano, adapter iniziale e pesi, registra ricetta, config e piano nella destinazione e addestra consumando il
# piano registrato. Se la destinazione esiste riprende dall'ultimo checkpoint valido, solo con ricetta, config e piano
# uguali e con consumati.tsv uguale al piano coppia per coppia fino a quel checkpoint; altrimenti si ferma. Un solo job
# scrive in una destinazione: se un altro la tiene (lock .<nome>.lock accanto alla destinazione) il trainer esce con 4
# prima di scrivere; dopo la fine o la cancellazione di quel job lo stesso comando riprende. Un cambio di batch o seme si
# fa nella sola ricetta (con una destinazione nuova).
# Prima del lancio: sbatch slurm/train_verifica_cpu.sbatch con la stessa ricetta.
# Uso: sbatch slurm/train.sbatch config/runs/<run>.json [--fino-al-passo N]
# Tempo diverso: sbatch --time=HH:MM:SS ...
# N conta gli aggiornamenti dall'inizio del run, anche in ripresa. Senza limite si completa il piano.
#SBATCH --job-name=lvl-train
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:30:00
#SBATCH --no-requeue
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
continua=""
if [[ $# == 4 && $4 == --continua && $2 == --fino-al-passo && $3 == 8192 ]]; then
  continua=1
  limite=" --fino-al-passo 8192"
elif [[ $# == 1 && -n $1 ]]; then
  limite=""
elif [[ $# == 3 && -n $1 && $2 == --fino-al-passo && $3 =~ ^0*[1-9][0-9]*$ ]]; then
  limite=" --fino-al-passo $3"
else
  echo "uso: sbatch slurm/train.sbatch config/runs/<run>.json [--fino-al-passo N]" >&2
  exit 2
fi
ricetta="$1"
sviluppo=""
matrice=""
if [[ ${SLURM_JOB_NAME:-} == mv-mt-* || $ricetta =~ mv-(c3|diretto)-(compatta|esplicita) ]]; then
  [[ -z $continua && $limite == " --fino-al-passo 8192" && ${C3_SHA:-} =~ ^[0-9a-f]{40}$ &&
     ${SV_PRIOR:-} =~ ^[1-9][0-9]*(:[1-9][0-9]*)*$ ]] || exit 2
  IFS=: read -r -a precedenti <<< "$SV_PRIOR"
  case ${SLURM_JOB_NAME:-} in
    mv-mt-cc) matrice=c3-compatta; n=1 ;;
    mv-mt-de) matrice=diretto-esplicita; n=2 ;;
    mv-mt-ce) matrice=c3-esplicita; n=3 ;;
    mv-mt-dc) matrice=diretto-compatta; n=4 ;;
    *) exit 2 ;;
  esac
  [[ ${#precedenti[@]} == "$n" && $ricetta == "config/runs/mv-$matrice.json" ]] || exit 2
elif [[ -n $continua || ${SLURM_JOB_NAME:-} == mv-cp-t-* ]]; then
  [[ -n $continua && $ricetta =~ ^config/runs/mv-sviluppo-1024-(oc|rc|re|oe)\.json$ ]] || exit 2
  sviluppo=${BASH_REMATCH[1]}
  [[ ${C3_SHA:-} =~ ^[0-9a-f]{40}$ && ${SLURM_JOB_NAME:-} == mv-cp-t-"$sviluppo" &&
     ${SV_PRIOR:-} =~ ^[1-9][0-9]*(:[1-9][0-9]*)*$ ]] || exit 2
  IFS=: read -r -a precedenti <<< "$SV_PRIOR"
  case $sviluppo in oc) n=1 ;; rc) n=2 ;; re) n=3 ;; oe) n=4 ;; esac
  [[ ${#precedenti[@]} == "$n" ]] || exit 2
elif [[ $ricetta == *mv-sviluppo-1024* || ${SLURM_JOB_NAME:-} == mv-sv-t-* || ${SLURM_JOB_NAME:-} == mv-ct-t-* ]]; then
  exit 2
fi
source /home/lebone/vision_limite/config/paths.env
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
test -f "$ricetta"
# Solo per il registro: seme e destinazione dalla ricetta (il trainer la valida e risolve i percorsi da sé).
read -r seme dest < <("$RUN_PYTHON" -I -c 'import json, os, sys; r = json.load(open(sys.argv[1]))
print(r["piano"]["seme"], os.path.expandvars(r["destinazione"]))' "$ricetta")
export SEED="$seme" CONFIG_PATH="$ricetta"
source slurm/prologue.sh
if [[ -n $matrice ]]; then
  sha=$C3_SHA
  out="$OUTPUT_ROOT/recupero-c3/$SLURM_JOB_ID"
  source slurm/sviluppo.sh
  trap sviluppo_esito EXIT
  [[ $seme == 20261225 && $dest == "$OUTPUT_ROOT/runs/mv-$matrice" && ! -e $dest && ! -L $dest ]]
  [[ $(git rev-parse HEAD) == "$sha" && ! -e $out && ! -L $out && ! -L $ricetta ]]
  git diff --exit-code HEAD -- . ':(exclude)runs/ledger.tsv'
  export TOKENIZERS_PARALLELISM=false
elif [[ -n $sviluppo ]]; then
  sha=$C3_SHA
  out="$OUTPUT_ROOT/recupero-c3/$SLURM_JOB_ID"
  source slurm/sviluppo.sh
  trap sviluppo_esito EXIT
  [[ $seme == 20261225 && $dest == "$OUTPUT_ROOT/runs/mv-sviluppo-1024-$sviluppo" ]]
  [[ -d $dest && ! -L $dest && ! -L $ricetta ]]
  [[ $(git rev-parse HEAD) == "$sha" && ! -e $out ]]
  git diff --exit-code HEAD -- . ':(exclude)runs/ledger.tsv'
  export TOKENIZERS_PARALLELISM=false
fi
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
nvidia-smi --query-gpu=pci.bus_id,name,uuid --format=csv,noheader || true
echo "destinazione: $dest"

if [[ -n $matrice ]]; then
  srun "$RUN_PYTHON" -u -B scripts/pilota1_addestramento.py ricetta "$@"
  exit 0
elif [[ -n $sviluppo ]]; then
  assegnazione=$(scontrol show job -o "$SLURM_JOB_ID")
  [[ " $assegnazione " == *" Partition=mat "* && " $assegnazione " == *" Account=castelnuovo "* &&
     " $assegnazione " == *" QOS=castelnuovo_qos "* ]]
  (( SLURM_CPUS_ON_NODE <= 12 && SLURM_MEM_PER_NODE > 0 && SLURM_MEM_PER_NODE <= 153600 ))
  srun "$RUN_PYTHON" -u -B scripts/continuazione_job.py prima "$@"
  srun "$RUN_PYTHON" -u -B scripts/pilota1_addestramento.py ricetta "$@"
  exit 0
fi
prevenzione=""
if [[ $ricetta =~ ^config/runs/prevenzione-c3-(s|v|t|vt)\.json$ ]]; then
  prevenzione=${BASH_REMATCH[1]^^}
  export TOKENIZERS_PARALLELISM=false
  trap 'ledger_note failed "controlli iniziali training $ricetta"' ERR
  [[ $seme == 20261225 && $limite == " --fino-al-passo 8192" && ! -e $dest ]]
  "$RUN_PYTHON" -B scripts/prevenzione_guardia.py train
  "$RUN_PYTHON" -B -c 'import torch; assert torch.cuda.device_count()==1 and "H100 NVL" in torch.cuda.get_device_name()'
  trap - ERR
elif [[ $ricetta == config/runs/recupero-c3-[abc].json ]]; then
  [[ $(git rev-parse HEAD) == "${C3_SHA:?}" && $limite == " --fino-al-passo 256" ]]
  git diff --exit-code HEAD -- . ':(exclude)runs/ledger.tsv'
  [[ -z $(git ls-files --others --exclude-standard) ]]
  nvidia-smi --query-gpu=name --format=csv,noheader | grep -q 'H100 NVL'
fi
set +e
srun "$RUN_PYTHON" -u -B scripts/pilota1_addestramento.py ricetta "$@"
code=$?
set -e
if [[ $code == 0 && -n $prevenzione ]]; then
  srun "$RUN_PYTHON" -u -B scripts/prevenzione_traiettoria.py produzione \
    "$OUTPUT_ROOT/recupero-c3/$SLURM_JOB_ID" "$prevenzione" || {
    ledger_note failed "training $ricetta terminato, verifica di produzione fallita -> $dest"
    exit 1
  }
fi
if [[ $code == 0 && $ricetta == config/runs/recupero-c3-[abc].json ]]; then
  # Evidenza indipendente, nello stesso job, prima di liberare le dipendenze.
  srun "$RUN_PYTHON" -u -B scripts/recupero_run.py "$ricetta" || {
    ledger_note failed "training $ricetta completato, errore di registrazione del checkpoint -> $dest"
    exit 1
  }
fi
descrizione="training dalla ricetta $ricetta$limite"
case $code in
  0) ledger_note ok "$descrizione (sha256 $(sha256sum "$ricetta" | cut -c1-16)): conforme -> $dest" ;;
  4) ledger_note failed "$descrizione: destinazione occupata da un altro job, nessuna scrittura -> $dest"
     exit 4 ;;
  *) ledger_note failed "$descrizione: non conforme, rifiutato o interrotto (uscita $code) -> $dest (stesso comando per riprendere)"
     exit 1 ;;
esac
