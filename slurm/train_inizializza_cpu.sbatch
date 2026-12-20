#!/usr/bin/env bash
# Uso: sbatch slurm/train_inizializza_cpu.sbatch config/runs/<run>.json
# Il comando Python pubblica solo in una cartella nuova e stampa il percorso della ricetta definitiva.
#SBATCH --job-name=lvl-train-inizializza
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
if [[ $# != 1 || -z ${1:-} ]]; then
  echo "uso: sbatch slurm/train_inizializza_cpu.sbatch config/runs/<run>.json" >&2
  exit 2
fi
source /home/lebone/vision_limite/config/paths.env
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
[[ -f $1 ]] || { echo "file non trovato: $1" >&2; exit 2; }
# Solo provenienza. Anche una ricetta senza seme passa a inizializza per la diagnosi e l'esito.
seme=$("$RUN_PYTHON" -I -c 'import json, sys
print(json.dumps(json.load(open(sys.argv[1]))["modello"]["adapter_iniziale"]["seme"]))' "$1" 2>/dev/null) || seme=-
export SEED="$seme" CONFIG_PATH="$1"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

nota="inizializzazione CPU da $CONFIG_PATH (seme pesi $SEED, commit $(git rev-parse HEAD))"
if ricetta=$(srun "$RUN_PYTHON" -u -B scripts/pilota1_addestramento.py inizializza "$CONFIG_PATH"); then
  echo "ricetta definitiva: $ricetta"
  ledger_note ok "$nota -> $ricetta"
else
  code=$?
  ledger_note failed "$nota: uscita $code"
  exit "$code"
fi
