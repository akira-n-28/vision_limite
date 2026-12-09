#!/usr/bin/env bash
# Ingresso unico del training: scripts/pilota1_addestramento.py ricetta <run>.json (formato limite-vl-ricetta/1,
# limite_vl.ricetta). La ricetta identifica modello e adapter iniziale, corpus, piano di consumo (seme, epoche, esempi
# per passo), addestramento, valutazioni e destinazione (sotto $OUTPUT_ROOT/runs/); questo launcher dà solo risorse,
# ambiente (config/paths.env, venvs/current, offline) e provenienza (slurm/prologue.sh, ledger). Il trainer verifica
# corpus, piano, adapter iniziale e pesi, registra ricetta, config e piano nella destinazione e addestra consumando il
# piano registrato. Se la destinazione esiste riprende dall'ultimo checkpoint valido, solo con ricetta, config e piano
# uguali e con consumati.tsv uguale al piano coppia per coppia fino a quel checkpoint; altrimenti si ferma. Un solo job
# scrive in una destinazione: se un altro la tiene (lock .<nome>.lock accanto alla destinazione) il trainer esce con 4
# prima di scrivere; dopo la fine o la cancellazione di quel job lo stesso comando riprende. Un cambio di batch o seme si
# fa nella sola ricetta (con una destinazione nuova).
# Prima del lancio: sbatch slurm/train_verifica_cpu.sbatch con la stessa ricetta.
# Uso: sbatch slurm/train.sbatch config/runs/<run>.json   (tempo diverso: sbatch --time=HH:MM:SS ...)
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
ricetta="${1:?uso: sbatch slurm/train.sbatch config/runs/<run>.json}"
(( $# == 1 )) || { echo "uso: sbatch slurm/train.sbatch config/runs/<run>.json" >&2; exit 2; }
source /home/lebone/vision_limite/config/paths.env
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
test -f "$ricetta"
# Solo per il registro: seme e destinazione dalla ricetta (il trainer la valida e risolve i percorsi da sé).
read -r seme dest < <("$RUN_PYTHON" -I -c 'import json, os, sys; r = json.load(open(sys.argv[1]))
print(r["piano"]["seme"], os.path.expandvars(r["destinazione"]))' "$ricetta")
export SEED="$seme" CONFIG_PATH="$ricetta"
source slurm/prologue.sh
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
nvidia-smi --query-gpu=pci.bus_id,name,uuid --format=csv,noheader || true
echo "destinazione: $dest"

set +e
srun "$RUN_PYTHON" -u -B scripts/pilota1_addestramento.py ricetta "$ricetta"
code=$?
set -e
case $code in
  0) ledger_note ok "training dalla ricetta $ricetta (sha256 $(sha256sum "$ricetta" | cut -c1-16)): conforme -> $dest" ;;
  4) ledger_note failed "training dalla ricetta $ricetta: destinazione occupata da un altro job, nessuna scrittura -> $dest"
     exit 4 ;;
  *) ledger_note failed "training dalla ricetta $ricetta: non conforme, rifiutato o interrotto (uscita $code) -> $dest (stesso comando per riprendere)"
     exit 1 ;;
esac
