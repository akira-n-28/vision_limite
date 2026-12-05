#!/usr/bin/env bash
# Latenza fino al primo token delle sei architetture F1 (docs/SCHEDA_PILOTA_1.md §22), GPU: scripts/f1_architetture_latenza.py
# coi sei checkpoint caricati insieme sulla stessa H100, a batch 1, sui 40 ingressi del campione registrato
# (config/diagnosi/f1-architetture-2-rami-campione.json), 3 misure di riscaldamento e 5 giri con l'ordine delle varianti
# ruotato, 5 ripetizioni per ingresso; prefill e tempo fino al primo token separati.
# Uso: sbatch slurm/f1_architetture_latenza.sbatch finale|collaudo
#   finale: checkpoint del passo 3.605 dei sei run (outputs/f1-architetture-2/run/<X>/checkpoint/passo-003605);
#   collaudo: prova breve dello script (--prova: 1 giro, 2 ripetizioni) sui checkpoint del passo 12 dei collaudi 32113
#   (A, B, D, E) e 32145 (C, F), non usata per la scelta.
# Uscite in outputs/f1-architetture-2/latenza-<modo>-<job>.
#SBATCH --job-name=lvl-f1a-latenza
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
modo="${1:?uso: sbatch slurm/f1_architetture_latenza.sbatch finale|collaudo}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=config/runs/f1-architetture-2-A.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
nvidia-smi --query-gpu=pci.bus_id,name,uuid,clocks.max.sm,power.limit --format=csv,noheader || true
base="$OUTPUT_ROOT/f1-architetture-2"
ck=()
for x in A B C D E F; do
  case "$modo" in
    finale) d="$base/run/$x/checkpoint/passo-003605" ;;
    collaudo) case "$x" in C|F) d="$OUTPUT_ROOT/f1-architetture-2-rms/collaudo-32145/trainer/$x/checkpoint/passo-000012" ;;
                           *) d="$base/collaudo-32113/trainer/$x/checkpoint/passo-000012" ;; esac ;;
    *) echo "modo non valido: $modo" >&2; exit 2 ;;
  esac
  test -f "$d/vl_adapter.safetensors"
  ck+=(--checkpoint "$x=$d")
done
out="$base/latenza-${modo}-${SLURM_JOB_ID}"
prova=()
if [ "$modo" = collaudo ]; then prova=(--prova); fi
if srun "$RUN_PYTHON" -u -B scripts/f1_architetture_latenza.py "${ck[@]}" ${prova[@]+"${prova[@]}"} \
     --campione config/diagnosi/f1-architetture-2-rami-campione.json --dati "$DATA_ROOT/f1/mm-1" --out "$out"; then
  ledger_note ok "F1 sei architetture, latenza ($modo) conforme -> $out/latenza.json"
else
  ledger_note failed "F1 sei architetture, latenza ($modo) non conforme o interrotta -> $out"
  exit 1
fi
