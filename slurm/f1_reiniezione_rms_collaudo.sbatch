#!/usr/bin/env bash
# Reiniezione riscalata in C e F (docs/SCHEDA_PILOTA_1.md §21), passo 2 di 3, GPU: scripts/f1_reiniezione_rms.py
# collaudo sulle config config/runs/f1-architetture-2-rms-{C,F}.json, coi pesi iniziali del 32112
# (outputs/f1-architetture-2/iniziale), contro il collaudo a somma diretta 32113 e i lotti reali di data/f1/mm-1: passo
# zero uguale alla somma diretta, formula sul modello vero, perturbazioni, cache, 12 passi del trainer (stessi 192
# esempi, schedule sui 3.605 passi), gradienti, checkpoint del passo 12, costo. Nessun training completo. Esce con 1 se
# un controllo fallisce. Il riservato non si tocca.
# Uso: sbatch --dependency=afterok:<test> slurm/f1_reiniezione_rms_collaudo.sbatch
#SBATCH --job-name=lvl-f1rms-collaudo
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=config/runs/f1-architetture-2-rms-C.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
diretto="$OUTPUT_ROOT/f1-architetture-2/collaudo-32113"
for x in C F; do
  test -f "config/runs/f1-architetture-2-rms-$x.json"
  test -f "$diretto/trainer/$x/consumati.tsv"
  test -f "$OUTPUT_ROOT/f1-architetture-2/iniziale/$x/vl_adapter.safetensors"
done
source slurm/prologue.sh
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/f1-architetture-2-rms"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
nvidia-smi --query-gpu=pci.bus_id,name --format=csv,noheader || true

out="$OUTPUT_ROOT/f1-architetture-2-rms/collaudo-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_reiniezione_rms.py collaudo --configs config/runs \
     --iniziali "$OUTPUT_ROOT/f1-architetture-2/iniziale" --diretto "$diretto" --dati "$DATA_ROOT/f1/mm-1" \
     --insiemi "$DATA_ROOT/pilota-1/insiemi-1" --out "$out"; then
  ledger_note ok "F1 reiniezione riscalata, collaudo GPU di C e F conforme -> $out/collaudo.json"
else
  ledger_note failed "F1 reiniezione riscalata, collaudo GPU di C e F non conforme -> $out/collaudo.json"
  exit 1
fi
