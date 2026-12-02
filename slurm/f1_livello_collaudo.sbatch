#!/usr/bin/env bash
# Collaudo GPU del confronto F1 fra livelli di SigLIP2 (docs/SCHEDA_PILOTA_1.md §15): scripts/f1_livello.py collaudo sui
# lotti reali del mix di data/f1/zero-1 coi pesi iniziali comuni di outputs/f1-livello-1/iniziale. A (ultimo blocco, 26)
# contro modeling.py del commit dbd1571 a parità di pesi; B (penultimo, 25) e C (terzultimo, 24) contro
# post_layernorm(hidden_states[26]) e post_layernorm(hidden_states[25]); token immagine, pesi iniziali, ricarica dei
# checkpoint, tre passi del trainer per ramo e costo dei tre rami sulla stessa GPU. Esce con 1 se un controllo
# fallisce. Il riservato non si tocca.
# Uso: sbatch slurm/f1_livello_collaudo.sbatch. Uscite in outputs/f1-livello-1/collaudo-<job>.
#SBATCH --job-name=lvl-f1l-collaudo
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=config/runs/f1-livello-1-ultimo.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
test -f config/runs/f1-livello-1-penultimo.json
test -f config/runs/f1-livello-1-terzultimo.json
source slurm/prologue.sh
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/f1-livello-1"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
nvidia-smi --query-gpu=pci.bus_id,name --format=csv,noheader || true

out="$OUTPUT_ROOT/f1-livello-1/collaudo-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_livello.py collaudo --ultimo config/runs/f1-livello-1-ultimo.json \
     --penultimo config/runs/f1-livello-1-penultimo.json --terzultimo config/runs/f1-livello-1-terzultimo.json \
     --dati "$DATA_ROOT/f1/zero-1" \
     --insiemi "$DATA_ROOT/pilota-1/insiemi-1" --parti-da "$OUTPUT_ROOT/f1-livello-1/iniziale" \
     --riferimento dbd1571d674e1a2d160995871f839a94687980b4 --out "$out"; then
  ledger_note ok "F1 fra livelli, collaudo GPU conforme -> $out/collaudo.json"
else
  ledger_note failed "F1 fra livelli, collaudo GPU non conforme -> $out/collaudo.json"
  exit 1
fi
