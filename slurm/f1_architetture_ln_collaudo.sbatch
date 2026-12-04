#!/usr/bin/env bash
# Collaudo GPU breve della ricetta con la LayerNorm per patch appresa (serie f1-architetture-2, docs/SCHEDA_PILOTA_1.md
# §19): scripts/f1_architetture.py collaudo --serie f1-architetture-2 sulle config config/runs/f1-architetture-2-{A..F}.json,
# coi pesi iniziali di outputs/f1-architetture-2/iniziale e i lotti reali di data/f1/mm-1. Tutti i controlli del collaudo
# 32110 sulle config nuove, più, per variante: logit e stati al passo zero uguali bit per bit al modello della serie 1
# coi suoi pesi iniziali; checkpoint del 32110 riletto col codice nuovo e, esteso con γ = 1 e β = 0, con gli stessi
# logit; γ e β in AdamW senza weight decay; gradiente su γ e β dei rami dopo il primo aggiornamento della seconda
# matrice; aggiornamento effettivo di γ e β entro i 12 passi; checkpoint ricaricato; rifiuto incrociato fra le serie.
# Nessun training completo. La serie 1 non si tocca (sola lettura). Esce con 1 se un controllo fallisce.
# Uso: sbatch slurm/f1_architetture_ln_collaudo.sbatch. Uscite in outputs/f1-architetture-2/collaudo-<job>.
#SBATCH --job-name=lvl-f1a-ln-collaudo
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
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=config/runs/f1-architetture-2-A.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
for x in A B C D E F; do
  test -f "config/runs/f1-architetture-2-$x.json"
  test -f "config/runs/f1-architetture-1-$x.json"
done
prec="$OUTPUT_ROOT/f1-architetture-1/collaudo-32110"
test -f "$prec/collaudo.json"
test -f "$OUTPUT_ROOT/f1-architetture-2/iniziale.json"
source slurm/prologue.sh
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/f1-architetture-2"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
nvidia-smi --query-gpu=pci.bus_id,name --format=csv,noheader || true

out="$OUTPUT_ROOT/f1-architetture-2/collaudo-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_architetture.py collaudo --serie f1-architetture-2 --configs config/runs \
     --iniziali "$OUTPUT_ROOT/f1-architetture-2/iniziale" \
     --precedente-iniziali "$OUTPUT_ROOT/f1-architetture-1/iniziale" --precedente-collaudo "$prec" \
     --dati "$DATA_ROOT/f1/mm-1" --insiemi "$DATA_ROOT/pilota-1/insiemi-1" \
     --tempi-livello "$OUTPUT_ROOT/f1-livello-1" --out "$out"; then
  ledger_note ok "F1 sei architetture, LayerNorm appresa, collaudo GPU conforme -> $out/collaudo.json"
else
  ledger_note failed "F1 sei architetture, LayerNorm appresa, collaudo GPU non conforme -> $out/collaudo.json"
  exit 1
fi
