#!/usr/bin/env bash
# Sei architetture F1, ricetta del 2026-12-04 con la LayerNorm per patch appresa (serie f1-architetture-2,
# docs/SCHEDA_PILOTA_1.md §19), preparazione CPU:
# 1. test delle architetture (tests/test_f1_architetture.py, anche γ e β: equivalenza con la norm senza parametri,
#    gruppi dell'ottimizzatore, tre passi del trainer, collaudo finto delle due serie) e regressioni dei moduli toccati:
#    modello, trainer, ottimizzatore, collaudi e confronto fra livelli;
# 2. scripts/f1_architetture.py estendi: pesi iniziali A-F della serie 2 in sola lettura, cioè i tensori del job 32108
#    (outputs/f1-architetture-1/iniziale, verificati con lo sha256 delle config della serie 1) più γ = 1 e β = 0 del
#    principale e di ogni ramo -> outputs/f1-architetture-2/iniziale/<X>, record in iniziale.json.
# La serie 1 (pesi iniziali, collaudo 32110 e checkpoint) non si tocca. Nessuna GPU; il riservato resta chiuso.
# Uso: sbatch slurm/f1_architetture_ln_prep_cpu.sbatch
#SBATCH --job-name=lvl-f1a-ln-prep
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=config/runs/f1-architetture-1-A.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
for x in A B C D E F; do test -f "config/runs/f1-architetture-1-$x.json"; done
test -f "$OUTPUT_ROOT/f1-architetture-1/iniziale.json"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/f1-architetture-2"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
for t in tests/test_f1_architetture.py tests/test_pilota1_addestramento.py tests/test_f1_ottimizzatore.py \
         tests/test_pilota1_minibatch.py tests/test_f1_livello.py tests/test_encoder_order.py \
         tests/test_pilota1_collaudo.py tests/test_f1_mm.py tests/test_f1_continuazione_collaudo.py; do
  if ! srun "$RUN_PYTHON" -B "$t"; then
    ledger_note failed "F1 sei architetture, LayerNorm appresa, preparazione: $t fallito"
    exit 1
  fi
done
ini="$OUTPUT_ROOT/f1-architetture-2/iniziale"
if srun "$RUN_PYTHON" -u -B scripts/f1_architetture.py estendi --configs config/runs \
     --precedenti "$OUTPUT_ROOT/f1-architetture-1/iniziale" --out "$ini"; then
  ledger_note ok "F1 sei architetture, LayerNorm appresa, preparazione: test conformi, pesi iniziali A-F con γ e β -> $ini (iniziale.json)"
else
  ledger_note failed "F1 sei architetture, LayerNorm appresa, preparazione: pesi iniziali non conformi -> $ini"
  exit 1
fi
