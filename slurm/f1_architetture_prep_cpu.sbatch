#!/usr/bin/env bash
# Sei architetture F1 (docs/SCHEDA_PILOTA_1.md §18), preparazione CPU:
# 1. test delle architetture (tests/test_f1_architetture.py: Violetto piccolo vero con MUDD ai siti 24 e 47 e SigLIP2
#    piccolo di 27 blocchi; passo zero, MUDD, perturbazioni, cache, trainer, collaudo finto, verifiche dati) e
#    regressioni dei moduli toccati: modello, trainer, ottimizzatore, collaudi e confronto fra livelli;
# 2. scripts/f1_architetture.py inizializza: pesi iniziali delle varianti A-F in sola lettura (principale e delimitatori
#    del job 32045, rami con la prima matrice dal seme del blocco e la seconda a zero; B = C, E = F)
#    -> outputs/f1-architetture-1/iniziale/<X>, record in iniziale.json.
# Nessuna GPU; il riservato resta chiuso.
#SBATCH --job-name=lvl-f1a-prep
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=config/runs/f1-mm-1-collaudo.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/f1-architetture-1"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
for t in tests/test_f1_architetture.py tests/test_pilota1_addestramento.py tests/test_f1_ottimizzatore.py \
         tests/test_pilota1_minibatch.py tests/test_f1_livello.py tests/test_encoder_order.py \
         tests/test_pilota1_collaudo.py tests/test_f1_mm.py tests/test_f1_continuazione_collaudo.py; do
  if ! srun "$RUN_PYTHON" -B "$t"; then
    ledger_note failed "F1 sei architetture, preparazione: $t fallito"
    exit 1
  fi
done
ini="$OUTPUT_ROOT/f1-architetture-1/iniziale"
if srun "$RUN_PYTHON" -u -B scripts/f1_architetture.py inizializza --ricetta "$CONFIG_PATH" \
     --base "$OUTPUT_ROOT/f1-livello-1/iniziale" --out "$ini"; then
  ledger_note ok "F1 sei architetture, preparazione: test conformi, pesi iniziali A-F -> $ini (iniziale.json)"
else
  ledger_note failed "F1 sei architetture, preparazione: pesi iniziali non conformi -> $ini"
  exit 1
fi
