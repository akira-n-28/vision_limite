#!/usr/bin/env bash
# Confronto F1 fra livelli di SigLIP2, ultimo, penultimo e terzultimo blocco (docs/SCHEDA_PILOTA_1.md §15), preparazione CPU:
# 1. test del confronto fra livelli (tests/test_f1_livello.py) e regressioni dei moduli toccati: modello, trainer,
#    collaudi e punteggi precedenti;
# 2. scripts/f1_livello.py inizializza: una sola copia dei pesi iniziali, comune ai tre rami e in sola lettura
#    (proiettore col seme 0 come nel job 31988, delimitatori N(0, σ²) col seme 1 e σ dalle righe di Violetto)
#    -> outputs/f1-livello-1/iniziale, record in iniziale.json, confronto informativo con outputs/f1-zero-1/iniziale.
# Nessuna GPU; il riservato resta chiuso.
#SBATCH --job-name=lvl-f1l-prep
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=config/runs/f1-proiettore-1-siglip2.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/f1-livello-1"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
for t in tests/test_f1_livello.py tests/test_pilota1_addestramento.py tests/test_f1_ottimizzatore.py \
         tests/test_pilota1_minibatch.py tests/test_encoder_order.py tests/test_pilota1_collaudo.py \
         tests/test_f1_zero.py tests/test_f1_continuazione_punteggio.py tests/test_f1_continuazione_collaudo.py; do
  if ! srun "$RUN_PYTHON" -B "$t"; then
    ledger_note failed "F1 fra livelli, preparazione: $t fallito"
    exit 1
  fi
done
ini="$OUTPUT_ROOT/f1-livello-1/iniziale"
if srun "$RUN_PYTHON" -u -B scripts/f1_livello.py inizializza --config "$CONFIG_PATH" \
     --confronta "$OUTPUT_ROOT/f1-zero-1/iniziale" --out "$ini"; then
  ledger_note ok "F1 fra livelli, preparazione: test conformi, pesi iniziali comuni -> $ini (iniziale.json)"
else
  ledger_note failed "F1 fra livelli, preparazione: pesi iniziali non conformi -> $ini"
  exit 1
fi
