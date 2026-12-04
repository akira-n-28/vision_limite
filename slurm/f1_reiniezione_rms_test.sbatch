#!/usr/bin/env bash
# Reiniezione riscalata in C e F (docs/SCHEDA_PILOTA_1.md §21), passo 1 di 3, CPU: test della modalità "rms"
# (tests/test_f1_reiniezione_rms.py: formula, gradienti, maschera, passo zero, ricarica, formato limite-vl-f1/5, regola,
# collaudo, diagnosi e confronto finti) e regressioni dei moduli toccati: modello, trainer, ottimizzatore, collaudi,
# diagnosi dei rami e confronto fra livelli. Nessuna GPU; mix, checkpoint e riservato non si toccano.
# Uso: sbatch slurm/f1_reiniezione_rms_test.sbatch
#SBATCH --job-name=lvl-f1rms-test
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=config/runs/f1-architetture-2-rms-C.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
for t in tests/test_f1_reiniezione_rms.py tests/test_f1_architetture_diagnosi.py tests/test_f1_architetture.py \
         tests/test_pilota1_addestramento.py tests/test_f1_ottimizzatore.py tests/test_pilota1_minibatch.py \
         tests/test_f1_livello.py tests/test_encoder_order.py tests/test_pilota1_collaudo.py tests/test_f1_mm.py \
         tests/test_f1_continuazione_collaudo.py; do
  if ! srun "$RUN_PYTHON" -B "$t"; then
    ledger_note failed "F1 reiniezione riscalata, test: $t fallito"
    exit 1
  fi
done
ledger_note ok "F1 reiniezione riscalata, test: tests/test_f1_reiniezione_rms.py e regressioni superati"
