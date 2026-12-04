#!/usr/bin/env bash
# Diagnosi di sola inferenza dei rami ausiliari (docs/SCHEDA_PILOTA_1.md §20), passo 2 di 2, CPU:
# 1. test della diagnosi (tests/test_f1_architetture_diagnosi.py);
# 2. scripts/f1_architetture_diagnosi.py diagnosi: checkpoint del passo 12 di B, C, E, F del collaudo 32113 (serie
#    f1-architetture-2), sul campione registrato in config/diagnosi/f1-architetture-2-rami-campione.json; per esempio e
#    variante il forward completo senza cache in eval(), a batch 1, con tutti i rami accesi, ripetuto (controllo), con un
#    ramo spento alla volta e con tutti spenti; misure nel punto della somma e sui logit della risposta di riferimento
#    -> outputs/f1-architetture-2/diagnosi-rami/diagnosi-<job>/{esempi.jsonl,diagnosi.json}.
# Nessuna GPU, nessun ottimizzatore, nessun aggiornamento dei pesi; mix, checkpoint e riservato non si toccano.
# Uso: sbatch slurm/f1_architetture_diagnosi.sbatch
#SBATCH --job-name=lvl-f1a-diag
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=config/diagnosi/f1-architetture-2-rami-campione.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
collaudo="$OUTPUT_ROOT/f1-architetture-2/collaudo-32113"
for x in B C E F; do test -f "$collaudo/trainer/$x/checkpoint/passo-000012/vl_adapter.safetensors"; done
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
if ! srun "$RUN_PYTHON" -B tests/test_f1_architetture_diagnosi.py; then
  ledger_note failed "F1 diagnosi dei rami: tests/test_f1_architetture_diagnosi.py fallito"
  exit 1
fi
out="$OUTPUT_ROOT/f1-architetture-2/diagnosi-rami/diagnosi-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_architetture_diagnosi.py diagnosi --configs config/runs --collaudo "$collaudo" \
     --campione "$CONFIG_PATH" --dati "$DATA_ROOT/f1/mm-1" --chiavi "$DATA_ROOT/f1/mm-1-chiave" --out "$out"; then
  ledger_note ok "F1 diagnosi dei rami conforme: $out/diagnosi.json"
else
  ledger_note failed "F1 diagnosi dei rami non conforme: $out"
  exit 1
fi
