#!/usr/bin/env bash
# Preparazione CPU del confronto del pilota 1 (docs/SCHEDA_PILOTA_1.md §§7.3, 8, 10):
# 1. test CPU: correttore, trainer, confronti appaiati, controlli e tabella, passo del job 31878, ordine delle
#    patch, regola cieca, insiemi e coppie;
# 2. T0: prior delle risposte dalle sole scene di addestramento, predizioni sullo sviluppo con ID opachi
#    (scripts/pilota1_controlli.py t0), poi il punteggio con la chiave dello sviluppo. Il riservato resta chiuso.
# Solo CPU. Uscite in outputs/pilota1-confronto-1/controlli/t0-<job>.
#SBATCH --job-name=lvl-p1-prep-cpu
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=-
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib" TMPDIR="$CACHE_ROOT/tmp/$SLURM_JOB_ID"
mkdir -p "$MPLCONFIGDIR" "$TMPDIR" "$OUTPUT_ROOT/pilota1-confronto-1/controlli"
trap 'rm -rf -- "$TMPDIR"' EXIT
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

sets="$DATA_ROOT/pilota-1/insiemi-1"
key="$DATA_ROOT/pilota-1/insiemi-1-chiave/sviluppo/chiave.jsonl"
out="$OUTPUT_ROOT/pilota1-confronto-1/controlli/t0-${SLURM_JOB_ID}"
for t in tests/test_pilota1_correttore.py tests/test_pilota1_addestramento.py \
         tests/test_pilota1_confronto.py tests/test_pilota1_tabella.py tests/test_pilota1_minibatch.py \
         tests/test_encoder_order.py tests/test_cieco.py tests/test_pilota1_insiemi.py tests/test_pilota1.py; do
  if ! srun "$RUN_PYTHON" -B "$t"; then
    ledger_note failed "pilota 1, preparazione CPU del confronto: $t fallito, T0 non eseguito"
    exit 1
  fi
done
trap 'ledger_note failed "pilota 1, preparazione CPU: T0 o punteggio fallito -> $out"' ERR
srun "$RUN_PYTHON" -u -B scripts/pilota1_controlli.py t0 --insiemi "$sets" --out "$out"
for p in maggioranza per_domanda; do
  srun "$RUN_PYTHON" -u -B scripts/pilota1_punteggio.py --chiave "$key" --insieme sviluppo --coppie "$sets/coppie.jsonl" \
    --predizioni "$out/predizioni-t0-$p.jsonl" --out "$out/punteggio-t0-$p.json"
done
trap - ERR
ledger_note ok "pilota 1, preparazione CPU del confronto: test superati, T0 sullo sviluppo -> $out"
