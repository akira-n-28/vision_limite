#!/usr/bin/env bash
# Verifiche CPU prima del collaudo GPU del pilota 1 (docs/SCHEDA_PILOTA_1.md §10):
# 1. test CPU: correttore (conteggi non esatti, coordinata etichettata in conflitto), trainer con modelli finti
#    (interruzione dopo un passo registrato e ripresa con passi.jsonl allineato), collaudo con modelli finti, passo del
#    job 31878, ordine delle patch, regola cieca, insiemi e coppie;
# 2. scripts/pilota1_collaudo_gpu.py --finto: lo stesso collaudo del job GPU sui dati veri del job 31880, col tokenizer di
#    Violetto e con decoder ed encoder finti su CPU, per provarne il percorso prima della GPU.
# Solo CPU, nessun peso. Uscita in outputs/pilota1-collaudo/finto-<job>. Con l'argomento "solo-test" esegue soltanto
# il punto 1 (regressioni su un commit nuovo, senza nuove uscite).
#SBATCH --job-name=lvl-p1-collaudo-cpu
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
mkdir -p "$MPLCONFIGDIR" "$TMPDIR" "$OUTPUT_ROOT/pilota1-collaudo"
trap 'rm -rf -- "$TMPDIR"' EXIT
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

out="$OUTPUT_ROOT/pilota1-collaudo/finto-${SLURM_JOB_ID}"
for t in tests/test_pilota1_correttore.py tests/test_pilota1_addestramento.py tests/test_pilota1_collaudo.py \
         tests/test_pilota1_minibatch.py tests/test_encoder_order.py tests/test_cieco.py tests/test_pilota1_insiemi.py \
         tests/test_pilota1.py; do
  if ! srun "$RUN_PYTHON" -B "$t"; then
    ledger_note failed "pilota 1, verifiche CPU prima del collaudo GPU: $t fallito, collaudo finto non eseguito"
    exit 1
  fi
done
if [ "${1:-}" = "solo-test" ]; then
  ledger_note ok "pilota 1, verifiche CPU: solo i test (correttore, trainer, collaudo, passo, ordine, regola cieca, insiemi, coppie) superati"
  exit 0
fi
if srun "$RUN_PYTHON" -u -B scripts/pilota1_collaudo_gpu.py --insiemi "$DATA_ROOT/pilota-1/insiemi-1" --out "$out" --finto; then
  ledger_note ok "pilota 1, verifiche CPU prima del collaudo GPU: test superati, collaudo con modelli finti sui dati veri -> $out"
else
  ledger_note failed "pilota 1, collaudo con modelli finti sui dati veri: controllo fallito -> $out"
  exit 1
fi
