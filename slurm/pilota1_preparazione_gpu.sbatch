#!/usr/bin/env bash
# Preparazione GPU del confronto del pilota 1 (docs/SCHEDA_PILOTA_1.md §§7.3, 10):
# 1. T1: sola domanda a Violetto congelato in bf16, una inferenza per domanda distinta dello sviluppo, greedy a batch 1,
#    col prefill del contratto f1-prefill-vuoto (scripts/pilota1_controlli.py t1), poi il punteggio;
# 2. verifica del comando ufficiale `predici` a batch 1 coi checkpoint del passo 8 del collaudo 31907, su due coppie di
#    sviluppo per compito e per encoder: ID, caricamento dell'adapter, arrivo delle predizioni al correttore.
# Il riservato resta chiuso. Uscite in outputs/pilota1-confronto-1/controlli/{t1,verifica-predici}-<job>.
#SBATCH --job-name=lvl-p1-prep-gpu
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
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
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/pilota1-confronto-1/controlli"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

sets="$DATA_ROOT/pilota-1/insiemi-1"
key="$DATA_ROOT/pilota-1/insiemi-1-chiave/sviluppo/chiave.jsonl"
t1="$OUTPUT_ROOT/pilota1-confronto-1/controlli/t1-${SLURM_JOB_ID}"
ver="$OUTPUT_ROOT/pilota1-confronto-1/controlli/verifica-predici-${SLURM_JOB_ID}"
srun "$RUN_PYTHON" -u -B scripts/pilota1_controlli.py t1 --insiemi "$sets" --out "$t1"
srun "$RUN_PYTHON" -u -B scripts/pilota1_punteggio.py --chiave "$key" --insieme sviluppo --coppie "$sets/coppie.jsonl" \
  --predizioni "$t1/predizioni-t1.jsonl" --out "$t1/punteggio-t1.json"
mkdir -p "$ver"
srun "$RUN_PYTHON" -u -B scripts/pilota1_controlli.py scegli-id --chiave "$key" --coppie-per-compito 2 --out "$ver/id.txt"
ok=1
for enc in siglip2 kanana-medium kanana-tiny; do
  run="$OUTPUT_ROOT/pilota1-collaudo/gpu-31907/$enc"
  if ! srun "$RUN_PYTHON" -u -B scripts/pilota1_addestramento.py predici --run "$run" --checkpoint passo-000008 \
       --insiemi "$sets" --insieme sviluppo --solo-id "$ver/id.txt" --generazione-batch 1 --out "$ver/predizioni-$enc.jsonl"; then
    ok=0; continue
  fi
  srun "$RUN_PYTHON" -u -B scripts/pilota1_controlli.py verifica-predizioni --chiave "$key" --id "$ver/id.txt" \
    --predizioni "$ver/predizioni-$enc.jsonl" --out "$ver/verifica-$enc.json" || ok=0
done
if [ "$ok" = 1 ]; then
  ledger_note ok "pilota 1, preparazione GPU: T1 sullo sviluppo -> $t1; predici a batch 1 coi checkpoint del passo 8 verificato per i tre encoder -> $ver"
else
  ledger_note failed "pilota 1, preparazione GPU: verifica di predici non conforme per almeno un encoder -> $ver"
  exit 1
fi
