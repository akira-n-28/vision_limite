#!/usr/bin/env bash
# T0 (§7.3) con la sola libreria standard. Prior dall'addestramento e punteggi sullo sviluppo.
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
sets="$DATA_ROOT/pilota-1/insiemi-1"
key="$DATA_ROOT/pilota-1/insiemi-1-chiave/sviluppo/chiave.jsonl"
out="$OUTPUT_ROOT/pilota1-confronto-1/controlli/t0-${SLURM_JOB_ID}"
trap 'ledger_note failed "pilota 1, T0: verifiche, predizioni o punteggio falliti -> $out"' ERR
srun "$RUN_PYTHON" -B tests/test_pilota1_controlli.py
srun "$RUN_PYTHON" -u -B scripts/pilota1_controlli.py t0 --insiemi "$sets" --out "$out"
for p in maggioranza per_domanda; do
  srun "$RUN_PYTHON" -u -B scripts/pilota1_punteggio.py --chiave "$key" --insieme sviluppo --coppie "$sets/coppie.jsonl" \
    --predizioni "$out/predizioni-t0-$p.jsonl" --out "$out/punteggio-t0-$p.json"
done
trap - ERR
ledger_note ok "pilota 1, T0 sullo sviluppo, verifiche e punteggi completati -> $out"
