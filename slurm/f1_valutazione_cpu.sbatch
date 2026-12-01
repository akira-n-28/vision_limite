#!/usr/bin/env bash
# Punteggio CPU del primo run F1 (docs/SCHEDA_PILOTA_1.md §11), dopo il run: scripts/f1_punteggio.py su tutte le
# predizioni del run, con le chiavi dei pacchetti F1 e la chiave dello sviluppo del pilota, e il confronto col run 31912
# sui tre compiti originali. Il riservato resta chiuso. Uscite in outputs/f1-proiettore-1/valutazione-<job>.
#SBATCH --job-name=lvl-f1-valutazione
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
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
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

run="$OUTPUT_ROOT/f1-proiettore-1/run"
out="$OUTPUT_ROOT/f1-proiettore-1/valutazione-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_punteggio.py --run "$run" --chiave "$DATA_ROOT/f1/proiettore-1-chiave" \
     --chiave-pilota "$DATA_ROOT/pilota-1/insiemi-1-chiave" \
     --riferimento "$OUTPUT_ROOT/pilota1-confronto-1/siglip2/predizioni/sviluppo-passo-000675.jsonl" --out "$out"; then
  ledger_note ok "F1, punteggio del run del proiettore ai checkpoint -> $out/TABELLA.md"
else
  ledger_note failed "F1, punteggio non riuscito -> $out"
  exit 1
fi
