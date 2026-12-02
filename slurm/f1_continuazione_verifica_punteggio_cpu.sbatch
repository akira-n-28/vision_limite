#!/usr/bin/env bash
# Verifica CPU del punteggio corretto della continuazione F1 (docs/SCHEDA_PILOTA_1.md §12.6), mentre girano i run:
# 1. test del punteggio (tentativo completato, completezza degli ID, scambiate incomplete, costo per tentativo, punta a
#    punta su run finti) e del correttore del pilota;
# 2. sui dati veri: tentativo completato e completezza degli ID di tutte le predizioni del run 31949 e delle predizioni
#    del passo 3080 sulle lettere (collaudo 31979), con le chiavi della continuazione. Nessun punteggio.
# Il riservato resta chiuso. Uscite in outputs/f1-continuazione-1/verifica-punteggio-<job>.
#SBATCH --job-name=lvl-f1c-verifica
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

out="$OUTPUT_ROOT/f1-continuazione-1/verifica-punteggio-${SLURM_JOB_ID}"
mkdir -p "$out"
for t in tests/test_f1_continuazione_punteggio.py tests/test_pilota1_correttore.py; do
  if ! srun "$RUN_PYTHON" -B "$t"; then
    ledger_note failed "F1, continuazione, verifica del punteggio: $t fallito"
    exit 1
  fi
done
if srun "$RUN_PYTHON" -u -B scripts/f1_continuazione_punteggio.py verifica-completezza --run "$OUTPUT_ROOT/f1-proiettore-1/run" \
     --chiave "$DATA_ROOT/f1/continuazione-1-chiave" --chiave-pilota "$DATA_ROOT/pilota-1/insiemi-1-chiave" \
     --lettere "$OUTPUT_ROOT/f1-continuazione-1/collaudo-31979/predizioni/lettere-sviluppo-passo-003080.jsonl" \
     --out "$out/completezza-31949.json"; then
  ledger_note ok "F1, continuazione, verifica del punteggio: test superati; tentativo completato e ID completi nel run 31949 e nella base delle lettere -> $out"
else
  ledger_note failed "F1, continuazione, verifica del punteggio: tentativo o ID incompleti sui dati veri -> $out"
  exit 1
fi
