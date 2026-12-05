#!/usr/bin/env bash
# Sei architetture F1 (docs/SCHEDA_PILOTA_1.md §22), CPU prima dei run: test del punteggio e della regola registrata
# (tests/test_f1_architetture_selezione.py) e regressioni dei punteggi riusati, poi scripts/f1_architetture_punteggio.py
# verifica: associazione fra variante, config registrata e pesi iniziali del 32112, mix e ordine (57.676 esposizioni,
# 3.605 passi), ID degli ingressi uguali alle chiavi, struttura dei componenti, 106 esempi del training (TSV del 32109),
# ingressi della latenza e caso a esito noto sulle chiavi vere. Esce con 0 solo se tutto è conforme: i run GPU partono
# con afterok su questo job. Il riservato resta chiuso.
# Uso: sbatch slurm/f1_architetture_verifica_cpu.sbatch. Uscite in outputs/f1-architetture-2/verifica-<job>.
#SBATCH --job-name=lvl-f1a-verifica
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=config/runs/f1-architetture-2-A.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
for t in tests/test_f1_architetture_selezione.py tests/test_f1_continuazione_punteggio.py tests/test_f1_zero.py; do
  if ! srun "$RUN_PYTHON" -B "$t"; then
    ledger_note failed "F1 sei architetture, verifica: $t fallito"
    exit 1
  fi
done
base="$OUTPUT_ROOT/f1-architetture-2"
out="$base/verifica-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_architetture_punteggio.py verifica --dati "$DATA_ROOT/f1/mm-1" \
     --chiave "$DATA_ROOT/f1/mm-1-chiave" --chiave-pilota "$DATA_ROOT/pilota-1/insiemi-1-chiave" \
     --insiemi "$DATA_ROOT/pilota-1/insiemi-1" --iniziale "$base/iniziale" --runs "$base/run" \
     --campione-latenza config/diagnosi/f1-architetture-2-rami-campione.json \
     --tsv-32109 "$OUTPUT_ROOT/f1-mm-1/verifiche-32109/campione/campione.tsv" --out "$out"; then
  ledger_note ok "F1 sei architetture, verifica CPU conforme (test, config, pesi iniziali, ID, caso noto) -> $out/verifica.json"
else
  ledger_note failed "F1 sei architetture, verifica CPU non conforme -> $out"
  exit 1
fi
