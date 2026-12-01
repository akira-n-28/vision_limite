#!/usr/bin/env bash
# Esperimento di sola inferenza sulle coordinate (docs/SCHEDA_PILOTA_1.md §10.3), analisi descrittiva su CPU decisa
# dopo i risultati: per condizione e per R, risposte uguali alle coordinate di un altro punto della scena contro una
# linea di base a permutazione (scripts/pilota1_coords_varianti.py descrivi). Il riservato resta chiuso.
# Uso: sbatch slurm/pilota1_coords_descrivi_cpu.sbatch <cartella dell'analisi>.
# Uscita in outputs/pilota1-coords-varianti/descrittive-<job>.
#SBATCH --job-name=lvl-p1-coords-descrivi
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
an="${1:?cartella con gli esiti}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=-
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

sets="$DATA_ROOT/pilota-1/insiemi-1"
key="$DATA_ROOT/pilota-1/insiemi-1-chiave/sviluppo/chiave.jsonl"
out="$OUTPUT_ROOT/pilota1-coords-varianti/descrittive-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/pilota1_coords_varianti.py descrivi --insiemi "$sets" --chiave "$key" \
     --esiti "originale=$an/esiti-originale.jsonl" --esiti "evidenziato=$an/esiti-evidenziato.jsonl" \
     --esiti "numeri=$an/esiti-numeri.jsonl" --out "$out"; then
  ledger_note ok "pilota 1, coordinate: analisi descrittiva per R e risposte con le coordinate di un altro punto -> $out/DESCRITTIVE.md"
else
  ledger_note failed "pilota 1, coordinate: analisi descrittiva non riuscita -> $out"
  exit 1
fi
