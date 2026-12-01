#!/usr/bin/env bash
# Esperimento di sola inferenza sulle coordinate (docs/SCHEDA_PILOTA_1.md §10.3), passo 1 su CPU:
# 1. test: varianti, trainer (predici --pacchetto), correttore, pilota 1, renderer (riproduzione degli shard v3);
# 2. le tre condizioni delle 300 immagini coords dello sviluppo (originale, punto evidenziato, numeri ingranditi) con gli
#    stessi ID opachi, la scelta del fattore registrata prima dell'inferenza e i controlli
#    (scripts/pilota1_coords_varianti.py prepara). Nessuna inferenza; il riservato resta chiuso.
# Uscita in outputs/pilota1-coords-varianti/varianti-<job>.
#SBATCH --job-name=lvl-p1-coords-prep
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:30:00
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
mkdir -p "$MPLCONFIGDIR" "$TMPDIR" "$OUTPUT_ROOT/pilota1-coords-varianti"
trap 'rm -rf -- "$TMPDIR"' EXIT
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

sets="$DATA_ROOT/pilota-1/insiemi-1"
key="$DATA_ROOT/pilota-1/insiemi-1-chiave/sviluppo/chiave.jsonl"
out="$OUTPUT_ROOT/pilota1-coords-varianti/varianti-${SLURM_JOB_ID}"
for t in tests/test_pilota1_varianti.py tests/test_pilota1_addestramento.py tests/test_pilota1_correttore.py \
         tests/test_pilota1_confronto.py tests/test_pilota1.py tests/test_synth.py; do
  if ! srun "$RUN_PYTHON" -B "$t"; then
    ledger_note failed "pilota 1, coordinate, preparazione CPU: $t fallito, varianti non preparate"
    exit 1
  fi
done
if srun "$RUN_PYTHON" -u -B scripts/pilota1_coords_varianti.py prepara --insiemi "$sets" --chiave "$key" --out "$out"; then
  ledger_note ok "pilota 1, coordinate: test superati, tre condizioni delle 300 immagini coords dello sviluppo preparate e verificate -> $out"
else
  ledger_note failed "pilota 1, coordinate: preparazione delle varianti non conforme -> $out"
  exit 1
fi
