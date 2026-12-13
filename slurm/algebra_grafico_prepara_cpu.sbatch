#!/usr/bin/env bash
# Pilota di algebra dal grafico (docs/SCHEDA_PILOTA_1.md §28), job CPU: test dall'esito noto, poi pacchetto di sviluppo e
# prova tecnica (scripts/algebra_grafico.py prepara: indici delle geometrie viste da C3 e riservate, lotto, figure,
# verifica indipendente, preprocessing, ingressi, chiave, manifest), poi la verifica che rilegge il pacchetto dai file.
# Il riservato resta chiuso: delle coppie di sviluppo e riservato del pilota si leggono solo gli sha256 delle istanze.
# Uso: sbatch slurm/algebra_grafico_prepara_cpu.sbatch
#SBATCH --job-name=lvl-algebra-prepara
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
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
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR"
pac="$DATA_ROOT/algebra-grafico/sviluppo-1"
ver="$OUTPUT_ROOT/algebra-grafico/verifica-${SLURM_JOB_ID}.json"
mkdir -p "$OUTPUT_ROOT/algebra-grafico"
if srun "$RUN_PYTHON" -u -B tests/test_algebra_grafico.py \
   && srun "$RUN_PYTHON" -u -B scripts/algebra_grafico.py prepara --out "$pac" \
   && srun "$RUN_PYTHON" -u -B scripts/algebra_grafico.py verifica --pacchetto "$pac" --out "$ver"; then
  ledger_note ok "algebra dal grafico: test, pacchetto e verifica conforme -> $pac ($ver)"
else
  ledger_note failed "algebra dal grafico: test, pacchetto o verifica non conformi -> $pac"
  exit 1
fi
