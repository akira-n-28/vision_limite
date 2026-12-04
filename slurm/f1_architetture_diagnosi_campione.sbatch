#!/usr/bin/env bash
# Diagnosi di sola inferenza dei rami ausiliari (docs/SCHEDA_PILOTA_1.md §20), passo 1 di 2, CPU:
# 1. test della diagnosi (tests/test_f1_architetture_diagnosi.py, modelli piccoli veri e dati finti);
# 2. scripts/f1_architetture_diagnosi.py campione: campione di sviluppo con seme fisso (40 esempi: geometria v4,
#    grafici, formule e pagine con stili noti e con lo stile nuovo, PlotQA col grafico più lungo, UniMER) dai pacchetti di
#    data/f1/mm-1 e dalle chiavi di data/f1/mm-1-chiave, file verificati sul manifest
#    -> outputs/f1-architetture-2/diagnosi-rami/campione-<job>/campione.json, da registrare in un commit (config/diagnosi/)
#    prima della diagnosi.
# Nessuna GPU, nessun training, nessun modello; mix, checkpoint e riservato non si toccano.
# Uso: sbatch slurm/f1_architetture_diagnosi_campione.sbatch
#SBATCH --job-name=lvl-f1a-diag-camp
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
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
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
if ! srun "$RUN_PYTHON" -B tests/test_f1_architetture_diagnosi.py; then
  ledger_note failed "F1 diagnosi dei rami, campione: tests/test_f1_architetture_diagnosi.py fallito"
  exit 1
fi
out="$OUTPUT_ROOT/f1-architetture-2/diagnosi-rami/campione-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_architetture_diagnosi.py campione --dati "$DATA_ROOT/f1/mm-1" \
     --chiavi "$DATA_ROOT/f1/mm-1-chiave" --out "$out"; then
  ledger_note ok "F1 diagnosi dei rami, campione conforme: $out/campione.json"
else
  ledger_note failed "F1 diagnosi dei rami, campione non conforme: $out"
  exit 1
fi
