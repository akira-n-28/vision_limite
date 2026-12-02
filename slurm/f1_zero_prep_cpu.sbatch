#!/usr/bin/env bash
# Confronto F1 da zero (docs/SCHEDA_PILOTA_1.md §14), preparazione CPU:
# 1. test dell'elenco, della preparazione, della calibrazione e del punteggio, e regressioni dei moduli F1 toccati;
# 2. scripts/f1_zero.py prepara: mix di 57.676 esempi (mix F1 ampio, coppie del pilota, coppie con le lettere, elenco
#    delle etichette verificato sulle scene reali), sviluppo dell'elenco, pacchetti copiati -> data/f1/zero-1 (chiavi in
#    data/f1/zero-1-chiave);
# 3. scripts/f1_zero.py inizializza: una sola copia dei pesi casuali del proiettore e dei delimitatori, in sola lettura
#    -> outputs/f1-zero-1/iniziale (impronta in iniziale.json);
# 4. scripts/f1_zero_calibrazione.py --finto: percorso della calibrazione con modelli finti sui dati veri.
# Nessuna GPU; il riservato resta chiuso.
#SBATCH --job-name=lvl-f1z-prep
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=config/runs/f1-zero-1-adamw.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/f1-zero-1"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
for t in tests/test_elenco.py tests/test_f1_zero.py tests/test_f1_mix.py tests/test_f1_continuazione_punteggio.py \
         tests/test_lettere.py tests/test_f1_ottimizzatore.py tests/test_pilota1_correttore.py; do
  if ! srun "$RUN_PYTHON" -B "$t"; then
    ledger_note failed "F1 da zero, preparazione: $t fallito"
    exit 1
  fi
done
out="$DATA_ROOT/f1/zero-1"
if ! srun "$RUN_PYTHON" -u -B scripts/f1_zero.py prepara --insiemi "$DATA_ROOT/pilota-1/insiemi-1" \
     --chiave-pilota "$DATA_ROOT/pilota-1/insiemi-1-chiave" --f1 "$DATA_ROOT/f1/proiettore-1" \
     --f1-chiave "$DATA_ROOT/f1/proiettore-1-chiave" --continuazione "$DATA_ROOT/f1/continuazione-1" \
     --continuazione-chiave "$DATA_ROOT/f1/continuazione-1-chiave" --out "$out" --chiave "$DATA_ROOT/f1/zero-1-chiave"; then
  ledger_note failed "F1 da zero, preparazione: mix non conforme -> $out"
  exit 1
fi
ini="$OUTPUT_ROOT/f1-zero-1/iniziale"
if ! srun "$RUN_PYTHON" -u -B scripts/f1_zero.py inizializza --config config/runs/f1-proiettore-1-siglip2.json --out "$ini"; then
  ledger_note failed "F1 da zero, preparazione: pesi iniziali non conformi -> $ini"
  exit 1
fi
if srun "$RUN_PYTHON" -u -B scripts/f1_zero_calibrazione.py --finto --config "$CONFIG_PATH" --dati "$out" \
     --parti-da "$ini" --out "$OUTPUT_ROOT/f1-zero-1/calibrazione-finta-${SLURM_JOB_ID}"; then
  ledger_note ok "F1 da zero, preparazione: test, mix -> $out, pesi iniziali -> $ini (iniziale.json), calibrazione finta conforme"
else
  ledger_note failed "F1 da zero, preparazione: calibrazione finta non conforme"
  exit 1
fi
