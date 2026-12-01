#!/usr/bin/env bash
# Preparazione CPU della continuazione F1 (docs/SCHEDA_PILOTA_1.md §12):
# 1. test bloccanti: NorMuon contro il riferimento indipendente dell'Algoritmo 1 (risultati in JSON), NorMuon e gruppi,
#    ottimizzatore nel trainer F1, coppie con le lettere, collaudo finto, punteggio, trainer e correttore del pilota;
# 2. coppie con le lettere scambiate e mix da 8.000 esposizioni (scripts/f1_continuazione.py prepara), con
#    separazione per geometria, pacchetto lettere-sviluppo con ID opachi e chiavi a parte;
# 3. immagini scambiate ricavate dalle coppie, confrontate col run 31949 che le ha generate (f1_continuazione_punteggio.py
#    verifica-scambiate, informativa: decide se le config generano le scambiate sulla GPU);
# 4. collaudo finto (modelli finti su CPU) sui dati veri appena preparati.
# Nessuna GPU, nessun training; il riservato resta chiuso. Uscite in data/f1/continuazione-1 (dati),
# data/f1/continuazione-1-chiave (chiavi) e outputs/f1-continuazione-1/preparazione-<job>.
#SBATCH --job-name=lvl-f1c-prep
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
export SEED=0 CONFIG_PATH=config/runs/f1-continuazione-1-adamw.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
test -f "$CONFIG_PATH"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib" TMPDIR="$CACHE_ROOT/tmp/$SLURM_JOB_ID"
mkdir -p "$MPLCONFIGDIR" "$TMPDIR" "$OUTPUT_ROOT/f1-continuazione-1"
trap 'rm -rf -- "$TMPDIR"' EXIT
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

out="$OUTPUT_ROOT/f1-continuazione-1/preparazione-${SLURM_JOB_ID}"
mkdir -p "$out"
dati="$DATA_ROOT/f1/continuazione-1"
chiave="$DATA_ROOT/f1/continuazione-1-chiave"
if ! srun "$RUN_PYTHON" -B tests/test_normuon_algoritmo1.py --out "$out/normuon-algoritmo1.json"; then
  ledger_note failed "F1, continuazione, preparazione CPU: tests/test_normuon_algoritmo1.py fallito"
  exit 1
fi
for t in tests/test_normuon.py tests/test_f1_ottimizzatore.py tests/test_lettere.py tests/test_f1_continuazione_collaudo.py \
         tests/test_f1_continuazione_punteggio.py tests/test_pilota1_addestramento.py tests/test_pilota1_correttore.py; do
  if ! srun "$RUN_PYTHON" -B "$t"; then
    ledger_note failed "F1, continuazione, preparazione CPU: $t fallito, mix non preparato"
    exit 1
  fi
done
if ! srun "$RUN_PYTHON" -u -B scripts/f1_continuazione.py prepara --insiemi "$DATA_ROOT/pilota-1/insiemi-1" \
     --chiave-pilota "$DATA_ROOT/pilota-1/insiemi-1-chiave" --f1 "$DATA_ROOT/f1/proiettore-1" \
     --f1-chiave "$DATA_ROOT/f1/proiettore-1-chiave" --out "$dati" --chiave "$chiave"; then
  ledger_note failed "F1, continuazione, preparazione CPU: mix non conforme -> $dati"
  exit 1
fi
# informativa: se le scambiate ricavate non coincidono con quelle generate, le config le generano sulla GPU
if srun "$RUN_PYTHON" -u -B scripts/f1_continuazione_punteggio.py verifica-scambiate --run "$OUTPUT_ROOT/f1-proiettore-1/run" \
     --chiave-pilota "$DATA_ROOT/pilota-1/insiemi-1-chiave" \
     --chiave-scambiate "$DATA_ROOT/f1/proiettore-1-chiave/pilota-sviluppo-scambiate/chiave.jsonl" \
     --out "$out/scambiate-31949.json"; then scambiate="scambiate ricavate uguali a quelle del 31949"
else scambiate="scambiate ricavate DIVERSE da quelle del 31949"; fi
echo "verifica delle scambiate: $scambiate"
if srun "$RUN_PYTHON" -u -B scripts/f1_continuazione_collaudo.py --config "$CONFIG_PATH" --dati "$dati" \
     --insiemi "$DATA_ROOT/pilota-1/insiemi-1" --parti-da "$OUTPUT_ROOT/f1-proiettore-1/run/checkpoint/passo-003080" \
     --out "$out/collaudo-finto" --finto; then
  ledger_note ok "F1, continuazione, preparazione CPU: test superati, lettere e mix preparati -> $dati; $scambiate; collaudo finto conforme -> $out"
else
  ledger_note failed "F1, continuazione, preparazione CPU: collaudo finto non conforme -> $out/collaudo-finto"
  exit 1
fi
