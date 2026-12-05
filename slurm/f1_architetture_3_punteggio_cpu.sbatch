#!/usr/bin/env bash
# Punteggio CPU di C e F con la norm dei rami dopo il 2×2 (docs/SCHEDA_PILOTA_1.md §23), dopo i due run e la latenza:
# scripts/f1_architetture_3.py punteggio coi confronti registrati prima dei run (limite_vl.f1_selezione_3): controlli
# di validità, primario e famiglie al passo 3.605 di C3, F3 e delle storiche C2, F2, differenze appaiate C3 − C2,
# F3 − F2, F3 − C3 (F2 − C2 descrittivo) col bootstrap del §22, pagine e coordinate per componente, PlotQA e UniMER con
# le uscite senza EOS a 32 token, passi 500 e 2.000, costi e regola del §22.4 fra C3 e F3. Esce con 1 se il confronto
# non è valido. Il riservato resta chiuso.
# Uso: sbatch slurm/f1_architetture_3_punteggio_cpu.sbatch <latenza.json>. Uscite in outputs/f1-architetture-3/punteggio-<job>.
#SBATCH --job-name=lvl-f1a3-punteggio
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
latenza="${1:?uso: sbatch slurm/f1_architetture_3_punteggio_cpu.sbatch <latenza.json>}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=-
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
test -f "$latenza"
source slurm/prologue.sh
lagrange_prologue cpu
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
base="$OUTPUT_ROOT/f1-architetture-3"
out="$base/punteggio-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_architetture_3.py punteggio --runs "$base/run" \
     --storici "$OUTPUT_ROOT/f1-architetture-2/run" --dati "$DATA_ROOT/f1/mm-1" \
     --chiave "$DATA_ROOT/f1/mm-1-chiave" --chiave-pilota "$DATA_ROOT/pilota-1/insiemi-1-chiave" --latenza "$latenza" \
     --tsv-32109 "$OUTPUT_ROOT/f1-mm-1/verifiche-32109/campione/campione.tsv" \
     --punteggio-32171 "$OUTPUT_ROOT/f1-architetture-2/punteggio-32171/punteggi.json" --out "$out"; then
  ledger_note ok "F1 norm dei rami dopo il 2x2: punteggio valido e regola applicata fra C3 e F3 -> $out/TABELLA.md"
else
  ledger_note failed "F1 norm dei rami dopo il 2x2: confronto non valido o punteggio non riuscito -> $out"
  exit 1
fi
