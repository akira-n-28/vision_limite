#!/usr/bin/env bash
# Punteggio CPU delle sei architetture F1 (docs/SCHEDA_PILOTA_1.md §22), dopo i sei run e la latenza:
# scripts/f1_architetture_punteggio.py punteggio con la regola registrata prima dei run (limite_vl.f1_selezione): controlli
# di validità, punteggio primario e famiglie al passo 3.605, differenze appaiate (bootstrap a grappoli), sensibilità
# 60/15/15/10, passi 500 e 2.000, descrittive, costi e scelta. Esce con 1 se il confronto non è valido. Il riservato
# resta chiuso.
# Uso: sbatch slurm/f1_architetture_punteggio_cpu.sbatch <latenza.json>. Uscite in outputs/f1-architetture-2/punteggio-<job>.
#SBATCH --job-name=lvl-f1a-punteggio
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
latenza="${1:?uso: sbatch slurm/f1_architetture_punteggio_cpu.sbatch <latenza.json>}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=-
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
test -f "$latenza"
source slurm/prologue.sh
lagrange_prologue cpu
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
base="$OUTPUT_ROOT/f1-architetture-2"
out="$base/punteggio-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_architetture_punteggio.py punteggio --runs "$base/run" --dati "$DATA_ROOT/f1/mm-1" \
     --chiave "$DATA_ROOT/f1/mm-1-chiave" --chiave-pilota "$DATA_ROOT/pilota-1/insiemi-1-chiave" --latenza "$latenza" \
     --tsv-32109 "$OUTPUT_ROOT/f1-mm-1/verifiche-32109/campione/campione.tsv" --out "$out"; then
  ledger_note ok "F1 sei architetture: punteggio valido e regola di scelta applicata -> $out/TABELLA.md"
else
  ledger_note failed "F1 sei architetture: confronto non valido o punteggio non riuscito, nessuna decisione -> $out"
  exit 1
fi
