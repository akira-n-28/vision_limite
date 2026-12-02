#!/usr/bin/env bash
# Punteggio CPU del confronto F1 da zero (docs/SCHEDA_PILOTA_1.md §14), dopo i due run: scripts/f1_zero_punteggio.py con
# la regola registrata prima dei run (CRITERIO), il costo misurato a blocchi alternati nella calibrazione, tentativi
# completati, ID completi, elenco (sequenza esatta e lettere riconosciute) e run 31949 come contesto. Esce con 1 se il
# confronto non è valido. Il riservato resta chiuso.
# Uso: sbatch slurm/f1_zero_punteggio_cpu.sbatch <calibrazione.json>. Uscite in outputs/f1-zero-1/punteggio-<job>.
#SBATCH --job-name=lvl-f1z-punteggio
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
calib="${1:?uso: sbatch slurm/f1_zero_punteggio_cpu.sbatch <calibrazione.json>}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=-
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
test -f "$calib"
source slurm/prologue.sh
lagrange_prologue cpu
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
base="$OUTPUT_ROOT/f1-zero-1"
out="$base/punteggio-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_zero_punteggio.py punteggio --adamw "$base/adamw" --normuon "$base/normuon" \
     --dati "$DATA_ROOT/f1/zero-1" --chiave "$DATA_ROOT/f1/zero-1-chiave" --chiave-pilota "$DATA_ROOT/pilota-1/insiemi-1-chiave" \
     --calibrazione "$calib" --base-f1 "$OUTPUT_ROOT/f1-proiettore-1/run" --out "$out"; then
  ledger_note ok "F1 da zero: punteggio dei due rami valido e regola di scelta applicata -> $out/TABELLA.md"
else
  ledger_note failed "F1 da zero: confronto non valido o punteggio non riuscito, nessuna decisione -> $out"
  exit 1
fi
