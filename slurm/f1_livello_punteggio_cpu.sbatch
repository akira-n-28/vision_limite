#!/usr/bin/env bash
# Punteggio CPU del confronto F1 fra livelli di SigLIP2 (docs/SCHEDA_PILOTA_1.md §15), dopo i tre run:
# scripts/f1_livello_punteggio.py con la regola registrata prima dei run (CRITERIO, A = blocco 26 riferimento), B − A,
# C − A e C − B per compito, controlli di validità (tentativi, ID completi, config uguali salvo il blocco, blocco nei
# checkpoint, collaudo), sensibilità, elenco, lettere, costo misurato (collaudo sulla stessa GPU e run) e run 31992
# come contesto. Esce con 1 se il confronto non è valido. Il riservato resta chiuso.
# Uso: sbatch slurm/f1_livello_punteggio_cpu.sbatch <collaudo.json>. Uscite in outputs/f1-livello-1/punteggio-<job>.
#SBATCH --job-name=lvl-f1l-punteggio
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
collaudo="${1:?uso: sbatch slurm/f1_livello_punteggio_cpu.sbatch <collaudo.json>}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=-
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
test -f "$collaudo"
source slurm/prologue.sh
lagrange_prologue cpu
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
base="$OUTPUT_ROOT/f1-livello-1"
out="$base/punteggio-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_livello_punteggio.py punteggio --ultimo "$base/ultimo" --penultimo "$base/penultimo" \
     --terzultimo "$base/terzultimo" \
     --dati "$DATA_ROOT/f1/zero-1" --chiave "$DATA_ROOT/f1/zero-1-chiave" --chiave-pilota "$DATA_ROOT/pilota-1/insiemi-1-chiave" \
     --collaudo "$collaudo" --riferimento-31992 "$OUTPUT_ROOT/f1-zero-1/normuon" --out "$out"; then
  ledger_note ok "F1 fra livelli: punteggio dei tre rami valido e regola di scelta applicata -> $out/TABELLA.md"
else
  ledger_note failed "F1 fra livelli: confronto non valido o punteggio non riuscito, nessuna decisione -> $out"
  exit 1
fi
