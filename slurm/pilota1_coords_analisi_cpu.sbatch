#!/usr/bin/env bash
# Esperimento di sola inferenza sulle coordinate (docs/SCHEDA_PILOTA_1.md §10.3), passo 3 su CPU: punteggio delle tre
# condizioni con la chiave dello sviluppo, confronti appaiati con l'originale, riproduzione del punteggio del job 31915 e
# controllo del percorso (scripts/pilota1_coords_varianti.py analisi). Il riservato resta chiuso.
# Uso: sbatch slurm/pilota1_coords_analisi_cpu.sbatch <cartella delle varianti> <cartella dell'inferenza>.
# Uscita in outputs/pilota1-coords-varianti/analisi-<job>.
#SBATCH --job-name=lvl-p1-coords-analisi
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
var="${1:?cartella delle varianti}"
inf="${2:?cartella con le predizioni}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=-
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

key="$DATA_ROOT/pilota-1/insiemi-1-chiave/sviluppo/chiave.jsonl"
root="$OUTPUT_ROOT/pilota1-confronto-1"
out="$OUTPUT_ROOT/pilota1-coords-varianti/analisi-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/pilota1_coords_varianti.py analisi --chiave "$key" --manifest "$var/manifest.json" \
     --predizioni "originale=$root/siglip2/predizioni/sviluppo-passo-000675.jsonl" \
     --predizioni "evidenziato=$inf/predizioni-evidenziato.jsonl" --predizioni "numeri=$inf/predizioni-numeri.jsonl" \
     --riferimento "$root/valutazione-31915/punteggi/siglip2__reale.json" \
     --controllo "$inf/predizioni-controllo-originale.jsonl" --out "$out"; then
  ledger_note ok "pilota 1, coordinate: analisi delle tre condizioni sullo sviluppo -> $out/TABELLA.md"
else
  ledger_note failed "pilota 1, coordinate: analisi non conforme -> $out"
  exit 1
fi
