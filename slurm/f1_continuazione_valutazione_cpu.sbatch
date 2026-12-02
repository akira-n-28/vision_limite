#!/usr/bin/env bash
# Punteggio CPU della continuazione F1 (docs/SCHEDA_PILOTA_1.md §12), dopo i due run: scripts/f1_continuazione_punteggio.py
# punteggio sui rami AdamW e NorMuon, col passo 3080 come base (run 31949 e predizioni sulle lettere del collaudo),
# immagini scambiate ricavate dalle coppie e regola di scelta registrata (CRITERIO). Usa il tentativo che ha completato
# ciascun run e solo pacchetti con gli ID completi (§12.6); esce con 1 se il confronto non è valido. Il riservato resta
# chiuso.
# Uso: sbatch slurm/f1_continuazione_valutazione_cpu.sbatch <cartella del collaudo>
# Uscite in outputs/f1-continuazione-1/valutazione-<job>.
#SBATCH --job-name=lvl-f1c-valutazione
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
collaudo="${1:?uso: sbatch slurm/f1_continuazione_valutazione_cpu.sbatch <cartella del collaudo>}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=-
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
test -f "$collaudo/predizioni/lettere-sviluppo-passo-003080.jsonl"
source slurm/prologue.sh
lagrange_prologue cpu
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

base="$OUTPUT_ROOT/f1-continuazione-1"
out="$base/valutazione-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_continuazione_punteggio.py punteggio --adamw "$base/adamw" --normuon "$base/normuon" \
     --base-f1 "$OUTPUT_ROOT/f1-proiettore-1/run" --base-lettere "$collaudo/predizioni/lettere-sviluppo-passo-003080.jsonl" \
     --chiave "$DATA_ROOT/f1/continuazione-1-chiave" --chiave-pilota "$DATA_ROOT/pilota-1/insiemi-1-chiave" --out "$out"; then
  ledger_note ok "F1, continuazione: punteggio dei due rami valido e regola di scelta applicata -> $out/TABELLA.md"
else
  ledger_note failed "F1, continuazione: confronto non valido o punteggio non riuscito, nessuna decisione -> $out"
  exit 1
fi
