#!/usr/bin/env bash
# Campione multimodale di revisione (docs/SCHEDA_PILOTA_1.md §16), job CPU:
# 1. test del campione (tests/test_campione_mm.py) e del correttore del pilota, da cui prende la risposta finale;
# 2. scripts/campione_mm.py: flussi di candidati assegnati agli split e congelati prima della resa (assegnazione.json),
#    resa e controlli, decontaminazione contro pannello-v3 (formule di UniMER-Test e OCRBench HME, 10-gram, pixel e
#    pHash), processor e collator F1 col tokenizer di Violetto su CPU, galleria HTML offline
#    -> outputs/campione-mm/<job>/ (manifest.json, manifest.jsonl, scartati.jsonl, processor.jsonl, galleria/, SHA256SUMS).
# Nessuna GPU; il riservato resta chiuso.
#SBATCH --job-name=lvl-campione-mm
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=20261203 CONFIG_PATH=config/runs/f1-livello-1-terzultimo.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/campione-mm"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
for t in tests/test_campione_mm.py tests/test_pilota1_correttore.py; do
  if ! srun "$RUN_PYTHON" -B "$t"; then
    ledger_note failed "campione multimodale: $t fallito"
    exit 1
  fi
done
out="$OUTPUT_ROOT/campione-mm/$SLURM_JOB_ID"
if srun "$RUN_PYTHON" -u -B scripts/campione_mm.py --uscita "$out" --seme "$SEED"; then
  ledger_note ok "campione multimodale: 180 esempi (60 per famiglia, 40 addestramento e 20 sviluppo), galleria -> $out"
else
  ledger_note failed "campione multimodale: preparazione non conforme -> $out (manifest.json)"
  exit 1
fi
