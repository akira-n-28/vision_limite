#!/usr/bin/env bash
# Supplemento di sviluppo indipendente (PlotQA validazione, UniMER-1M sviluppo), verifica CPU:
# 1. test di limite_vl.supplemento;
# 2. scripts/supplemento_indipendente.py verifica: decontaminazione contro pannello-v3 (formule, 10-gram, pixel,
#    pHash), sovrapposizioni coi dati del pilota (sintetici v4 train e dev, insiemi di addestramento e sviluppo,
#    campione 32078), processor e collator F1 col tokenizer di Violetto, verifica a vista registrata; scelta finale.
#   sbatch --parsable slurm/supplemento_cpu.sbatch CANDIDATI   (cartella con candidati.jsonl, immagini/, originali/,
#   riepilogo.json e revisione.json, copiata dal Mac in data/supplemento-indipendente/)
#   -> outputs/supplemento-indipendente/<job>/ (manifest.jsonl, manifest.json, scartati.jsonl, processor.jsonl, SHA256SUMS).
# Nessuna GPU; i test ufficiali e il riservato del pilota restano chiusi.
#SBATCH --job-name=lvl-supplemento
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
: "${1:?uso: supplemento_cpu.sbatch CANDIDATI}"
source /home/lebone/vision_limite/config/paths.env
export SEED=20261203 CONFIG_PATH=-
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
mkdir -p "$OUTPUT_ROOT/supplemento-indipendente"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
cand="$1"
if ! srun "$RUN_PYTHON" -B tests/test_supplemento.py; then
  ledger_note failed "supplemento indipendente: test fallito"
  exit 1
fi
out="$OUTPUT_ROOT/supplemento-indipendente/$SLURM_JOB_ID"
if srun "$RUN_PYTHON" -u -B scripts/supplemento_indipendente.py verifica --candidati "$cand" \
    --revisione "$cand/revisione.json" --uscita "$out"; then
  ledger_note ok "supplemento indipendente: verifica conforme -> $out"
else
  ledger_note failed "supplemento indipendente: verifica non conforme -> $out (manifest.json)"
  exit 1
fi
