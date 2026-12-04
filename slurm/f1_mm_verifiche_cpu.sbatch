#!/usr/bin/env bash
# Verifiche CPU sul mix F1 multimodale congelato (docs/SCHEDA_PILOTA_1.md §18.4): scripts/f1_mm_verifiche.py
# 1. pHash contro pannello-v3 su tutti gli esempi scelti, senza i tagli a tre vicini e a 200 righe del 32093, per split,
#    famiglia e benchmark, con i fogli dei casi da guardare (immagini e identità delle voci, nessun testo dei benchmark);
# 2. i 186 esempi di f1-addestramento-campione incrociati col training nuovo in tre classi.
# Si leggono data/f1/mm-1 (sha256 dal manifest prima e dopo) e pannello-v3; si scrive solo in
# outputs/f1-mm-1/verifiche-<job>. Nessuna GPU; il riservato del pilota non si legge.
#SBATCH --job-name=lvl-f1mm-verif
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=-
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/f1-mm-1"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
if ! srun "$RUN_PYTHON" -B tests/test_f1_architetture.py; then
  ledger_note failed "mix F1 multimodale, verifiche: tests/test_f1_architetture.py fallito"
  exit 1
fi
out="$OUTPUT_ROOT/f1-mm-1/verifiche-${SLURM_JOB_ID}"
if srun "$RUN_PYTHON" -u -B scripts/f1_mm_verifiche.py --dati "$DATA_ROOT/f1/mm-1" \
     --pannello "$DATA_ROOT/decontam/pannello-v3" --out "$out" --workers "${SLURM_CPUS_PER_TASK:-1}"; then
  ledger_note ok "mix F1 multimodale, verifiche conformi: pHash senza tagli e campione storico -> $out/verifiche.json"
else
  ledger_note failed "mix F1 multimodale, verifiche non conformi -> $out/verifiche.json"
  exit 1
fi
