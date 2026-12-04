#!/usr/bin/env bash
# Sei architetture F1, misure CPU dopo il collaudo GPU 32110 (docs/SCHEDA_PILOTA_1.md §18.6):
# 1. test delle architetture (tests/test_f1_architetture.py, anche le due funzioni nuove);
# 2. scripts/f1_architetture.py scala: coi pesi iniziali di A e D, sulle scene del lotto diagnostico del collaudo, RMS
#    per posizione dell'embedding (dove si somma la fusione), di x0 e delle uscite dei blocchi 0-3, 11 e 23 del decoder
#    (dove si somma la reiniezione), sulle posizioni immagine e di testo -> outputs/f1-architetture-1/scala-<job>;
# 3. scripts/f1_mm_verifiche.py --extra-da: foglio della sola corrispondenza di geometria del training fuori dalla
#    revisione umana del 2026-11-11 (pilota1-addestramento-coords-0012-a contro MV-MATH:359, distanza 4), dalle
#    corrispondenze del job 32109 -> outputs/f1-mm-1/verifiche-32109-extra-<job>.
# Nessuna GPU, nessun training; il mix congelato e il riservato non si toccano.
# Uso: sbatch slurm/f1_architetture_post_cpu.sbatch
#SBATCH --job-name=lvl-f1a-post
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH=config/runs/f1-architetture-1-A.json
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
test -f "$OUTPUT_ROOT/f1-mm-1/verifiche-32109/phash/corrispondenze.tsv"
source slurm/prologue.sh
lagrange_prologue cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
if ! srun "$RUN_PYTHON" -B tests/test_f1_architetture.py; then
  ledger_note failed "F1 sei architetture, misure dopo il collaudo: tests/test_f1_architetture.py fallito"
  exit 1
fi
esito=0
scala="$OUTPUT_ROOT/f1-architetture-1/scala-${SLURM_JOB_ID}"
srun "$RUN_PYTHON" -u -B scripts/f1_architetture.py scala --configs config/runs \
  --iniziali "$OUTPUT_ROOT/f1-architetture-1/iniziale" --dati "$DATA_ROOT/f1/mm-1" --out "$scala" || esito=1
extra="$OUTPUT_ROOT/f1-mm-1/verifiche-32109-extra-${SLURM_JOB_ID}"
srun "$RUN_PYTHON" -u -B scripts/f1_mm_verifiche.py --dati "$DATA_ROOT/f1/mm-1" \
  --pannello "$DATA_ROOT/decontam/pannello-v3" --out "$extra" \
  --extra-da "$OUTPUT_ROOT/f1-mm-1/verifiche-32109/phash/corrispondenze.tsv" \
  --caso pilota1-addestramento-coords-0012-a mvmath/MV-MATH:359 0 || esito=1
if [ "$esito" -eq 0 ]; then
  ledger_note ok "F1 sei architetture, misure dopo il collaudo conformi: scala -> $scala/scala.json; foglio extra -> $extra"
else
  ledger_note failed "F1 sei architetture, misure dopo il collaudo non conformi: $scala, $extra"
  exit 1
fi
