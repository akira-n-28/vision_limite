#!/usr/bin/env bash
# Verifica su CPU degli ingressi dei tre encoder del pilota 1 (scripts/pilota1_encoder_cpu.py; docs/SCHEDA_PILOTA_1.md):
# prima tests/test_encoder_order.py, poi le 60 scene di data/pilota-1/sviluppo-1 (job 31850) con le politiche nativa e
# 448, l'ordine delle patch fino al proiettore e gli affiancamenti per la leggibilità. Nessun peso: codice e
# configurazioni degli snapshot fissati (SigLIP2 cc24074f, Kanana-2 medium f97bf1d1 e tiny df5f3b77); encoder a pesi
# casuali solo per la prova dell'ordine. Solo CPU. Uscite in outputs/pilota1-encoder/cpu-<job> (cartella nuova).
#SBATCH --job-name=lvl-enc-cpu
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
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
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
# ridisegno delle scene con matplotlib: configurazione e cache dei font dentro il progetto, come in slurm/tests_cpu.sbatch
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/pilota1-encoder"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"

out="$OUTPUT_ROOT/pilota1-encoder/cpu-$SLURM_JOB_ID"
if ! srun "$RUN_PYTHON" -B tests/test_encoder_order.py; then
  ledger_note failed "pilota 1, verifica CPU dei tre encoder: tests/test_encoder_order.py fallito, nessuna verifica"
  exit 1
fi
if srun "$RUN_PYTHON" -u -B scripts/pilota1_encoder_cpu.py --scene "$DATA_ROOT/pilota-1/sviluppo-1" --out "$out"; then
  ledger_note ok "pilota 1, verifica CPU degli ingressi dei tre encoder -> $out (ingressi.tsv, processori.json, ordine.json, leggibilita.json, affiancamenti)"
else
  ledger_note failed "pilota 1, verifica CPU dei tre encoder: controllo fallito -> $out"
  exit 1
fi
