#!/usr/bin/env bash
# Run completo di C o F con la norm dei rami dopo il 2×2 (docs/SCHEDA_PILOTA_1.md §23): scripts/pilota1_addestramento.py
# addestra con la config registrata config/runs/f1-architetture-3-<X>.json (limite-vl-f1/6, norma_rami "post-shuffle",
# reiniezione rms) sul mix di data/f1/mm-1, dal passo zero coi pesi iniziali della serie 3
# (outputs/f1-architetture-3/iniziale/<X>, sha256 e impronta verificati all'avvio): ricetta del §22.2, 57.676 esposizioni
# in un'epoca nello stesso ordine dei run 32166 e 32169, batch 16, 3.605 passi, seme 0, NorMuon sulle matrici e AdamW su
# bias, delimitatori, γ e β, predizioni greedy a batch 1 ai passi 500 e 2.000 e alla fine. SigLIP2 e Violetto congelati.
# Se la cartella del run esiste riprende dall'ultimo checkpoint valido (--riprendi, stessa config). Il riservato non si
# tocca.
# Uso: sbatch slurm/f1_architetture_3_run.sbatch C|F. Uscite in outputs/f1-architetture-3/run/<X>.
#SBATCH --job-name=lvl-f1a3-run
#SBATCH --partition=mat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:30:00
#SBATCH --no-requeue
#SBATCH --output=/home/lebone/vision_limite/outputs/logs/%x-%j.out
#SBATCH --error=/home/lebone/vision_limite/outputs/logs/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Submit through SLURM}"
x="${1:?uso: sbatch slurm/f1_architetture_3_run.sbatch C|F}"
case "$x" in C|F) cfg="config/runs/f1-architetture-3-${x}.json" ;; *) echo "variante non valida: $x" >&2; exit 2 ;; esac
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH="$cfg"
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
test -f "$CONFIG_PATH"
source slurm/prologue.sh
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/f1-architetture-3/run"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
nvidia-smi --query-gpu=pci.bus_id,name,uuid --format=csv,noheader || true

out="$OUTPUT_ROOT/f1-architetture-3/run/$x"
extra=()
if [ -d "$out" ]; then extra=(--riprendi); echo "ripresa di $out"; fi
if srun "$RUN_PYTHON" -u -B scripts/pilota1_addestramento.py addestra --config "$CONFIG_PATH" \
     --dati "$DATA_ROOT/f1/mm-1" --insiemi "$DATA_ROOT/pilota-1/insiemi-1" \
     --parti-da "$OUTPUT_ROOT/f1-architetture-3/iniziale/$x" --out "$out" ${extra[@]+"${extra[@]}"}; then
  ledger_note ok "F1 norm dei rami dopo il 2x2, variante $x: 3.605 passi e predizioni ai passi 500, 2.000 e alla fine -> $out"
else
  ledger_note failed "F1 norm dei rami dopo il 2x2, variante $x: non conforme o interrotto -> $out (ripartire con lo stesso comando)"
  exit 1
fi
