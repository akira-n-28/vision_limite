#!/usr/bin/env bash
# Un run completo delle sei architetture F1 (docs/SCHEDA_PILOTA_1.md §22): scripts/pilota1_addestramento.py addestra con la
# config registrata della variante (A, B, D, E: config/runs/f1-architetture-2-<X>.json; C, F con la reiniezione
# riscalata: config/runs/f1-architetture-2-rms-<X>.json) sul mix di data/f1/mm-1, dal passo zero coi pesi iniziali della
# variante del job 32112 (outputs/f1-architetture-2/iniziale/<X>, sha256 e impronta verificati all'avvio): 57.676
# esposizioni in un'epoca, batch 16, 3.605 passi, seme 0, NorMuon sulle matrici e AdamW su bias, delimitatori, γ e β,
# predizioni greedy a batch 1 ai passi 500 e 2.000 e alla fine. SigLIP2 e Violetto congelati. Se la cartella del run
# esiste riprende dall'ultimo checkpoint valido (--riprendi, stessa config) e completa le predizioni mancanti. Il
# riservato non si tocca.
# Uso: sbatch slurm/f1_architetture_run.sbatch A|B|C|D|E|F. Uscite in outputs/f1-architetture-2/run/<X>.
#SBATCH --job-name=lvl-f1a-run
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
x="${1:?uso: sbatch slurm/f1_architetture_run.sbatch A|B|C|D|E|F}"
case "$x" in A|B|D|E) cfg="config/runs/f1-architetture-2-${x}.json" ;; C|F) cfg="config/runs/f1-architetture-2-rms-${x}.json" ;;
  *) echo "variante non valida: $x" >&2; exit 2 ;; esac
source /home/lebone/vision_limite/config/paths.env
export SEED=0 CONFIG_PATH="$cfg"
cd "$PROJECT_ROOT"
test -x "$RUN_PYTHON"
test -f "$CONFIG_PATH"
source slurm/prologue.sh
lagrange_prologue gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$MPLCONFIGDIR" "$OUTPUT_ROOT/f1-architetture-2/run"
echo "venvs/current -> $(readlink "$VENVS_DIR/current")"
nvidia-smi --query-gpu=pci.bus_id,name,uuid --format=csv,noheader || true

out="$OUTPUT_ROOT/f1-architetture-2/run/$x"
extra=()
if [ -d "$out" ]; then extra=(--riprendi); echo "ripresa di $out"; fi
if srun "$RUN_PYTHON" -u -B scripts/pilota1_addestramento.py addestra --config "$CONFIG_PATH" \
     --dati "$DATA_ROOT/f1/mm-1" --insiemi "$DATA_ROOT/pilota-1/insiemi-1" \
     --parti-da "$OUTPUT_ROOT/f1-architetture-2/iniziale/$x" --out "$out" ${extra[@]+"${extra[@]}"}; then
  ledger_note ok "F1 sei architetture, variante $x: 3.605 passi e predizioni ai passi 500, 2.000 e alla fine -> $out"
else
  ledger_note failed "F1 sei architetture, variante $x: non conforme o interrotto -> $out (ripartire con lo stesso comando)"
  exit 1
fi
